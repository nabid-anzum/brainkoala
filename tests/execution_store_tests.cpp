#include "brainkoala/distributed/execution_store.hpp"

#include <cerrno>
#include <csignal>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include <poll.h>
#include <sys/resource.h>
#include <sys/wait.h>

namespace es=brainkoala::distributed::execution_store;
namespace ej=brainkoala::distributed::execution_journal;
namespace fs=std::filesystem;

namespace {

void check(bool valid,const char* message) {
    if (!valid) throw std::runtime_error(message);
}

template<class Fn>
void rejects(Fn&& fn) {

    bool rejected=false;

    try {
        fn();
    } catch (const std::exception&) {
        rejected=true;
    }

    check(rejected,"Invalid storage operation accepted");
}

class Temp final {

public:

    Temp() {

        // CTest runs in the disk-backed build directory,
        // not the container's temporary tmpfs.
        auto pattern=(
            fs::current_path()/"bk-journal-test.XXXXXX"
        ).string();

        std::vector<char> chars(
            pattern.begin(),pattern.end()
        );

        chars.push_back('\0');

        char* result=::mkdtemp(chars.data());

        check(result!=nullptr,"mkdtemp failed");

        path_=result;
    }

    ~Temp() {

        std::error_code error;

        fs::remove_all(path_,error);
    }

    Temp(const Temp&)=delete;
    Temp& operator=(const Temp&)=delete;

    const fs::path& path() const noexcept {
        return path_;
    }

    fs::path file() const {
        return path_/es::journal_name;
    }

private:

    fs::path path_;
};

ej::Identity identity() {

    ej::Identity result{};

    result.request[0]=ej::Byte{1};
    result.session[0]=ej::Byte{2};
    result.model[0]=ej::Byte{3};

    return result;
}

ej::Digest digest(unsigned value) {

    ej::Digest result{};

    result[0]=static_cast<ej::Byte>(value);

    return result;
}

ej::Begin specification() {

    ej::Begin result{};

    result.seed=11;
    result.output_limit=3;
    result.eos=2;

    result.prompt_count=3;
    result.prefill_rows=2;

    result.prompt[0]=1;
    result.prompt[1]=42;
    result.prompt[2]=123;

    return result;
}

ej::Record next_record(
    const es::Store& store,
    const ej::Payload& payload
) {

    const auto state=store.snapshot();

    return ej::Record{
        state.sequence()+1,
        state.incarnation(),
        identity(),
        payload
    };
}

void push(
    es::Store& store,
    const ej::Payload& payload
) {

    store.append(
        next_record(store,payload)
    );
}

void first_token(es::Store& store) {

    push(store,specification());

    push(
        store,
        ej::Ready{3,11,digest(10)}
    );

    push(
        store,
        ej::Commit{0,3,7,11,11,digest(20)}
    );
}

std::string contents(const fs::path& path) {

    std::ifstream input(path,std::ios::binary);

    check(
        static_cast<bool>(input),
        "Cannot read journal fixture"
    );

    return std::string(
        std::istreambuf_iterator<char>(input),
        std::istreambuf_iterator<char>()
    );
}

int wait_child(pid_t pid) {

    int status=0;

    for (;;) {

        const auto result=::waitpid(pid,&status,0);

        if (result==pid) return status;

        if (result<0 && errno==EINTR) continue;

        throw std::runtime_error("waitpid failed");
    }
}

class Child final {

public:

    Child(pid_t pid,int input)
        : pid_(pid),input_(input) {}

    ~Child() {

        if (pid_>0) {

            (void)::kill(pid_,SIGKILL);

            int status=0;

            while (
                ::waitpid(pid_,&status,0)<0 &&
                errno==EINTR
            ) {}
        }

        (void)::close(input_);
    }

    Child(const Child&)=delete;
    Child& operator=(const Child&)=delete;

    void await_ready() {

        struct pollfd descriptor{
            input_,
            POLLIN,
            0
        };

        int result=0;

        do {
            result=::poll(&descriptor,1,10000);
        } while (result<0 && errno==EINTR);

        check(
            result==1 &&
            (descriptor.revents&POLLIN)!=0,
            "Child failed to reach crash boundary"
        );

        char marker=0;

        ssize_t count=0;

        do {
            count=::read(input_,&marker,1);
        } while (count<0 && errno==EINTR);

        check(
            count==1 && marker=='R',
            "Invalid child crash notification"
        );
    }

    void kill_and_verify() {

        check(
            ::kill(pid_,SIGKILL)==0,
            "SIGKILL failed"
        );

        const int status=wait_child(pid_);

        pid_=-1;

        check(
            WIFSIGNALED(status) &&
            WTERMSIG(status)==SIGKILL,
            "Child did not terminate by SIGKILL"
        );
    }

private:

    pid_t pid_;
    int input_;
};

[[noreturn]]
void announce_and_wait(int output) {

    const char marker='R';

    ssize_t count=0;

    do {
        count=::write(output,&marker,1);
    } while (count<0 && errno==EINTR);

    if (count!=1) ::_exit(91);

    // Keep the Store alive and its lock held.
    // The parent must terminate this process.
    for (;;) {
        (void)::pause();
    }
}

template<class Fn>
void actual_crash(Fn&& fn) {

    int channel[2]{};

    check(
        ::pipe2(channel,O_CLOEXEC)==0,
        "Crash notification pipe failed"
    );

    const auto pid=::fork();

    if (pid<0) {

        (void)::close(channel[0]);
        (void)::close(channel[1]);

        throw std::runtime_error("fork failed");
    }

    if (pid==0) {

        (void)::close(channel[0]);

        try {

            fn(channel[1]);

        } catch (const std::exception& error) {

            std::cerr <<
                "Child storage failure: "
                <<error.what()<<'\n';

            ::_exit(92);
        }

        ::_exit(93);
    }

    (void)::close(channel[1]);

    Child child(pid,channel[0]);

    child.await_ready();
    child.kill_and_verify();
}

void reopen() {

    Temp temp;

    ej::Record old_record{};

    {
        es::Store store(
            temp.path(),
            es::OpenMode::create_new
        );

        first_token(store);

        const auto state=store.snapshot();

        check(
            state.sequence()==4 &&
            state.incarnation()==1 &&
            state.get(identity()).output_count==1,
            "Initial durable state incorrect"
        );

        old_record=next_record(
            store,
            ej::Commit{1,4,9,11,11,digest(21)}
        );

        check(
            fs::file_size(temp.file())==
                4*es::frame_bytes,
            "Initial durable file length incorrect"
        );
    }

    {
        es::Store store(
            temp.path(),
            es::OpenMode::recover_existing
        );

        auto state=store.snapshot();

        check(
            state.sequence()==5 &&
            state.incarnation()==2 &&
            state.get(identity()).phase==
                ej::Phase::needs_replay &&
            state.get(identity()).output[0]==7,
            "Recovery lost committed token"
        );

        const auto before=contents(temp.file());

        old_record.sequence=state.sequence()+1;

        rejects([&] {
            store.append(old_record);
        });

        rejects([&] {
            push(
                store,
                ej::Commit{1,4,9,11,11,digest(21)}
            );
        });

        rejects([&] {
            push(store,ej::Ready{4,11,digest(99)});
        });

        check(
            contents(temp.file())==before &&
            !store.poisoned(),
            "Invalid transition changed durable bytes"
        );

        push(
            store,
            ej::Ready{4,11,digest(20)}
        );

        push(
            store,
            ej::Commit{1,4,2,11,11,digest(21)}
        );

        state=store.snapshot();

        check(
            state.get(identity()).phase==ej::Phase::eos &&
            state.get(identity()).output_count==2,
            "Recovered commitment failed"
        );
    }

    {
        es::Store store(
            temp.path(),
            es::OpenMode::recover_existing
        );

        const auto state=store.snapshot();

        check(
            state.incarnation()==3 &&
            state.get(identity()).phase==ej::Phase::eos &&
            state.get(identity()).output[0]==7 &&
            state.get(identity()).output[1]==2,
            "Terminal execution changed on reopen"
        );
    }

    std::cout <<
        "DURABLE REOPEN AND STALE RECORD FENCING: PASSED\n";
}

void crash() {

    Temp temp;

    actual_crash([&](int output) {

        es::Store store(
            temp.path(),
            es::OpenMode::create_new
        );

        first_token(store);

        // Append returned successfully, so storage was
        // synchronized. No destructor or clean shutdown.
        announce_and_wait(output);
    });

    es::Store recovered(
        temp.path(),
        es::OpenMode::recover_existing
    );

    const auto state=recovered.snapshot();

    check(
        state.incarnation()==2 &&
        state.sequence()==5 &&
        state.get(identity()).output_count==1 &&
        state.get(identity()).output[0]==7 &&
        state.get(identity()).sampler_state==11,
        "Actual process crash lost durable progress"
    );

    push(
        recovered,
        ej::Ready{4,11,digest(20)}
    );

    push(
        recovered,
        ej::Commit{1,4,9,11,11,digest(21)}
    );

    const auto final=recovered.snapshot();

    check(
        final.get(identity()).output_count==2 &&
        final.get(identity()).output[1]==9,
        "Post-crash continuation failed"
    );

    std::cout <<
        "ACTUAL SIGKILL DURABLE RECOVERY: PASSED\n";
}

void torn() {

    Temp temp;

    constexpr std::uint64_t prefix=
        4*es::frame_bytes;

    constexpr std::uint64_t partial=113;

    actual_crash([&](int output) {

        es::Store store(
            temp.path(),
            es::OpenMode::create_new
        );

        first_token(store);

        // Apply a child-only kernel file size limit.
        // The real store's pwrite is interrupted by
        // EFBIG after a partial frame.
        struct rlimit limits{};

        check(
            ::getrlimit(RLIMIT_FSIZE,&limits)==0,
            "getrlimit failed"
        );

        limits.rlim_cur=
            static_cast<rlim_t>(prefix+partial);

        check(
            ::signal(SIGXFSZ,SIG_IGN)!=SIG_ERR,
            "SIGXFSZ handling failed"
        );

        check(
            ::setrlimit(RLIMIT_FSIZE,&limits)==0,
            "setrlimit failed"
        );

        const auto pending=next_record(
            store,
            ej::Commit{1,4,9,11,11,digest(21)}
        );

        bool write_failed=false;

        try {

            store.append(pending);

        } catch (const std::system_error& error) {

            check(
                error.code().value()==EFBIG,
                "Unexpected partial-write failure"
            );

            write_failed=true;
        }

        check(
            write_failed &&
            store.poisoned() &&
            fs::file_size(temp.file())==prefix+partial,
            "Real partial write was not detected"
        );

        rejects([&] {
            (void)store.snapshot();
        });

        rejects([&] {
            store.append(pending);
        });

        check(
            fs::file_size(temp.file())==prefix+partial,
            "Poisoned store allowed further writes"
        );

        announce_and_wait(output);
    });

    check(
        fs::file_size(temp.file())==prefix+partial,
        "Expected incomplete frame missing"
    );

    es::Store recovered(
        temp.path(),
        es::OpenMode::recover_existing
    );

    const auto state=recovered.snapshot();

    check(
        state.sequence()==5 &&
        state.incarnation()==2 &&
        state.get(identity()).output_count==1 &&
        state.get(identity()).output[0]==7 &&
        fs::file_size(temp.file())==
            5*es::frame_bytes,
        "Incomplete tail recovery failed"
    );

    push(
        recovered,
        ej::Ready{4,11,digest(20)}
    );

    push(
        recovered,
        ej::Commit{1,4,9,11,11,digest(21)}
    );

    const auto final=recovered.snapshot();

    check(
        final.get(identity()).output_count==2 &&
        final.get(identity()).output[1]==9,
        "Interrupted token was not recovered exactly once"
    );

    std::cout <<
        "REAL PARTIAL WRITE AND POISONED STORE: PASSED\n";
}

void corruption() {

    // Corruption in either the committed prefix or the
    // last complete frame must fail closed.
    for (const auto offset:{
        std::uint64_t{24},
        std::uint64_t{3*es::frame_bytes+120}
    }) {

        Temp temp;

        {
            es::Store store(
                temp.path(),
                es::OpenMode::create_new
            );

            first_token(store);
        }

        {
            std::fstream file(
                temp.file(),
                std::ios::in|
                std::ios::out|
                std::ios::binary
            );

            check(
                static_cast<bool>(file),
                "Cannot open corruption fixture"
            );

            file.seekg(
                static_cast<std::streamoff>(offset)
            );

            char value=0;

            file.get(value);

            check(
                static_cast<bool>(file),
                "Cannot read corruption byte"
            );

            file.seekp(
                static_cast<std::streamoff>(offset)
            );

            file.put(
                static_cast<char>(
                    static_cast<unsigned char>(value)^1U
                )
            );

            file.flush();

            check(
                static_cast<bool>(file),
                "Cannot write corruption fixture"
            );
        }

        const auto before=contents(temp.file());

        rejects([&] {

            es::Store store(
                temp.path(),
                es::OpenMode::recover_existing
            );
        });

        check(
            contents(temp.file())==before,
            "Corrupt complete frame was modified"
        );
    }

    {
        Temp temp;

        {
            es::Store store(
                temp.path(),
                es::OpenMode::create_new
            );
        }

        // A complete invalid tail is not a partial
        // write and must not be silently truncated.
        fs::resize_file(
            temp.file(),
            2*es::frame_bytes
        );

        const auto before=contents(temp.file());

        rejects([&] {

            es::Store store(
                temp.path(),
                es::OpenMode::recover_existing
            );
        });

        check(
            contents(temp.file())==before,
            "Invalid complete tail was modified"
        );
    }

    std::cout <<
        "COMPLETE FRAME CORRUPTION FAIL-CLOSED: PASSED\n";
}

void locking() {

    Temp temp;

    {
        es::Store owner(
            temp.path(),
            es::OpenMode::create_new
        );

        const auto pid=::fork();

        check(pid>=0,"Lock test fork failed");

        if (pid==0) {

            try {

                es::Store competitor(
                    temp.path(),
                    es::OpenMode::recover_existing
                );

            } catch (const std::system_error& error) {

                if (
                    error.code().value()==EWOULDBLOCK ||
                    error.code().value()==EAGAIN
                ) {

                    ::_exit(0);
                }

                ::_exit(94);

            } catch (...) {

                ::_exit(95);
            }

            ::_exit(96);
        }

        const int status=wait_child(pid);

        check(
            WIFEXITED(status) &&
            WEXITSTATUS(status)==0,
            "Competing process acquired journal ownership"
        );

        check(
            owner.snapshot().incarnation()==1 &&
            fs::file_size(temp.file())==
                es::frame_bytes,
            "Competing open changed the journal"
        );
    }

    es::Store next(
        temp.path(),
        es::OpenMode::recover_existing
    );

    check(
        next.snapshot().incarnation()==2,
        "Exclusive ownership did not transfer"
    );

    std::cout <<
        "CROSS-PROCESS EXCLUSIVE JOURNAL LOCK: PASSED\n";
}

void paths() {

    Temp temp;

    rejects([&] {

        es::Store store(
            temp.path(),
            es::OpenMode::recover_existing
        );
    });

    check(
        !fs::exists(temp.file()),
        "Recovery silently created a missing journal"
    );

    {
        es::Store store(
            temp.path(),
            es::OpenMode::create_new
        );
    }

    const auto before=contents(temp.file());

    rejects([&] {

        es::Store store(
            temp.path(),
            es::OpenMode::create_new
        );
    });

    fs::permissions(
        temp.file(),
        fs::perms::owner_read|
        fs::perms::owner_write|
        fs::perms::others_read
    );

    rejects([&] {

        es::Store store(
            temp.path(),
            es::OpenMode::recover_existing
        );
    });

    fs::permissions(
        temp.file(),
        fs::perms::owner_read|
        fs::perms::owner_write
    );

    const auto hardlink=temp.path()/"unexpected-link";

    fs::create_hard_link(temp.file(),hardlink);

    rejects([&] {

        es::Store store(
            temp.path(),
            es::OpenMode::recover_existing
        );
    });

    fs::remove(hardlink);

    Temp second;

    fs::create_symlink(
        temp.file(),
        second.file()
    );

    rejects([&] {

        es::Store store(
            second.path(),
            es::OpenMode::recover_existing
        );
    });

    const auto directory_link=
        second.path()/"directory-link";

    fs::create_directory_symlink(
        temp.path(),
        directory_link
    );

    rejects([&] {

        es::Store store(
            directory_link,
            es::OpenMode::recover_existing
        );
    });

    fs::permissions(
        temp.path(),
        fs::perms::owner_all|
        fs::perms::others_exec
    );

    rejects([&] {

        es::Store store(
            temp.path(),
            es::OpenMode::recover_existing
        );
    });

    fs::permissions(
        temp.path(),
        fs::perms::owner_all
    );

    check(
        contents(temp.file())==before,
        "Rejected path operation changed journal"
    );

    std::cout <<
        "PRIVATE JOURNAL PATH AND OWNERSHIP GUARDS: PASSED\n";
}

void limits() {

    Temp temp;

    {
        es::Store store(
            temp.path(),
            es::OpenMode::create_new
        );
    }

    const auto oversized=
        es::maximum_file_bytes+1;

    // Sparse fixture: no large memory allocation.
    fs::resize_file(
        temp.file(),
        oversized
    );

    rejects([&] {

        es::Store store(
            temp.path(),
            es::OpenMode::recover_existing
        );
    });

    check(
        fs::file_size(temp.file())==oversized,
        "Oversized journal was silently truncated"
    );

    std::cout <<
        "BOUNDED DURABLE JOURNAL FILE SIZE: PASSED\n";
}

} // namespace

int main(int argc,char** argv) {

    try {

        check(
            argc==2,
            "Expected one execution store test case"
        );

        const std::string_view name=argv[1];

        if (name=="reopen") reopen();
        else if (name=="crash") crash();
        else if (name=="torn") torn();
        else if (name=="corruption") corruption();
        else if (name=="locking") locking();
        else if (name=="paths") paths();
        else if (name=="limits") limits();
        else throw std::runtime_error("Unknown test case");

        return EXIT_SUCCESS;

    } catch (const std::exception& error) {

        std::cerr<<error.what()<<'\n';

        return EXIT_FAILURE;
    }
}
