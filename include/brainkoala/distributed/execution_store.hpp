#pragma once

// Linux local-filesystem implementation.
// The portable journal reducer remains platform independent.

#if !defined(__linux__)
#error "The first execution store backend requires Linux"
#endif

#include "brainkoala/distributed/execution_journal.hpp"

#include <openssl/evp.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <system_error>
#include <type_traits>

#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

namespace brainkoala::distributed::execution_store {

namespace ej=execution_journal;

using Byte=ej::Byte;
using Digest=ej::Digest;

inline constexpr std::size_t digest_bytes=32;

inline constexpr std::size_t frame_bytes=
    ej::record_bytes+digest_bytes;

inline constexpr std::uint64_t maximum_file_bytes=
    frame_bytes*ej::maximum_records;

inline constexpr const char* journal_name=
    "execution.journal";

using Frame=std::array<Byte,frame_bytes>;

static_assert(frame_bytes==680);
static_assert(sizeof(off_t)>=8);
static_assert(std::is_nothrow_copy_assignable_v<ej::State>);

enum class OpenMode {
    create_new,
    recover_existing
};

namespace detail {

[[noreturn]]
inline void system_failure(const char* operation) {

    const int error=errno;

    throw std::system_error(
        error,
        std::generic_category(),
        operation
    );
}

inline void require(bool condition,const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

class Fd final {

public:

    explicit Fd(int descriptor)
        : value_(descriptor) {

        if (value_<0) {
            system_failure("open execution store");
        }
    }

    ~Fd() {
        // Do not explicitly unlock flock: an inherited
        // open file description may still have an owner.
        (void)::close(value_);
    }

    Fd(const Fd&)=delete;
    Fd& operator=(const Fd&)=delete;

    int get() const noexcept {
        return value_;
    }

private:

    int value_;
};

inline struct stat descriptor_stat(int fd) {

    struct stat result{};

    if (::fstat(fd,&result)!=0) {
        system_failure("fstat execution store");
    }

    return result;
}

inline int open_directory(
    const std::filesystem::path& path
) {

    const int fd=::open(
        path.c_str(),
        O_RDONLY|O_DIRECTORY|O_NOFOLLOW|O_CLOEXEC
    );

    if (fd<0) {
        system_failure("open private journal directory");
    }

    return fd;
}

inline void verify_directory(int fd) {

    const auto info=descriptor_stat(fd);

    require(
        S_ISDIR(info.st_mode) &&
        info.st_uid==::geteuid() &&
        (info.st_mode&07777)==0700,
        "Journal directory must be private and owner controlled"
    );
}

inline int open_file(int directory,OpenMode mode) {

    verify_directory(directory);

    require(
        mode==OpenMode::create_new ||
        mode==OpenMode::recover_existing,
        "Invalid execution store open mode"
    );

    int flags=
        O_RDWR|O_NOFOLLOW|O_CLOEXEC|O_NONBLOCK;

    if (mode==OpenMode::create_new) {
        flags|=O_CREAT|O_EXCL;
    }

    const int fd=::openat(
        directory,
        journal_name,
        flags,
        0600
    );

    if (fd<0) {
        system_failure("open execution journal");
    }

    return fd;
}

inline std::uint64_t file_size(int fd) {

    const auto info=descriptor_stat(fd);

    require(
        S_ISREG(info.st_mode) &&
        info.st_uid==::geteuid() &&
        info.st_nlink==1 &&
        (info.st_mode&07777)==0600 &&
        info.st_size>=0,
        "Unsafe execution journal file"
    );

    const auto size=
        static_cast<std::uint64_t>(info.st_size);

    require(
        size<=maximum_file_bytes,
        "Execution journal exceeds storage capacity"
    );

    return size;
}

inline void lock_exclusive(int fd) {

    for (;;) {

        if (::flock(fd,LOCK_EX|LOCK_NB)==0) {
            return;
        }

        if (errno!=EINTR) {
            system_failure("exclusive execution journal lock");
        }
    }
}

inline void sync(int fd) {

    for (;;) {

        if (::fsync(fd)==0) {
            return;
        }

        if (errno!=EINTR) {
            system_failure("fsync execution journal");
        }
    }
}

inline void truncate(int fd,std::uint64_t size) {

    for (;;) {

        if (::ftruncate(
                fd,static_cast<off_t>(size)
            )==0) {

            return;
        }

        if (errno!=EINTR) {
            system_failure("truncate incomplete journal tail");
        }
    }
}

inline void read_exact(
    int fd,
    Frame& frame,
    std::uint64_t offset
) {

    std::size_t done=0;

    while (done<frame.size()) {

        const auto count=::pread(
            fd,
            frame.data()+done,
            frame.size()-done,
            static_cast<off_t>(offset+done)
        );

        if (count<0) {

            if (errno==EINTR) continue;

            system_failure("read execution journal");
        }

        require(
            count>0,
            "Unexpected end of execution journal"
        );

        done+=static_cast<std::size_t>(count);
    }
}

inline void write_exact(
    int fd,
    const Frame& frame,
    std::uint64_t offset
) {

    std::size_t done=0;

    while (done<frame.size()) {

        const auto count=::pwrite(
            fd,
            frame.data()+done,
            frame.size()-done,
            static_cast<off_t>(offset+done)
        );

        if (count<0) {

            if (errno==EINTR) continue;

            system_failure("append execution journal");
        }

        require(
            count>0,
            "Zero-length execution journal write"
        );

        done+=static_cast<std::size_t>(count);
    }
}

inline Digest digest(
    const Digest& previous,
    const ej::RecordBytes& payload
) {

    std::array<
        Byte,digest_bytes+ej::record_bytes
    > input{};

    std::copy(
        previous.begin(),previous.end(),
        input.begin()
    );

    std::copy(
        payload.begin(),payload.end(),
        input.begin()+digest_bytes
    );

    Digest result{};

    unsigned int length=0;

    require(
        EVP_Digest(
            input.data(),
            input.size(),
            reinterpret_cast<unsigned char*>(result.data()),
            &length,
            EVP_sha256(),
            nullptr
        )==1 &&
        length==digest_bytes,
        "Execution journal SHA256 failed"
    );

    return result;
}

inline Frame encode_frame(
    const ej::RecordBytes& payload,
    const Digest& hash
) {

    Frame result{};

    std::copy(
        payload.begin(),payload.end(),
        result.begin()
    );

    std::copy(
        hash.begin(),hash.end(),
        result.begin()+ej::record_bytes
    );

    return result;
}

} // namespace detail

// A single owning process controls the journal.
//
// All calls must be serialized. A private, trusted
// local directory is required. Do not share an instance
// across fork, threads without synchronization, or
// network filesystems.
//
// Successful append means fsync completed before
// committed in-memory state was replaced.
//
// Any ambiguous write or synchronization failure
// poisons this instance. Reopen through recovery.
class Store final {

public:

    Store(
        const std::filesystem::path& directory,
        OpenMode mode
    )
        : directory_(detail::open_directory(directory)),
          file_(detail::open_file(directory_.get(),mode)) {

        detail::lock_exclusive(file_.get());

        const auto size=detail::file_size(file_.get());

        if (mode==OpenMode::create_new) {

            detail::require(
                size==0,
                "New execution journal is not empty"
            );
        }

        restore(size);

        // Persist file creation, any recovered complete
        // suffix, and incomplete-tail truncation before
        // establishing the next controller incarnation.
        detail::sync(file_.get());
        detail::sync(directory_.get());

        const ej::Record restart{
            state_.sequence()+1,
            state_.incarnation()+1,
            {},
            ej::Restart{}
        };

        append_record(restart);
    }

    Store(const Store&)=delete;
    Store& operator=(const Store&)=delete;

    // A Store may own at most one live fleet registry.
    // Reconstruct a new Store to change its registry owner.
    void claim_fleet() {

        detail::require(
            !poisoned_ && !fleet_claimed_,
            "Execution store fleet ownership already claimed or unhealthy"
        );

        fleet_claimed_=true;
    }

    bool poisoned() const noexcept {
        return poisoned_;
    }

    ej::State snapshot() const {

        detail::require(
            !poisoned_,
            "Execution store requires recovery"
        );

        return state_;
    }

    void append(const ej::Record& record) {

        detail::require(
            !std::holds_alternative<ej::Restart>(
                record.payload
            ),
            "Restart requires exclusive store reopening"
        );

        append_record(record);
    }

private:

    void restore(std::uint64_t size) {

        const auto complete=size/frame_bytes;

        const auto remainder=size%frame_bytes;

        Digest previous{};

        for (
            std::uint64_t index=0;
            index<complete;
            ++index
        ) {

            Frame frame{};

            detail::read_exact(
                file_.get(),
                frame,
                index*frame_bytes
            );

            ej::RecordBytes payload{};
            Digest recorded{};

            std::copy_n(
                frame.begin(),
                payload.size(),
                payload.begin()
            );

            std::copy_n(
                frame.begin()+ej::record_bytes,
                recorded.size(),
                recorded.begin()
            );

            const auto calculated=
                detail::digest(previous,payload);

            detail::require(
                recorded==calculated,
                "Execution journal integrity mismatch"
            );

            state_.apply(ej::decode(payload));

            previous=recorded;
        }

        // Never change a complete frame when validation
        // fails. Only an incomplete trailing frame can
        // be removed, after the entire prefix validates.
        if (remainder!=0) {

            detail::truncate(
                file_.get(),
                complete*frame_bytes
            );
        }

        last_digest_=previous;
    }

    void append_record(const ej::Record& record) {

        detail::require(
            !poisoned_,
            "Execution store requires recovery"
        );

        // Validate on a private candidate first.
        // Rejected state transitions write no bytes.
        auto candidate=state_;

        candidate.apply(record);

        const auto payload=ej::encode(record);

        const auto digest=
            detail::digest(last_digest_,payload);

        const auto frame=
            detail::encode_frame(payload,digest);

        const auto offset=
            state_.sequence()*frame_bytes;

        // Once storage is touched, any ambiguous
        // exception prevents subsequent commitments.
        poisoned_=true;

        detail::require(
            detail::file_size(file_.get())==offset,
            "Execution journal changed outside its owner"
        );

        detail::write_exact(
            file_.get(),frame,offset
        );

        detail::sync(file_.get());

        detail::require(
            detail::file_size(file_.get())==
                offset+frame_bytes,
            "Unexpected durable journal length"
        );

        // No throwing state transition after fsync.
        state_=candidate;
        last_digest_=digest;

        poisoned_=false;
    }

    detail::Fd directory_;
    detail::Fd file_;

    ej::State state_{};

    Digest last_digest_{};

    bool poisoned_=false;
    bool fleet_claimed_=false;
};

} // namespace brainkoala::distributed::execution_store
