#pragma once

#include "brainkoala/distributed/admission.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <sys/prctl.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

namespace brainkoala::distributed::private_supervisor {

namespace adm=admission;
namespace fs=std::filesystem;

using Clock=std::chrono::steady_clock;
using namespace std::chrono_literals;

inline constexpr std::uint64_t mib=1024ULL*1024ULL;

// Includes all primary worker payload reservations,
// one spare, controller budget and planning overhead.
// This is admission accounting, not an RSS measurement.
inline constexpr adm::Resources profile{
    1536*mib,4,4
};

inline void check(bool valid,const char* message) {
    if (!valid) throw std::runtime_error(message);
}

inline std::string hex_id(const adm::Id& id) {

    constexpr std::string_view digits="0123456789abcdef";

    std::string result;
    result.reserve(32);

    for (const auto byte:id) {
        const auto value=std::to_integer<unsigned>(byte);

        result.push_back(digits[value>>4U]);
        result.push_back(digits[value&15U]);
    }

    return result;
}

class Child final {

public:

    Child()=default;
    Child(const Child&)=delete;
    Child& operator=(const Child&)=delete;

    ~Child() noexcept {

        if (pid_<=0) return;

        (void)::kill(pid_,SIGKILL);

        int status=0;

        while (::waitpid(pid_,&status,0)<0 && errno==EINTR) {
        }
    }

    void launch(
        const std::vector<std::string>& arguments,
        const fs::path& cwd,
        const fs::path& input,
        const fs::path& output
    ) {

        check(!launched_,"Child already launched");
        check(!arguments.empty(),"Missing executable");

        std::vector<char*> argv;
        argv.reserve(arguments.size()+1);

        for (const auto& value:arguments) {
            argv.push_back(const_cast<char*>(value.c_str()));
        }

        argv.push_back(nullptr);

        const auto parent=::getpid();

        const auto child=::fork();

        check(child>=0,"fork failed");

        if (child==0) {

            if (
                ::prctl(PR_SET_PDEATHSIG,SIGKILL)!=0 ||
                ::getppid()!=parent ||
                ::chdir(cwd.c_str())!=0
            ) {
                ::_exit(125);
            }

            const auto in=::open(
                input.c_str(),O_RDONLY|O_CLOEXEC
            );

            const auto out=::open(
                output.c_str(),
                O_WRONLY|O_CREAT|O_EXCL|O_NOFOLLOW|O_CLOEXEC,
                0600
            );

            if (
                in<0 || out<0 ||
                ::dup2(in,STDIN_FILENO)<0 ||
                ::dup2(out,STDOUT_FILENO)<0 ||
                ::dup2(out,STDERR_FILENO)<0
            ) {
                ::_exit(125);
            }

            if (in>STDERR_FILENO) ::close(in);
            if (out>STDERR_FILENO) ::close(out);

            ::execv(argv[0],argv.data());

            ::_exit(127);
        }

        pid_=child;
        launched_=true;
    }

    bool running() const noexcept {
        return pid_>0;
    }

    bool launched() const noexcept {
        return launched_;
    }

    int code() const noexcept {
        return code_;
    }

    void poll() {

        if (!running()) return;

        int status=0;
        pid_t result;

        do {
            result=::waitpid(pid_,&status,WNOHANG);
        } while (result<0 && errno==EINTR);

        check(result>=0,"Child polling failed");

        if (result==pid_) record(status);
    }

    void disconnect() {

        check(running(),"Child is not running");

        check(
            ::kill(pid_,SIGKILL)==0,
            "Child disconnect failed"
        );
    }

    void stop() {

        if (!running()) return;

        if (::kill(pid_,SIGKILL)!=0) {
            check(errno==ESRCH,"Child termination failed");
        }

        int status=0;
        pid_t result;

        do {
            result=::waitpid(pid_,&status,0);
        } while (result<0 && errno==EINTR);

        check(result==pid_,"Child reaping failed");

        record(status);
    }

private:

    void record(int status) {

        if (WIFEXITED(status)) {
            code_=WEXITSTATUS(status);
        } else if (WIFSIGNALED(status)) {
            code_=128+WTERMSIG(status);
        } else {
            code_=125;
        }

        pid_=-1;
    }

    pid_t pid_=-1;
    int code_=-1;
    bool launched_=false;
};

inline std::vector<std::string> log_lines(
    const fs::path& path
) {

    if (!fs::exists(path)) return {};

    check(
        fs::file_size(path)<=2*mib,
        "Private execution log exceeds limit"
    );

    std::ifstream input(path);
    check(input.good(),"Cannot read execution log");

    std::vector<std::string> result;
    std::string line;

    while (std::getline(input,line)) {

        // Do not process a partially written final line.
        if (input.eof()) break;

        check(
            line.size()<=16384 && result.size()<8192,
            "Execution log exceeds parser limits"
        );

        result.push_back(line);
    }

    return result;
}

struct Progress final {
    bool executing=false;
    bool controller_running=false;
    std::size_t commits=0;
};

struct Completion final {
    adm::Ticket ticket{};
    std::string label;
    int controller_code=-1;
    std::array<int,4> worker_codes{};
    bool cancelled=false;
    bool timed_out=false;
};

struct Configuration final {
    fs::path controller;
    fs::path worker;
    fs::path output;
    std::array<fs::path,2> fixtures;
    std::string model_digest;
};

class Execution final {

public:

    Execution(
        adm::Request request,
        std::string label,
        fs::path prompt
    ) :
        request_(request),
        label_(std::move(label)),
        prompt_(std::move(prompt)) {}

    Execution(const Execution&)=delete;
    Execution& operator=(const Execution&)=delete;

    void start(
        const Configuration& config,
        std::size_t slot
    ) {

        check(!slot_.has_value(),"Execution already started");

        slot_=slot;
        output_=config.output;
        fixture_=config.fixtures.at(slot);
        deadline_=Clock::now()+110s;

        controller_.launch(
            {
                config.controller.string(),
                hex_id(request_.request),
                hex_id(request_.session),
                config.model_digest,
                "2","24","RECOVER"
            },
            fixture_,prompt_,controller_log()
        );
    }

    bool tick(const Configuration& config) {

        controller_.poll();

        if (
            controller_.running() &&
            !workers_started_
        ) {
            start_workers_if_ready(config);
        }

        for (auto& worker:workers_) worker.poll();

        if (
            !controller_.running() &&
            controller_.code()!=0
        ) {
            stop_all();
            return true;
        }

        if (all_reaped()) return true;

        if (Clock::now()>=deadline_) {

            timed_out_=true;
            stop_all();

            return true;
        }

        return false;
    }

    Progress progress() const {

        Progress result{};
        result.controller_running=controller_.running();

        for (const auto& line:log_lines(controller_log())) {
            if (line.starts_with("COMMITTED_TOKEN ")) {
                ++result.commits;
            }
        }

        for (std::size_t i=0;i<workers_.size();++i) {

            for (const auto& line:log_lines(worker_log(i))) {

                if (line.starts_with("EXEC stage=")) {
                    result.executing=true;
                    break;
                }
            }

            if (result.executing) break;
        }

        return result;
    }

    void disconnect_worker(std::size_t identity) {

        check(
            workers_started_ && identity<3,
            "Invalid active worker disconnect"
        );

        workers_[identity].disconnect();
    }

    void stop_all() {

        controller_.stop();

        for (auto& worker:workers_) worker.stop();

        check(all_reaped(),"Execution cleanup incomplete");
    }

    bool all_reaped() const noexcept {

        return
            !controller_.running() &&
            std::none_of(
                workers_.begin(),workers_.end(),
                [](const Child& child) {
                    return child.running();
                }
            );
    }

    Completion result(bool cancelled) const {

        check(all_reaped(),"Execution still running");

        Completion result{};
        result.ticket=ticket;
        result.label=label_;
        result.controller_code=controller_.code();
        result.cancelled=cancelled;
        result.timed_out=timed_out_;

        for (std::size_t i=0;i<workers_.size();++i) {
            result.worker_codes[i]=workers_[i].code();
        }

        return result;
    }

    std::optional<std::size_t> slot() const noexcept {
        return slot_;
    }

    adm::Ticket ticket{};

private:

    fs::path controller_log() const {
        return output_/(label_+"-controller.log");
    }

    fs::path worker_log(std::size_t i) const {
        return output_/
            (label_+"-worker-"+std::to_string(i)+".log");
    }

    void start_workers_if_ready(
        const Configuration& config
    ) {

        std::array<unsigned,4> ports{};
        bool ready=false;

        for (const auto& line:log_lines(controller_log())) {

            if (!line.starts_with("PORTS ")) continue;

            check(!ready,"Repeated listener advertisement");

            std::istringstream values(line.substr(6));

            for (auto& port:ports) {

                check(
                    static_cast<bool>(values>>port) &&
                    port>0 && port<=65535,
                    "Invalid private listener port"
                );
            }

            std::string trailing;

            check(
                !(values>>trailing),
                "Unexpected listener advertisement data"
            );

            ready=true;
        }

        if (!ready) return;

        auto sorted=ports;
        std::sort(sorted.begin(),sorted.end());

        check(
            std::adjacent_find(sorted.begin(),sorted.end())==
                sorted.end(),
            "Duplicate worker port"
        );

        constexpr std::array<unsigned,4> memory{
            192,320,320,320
        };

        for (std::size_t i=0;i<workers_.size();++i) {

            const auto policy=fixture_/
                (label_+"-policy-"+std::to_string(i));

            check(
                !fs::exists(policy),
                "Private policy already exists"
            );

            {
                std::ofstream out(policy);

                out
                    << "1 " << memory[i]
                    << " 1 128 "
                    << config.model_digest << '\n';

                out.close();

                check(out.good(),"Local policy write failed");
            }

            workers_[i].launch(
                {
                    config.worker.string(),
                    "REGISTER",
                    std::to_string(i),
                    std::to_string(ports[i]),
                    policy.string()
                },
                fixture_,"/dev/null",worker_log(i)
            );
        }

        workers_started_=true;
    }

    adm::Request request_;
    std::string label_;
    fs::path prompt_;

    fs::path output_;
    fs::path fixture_;

    std::optional<std::size_t> slot_;
    Clock::time_point deadline_{};

    Child controller_;
    std::array<Child,4> workers_;

    bool workers_started_=false;
    bool timed_out_=false;
};

// A single-owner supervisor event loop. It is not
// a remote command endpoint or public worker service.
class Supervisor final {

public:

    Supervisor(
        Configuration config,
        adm::Limits limits
    ) :
        config_(std::move(config)),
        admission_(limits) {

        check(
            limits.active<=config_.fixtures.size(),
            "Insufficient private execution slots"
        );

        check(
            config_.controller.is_absolute() &&
            config_.worker.is_absolute() &&
            config_.output.is_absolute() &&
            config_.fixtures[0].is_absolute() &&
            config_.fixtures[1].is_absolute() &&
            config_.fixtures[0]!=config_.fixtures[1],
            "Invalid private execution configuration"
        );

        check(
            config_.model_digest.size()==64 &&
            std::all_of(
                config_.model_digest.begin(),
                config_.model_digest.end(),
                [](char c) {
                    return
                        (c>='0' && c<='9') ||
                        (c>='a' && c<='f');
                }
            ),
            "Invalid pinned model digest"
        );
    }

    Supervisor(const Supervisor&)=delete;
    Supervisor& operator=(const Supervisor&)=delete;

    adm::SubmitResult submit(
        adm::Request request,
        const std::string& label,
        const fs::path& prompt
    ) {

        // Only the trusted local caller supplies paths.
        check(
            !label.empty() && label.size()<=32 &&
            std::all_of(
                label.begin(),label.end(),[](char c) {
                    return
                        (c>='a' && c<='z') ||
                        (c>='0' && c<='9') ||
                        c=='-';
                }
            ) &&
            (prompt=="/inputs/case0.txt" ||
             prompt=="/inputs/case1.txt"),
            "Unsupported private request profile"
        );

        request.resources=profile;

        auto job=std::make_unique<Execution>(
            request,label,prompt
        );

        auto free=std::find_if(
            jobs_.begin(),jobs_.end(),
            [](const auto& value) {
                return !value;
            }
        );

        check(free!=jobs_.end(),"Private job table exhausted");

        const auto result=admission_.submit(request);

        if (result.status==adm::Submission::queued) {
            job->ticket=result.ticket;
            *free=std::move(job);
        }

        return result;
    }

    void dispatch() {

        for (;;) {

            auto slot=std::find(
                occupied_.begin(),occupied_.end(),false
            );

            if (slot==occupied_.end()) return;

            const auto next=admission_.admit_next();

            if (!next) return;

            const auto index=static_cast<std::size_t>(
                slot-occupied_.begin()
            );

            auto& job=lookup(next->ticket);

            occupied_[index]=true;

            const auto reserved=admission_.snapshot();

            std::cout
                << "DISPATCH ticket=" << next->ticket.ordinal
                << " account=" << hex_id(next->request.account)
                << " request=" << hex_id(next->request.request)
                << " session=" << hex_id(next->request.session)
                << " slot=" << index
                << " active=" << reserved.active
                << " memory=" << reserved.reserved.memory_bytes
                << " workers=" << reserved.reserved.worker_slots
                << " threads=" << reserved.reserved.cpu_threads
                << std::endl;

            job->start(config_,index);
        }
    }

    std::vector<Completion> tick() {

        std::vector<Completion> completed;
        completed.reserve(2);

        for (auto& job:jobs_) {

            if (
                job && job->slot() &&
                job->tick(config_)
            ) {
                completed.push_back(release(job,false));
            }
        }

        return completed;
    }

    std::optional<Progress> progress(
        const adm::Ticket& ticket
    ) const {

        for (const auto& job:jobs_) {

            if (
                job &&
                job->ticket==ticket &&
                job->slot()
            ) {
                return job->progress();
            }
        }

        return std::nullopt;
    }

    void disconnect_worker(
        const adm::Ticket& ticket,
        std::size_t identity
    ) {
        lookup(ticket)->disconnect_worker(identity);
    }

    std::optional<Completion> cancel(
        const adm::Ticket& ticket
    ) {

        const auto before=admission_.snapshot();
        const auto result=admission_.cancel(ticket);

        if (result==adm::Cancellation::not_found) {
            return std::nullopt;
        }

        auto& job=lookup(ticket);

        if (result==adm::Cancellation::removed_queued) {

            check(!job->slot(),"Queued execution was started");

            job.reset();

            std::cout
                << "QUEUED_CANCELLED ticket="
                << ticket.ordinal << std::endl;

            return std::nullopt;
        }

        check(
            result==adm::Cancellation::stop_requested ||
            result==adm::Cancellation::already_requested,
            "Invalid cancellation state"
        );

        check(
            admission_.snapshot().reserved==before.reserved,
            "Cancellation released resources prematurely"
        );

        std::cout
            << "CANCEL_RESERVATION_HELD ticket="
            << ticket.ordinal
            << " memory=" << before.reserved.memory_bytes
            << std::endl;

        job->stop_all();

        check(
            admission_.snapshot().reserved==before.reserved,
            "Resources released before confirmed cleanup"
        );

        return release(job,true);
    }

    adm::Snapshot snapshot() const {
        return admission_.snapshot();
    }

private:

    std::unique_ptr<Execution>& lookup(
        const adm::Ticket& ticket
    ) {

        for (auto& job:jobs_) {
            if (job && job->ticket==ticket) return job;
        }

        throw std::runtime_error("Unknown execution ticket");
    }

    Completion release(
        std::unique_ptr<Execution>& job,
        bool cancelled
    ) {

        check(job && job->slot(),"Missing active execution");
        check(job->all_reaped(),"Children remain active");

        auto result=job->result(cancelled);
        const auto slot=*job->slot();

        std::cout
            << "ALL_CHILDREN_REAPED ticket="
            << result.ticket.ordinal
            << " label=" << result.label
            << std::endl;

        check(
            admission_.finish(result.ticket),
            "Admission completion failed"
        );

        occupied_[slot]=false;
        job.reset();

        const auto remaining=admission_.snapshot();

        std::cout
            << "RELEASED_REQUEST ticket="
            << result.ticket.ordinal
            << " label=" << result.label
            << " controller=" << result.controller_code
            << " workers=";

        for (const auto code:result.worker_codes) {
            std::cout << code << ',';
        }

        std::cout
            << " cancelled=" << result.cancelled
            << " timeout=" << result.timed_out
            << " active=" << remaining.active
            << " memory=" << remaining.reserved.memory_bytes
            << std::endl;

        return result;
    }

    Configuration config_;
    adm::Controller admission_;

    std::array<bool,2> occupied_{};

    std::array<
        std::unique_ptr<Execution>,
        adm::maximum_entries
    > jobs_{};
};

} // namespace brainkoala::distributed::private_supervisor
