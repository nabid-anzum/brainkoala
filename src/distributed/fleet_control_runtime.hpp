#pragma once

#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>

#include "registration_runtime.hpp"
#include "brainkoala/distributed/fleet_control.hpp"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace brainkoala::distributed::fleet_runtime {

namespace fl=fleet;
namespace fc=fleet_control;
namespace rr=registration_runtime;
namespace rt=runtime;
namespace tr=brainkoala::transport;

using namespace std::chrono_literals;

inline constexpr fl::Tick lease_seconds=10;

inline const auto origin=tr::Clock::now();

inline void check(bool valid,const char* message) {

    if (!valid) {
        throw std::runtime_error(message);
    }
}

inline fl::Tick tick() {

    return static_cast<fl::Tick>(
        std::chrono::duration_cast<std::chrono::seconds>(
            tr::Clock::now()-origin
        ).count()
    );
}

inline tr::Deadline deadline_for(fl::Tick until) {

    return origin+
        std::chrono::seconds(
            static_cast<std::int64_t>(until)
        );
}

struct EnrolledDevice final {
    fl::Enrollment enrollment;
    std::string dns;
};

inline std::vector<EnrolledDevice> load_roster(
    const std::filesystem::path& path
) {

    std::ifstream input(path,std::ios::binary);

    check(bool(input),"Cannot open trusted enrollment roster");

    std::array<char,16385> bytes{};

    input.read(bytes.data(),bytes.size());

    const auto count=input.gcount();

    check(
        count>0 && count<=16384 &&
        input.eof() && !input.bad(),
        "Invalid enrollment roster size"
    );

    const std::string contents(
        bytes.data(),static_cast<std::size_t>(count)
    );

    check(
        contents.find('\0')==std::string::npos,
        "NUL in enrollment roster"
    );

    std::istringstream lines(contents);

    std::string line;

    check(
        bool(std::getline(lines,line)) &&
        line=="BK-FLEET-1",
        "Invalid enrollment roster version"
    );

    std::vector<EnrolledDevice> result;
    result.reserve(fl::maximum_devices);

    while (std::getline(lines,line)) {

        check(
            !line.empty() && line.size()<=256 &&
            result.size()<fl::maximum_devices,
            "Invalid enrollment roster record"
        );

        std::istringstream fields(line);

        std::string device,domain,dns,memory,cpu,extra;

        check(
            bool(fields>>device>>domain>>dns>>memory>>cpu) &&
            !(fields>>extra),
            "Invalid enrollment roster fields"
        );

        check(
            device.size()==32 &&
            domain.size()==32 &&
            !dns.empty() && dns.size()<=253 &&
            std::all_of(
                dns.begin(),dns.end(),[](char c) {
                    return
                        (c>='a' && c<='z') ||
                        (c>='0' && c<='9') ||
                        c=='-' || c=='.';
                }
            ),
            "Invalid enrollment identity"
        );

        EnrolledDevice item{
            {
                rt::hex<16>(device),
                rt::hex<16>(domain),
                {rt::number(memory),rt::number(cpu)}
            },
            dns
        };

        for (const auto& existing:result) {

            check(
                existing.dns!=item.dns &&
                existing.enrollment.device!=
                    item.enrollment.device,
                "Duplicate enrolled certificate or device"
            );
        }

        result.push_back(std::move(item));
    }

    check(!result.empty(),"Empty enrollment roster");

    // Validate all trusted resource-domain constraints
    // using the existing registry constructor.
    std::vector<fl::Enrollment> enrollments;

    for (const auto& entry:result) {
        enrollments.push_back(entry.enrollment);
    }

    const fl::Registry validation(
        enrollments,lease_seconds
    );

    (void)validation;

    return result;
}

inline void send(
    tr::TlsChannel& channel,
    const fc::Message& message,
    tr::Deadline deadline
) {

    const auto bytes=fc::encode(message);

    channel.write_wire(bytes,deadline);
}

inline fc::Message receive(
    tr::TlsChannel& channel,
    tr::Deadline deadline
) {

    fc::Record bytes{};

    channel.read_wire_exact(bytes,deadline);

    return fc::decode(bytes);
}

inline fl::Offer inspect_local(
    const char* path,
    const protocol::ModelDigest& expected_model
) {

    const auto policy=rr::read_policy(path);

    check(
        policy.model==expected_model,
        "Local model policy changed"
    );

    const auto detected=rr::detect(policy);

    return {
        {
            detected.physical_memory,
            detected.logical_cpus
        },
        {
            detected.available_memory,
            detected.logical_cpus
        },
        {
            detected.consent_memory,
            detected.consent_threads
        },
        detected.enabled,
        false
    };
}

inline fl::DeviceView view(
    fl::Registry& registry,
    const fl::Id& id
) {

    const auto device=registry.device(id,tick());

    check(device.has_value(),"Missing enrolled device");

    return *device;
}

enum class PulseResult {
    renewed,
    transport_closed,
    invalid_message,
    expired
};

// Single-owner controller connection. All calls to the
// registry and monotonic clock are serialized.
class BoundDispatch;

class Peer final {

public:

    Peer(
        fl::Registry& registry,
        fl::Connection connection,
        std::unique_ptr<tr::TlsChannel> channel
    ) :
        registry_(registry),
        connection_(connection),
        incarnation_(registry.controller_incarnation()),
        channel_(std::move(channel)) {}

    Peer(const Peer&)=delete;
    Peer& operator=(const Peer&)=delete;

    const fl::Connection& connection() const noexcept {
        return connection_;
    }

    std::uint64_t incarnation() const noexcept {
        return incarnation_;
    }

    PulseResult pulse() {

        check(bool(channel_),"Missing live fleet channel");

        const auto current=view(
            registry_,connection_.device
        );

        if (
            !current.fresh ||
            current.epoch!=connection_.epoch
        ) {

            close();

            return PulseResult::expired;
        }

        check(
            sequence_<
                std::numeric_limits<std::uint64_t>::max(),
            "Fleet heartbeat sequence exhausted"
        );

        const auto next=sequence_+1;

        const auto deadline=std::min(
            deadline_for(current.lease_until),
            tr::Clock::now()+3s
        );

        const fc::Message poll{
            fc::Kind::poll,
            connection_.device,
            connection_.epoch,
            next,{},incarnation_
        };

        try {

            send(*channel_,poll,deadline);

            const auto message=receive(
                *channel_,deadline
            );

            if (
                message.kind!=fc::Kind::update ||
                message.device!=connection_.device ||
                message.epoch!=connection_.epoch ||
                message.sequence!=next ||
                message.incarnation!=incarnation_
            ) {

                close();

                return PulseResult::invalid_message;
            }

            if (
                !registry_.heartbeat(
                    connection_,next,message.offer,tick()
                )
            ) {

                close();

                return PulseResult::invalid_message;
            }

            send(
                *channel_,
                {
                    fc::Kind::accepted,
                    connection_.device,
                    connection_.epoch,
                    next,{},incarnation_
                },
                deadline
            );

            sequence_=next;

            return PulseResult::renewed;

        } catch (const tr::Error&) {

            close();

            return PulseResult::transport_closed;

        } catch (const std::invalid_argument&) {

            close();

            return PulseResult::invalid_message;
        }
    }


    // Private serialized protocol extension. No operation
    // can outlive the current authenticated fleet lease.
    template<class Function>
    auto resident_operation(Function&& action) {

        check(
            incarnation_==0,
            "Durable resident commands require execution binding"
        );

        check(bool(channel_),"Missing live fleet channel");

        const auto current=view(
            registry_,connection_.device
        );

        check(
            current.fresh &&
            current.epoch==connection_.epoch,
            "Obsolete resident fleet connection"
        );

        const auto deadline=std::min(
            deadline_for(current.lease_until),
            tr::Clock::now()+8s
        );

        try {

            return action(*channel_,deadline);

        } catch (...) {

            close();
            throw;
        }
    }

    void finish() {

        check(bool(channel_),"Missing live fleet channel");

        check(
            sequence_<
                std::numeric_limits<std::uint64_t>::max(),
            "Fleet control sequence exhausted"
        );

        const auto current=view(
            registry_,connection_.device
        );

        check(
            current.fresh &&
            current.epoch==connection_.epoch,
            "Fleet connection expired or obsolete"
        );

        const auto deadline=std::min(
            deadline_for(current.lease_until),
            tr::Clock::now()+3s
        );

        const auto sequence=sequence_+1;

        try {

            send(
                *channel_,
                {
                    fc::Kind::stop,
                    connection_.device,
                    connection_.epoch,
                    sequence,{},incarnation_
                },
                deadline
            );

            const fc::Message expected{
                fc::Kind::stopped,
                connection_.device,
                connection_.epoch,
                sequence,{},incarnation_
            };

            check(
                receive(*channel_,deadline)==expected,
                "Invalid fleet stop acknowledgement"
            );

            channel_->shutdown(deadline);

        } catch (...) {

            close();
            throw;
        }

        close();
    }

    void close() {

        if (!channel_) return;

        channel_->close();
        channel_.reset();

        (void)registry_.disconnect(
            connection_,tick()
        );
    }

private:

    friend class BoundDispatch;

    // One dispatcher for the authenticated connection.
    // Destroying it cannot reset connection ownership.
    bool bound_claimed_=false;

    fl::Registry& registry_;
    fl::Connection connection_;
    const std::uint64_t incarnation_;
    std::unique_ptr<tr::TlsChannel> channel_;

    std::uint64_t sequence_=0;
};


// Interactive resident traffic uses many small records.
// Apply this policy only to sockets owned by the private
// fleet runtime. No host-wide TCP settings are modified.
inline tr::Socket low_latency_socket(tr::Socket socket) {

    const int enabled=1;

    if (
        ::setsockopt(
            socket.get(),
            IPPROTO_TCP,
            TCP_NODELAY,
            &enabled,
            sizeof(enabled)
        )!=0
    ) {
        throw tr::Error(
            tr::Failure::io,
            "Cannot enable fleet TCP_NODELAY"
        );
    }

    int observed=0;

    socklen_t length=sizeof(observed);

    if (
        ::getsockopt(
            socket.get(),
            IPPROTO_TCP,
            TCP_NODELAY,
            &observed,
            &length
        )!=0 ||
        length!=sizeof(observed) ||
        observed!=1
    ) {
        throw tr::Error(
            tr::Failure::io,
            "Cannot verify fleet TCP_NODELAY"
        );
    }

    std::cout
        << "FLEET_TCP_NODELAY: ENABLED"
        << std::endl;

    return socket;
}

inline std::unique_ptr<Peer> accept_peer(
    fl::Registry& registry,
    const EnrolledDevice& enrolled,
    const tr::TlsContext& context,
    const rt::Socket& listener
) {

    const auto deadline=tr::Clock::now()+3s;

    auto channel=std::make_unique<tr::TlsChannel>(
        context,
        low_latency_socket(
            rt::accept_private(listener,deadline)
        ),
        enrolled.dns,
        deadline
    );

    const auto hello=receive(*channel,deadline);

    if (
        hello.kind!=fc::Kind::hello ||
        hello.device!=enrolled.enrollment.device
    ) {

        channel->close();

        throw std::invalid_argument(
            "Fleet hello identity does not match enrollment"
        );
    }

    // Identity originates from the trusted listener
    // enrollment and verified certificate, not the hello.
    const auto connected=registry.connect(
        enrolled.enrollment.device,
        hello.offer,tick()
    );

    if (!connected) {

        send(
            *channel,
            {
                fc::Kind::rejected,
                enrolled.enrollment.device,
                0,0,{}
            },
            deadline
        );

        channel->shutdown(deadline);

        return nullptr;
    }

    try {

        send(
            *channel,
            {
                fc::Kind::welcome,
                connected->device,
                connected->epoch,0,{},
                registry.controller_incarnation()
            },
            deadline
        );

        return std::make_unique<Peer>(
            registry,*connected,std::move(channel)
        );

    } catch (...) {

        (void)registry.disconnect(
            *connected,tick()
        );

        throw;
    }
}

} // namespace brainkoala::distributed::fleet_runtime
