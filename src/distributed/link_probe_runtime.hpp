#pragma once

#include "fleet_control_runtime.hpp"

#include "brainkoala/distributed/link_probe.hpp"
#include "brainkoala/distributed/placement.hpp"

#include <chrono>

namespace brainkoala::distributed::link_probe_runtime {

namespace lp=link_probe;
namespace pl=placement;
namespace fr=fleet_runtime;
namespace fl=fleet;
namespace bp=protocol;
namespace tr=brainkoala::transport;

inline std::uint64_t elapsed_us(
    tr::Clock::time_point started
) {

    const auto value=std::chrono::ceil<
        std::chrono::microseconds
    >(tr::Clock::now()-started).count();

    return value>0
        ? static_cast<std::uint64_t>(value)
        : std::uint64_t{1};
}

inline void write_payload(
    tr::TlsChannel& channel,
    std::uint64_t sequence,
    tr::Deadline deadline
) {

    for (
        std::size_t offset=0;
        offset<lp::payload_bytes;
        offset+=lp::block_bytes
    ) {

        const auto expected=lp::block(
            sequence,offset
        );

        channel.write_wire(expected,deadline);
    }
}

inline void read_payload(
    tr::TlsChannel& channel,
    std::uint64_t sequence,
    tr::Deadline deadline
) {

    std::array<lp::Byte,lp::block_bytes> observed{};

    for (
        std::size_t offset=0;
        offset<lp::payload_bytes;
        offset+=lp::block_bytes
    ) {

        channel.read_wire_exact(
            observed,deadline
        );

        fr::check(
            observed==lp::block(sequence,offset),
            "Probe payload verification failed"
        );
    }
}

template<class EnsureAllowed>
void serve(
    tr::TlsChannel& channel,
    const lp::Record& raw,
    const fl::Connection& owner,
    const bp::ModelDigest& model,
    std::uint64_t sequence,
    tr::Deadline deadline,
    EnsureAllowed&& allowed
) {

    lp::require_request(
        raw,owner,model,sequence
    );

    allowed();

    switch (lp::phase(sequence)) {

        case lp::Phase::ping:
            break;

        case lp::Phase::upload:
            read_payload(
                channel,sequence,deadline
            );
            break;

        case lp::Phase::download:
            write_payload(
                channel,sequence,deadline
            );
            break;
    }

    // Recheck local consent before acknowledging.
    // These private operations never renew the fleet lease.
    allowed();

    channel.write_wire(
        lp::encode(owner,model,sequence,true),
        deadline
    );
}

inline pl::Probe sample(
    fr::Peer& peer,
    const bp::ModelDigest& model,
    std::uint64_t& next_sequence
) {

    fr::check(
        lp::phase(next_sequence)==lp::Phase::ping &&
        next_sequence<=lp::maximum_commands-2,
        "Invalid probe sample sequence"
    );

    const auto owner=peer.connection();

    const auto first=next_sequence;

    auto result=peer.resident_operation(
        [&](tr::TlsChannel& channel,tr::Deadline deadline) {

            const auto operation=[
                &
            ](std::uint64_t sequence) {

                const auto request=lp::encode(
                    owner,model,sequence
                );

                const auto started=tr::Clock::now();

                channel.write_wire(
                    request,deadline
                );

                switch (lp::phase(sequence)) {

                    case lp::Phase::ping:
                        break;

                    case lp::Phase::upload:
                        write_payload(
                            channel,sequence,deadline
                        );
                        break;

                    case lp::Phase::download:
                        read_payload(
                            channel,sequence,deadline
                        );
                        break;
                }

                lp::Record reply{};

                channel.read_wire_exact(
                    reply,deadline
                );

                lp::require_acknowledgement(
                    reply,owner,model,sequence
                );

                return elapsed_us(started);
            };

            // All three durations are measured on the
            // controller's monotonic clock. No remote
            // clock synchronization is required.
            const auto ping=operation(first);
            const auto upload=operation(first+1);
            const auto download=operation(first+2);

            fr::check(
                pl::valid_duration(ping) &&
                pl::valid_duration(upload) &&
                pl::valid_duration(download),
                "Probe duration outside permitted range"
            );

            return pl::Probe{
                true,
                ping,
                lp::payload_bytes,
                upload,
                lp::payload_bytes,
                download
            };
        }
    );

    next_sequence+=3;

    return result;
}

} // namespace brainkoala::distributed::link_probe_runtime
