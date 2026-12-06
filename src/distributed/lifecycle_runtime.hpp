#pragma once

#include "registration_runtime.hpp"
#include "brainkoala/distributed/lifecycle.hpp"

namespace brainkoala::distributed::lifecycle_runtime {

namespace lc=lifecycle;
namespace reg=registration;
namespace rr=registration_runtime;

using namespace runtime;

inline reg::Offer inspect_local(
    const Assignment& assignment,
    const char* policy_path,
    const core::MemoryBudget& budget
) {
    const auto policy=rr::read_policy(policy_path);

    require(
        policy.model==assignment.binding.model,
        "Local model authorization withdrawn"
    );

    const auto offer=rr::detect(policy);

    lc::validate_capacity(
        offer,
        assignment.memory_bytes,
        budget.snapshot().used_bytes,
        assignment.limits.context_limit,
        assignment.cpu_threads
    );

    return offer;
}

inline void worker_pulse(
    transport::TlsChannel& channel,
    WorkerState& state,
    const Assignment& assignment,
    const char* policy_path,
    const core::MemoryBudget& budget
) {
    const auto pulse=lc::decode_pulse(
        rr::read_record(
            channel,operation(state.expires())
        )
    );

    require(
        pulse.stage==assignment.index,
        "Lifecycle stage mismatch"
    );

    const auto offer=inspect_local(
        assignment,policy_path,budget
    );

    const auto used=budget.snapshot().used_bytes;

    state.renew(
        pulse.binding,
        pulse.position,
        std::chrono::seconds(pulse.seconds),
        Clock::now()
    );

    const auto deadline=operation(state.expires());

    channel.write_wire(
        lc::encode_ack(pulse,used),deadline
    );

    channel.write_wire(
        reg::encode_offer(offer),deadline
    );

    std::cout
        << "LEASE_RENEWED stage=" << pulse.stage
        << " position=" << pulse.position
        << " sequence=" << pulse.binding.sequence
        << " seconds=" << pulse.seconds
        << std::endl;
}

struct PeerRenewal final {
    Deadline expires;
    reg::Offer offer;
    std::uint64_t used;
};

inline PeerRenewal renew_peer(
    transport::TlsChannel& channel,
    const lc::Pulse& pulse,
    std::uint64_t reserved,
    Deadline previous_expiry,
    Deadline request_deadline
) {
    const auto start=Clock::now();

    const auto next_expiry=
        start+std::chrono::seconds(pulse.seconds);

    // Both sides use their own monotonic clock.
    // The controller starts its deadline before sending,
    // making its view conservative relative to the worker.

    const auto exchange_deadline=std::min({
        previous_expiry,
        request_deadline,
        next_expiry
    });

    require(
        start<exchange_deadline,
        "Controller assignment lease expired"
    );

    channel.write_wire(
        lc::encode_pulse(pulse),exchange_deadline
    );

    const auto used=lc::validate_ack(
        rr::read_record(channel,exchange_deadline),
        pulse
    );

    const auto offer=reg::decode_offer(
        rr::read_record(channel,exchange_deadline)
    );

    lc::validate_capacity(
        offer,reserved,used,reg::max_context,1
    );

    require(
        Clock::now()<exchange_deadline,
        "Heartbeat exchange expired"
    );

    return {
        std::min(next_expiry,request_deadline),
        offer,used
    };
}

} // namespace brainkoala::distributed::lifecycle_runtime
