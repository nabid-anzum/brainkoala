#pragma once

#include "brainkoala/protocol/frame.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace brainkoala::distributed {

using protocol::Binding;
using protocol::Frame;
using protocol::Kind;
using protocol::Limits;

using LeaseClock = std::chrono::steady_clock;
using LeaseTime = LeaseClock::time_point;

inline void require(bool condition,const char* message) {
    if (!condition) {
        throw std::invalid_argument(message);
    }
}

struct Consent final {
    bool enabled;
    std::size_t max_memory_bytes;
    std::uint32_t max_context;
    std::uint32_t max_cpu_threads;
};

struct Assignment final {
    std::uint32_t index;
    std::uint32_t partitions;
    std::uint32_t first_layer;
    std::uint32_t layer_count;
    std::uint32_t total_layers;

    Limits limits;
    Binding binding;

    std::size_t memory_bytes;
    std::uint32_t cpu_threads;
    std::chrono::seconds lease;
};

enum class Phase {
    assigned,
    ready,
    executing,
    closed
};

struct Step final {
    Kind kind;
    Binding response;
    std::uint32_t position;
    std::uint32_t rows;
};

class WorkerState final {
public:
    WorkerState(
        Assignment assignment,
        Consent consent,
        LeaseTime now
    ) : assignment_(assignment),
        expires_(now),
        sequence_(0) {

        protocol::validate_limits(assignment_.limits);

        require(consent.enabled,"Resource consent disabled");

        require(
            assignment_.memory_bytes>0 &&
            assignment_.memory_bytes<=consent.max_memory_bytes &&
            assignment_.cpu_threads==1 &&
            assignment_.cpu_threads<=consent.max_cpu_threads &&
            assignment_.limits.context_limit<=consent.max_context,
            "Assignment exceeds local resource consent"
        );

        require(
            assignment_.partitions>=2 &&
            assignment_.partitions<=32 &&
            assignment_.index<assignment_.partitions &&
            assignment_.total_layers>=assignment_.partitions &&
            assignment_.layer_count>0 &&
            assignment_.first_layer<assignment_.total_layers &&
            assignment_.layer_count<=
                assignment_.total_layers-assignment_.first_layer,
            "Invalid partition assignment"
        );

        const auto end=
            assignment_.first_layer+assignment_.layer_count;

        require(
            (assignment_.index==0)==
                (assignment_.first_layer==0) &&
            (assignment_.index+1==assignment_.partitions)==
                (end==assignment_.total_layers),
            "Invalid pipeline boundary"
        );

        const auto nonzero=[](const auto& bytes) {
            return std::any_of(
                bytes.begin(),bytes.end(),
                [](protocol::Byte value) {
                    return value!=protocol::Byte{0};
                }
            );
        };

        require(
            assignment_.binding.epoch>0 &&
            assignment_.binding.sequence==0 &&
            nonzero(assignment_.binding.request) &&
            nonzero(assignment_.binding.session) &&
            nonzero(assignment_.binding.model),
            "Invalid assignment binding"
        );

        require(
            assignment_.lease.count()>0 &&
            assignment_.lease<=std::chrono::seconds(120),
            "Invalid assignment lease"
        );

        expires_=now+assignment_.lease;
        sequence_=1U+assignment_.index;
    }

    WorkerState(const WorkerState&)=delete;
    WorkerState& operator=(const WorkerState&)=delete;

    [[nodiscard]]
    Phase phase() const noexcept {
        return phase_;
    }

    [[nodiscard]]
    LeaseTime expires() const noexcept {
        return expires_;
    }

    [[nodiscard]]
    std::uint32_t position() const noexcept {
        return position_;
    }

    // Renewal is accepted only at the current,
    // unexecuted operation boundary. It cannot revive
    // an expired or closed assignment.

    void renew(
        const Binding& renewal,
        std::uint32_t position,
        std::chrono::seconds duration,
        LeaseTime now
    ) {
        active(now);

        require(
            phase_==Phase::ready,
            "Renewal requires a ready worker"
        );

        require(
            renewal.epoch==assignment_.binding.epoch,
            "Stale renewal epoch"
        );

        auto expected=assignment_.binding;
        expected.sequence=sequence_;

        require(
            renewal==expected && position==position_,
            "Unexpected renewal binding or position"
        );

        require(
            last_renewal_!=sequence_,
            "Duplicate lease renewal"
        );

        require(
            duration.count()>0 &&
            duration<=std::chrono::seconds(15),
            "Invalid renewal duration"
        );

        expires_=now+duration;
        last_renewal_=sequence_;
    }

    void mark_ready(LeaseTime now) {
        active(now);

        require(
            phase_==Phase::assigned,
            "Invalid ready transition"
        );

        phase_=Phase::ready;
    }

    [[nodiscard]]
    Step begin(const Frame& frame,LeaseTime now) {

        active(now);

        require(
            phase_==Phase::ready,
            "Worker is not ready"
        );

        require(
            frame.header().binding.epoch==
                assignment_.binding.epoch,
            "Stale assignment epoch"
        );

        auto expected=assignment_.binding;
        expected.sequence=sequence_;

        const auto kind=frame.header().kind;

        const auto data_kind=
            assignment_.index==0
                ? Kind::tokens
                : Kind::activation;

        protocol::require_expected(
            frame.header(),
            {
                kind==Kind::cancel ? Kind::cancel : data_kind,
                expected
            }
        );

        const auto layout=frame.layout();

        if (kind!=Kind::cancel) {

            require(
                layout.position==position_ &&
                layout.rows>0 &&
                layout.rows<=
                    assignment_.limits.context_limit-position_,
                "Unexpected execution position"
            );
        }

        pending_rows_=
            kind==Kind::cancel ? 0U : layout.rows;

        closing_=kind==Kind::cancel;

        phase_=Phase::executing;

        auto response=expected;
        ++response.sequence;

        return {
            kind,response,position_,pending_rows_
        };
    }

    void complete(LeaseTime now) {

        active(now);

        require(
            phase_==Phase::executing,
            "No pending worker operation"
        );

        position_+=pending_rows_;
        pending_rows_=0;

        sequence_+=assignment_.partitions+1U;

        phase_=closing_ ? Phase::closed : Phase::ready;
    }

private:
    void active(LeaseTime now) const {

        require(now<expires_,"Assignment lease expired");

        require(
            phase_!=Phase::closed,
            "Assignment already closed"
        );
    }

    Assignment assignment_;
    LeaseTime expires_;

    std::uint64_t sequence_;
    std::uint64_t last_renewal_=0;
    std::uint32_t position_=0;
    std::uint32_t pending_rows_=0;

    Phase phase_=Phase::assigned;
    bool closing_=false;
};

} // namespace brainkoala::distributed
