#pragma once

#include "brainkoala/distributed/assignment.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>

namespace brainkoala::distributed::registration {

using protocol::Byte;
using protocol::ModelDigest;

using Record=std::array<Byte,128>;

inline constexpr std::uint64_t mib=1024U*1024U;

inline constexpr std::array<std::uint64_t,3>
    stage_memory{320*mib,192*mib,320*mib};

inline constexpr std::uint32_t max_context=128;

struct Offer final {

    std::uint64_t physical_memory;
    std::uint64_t available_memory;
    std::uint64_t consent_memory;

    std::uint32_t logical_cpus;
    std::uint32_t consent_threads;
    std::uint32_t consent_context;

    bool enabled;

    bool operator==(const Offer&) const=default;
};

inline void validate(const Offer& offer) {

    require(
        offer.physical_memory>0 &&
        offer.available_memory<=offer.physical_memory &&
        offer.consent_memory<=512*mib &&
        offer.logical_cpus>0 &&
        offer.consent_threads<=offer.logical_cpus &&
        offer.consent_threads<=1 &&
        offer.consent_context<=max_context,
        "Invalid worker capability offer"
    );

    require(
        !offer.enabled ||
        (
            offer.consent_memory>0 &&
            offer.consent_threads==1 &&
            offer.consent_context>0
        ),
        "Invalid enabled worker policy"
    );
}

inline std::uint64_t eligible_memory(
    const Offer& offer
) {
    validate(offer);

    return offer.enabled
        ? std::min(
            offer.consent_memory,
            offer.available_memory
        )
        : 0;
}

namespace detail {

inline void put(
    Record& out,
    std::size_t offset,
    std::size_t width,
    std::uint64_t value
) {
    for (std::size_t i=0;i<width;++i) {
        out[offset+width-i-1]=
            static_cast<Byte>(value&255U);
        value>>=8U;
    }

    require(value==0,"Control integer overflow");
}

inline std::uint64_t get(
    const Record& in,
    std::size_t offset,
    std::size_t width
) {
    std::uint64_t value=0;

    for (std::size_t i=0;i<width;++i) {
        value=(value<<8U) |
            std::to_integer<unsigned>(in[offset+i]);
    }

    return value;
}

inline Record start(unsigned kind) {

    Record result{};

    result[0]=Byte{'B'};
    result[1]=Byte{'K'};
    result[2]=Byte{'R'};
    result[3]=Byte{'1'};
    result[4]=static_cast<Byte>(kind);
    result[5]=Byte{1};

    return result;
}

inline void header(const Record& record,unsigned kind) {

    const auto expected=start(kind);

    require(
        std::equal(
            expected.begin(),
            expected.begin()+8,
            record.begin()
        ),
        "Invalid registration record header"
    );
}

} // namespace detail

inline Record encode_offer(const Offer& offer) {

    validate(offer);

    auto out=detail::start(1);

    detail::put(out,8,8,offer.physical_memory);
    detail::put(out,16,8,offer.available_memory);
    detail::put(out,24,8,offer.consent_memory);
    detail::put(out,32,4,offer.logical_cpus);
    detail::put(out,36,4,offer.consent_threads);
    detail::put(out,40,4,offer.consent_context);
    detail::put(out,44,4,offer.enabled ? 1U : 0U);

    return out;
}

inline Offer decode_offer(const Record& record) {

    detail::header(record,1);

    const auto enabled=detail::get(record,44,4);

    require(enabled<=1,"Invalid consent flag");

    const Offer offer{
        detail::get(record,8,8),
        detail::get(record,16,8),
        detail::get(record,24,8),
        static_cast<std::uint32_t>(
            detail::get(record,32,4)
        ),
        static_cast<std::uint32_t>(
            detail::get(record,36,4)
        ),
        static_cast<std::uint32_t>(
            detail::get(record,40,4)
        ),
        enabled==1
    };

    require(
        encode_offer(offer)==record,
        "Noncanonical capability record"
    );

    return offer;
}

inline Assignment make_assignment(
    Binding binding,
    std::uint32_t stage,
    std::uint64_t memory,
    std::uint32_t context=128,
    std::uint32_t seconds=90
) {
    require(
        stage<3 &&
        memory>0 &&
        memory<=512*mib &&
        context>0 &&
        context<=max_context &&
        seconds>0 &&
        seconds<=120,
        "Invalid registration assignment"
    );

    return {
        stage,3,stage*10U,10,30,
        Limits{
            576,49152,context,8,2U*1024U*1024U
        },
        binding,
        static_cast<std::size_t>(memory),
        1,
        std::chrono::seconds(seconds)
    };
}

inline void validate_assignment(const Assignment& value) {

    require(
        value.index<3 &&
        value.partitions==3 &&
        value.first_layer==value.index*10U &&
        value.layer_count==10 &&
        value.total_layers==30 &&
        value.limits.hidden_size==576 &&
        value.limits.vocabulary_size==49152 &&
        value.limits.max_rows==8 &&
        value.limits.max_payload_bytes==2U*1024U*1024U &&
        value.limits.context_limit<=max_context &&
        value.memory_bytes<=512*mib &&
        value.cpu_threads==1,
        "Unsupported registration assignment profile"
    );

    WorkerState check(
        value,
        Consent{
            true,value.memory_bytes,
            value.limits.context_limit,1
        },
        LeaseTime{}
    );

    (void)check;
}

inline Record encode_assignment(const Assignment& value) {

    validate_assignment(value);

    auto out=detail::start(2);

    const auto& b=value.binding;

    std::copy(
        b.request.begin(),b.request.end(),out.begin()+8
    );

    std::copy(
        b.session.begin(),b.session.end(),out.begin()+24
    );

    std::copy(
        b.model.begin(),b.model.end(),out.begin()+40
    );

    detail::put(out,72,8,b.epoch);
    detail::put(out,80,8,b.sequence);
    detail::put(out,88,4,value.index);
    detail::put(out,92,4,value.limits.context_limit);
    detail::put(out,96,8,value.memory_bytes);
    detail::put(out,104,4,value.cpu_threads);
    detail::put(out,108,4,value.lease.count());
    detail::put(out,112,4,value.first_layer);
    detail::put(out,116,4,value.layer_count);
    detail::put(out,120,4,value.total_layers);
    detail::put(out,124,4,value.partitions);

    return out;
}

inline Assignment decode_assignment(
    const Record& record
) {
    detail::header(record,2);

    Binding binding{};

    std::copy_n(record.begin()+8,16,binding.request.begin());
    std::copy_n(record.begin()+24,16,binding.session.begin());
    std::copy_n(record.begin()+40,32,binding.model.begin());

    binding.epoch=detail::get(record,72,8);
    binding.sequence=detail::get(record,80,8);

    const auto assignment=make_assignment(
        binding,
        static_cast<std::uint32_t>(
            detail::get(record,88,4)
        ),
        detail::get(record,96,8),
        static_cast<std::uint32_t>(
            detail::get(record,92,4)
        ),
        static_cast<std::uint32_t>(
            detail::get(record,108,4)
        )
    );

    require(
        encode_assignment(assignment)==record,
        "Noncanonical assignment record"
    );

    return assignment;
}

inline Consent authorize(
    const Assignment& assignment,
    const Offer& local,
    const ModelDigest& allowed_model
) {
    validate_assignment(assignment);
    validate(local);

    require(
        assignment.binding.model==allowed_model,
        "Model is not locally authorized"
    );

    require(
        local.enabled &&
        assignment.memory_bytes<=eligible_memory(local) &&
        assignment.cpu_threads<=local.consent_threads &&
        assignment.limits.context_limit<=local.consent_context,
        "Assignment exceeds local resource consent"
    );

    // This ceiling is independently derived from the
    // worker's own resource offer, not the grant.

    return {
        local.enabled,
        static_cast<std::size_t>(
            eligible_memory(local)
        ),
        local.consent_context,
        local.consent_threads
    };
}

using Plan=std::array<std::size_t,3>;

// Return stage -> authenticated worker identity index.
// The first feasible deterministic permutation wins.

inline std::optional<Plan> choose_plan(
    const std::array<Offer,3>& offers
) {
    for (const auto& offer:offers) {
        validate(offer);
    }

    Plan plan{0,1,2};

    do {

        bool feasible=true;

        for (std::size_t stage=0;stage<3;++stage) {

            const auto& offer=offers[plan[stage]];

            feasible=feasible &&
                eligible_memory(offer)>=stage_memory[stage] &&
                offer.consent_context>=max_context &&
                offer.consent_threads>=1;
        }

        if (feasible) return plan;

    } while (
        std::next_permutation(plan.begin(),plan.end())
    );

    return std::nullopt;
}

} // namespace brainkoala::distributed::registration
