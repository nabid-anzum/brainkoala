#pragma once

#include "brainkoala/distributed/registration.hpp"

namespace brainkoala::distributed::lifecycle {

namespace reg=registration;

using reg::Record;
using protocol::Byte;

inline constexpr std::uint32_t maximum_lease_seconds=15;

struct Pulse final {
    Binding binding;
    std::uint32_t stage;
    std::uint32_t position;
    std::uint32_t seconds;

    bool operator==(const Pulse&) const=default;
};

inline Record encode_pulse(const Pulse& value) {

    const auto nonzero=[](const auto& bytes) {
        return std::any_of(
            bytes.begin(),bytes.end(),
            [](Byte b) { return b!=Byte{0}; }
        );
    };

    require(
        value.stage<3 &&
        value.position<=reg::max_context &&
        value.seconds>0 &&
        value.seconds<=maximum_lease_seconds &&
        value.binding.epoch>0 &&
        value.binding.sequence>0 &&
        nonzero(value.binding.request) &&
        nonzero(value.binding.session) &&
        nonzero(value.binding.model),
        "Invalid lifecycle pulse"
    );

    auto result=reg::detail::start(3);

    const auto& b=value.binding;

    std::copy(
        b.request.begin(),b.request.end(),result.begin()+8
    );

    std::copy(
        b.session.begin(),b.session.end(),result.begin()+24
    );

    std::copy(
        b.model.begin(),b.model.end(),result.begin()+40
    );

    reg::detail::put(result,72,8,b.epoch);
    reg::detail::put(result,80,8,b.sequence);
    reg::detail::put(result,88,4,value.stage);
    reg::detail::put(result,92,4,value.position);
    reg::detail::put(result,96,4,value.seconds);

    return result;
}

inline Pulse decode_pulse(const Record& record) {

    reg::detail::header(record,3);

    Binding binding{};

    std::copy_n(
        record.begin()+8,16,binding.request.begin()
    );

    std::copy_n(
        record.begin()+24,16,binding.session.begin()
    );

    std::copy_n(
        record.begin()+40,32,binding.model.begin()
    );

    binding.epoch=reg::detail::get(record,72,8);
    binding.sequence=reg::detail::get(record,80,8);

    const Pulse pulse{
        binding,
        static_cast<std::uint32_t>(
            reg::detail::get(record,88,4)
        ),
        static_cast<std::uint32_t>(
            reg::detail::get(record,92,4)
        ),
        static_cast<std::uint32_t>(
            reg::detail::get(record,96,4)
        )
    };

    require(
        encode_pulse(pulse)==record,
        "Noncanonical lifecycle pulse"
    );

    return pulse;
}

inline Record encode_ack(
    const Pulse& pulse,
    std::uint64_t used
) {
    auto result=encode_pulse(pulse);

    result[4]=Byte{4};

    reg::detail::put(result,104,8,used);

    return result;
}

inline std::uint64_t validate_ack(
    const Record& record,
    const Pulse& expected
) {
    const auto used=reg::detail::get(record,104,8);

    require(
        record==encode_ack(expected,used),
        "Invalid lifecycle acknowledgement"
    );

    return used;
}

// Available memory excludes allocations already made.
// Therefore compare available headroom with the
// unconsumed portion of the reservation, rather than
// requiring the entire reservation a second time.

inline void validate_capacity(
    const reg::Offer& offer,
    std::uint64_t reserved,
    std::uint64_t used,
    std::uint32_t context,
    std::uint32_t threads
) {
    reg::validate(offer);

    require(
        reserved>0 &&
        reserved<=512*reg::mib &&
        context>0 &&
        context<=reg::max_context &&
        threads==1 &&
        used<=reserved,
        "Invalid live resource reservation"
    );

    require(
        offer.enabled &&
        reserved<=offer.consent_memory &&
        context<=offer.consent_context &&
        threads<=offer.consent_threads,
        "Local resource consent withdrawn or reduced"
    );

    require(
        offer.available_memory>=reserved-used,
        "Live assignment headroom insufficient"
    );
}

} // namespace brainkoala::distributed::lifecycle
