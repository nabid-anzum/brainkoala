#pragma once

#include "brainkoala/distributed/fleet.hpp"
#include "brainkoala/distributed/registration.hpp"

namespace brainkoala::distributed::fleet_control {

namespace fl=fleet;
namespace reg=registration;

using Record=reg::Record;
using Byte=protocol::Byte;

enum class Kind : std::uint8_t {
    hello=1,
    welcome=2,
    poll=3,
    update=4,
    accepted=5,
    stop=6,
    stopped=7,
    rejected=8
};

struct Message final {
    Kind kind=Kind::hello;
    fl::Id device{};
    std::uint64_t epoch=0;
    std::uint64_t sequence=0;
    fl::Offer offer{};
    std::uint64_t incarnation=0;

    bool operator==(const Message&) const=default;
};

inline void guard(bool condition,const char* message) {
    if (!condition) {
        throw std::invalid_argument(message);
    }
}

inline void validate(const Message& value) {

    guard(
        fl::nonzero(value.device),
        "Missing fleet device identity"
    );

    switch (value.kind) {

        case Kind::hello:

            guard(
                value.epoch==0 &&
                value.sequence==0 &&
                value.incarnation==0,
                "Invalid fleet hello binding"
            );

            break;

        case Kind::rejected:

            guard(
                value.epoch==0 &&
                value.sequence==0 &&
                value.incarnation==0,
                "Invalid fleet rejection binding"
            );

            break;

        case Kind::welcome:

            guard(
                value.epoch>0 &&
                value.sequence==0,
                "Invalid fleet welcome binding"
            );

            break;

        case Kind::poll:
        case Kind::update:
        case Kind::accepted:
        case Kind::stop:
        case Kind::stopped:

            guard(
                value.epoch>0 &&
                value.sequence>0,
                "Invalid fleet control binding"
            );

            break;

        default:

            throw std::invalid_argument(
                "Unknown fleet message kind"
            );
    }

    if (
        value.kind==Kind::hello ||
        value.kind==Kind::update
    ) {

        guard(
            fl::valid_offer(value.offer),
            "Invalid fleet resource offer"
        );

    } else {

        guard(
            value.offer==fl::Offer{},
            "Unexpected fleet control payload"
        );
    }
}

inline Record encode(const Message& value) {

    validate(value);

    Record result{};

    result[0]=static_cast<Byte>('B');
    result[1]=static_cast<Byte>('K');
    result[2]=static_cast<Byte>('F');
    result[3]=static_cast<Byte>(
        value.incarnation==0 ? '1' : '2'
    );

    result[4]=static_cast<Byte>(
        static_cast<unsigned>(value.kind)
    );

    result[5]=
        value.incarnation==0 ? Byte{1} : Byte{2};

    std::copy(
        value.device.begin(),value.device.end(),
        result.begin()+8
    );

    reg::detail::put(result,24,8,value.epoch);
    reg::detail::put(result,32,8,value.sequence);

    reg::detail::put(
        result,40,8,value.offer.physical.memory_bytes
    );

    reg::detail::put(
        result,48,8,value.offer.physical.cpu_threads
    );

    reg::detail::put(
        result,56,8,value.offer.available.memory_bytes
    );

    reg::detail::put(
        result,64,8,value.offer.available.cpu_threads
    );

    reg::detail::put(
        result,72,8,value.offer.consent.memory_bytes
    );

    reg::detail::put(
        result,80,8,value.offer.consent.cpu_threads
    );

    result[88]=static_cast<Byte>(
        (value.offer.enabled ? 1U : 0U) |
        (value.offer.draining ? 2U : 0U)
    );

    // Bytes 89-95 and 104-127 remain reserved.
    // Canonical decoding rejects a BKF1 record with
    // a nonzero incarnation or a zero-incarnation BKF2.
    reg::detail::put(result,96,8,value.incarnation);

    return result;
}

inline Message decode(const Record& bytes) {

    Message value{};

    value.kind=static_cast<Kind>(
        std::to_integer<unsigned>(bytes[4])
    );

    std::copy_n(
        bytes.begin()+8,
        value.device.size(),
        value.device.begin()
    );

    value.epoch=reg::detail::get(bytes,24,8);
    value.sequence=reg::detail::get(bytes,32,8);
    value.incarnation=reg::detail::get(bytes,96,8);

    value.offer.physical={
        reg::detail::get(bytes,40,8),
        reg::detail::get(bytes,48,8)
    };

    value.offer.available={
        reg::detail::get(bytes,56,8),
        reg::detail::get(bytes,64,8)
    };

    value.offer.consent={
        reg::detail::get(bytes,72,8),
        reg::detail::get(bytes,80,8)
    };

    const auto flags=std::to_integer<unsigned>(bytes[88]);

    guard(flags<=3,"Invalid fleet resource flags");

    value.offer.enabled=(flags&1U)!=0;
    value.offer.draining=(flags&2U)!=0;

    // Canonical encoding also rejects invalid magic,
    // version, reserved bytes and control payloads.
    guard(
        encode(value)==bytes,
        "Noncanonical fleet control record"
    );

    return value;
}

} // namespace brainkoala::distributed::fleet_control
