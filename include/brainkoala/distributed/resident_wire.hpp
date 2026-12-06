#pragma once

#include "brainkoala/distributed/fleet.hpp"
#include "brainkoala/distributed/registration.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace brainkoala::distributed::resident_wire {

namespace fl=fleet;
namespace reg=registration;

using Record=reg::Record;
using Byte=protocol::Byte;

inline constexpr std::uint64_t frame_budget=4*reg::mib;

inline constexpr protocol::Limits limits{
    576,49152,128,8,2*1024*1024
};

enum class Kind : std::uint8_t {
    load=1,
    open=2,
    execute=3,
    close=4,
    unload=5
};

struct Command final {
    Kind kind=Kind::load;
    fl::Id device{};
    std::uint64_t epoch=0;
    std::uint64_t sequence=0;
    protocol::Identifier request{};
    protocol::Identifier session{};
    protocol::ModelDigest model{};
    std::uint64_t serial=0;
    std::uint64_t argument=0;
    std::uint64_t extra=0;

    bool operator==(const Command&) const=default;
};

inline void check(bool valid,const char* message) {
    if (!valid) throw std::invalid_argument(message);
}

template<class Bytes>
inline bool nonzero(const Bytes& bytes) {
    return std::any_of(
        bytes.begin(),bytes.end(),
        [](Byte byte) { return byte!=Byte{0}; }
    );
}

inline void validate(const Command& c) {

    check(
        nonzero(c.device) &&
        nonzero(c.model) &&
        c.epoch>0 &&
        c.sequence>0,
        "Invalid resident command binding"
    );

    const bool session_bound=
        nonzero(c.request) && nonzero(c.session);

    const bool no_session=
        !nonzero(c.request) && !nonzero(c.session);

    switch (c.kind) {

        case Kind::load:
            check(
                no_session &&
                c.serial==0 &&
                c.argument<reg::stage_memory.size() &&
                c.extra==reg::stage_memory[c.argument],
                "Invalid model load command"
            );
            break;

        case Kind::open:
            check(
                session_bound &&
                c.serial==0 &&
                c.argument>0 &&
                c.argument<=128 &&
                c.extra==0,
                "Invalid session open command"
            );
            break;

        case Kind::execute:
            check(
                session_bound &&
                c.serial>0 &&
                c.extra>0 &&
                c.extra<=8 &&
                c.argument<=128-c.extra,
                "Invalid session execution command"
            );
            break;

        case Kind::close:
            check(
                session_bound &&
                c.serial>0 &&
                c.argument==0 &&
                c.extra==0,
                "Invalid session close command"
            );
            break;

        case Kind::unload:
            check(
                no_session &&
                c.serial==0 &&
                c.argument==0 &&
                c.extra==0,
                "Invalid model unload command"
            );
            break;

        default:
            throw std::invalid_argument(
                "Unknown resident command"
            );
    }
}

inline Record encode(const Command& c) {

    validate(c);

    Record result{};

    result[0]=Byte{'B'};
    result[1]=Byte{'K'};
    result[2]=Byte{'A'};
    result[3]=Byte{'1'};
    result[4]=static_cast<Byte>(c.kind);
    result[5]=Byte{1};

    std::copy(
        c.device.begin(),c.device.end(),result.begin()+8
    );

    reg::detail::put(result,24,8,c.epoch);
    reg::detail::put(result,32,8,c.sequence);

    std::copy(
        c.request.begin(),c.request.end(),result.begin()+40
    );

    std::copy(
        c.session.begin(),c.session.end(),result.begin()+56
    );

    std::copy(
        c.model.begin(),c.model.end(),result.begin()+72
    );

    reg::detail::put(result,104,8,c.serial);
    reg::detail::put(result,112,8,c.argument);
    reg::detail::put(result,120,8,c.extra);

    return result;
}

inline bool is_command(const Record& bytes) noexcept {
    return
        bytes[0]==Byte{'B'} &&
        bytes[1]==Byte{'K'} &&
        bytes[2]==Byte{'A'} &&
        bytes[3]==Byte{'1'};
}

inline Command decode(const Record& bytes) {

    Command c{};

    c.kind=static_cast<Kind>(
        std::to_integer<unsigned>(bytes[4])
    );

    std::copy_n(
        bytes.begin()+8,c.device.size(),c.device.begin()
    );

    c.epoch=reg::detail::get(bytes,24,8);
    c.sequence=reg::detail::get(bytes,32,8);

    std::copy_n(
        bytes.begin()+40,c.request.size(),c.request.begin()
    );

    std::copy_n(
        bytes.begin()+56,c.session.size(),c.session.begin()
    );

    std::copy_n(
        bytes.begin()+72,c.model.size(),c.model.begin()
    );

    c.serial=reg::detail::get(bytes,104,8);
    c.argument=reg::detail::get(bytes,112,8);
    c.extra=reg::detail::get(bytes,120,8);

    check(
        encode(c)==bytes,
        "Noncanonical resident command"
    );

    return c;
}

struct Reply final {
    bool denied=false;
    std::uint64_t result=0;
    std::uint64_t used=0;

    bool operator==(const Reply&) const=default;
};

inline Record encode_reply(
    const Command& c,const Reply& reply
) {

    check(
        !reply.denied || reply.result==0,
        "Invalid denied resident reply"
    );

    auto result=encode(c);

    result[4]=static_cast<Byte>(
        std::to_integer<unsigned>(result[4])|128U
    );

    result[6]=reply.denied ? Byte{1} : Byte{0};

    reg::detail::put(result,112,8,reply.result);
    reg::detail::put(result,120,8,reply.used);

    return result;
}

inline Reply decode_reply(
    const Record& bytes,const Command& expected
) {

    const auto status=std::to_integer<unsigned>(bytes[6]);

    check(status<=1,"Invalid resident reply status");

    const Reply reply{
        status==1,
        reg::detail::get(bytes,112,8),
        reg::detail::get(bytes,120,8)
    };

    check(
        encode_reply(expected,reply)==bytes,
        "Resident reply binding mismatch"
    );

    return reply;
}

inline protocol::Binding binding(
    const Command& c,std::uint64_t sequence
) {

    protocol::Binding result{};

    result.request=c.request;
    result.session=c.session;
    result.model=c.model;
    result.epoch=c.epoch;
    result.sequence=sequence;

    return result;
}

} // namespace brainkoala::distributed::resident_wire
