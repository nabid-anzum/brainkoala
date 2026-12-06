#pragma once

#include "brainkoala/distributed/execution_journal.hpp"
#include "brainkoala/distributed/resident_wire.hpp"

#include <algorithm>
#include <limits>
#include <optional>

namespace brainkoala::distributed::bound_resident_wire {

namespace ej=execution_journal;
namespace rw=resident_wire;
namespace fl=fleet;
namespace reg=registration;

using Byte=std::byte;

struct Envelope final {

    ej::Identity identity{};
    fl::Reservation reservation{};

    std::uint64_t incarnation=0;
    std::uint32_t stage=0;

    rw::Command command{};

    bool operator==(const Envelope&) const=default;
};

// Each packet contains two independently bounded
// 128-byte records. The existing BKA1 codec is reused.
struct Packet final {

    rw::Record prefix{};
    rw::Record resident{};

    bool operator==(const Packet&) const=default;
};

inline void validate(const Envelope& value) {

    rw::validate(value.command);

    const auto& ticket=value.reservation;
    const auto& command=value.command;

    rw::check(
        ej::valid_identity(value.identity) &&
        ej::valid_ticket(ticket) &&
        value.incarnation>0 &&
        value.stage<ej::execution_stages &&
        ticket.allocation==fl::Allocation::active &&
        ticket.resources.cpu_threads==1 &&
        ticket.resources.memory_bytes==
            reg::stage_memory[value.stage] &&
        ticket.owner.device==command.device &&
        ticket.owner.epoch==command.epoch &&
        value.identity.model==command.model,
        "Invalid durable resident ownership envelope"
    );

    if (command.kind==rw::Kind::load) {

        rw::check(
            command.argument==value.stage &&
            command.extra==ticket.resources.memory_bytes,
            "Bound model load exceeds assigned partition"
        );

    } else if (command.kind!=rw::Kind::unload) {

        rw::check(
            command.request==value.identity.request &&
            command.session==value.identity.session,
            "Bound resident session mismatch"
        );
    }

    if (command.kind==rw::Kind::open) {

        rw::check(
            command.argument==
                resident_generation::context_capacity,
            "Invalid durable resident context capacity"
        );
    }
}

inline rw::Record prefix(
    const Envelope& value,
    bool reply=false
) {

    validate(value);

    rw::Record bytes{};

    bytes[0]=Byte{'B'};
    bytes[1]=Byte{'K'};
    bytes[2]=Byte{'B'};
    bytes[3]=Byte{'1'};

    bytes[4]=reply ? Byte{2} : Byte{1};
    bytes[5]=Byte{1};

    reg::detail::put(
        bytes,8,8,value.incarnation
    );

    reg::detail::put(
        bytes,16,8,value.reservation.serial
    );

    reg::detail::put(
        bytes,24,4,value.stage
    );

    reg::detail::put(
        bytes,32,8,value.reservation.resources.memory_bytes
    );

    reg::detail::put(
        bytes,40,8,value.reservation.resources.cpu_threads
    );

    std::copy(
        value.identity.request.begin(),
        value.identity.request.end(),
        bytes.begin()+48
    );

    std::copy(
        value.identity.session.begin(),
        value.identity.session.end(),
        bytes.begin()+64
    );

    std::copy(
        value.identity.model.begin(),
        value.identity.model.end(),
        bytes.begin()+80
    );

    // Active allocation is implicit in this version.
    // Bytes 6-7, 28-31 and 112-127 remain zero.

    return bytes;
}

inline bool is_prefix(const rw::Record& bytes) noexcept {

    return bytes[0]==Byte{'B'} &&
           bytes[1]==Byte{'K'} &&
           bytes[2]==Byte{'B'} &&
           bytes[3]==Byte{'1'};
}

inline Packet encode(const Envelope& value) {

    return {
        prefix(value),
        rw::encode(value.command)
    };
}

inline Envelope decode(const Packet& packet) {

    Envelope value{};

    value.command=rw::decode(packet.resident);

    value.reservation.owner={
        value.command.device,value.command.epoch
    };

    value.incarnation=
        reg::detail::get(packet.prefix,8,8);

    value.reservation.serial=
        reg::detail::get(packet.prefix,16,8);

    value.stage=static_cast<std::uint32_t>(
        reg::detail::get(packet.prefix,24,4)
    );

    value.reservation.resources.memory_bytes=
        reg::detail::get(packet.prefix,32,8);

    value.reservation.resources.cpu_threads=
        reg::detail::get(packet.prefix,40,8);

    value.reservation.allocation=fl::Allocation::active;

    std::copy_n(
        packet.prefix.begin()+48,
        value.identity.request.size(),
        value.identity.request.begin()
    );

    std::copy_n(
        packet.prefix.begin()+64,
        value.identity.session.size(),
        value.identity.session.begin()
    );

    std::copy_n(
        packet.prefix.begin()+80,
        value.identity.model.size(),
        value.identity.model.begin()
    );

    rw::check(
        encode(value)==packet,
        "Noncanonical bound resident command"
    );

    return value;
}

inline Packet encode_reply(
    const Envelope& expected,
    const rw::Reply& reply
) {

    rw::check(
        reply.used<=
            expected.reservation.resources.memory_bytes,
        "Bound resident reply exceeds reserved capacity"
    );

    return {
        prefix(expected,true),
        rw::encode_reply(expected.command,reply)
    };
}

inline rw::Reply decode_reply(
    const Packet& packet,
    const Envelope& expected
) {

    rw::check(
        packet.prefix==prefix(expected,true),
        "Bound resident reply ownership mismatch"
    );

    const auto reply=rw::decode_reply(
        packet.resident,expected.command
    );

    rw::check(
        encode_reply(expected,reply)==packet,
        "Noncanonical bound resident reply"
    );

    return reply;
}

// Serialized connection-local state. The transport must
// keep exactly one Guard per authenticated durable peer.
// Ambiguous dispatch or reply loss requires fail() and
// connection closure, never a speculative retry.
class Guard final {

public:

    Guard(
        fl::Connection owner,
        std::uint64_t incarnation,
        protocol::ModelDigest model
    ) :
        owner_(owner),
        incarnation_(incarnation),
        model_(model) {

        rw::check(
            fl::nonzero(owner.device) &&
            owner.epoch>0 &&
            incarnation>0 &&
            rw::nonzero(model),
            "Invalid bound connection identity"
        );
    }

    Guard(const Guard&)=delete;
    Guard& operator=(const Guard&)=delete;

    void verify(const Envelope& value) const {

        validate(value);

        rw::check(
            !failed_ &&
            phase_!=Phase::finished &&
            sequence_<
                std::numeric_limits<std::uint64_t>::max() &&
            value.incarnation==incarnation_ &&
            value.reservation.owner==owner_ &&
            value.identity.model==model_ &&
            value.command.sequence==sequence_+1,
            "Obsolete bound connection or command sequence"
        );

        if (bound_) {

            rw::check(
                bound_->identity==value.identity &&
                bound_->reservation==value.reservation &&
                bound_->stage==value.stage,
                "Bound connection ownership changed"
            );
        }

        const auto& command=value.command;

        switch (command.kind) {

            case rw::Kind::load:

                rw::check(
                    phase_==Phase::empty,
                    "Duplicate bound model load"
                );

                break;

            case rw::Kind::open:

                rw::check(
                    phase_==Phase::loaded,
                    "Invalid bound session open"
                );

                break;

            case rw::Kind::execute:

                rw::check(
                    phase_==Phase::opened &&
                    command.serial==session_serial_ &&
                    command.argument==position_,
                    "Invalid bound execution position or serial"
                );

                break;

            case rw::Kind::close:

                rw::check(
                    phase_==Phase::opened &&
                    command.serial==session_serial_,
                    "Invalid bound session close"
                );

                break;

            case rw::Kind::unload:

                rw::check(
                    phase_==Phase::closed ||
                    phase_==Phase::loaded,
                    "Bound model still has an active session"
                );

                break;
        }
    }

    void complete(
        const Envelope& value,
        const rw::Reply& reply
    ) {

        try {

            verify(value);

            rw::check(
                !reply.denied &&
                reply.used<=
                    value.reservation.resources.memory_bytes,
                "Bound operation denied or over budget"
            );

            switch (value.command.kind) {

                case rw::Kind::load:

                    rw::check(
                        reply.result>0 &&
                        reply.result<=reply.used,
                        "Invalid bound model load result"
                    );

                    bound_=value;
                    phase_=Phase::loaded;

                    break;

                case rw::Kind::open:

                    rw::check(
                        reply.result>0,
                        "Invalid bound session serial"
                    );

                    session_serial_=reply.result;
                    position_=0;
                    phase_=Phase::opened;

                    break;

                case rw::Kind::execute:

                    rw::check(
                        reply.result==
                            value.command.argument+
                            value.command.extra,
                        "Invalid bound execution acknowledgement"
                    );

                    position_=reply.result;

                    break;

                case rw::Kind::close:

                    rw::check(
                        reply.result==0,
                        "Invalid bound close acknowledgement"
                    );

                    phase_=Phase::closed;

                    break;

                case rw::Kind::unload:

                    rw::check(
                        reply.result==0 &&
                        reply.used==0,
                        "Invalid bound unload acknowledgement"
                    );

                    phase_=Phase::finished;

                    break;
            }

            sequence_=value.command.sequence;

        } catch (...) {

            fail();
            throw;
        }
    }

    void fail() noexcept {
        failed_=true;
    }

    bool failed() const noexcept {
        return failed_;
    }

    std::uint64_t position() const noexcept {
        return position_;
    }

private:

    enum class Phase {
        empty,loaded,opened,closed,finished
    };

    const fl::Connection owner_;
    const std::uint64_t incarnation_;
    const protocol::ModelDigest model_;

    std::optional<Envelope> bound_;

    Phase phase_=Phase::empty;

    std::uint64_t sequence_=0;
    std::uint64_t session_serial_=0;
    std::uint64_t position_=0;

    bool failed_=false;
};

} // namespace brainkoala::distributed::bound_resident_wire
