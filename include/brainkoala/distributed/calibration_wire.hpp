#pragma once

#include "brainkoala/distributed/resident_wire.hpp"

namespace brainkoala::distributed::calibration_wire {

namespace rw=resident_wire;
namespace fl=fleet;
namespace bp=protocol;
namespace reg=registration;

using Record=rw::Record;
using Byte=rw::Byte;

inline constexpr std::uint64_t stage_count=3;
inline constexpr std::uint64_t round_commands=8;

inline constexpr std::uint64_t maximum_commands=
    stage_count*round_commands;

inline constexpr std::uint64_t maximum_local_us=60000000;

struct Command final {

    fl::Connection owner{};
    bp::ModelDigest model{};

    std::uint64_t sequence=0;
    std::uint64_t stage=0;
    std::uint64_t reservation=0;

    bool operator==(const Command&) const=default;
};

struct Reply final {

    std::uint64_t result=0;
    std::uint64_t used=0;

    // Authenticated worker report, not trusted proof of work.
    std::uint64_t local_forward_us=0;

    bool operator==(const Reply&) const=default;
};

inline std::uint64_t phase(std::uint64_t sequence) {

    rw::check(
        sequence>0 &&
        sequence<=maximum_commands,
        "Calibration sequence outside permitted range"
    );

    return (sequence-1)%round_commands+1;
}

inline bool executes(std::uint64_t sequence) {

    const auto value=phase(sequence);

    return value>=3 && value<=6;
}

inline bool is_record(const Record& bytes) noexcept {

    return
        bytes[0]==Byte{'B'} &&
        bytes[1]==Byte{'K'} &&
        bytes[2]==Byte{'C'} &&
        bytes[3]==Byte{'1'};
}

inline Record encode(const Command& c) {

    rw::check(
        fl::nonzero(c.owner.device) &&
        c.owner.epoch>0 &&
        c.model!=bp::ModelDigest{} &&
        c.stage<stage_count &&
        c.reservation>0,
        "Invalid calibration identity or reservation binding"
    );

    Record result{};

    result[0]=Byte{'B'};
    result[1]=Byte{'K'};
    result[2]=Byte{'C'};
    result[3]=Byte{'1'};

    result[4]=static_cast<Byte>(phase(c.sequence));
    result[5]=Byte{1};

    std::copy(
        c.owner.device.begin(),
        c.owner.device.end(),
        result.begin()+8
    );

    reg::detail::put(result,24,8,c.owner.epoch);
    reg::detail::put(result,32,8,c.sequence);

    std::copy(
        c.model.begin(),
        c.model.end(),
        result.begin()+40
    );

    reg::detail::put(result,72,8,c.stage);
    reg::detail::put(result,80,8,c.reservation);

    return result;
}

inline Command decode(const Record& raw) {

    Command c{};

    std::copy_n(
        raw.begin()+8,
        c.owner.device.size(),
        c.owner.device.begin()
    );

    c.owner.epoch=reg::detail::get(raw,24,8);
    c.sequence=reg::detail::get(raw,32,8);

    std::copy_n(
        raw.begin()+40,
        c.model.size(),
        c.model.begin()
    );

    c.stage=reg::detail::get(raw,72,8);
    c.reservation=reg::detail::get(raw,80,8);

    rw::check(
        encode(c)==raw,
        "Noncanonical calibration command"
    );

    return c;
}

inline Record encode_reply(
    const Command& c,
    const Reply& reply
) {

    auto result=encode(c);

    const auto p=phase(c.sequence);

    rw::check(
        reply.used<=reg::stage_memory[c.stage],
        "Calibration exceeded reserved memory"
    );

    if (p==1) {

        rw::check(
            reply.result>0 &&
            reply.result==reply.used,
            "Invalid calibration load acknowledgement"
        );

    } else if (p==2) {

        rw::check(
            reply.result==1,
            "Invalid calibration session acknowledgement"
        );

    } else if (executes(c.sequence)) {

        rw::check(
            reply.result==p-2 &&
            reply.local_forward_us>0 &&
            reply.local_forward_us<=maximum_local_us,
            "Invalid calibration execution acknowledgement"
        );

    } else {

        rw::check(
            reply.result==0,
            "Invalid calibration cleanup acknowledgement"
        );
    }

    if (!executes(c.sequence)) {

        rw::check(
            reply.local_forward_us==0,
            "Unexpected calibration timing"
        );
    }

    if (p==8) {

        rw::check(
            reply.used==0,
            "Calibration unload retained memory"
        );
    }

    result[4]=static_cast<Byte>(p|128U);

    reg::detail::put(result,88,8,reply.result);
    reg::detail::put(result,96,8,reply.used);
    reg::detail::put(result,104,8,reply.local_forward_us);

    return result;
}

inline Reply decode_reply(
    const Record& raw,
    const Command& expected
) {

    const Reply reply{
        reg::detail::get(raw,88,8),
        reg::detail::get(raw,96,8),
        reg::detail::get(raw,104,8)
    };

    rw::check(
        encode_reply(expected,reply)==raw,
        "Calibration acknowledgement binding mismatch"
    );

    return reply;
}

// At most one bounded round per compatible partition
// during an authenticated connection epoch.
//
// A round cannot change its stage or reservation serial.
// An invalid or interrupted round terminates the connection.
class State final {

public:

    bool active() const noexcept {

        return (next_-1)%round_commands!=0;
    }

    void require(const Command& c) const {

        (void)encode(c);

        rw::check(
            c.sequence==next_,
            "Calibration command sequence mismatch"
        );

        if (phase(c.sequence)==1) {

            rw::check(
                !active() &&
                (completed_&(1ULL<<c.stage))==0 &&
                c.reservation>reservation_,
                "Repeated or obsolete calibration round"
            );

        } else {

            rw::check(
                active() &&
                c.stage==stage_ &&
                c.reservation==reservation_,
                "Calibration round binding changed"
            );
        }
    }

    void commit(const Command& c) {

        require(c);

        const auto p=phase(c.sequence);

        if (p==1) {

            stage_=c.stage;
            reservation_=c.reservation;
        }

        if (p==round_commands) {

            completed_|=1ULL<<stage_;
        }

        ++next_;
    }

private:

    std::uint64_t next_=1;
    std::uint64_t stage_=0;
    std::uint64_t reservation_=0;
    std::uint64_t completed_=0;
};

// Translate a bounded calibration round to the existing
// resident neural execution implementation.
//
// Calibration owns a separate temporary Executor and
// separate session namespace. Ordinary BKA1 records
// and resident session sequences remain unchanged.
inline rw::Command resident_command(const Command& c) {

    (void)encode(c);

    const auto p=phase(c.sequence);

    rw::Command result{};

    result.device=c.owner.device;
    result.epoch=c.owner.epoch;
    result.model=c.model;
    result.sequence=p;

    if (p==1) {

        result.kind=rw::Kind::load;
        result.argument=c.stage;
        result.extra=reg::stage_memory[c.stage];

    } else if (p==8) {

        result.kind=rw::Kind::unload;

    } else {

        result.request[0]=Byte{201};
        result.request[1]=static_cast<Byte>(c.stage+1);

        result.session[0]=Byte{202};
        result.session[1]=static_cast<Byte>(c.stage+1);

        if (p==2) {

            result.kind=rw::Kind::open;
            result.argument=128;

        } else if (p==7) {

            result.kind=rw::Kind::close;
            result.serial=1;

        } else {

            result.kind=rw::Kind::execute;
            result.serial=1;
            result.argument=p-3;
            result.extra=1;
        }
    }

    rw::validate(result);

    return result;
}

} // namespace brainkoala::distributed::calibration_wire
