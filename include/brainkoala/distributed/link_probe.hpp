#pragma once

#include "brainkoala/distributed/fleet_control.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace brainkoala::distributed::link_probe {

namespace fc=fleet_control;
namespace fl=fleet;
namespace bp=protocol;
namespace reg=registration;

using Record=fc::Record;
using Byte=bp::Byte;

inline constexpr std::size_t block_bytes=4096;

inline constexpr std::size_t payload_bytes=
    64*1024;

inline constexpr std::uint64_t maximum_samples=64;

inline constexpr std::uint64_t maximum_commands=
    maximum_samples*3;

inline constexpr std::array<Byte,4> magic{
    static_cast<Byte>('B'),
    static_cast<Byte>('K'),
    static_cast<Byte>('Q'),
    static_cast<Byte>('1')
};

enum class Phase : unsigned {

    ping=1,
    upload=2,
    download=3
};

inline Phase phase(std::uint64_t sequence) {

    fc::guard(
        sequence>0 &&
        sequence<=maximum_commands,
        "Probe sequence outside permitted range"
    );

    return static_cast<Phase>(
        (sequence-1)%3+1
    );
}

inline bool is_probe(const Record& bytes) noexcept {

    return std::equal(
        magic.begin(),magic.end(),
        bytes.begin()
    );
}

// The payload length is fixed by the protocol. No remotely
// supplied allocation size or arbitrary operation is accepted.
inline Record encode(
    const fl::Connection& owner,
    const bp::ModelDigest& model,
    std::uint64_t sequence,
    bool acknowledgement=false
) {

    fc::guard(
        fl::nonzero(owner.device) &&
        owner.epoch>0 &&
        model!=bp::ModelDigest{},
        "Invalid probe identity or model binding"
    );

    Record result{};

    std::copy(
        magic.begin(),magic.end(),
        result.begin()
    );

    result[4]=static_cast<Byte>(phase(sequence));

    result[5]=static_cast<Byte>(
        acknowledgement ? 1U : 0U
    );

    std::copy(
        owner.device.begin(),owner.device.end(),
        result.begin()+8
    );

    reg::detail::put(result,24,8,owner.epoch);
    reg::detail::put(result,32,8,sequence);

    std::copy(
        model.begin(),model.end(),
        result.begin()+40
    );

    return result;
}

inline void require_request(
    const Record& raw,
    const fl::Connection& owner,
    const bp::ModelDigest& model,
    std::uint64_t expected
) {

    fc::guard(
        raw==encode(owner,model,expected),
        "Probe binding or sequence mismatch"
    );
}

inline void require_acknowledgement(
    const Record& raw,
    const fl::Connection& owner,
    const bp::ModelDigest& model,
    std::uint64_t expected
) {

    fc::guard(
        raw==encode(owner,model,expected,true),
        "Probe acknowledgement mismatch"
    );
}

// Deterministic measurement bytes, not a cryptographic
// challenge or evidence of honest neural computation.
inline std::array<Byte,block_bytes> block(
    std::uint64_t sequence,
    std::size_t offset
) {

    (void)phase(sequence);

    fc::guard(
        offset<payload_bytes &&
        offset%block_bytes==0,
        "Invalid probe payload offset"
    );

    std::array<Byte,block_bytes> result{};

    for (std::size_t i=0;i<result.size();++i) {

        result[i]=static_cast<Byte>(
            (sequence*31+offset+i)%251
        );
    }

    return result;
}

} // namespace brainkoala::distributed::link_probe
