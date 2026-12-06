#pragma once

#include "brainkoala/distributed/resident_generation.hpp"
#include "brainkoala/protocol/frame.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <tuple>
#include <variant>

namespace brainkoala::distributed::execution_journal {

namespace bp=brainkoala::protocol;
namespace bc=brainkoala::core;
namespace rg=resident_generation;

using Byte=std::byte;
using Digest=bp::ModelDigest;

inline constexpr std::size_t maximum_executions=64;
inline constexpr std::uint64_t maximum_records=65536;
inline constexpr std::size_t prompt_capacity=
    rg::context_capacity-1;

// BKJ1 is an internal, versioned payload format.
// Filesystem framing, checksums and durable publication
// belong to the separate storage layer.
inline constexpr std::size_t record_bytes=648;

using RecordBytes=std::array<Byte,record_bytes>;

static_assert(std::tuple_size_v<bp::Identifier> == 16);
static_assert(std::tuple_size_v<Digest> == 32);
static_assert(sizeof(double)==sizeof(std::uint64_t));
static_assert(std::numeric_limits<double>::is_iec559);
static_assert(136+prompt_capacity*4<=record_bytes);

inline void require(bool valid,const char* message) {
    if (!valid) {
        throw std::invalid_argument(message);
    }
}

template<class Bytes>
inline bool nonzero(const Bytes& bytes) noexcept {
    return std::any_of(
        bytes.begin(),bytes.end(),
        [](Byte value) {
            return value!=Byte{0};
        }
    );
}

struct Identity final {
    bp::Identifier request{};
    bp::Identifier session{};
    Digest model{};

    bool operator==(const Identity&) const=default;
};

// These are execution identities, not account IDs
// or persistent conversation identifiers.
inline bool valid_identity(const Identity& identity) {
    return nonzero(identity.request) &&
           nonzero(identity.session) &&
           nonzero(identity.model);
}

struct Restart final {};

struct Begin final {
    bc::SamplingConfig sampling{};
    std::uint64_t seed=0;
    std::uint32_t output_limit=0;
    std::uint32_t eos=0;

    std::uint32_t prompt_count=0;

    // Replay uses the original deterministic prefill
    // chunk width, except for the final shorter chunk.
    std::uint32_t prefill_rows=0;

    std::array<std::uint32_t,prompt_capacity> prompt{};
};

struct Ready final {
    std::uint32_t position=0;
    std::uint64_t sampler_state=0;
    Digest logits_digest{};
};

struct Commit final {
    std::uint32_t index=0;
    std::uint32_t position=0;
    std::uint32_t token=0;
    std::uint64_t sampler_before=0;
    std::uint64_t sampler_after=0;

    // Digest of the next validated vocabulary logit row.
    // The authenticated execution layer must provide it.
    Digest logits_digest{};
};

enum class StopReason : std::uint8_t {
    cancelled=1,
    failed=2
};

struct Stop final {
    StopReason reason=StopReason::cancelled;
};

using Payload=std::variant<
    Restart,Begin,Ready,Commit,Stop
>;

struct Record final {
    std::uint64_t sequence=0;
    std::uint64_t incarnation=0;
    Identity identity{};
    Payload payload{};
};

inline void validate(const Begin& begin) {

    require(
        begin.prompt_count>0 &&
        begin.prompt_count<=prompt_capacity &&
        begin.output_limit>0 &&
        begin.output_limit<=rg::maximum_output &&
        begin.eos<rg::vocabulary &&
        begin.prefill_rows>0 &&
        begin.prefill_rows<=8 &&
        begin.sampling.top_k<=rg::vocabulary,
        "Invalid journal execution limits"
    );

    bc::validate_sampling(
        begin.sampling,rg::vocabulary
    );

    for (std::size_t i=0;i<begin.prompt.size();++i) {
        require(
            i<begin.prompt_count
                ? begin.prompt[i]<rg::vocabulary
                : begin.prompt[i]==0,
            "Invalid or noncanonical journal prompt"
        );
    }
}

inline void validate(const Record& record) {

    require(
        record.sequence>0 &&
        record.sequence<=maximum_records &&
        record.incarnation>0 &&
        record.incarnation<=record.sequence,
        "Invalid journal record sequence"
    );

    if (std::holds_alternative<Restart>(record.payload)) {
        require(
            record.identity==Identity{},
            "Unexpected restart execution identity"
        );
        return;
    }

    require(
        valid_identity(record.identity),
        "Missing journal execution identity"
    );

    if (const auto* begin=
            std::get_if<Begin>(&record.payload)) {

        validate(*begin);

    } else if (const auto* ready=
                   std::get_if<Ready>(&record.payload)) {

        require(
            ready->position>0 &&
            ready->position<rg::context_capacity &&
            nonzero(ready->logits_digest),
            "Invalid journal ready record"
        );

    } else if (const auto* commit=
                   std::get_if<Commit>(&record.payload)) {

        require(
            commit->index<rg::maximum_output &&
            commit->position>0 &&
            commit->position<rg::context_capacity &&
            commit->token<rg::vocabulary &&
            nonzero(commit->logits_digest),
            "Invalid journal token commitment"
        );

    } else {

        const auto& stop=std::get<Stop>(record.payload);

        require(
            stop.reason==StopReason::cancelled ||
            stop.reason==StopReason::failed,
            "Invalid journal stop reason"
        );
    }
}

namespace detail {

inline void put(
    RecordBytes& bytes,
    std::size_t offset,
    std::size_t width,
    std::uint64_t value
) {
    for (std::size_t i=0;i<width;++i) {
        bytes[offset+width-1-i]=
            static_cast<Byte>(value&0xffU);
        value>>=8U;
    }
}

inline std::uint64_t get(
    const RecordBytes& bytes,
    std::size_t offset,
    std::size_t width
) {
    std::uint64_t value=0;

    for (std::size_t i=0;i<width;++i) {
        value=(value<<8U) |
            std::to_integer<std::uint64_t>(
                bytes[offset+i]
            );
    }

    return value;
}

inline std::uint32_t get32(
    const RecordBytes& bytes,
    std::size_t offset
) {
    return static_cast<std::uint32_t>(
        get(bytes,offset,4)
    );
}

template<class Array>
inline void write_array(
    RecordBytes& bytes,
    std::size_t offset,
    const Array& value
) {
    std::copy(
        value.begin(),value.end(),
        bytes.begin()+offset
    );
}

template<class Array>
inline void read_array(
    const RecordBytes& bytes,
    std::size_t offset,
    Array& value
) {
    std::copy_n(
        bytes.begin()+offset,value.size(),
        value.begin()
    );
}

} // namespace detail

inline RecordBytes encode(const Record& record) {

    validate(record);

    RecordBytes bytes{};

    bytes[0]=Byte{'B'};
    bytes[1]=Byte{'K'};
    bytes[2]=Byte{'J'};
    bytes[3]=Byte{'1'};
    bytes[4]=static_cast<Byte>(
        record.payload.index()+1
    );
    bytes[5]=Byte{1};

    detail::put(bytes,8,8,record.sequence);
    detail::put(bytes,16,8,record.incarnation);

    detail::write_array(
        bytes,24,record.identity.request
    );
    detail::write_array(
        bytes,40,record.identity.session
    );
    detail::write_array(
        bytes,56,record.identity.model
    );

    if (const auto* begin=
            std::get_if<Begin>(&record.payload)) {

        detail::put(bytes,88,8,begin->seed);
        detail::put(
            bytes,96,8,
            std::bit_cast<std::uint64_t>(
                begin->sampling.temperature
            )
        );
        detail::put(
            bytes,104,8,
            begin->sampling.top_k
        );
        detail::put(
            bytes,112,8,
            std::bit_cast<std::uint64_t>(
                begin->sampling.top_p
            )
        );
        detail::put(bytes,120,4,begin->output_limit);
        detail::put(bytes,124,4,begin->eos);
        detail::put(bytes,128,4,begin->prompt_count);
        detail::put(bytes,132,4,begin->prefill_rows);

        for (std::size_t i=0;i<begin->prompt.size();++i) {
            detail::put(
                bytes,136+i*4,4,begin->prompt[i]
            );
        }

    } else if (const auto* ready=
                   std::get_if<Ready>(&record.payload)) {

        detail::put(bytes,88,4,ready->position);
        detail::put(bytes,92,8,ready->sampler_state);
        detail::write_array(
            bytes,100,ready->logits_digest
        );

    } else if (const auto* commit=
                   std::get_if<Commit>(&record.payload)) {

        detail::put(bytes,88,4,commit->index);
        detail::put(bytes,92,4,commit->position);
        detail::put(bytes,96,4,commit->token);
        detail::put(bytes,100,8,commit->sampler_before);
        detail::put(bytes,108,8,commit->sampler_after);

        detail::write_array(
            bytes,116,commit->logits_digest
        );

    } else if (const auto* stop=
                   std::get_if<Stop>(&record.payload)) {

        bytes[88]=static_cast<Byte>(stop->reason);
    }

    return bytes;
}

inline Record decode(const RecordBytes& bytes) {

    Record record{};

    record.sequence=detail::get(bytes,8,8);
    record.incarnation=detail::get(bytes,16,8);

    detail::read_array(
        bytes,24,record.identity.request
    );
    detail::read_array(
        bytes,40,record.identity.session
    );
    detail::read_array(
        bytes,56,record.identity.model
    );

    switch (std::to_integer<unsigned>(bytes[4])) {

        case 1:
            record.payload=Restart{};
            break;

        case 2: {
            Begin begin{};

            begin.seed=detail::get(bytes,88,8);

            begin.sampling.temperature=
                std::bit_cast<double>(
                    detail::get(bytes,96,8)
                );

            const auto top_k=detail::get(bytes,104,8);

            require(
                top_k<=rg::vocabulary,
                "Invalid encoded top-k"
            );

            begin.sampling.top_k=
                static_cast<std::size_t>(top_k);

            begin.sampling.top_p=
                std::bit_cast<double>(
                    detail::get(bytes,112,8)
                );

            begin.output_limit=detail::get32(bytes,120);
            begin.eos=detail::get32(bytes,124);
            begin.prompt_count=detail::get32(bytes,128);
            begin.prefill_rows=detail::get32(bytes,132);

            for (std::size_t i=0;i<begin.prompt.size();++i) {
                begin.prompt[i]=
                    detail::get32(bytes,136+i*4);
            }

            record.payload=begin;
            break;
        }

        case 3: {
            Ready ready{};

            ready.position=detail::get32(bytes,88);
            ready.sampler_state=detail::get(bytes,92,8);

            detail::read_array(
                bytes,100,ready.logits_digest
            );

            record.payload=ready;
            break;
        }

        case 4: {
            Commit commit{};

            commit.index=detail::get32(bytes,88);
            commit.position=detail::get32(bytes,92);
            commit.token=detail::get32(bytes,96);
            commit.sampler_before=detail::get(bytes,100,8);
            commit.sampler_after=detail::get(bytes,108,8);

            detail::read_array(
                bytes,116,commit.logits_digest
            );

            record.payload=commit;
            break;
        }

        case 5:
            record.payload=Stop{
                static_cast<StopReason>(
                    std::to_integer<unsigned>(bytes[88])
                )
            };
            break;

        default:
            throw std::invalid_argument(
                "Unknown journal record type"
            );
    }

    // Reject invalid magic, version, reserved fields
    // and noncanonical payload encodings.
    require(
        encode(record)==bytes,
        "Noncanonical journal record"
    );

    return record;
}

enum class Phase {
    needs_replay,
    ready,
    eos,
    output_limit,
    context_limit,
    cancelled,
    failed
};

struct Execution final {
    Identity identity{};
    Begin specification{};

    Phase phase=Phase::needs_replay;

    std::uint64_t sampler_state=0;
    Digest logits_digest{};

    std::uint32_t output_count=0;

    std::array<
        std::uint32_t,rg::maximum_output
    > output{};

    // Replay target, not a claim that remote KV caches
    // currently contain this prefix.
    std::uint32_t position() const noexcept {
        return specification.prompt_count+output_count;
    }

    bool terminal() const noexcept {
        return phase!=Phase::needs_replay &&
               phase!=Phase::ready;
    }

    std::span<const std::uint32_t>
    committed_output() const noexcept {
        return std::span(output).first(output_count);
    }
};

// Deterministic bounded journal reducer.
//
// This object does not itself persist bytes or authorize
// worker operations. A future exclusively owned storage
// layer must validate and durably append each transition
// before exposing it as committed controller state.
//
// Calls must be serialized by that owning layer.
class State final {

public:

    std::uint64_t sequence() const noexcept {
        return sequence_;
    }

    std::uint64_t incarnation() const noexcept {
        return incarnation_;
    }

    std::size_t size() const noexcept {
        return count_;
    }

    const Execution& get(const Identity& identity) const {

        const auto index=find(identity);

        require(
            index<count_,
            "Unknown journal execution identity"
        );

        return executions_[index];
    }

    void apply(const Record& record) {

        validate(record);

        require(
            sequence_<maximum_records &&
            record.sequence==sequence_+1,
            "Duplicate, skipped or exhausted journal sequence"
        );

        if (std::holds_alternative<Restart>(record.payload)) {

            require(
                record.incarnation==incarnation_+1,
                "Invalid controller incarnation transition"
            );

            for (std::size_t i=0;i<count_;++i) {
                if (!executions_[i].terminal()) {
                    executions_[i].phase=Phase::needs_replay;
                }
            }

            incarnation_=record.incarnation;
            sequence_=record.sequence;
            return;
        }

        require(
            incarnation_>0 &&
            record.incarnation==incarnation_,
            "Stale or unknown controller incarnation"
        );

        if (const auto* begin=
                std::get_if<Begin>(&record.payload)) {

            require(
                count_<maximum_executions,
                "Journal execution capacity exhausted"
            );

            for (std::size_t i=0;i<count_;++i) {

                const auto& identity=executions_[i].identity;

                require(
                    identity.request!=record.identity.request &&
                    identity.session!=record.identity.session,
                    "Duplicate execution identity"
                );
            }

            Execution execution{};

            execution.identity=record.identity;
            execution.specification=*begin;
            execution.sampler_state=begin->seed;

            executions_[count_]=execution;
            ++count_;

        } else {

            const auto index=find(record.identity);

            require(
                index<count_,
                "Unknown journal execution identity"
            );

            auto& execution=executions_[index];

            require(
                !execution.terminal(),
                "Terminal journal execution cannot resume"
            );

            if (const auto* ready=
                    std::get_if<Ready>(&record.payload)) {

                require(
                    execution.phase==Phase::needs_replay &&
                    ready->position==execution.position() &&
                    ready->sampler_state==
                        execution.sampler_state,
                    "Invalid reconstructed execution boundary"
                );

                require(
                    !nonzero(execution.logits_digest) ||
                    ready->logits_digest==
                        execution.logits_digest,
                    "Reconstructed logits digest mismatch"
                );

                execution.logits_digest=ready->logits_digest;
                execution.phase=Phase::ready;

            } else if (const auto* commit=
                           std::get_if<Commit>(&record.payload)) {

                require(
                    execution.phase==Phase::ready &&
                    commit->index==execution.output_count &&
                    commit->position==execution.position() &&
                    commit->sampler_before==
                        execution.sampler_state &&
                    execution.output_count<
                        execution.specification.output_limit &&
                    execution.position()<rg::context_capacity,
                    "Invalid or duplicate token commitment"
                );

                require(
                    execution.specification.sampling.temperature!=0.0 ||
                    commit->sampler_before==commit->sampler_after,
                    "Greedy sampling unexpectedly changed state"
                );

                // All potentially rejecting validation precedes
                // the fixed-size, nonallocating state changes.
                execution.output[execution.output_count]=
                    commit->token;

                ++execution.output_count;

                execution.sampler_state=commit->sampler_after;
                execution.logits_digest=commit->logits_digest;

                if (commit->token==execution.specification.eos) {

                    execution.phase=Phase::eos;

                } else if (
                    execution.output_count==
                    execution.specification.output_limit
                ) {

                    execution.phase=Phase::output_limit;

                } else if (
                    execution.position()==rg::context_capacity
                ) {

                    execution.phase=Phase::context_limit;
                }

            } else {

                const auto& stop=std::get<Stop>(record.payload);

                execution.phase=
                    stop.reason==StopReason::cancelled
                    ? Phase::cancelled
                    : Phase::failed;
            }
        }

        sequence_=record.sequence;
    }

private:

    std::size_t find(const Identity& identity) const noexcept {

        for (std::size_t i=0;i<count_;++i) {
            if (executions_[i].identity==identity) {
                return i;
            }
        }

        return count_;
    }

    std::array<Execution,maximum_executions> executions_{};

    std::size_t count_=0;
    std::uint64_t sequence_=0;
    std::uint64_t incarnation_=0;
};

} // namespace brainkoala::distributed::execution_journal
