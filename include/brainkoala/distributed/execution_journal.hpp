#pragma once

#include "brainkoala/distributed/resident_generation.hpp"
#include "brainkoala/distributed/fleet.hpp"
#include "brainkoala/protocol/frame.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <tuple>
#include <variant>

namespace brainkoala::distributed::execution_journal {

namespace bp=brainkoala::protocol;
namespace bc=brainkoala::core;
namespace rg=resident_generation;
namespace fl=fleet;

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

struct FleetConnected final {
    fl::Enrollment enrollment{};
    std::uint64_t epoch=0;
};

struct FleetReserved final {
    std::uint32_t count=0;

    std::array<
        fl::Reservation,fl::maximum_durable_group
    > reservations{};
};

struct FleetPromoted final {
    fl::Reservation previous{};
    fl::Reservation replacement{};
};

struct FleetStopped final {
    fl::Reservation reservation{};
};

// Record type 10 binds an entire resource ticket to
// one execution identity and one model partition.
struct BindReservation final {
    fl::Reservation reservation{};
    std::uint32_t stage=0;
};

inline constexpr std::uint32_t execution_stages=3;

using Payload=std::variant<
    Restart,Begin,Ready,Commit,Stop,
    FleetConnected,FleetReserved,FleetPromoted,FleetStopped,
    BindReservation
>;

inline bool is_fleet_payload(const Payload& payload) noexcept {
    return payload.index()>=5 && payload.index()<=8;
}

inline bool valid_ticket(const fl::Reservation& ticket) {

    return fl::nonzero(ticket.owner.device) &&
           ticket.owner.epoch>0 &&
           ticket.serial>0 &&
           fl::positive(ticket.resources) &&
           fl::bounded(ticket.resources) &&
           (
               ticket.allocation==fl::Allocation::active ||
               ticket.allocation==fl::Allocation::standby
           );
}

inline void validate_fleet(const Payload& payload) {

    if (const auto* connection=
            std::get_if<FleetConnected>(&payload)) {

        const auto& e=connection->enrollment;

        require(
            fl::nonzero(e.device) &&
            fl::nonzero(e.domain) &&
            fl::positive(e.domain_limit) &&
            fl::bounded(e.domain_limit) &&
            connection->epoch>0,
            "Invalid durable fleet connection"
        );

    } else if (const auto* group=
                   std::get_if<FleetReserved>(&payload)) {

        require(
            group->count>0 &&
            group->count<=fl::maximum_durable_group,
            "Invalid durable reservation group size"
        );

        for (std::size_t i=0;i<group->reservations.size();++i) {

            require(
                i<group->count
                    ? valid_ticket(group->reservations[i])
                    : group->reservations[i]==fl::Reservation{},
                "Invalid durable group ticket"
            );
        }

    } else if (const auto* promotion=
                   std::get_if<FleetPromoted>(&payload)) {

        require(
            valid_ticket(promotion->previous) &&
            valid_ticket(promotion->replacement),
            "Invalid durable promotion ticket"
        );

    } else {

        require(
            valid_ticket(
                std::get<FleetStopped>(payload).reservation
            ),
            "Invalid durable cleanup ticket"
        );
    }
}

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

    if (is_fleet_payload(record.payload)) {

        require(
            record.identity==Identity{},
            "Unexpected fleet record execution identity"
        );

        validate_fleet(record.payload);
        return;
    }

    require(
        valid_identity(record.identity),
        "Missing journal execution identity"
    );

    if (const auto* begin=
            std::get_if<Begin>(&record.payload)) {

        validate(*begin);

    } else if (const auto* binding=
                   std::get_if<BindReservation>(&record.payload)) {

        require(
            valid_ticket(binding->reservation) &&
            binding->stage<execution_stages,
            "Invalid durable execution binding"
        );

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

// Canonical 56-byte reservation ticket.
inline void write_ticket(
    RecordBytes& bytes,
    std::size_t offset,
    const fl::Reservation& ticket
) {

    write_array(bytes,offset,ticket.owner.device);
    put(bytes,offset+16,8,ticket.owner.epoch);
    put(bytes,offset+24,8,ticket.serial);
    put(bytes,offset+32,8,ticket.resources.memory_bytes);
    put(bytes,offset+40,8,ticket.resources.cpu_threads);

    bytes[offset+48]=
        ticket.allocation==fl::Allocation::standby
        ? Byte{1} : Byte{0};
}

inline fl::Reservation read_ticket(
    const RecordBytes& bytes,
    std::size_t offset
) {

    fl::Reservation ticket{};

    read_array(bytes,offset,ticket.owner.device);

    ticket.owner.epoch=get(bytes,offset+16,8);
    ticket.serial=get(bytes,offset+24,8);
    ticket.resources.memory_bytes=get(bytes,offset+32,8);
    ticket.resources.cpu_threads=get(bytes,offset+40,8);

    const auto role=std::to_integer<unsigned>(
        bytes[offset+48]
    );

    require(role<=1,"Invalid encoded reservation role");

    ticket.allocation=
        role==1
        ? fl::Allocation::standby
        : fl::Allocation::active;

    return ticket;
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

    } else if (const auto* connection=
                   std::get_if<FleetConnected>(&record.payload)) {

        const auto& e=connection->enrollment;

        detail::write_array(bytes,88,e.device);
        detail::write_array(bytes,104,e.domain);

        detail::put(bytes,120,8,e.domain_limit.memory_bytes);
        detail::put(bytes,128,8,e.domain_limit.cpu_threads);
        detail::put(bytes,136,8,connection->epoch);

    } else if (const auto* group=
                   std::get_if<FleetReserved>(&record.payload)) {

        detail::put(bytes,88,4,group->count);

        for (std::size_t i=0;i<group->reservations.size();++i) {

            detail::write_ticket(
                bytes,92+i*56,group->reservations[i]
            );
        }

    } else if (const auto* promotion=
                   std::get_if<FleetPromoted>(&record.payload)) {

        detail::write_ticket(bytes,88,promotion->previous);
        detail::write_ticket(bytes,144,promotion->replacement);

    } else if (const auto* stopped=
                   std::get_if<FleetStopped>(&record.payload)) {

        detail::write_ticket(bytes,88,stopped->reservation);

    } else if (const auto* binding=
                   std::get_if<BindReservation>(&record.payload)) {

        detail::write_ticket(bytes,88,binding->reservation);
        detail::put(bytes,144,4,binding->stage);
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

        case 6: {

            FleetConnected connection{};

            detail::read_array(
                bytes,88,connection.enrollment.device
            );

            detail::read_array(
                bytes,104,connection.enrollment.domain
            );

            connection.enrollment.domain_limit.memory_bytes=
                detail::get(bytes,120,8);

            connection.enrollment.domain_limit.cpu_threads=
                detail::get(bytes,128,8);

            connection.epoch=detail::get(bytes,136,8);

            record.payload=connection;
            break;
        }

        case 7: {

            FleetReserved group{};

            group.count=detail::get32(bytes,88);

            for (std::size_t i=0;i<group.reservations.size();++i) {

                group.reservations[i]=detail::read_ticket(
                    bytes,92+i*56
                );
            }

            record.payload=group;
            break;
        }

        case 8:

            record.payload=FleetPromoted{
                detail::read_ticket(bytes,88),
                detail::read_ticket(bytes,144)
            };
            break;

        case 9:

            record.payload=FleetStopped{
                detail::read_ticket(bytes,88)
            };
            break;

        case 10:

            record.payload=BindReservation{
                detail::read_ticket(bytes,88),
                detail::get32(bytes,144)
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

struct BoundReservation final {

    Identity identity{};
    fl::Reservation reservation{};
    std::uint32_t stage=0;
    std::uint64_t incarnation=0;
    bool fenced=false;

    bool operator==(const BoundReservation&) const=default;
};

struct Execution final {
    Identity identity{};
    Begin specification{};

    Phase phase=Phase::needs_replay;

    // Sticky: once an execution uses durable ownership,
    // removal of all bindings cannot restore legacy mode.
    bool requires_bindings=false;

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

    fl::DurableSnapshot fleet_snapshot() const noexcept {
        auto result=fleet_state_;
        result.controller_incarnation=incarnation_;
        return result;
    }

    std::optional<BoundReservation> binding_for(
        const fl::Reservation& ticket
    ) const noexcept {

        for (std::size_t i=0;i<fleet_state_.count;++i) {

            const auto& entry=fleet_state_.entries[i];

            if (
                entry.reservation &&
                *entry.reservation==ticket
            ) {
                return bindings_[i];
            }
        }

        return std::nullopt;
    }

    // Persistent ownership predicate only. This does
    // not establish live consent, lease freshness,
    // transport authenticity or permission to execute.
    bool binding_current(
        const Identity& identity,
        const fl::Reservation& ticket,
        std::uint32_t stage
    ) const noexcept {

        const auto binding=binding_for(ticket);

        const auto index=find(identity);

        return binding &&
               !binding->fenced &&
               binding->identity==identity &&
               binding->stage==stage &&
               binding->incarnation==incarnation_ &&
               index<count_ &&
               !executions_[index].terminal();
    }

    bool active_route_complete(
        const Identity& identity
    ) const noexcept {

        std::array<bool,execution_stages> stages{};

        for (const auto& binding:bindings_) {

            if (
                binding &&
                binding->identity==identity &&
                binding->reservation.allocation==
                    fl::Allocation::active &&
                binding_current(
                    identity,
                    binding->reservation,
                    binding->stage
                )
            ) {
                stages[binding->stage]=true;
            }
        }

        return std::all_of(
            stages.begin(),stages.end(),
            [](bool present) { return present; }
        );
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

        if (is_fleet_payload(record.payload)) {

            apply_fleet(record.payload);

            sequence_=record.sequence;
            return;
        }

        if (const auto* binding=
                std::get_if<BindReservation>(&record.payload)) {

            apply_binding(record.identity,*binding);
            sequence_=record.sequence;
            return;
        }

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
                    (
                        !execution.requires_bindings ||
                        active_route_complete(execution.identity)
                    ) &&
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
                    (
                        !execution.requires_bindings ||
                        active_route_complete(execution.identity)
                    ) &&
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

    static fl::DurableEntry* find_entry(
        fl::DurableSnapshot& state,
        const fl::Id& id
    ) noexcept {

        for (std::size_t i=0;i<state.count;++i) {

            if (state.entries[i].enrollment.device==id) {
                return &state.entries[i];
            }
        }

        return nullptr;
    }

    void apply_binding(
        const Identity& identity,
        const BindReservation& binding
    ) {

        const auto index=find(identity);

        require(
            index<count_ && !executions_[index].terminal(),
            "Invalid execution for durable binding"
        );

        const auto& ticket=binding.reservation;

        const auto* entry=find_entry(
            fleet_state_,ticket.owner.device
        );

        require(
            entry &&
            entry->reservation &&
            *entry->reservation==ticket &&
            entry->connected_incarnation==incarnation_,
            "Binding does not match current durable ownership"
        );

        const auto slot=static_cast<std::size_t>(
            entry-fleet_state_.entries.data()
        );

        require(
            !bindings_[slot],
            "Reservation already assigned to an execution"
        );

        for (const auto& prior:bindings_) {

            if (
                !prior ||
                prior->identity!=identity ||
                prior->incarnation!=incarnation_ ||
                prior->fenced
            ) {
                continue;
            }

            const bool standby=
                ticket.allocation==fl::Allocation::standby;

            require(
                prior->reservation.allocation!=ticket.allocation ||
                (!standby && prior->stage!=binding.stage),
                "Duplicate active stage or standby binding"
            );
        }

        // Every rejecting check has completed.
        bindings_[slot]=BoundReservation{
            identity,ticket,binding.stage,incarnation_,false
        };

        auto& execution=executions_[index];

        if (
            !execution.requires_bindings ||
            ticket.allocation==fl::Allocation::active
        ) {
            execution.phase=Phase::needs_replay;
        }

        execution.requires_bindings=true;
    }

    void apply_fleet(const Payload& payload) {

        auto candidate=fleet_state_;
        auto candidate_bindings=bindings_;

        std::optional<std::size_t> replay_index;

        constexpr auto maximum_serial=
            std::numeric_limits<std::uint64_t>::max();

        if (const auto* connection=
                std::get_if<FleetConnected>(&payload)) {

            const auto& enrollment=connection->enrollment;

            auto* entry=find_entry(
                candidate,enrollment.device
            );

            if (entry) {

                require(
                    entry->enrollment==enrollment &&
                    !entry->reservation &&
                    entry->epoch<maximum_serial &&
                    connection->epoch==entry->epoch+1,
                    "Invalid durable reconnect"
                );

                entry->epoch=connection->epoch;
                entry->connected_incarnation=incarnation_;

            } else {

                require(
                    candidate.count<fl::maximum_devices &&
                    connection->epoch==1,
                    "Invalid first durable connection"
                );

                for (std::size_t i=0;i<candidate.count;++i) {

                    const auto& prior=
                        candidate.entries[i].enrollment;

                    require(
                        prior.domain!=enrollment.domain ||
                        prior.domain_limit==enrollment.domain_limit,
                        "Inconsistent durable domain limits"
                    );
                }

                candidate.entries[candidate.count++]={
                    enrollment,
                    connection->epoch,
                    incarnation_,
                    std::nullopt
                };
            }

        } else if (const auto* group=
                       std::get_if<FleetReserved>(&payload)) {

            require(
                candidate.next_serial<=
                    maximum_serial-group->count,
                "Durable reservation serial exhausted"
            );

            std::array<
                fl::DurableEntry*,fl::maximum_durable_group
            > selected{};

            bool same_domain=true;
            bool distinct_domains=true;

            for (std::size_t i=0;i<group->count;++i) {

                const auto& ticket=group->reservations[i];

                auto* entry=find_entry(
                    candidate,ticket.owner.device
                );

                require(
                    entry &&
                    !entry->reservation &&
                    entry->epoch==ticket.owner.epoch &&
                    entry->connected_incarnation==incarnation_ &&
                    ticket.serial==candidate.next_serial+i &&
                    fl::fits(
                        ticket.resources,
                        entry->enrollment.domain_limit
                    ),
                    "Invalid durable reservation ownership"
                );

                for (std::size_t k=0;k<candidate.count;++k) {

                    const auto& prior=candidate.entries[k];

                    require(
                        prior.enrollment.domain!=
                            entry->enrollment.domain ||
                        !prior.reservation,
                        "Unresolved durable domain ownership"
                    );
                }

                for (std::size_t k=0;k<i;++k) {

                    require(
                        selected[k]!=entry,
                        "Duplicate durable group device"
                    );

                    const bool equal=
                        selected[k]->enrollment.domain==
                        entry->enrollment.domain;

                    if (!equal) same_domain=false;
                    if (equal) distinct_domains=false;
                }

                selected[i]=entry;
            }

            require(
                same_domain || distinct_domains,
                "Mixed durable group domains unsupported"
            );

            if (same_domain) {

                fl::Resources total{};

                for (std::size_t i=0;i<group->count;++i) {

                    const auto& need=
                        group->reservations[i].resources;

                    total.memory_bytes+=need.memory_bytes;
                    total.cpu_threads+=need.cpu_threads;
                }

                require(
                    fl::fits(
                        total,
                        selected[0]->enrollment.domain_limit
                    ),
                    "Durable shared domain capacity exceeded"
                );
            }

            // Commit the entire candidate group only after
            // all reservations and capacities validate.
            for (std::size_t i=0;i<group->count;++i) {
                selected[i]->reservation=group->reservations[i];
            }

            candidate.next_serial+=group->count;

        } else if (const auto* promotion=
                       std::get_if<FleetPromoted>(&payload)) {

            const auto& before=promotion->previous;
            const auto& after=promotion->replacement;

            auto* entry=find_entry(
                candidate,before.owner.device
            );

            require(
                entry &&
                entry->reservation &&
                *entry->reservation==before &&
                entry->connected_incarnation==incarnation_ &&
                before.allocation==fl::Allocation::standby &&
                after.allocation==fl::Allocation::active &&
                after.owner==before.owner &&
                after.resources==before.resources &&
                candidate.next_serial<maximum_serial &&
                after.serial==candidate.next_serial,
                "Invalid durable standby promotion"
            );

            const auto slot=static_cast<std::size_t>(
                entry-candidate.entries.data()
            );

            auto& promoted=candidate_bindings[slot];

            if (promoted) {

                const auto index=find(promoted->identity);

                require(
                    index<count_ &&
                    !executions_[index].terminal() &&
                    !promoted->fenced &&
                    promoted->incarnation==incarnation_ &&
                    promoted->reservation==before,
                    "Invalid bound standby promotion"
                );

                // Preserve ownership of the failed primary,
                // but prohibit further use of its binding.
                for (auto& prior:candidate_bindings) {

                    if (
                        prior &&
                        prior->identity==promoted->identity &&
                        prior->incarnation==incarnation_ &&
                        prior->stage==promoted->stage &&
                        prior->reservation.allocation==
                            fl::Allocation::active
                    ) {
                        prior->fenced=true;
                    }
                }

                promoted->reservation=after;
                replay_index=index;
            }

            entry->reservation=after;
            ++candidate.next_serial;

        } else {

            const auto& ticket=
                std::get<FleetStopped>(payload).reservation;

            auto* entry=find_entry(
                candidate,ticket.owner.device
            );

            require(
                entry &&
                entry->reservation &&
                *entry->reservation==ticket,
                "Invalid durable cleanup ownership"
            );

            const auto slot=static_cast<std::size_t>(
                entry-candidate.entries.data()
            );

            auto& binding=candidate_bindings[slot];

            if (binding) {

                const auto index=find(binding->identity);

                require(
                    index<count_ &&
                    binding->reservation==ticket,
                    "Inconsistent durable binding cleanup"
                );

                if (
                    !binding->fenced &&
                    binding->incarnation==incarnation_ &&
                    ticket.allocation==fl::Allocation::active &&
                    !executions_[index].terminal()
                ) {
                    replay_index=index;
                }

                binding.reset();
            }

            entry->reservation.reset();
        }

        fleet_state_=candidate;
        bindings_=candidate_bindings;

        if (replay_index) {
            executions_[*replay_index].phase=
                Phase::needs_replay;
        }
    }

    fl::DurableSnapshot fleet_state_{};

    std::array<
        std::optional<BoundReservation>,
        fl::maximum_devices
    > bindings_{};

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
