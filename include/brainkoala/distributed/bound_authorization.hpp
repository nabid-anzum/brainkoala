#pragma once

#include "brainkoala/distributed/bound_resident_wire.hpp"
#include "brainkoala/distributed/durable_fleet.hpp"

namespace brainkoala::distributed::bound_authorization {

namespace bw=bound_resident_wire;
namespace rw=resident_wire;
namespace ej=execution_journal;
namespace df=durable_fleet;
namespace fl=fleet;

// The controller owner must serialize this check with
// actual dispatch, acknowledgement processing and all
// Store/Registry mutations. This function is not itself
// a remote command dispatcher or a reusable capability.
inline void authorize(
    df::JournalPersistence& persistence,
    fl::Registry& registry,
    const bw::Guard& guard,
    const bw::Envelope& envelope,
    fl::Tick now
) {

    guard.verify(envelope);

    const auto state=
        persistence.authorization_snapshot(registry);

    const auto& ticket=envelope.reservation;

    rw::check(
        state.incarnation()==envelope.incarnation &&
        registry.controller_incarnation()==
            envelope.incarnation,
        "Obsolete durable controller incarnation"
    );

    const auto binding=state.binding_for(ticket);

    rw::check(
        binding &&
        !binding->fenced &&
        binding->identity==envelope.identity &&
        binding->reservation==ticket &&
        binding->stage==envelope.stage &&
        binding->incarnation==envelope.incarnation,
        "Command lacks exact current durable ownership"
    );

    const auto live=registry.device(
        ticket.owner.device,now
    );

    rw::check(
        live &&
        live->fresh &&
        live->lease_until>now &&
        live->epoch==ticket.owner.epoch &&
        live->reservation &&
        *live->reservation==ticket &&
        live->state==(
            ticket.allocation==fl::Allocation::standby
                ? fl::State::standby
                : fl::State::active
        ) &&
        live->offer.enabled &&
        !live->offer.draining &&
        fl::fits(ticket.resources,live->offer.physical) &&
        fl::fits(ticket.resources,live->offer.consent) &&
        fl::fits(ticket.resources,live->domain_limit),
        "Live reservation authorization withdrawn or expired"
    );

    // Available memory is not subtracted again from an
    // already allocated resident reservation.

    const auto& execution=state.get(envelope.identity);
    const auto& command=envelope.command;

    // Exact current ownership may be used for cleanup
    // after terminal completion. It cannot authorize
    // new model work after completion.
    if (
        command.kind==rw::Kind::close ||
        command.kind==rw::Kind::unload
    ) {
        return;
    }

    rw::check(
        execution.requires_bindings &&
        !execution.terminal() &&
        state.active_route_complete(envelope.identity),
        "Durable active execution route incomplete"
    );

    // Standby preparation may load model weights while
    // the active route is ready or reconstructing. It
    // cannot open a session or execute tokens.
    if (ticket.allocation==fl::Allocation::standby) {

        rw::check(
            command.kind==rw::Kind::load &&
            envelope.transition==bw::Transition::none,
            "Standby preparation authorization rejected"
        );

        return;
    }

    if (
        command.kind==rw::Kind::load ||
        command.kind==rw::Kind::open
    ) {

        rw::check(
            execution.phase==ej::Phase::needs_replay,
            "Model initialization outside replay phase"
        );

        return;
    }

    rw::check(
        command.kind==rw::Kind::execute,
        "Unexpected bound operation"
    );

    if (execution.phase==ej::Phase::ready) {

        rw::check(
            command.argument==execution.position() &&
            command.extra==1,
            "Generation command violates committed boundary"
        );

        return;
    }

    rw::check(
        execution.phase==ej::Phase::needs_replay &&
        command.argument<execution.position(),
        "Invalid durable replay position"
    );

    const auto prompt=execution.specification.prompt_count;

    const auto rows=
        command.argument<prompt
        ? std::min<std::uint64_t>(
            execution.specification.prefill_rows,
            prompt-command.argument
        )
        : std::uint64_t{1};

    rw::check(
        command.extra==rows &&
        command.argument+rows<=execution.position(),
        "Replay command violates persisted chunk boundary"
    );
}

} // namespace brainkoala::distributed::bound_authorization
