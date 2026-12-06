#pragma once

#include "fleet_control_runtime.hpp"
#include "brainkoala/distributed/bound_authorization.hpp"

#include <cmath>
#include <openssl/evp.h>

namespace brainkoala::distributed::fleet_runtime {

namespace bw=bound_resident_wire;
namespace ba=bound_authorization;
namespace rw=resident_wire;
namespace df=durable_fleet;
namespace ej=execution_journal;
namespace bp=brainkoala::protocol;
namespace bc=brainkoala::core;

struct BoundResult final {

    rw::Reply reply{};
    std::optional<bc::Tensor> tensor;
    bp::ModelDigest digest{};
};

// Serialized controller owner. Peer, Registry and Store
// must outlive the dispatcher.
class BoundDispatch final {

public:

    BoundDispatch(
        Peer& peer,
        df::JournalPersistence& persistence,
        const bp::ModelDigest& pin
    ) :
        peer_(peer),
        persistence_(persistence),
        guard_(
            peer.connection(),
            peer.incarnation(),
            pin
        ) {

        check(
            bool(peer_.channel_) &&
            peer_.incarnation_>0 &&
            !peer_.bound_claimed_,
            "Invalid or duplicate bound dispatcher"
        );

        (void)persistence_.authorization_snapshot(
            peer_.registry_
        );

        peer_.bound_claimed_=true;
    }

    BoundDispatch(const BoundDispatch&)=delete;
    BoundDispatch& operator=(const BoundDispatch&)=delete;

    BoundResult run(
        const bw::Envelope& envelope,
        const bp::Frame* input,
        const bc::MemoryBudget& buffers
    ) {

        check(
            bool(peer_.channel_),
            "Missing bound resident channel"
        );

        ba::authorize(
            persistence_,peer_.registry_,
            guard_,envelope,tick()
        );

        const auto& command=envelope.command;

        const bool executing=
            command.kind==rw::Kind::execute;

        rw::check(
            executing==(input!=nullptr),
            "Incorrect bound operation input"
        );

        const auto binding=rw::binding(
            command,command.sequence
        );

        if (input) {

            rw::check(
                input->header().binding==binding &&
                input->header().kind==
                    (
                        envelope.stage==0
                            ? bp::Kind::tokens
                            : bp::Kind::activation
                    ) &&
                input->layout().position==command.argument &&
                input->layout().rows==command.extra,
                "Bound input identity or layout mismatch"
            );

            if (envelope.stage==0) {

                const auto state=
                    persistence_.authorization_snapshot(
                        peer_.registry_
                    );

                const auto& execution=
                    state.get(envelope.identity);

                if (
                    execution.phase==
                        ej::Phase::needs_replay
                ) {

                    std::array<std::uint32_t,8> ids{};

                    auto tokens=std::span(ids).first(
                        static_cast<std::size_t>(
                            command.extra
                        )
                    );

                    input->copy_tokens(tokens);

                    for (
                        std::size_t i=0;
                        i<tokens.size();
                        ++i
                    ) {

                        const auto position=
                            command.argument+i;

                        const auto expected=
                            position<
                                execution.specification.prompt_count
                            ? execution.specification.prompt[position]
                            : execution.output[
                                position-
                                execution.specification.prompt_count
                            ];

                        rw::check(
                            tokens[i]==expected,
                            "Bound replay token differs from journal"
                        );
                    }
                }
            }
        }

        const auto current=view(
            peer_.registry_,peer_.connection_.device
        );

        const auto deadline=std::min(
            deadline_for(current.lease_until),
            tr::Clock::now()+8s
        );

        const auto packet=bw::encode(envelope);

        try {

            peer_.channel_->write_wire(
                packet.prefix,deadline
            );

            peer_.channel_->write_wire(
                packet.resident,deadline
            );

            BoundResult result{};

            if (input) {

                peer_.channel_->send(
                    *input,deadline
                );

                const auto response=
                    peer_.channel_->receive(
                        rw::limits,buffers,deadline,
                        bp::Expected{
                            envelope.stage==2
                                ? bp::Kind::logits
                                : bp::Kind::activation,
                            binding
                        }
                    );

                check(
                    response->layout().position==
                        command.argument &&
                    response->layout().rows==
                        command.extra,
                    "Bound response layout mismatch"
                );

                const auto payload=response->wire()
                    .subspan(bp::header_bytes);

                std::size_t count=0;

                check(
                    EVP_Q_digest(
                        nullptr,"SHA256",nullptr,
                        payload.data(),payload.size(),
                        reinterpret_cast<unsigned char*>(
                            result.digest.data()
                        ),
                        &count
                    )==1 &&
                    count==result.digest.size(),
                    "Bound response digest failed"
                );

                result.tensor.emplace(
                    response->decode_tensor(buffers)
                );

                const auto values=result.tensor->values();

                const auto width=
                    envelope.stage==2 ? 49152U : 576U;

                check(
                    values.size()==command.extra*width &&
                    std::all_of(
                        values.begin(),values.end(),
                        [](float value) {
                            return std::isfinite(value);
                        }
                    ),
                    "Invalid bound neural output"
                );
            }

            bw::Packet acknowledgement{};

            peer_.channel_->read_wire_exact(
                acknowledgement.prefix,deadline
            );

            peer_.channel_->read_wire_exact(
                acknowledgement.resident,deadline
            );

            result.reply=bw::decode_reply(
                acknowledgement,envelope
            );

            // Never expose success after ownership or
            // lease validity has been lost.
            ba::authorize(
                persistence_,peer_.registry_,
                guard_,envelope,tick()
            );

            guard_.complete(
                envelope,result.reply
            );

            return result;

        } catch (...) {

            // The remote operation may have executed.
            // Close transport; retain durable resources.
            guard_.fail();
            peer_.close();

            throw;
        }
    }

    std::uint64_t position() const noexcept {
        return guard_.position();
    }

    bool failed() const noexcept {
        return guard_.failed();
    }

private:

    Peer& peer_;
    df::JournalPersistence& persistence_;
    bw::Guard guard_;
};

} // namespace brainkoala::distributed::fleet_runtime
