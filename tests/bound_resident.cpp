#include "../src/distributed/bound_resident_runtime.hpp"
#include "../src/distributed/private_supervisor.hpp"

#include "brainkoala/core/generation.hpp"

#include <bit>
#include <cstdlib>
#include <thread>
#include <set>
#include <cerrno>
#include <csignal>
#include <limits>
#include <sys/prctl.h>
#include <sys/wait.h>

namespace fr=brainkoala::distributed::fleet_runtime;
namespace fl=fr::fl;
namespace fc=fr::fc;
namespace bw=fr::bw;
namespace rw=fr::rw;
namespace df=fr::df;
namespace ej=fr::ej;
namespace bp=fr::bp;
namespace bc=fr::bc;
namespace rt=fr::rt;
namespace tr=fr::tr;
namespace es=brainkoala::distributed::execution_store;
namespace ps=brainkoala::distributed::private_supervisor;
namespace fs=std::filesystem;

using namespace std::chrono_literals;

namespace {

constexpr std::uint64_t mib=1024ULL*1024ULL;

constexpr std::array<fl::Resources,3> needs{{
    {320*mib,1},{192*mib,1},{320*mib,1}
}};

constexpr std::array<std::uint64_t,3> weights{
    254850048,141603840,254852352
};

constexpr std::array<std::uint32_t,8> prompt{
    1,42,42,123,49151,7,198,123
};

bp::Identifier id(unsigned value) {

    bp::Identifier result{};
    result[0]=static_cast<std::byte>(value);

    return result;
}

void wait_child(ps::Child& child,int expected) {

    const auto deadline=tr::Clock::now()+5s;

    while (
        child.running() &&
        tr::Clock::now()<deadline
    ) {

        child.poll();

        if (child.running()) {
            std::this_thread::sleep_for(20ms);
        }
    }

    fr::check(
        !child.running() && child.code()==expected,
        "Unexpected bound worker exit"
    );
}

void append(
    es::Store& store,
    const ej::Identity& identity,
    const ej::Payload& payload
) {

    const auto state=store.snapshot();

    store.append({
        state.sequence()+1,
        state.incarnation(),
        identity,payload
    });
}

template<class Fn>
void rejects(Fn&& fn) {

    bool rejected=false;

    try {
        fn();
    } catch (const std::invalid_argument&) {
        rejected=true;
    }

    fr::check(
        rejected,"Invalid bound operation accepted"
    );
}

bw::Envelope command(
    const ej::Identity& identity,
    const fl::Reservation& ticket,
    std::uint32_t stage,
    std::uint64_t incarnation,
    rw::Kind kind,
    std::uint64_t sequence,
    std::uint64_t argument=0,
    std::uint64_t extra=0,
    std::uint64_t serial=0
) {

    bw::Envelope value{};

    value.identity=identity;
    value.reservation=ticket;
    value.stage=stage;
    value.incarnation=incarnation;

    auto& c=value.command;

    c.kind=kind;
    c.device=ticket.owner.device;
    c.epoch=ticket.owner.epoch;
    c.sequence=sequence;
    c.model=identity.model;
    c.argument=argument;
    c.extra=extra;
    c.serial=serial;

    if (
        kind!=rw::Kind::load &&
        kind!=rw::Kind::unload
    ) {

        c.request=identity.request;
        c.session=identity.session;
    }

    return value;
}

void export_logits(
    std::ofstream& output,
    const bc::Tensor& tensor
) {

    const auto values=tensor.values();

    fr::check(
        values.size()==49152,
        "Unexpected bound vocabulary size"
    );

    output.write(
        reinterpret_cast<const char*>(values.data()),
        static_cast<std::streamsize>(
            values.size()*sizeof(float)
        )
    );

    fr::check(
        bool(output),"Bound logit export failed"
    );
}

enum class Recovery {
    none,
    baseline,
    crash,
    resume
};

void run(
    const std::string& worker,
    const fs::path& fixture,
    const fs::path& roster_path,
    const std::string& model,
    const fs::path& output,
    bool loss,
    Recovery recovery=Recovery::none
) {

    const bool recovering=recovery==Recovery::resume;
    const bool long_run=recovery!=Recovery::none;

    const auto* seeded_mode=
        std::getenv("BK_PRIVATE_SEEDED_RESTART");

    const bool seeded=seeded_mode!=nullptr;

    const auto* unacked_mode=
        std::getenv("BK_PRIVATE_UNACKED_CRASH");

    const bool unacked=unacked_mode!=nullptr;

    fr::check(
        !unacked ||
        (
            seeded && long_run &&
            std::string(unacked_mode)=="1"
        ),
        "Invalid private unacknowledged crash mode"
    );

    fr::check(
        !seeded ||
        (long_run && std::string(seeded_mode)=="1"),
        "Invalid private seeded restart mode"
    );

    fr::check(
        !long_run || !loss,
        "Conflicting private recovery modes"
    );

    fr::check(
        std::endian::native==std::endian::little &&
        sizeof(float)==4,
        "Bound reference requires little-endian FP32"
    );

    rt::signal_policy();

    fs::current_path(fixture);

    const auto pin=rt::hex<32>(model);
    const auto roster=fr::load_roster(roster_path);

    fr::check(
        roster.size()==4,
        "Expected existing four-device roster"
    );

    std::vector<fl::Enrollment> enrolled;

    for (std::size_t i=0;i<3;++i) {

        enrolled.push_back(roster[i].enrollment);

        std::ofstream policy(
            fixture/("bound-policy-"+std::to_string(i))
        );

        policy
            << "1 "
            << needs[i].memory_bytes/mib
            << " 1 128 "
            << model << '\n';

        policy.close();

        fr::check(
            bool(policy),"Bound policy fixture failed"
        );
    }

    const auto directory=output/"journal";

    if (!recovering) {

        fr::check(
            fs::create_directory(directory),
            "Cannot create isolated journal directory"
        );

        fs::permissions(
            directory,
            fs::perms::owner_all,
            fs::perm_options::replace
        );
    }

    es::Store store(
        directory,
        recovering
            ? es::OpenMode::recover_existing
            : es::OpenMode::create_new
    );

    df::JournalPersistence persistence(store);

    fl::Registry registry(
        enrolled,fr::lease_seconds,&persistence
    );

    const ej::Identity identity{
        id(1),id(101),pin
    };

    ej::Begin spec{};

    spec.seed=11;
    spec.sampling.temperature=seeded ? 0.8 : 0.0;
    spec.sampling.top_k=seeded ? 4U : 0U;
    spec.sampling.top_p=1.0;
    spec.output_limit=long_run ? 2 : 1;
    spec.eos=2;
    spec.prompt_count=8;
    spec.prefill_rows=1;

    std::copy(
        prompt.begin(),prompt.end(),
        spec.prompt.begin()
    );

    const auto incarnation=store.snapshot().incarnation();

    std::optional<ej::Execution> restored;

    std::array<fl::Reservation,3> old_tickets{};

    if (recovering) {

        const auto recovered_state=store.snapshot();

        restored.emplace(recovered_state.get(identity));

        fr::check(
            incarnation==2 &&
            restored->phase==ej::Phase::needs_replay &&
            restored->output_count==1 &&
            restored->position()==9 &&
            restored->specification.output_limit==2 &&
            registry.snapshot(fr::tick())
                .outstanding_reservations==3 &&
            registry.snapshot(fr::tick())
                .fresh_connections==0,
            "Controller restart did not restore durable ownership"
        );

        // All old processes have already been independently
        // reaped by the surviving local test supervisor.
        // Never obtain cleanup proof from a worker assertion.
        for (std::size_t i=0;i<3;++i) {

            const auto view=fr::view(
                registry,roster[i].enrollment.device
            );

            fr::check(
                !view.fresh &&
                view.epoch==1 &&
                view.reservation.has_value(),
                "Missing old fenced reservation"
            );

            old_tickets[i]=*view.reservation;

            const auto binding=
                recovered_state.binding_for(old_tickets[i]);

            fr::check(
                binding &&
                binding->identity==identity &&
                binding->reservation==old_tickets[i] &&
                binding->stage==i &&
                binding->incarnation==1 &&
                !recovered_state.binding_current(
                    identity,old_tickets[i],
                    static_cast<std::uint32_t>(i)
                ),
                "Old execution binding remained current"
            );

            // An obsolete incarnation is sufficient
            // to deny ownership. The explicit fenced
            // flag is also used for standby promotion.
            rejects([&] {

                persistence.bind_execution(
                    identity,old_tickets[i],
                    static_cast<std::uint32_t>(i)
                );
            });
        }

        fr::check(
            !recovered_state.active_route_complete(identity),
            "Old execution route remained authorized"
        );

        rejects([&] {

            append(
                store,identity,
                ej::Ready{
                    restored->position(),
                    restored->sampler_state,
                    restored->logits_digest
                }
            );
        });

        fr::check(
            store.snapshot().sequence()==
                recovered_state.sequence(),
            "Rejected obsolete ownership mutated the journal"
        );

        std::cout
            <<"OBSOLETE_BINDING_REASSOCIATION_REJECTED: PASSED\n"
            <<"PREMATURE_REPLAY_COMPLETION_REJECTED: PASSED\n"
            <<"RESTORED_THREE_FENCED_RESERVATIONS: PASSED\n";

        for (const auto& ticket:old_tickets) {

            auto incorrect=ticket;
            ++incorrect.serial;

            // Do not accidentally use another valid ticket.
            incorrect.owner.epoch=0;

            fr::check(
                !registry.confirm_stopped(incorrect),
                "Incorrect cleanup ticket accepted"
            );

            fr::check(
                registry.confirm_stopped(ticket),
                "Verified old worker cleanup rejected"
            );
        }

        fr::check(
            registry.snapshot(fr::tick())
                .outstanding_reservations==0 &&
            store.snapshot().get(identity).output_count==1,
            "Reconciliation lost durable execution state"
        );

        fr::check(
            restored->specification.seed==spec.seed &&
            restored->specification.sampling.temperature==
                spec.sampling.temperature &&
            restored->specification.sampling.top_k==
                spec.sampling.top_k &&
            restored->specification.sampling.top_p==
                spec.sampling.top_p &&
            (!seeded ||
             restored->sampler_state!=spec.seed),
            "Persisted sampling specification or state mismatch"
        );

        spec=restored->specification;

        std::cout
            <<"OLD_RESERVATIONS_RECONCILED_AFTER_REAP: PASSED\n";

    } else {

        fr::check(
            incarnation==1,
            "New journal has unexpected incarnation"
        );

        append(store,identity,spec);
    }

    const auto restored_count=
        restored ? restored->output_count : 0U;

    const auto replay_count=
        spec.prompt_count+restored_count;

    const auto restored_sampler=
        restored ? restored->sampler_state : spec.seed;

    const tr::TlsContext context(
        tr::Role::controller,
        {"ca.pem","controller.pem","controller.key"}
    );

    std::array<rt::Socket,3> listeners{
        rt::listen_private(),
        rt::listen_private(),
        rt::listen_private()
    };

    std::array<ps::Child,3> children;
    std::array<std::unique_ptr<fr::Peer>,3> peers;
    std::array<fl::Connection,3> connections{};

    const auto pulse_all=[&] {

        for (auto& peer:peers) {

            if (peer) {

                fr::check(
                    peer->pulse()==fr::PulseResult::renewed,
                    "Bound fleet lease renewal failed"
                );
            }
        }
    };

    const auto launch=[&](
        ps::Child& child,
        std::size_t stage,
        const rt::Socket& listener,
        const fs::path& logfile
    ) {

        child.launch(
            {
                worker,
                std::to_string(stage),
                std::to_string(rt::port(listener)),
                ps::hex_id(
                    roster[stage].enrollment.device
                ),
                (
                    fixture/
                    ("bound-policy-"+std::to_string(stage))
                ).string(),
                model
            },
            fixture,"/dev/null",logfile
        );
    };

    for (std::size_t stage=0;stage<3;++stage) {

        launch(
            children[stage],stage,listeners[stage],
            output/(
                std::string(
                    recovering ? "recovered-worker-" : "worker-"
                )+std::to_string(stage)+".log"
            )
        );

        peers[stage]=fr::accept_peer(
            registry,roster[stage],
            context,listeners[stage]
        );

        fr::check(
            bool(peers[stage]) &&
            peers[stage]->incarnation()==incarnation &&
            peers[stage]->connection().epoch==
                (recovering ? 2U : 1U),
            "Durable worker enrollment failed"
        );

        connections[stage]=peers[stage]->connection();

        pulse_all();
    }

    const std::array<fl::Allocation,3> roles{
        fl::Allocation::active,
        fl::Allocation::active,
        fl::Allocation::active
    };

    const auto tickets=registry.reserve_group(
        connections,needs,fr::tick(),roles
    );

    fr::check(
        tickets.has_value(),
        "Durable active route reservation failed"
    );

    bc::MemoryBudget buffers(64*mib);

    std::array<
        std::unique_ptr<fr::BoundDispatch>,3
    > dispatch;

    for (std::size_t stage=0;stage<3;++stage) {

        dispatch[stage]=
            std::make_unique<fr::BoundDispatch>(
                *peers[stage],persistence,pin
            );
    }

    std::array<std::uint64_t,3> sequences{};
    std::array<std::uint64_t,3> serials{};

    const auto next=[&](
        std::size_t stage,
        rw::Kind kind,
        std::uint64_t argument=0,
        std::uint64_t extra=0,
        std::uint64_t serial=0
    ) {

        return command(
            identity,(*tickets)[stage],
            static_cast<std::uint32_t>(stage),
            incarnation,kind,sequences[stage]+1,
            argument,extra,serial
        );
    };

    const auto perform=[&](
        std::size_t stage,
        const bw::Envelope& envelope,
        const bp::Frame* input=nullptr
    ) {

        pulse_all();

        auto result=dispatch[stage]->run(
            envelope,input,buffers
        );

        ++sequences[stage];

        return result;
    };

    const auto initial=next(
        0,rw::Kind::load,0,needs[0].memory_bytes
    );

    rejects([&] {
        (void)dispatch[0]->run(initial,nullptr,buffers);
    });

    persistence.bind_execution(
        identity,(*tickets)[0],0
    );

    rejects([&] {
        (void)dispatch[0]->run(initial,nullptr,buffers);
    });

    for (std::uint32_t stage=1;stage<3;++stage) {

        persistence.bind_execution(
            identity,(*tickets)[stage],stage
        );
    }

    fr::check(
        store.snapshot().active_route_complete(identity),
        "Persistent active route incomplete"
    );

    if (recovering) {

        for (std::size_t stage=0;stage<3;++stage) {

            fr::check(
                (*tickets)[stage].owner.epoch==2 &&
                (*tickets)[stage].serial>
                    old_tickets[stage].serial &&
                !registry.confirm_stopped(old_tickets[stage]),
                "Obsolete reservation can affect new ownership"
            );

            const auto stale=command(
                identity,old_tickets[stage],
                static_cast<std::uint32_t>(stage),
                1,rw::Kind::load,1,
                stage,needs[stage].memory_bytes
            );

            rejects([&] {

                (void)dispatch[stage]->run(
                    stale,nullptr,buffers
                );
            });
        }

        std::cout
            <<"NEW_INCARNATION_AND_EPOCH_FENCING: PASSED\n";
    }

    auto invalid=initial;
    ++invalid.reservation.serial;

    rejects([&] {
        (void)dispatch[0]->run(invalid,nullptr,buffers);
    });

    std::cout
        <<"LIVE_BOUND_PRE_DISPATCH_REJECTIONS: PASSED\n";

    for (std::size_t stage=0;stage<3;++stage) {

        const auto loaded=perform(
            stage,
            next(
                stage,rw::Kind::load,
                stage,needs[stage].memory_bytes
            )
        );

        fr::check(
            loaded.reply.result==weights[stage],
            "Unexpected bound partition weight allocation"
        );

        const auto opened=perform(
            stage,next(stage,rw::Kind::open,128)
        );

        serials[stage]=opened.reply.result;
    }

    std::cout
        <<"THREE_BOUND_MODEL_PARTITIONS_LOADED: PASSED\n";

    const auto pipeline=[&](
        std::uint32_t position,
        std::uint32_t token
    ) {

        std::optional<bc::Tensor> activation;
        bp::ModelDigest digest{};

        for (std::size_t stage=0;stage<3;++stage) {

            const auto operation=next(
                stage,rw::Kind::execute,
                position,1,serials[stage]
            );

            const auto binding=rw::binding(
                operation.command,
                operation.command.sequence
            );

            std::unique_ptr<bp::Frame> input;

            if (stage==0) {

                const std::array<std::uint32_t,1> ids{
                    token
                };

                input=bp::Frame::make_tokens(
                    binding,position,ids,
                    rw::limits,buffers
                );

                if (position==0) {

                    const std::array<std::uint32_t,1> wrong{
                        2
                    };

                    const auto wrong_input=
                        bp::Frame::make_tokens(
                            binding,position,wrong,
                            rw::limits,buffers
                        );

                    rejects([&] {

                        (void)dispatch[stage]->run(
                            operation,
                            wrong_input.get(),
                            buffers
                        );
                    });

                    std::cout
                        <<"LIVE_JOURNAL_PROMPT_MISMATCH_REJECTED: PASSED\n";
                }

            } else {

                fr::check(
                    activation.has_value(),
                    "Missing prior validated activation"
                );

                input=bp::Frame::make_tensor(
                    bp::Kind::activation,
                    binding,position,*activation,
                    rw::limits,buffers
                );
            }

            const bool awaiting_crash=
                unacked &&
                recovery==Recovery::crash &&
                position==9 &&
                stage==0;

            if (awaiting_crash) {

                const auto state=store.snapshot();
                const auto& execution=state.get(identity);

                fr::check(
                    state.sequence()==11 &&
                    execution.output_count==1 &&
                    execution.position()==9 &&
                    execution.phase==ej::Phase::ready &&
                    dispatch[0]->position()==9 &&
                    dispatch[1]->position()==9 &&
                    dispatch[2]->position()==9 &&
                    registry.snapshot(fr::tick())
                        .outstanding_reservations==3,
                    "Unexpected unresolved operation boundary"
                );

                std::cout
                    <<"UNACKNOWLEDGED_FORWARD_DISPATCH_STARTED: PASSED"
                    <<std::endl;
            }

            auto result=perform(
                stage,operation,input.get()
            );

            fr::check(
                !awaiting_crash,
                "Withheld operation unexpectedly returned"
            );

            fr::check(
                result.tensor.has_value() &&
                result.reply.result==position+1 &&
                dispatch[stage]->position()==position+1,
                "Incomplete bound neural operation"
            );

            // At this deterministic boundary stage zero
            // has actually completed the second generated
            // token's forward operation. Stages one and two
            // have not yet executed that position.
            if (
                seeded &&
                !unacked &&
                recovery==Recovery::crash &&
                position==9 &&
                stage==0
            ) {

                const auto state=store.snapshot();
                const auto& execution=state.get(identity);

                fr::check(
                    state.sequence()==11 &&
                    execution.output_count==1 &&
                    execution.position()==9 &&
                    execution.phase==ej::Phase::ready &&
                    execution.sampler_state!=spec.seed &&
                    dispatch[0]->position()==10 &&
                    dispatch[1]->position()==9 &&
                    dispatch[2]->position()==9 &&
                    registry.snapshot(fr::tick())
                        .outstanding_reservations==3,
                    "Unexpected partial forward crash state"
                );

                std::cout
                    <<"PARTIAL_FORWARD_POSITIONS=10,9,9"
                    <<std::endl
                    <<"PARTIAL_FORWARD_NO_SECOND_COMMIT: PASSED"
                    <<std::endl
                    <<"CONTROLLER_CRASH_BOUNDARY_READY: PASSED"
                    <<std::endl;

                (void)::raise(SIGSTOP);

                throw std::runtime_error(
                    "Partial forward crash controller resumed"
                );
            }

            digest=result.digest;

            activation.emplace(
                std::move(*result.tensor)
            );
        }

        fr::check(
            activation.has_value(),
            "Missing bound pipeline output"
        );

        return std::make_pair(
            std::move(*activation),digest
        );
    };

    std::ofstream logits(
        output/(
            recovering ? "replayed.f32" : "prompt.f32"
        ),
        std::ios::binary
    );

    fr::check(
        bool(logits),"Cannot create bound prompt output"
    );

    std::optional<bc::Tensor> last;
    bp::ModelDigest last_digest{};

    for (
        std::uint32_t position=0;
        position<replay_count;
        ++position
    ) {

        const auto token=
            position<spec.prompt_count
                ? spec.prompt[position]
                : restored->output[
                    position-spec.prompt_count
                ];

        auto result=pipeline(position,token);

        export_logits(logits,result.first);

        last.emplace(std::move(result.first));

        last_digest=result.second;
    }

    logits.close();

    fr::check(
        bool(logits),"Prompt output close failed"
    );

    if (recovering) {

        fr::check(
            restored.has_value() &&
            last_digest==restored->logits_digest &&
            restored_sampler==restored->sampler_state,
            "Reconstructed committed logits differ from journal"
        );

        std::cout
            <<"RECONSTRUCTED_DURABLE_PREFIX_DIGEST: PASSED\n";
    }

    append(
        store,identity,
        ej::Ready{
            replay_count,
            restored_sampler,
            last_digest
        }
    );

    fr::check(
        store.snapshot().get(identity).phase==
            ej::Phase::ready,
        "Actual durable prefill boundary not committed"
    );

    std::cout
        <<"ACTUAL_BOUND_PREFILL_COMMITTED: PASSED\n";

    fr::check(last.has_value(),"Missing generation logits");

    bc::Sampler sampler(restored_sampler);

    const auto sampler_before=sampler.state();

    const auto token=sampler.select(
        last->values().last(49152),
        spec.sampling,buffers
    );

    if (long_run) {

        for (
            std::uint32_t index=restored_count;
            index<spec.output_limit;
            ++index
        ) {

            const auto before=
                index==restored_count
                    ? sampler_before : sampler.state();

            const auto selected=
                index==restored_count
                    ? token
                    : sampler.select(
                        last->values().last(49152),
                        spec.sampling,buffers
                    );

            const auto position=
                spec.prompt_count+index;

            if (seeded) {

                fr::check(
                    sampler.state()!=before &&
                    (selected!=spec.eos ||
                     index+1==spec.output_limit),
                    "Seeded sampler did not advance or ended early"
                );

                std::cout
                    <<"SEEDED_SELECTION incarnation="
                    <<incarnation
                    <<" index="<<index
                    <<" token="<<selected
                    <<" before="<<before
                    <<" after="<<sampler.state()
                    <<std::endl;

                if (
                    recovery==Recovery::crash &&
                    index==1
                ) {

                    const auto durable=store.snapshot();

                    fr::check(
                        durable.get(identity).output_count==1 &&
                        durable.get(identity).sampler_state==before &&
                        durable.sequence()==11,
                        "Uncommitted sampling changed durable state"
                    );

                    std::cout
                        <<"UNCOMMITTED_SAMPLER_ADVANCE_ISOLATED: PASSED"
                        <<std::endl;
                }
            }

            auto result=pipeline(position,selected);

            {
                std::ofstream generated(
                    output/(
                        index==0 ? "next.f32" : "second.f32"
                    ),
                    std::ios::binary
                );

                export_logits(generated,result.first);
                generated.close();

                fr::check(
                    bool(generated),
                    "Restart generation output close failed"
                );
            }

            const ej::Commit commitment{
                index,position,selected,
                before,sampler.state(),result.second
            };

            append(store,identity,commitment);

            const auto state=store.snapshot();
            const auto& execution=state.get(identity);

            fr::check(
                execution.output_count==index+1 &&
                execution.output[index]==selected &&
                execution.sampler_state==sampler.state() &&
                execution.logits_digest==result.second &&
                execution.position()==position+1,
                "Restart token commitment mismatch"
            );

            rejects([&] {

                append(store,identity,commitment);
            });

            last.emplace(std::move(result.first));

            std::cout
                <<"RESTART_TOKEN_COMMITTED incarnation="
                <<incarnation
                <<" index="<<index
                <<" position="<<position
                <<" token="<<selected
                <<std::endl;

            if (
                recovery==Recovery::crash &&
                index==0 &&
                !seeded
            ) {

                fr::check(
                    !execution.terminal() &&
                    execution.phase==ej::Phase::ready &&
                    execution.output_count==1 &&
                    registry.snapshot(fr::tick())
                        .outstanding_reservations==3,
                    "Unexpected controller crash boundary"
                );

                std::cout
                    <<"CONTROLLER_CRASH_BOUNDARY_READY: PASSED"
                    <<std::endl;

                // Stop only this isolated controller.
                // Its surviving supervisor must perform
                // the actual SIGKILL and process reaping.
                (void)::raise(SIGSTOP);

                throw std::runtime_error(
                    "Crash controller unexpectedly resumed"
                );
            }
        }

        fr::check(
            store.snapshot().get(identity).terminal() &&
            store.snapshot().get(identity).output_count==2,
            "Two-token recovery did not complete"
        );

    } else if (loss) {

        bool disconnected=false;

        try {

            (void)pipeline(8,token);

        } catch (const tr::Error&) {

            disconnected=true;
        }

        fr::check(
            disconnected &&
            dispatch[1]->failed() &&
            !fr::view(
                registry,connections[1].device
            ).fresh &&
            dispatch[0]->position()==9 &&
            dispatch[1]->position()==8 &&
            dispatch[2]->position()==8 &&
            registry.snapshot(fr::tick())
                .outstanding_reservations==3,
            "Lost acknowledgement was not fenced"
        );

        {
            const auto state=store.snapshot();
            const auto& execution=state.get(identity);

            fr::check(
                execution.output_count==0 &&
                execution.position()==8 &&
                execution.sampler_state==sampler_before &&
                execution.logits_digest==last_digest &&
                execution.phase==ej::Phase::ready,
                "Ambiguous generation changed durable state"
            );
        }

        std::cout
            <<"ACTUAL_BOUND_ACK_LOSS_FENCED: PASSED\n"
            <<"NO_UNCONFIRMED_TOKEN_COMMIT: PASSED\n"
            <<"FAILED_BOUND_RESERVATION_RETAINED: PASSED\n";

        wait_child(children[1],137);

        dispatch[1].reset();
        peers[1].reset();

        append(
            store,identity,
            ej::Stop{ej::StopReason::failed}
        );

        fr::check(
            registry.confirm_stopped((*tickets)[1]),
            "Verified failed worker cleanup rejected"
        );

        std::cout
            <<"FAILED_BOUND_CHILD_REAPED: PASSED\n";

    } else {

        auto result=pipeline(8,token);

        {
            std::ofstream generated(
                output/"next.f32",std::ios::binary
            );

            export_logits(generated,result.first);

            generated.close();

            fr::check(
                bool(generated),"Generated output close failed"
            );
        }

        const ej::Commit commitment{
            0,8,token,
            sampler_before,sampler.state(),
            result.second
        };

        append(store,identity,commitment);

        rejects([&] {
            append(store,identity,commitment);
        });

        {
            const auto state=store.snapshot();
            const auto& execution=state.get(identity);

            fr::check(
                execution.terminal() &&
                execution.output_count==1 &&
                execution.output[0]==token &&
                execution.logits_digest==result.second &&
                execution.sampler_state==sampler.state(),
                "Actual durable token commitment mismatch"
            );
        }

        std::cout
            <<"ACTUAL_DURABLE_TOKEN_COMMITTED token="
            <<token
            <<" index=0 position=8\n";

        std::cout
            <<"DUPLICATE_DURABLE_COMMIT_REJECTED: PASSED\n";

        const auto terminal=next(
            0,rw::Kind::execute,9,1,serials[0]
        );

        const std::array<std::uint32_t,1> extra{token};

        const auto terminal_input=bp::Frame::make_tokens(
            rw::binding(
                terminal.command,
                terminal.command.sequence
            ),
            9,extra,rw::limits,buffers
        );

        rejects([&] {

            (void)dispatch[0]->run(
                terminal,terminal_input.get(),buffers
            );
        });

        std::cout
            <<"TERMINAL_NEURAL_EXECUTION_REJECTED: PASSED\n";
    }

    last.reset();

    fr::check(
        buffers.snapshot().used_bytes==0,
        "Bound controller buffers leaked"
    );

    for (std::size_t stage=0;stage<3;++stage) {

        if (!peers[stage]) continue;

        const auto closed=perform(
            stage,
            next(
                stage,rw::Kind::close,
                0,0,serials[stage]
            )
        );

        fr::check(
            closed.reply.used==weights[stage],
            "Bound session cleanup leaked cache memory"
        );

        const auto unloaded=perform(
            stage,next(stage,rw::Kind::unload)
        );

        const std::uint64_t expected=
            long_run ? 14U :
            (loss && stage==2 ? 12U : 13U);

        fr::check(
            unloaded.reply.used==0 &&
            sequences[stage]==expected,
            "Bound unload or command count mismatch"
        );
    }

    for (std::size_t stage=0;stage<3;++stage) {

        if (!peers[stage]) continue;

        pulse_all();

        peers[stage]->finish();

        wait_child(children[stage],0);

        dispatch[stage].reset();
        peers[stage].reset();

        fr::check(
            registry.confirm_stopped((*tickets)[stage]),
            "Exact durable reservation release failed"
        );
    }

    fr::check(
        registry.snapshot(fr::tick())
            .outstanding_reservations==0,
        "Bound route leaked reservations"
    );

    std::cout
        <<"ALL_BOUND_CHILDREN_REAPED: PASSED\n"
        <<"ALL_BOUND_RESERVATIONS_RELEASED: PASSED\n";

    // Worker-side negative fixtures intentionally bypass
    // the controller authorizer, using private TLS only.
    if (!loss && !long_run) {

        for (const std::string fault:
            {"unbound","incarnation","padding"}
        ) {

            auto listener=rt::listen_private();

            ps::Child child;

            launch(
                child,0,listener,
                output/("negative-"+fault+".log")
            );

            const auto deadline=tr::Clock::now()+3s;

            tr::TlsChannel channel(
                context,
                fr::low_latency_socket(
                    rt::accept_private(listener,deadline)
                ),
                roster[0].dns,
                deadline
            );

            const auto hello=fr::receive(
                channel,deadline
            );

            fr::check(
                hello.kind==fc::Kind::hello &&
                hello.device==roster[0].enrollment.device,
                "Negative fixture certificate identity mismatch"
            );

            const auto connection=registry.connect(
                hello.device,hello.offer,fr::tick()
            );

            fr::check(
                connection.has_value(),
                "Negative fixture reconnect failed"
            );

            fr::send(
                channel,
                {
                    fc::Kind::welcome,
                    connection->device,
                    connection->epoch,0,{},1
                },
                deadline
            );

            const fl::Reservation fixture_ticket{
                *connection,999,needs[0],
                fl::Allocation::active
            };

            const auto envelope=command(
                identity,fixture_ticket,0,
                fault=="incarnation" ? 2 : 1,
                rw::Kind::load,1,
                0,needs[0].memory_bytes
            );

            auto packet=bw::encode(envelope);

            bool rejected=false;

            try {

                if (fault=="unbound") {

                    channel.write_wire(
                        packet.resident,deadline
                    );

                } else {

                    if (fault=="padding") {
                        packet.prefix[127]=std::byte{1};
                    }

                    channel.write_wire(
                        packet.prefix,deadline
                    );

                    channel.write_wire(
                        packet.resident,deadline
                    );
                }

                rw::Record response{};

                channel.read_wire_exact(
                    response,deadline
                );

            } catch (const tr::Error&) {

                rejected=true;
            }

            fr::check(
                rejected,
                "Worker accepted forbidden bound traffic"
            );

            channel.close();

            wait_child(child,1);

            (void)registry.disconnect(
                *connection,fr::tick()
            );

            std::cout
                <<"LIVE_WORKER_REJECTED "
                <<fault
                <<": PASSED\n";
        }
    }

    const auto final=registry.snapshot(fr::tick());

    const auto state=store.snapshot();

    fr::check(
        final.outstanding_reservations==0 &&
        final.fresh_connections==0 &&
        final.reserved==fl::Resources{} &&
        state.get(identity).terminal() &&
        state.get(identity).output_count==
            (long_run ? 2U : (loss ? 0U : 1U)),
        "Final durable bound ownership mismatch"
    );

    for (const auto& child:children) {

        fr::check(
            !child.running(),
            "Unreaped bound child"
        );
    }

    if (long_run) {

        std::cout
            <<(
                recovering
                    ? "ACTUAL_CONTROLLER_RECONSTRUCTION: PASSED\n"
                    : "UNINTERRUPTED_RESTART_REFERENCE: PASSED\n"
            );

    } else {

        std::cout
            <<(
                loss
                    ? "ACTUAL_BOUND_LOSS_ACCEPTANCE: PASSED\n"
                    : "ACTUAL_BOUND_RESIDENT_ACCEPTANCE: PASSED\n"
            );
    }
}

// This supervisor has never opened the execution Store.
// It remains alive while the controller and its three
// direct worker descendants are terminated.
void supervise_restart(
    const std::string& worker,
    const fs::path& fixture,
    const fs::path& roster,
    const std::string& model,
    const fs::path& output
) {

    fr::check(
        ::prctl(
            PR_SET_CHILD_SUBREAPER,1L,0L,0L,0L
        )==0,
        "Cannot become isolated restart subreaper"
    );

    std::cout.flush();
    std::cerr.flush();

    const auto supervisor=::getpid();

    const auto controller=::fork();

    fr::check(
        controller>=0,
        "Controller fork failed"
    );

    if (controller==0) {

        if (
            ::prctl(PR_SET_PDEATHSIG,SIGKILL)!=0 ||
            ::getppid()!=supervisor
        ) {
            ::_exit(125);
        }

        try {

            run(
                worker,fixture,roster,model,output,
                false,Recovery::crash
            );

        } catch (const std::exception& error) {

            std::cerr
                <<"CRASH_CONTROLLER_FAILURE: "
                <<error.what()<<std::endl;
        }

        ::_exit(124);
    }

    int status=0;

    pid_t waited;

    const bool unacked=
        std::getenv("BK_PRIVATE_UNACKED_CRASH")!=nullptr;

    int stop_signal=0;

    if (unacked) {

        bool withheld=false;

        const auto boundary_deadline=
            tr::Clock::now()+150s;

        const std::string marker=
            "BOUND_ACK_WITHHELD incarnation=1 epoch=1 "
            "reservation=1 stage=0 sequence=12 position=10";

        while (tr::Clock::now()<boundary_deadline) {

            do {

                waited=::waitpid(
                    controller,&status,WNOHANG|WUNTRACED
                );

            } while (waited<0 && errno==EINTR);

            fr::check(
                waited==0,
                "Controller exited or stopped before unresolved boundary"
            );

            const auto lines=ps::log_lines(
                output/"worker-0.log"
            );

            if (
                std::count(
                    lines.begin(),lines.end(),marker
                )==1
            ) {

                withheld=true;
                break;
            }

            std::this_thread::sleep_for(20ms);
        }

        fr::check(
            withheld,
            "Withheld acknowledgement boundary not reached"
        );

        const auto journal=
            output/"journal/execution.journal";

        fr::check(
            fs::file_size(journal)==11U*680U,
            "Unexpected commitment at unresolved boundary"
        );

        fr::check(
            fs::copy_file(
                journal,output/"crash-boundary.journal"
            ),
            "Cannot preserve actual pre-crash journal"
        );

        std::cout
            <<"PRE_CRASH_JOURNAL_CAPTURED: PASSED"
            <<std::endl
            <<"UNACKNOWLEDGED_FORWARD_BOUNDARY: PASSED"
            <<std::endl;

    } else {

        do {

            waited=::waitpid(
                controller,&status,WUNTRACED
            );

        } while (waited<0 && errno==EINTR);

        fr::check(
            waited==controller && WIFSTOPPED(status),
            "Controller did not reach crash boundary"
        );

        stop_signal=WSTOPSIG(status);
    }

    // Only the exact child created above can be killed.
    fr::check(
        ::kill(controller,SIGKILL)==0,
        "Isolated controller termination failed"
    );

    do {

        waited=::waitpid(controller,&status,0);

    } while (waited<0 && errno==EINTR);

    fr::check(
        (unacked || stop_signal==SIGSTOP) &&
        waited==controller &&
        WIFSIGNALED(status) &&
        WTERMSIG(status)==SIGKILL,
        "Actual controller SIGKILL was not verified"
    );

    std::cout
        <<"ACTUAL_CONTROLLER_SIGKILL: PASSED\n"
        <<"OLD_CONTROLLER_PID="<<controller
        <<" NEW_CONTROLLER_PID="<<supervisor
        <<std::endl;

    // Identify the exact three worker processes from their
    // authenticated connection logs. PIDs are used only
    // for local waitpid reconciliation, never as durable
    // ownership or execution credentials.
    std::set<pid_t> expected;

    const std::string tag=
        " epoch=1 incarnation=1 pid=";

    for (std::size_t i=0;i<3;++i) {

        const auto lines=ps::log_lines(
            output/("worker-"+std::to_string(i)+".log")
        );

        std::size_t matches=0;

        for (const auto& line:lines) {

            if (
                line.find("FLEET_CONNECTED identity=")!=0
            ) continue;

            const auto offset=line.find(tag);

            if (offset==std::string::npos) continue;

            const auto tail=line.substr(
                offset+tag.size()
            );

            std::size_t consumed=0;

            const auto value=std::stoll(
                tail,&consumed
            );

            fr::check(
                consumed==tail.size() &&
                value>0 &&
                value<=std::numeric_limits<pid_t>::max() &&
                value!=controller &&
                value!=supervisor &&
                expected.insert(
                    static_cast<pid_t>(value)
                ).second,
                "Invalid old worker identity"
            );

            ++matches;
        }

        fr::check(
            matches==1,
            "Missing unique old worker process identity"
        );
    }

    fr::check(
        expected.size()==3,
        "Incorrect number of old worker identities"
    );

    const auto deadline=tr::Clock::now()+8s;

    while (
        !expected.empty() &&
        tr::Clock::now()<deadline
    ) {

        status=0;

        const auto pid=::waitpid(
            -1,&status,WNOHANG
        );

        if (pid<0 && errno==EINTR) continue;

        fr::check(
            pid>=0,
            "Old worker reaping failed"
        );

        if (pid==0) {

            std::this_thread::sleep_for(20ms);
            continue;
        }

        fr::check(
            expected.erase(pid)==1 &&
            (
                (
                    WIFSIGNALED(status) &&
                    WTERMSIG(status)==SIGKILL
                ) ||
                (
                    WIFEXITED(status) &&
                    WEXITSTATUS(status)==1
                )
            ),
            "Unexpected old worker process outcome"
        );

        std::cout
            <<"OLD_WORKER_REAPED pid="<<pid
            <<" status="
            <<(
                WIFSIGNALED(status)
                    ? 128+WTERMSIG(status)
                    : WEXITSTATUS(status)
            )
            <<std::endl;
    }

    fr::check(
        expected.empty(),
        "Not all old worker processes were reaped"
    );

    errno=0;

    fr::check(
        ::waitpid(-1,&status,WNOHANG)==-1 &&
        errno==ECHILD,
        "Unreconciled old descendant remains"
    );

    std::cout
        <<"RESTART_REAPED_ALL_OLD_WORKERS: PASSED"
        <<std::endl;

    // No inherited Store, Registry, model tensors,
    // sampler object or TLS channel exists here.
    // Reconstruct from the actual journal.
    run(
        worker,fixture,roster,model,output,
        false,Recovery::resume
    );
}

void run_standby(
    const std::string& fault_worker,
    const fs::path& fixture,
    const fs::path& roster_path,
    const std::string& model,
    const fs::path& output
) {
    fr::check(
        std::endian::native==std::endian::little &&
        sizeof(float)==4,
        "Standby reference requires little-endian FP32"
    );

    rt::signal_policy();
    fs::current_path(fixture);

    const auto controller_pid=::getpid();
    const auto pin=rt::hex<32>(model);
    const auto roster=fr::load_roster(roster_path);

    fr::check(roster.size()==4,"Expected four enrolled workers");

    const auto normal_worker=(
        fs::path(fault_worker).parent_path()/
        "bk_resident_worker"
    ).string();

    fr::check(
        fs::is_regular_file(normal_worker),
        "Missing accepted normal worker"
    );

    constexpr std::array<std::uint32_t,4> stages{0,1,2,1};

    const std::array<fl::Resources,4> requirements{
        needs[0],needs[1],needs[2],needs[1]
    };

    const std::array<fl::Allocation,4> roles{
        fl::Allocation::active,
        fl::Allocation::active,
        fl::Allocation::active,
        fl::Allocation::standby
    };

    std::vector<fl::Enrollment> enrolled;

    for (std::size_t i=0;i<4;++i) {
        enrolled.push_back(roster[i].enrollment);

        std::ofstream policy(
            fixture/("standby-policy-"+std::to_string(i))
        );

        policy<<"1 "<<requirements[i].memory_bytes/mib
              <<" 1 128 "<<model<<'\n';

        policy.close();
        fr::check(bool(policy),"Standby policy creation failed");
    }

    const auto directory=output/"journal";

    fr::check(
        fs::create_directory(directory),
        "Cannot create standby journal"
    );

    fs::permissions(
        directory,fs::perms::owner_all,
        fs::perm_options::replace
    );

    es::Store store(directory,es::OpenMode::create_new);
    df::JournalPersistence persistence(store);

    fl::Registry registry(
        enrolled,fr::lease_seconds,&persistence
    );

    const ej::Identity identity{id(1),id(101),pin};

    ej::Begin spec{};
    spec.seed=11;
    spec.sampling.temperature=0.8;
    spec.sampling.top_k=4;
    spec.sampling.top_p=1.0;
    spec.output_limit=2;
    spec.eos=2;
    spec.prompt_count=8;
    spec.prefill_rows=1;

    std::copy(prompt.begin(),prompt.end(),spec.prompt.begin());

    append(store,identity,spec);

    const tr::TlsContext context(
        tr::Role::controller,
        {"ca.pem","controller.pem","controller.key"}
    );

    std::array<rt::Socket,4> listeners{
        rt::listen_private(),rt::listen_private(),
        rt::listen_private(),rt::listen_private()
    };

    std::array<ps::Child,4> children;
    std::array<std::unique_ptr<fr::Peer>,4> peers;
    std::array<fl::Connection,4> connections{};

    const auto pulse_all=[&] {
        for (auto& peer:peers) {
            if (peer) {
                fr::check(
                    peer->pulse()==fr::PulseResult::renewed,
                    "Standby route heartbeat failed"
                );
            }
        }
    };

    for (std::size_t i=0;i<4;++i) {
        children[i].launch(
            {
                i==1 ? fault_worker : normal_worker,
                std::to_string(i),
                std::to_string(rt::port(listeners[i])),
                ps::hex_id(roster[i].enrollment.device),
                (
                    fixture/
                    ("standby-policy-"+std::to_string(i))
                ).string(),
                model
            },
            fixture,"/dev/null",
            output/("worker-"+std::to_string(i)+".log")
        );

        peers[i]=fr::accept_peer(
            registry,roster[i],context,listeners[i]
        );

        fr::check(
            bool(peers[i]) &&
            peers[i]->incarnation()==1,
            "Standby enrollment failed"
        );

        connections[i]=peers[i]->connection();

        pulse_all();
    }

    const auto group=registry.reserve_group(
        connections,requirements,fr::tick(),roles
    );

    fr::check(
        group.has_value() && group->size()==4,
        "Atomic four-worker reservation failed"
    );

    auto tickets=*group;

    std::array<std::unique_ptr<fr::BoundDispatch>,4> dispatch;
    std::array<std::uint64_t,4> sequences{};
    std::array<std::uint64_t,4> serials{};

    bc::MemoryBudget buffers(64*mib);

    for (std::size_t i=0;i<4;++i) {
        fr::check(
            tickets[i].serial==i+1 &&
            tickets[i].allocation==roles[i],
            "Unexpected initial standby reservation"
        );

        persistence.bind_execution(
            identity,tickets[i],stages[i]
        );

        dispatch[i]=std::make_unique<fr::BoundDispatch>(
            *peers[i],persistence,pin
        );
    }

    fr::check(
        store.snapshot().active_route_complete(identity),
        "Initial durable route incomplete"
    );

    const auto next=[&](
        std::size_t i,
        rw::Kind kind,
        std::uint64_t argument=0,
        std::uint64_t extra=0,
        std::uint64_t serial=0,
        bw::Transition transition=bw::Transition::none
    ) {
        auto envelope=command(
            identity,tickets[i],stages[i],1,kind,
            sequences[i]+1,argument,extra,serial
        );

        envelope.transition=transition;
        return envelope;
    };

    const auto perform=[&](
        std::size_t i,
        const bw::Envelope& envelope,
        const bp::Frame* input=nullptr
    ) {
        pulse_all();

        auto result=dispatch[i]->run(
            envelope,input,buffers
        );

        ++sequences[i];
        return result;
    };

    for (std::size_t i=0;i<4;++i) {
        const auto loaded=perform(
            i,next(
                i,rw::Kind::load,stages[i],
                requirements[i].memory_bytes
            )
        );

        fr::check(
            loaded.reply.result==weights[stages[i]],
            "Incorrect prepared model weight allocation"
        );

        if (i<3) {
            const auto opened=perform(
                i,next(i,rw::Kind::open,128)
            );

            serials[i]=opened.reply.result;
        }
    }

    const auto standby_ticket=tickets[3];

    const auto premature=next(3,rw::Kind::open,128);

    rejects([&] {
        (void)dispatch[3]->run(
            premature,nullptr,buffers
        );
    });

    auto forged=premature;
    forged.reservation.allocation=fl::Allocation::active;
    forged.reservation.serial=5;
    forged.transition=bw::Transition::promote;

    rejects([&] {
        (void)dispatch[3]->run(forged,nullptr,buffers);
    });

    fr::check(
        sequences[3]==1 &&
        dispatch[3]->position()==0 &&
        serials[3]==0 &&
        registry.snapshot(fr::tick())
            .outstanding_reservations==4,
        "Standby executed before promotion"
    );

    std::cout
        <<"FOUR_AUTHENTICATED_PARTITIONS_PREPARED: PASSED\n"
        <<"LIVE_STANDBY_PREMATURE_OPEN_REJECTED: PASSED\n"
        <<"LIVE_FORGED_PROMOTION_REJECTED: PASSED\n"
        <<std::flush;

    std::array<std::size_t,3> route{0,1,2};

    const auto pipeline=[&](
        std::uint32_t position,
        std::uint32_t token
    ) {
        std::optional<bc::Tensor> activation;
        bp::ModelDigest digest{};

        for (std::size_t stage=0;stage<3;++stage) {
            const auto i=route[stage];

            const auto operation=next(
                i,rw::Kind::execute,
                position,1,serials[i]
            );

            const auto binding=rw::binding(
                operation.command,
                operation.command.sequence
            );

            std::unique_ptr<bp::Frame> input;

            if (stage==0) {
                const std::array<std::uint32_t,1> ids{token};

                input=bp::Frame::make_tokens(
                    binding,position,ids,rw::limits,buffers
                );
            } else {
                fr::check(
                    activation.has_value(),
                    "Missing prior validated activation"
                );

                input=bp::Frame::make_tensor(
                    bp::Kind::activation,binding,position,
                    *activation,rw::limits,buffers
                );
            }

            auto result=perform(i,operation,input.get());

            fr::check(
                result.tensor.has_value() &&
                result.reply.result==position+1 &&
                dispatch[i]->position()==position+1,
                "Incomplete standby pipeline operation"
            );

            digest=result.digest;
            activation.emplace(std::move(*result.tensor));
        }

        fr::check(
            activation.has_value(),
            "Missing standby pipeline output"
        );

        return std::make_pair(std::move(*activation),digest);
    };

    const auto write_row=[&](
        const char* filename,
        const bc::Tensor& tensor
    ) {
        std::ofstream file(output/filename,std::ios::binary);
        fr::check(bool(file),"Cannot create logit output");
        export_logits(file,tensor);
        file.close();
        fr::check(bool(file),"Logit output close failed");
    };

    std::optional<bc::Tensor> last;
    bp::ModelDigest last_digest{};

    {
        std::ofstream file(
            output/"prompt.f32",std::ios::binary
        );

        fr::check(bool(file),"Cannot create prompt output");

        for (std::uint32_t pos=0;pos<prompt.size();++pos) {
            auto result=pipeline(pos,prompt[pos]);
            export_logits(file,result.first);
            last.emplace(std::move(result.first));
            last_digest=result.second;
        }

        file.close();
        fr::check(bool(file),"Prompt output close failed");
    }

    append(
        store,identity,
        ej::Ready{8,spec.seed,last_digest}
    );

    bc::Sampler sampler(spec.seed);

    const auto first_before=sampler.state();

    const auto first=sampler.select(
        last->values().last(49152),spec.sampling,buffers
    );

    fr::check(
        first==42 && sampler.state()!=first_before,
        "Unexpected first seeded token"
    );

    {
        auto result=pipeline(8,first);

        write_row("next.f32",result.first);

        append(
            store,identity,
            ej::Commit{
                0,8,first,first_before,
                sampler.state(),result.second
            }
        );

        last.emplace(std::move(result.first));
        last_digest=result.second;
    }

    const auto committed=store.snapshot();
    const auto& durable=committed.get(identity);

    fr::check(
        durable.output_count==1 &&
        durable.position()==9 &&
        durable.phase==ej::Phase::ready &&
        durable.sampler_state==sampler.state() &&
        committed.sequence()==13,
        "First durable token boundary invalid"
    );

    std::cout
        <<"FIRST_DURABLE_TOKEN_COMMITTED: PASSED\n"
        <<"STANDBY_CONTROLLER_PID="<<controller_pid
        <<std::endl;

    const auto second_before=sampler.state();

    const auto second=sampler.select(
        last->values().last(49152),spec.sampling,buffers
    );

    const auto second_after=sampler.state();

    fr::check(
        second==198 && second_after!=second_before,
        "Unexpected second seeded token"
    );

    std::cout
        <<"INTERRUPTED_SELECTION token="<<second
        <<" before="<<second_before
        <<" after="<<second_after<<std::endl;

    bool disconnected=false;

    try {
        (void)pipeline(9,second);
    } catch (const tr::Error&) {
        disconnected=true;
    }

    fr::check(
        disconnected &&
        dispatch[1]->failed() &&
        !fr::view(registry,connections[1].device).fresh &&
        dispatch[0]->position()==10 &&
        dispatch[1]->position()==9 &&
        dispatch[2]->position()==9 &&
        dispatch[3]->position()==0 &&
        registry.snapshot(fr::tick())
            .outstanding_reservations==4 &&
        store.snapshot().sequence()==committed.sequence() &&
        store.snapshot().get(identity).output_count==1 &&
        store.snapshot().get(identity).sampler_state==
            second_before,
        "Primary loss changed the committed boundary"
    );

    fr::check(
        fs::copy_file(
            directory/"execution.journal",
            output/"failure-boundary.journal"
        ),
        "Cannot preserve actual worker-failure boundary"
    );

    std::cout
        <<"ACTUAL_PRIMARY_ACK_LOSS: PASSED\n"
        <<"UNCOMMITTED_TOKEN_AND_SAMPLER_ISOLATED: PASSED\n"
        <<"FAILED_RESERVATION_RETAINED: PASSED\n";

    wait_child(children[1],137);

    const auto failed_ticket=tickets[1];

    dispatch[1].reset();
    peers[1].reset();

    std::cout<<"FAILED_PRIMARY_SIGKILL_REAPED: PASSED\n";

    pulse_all();

    const auto promoted=registry.promote_standby(
        standby_ticket,fr::tick()
    );

    fr::check(
        promoted.has_value() &&
        promoted->owner==standby_ticket.owner &&
        promoted->resources==standby_ticket.resources &&
        promoted->serial==5 &&
        promoted->allocation==fl::Allocation::active,
        "Actual durable standby promotion failed"
    );

    tickets[3]=*promoted;

    {
        const auto state=store.snapshot();

        fr::check(
            state.incarnation()==1 &&
            state.get(identity).phase==ej::Phase::needs_replay &&
            state.get(identity).output_count==1 &&
            !state.binding_current(identity,failed_ticket,1) &&
            !state.binding_current(identity,standby_ticket,1) &&
            state.binding_current(identity,*promoted,1) &&
            state.active_route_complete(identity),
            "Promoted route ownership not fenced"
        );
    }

    fr::check(
        registry.confirm_stopped(failed_ticket) &&
        !registry.confirm_stopped(standby_ticket) &&
        registry.snapshot(fr::tick())
            .outstanding_reservations==3,
        "Exact old-ticket reconciliation failed"
    );

    std::cout
        <<"DURABLE_STANDBY_PROMOTION: PASSED\n"
        <<"OBSOLETE_ACTIVE_AND_STANDBY_TICKETS_FENCED: PASSED\n";

    route[1]=3;

    const auto old_serials=serials;

    for (const std::size_t i:{0U,2U}) {
        const auto closed=perform(
            i,next(i,rw::Kind::close,0,0,serials[i])
        );

        fr::check(
            closed.reply.used==weights[stages[i]],
            "Surviving session cleanup leaked memory"
        );

        const auto reopened=perform(
            i,next(
                i,rw::Kind::open,128,0,0,
                bw::Transition::replay_open
            )
        );

        serials[i]=reopened.reply.result;

        fr::check(
            serials[i]>old_serials[i] &&
            dispatch[i]->position()==0,
            "Surviving session was not freshly reopened"
        );

        const auto stale=next(
            i,rw::Kind::execute,0,1,old_serials[i]
        );

        rejects([&] {
            (void)dispatch[i]->run(stale,nullptr,buffers);
        });
    }

    const auto opened=perform(
        3,next(
            3,rw::Kind::open,128,0,0,
            bw::Transition::promote
        )
    );

    serials[3]=opened.reply.result;

    fr::check(
        serials[3]>0 &&
        sequences[3]==2 &&
        dispatch[3]->position()==0,
        "Prepared standby did not open promoted session"
    );

    std::cout
        <<"SURVIVOR_SESSION_SERIALS_RENEWED: PASSED\n"
        <<"PREPARED_STANDBY_OPENED_WITHOUT_RELOAD: PASSED\n";

    last.reset();

    {
        std::ofstream file(
            output/"replayed.f32",std::ios::binary
        );

        fr::check(bool(file),"Cannot create replay output");

        for (std::uint32_t pos=0;pos<durable.position();++pos) {
            const auto token=
                pos<spec.prompt_count
                    ? spec.prompt[pos]
                    : durable.output[pos-spec.prompt_count];

            auto result=pipeline(pos,token);

            export_logits(file,result.first);

            last.emplace(std::move(result.first));
            last_digest=result.second;
        }

        file.close();
        fr::check(bool(file),"Replay output close failed");
    }

    fr::check(
        last_digest==durable.logits_digest &&
        store.snapshot().get(identity).sampler_state==
            durable.sampler_state &&
        ::getpid()==controller_pid,
        "Durable standby replay mismatch"
    );

    append(
        store,identity,
        ej::Ready{
            durable.position(),
            durable.sampler_state,last_digest
        }
    );

    std::cout
        <<"DURABLE_PREFIX_RECONSTRUCTED: PASSED\n"
        <<"CONTROLLER_PROCESS_AND_INCARNATION_PRESERVED: PASSED\n";

    bc::Sampler restored(durable.sampler_state);

    const auto recovered_before=restored.state();

    const auto recovered_token=restored.select(
        last->values().last(49152),spec.sampling,buffers
    );

    fr::check(
        recovered_token==second &&
        recovered_before==second_before &&
        restored.state()==second_after,
        "Interrupted seeded selection not reproduced"
    );

    std::cout
        <<"RECOVERED_SELECTION token="<<recovered_token
        <<" before="<<recovered_before
        <<" after="<<restored.state()<<std::endl;

    {
        auto result=pipeline(9,recovered_token);

        write_row("second.f32",result.first);

        const ej::Commit commitment{
            1,9,recovered_token,recovered_before,
            restored.state(),result.second
        };

        append(store,identity,commitment);

        rejects([&] {
            append(store,identity,commitment);
        });

        const auto state=store.snapshot();

        fr::check(
            state.incarnation()==1 &&
            state.get(identity).terminal() &&
            state.get(identity).output_count==2 &&
            state.get(identity).output[0]==first &&
            state.get(identity).output[1]==second &&
            state.get(identity).sampler_state==second_after,
            "Recovered durable commitments invalid"
        );
    }

    last.reset();

    fr::check(
        buffers.snapshot().used_bytes==0,
        "Standby controller buffers leaked"
    );

    for (const auto i:route) {
        const auto closed=perform(
            i,next(i,rw::Kind::close,0,0,serials[i])
        );

        fr::check(
            closed.reply.used==weights[stages[i]],
            "Final session cleanup leaked memory"
        );

        const auto unloaded=perform(
            i,next(i,rw::Kind::unload)
        );

        fr::check(
            unloaded.reply.used==0,
            "Final model unload leaked memory"
        );
    }

    for (const auto i:route) {
        pulse_all();

        peers[i]->finish();
        wait_child(children[i],0);

        dispatch[i].reset();
        peers[i].reset();

        fr::check(
            registry.confirm_stopped(tickets[i]),
            "Exact final reservation release failed"
        );
    }

    const auto final=registry.snapshot(fr::tick());

    fr::check(
        final.outstanding_reservations==0 &&
        final.fresh_connections==0 &&
        final.reserved==fl::Resources{} &&
        ::getpid()==controller_pid &&
        store.snapshot().incarnation()==1,
        "Final durable standby ownership leaked"
    );

    for (const auto& child:children) {
        fr::check(!child.running(),"Unreaped standby child");
    }

    std::cout
        <<"SEEDED_SELECTION_REPRODUCED: PASSED\n"
        <<"NO_DUPLICATE_TOKEN_COMMITMENT: PASSED\n"
        <<"ALL_FOUR_WORKERS_REAPED: PASSED\n"
        <<"ALL_DURABLE_RESERVATIONS_RELEASED: PASSED\n"
        <<"ACTUAL_DURABLE_STANDBY_RECOVERY: PASSED\n";
}

} // namespace

int main(int argc,char** argv) {

    try {

        fr::check(
            argc==7,
            "Invalid private bound driver arguments"
        );

        const std::string scenario=argv[6];

        if (scenario=="standby-recover") {
            run_standby(
                argv[1],argv[2],argv[3],
                argv[4],argv[5]
            );
            return EXIT_SUCCESS;
        }

        fr::check(
            scenario=="bound-normal" ||
            scenario=="bound-loss" ||
            scenario=="restart-baseline" ||
            scenario=="restart-recover",
            "Invalid bound acceptance scenario"
        );

        if (scenario=="restart-recover") {

            supervise_restart(
                argv[1],argv[2],argv[3],
                argv[4],argv[5]
            );

        } else {

            run(
                argv[1],argv[2],argv[3],
                argv[4],argv[5],
                scenario=="bound-loss",
                scenario=="restart-baseline"
                    ? Recovery::baseline
                    : Recovery::none
            );
        }

        return EXIT_SUCCESS;

    } catch (const std::exception& error) {

        std::cerr<<"FAIL: "<<error.what()<<'\n';

        return EXIT_FAILURE;
    }
}
