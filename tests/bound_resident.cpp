#include "../src/distributed/bound_resident_runtime.hpp"
#include "../src/distributed/private_supervisor.hpp"

#include "brainkoala/core/generation.hpp"

#include <bit>
#include <cstdlib>
#include <thread>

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

void run(
    const std::string& worker,
    const fs::path& fixture,
    const fs::path& roster_path,
    const std::string& model,
    const fs::path& output,
    bool loss
) {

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

    fr::check(
        fs::create_directory(directory),
        "Cannot create isolated journal directory"
    );

    fs::permissions(
        directory,
        fs::perms::owner_all,
        fs::perm_options::replace
    );

    es::Store store(
        directory,es::OpenMode::create_new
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
    spec.sampling.temperature=0.0;
    spec.output_limit=1;
    spec.eos=2;
    spec.prompt_count=8;
    spec.prefill_rows=1;

    std::copy(
        prompt.begin(),prompt.end(),
        spec.prompt.begin()
    );

    append(store,identity,spec);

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
            output/("worker-"+std::to_string(stage)+".log")
        );

        peers[stage]=fr::accept_peer(
            registry,roster[stage],
            context,listeners[stage]
        );

        fr::check(
            bool(peers[stage]) &&
            peers[stage]->incarnation()==1,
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
            1,kind,sequences[stage]+1,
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

            auto result=perform(
                stage,operation,input.get()
            );

            fr::check(
                result.tensor.has_value() &&
                result.reply.result==position+1 &&
                dispatch[stage]->position()==position+1,
                "Incomplete bound neural operation"
            );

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
        output/"prompt.f32",std::ios::binary
    );

    fr::check(
        bool(logits),"Cannot create bound prompt output"
    );

    std::optional<bc::Tensor> last;
    bp::ModelDigest last_digest{};

    for (
        std::uint32_t position=0;
        position<prompt.size();
        ++position
    ) {

        auto result=pipeline(
            position,prompt[position]
        );

        export_logits(logits,result.first);

        last.emplace(std::move(result.first));

        last_digest=result.second;
    }

    logits.close();

    fr::check(
        bool(logits),"Prompt output close failed"
    );

    append(
        store,identity,
        ej::Ready{8,11,last_digest}
    );

    fr::check(
        store.snapshot().get(identity).phase==
            ej::Phase::ready,
        "Actual durable prefill boundary not committed"
    );

    std::cout
        <<"ACTUAL_BOUND_PREFILL_COMMITTED: PASSED\n";

    fr::check(last.has_value(),"Missing generation logits");

    bc::Sampler sampler(spec.seed);

    const auto sampler_before=sampler.state();

    const auto token=sampler.select(
        last->values().last(49152),
        spec.sampling,buffers
    );

    if (loss) {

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
            loss && stage==2 ? 12 : 13;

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
    if (!loss) {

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
            (loss ? 0U : 1U),
        "Final durable bound ownership mismatch"
    );

    for (const auto& child:children) {

        fr::check(
            !child.running(),
            "Unreaped bound child"
        );
    }

    std::cout
        <<(
            loss
                ? "ACTUAL_BOUND_LOSS_ACCEPTANCE: PASSED\n"
                : "ACTUAL_BOUND_RESIDENT_ACCEPTANCE: PASSED\n"
        );
}

} // namespace

int main(int argc,char** argv) {

    try {

        fr::check(
            argc==7,
            "Invalid private bound driver arguments"
        );

        const std::string scenario=argv[6];

        fr::check(
            scenario=="bound-normal" ||
            scenario=="bound-loss",
            "Invalid bound acceptance scenario"
        );

        run(
            argv[1],argv[2],argv[3],
            argv[4],argv[5],
            scenario=="bound-loss"
        );

        return EXIT_SUCCESS;

    } catch (const std::exception& error) {

        std::cerr<<"FAIL: "<<error.what()<<'\n';

        return EXIT_FAILURE;
    }
}
