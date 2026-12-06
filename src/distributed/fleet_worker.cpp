#include "fleet_control_runtime.hpp"
#ifdef BRAINKOALA_RESIDENT_WORKER
#include "resident_runtime.hpp"
#include "brainkoala/distributed/bound_resident_wire.hpp"
#include "link_probe_runtime.hpp"
#include "brainkoala/distributed/calibration_wire.hpp"
#endif

namespace fr=brainkoala::distributed::fleet_runtime;
namespace fc=brainkoala::distributed::fleet_control;
namespace fl=brainkoala::distributed::fleet;
namespace rt=brainkoala::distributed::runtime;
namespace tr=brainkoala::transport;

using namespace std::chrono_literals;

int main(int argc,char** argv) {

    try {

#ifdef BRAINKOALA_FLEET_TEST_FAULTS

        fr::check(argc==7,"Invalid fault-worker arguments");

        const std::string fault=argv[6];

        fr::check(
            fault=="replay" || fault=="obsolete" ||
            fault=="incarnation" || fault=="downgrade",
            "Unsupported fleet test fault"
        );

#else

        fr::check(argc==6,"Invalid fleet-worker arguments");

#endif

        rt::signal_policy();

        const auto identity=rt::number(argv[1]);
        const auto port=rt::number(argv[2]);

#ifdef BRAINKOALA_RESIDENT_WORKER
        constexpr unsigned worker_limit=4;
#else
        constexpr unsigned worker_limit=3;
#endif

        fr::check(
            identity<worker_limit && port>0 && port<=65535,
            "Invalid private worker identity or port"
        );

        const auto device=rt::hex<16>(argv[3]);
        const auto model=rt::hex<32>(argv[5]);

        const auto initial_offer=fr::inspect_local(
            argv[4],model
        );

        const std::string prefix=
            "worker-"+std::to_string(identity);

        const tr::TlsContext context(
            tr::Role::worker,
            {
                "ca.pem",
                prefix+".pem",
                prefix+".key"
            }
        );

        const auto startup=tr::Clock::now();
        const auto deadline=startup+3s;

        tr::TlsChannel channel(
            context,
            fr::low_latency_socket(
                rt::connect_private(
                    static_cast<unsigned>(port),deadline
                )
            ),
            rt::controller_name,
            deadline
        );

        fr::send(
            channel,
            {
                fc::Kind::hello,
                device,0,0,initial_offer
            },
            deadline
        );

        const auto welcome=fr::receive(channel,deadline);

        const fc::Message rejected{
            fc::Kind::rejected,device,0,0,{}
        };

        if (welcome==rejected) {

            channel.shutdown(deadline);

            std::cout
                << "FLEET_CONNECTION_REJECTED\n";

            return 42;
        }

        fr::check(
            welcome.kind==fc::Kind::welcome &&
            welcome.device==device &&
            welcome.epoch>0 &&
            welcome.sequence==0,
            "Invalid authenticated fleet welcome"
        );

        const auto epoch=welcome.epoch;
        const auto incarnation=welcome.incarnation;

        std::cout
            << "FLEET_CONNECTED identity=" << identity
            << " epoch=" << epoch
            << " incarnation=" << incarnation
            << " pid=" << ::getpid()
            << std::endl;

        auto expiry=startup+
            std::chrono::seconds(fr::lease_seconds);

        std::uint64_t sequence=0;

#ifdef BRAINKOALA_RESIDENT_WORKER
        brainkoala::distributed::resident_runtime::Executor
            executor(device,epoch,model,argv[4]);

        std::uint64_t probe_sequence=1;

        namespace cw=
            brainkoala::distributed::calibration_wire;

        namespace rrt=
            brainkoala::distributed::resident_runtime;

        cw::State calibration_state;

        std::unique_ptr<rrt::Executor> calibrator;

        bool resident_started=false;

        namespace bw=
            brainkoala::distributed::bound_resident_wire;

        std::optional<bw::Guard> bound_guard;

        if (incarnation>0) {

            bound_guard.emplace(
                fl::Connection{device,epoch},
                incarnation,model
            );
        }
#endif

        for (;;) {

#ifdef BRAINKOALA_RESIDENT_WORKER

            fc::Record raw{};

            channel.read_wire_exact(raw,expiry);

            namespace lp=
                brainkoala::distributed::link_probe;

            namespace lpr=
                brainkoala::distributed::link_probe_runtime;

            if (bw::is_prefix(raw)) {

                fr::check(
                    bound_guard.has_value() &&
                    !calibrator &&
                    !calibration_state.active(),
                    "Bound resident traffic requires durable control"
                );

                const auto deadline=std::min(
                    expiry,tr::Clock::now()+8s
                );

                bw::Packet packet{};
                packet.prefix=raw;

                channel.read_wire_exact(
                    packet.resident,deadline
                );

                const auto envelope=bw::decode(packet);

                bound_guard->verify(envelope);

                resident_started=true;

                const auto reply=executor.process(
                    channel,packet.resident,deadline,
                    nullptr,true
                );

                bound_guard->complete(
                    envelope,reply
                );

#ifdef BRAINKOALA_RESIDENT_TEST_FAULTS
                const auto* withhold=std::getenv(
                    "BK_PRIVATE_UNACKED_CRASH"
                );

                if (
                    withhold &&
                    std::string(withhold)=="1" &&
                    incarnation==1 &&
                    envelope.stage==0 &&
                    envelope.command.kind==
                        brainkoala::distributed::resident_wire::
                            Kind::execute &&
                    envelope.command.argument==9 &&
                    envelope.command.extra==1
                ) {

                    fr::check(
                        !reply.denied &&
                        reply.result==10 &&
                        bound_guard->position()==10,
                        "Withheld acknowledgement boundary invalid"
                    );

                    std::cout
                        <<"BOUND_ACK_WITHHELD incarnation="
                        <<incarnation
                        <<" epoch="<<epoch
                        <<" reservation="
                        <<envelope.reservation.serial
                        <<" stage="<<envelope.stage
                        <<" sequence="
                        <<envelope.command.sequence
                        <<" position="<<bound_guard->position()
                        <<std::endl;

                    // Only the isolated test worker stops.
                    // It cannot send an acknowledgement.
                    (void)std::raise(SIGSTOP);

                    throw std::runtime_error(
                        "Withheld-ACK worker unexpectedly resumed"
                    );
                }
#endif

                const auto response=bw::encode_reply(
                    envelope,reply
                );

                channel.write_wire(
                    response.prefix,deadline
                );

                channel.write_wire(
                    response.resident,deadline
                );

                std::cout
                    << "BOUND_RESIDENT_ACK incarnation="
                    << envelope.incarnation
                    << " epoch=" << epoch
                    << " reservation="
                    << envelope.reservation.serial
                    << " stage=" << envelope.stage
                    << " sequence="
                    << envelope.command.sequence
                    << " operation="
                    << static_cast<unsigned>(
                        envelope.command.kind
                    )
                    << " position="
                    << bound_guard->position()
                    << std::endl;

                continue;
            }

            if (cw::is_record(raw)) {

                fr::check(
                    incarnation==0,
                    "Durable resident commands require execution binding"
                );

                fr::check(
                    !resident_started &&
                    !executor.loaded(),
                    "Calibration requires pre-admission state"
                );

                const auto command=cw::decode(raw);

                fr::check(
                    command.owner==fl::Connection{device,epoch} &&
                    command.model==model,
                    "Calibration connection binding mismatch"
                );

                calibration_state.require(command);

                const auto deadline=std::min(
                    expiry,tr::Clock::now()+8s
                );

                const auto phase=cw::phase(
                    command.sequence
                );

                if (phase==1) {

                    fr::check(
                        !calibrator,
                        "Calibration executor already active"
                    );

                    calibrator=std::make_unique<rrt::Executor>(
                        device,epoch,model,argv[4]
                    );

                } else {

                    fr::check(
                        bool(calibrator),
                        "Missing temporary calibration executor"
                    );
                }

                std::uint64_t local_forward_us=0;

                const auto reply=calibrator->process(
                    channel,
                    brainkoala::distributed::resident_wire::encode(
                        cw::resident_command(command)
                    ),
                    deadline,
                    &local_forward_us
                );

                fr::check(
                    !reply.denied,
                    "Calibration resident operation denied"
                );

                if (phase==cw::round_commands) {

                    fr::check(
                        !calibrator->loaded() &&
                        reply.used==0,
                        "Calibration cleanup incomplete"
                    );

                    calibrator.reset();
                }

                channel.write_wire(
                    cw::encode_reply(
                        command,
                        {
                            reply.result,
                            reply.used,
                            local_forward_us
                        }
                    ),
                    deadline
                );

                calibration_state.commit(command);

                std::cout
                    << "CALIBRATION_ACK sequence="
                    << command.sequence
                    << " stage=" << command.stage
                    << " reservation=" << command.reservation
                    << " phase=" << phase
                    << std::endl;

                continue;
            }

            if (lp::is_probe(raw)) {

                fr::check(
                    incarnation==0,
                    "Durable resident commands require execution binding"
                );

                fr::check(
                    !executor.loaded() &&
                    !calibrator,
                    "Probes require an idle unloaded worker"
                );

                const auto deadline=std::min(
                    expiry,tr::Clock::now()+3s
                );

                const auto allowed=[&] {

                    const auto current=fr::inspect_local(
                        argv[4],model
                    );

                    fr::check(
                        current.enabled &&
                        !current.draining &&
                        fl::fits(
                            {1024*1024,1},
                            fl::minimum(
                                current.available,
                                current.consent
                            )
                        ) &&
                        tr::Clock::now()<deadline,
                        "Local probe consent unavailable"
                    );
                };

                lpr::serve(
                    channel,raw,
                    fl::Connection{device,epoch},
                    model,probe_sequence,
                    deadline,allowed
                );

                std::cout
                    << "PROBE_COMMAND sequence="
                    << probe_sequence
                    << " phase="
                    << static_cast<unsigned>(
                        lp::phase(probe_sequence)
                    )
                    << std::endl;

                ++probe_sequence;

                continue;
            }

            if (
                brainkoala::distributed::resident_wire
                    ::is_command(raw)
            ) {

                fr::check(
                    incarnation==0,
                    "Durable resident commands require execution binding"
                );

                fr::check(
                    !calibrator &&
                    !calibration_state.active(),
                    "Resident execution during calibration"
                );

                resident_started=true;

                executor.process(
                    channel,raw,
                    std::min(expiry,tr::Clock::now()+8s)
                );

                continue;
            }

            const auto message=fc::decode(raw);

#else

            const auto message=fr::receive(
                channel,expiry
            );

#endif

            fr::check(
                sequence<
                    std::numeric_limits<std::uint64_t>::max() &&
                message.device==device &&
                message.epoch==epoch &&
                message.incarnation==incarnation &&
                message.sequence==sequence+1,
                "Obsolete or invalid fleet poll"
            );

            const auto received=tr::Clock::now();

            const auto operation=std::min(
                expiry,received+3s
            );

#ifdef BRAINKOALA_RESIDENT_WORKER

            executor.ensure_live(expiry);

            if (calibrator) {
                calibrator->ensure_live(expiry);
            }

#endif

            if (message.kind==fc::Kind::stop) {

#ifdef BRAINKOALA_RESIDENT_WORKER

                fr::check(
                    !executor.loaded() &&
                    !calibrator &&
                    !calibration_state.active(),
                    "Unload resident and calibration weights before stopping"
                );

#endif

                fr::send(
                    channel,
                    {
                        fc::Kind::stopped,
                        device,epoch,message.sequence,{},
                        incarnation
                    },
                    operation
                );

                channel.shutdown(operation);

                std::cout
                    << "FLEET_GRACEFUL_STOP: PASSED\n";

                return 0;
            }

            fr::check(
                message.kind==fc::Kind::poll,
                "Unexpected fleet controller command"
            );

            // The controller cannot raise local resource
            // consent. Read the local policy on every poll.
            const auto offer=fr::inspect_local(
                argv[4],model
            );

            fc::Message reply{
                fc::Kind::update,
                device,epoch,message.sequence,offer,
                incarnation
            };

#ifdef BRAINKOALA_FLEET_TEST_FAULTS

            if (message.sequence==2) {

                if (fault=="replay") {

                    reply.sequence=1;

                } else if (fault=="incarnation") {

                    fr::check(
                        incarnation>1,
                        "Incarnation fault requires restart"
                    );

                    reply.incarnation=incarnation-1;

                } else if (fault=="downgrade") {

                    fr::check(
                        incarnation>0,
                        "Downgrade fault requires durable control"
                    );

                    reply.incarnation=0;

                } else {

                    fr::check(
                        epoch>1,
                        "Obsolete-epoch test requires reconnect"
                    );

                    reply.epoch=epoch-1;
                }

                std::cout
                    << "TEST_FAULT_SENT " << fault
                    << std::endl;
            }

#endif

            fr::send(channel,reply,operation);

            const fc::Message expected{
                fc::Kind::accepted,
                device,epoch,message.sequence,{},incarnation
            };

            fr::check(
                fr::receive(channel,operation)==expected,
                "Fleet heartbeat acknowledgement mismatch"
            );

            sequence=message.sequence;

            // Renew only after the authenticated controller
            // acknowledges the exact heartbeat.
            expiry=received+
                std::chrono::seconds(fr::lease_seconds);

            std::cout
                << "IDLE_HEARTBEAT_ACK identity=" << identity
                << " epoch=" << epoch
                << " sequence=" << sequence
                << " enabled=" << offer.enabled
                << " physical=" << offer.physical.memory_bytes
                << " available=" << offer.available.memory_bytes
                << " consent=" << offer.consent.memory_bytes
                << " cpu_affinity=" << offer.physical.cpu_threads
                << std::endl;
        }

    } catch (const tr::Error& error) {

        std::cerr
            << "FLEET_TRANSPORT_STOP: "
            << error.what() << '\n';

        return 1;

    } catch (const std::exception& error) {

        std::cerr << "FAIL: " << error.what() << '\n';

        return 1;
    }
}
