#include "fleet_control_runtime.hpp"
#ifdef BRAINKOALA_RESIDENT_WORKER
#include "resident_runtime.hpp"
#include "link_probe_runtime.hpp"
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
            fault=="replay" || fault=="obsolete",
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

        std::cout
            << "FLEET_CONNECTED identity=" << identity
            << " epoch=" << epoch
            << " pid=" << ::getpid()
            << std::endl;

        auto expiry=startup+
            std::chrono::seconds(fr::lease_seconds);

        std::uint64_t sequence=0;

#ifdef BRAINKOALA_RESIDENT_WORKER
        brainkoala::distributed::resident_runtime::Executor
            executor(device,epoch,model,argv[4]);

        std::uint64_t probe_sequence=1;
#endif

        for (;;) {

#ifdef BRAINKOALA_RESIDENT_WORKER

            fc::Record raw{};

            channel.read_wire_exact(raw,expiry);

            namespace lp=
                brainkoala::distributed::link_probe;

            namespace lpr=
                brainkoala::distributed::link_probe_runtime;

            if (lp::is_probe(raw)) {

                fr::check(
                    !executor.loaded(),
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
                message.sequence==sequence+1,
                "Obsolete or invalid fleet poll"
            );

            const auto received=tr::Clock::now();

            const auto operation=std::min(
                expiry,received+3s
            );

#ifdef BRAINKOALA_RESIDENT_WORKER

            executor.ensure_live(expiry);

#endif

            if (message.kind==fc::Kind::stop) {

#ifdef BRAINKOALA_RESIDENT_WORKER

                fr::check(
                    !executor.loaded(),
                    "Unload resident weights before stopping"
                );

#endif

                fr::send(
                    channel,
                    {
                        fc::Kind::stopped,
                        device,epoch,message.sequence,{}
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
                device,epoch,message.sequence,offer
            };

#ifdef BRAINKOALA_FLEET_TEST_FAULTS

            if (message.sequence==2) {

                if (fault=="replay") {

                    reply.sequence=1;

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
                device,epoch,message.sequence,{}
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
