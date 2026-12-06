#include "../src/distributed/fleet_control_runtime.hpp"
#include "../src/distributed/private_supervisor.hpp"

#include "brainkoala/distributed/resident_wire.hpp"

#include <thread>
#include <bit>

namespace fr=brainkoala::distributed::fleet_runtime;
namespace fl=brainkoala::distributed::fleet;
namespace rw=brainkoala::distributed::resident_wire;
namespace rt=brainkoala::distributed::runtime;
namespace ps=brainkoala::distributed::private_supervisor;
namespace tr=brainkoala::transport;
namespace bp=brainkoala::protocol;
namespace bc=brainkoala::core;
namespace fs=std::filesystem;

using namespace std::chrono_literals;

constexpr std::uint64_t mib=1024ULL*1024ULL;

constexpr std::array<std::uint64_t,3> weights{
    254850048,141603840,254852352
};

constexpr std::array<fl::Resources,3> needs{{
    {320*mib,1},{192*mib,1},{320*mib,1}
}};

struct Config final {
    std::string worker;
    fs::path fixture;
    fs::path roster;
    std::string model;
    fs::path output;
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
        "Unexpected resident worker exit"
    );
}

void policy(
    const Config& cfg,
    std::size_t i,
    bool enabled
) {

    const auto path=cfg.fixture/
        ("policy-"+std::to_string(i));

    const auto temporary=path.string()+".new";

    {
        std::ofstream out(temporary);

        out
            << enabled << ' '
            << needs[i].memory_bytes/mib
            << " 1 128 "
            << cfg.model << '\n';

        out.close();

        fr::check(
            bool(out),"Resident policy write failed"
        );
    }

    fs::rename(temporary,path);
}

struct Session final {
    bp::Identifier request{};
    bp::Identifier session{};
    std::array<std::uint64_t,3> serial{};
};

struct Remote final {

    std::unique_ptr<ps::Child> child;
    std::unique_ptr<fr::Peer> peer;
    std::uint64_t sequence=0;
    std::uint64_t used=0;

    rw::Command command(
        rw::Kind kind,
        const bp::ModelDigest& pin
    ) {

        rw::Command result{};

        result.kind=kind;
        result.device=peer->connection().device;
        result.epoch=peer->connection().epoch;
        result.sequence=++sequence;
        result.model=pin;

        return result;
    }

    rw::Reply perform(
        const rw::Command& command
    ) {

        const auto reply=peer->resident_operation(
            [&](tr::TlsChannel& channel,tr::Deadline deadline) {

                channel.write_wire(
                    rw::encode(command),deadline
                );

                rw::Record response{};

                channel.read_wire_exact(
                    response,deadline
                );

                return rw::decode_reply(
                    response,command
                );
            }
        );

        used=reply.used;

        return reply;
    }
};

int main(int argc,char** argv) {

    try {

        fr::check(
            argc==6,
            "Invalid resident controller arguments"
        );

        fr::check(
            std::endian::native==std::endian::little &&
            sizeof(float)==4,
            "Reference export requires little-endian FP32"
        );

        const Config cfg{
            argv[1],argv[2],argv[3],argv[4],argv[5]
        };

        const auto pin=rt::hex<32>(cfg.model);

        rt::signal_policy();

        fs::current_path(cfg.fixture);

        const auto roster=fr::load_roster(cfg.roster);

        fr::check(
            roster.size()==3,
            "Expected three trusted workers"
        );

        std::vector<fl::Enrollment> enrolled;

        for (std::size_t i=0;i<3;++i) {

            fr::check(
                roster[i].dns==rt::worker_names[i] &&
                roster[i].enrollment.domain==
                    roster[0].enrollment.domain &&
                roster[i].enrollment.domain_limit==
                    fl::Resources{1024*mib,3},
                "Unexpected shared-domain enrollment"
            );

            enrolled.push_back(
                roster[i].enrollment
            );

            policy(cfg,i,true);
        }

        fl::Registry registry(
            enrolled,fr::lease_seconds
        );

        const tr::TlsContext context(
            tr::Role::controller,
            {
                "ca.pem",
                "controller.pem",
                "controller.key"
            }
        );

        std::array<rt::Socket,3> listeners{
            rt::listen_private(),
            rt::listen_private(),
            rt::listen_private()
        };

        std::array<Remote,3> remotes;

        const auto start=[
            &
        ](
            std::size_t i,
            const std::string& label
        ) {

            auto& remote=remotes[i];

            remote.child=std::make_unique<ps::Child>();

            remote.child->launch(
                {
                    cfg.worker,
                    std::to_string(i),
                    std::to_string(rt::port(listeners[i])),
                    ps::hex_id(
                        roster[i].enrollment.device
                    ),
                    (
                        cfg.fixture/
                        ("policy-"+std::to_string(i))
                    ).string(),
                    cfg.model
                },
                cfg.fixture,
                "/dev/null",
                cfg.output/(label+".log")
            );

            remote.peer=fr::accept_peer(
                registry,roster[i],
                context,listeners[i]
            );

            fr::check(
                bool(remote.peer),
                "Resident worker enrollment failed"
            );

            remote.sequence=0;
            remote.used=0;
        };

        const auto pulse_all=[&] {

            for (auto& remote:remotes) {

                if (remote.peer) {

                    fr::check(
                        remote.peer->pulse()==
                            fr::PulseResult::renewed,
                        "Resident heartbeat failed"
                    );
                }
            }
        };

        const auto perform=[&](
            std::size_t i,
            const rw::Command& command
        ) {

            pulse_all();

            const auto result=
                remotes[i].perform(command);

            fr::check(
                result.used<=needs[i].memory_bytes,
                "Worker exceeded reserved payload memory"
            );

            return result;
        };

        for (std::size_t i=0;i<3;++i) {

            start(i,"worker-"+std::to_string(i));

            pulse_all();
        }

        const auto initial=registry.snapshot(fr::tick());

        fr::check(
            initial.fresh_connections==3 &&
            initial.schedulable_domains==1 &&
            initial.schedulable==fl::Resources{320*mib,1},
            "Shared domain capacity double-counted"
        );

        std::array<fl::Connection,3> connections{};

        for (std::size_t i=0;i<3;++i) {

            connections[i]=remotes[i].peer->connection();
        }

        const auto group=registry.reserve_group(
            connections,needs,fr::tick()
        );

        fr::check(
            group && group->size()==3,
            "Atomic resident group admission failed"
        );

        const auto snapshot=registry.snapshot(fr::tick());

        fr::check(
            snapshot.outstanding_reservations==3 &&
            snapshot.reserved==
                fl::Resources{832*mib,3} &&
            snapshot.schedulable==fl::Resources{},
            "Incorrect group reservation accounting"
        );

        std::cout
            << "SHARED_DOMAIN_GROUP_RESERVED: PASSED\n";

        for (std::size_t i=0;i<3;++i) {

            auto command=remotes[i].command(
                rw::Kind::load,pin
            );

            command.argument=i;
            command.extra=needs[i].memory_bytes;

            const auto reply=perform(i,command);

            fr::check(
                !reply.denied &&
                reply.result==weights[i] &&
                reply.used==weights[i],
                "Incorrect remote retained weight memory"
            );
        }

        std::cout
            << "THREE_REMOTE_PARTITIONS_LOADED: PASSED\n";

        const auto usage=[&] {

            std::array<std::uint64_t,3> result{};

            for (std::size_t i=0;i<3;++i) {
                result[i]=remotes[i].used;
            }

            return result;
        };

        const auto open=[&](unsigned identity) {

            Session session{
                id(identity),
                id(identity+100),
                {}
            };

            for (std::size_t i=0;i<3;++i) {

                auto command=remotes[i].command(
                    rw::Kind::open,pin
                );

                command.request=session.request;
                command.session=session.session;
                command.argument=128;

                const auto reply=perform(i,command);

                fr::check(
                    !reply.denied && reply.result>0,
                    "Remote session open failed"
                );

                session.serial[i]=reply.result;
            }

            return session;
        };

        const auto close=[&](
            const Session& session,bool denied
        ) {

            for (std::size_t i=0;i<3;++i) {

                auto command=remotes[i].command(
                    rw::Kind::close,pin
                );

                command.request=session.request;
                command.session=session.session;
                command.serial=session.serial[i];

                const auto before=remotes[i].used;

                const auto reply=perform(i,command);

                fr::check(
                    reply.denied==denied &&
                    reply.result==0 &&
                    (!denied || before==reply.used),
                    "Remote session close mismatch"
                );
            }
        };

        const bc::MemoryBudget buffers(16*mib);

        const auto execute=[&](
            const Session& session,
            std::uint32_t position,
            std::uint32_t token,
            std::ofstream& output
        ) {

            std::optional<bc::Tensor> activation;

            for (std::size_t i=0;i<3;++i) {

                pulse_all();

                auto command=remotes[i].command(
                    rw::Kind::execute,pin
                );

                command.request=session.request;
                command.session=session.session;
                command.serial=session.serial[i];
                command.argument=position;
                command.extra=1;

                const auto binding=rw::binding(
                    command,command.sequence
                );

                auto result=remotes[i].peer->resident_operation(
                    [&](tr::TlsChannel& channel,tr::Deadline deadline) {

                        channel.write_wire(
                            rw::encode(command),deadline
                        );

                        std::unique_ptr<bp::Frame> input;

                        if (i==0) {

                            const std::array<std::uint32_t,1>
                                tokens{token};

                            input=bp::Frame::make_tokens(
                                binding,position,
                                tokens,rw::limits,buffers
                            );

                        } else {

                            fr::check(
                                activation.has_value(),
                                "Missing routed activation"
                            );

                            input=bp::Frame::make_tensor(
                                bp::Kind::activation,
                                binding,position,
                                *activation,
                                rw::limits,buffers
                            );
                        }

                        channel.send(*input,deadline);

                        auto response=channel.receive(
                            rw::limits,buffers,deadline,
                            bp::Expected{
                                i==2
                                    ? bp::Kind::logits
                                    : bp::Kind::activation,
                                binding
                            }
                        );

                        fr::check(
                            response->layout().position==position &&
                            response->layout().rows==1,
                            "Incorrect routed output layout"
                        );

                        rw::Record raw{};

                        channel.read_wire_exact(
                            raw,deadline
                        );

                        const auto reply=rw::decode_reply(
                            raw,command
                        );

                        fr::check(
                            !reply.denied &&
                            reply.result==position+1 &&
                            reply.used<=needs[i].memory_bytes,
                            "Incorrect remote execution acknowledgement"
                        );

                        remotes[i].used=reply.used;

                        return response->decode_tensor(
                            buffers
                        );
                    }
                );

                activation.emplace(std::move(result));
            }

            fr::check(
                activation &&
                activation->values().size()==49152,
                "Incorrect remote vocabulary output"
            );

            output.write(
                reinterpret_cast<const char*>(
                    activation->values().data()
                ),
                static_cast<std::streamsize>(
                    activation->values().size()*sizeof(float)
                )
            );

            fr::check(
                bool(output),"Remote logit write failed"
            );
        };

        std::ofstream a_file(
            cfg.output/"a.f32",std::ios::binary
        );

        std::ofstream b_file(
            cfg.output/"b.f32",std::ios::binary
        );

        std::ofstream c_file(
            cfg.output/"c.f32",std::ios::binary
        );

        fr::check(
            bool(a_file) && bool(b_file) && bool(c_file),
            "Cannot open remote reference outputs"
        );

        const std::array<std::uint32_t,8> a_tokens{
            1,42,42,123,49151,7,198,123
        };

        const std::array<std::uint32_t,3> b_tokens{
            1,42,123
        };

        const auto a=open(1);
        const auto a_only=usage();

        const auto b=open(2);
        const auto both=usage();

        for (std::size_t i=0;i<3;++i) {

            fr::check(
                both[i]>a_only[i] &&
                a_only[i]>weights[i],
                "Remote session cache accounting failed"
            );

            auto command=remotes[i].command(
                rw::Kind::open,pin
            );

            command.request=id(3);
            command.session=id(103);
            command.argument=128;

            const auto reply=perform(i,command);

            fr::check(
                reply.denied &&
                reply.used==both[i],
                "Remote session limit bypassed"
            );
        }

        for (std::size_t i=0;i<b_tokens.size();++i) {

            execute(
                a,static_cast<std::uint32_t>(i),
                a_tokens[i],a_file
            );

            execute(
                b,static_cast<std::uint32_t>(i),
                b_tokens[i],b_file
            );
        }

        close(b,false);

        fr::check(
            usage()==a_only,
            "Remote B session cleanup changed A"
        );

        for (
            std::size_t i=b_tokens.size();
            i<a_tokens.size();
            ++i
        ) {

            execute(
                a,static_cast<std::uint32_t>(i),
                a_tokens[i],a_file
            );
        }

        close(a,false);

        fr::check(
            usage()==weights,
            "Remote A session cleanup leaked payload"
        );

        fr::check(
            registry.snapshot(fr::tick())
                .outstanding_reservations==3,
            "Session close released retained model reservations"
        );

        std::cout
            << "REMOTE_INTERLEAVED_SESSIONS: PASSED\n"
            << "REMOTE_CACHE_CLEANUP: PASSED\n"
            << "RETAINED_WEIGHT_RESERVATIONS: PASSED\n";

        const auto c=open(1);

        for (std::size_t i=0;i<3;++i) {

            fr::check(
                c.serial[i]>a.serial[i],
                "Remote session serial did not advance"
            );
        }

        close(a,true);

        std::cout
            << "REMOTE_STALE_TICKETS_REJECTED: PASSED\n";

        for (std::size_t i=0;i<a_tokens.size();++i) {

            execute(
                c,static_cast<std::uint32_t>(i),
                a_tokens[i],c_file
            );
        }

        close(c,false);

        fr::check(
            usage()==weights,
            "Repeated remote session leaked memory"
        );

        a_file.close();
        b_file.close();
        c_file.close();

        fr::check(
            bool(a_file) && bool(b_file) && bool(c_file),
            "Reference output close failed"
        );

        fr::check(
            buffers.snapshot().used_bytes==0,
            "Controller frame payload leaked"
        );

        std::cout
            << "REMOTE_REPEATED_SESSIONS: PASSED\n";

        // Explicit model unload must leave each worker
        // connected while the supervisor releases its
        // reservation.
        for (std::size_t i=0;i<3;++i) {

            auto command=remotes[i].command(
                rw::Kind::unload,pin
            );

            const auto reply=perform(i,command);

            fr::check(
                !reply.denied &&
                reply.used==0 &&
                reply.result==0,
                "Remote unload was not confirmed"
            );

            fr::check(
                registry.confirm_stopped((*group)[i]),
                "Remote model reservation cleanup failed"
            );

            fr::check(
                fr::view(
                    registry,connections[i].device
                ).fresh,
                "Model unload disconnected worker"
            );
        }

        fr::check(
            registry.snapshot(fr::tick())
                .outstanding_reservations==0,
            "Group reservations not fully released"
        );

        pulse_all();

        std::cout
            << "REMOTE_UNLOAD_WITH_CONNECTION_RETAINED: PASSED\n";

        for (auto& remote:remotes) {

            remote.peer->finish();

            wait_child(*remote.child,0);

            remote.peer.reset();
        }

        // Independent real negative case: retain actual
        // weights, withdraw local consent, and verify
        // reservation fencing until process cleanup.
        start(0,"withdrawal-worker");

        pulse_all();

        const auto reservation=registry.reserve(
            remotes[0].peer->connection(),
            needs[0],fl::Allocation::active,fr::tick()
        );

        fr::check(
            reservation.has_value(),
            "Withdrawal test reservation failed"
        );

        auto load=remotes[0].command(
            rw::Kind::load,pin
        );

        load.argument=0;
        load.extra=needs[0].memory_bytes;

        const auto loaded=perform(0,load);

        fr::check(
            !loaded.denied &&
            loaded.used==weights[0],
            "Withdrawal model load failed"
        );

        policy(cfg,0,false);

        fr::check(
            remotes[0].peer->pulse()==
                fr::PulseResult::transport_closed,
            "Withdrawn local consent did not stop worker"
        );

        fr::check(
            registry.snapshot(fr::tick())
                .outstanding_reservations==1,
            "Consent withdrawal released unconfirmed reservation"
        );

        wait_child(*remotes[0].child,1);

        fr::check(
            registry.confirm_stopped(*reservation),
            "Withdrawal reservation cleanup failed"
        );

        remotes[0].peer.reset();

        const auto final=registry.snapshot(fr::tick());

        fr::check(
            final.fresh_connections==0 &&
            final.outstanding_reservations==0 &&
            final.reserved==fl::Resources{},
            "Final remote cleanup incomplete"
        );

        std::cout
            << "REAL_RESIDENT_CONSENT_WITHDRAWAL: PASSED\n"
            << "ALL_REMOTE_RESERVATIONS_RELEASED: PASSED\n"
            << "PERSISTENT_REMOTE_RESIDENT_ACCEPTANCE: PASSED\n";

        return 0;

    } catch (const std::exception& error) {

        std::cerr << "FAIL: " << error.what() << '\n';

        return 1;
    }
}
