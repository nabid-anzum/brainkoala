#include "../src/distributed/fleet_control_runtime.hpp"
#include "../src/distributed/private_supervisor.hpp"

#include "brainkoala/distributed/durable_fleet.hpp"

#include <thread>
#include <cstdlib>
#include <cerrno>
#include <csignal>
#include <sys/wait.h>

namespace fr=brainkoala::distributed::fleet_runtime;
namespace fl=brainkoala::distributed::fleet;
namespace rt=brainkoala::distributed::runtime;
namespace tr=brainkoala::transport;
namespace ps=brainkoala::distributed::private_supervisor;
namespace fs=std::filesystem;
namespace fc=brainkoala::distributed::fleet_control;
namespace df=brainkoala::distributed::durable_fleet;
namespace es=brainkoala::distributed::execution_store;

using namespace std::chrono_literals;

constexpr std::uint64_t mib=1024ULL*1024ULL;

struct Configuration final {
    std::string worker;
    std::string fault_worker;
    fs::path fixture;
    fs::path roster;
    std::string model;
    fs::path output;
};

void wait_child(ps::Child& child,int expected) {

    const auto deadline=tr::Clock::now()+4s;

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
        !child.running() &&
        child.code()==expected,
        "Unexpected fleet child process result"
    );
}

void policy(
    const Configuration& config,
    std::size_t identity,
    bool enabled,
    unsigned memory
) {

    const auto path=config.fixture/
        ("policy-"+std::to_string(identity));

    const auto temporary=path.string()+".new";

    {
        std::ofstream out(temporary);

        out
            << enabled << ' '
            << memory << " 1 128 "
            << config.model << '\n';

        out.close();

        fr::check(out.good(),"Local policy write failed");
    }

    fs::rename(temporary,path);
}

std::unique_ptr<ps::Child> launch(
    const Configuration& config,
    const std::vector<fr::EnrolledDevice>& roster,
    std::size_t certificate,
    std::size_t claimed,
    const rt::Socket& listener,
    const std::string& label,
    const std::string& fault={}
) {

    auto child=std::make_unique<ps::Child>();

    std::vector<std::string> arguments{
        fault.empty() ? config.worker : config.fault_worker,
        std::to_string(certificate),
        std::to_string(rt::port(listener)),
        ps::hex_id(roster.at(claimed).enrollment.device),
        (
            config.fixture/
            ("policy-"+std::to_string(certificate))
        ).string(),
        config.model
    };

    if (!fault.empty()) {
        arguments.push_back(fault);
    }

    child->launch(
        arguments,
        config.fixture,
        "/dev/null",
        config.output/(label+".log")
    );

    return child;
}

void durable_restart(
    const Configuration& config,
    const std::vector<fr::EnrolledDevice>& roster
) {

    std::vector<fl::Enrollment> enrollments;

    for (const auto& entry:roster) {
        enrollments.push_back(entry.enrollment);
    }

    policy(config,0,true,192);
    policy(config,1,true,320);

    const auto directory=config.output/"durable-store";

    fr::check(
        fs::create_directory(directory),
        "Cannot create isolated execution store"
    );

    const auto listener=rt::listen_private();

    // The test supervisor survives independently of
    // both controller processes and owns worker handles.
    std::cout<<std::flush;
    std::cerr<<std::flush;

    const auto controller=::fork();

    fr::check(controller>=0,"Controller fork failed");

    if (controller==0) {

        try {

            es::Store store(
                directory,es::OpenMode::create_new
            );

            df::JournalPersistence persistence(store);

            fl::Registry registry(
                enrollments,fr::lease_seconds,&persistence
            );

            fr::check(
                registry.controller_incarnation()==1,
                "Invalid first controller incarnation"
            );

            const tr::TlsContext context(
                tr::Role::controller,
                {"ca.pem","controller.pem","controller.key"}
            );

            auto peer=fr::accept_peer(
                registry,roster[0],context,listener
            );

            fr::check(
                peer &&
                peer->incarnation()==1 &&
                peer->connection().epoch==1 &&
                peer->pulse()==fr::PulseResult::renewed,
                "First durable TLS connection failed"
            );

            const auto reservation=registry.reserve(
                peer->connection(),
                {64*mib,1},
                fl::Allocation::active,
                fr::tick()
            );

            fr::check(
                reservation &&
                reservation->serial==1 &&
                store.snapshot().fleet_snapshot()
                    .entries[0].reservation==reservation,
                "First reservation was not persisted"
            );

            bool execution_blocked=false;

            try {

                peer->resident_operation(
                    [](tr::TlsChannel&,tr::Deadline) {
                        throw std::logic_error(
                            "Unbound execution callback entered"
                        );
                    }
                );

            } catch (const std::runtime_error&) {

                execution_blocked=true;
            }

            fr::check(
                execution_blocked,
                "Unbound durable resident operation accepted"
            );

            std::cout
                << "DURABLE_UNBOUND_EXECUTION_REJECTED: PASSED\n"
                << "DURABLE_TLS_RESERVATION_COMMITTED: PASSED\n"
                << std::flush;

            // No graceful disconnect, destructor, or cleanup
            // may run in this controller process.
            (void)::raise(SIGKILL);

            ::_exit(92);

        } catch (const std::exception& error) {

            std::cerr<<error.what()<<'\n';
            ::_exit(91);
        }
    }

    auto original=launch(
        config,roster,0,0,listener,"before-controller-crash"
    );

    int status=0;
    pid_t waited=0;

    do {
        waited=::waitpid(controller,&status,0);
    } while (waited<0 && errno==EINTR);

    fr::check(
        waited==controller &&
        WIFSIGNALED(status) &&
        WTERMSIG(status)==SIGKILL,
        "Expected actual controller SIGKILL"
    );

    std::cout
        << "AUTHENTICATED_CONTROLLER_SIGKILL: PASSED\n";

    // Reopen the same real journal after the first
    // controller is dead.
    es::Store store(
        directory,es::OpenMode::recover_existing
    );

    df::JournalPersistence persistence(store);

    fl::Registry registry(
        enrollments,fr::lease_seconds,&persistence
    );

    const auto recovered=store.snapshot().fleet_snapshot();

    fr::check(
        registry.controller_incarnation()==2 &&
        recovered.controller_incarnation==2 &&
        recovered.count==1 &&
        recovered.next_serial==2 &&
        recovered.entries[0].reservation.has_value() &&
        registry.snapshot(fr::tick()).fresh_connections==0 &&
        registry.snapshot(fr::tick())
            .outstanding_reservations==1,
        "Controller restart lost durable ownership"
    );

    const auto old=*recovered.entries[0].reservation;

    const tr::TlsContext context(
        tr::Role::controller,
        {"ca.pem","controller.pem","controller.key"}
    );

    // A valid certificate must not bypass unresolved
    // ownership belonging to the original worker.
    {
        auto premature=launch(
            config,roster,0,0,listener,"premature-reconnect"
        );

        auto denied=fr::accept_peer(
            registry,roster[0],context,listener
        );

        fr::check(
            !denied,
            "Restart allowed premature authenticated reconnect"
        );

        wait_child(*premature,42);
    }

    // A sibling in the same actual physical domain
    // may connect, but cannot reuse unresolved capacity.
    auto sibling_child=launch(
        config,roster,1,1,listener,"sibling"
    );

    auto sibling=fr::accept_peer(
        registry,roster[1],context,listener
    );

    fr::check(
        sibling &&
        sibling->incarnation()==2 &&
        sibling->pulse()==fr::PulseResult::renewed &&
        !registry.reserve(
            sibling->connection(),
            {64*mib,1},
            fl::Allocation::active,
            fr::tick()
        ),
        "Unresolved physical capacity was reused"
    );

    std::cout
        << "RESTART_AUTHENTICATED_OWNERSHIP_FENCING: PASSED\n";

    auto wrong=old;
    ++wrong.serial;

    fr::check(
        !registry.confirm_stopped(wrong),
        "Incorrect cleanup ticket released capacity"
    );

    // Local test supervisor verifies actual child exit.
    // This is not a remote self-reported cleanup proof.
    wait_child(*original,1);

    fr::check(
        registry.confirm_stopped(old) &&
        !registry.confirm_stopped(old),
        "Exact supervised cleanup failed"
    );

    auto replacement=launch(
        config,roster,0,0,listener,"after-controller-restart"
    );

    auto peer=fr::accept_peer(
        registry,roster[0],context,listener
    );

    fr::check(
        peer &&
        peer->incarnation()==2 &&
        peer->connection().epoch==2 &&
        peer->pulse()==fr::PulseResult::renewed,
        "Restart failed to advance authenticated epoch"
    );

    const auto fresh=registry.reserve(
        peer->connection(),
        {64*mib,1},
        fl::Allocation::active,
        fr::tick()
    );

    fr::check(
        fresh &&
        fresh->serial==2 &&
        !registry.confirm_stopped(old) &&
        !registry.disconnect(old.owner,fr::tick()),
        "Obsolete ownership affected the new connection"
    );

    peer->finish();
    wait_child(*replacement,0);

    fr::check(
        registry.confirm_stopped(*fresh),
        "Replacement cleanup failed"
    );

    peer.reset();

    std::cout
        << "AUTHENTICATED_EPOCH_AND_SERIAL_ADVANCEMENT: PASSED\n"
        << "TRUSTED_LOCAL_CHILD_CLEANUP: PASSED\n";

    // Verify both old-incarnation and legacy downgrade
    // responses through the real authenticated channel.
    for (const std::string fault:
        {"incarnation","downgrade"}
    ) {

        fr::check(
            sibling->pulse()==fr::PulseResult::renewed,
            "Sibling lease renewal failed"
        );

        auto child=launch(
            config,roster,0,0,listener,
            "fault-"+fault,fault
        );

        auto connection=fr::accept_peer(
            registry,roster[0],context,listener
        );

        fr::check(
            connection &&
            connection->incarnation()==2 &&
            connection->pulse()==fr::PulseResult::renewed,
            "Fault worker initial heartbeat failed"
        );

        const auto before=fr::view(
            registry,roster[0].enrollment.device
        );

        fr::check(
            connection->pulse()==
                fr::PulseResult::invalid_message,
            "Invalid incarnation response accepted"
        );

        const auto after=fr::view(
            registry,roster[0].enrollment.device
        );

        fr::check(
            after.epoch==before.epoch &&
            after.heartbeat_sequence==
                before.heartbeat_sequence &&
            after.lease_until==before.lease_until &&
            !after.fresh,
            "Rejected control message advanced the lease"
        );

        wait_child(*child,1);

        std::cout
            << "AUTHENTICATED_REPLY_REJECTED "
            << fault << ": PASSED\n";
    }

    // Exercise worker-side incarnation fencing with
    // a correctly authenticated controller identity.
    for (const std::uint64_t obsolete:{1ULL,0ULL}) {

        fr::check(
            sibling->pulse()==fr::PulseResult::renewed,
            "Sibling lease renewal failed"
        );

        auto child=launch(
            config,roster,0,0,listener,
            "controller-fault-"+std::to_string(obsolete)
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

        const auto hello=fr::receive(channel,deadline);

        fr::check(
            hello.kind==fc::Kind::hello &&
            hello.device==roster[0].enrollment.device,
            "Invalid authenticated test hello"
        );

        const auto connected=registry.connect(
            hello.device,hello.offer,fr::tick()
        );

        fr::check(
            connected.has_value(),
            "Worker-side negative test connect failed"
        );

        fr::send(
            channel,
            {
                fc::Kind::welcome,
                connected->device,
                connected->epoch,0,{},2
            },
            deadline
        );

        fr::send(
            channel,
            {
                fc::Kind::poll,
                connected->device,
                connected->epoch,1,{},obsolete
            },
            deadline
        );

        wait_child(*child,1);

        channel.close();

        fr::check(
            registry.disconnect(*connected,fr::tick()),
            "Worker-side negative test cleanup failed"
        );

        std::cout
            << "WORKER_REJECTED_CONTROLLER_INCARNATION "
            << obsolete << ": PASSED\n";
    }

    // Canonical wire compatibility and downgrade guards.
    const fc::Message legacy{
        fc::Kind::poll,old.owner.device,1,1,{}
    };

    auto durable=legacy;
    durable.incarnation=2;

    const auto legacy_bytes=fc::encode(legacy);
    const auto durable_bytes=fc::encode(durable);

    fr::check(
        legacy_bytes[3]==std::byte{'1'} &&
        legacy_bytes[5]==std::byte{1} &&
        durable_bytes[3]==std::byte{'2'} &&
        durable_bytes[5]==std::byte{2} &&
        fc::decode(legacy_bytes)==legacy &&
        fc::decode(durable_bytes)==durable,
        "Canonical fleet control versions failed"
    );

    auto malformed=durable_bytes;
    malformed[3]=std::byte{'1'};

    bool rejected=false;

    try {

        (void)fc::decode(malformed);

    } catch (const std::invalid_argument&) {

        rejected=true;
    }

    fr::check(
        rejected,
        "Malformed incarnation downgrade accepted"
    );

    std::cout
        << "CANONICAL_BKF1_BKF2_COMPATIBILITY: PASSED\n";

    fr::check(
        sibling->pulse()==fr::PulseResult::renewed,
        "Sibling final lease renewal failed"
    );

    sibling->finish();
    wait_child(*sibling_child,0);

    fr::check(
        registry.snapshot(fr::tick()).fresh_connections==0 &&
        registry.snapshot(fr::tick())
            .outstanding_reservations==0,
        "Final durable fleet ownership not released"
    );

    const auto final=store.snapshot().fleet_snapshot();

    for (std::size_t i=0;i<final.count;++i) {

        fr::check(
            !final.entries[i].reservation,
            "Journal retained unexpected ownership"
        );
    }

    fr::check(
        final.next_serial==3 &&
        final.controller_incarnation==2,
        "Final durable serial accounting incorrect"
    );

    std::cout
        << "ALL_DURABLE_TLS_RESERVATIONS_RELEASED: PASSED\n"
        << "DURABLE_AUTHENTICATED_RESTART_ACCEPTANCE: PASSED\n";
}

int main(int argc,char** argv) {

    try {

        fr::check(argc==7,"Invalid fleet acceptance arguments");

        const Configuration config{
            argv[1],argv[2],argv[3],
            argv[4],argv[5],argv[6]
        };

        rt::signal_policy();

        fs::current_path(config.fixture);

        const auto roster=fr::load_roster(config.roster);

        fr::check(
            roster.size()==3,
            "Expected three private enrolled devices"
        );

        if (
            const auto* durable=
                std::getenv("BK_PRIVATE_DURABLE_RESTART");
            durable && std::string(durable)=="1"
        ) {

            durable_restart(config,roster);
            return 0;
        }

        bool duplicate_rejected=false;

        try {

            (void)fr::load_roster(
                config.roster.parent_path()/
                "duplicate-dns.txt"
            );

        } catch (const std::runtime_error&) {

            duplicate_rejected=true;
        }

        fr::check(
            duplicate_rejected,
            "Duplicate certificate enrollment accepted"
        );

        std::cout
            << "DISK_ENROLLMENT_ROSTER: PASSED\n";

        std::vector<fl::Enrollment> enrollments;

        for (std::size_t i=0;i<roster.size();++i) {

            fr::check(
                roster[i].dns==rt::worker_names[i],
                "Unexpected trusted test certificate identity"
            );

            enrollments.push_back(
                roster[i].enrollment
            );

            fr::check(
                roster[i].enrollment.domain==
                    roster[0].enrollment.domain,
                "Shared container domain mismatch"
            );
        }

        fl::Registry registry(
            enrollments,fr::lease_seconds
        );

        const auto initial=registry.snapshot(fr::tick());

        fr::check(
            initial.registered==3 &&
            initial.fresh_connections==0,
            "Unexpected initial fleet state"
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

        const auto extra_listener=rt::listen_private();

        std::array<std::unique_ptr<ps::Child>,3> children;
        std::array<std::unique_ptr<fr::Peer>,3> peers;

        const auto device=[&](std::size_t i) {
            return roster.at(i).enrollment.device;
        };

        const auto pulse=[&](std::size_t i) {

            fr::check(
                peers.at(i) &&
                peers[i]->pulse()==fr::PulseResult::renewed,
                "Healthy idle worker heartbeat failed"
            );
        };

        const auto all=[&] {
            for (std::size_t i=0;i<3;++i) {
                pulse(i);
            }
        };

        const auto start=[
            &
        ](
            std::size_t i,
            const std::string& label,
            const std::string& fault=std::string{}
        ) {

            children[i]=launch(
                config,roster,i,i,
                listeners[i],label,fault
            );

            peers[i]=fr::accept_peer(
                registry,roster[i],
                context,listeners[i]
            );

            fr::check(
                bool(peers[i]),
                "Expected enrolled device connection"
            );
        };

        policy(config,0,true,192);
        policy(config,1,true,320);
        policy(config,2,true,320);

        // Start independent workers before inference
        // or any model assignment exists.
        for (std::size_t i=0;i<3;++i) {

            children[i]=launch(
                config,roster,i,i,
                listeners[i],
                "initial-"+std::to_string(i)
            );
        }

        for (std::size_t i=0;i<3;++i) {

            peers[i]=fr::accept_peer(
                registry,roster[i],
                context,listeners[i]
            );

            fr::check(
                bool(peers[i]) &&
                peers[i]->connection().epoch==1,
                "Initial fleet connection failed"
            );
        }

        auto snapshot=registry.snapshot(fr::tick());

        fr::check(
            snapshot.fresh_connections==3 &&
            snapshot.schedulable_domains==1 &&
            snapshot.schedulable==fl::Resources{320*mib,1},
            "Shared physical capacity double-counted"
        );

        std::cout
            << "THREE_AUTHENTICATED_IDLE_WORKERS: PASSED\n"
            << "SHARED_CONTAINER_CAPACITY_DEDUPLICATED: PASSED\n";

        const auto original_expiry=
            fr::view(registry,device(0)).lease_until;

        for (unsigned round=1;round<=12;++round) {

            std::this_thread::sleep_for(1s);

            all();

            for (std::size_t i=0;i<3;++i) {

                children[i]->poll();

                const auto current=fr::view(
                    registry,device(i)
                );

                fr::check(
                    children[i]->running() &&
                    current.fresh &&
                    current.epoch==1 &&
                    current.heartbeat_sequence==round,
                    "Idle connection was not retained"
                );
            }
        }

        fr::check(
            fr::tick()>original_expiry,
            "Test did not outlive original worker lease"
        );

        std::cout
            << "PERSISTENT_IDLE_LEASE_RENEWAL: PASSED\n";

        policy(config,1,false,320);
        all();

        fr::check(
            fr::view(registry,device(1)).state==
                fl::State::paused,
            "Live consent pause not reflected"
        );

        policy(config,1,true,128);
        all();

        const auto resumed=fr::view(
            registry,device(1)
        );

        fr::check(
            resumed.state==fl::State::idle &&
            resumed.offer.consent.memory_bytes==128*mib,
            "Live consent reduction not reflected"
        );

        std::cout
            << "LIVE_CONSENT_PAUSE_RESUME_REDUCTION: PASSED\n";

        // A second authenticated connection with the
        // same certificate must not replace the first.
        {
            auto duplicate=launch(
                config,roster,0,0,
                extra_listener,"duplicate"
            );

            const auto denied=fr::accept_peer(
                registry,roster[0],
                context,extra_listener
            );

            fr::check(!denied,"Duplicate device accepted");

            wait_child(*duplicate,42);

            fr::check(
                fr::view(registry,device(0)).epoch==1,
                "Duplicate connection changed epoch"
            );

            all();
        }

        std::cout
            << "AUTHENTICATED_DUPLICATE_REJECTED: PASSED\n";

        // A valid CA-signed certificate for another
        // device is not sufficient authorization.
        {
            auto wrong=launch(
                config,roster,1,0,
                extra_listener,"wrong-certificate"
            );

            bool rejected=false;

            try {

                (void)fr::accept_peer(
                    registry,roster[0],
                    context,extra_listener
                );

            } catch (const tr::Error& error) {

                rejected=
                    error.reason()==tr::Failure::authentication;
            }

            fr::check(
                rejected,
                "Wrong enrolled certificate accepted"
            );

            wait_child(*wrong,1);

            all();
        }

        std::cout
            << "WRONG_CERTIFICATE_IDENTITY_REJECTED: PASSED\n";

        // Even a valid certificate cannot claim another
        // device's identifier in its application hello.
        {
            auto wrong=launch(
                config,roster,0,2,
                extra_listener,"wrong-device-claim"
            );

            bool rejected=false;

            try {

                (void)fr::accept_peer(
                    registry,roster[0],
                    context,extra_listener
                );

            } catch (const std::invalid_argument&) {

                rejected=true;
            }

            fr::check(
                rejected,
                "Certificate-to-device binding bypassed"
            );

            wait_child(*wrong,1);

            all();
        }

        std::cout
            << "FALSE_DEVICE_CLAIM_REJECTED: PASSED\n";

        // This is a planning-only reservation. The idle
        // worker does not load or execute model weights.
        const auto old=peers[1]->connection();

        const auto reservation=registry.reserve(
            old,{64*mib,1},
            fl::Allocation::active,fr::tick()
        );

        fr::check(
            reservation.has_value(),
            "Test planning reservation failed"
        );

        fr::check(
            registry.snapshot(fr::tick()).schedulable==
                fl::Resources{},
            "Reserved shared domain remained schedulable"
        );

        children[1]->disconnect();

        wait_child(*children[1],137);

        fr::check(
            peers[1]->pulse()==
                fr::PulseResult::transport_closed,
            "Abrupt worker disconnect not detected"
        );

        peers[1].reset();

        snapshot=registry.snapshot(fr::tick());

        fr::check(
            snapshot.fresh_connections==2 &&
            snapshot.outstanding_reservations==1 &&
            snapshot.reserved==fl::Resources{64*mib,1},
            "Disconnect released unconfirmed reservation"
        );

        {
            auto premature=launch(
                config,roster,1,1,
                listeners[1],"premature-reconnect"
            );

            const auto denied=fr::accept_peer(
                registry,roster[1],
                context,listeners[1]
            );

            fr::check(
                !denied,
                "Reconnect bypassed outstanding reservation"
            );

            wait_child(*premature,42);
        }

        // The supervisor has reaped the original child.
        // Only now is its logical reservation released.
        fr::check(
            registry.confirm_stopped(*reservation),
            "Confirmed child cleanup failed"
        );

        fr::check(
            !registry.confirm_stopped(*reservation),
            "Duplicate reservation cleanup accepted"
        );

        pulse(0);
        pulse(2);

        start(1,"reconnected-1");

        fr::check(
            peers[1]->connection().epoch==2,
            "Reconnect epoch was not advanced"
        );

        fr::check(
            !registry.disconnect(old,fr::tick()),
            "Obsolete connection affected current device"
        );

        all();

        std::cout
            << "ABRUPT_DISCONNECT_RESERVATION_FENCING: PASSED\n"
            << "AUTHENTICATED_RECONNECT_NEW_EPOCH: PASSED\n";

        // Suppress controller polls for one worker while
        // the other two continue receiving heartbeats.
        const auto silence_expiry=
            fr::view(registry,device(0)).lease_until;

        for (unsigned round=0;round<12;++round) {

            std::this_thread::sleep_for(1s);

            pulse(1);
            pulse(2);
        }

        const auto stale=fr::view(
            registry,device(0)
        );

        fr::check(
            fr::tick()>=silence_expiry &&
            !stale.fresh &&
            stale.state==fl::State::stale &&
            registry.snapshot(fr::tick()).fresh_connections==2,
            "Independent heartbeat expiry failed"
        );

        wait_child(*children[0],1);

        peers[0]->close();
        peers[0].reset();

        pulse(1);
        pulse(2);

        start(0,"reconnected-0");

        fr::check(
            peers[0]->connection().epoch==2,
            "Expired worker reconnect epoch incorrect"
        );

        all();

        std::cout
            << "INDEPENDENT_IDLE_HEARTBEAT_EXPIRY: PASSED\n";

        peers[0]->finish();

        wait_child(*children[0],0);

        peers[0].reset();

        // Fault injection exists only in the separately
        // compiled test worker, not the normal executable.
        for (const std::string fault:
            {"replay","obsolete"}
        ) {

            pulse(1);
            pulse(2);

            start(0,"fault-"+fault,fault);

            pulse(0);

            const auto before=fr::view(
                registry,device(0)
            );

            fr::check(
                before.heartbeat_sequence==1,
                "Unexpected initial fault-worker sequence"
            );

            fr::check(
                peers[0]->pulse()==
                    fr::PulseResult::invalid_message,
                "Replayed or obsolete heartbeat accepted"
            );

            const auto after=fr::view(
                registry,device(0)
            );

            fr::check(
                after.epoch==before.epoch &&
                after.heartbeat_sequence==1 &&
                after.lease_until==before.lease_until &&
                !after.fresh,
                "Invalid heartbeat changed registry lease"
            );

            wait_child(*children[0],1);

            peers[0].reset();

            pulse(1);
            pulse(2);

            std::cout
                << "INVALID_TLS_HEARTBEAT "
                << fault << ": PASSED\n";
        }

        for (std::size_t i=1;i<3;++i) {

            peers[i]->finish();

            wait_child(*children[i],0);

            peers[i].reset();
        }

        snapshot=registry.snapshot(fr::tick());

        fr::check(
            snapshot.registered==3 &&
            snapshot.fresh_connections==0 &&
            snapshot.outstanding_reservations==0 &&
            snapshot.reserved==fl::Resources{} &&
            snapshot.schedulable==fl::Resources{} &&
            snapshot.states[
                static_cast<std::size_t>(fl::State::offline)
            ]==3,
            "Final fleet cleanup incomplete"
        );

        for (const auto& child:children) {

            fr::check(
                child && !child->running(),
                "Unreaped fleet worker"
            );
        }

        std::cout
            << "ALL_FLEET_CHILDREN_REAPED: PASSED\n"
            << "ALL_FLEET_RESERVATIONS_RELEASED: PASSED\n"
            << "PERSISTENT FLEET TLS ACCEPTANCE: PASSED\n";

        return 0;

    } catch (const std::exception& error) {

        std::cerr << "FAIL: " << error.what() << '\n';

        return 1;
    }
}
