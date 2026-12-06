#include "brainkoala/distributed/bound_authorization.hpp"

#include <array>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace ba=brainkoala::distributed::bound_authorization;
namespace bw=ba::bw;
namespace rw=ba::rw;
namespace ej=ba::ej;
namespace fl=ba::fl;
namespace df=ba::df;
namespace es=brainkoala::distributed::execution_store;
namespace reg=brainkoala::distributed::registration;
namespace fs=std::filesystem;

namespace {

void check(bool valid,const char* message) {

    if (!valid) throw std::runtime_error(message);
}

template<class Fn>
void rejects(Fn&& fn) {

    bool rejected=false;

    try {
        fn();
    } catch (const std::exception&) {
        rejected=true;
    }

    check(rejected,"Invalid authorization accepted");
}

class Temp final {

public:

    Temp() {

        const auto pattern=(
            fs::current_path()/"bk-bound-auth.XXXXXX"
        ).string();

        std::vector<char> chars(
            pattern.begin(),pattern.end()
        );

        chars.push_back('\0');

        const auto* path=::mkdtemp(chars.data());

        check(path!=nullptr,"mkdtemp failed");

        path_=path;
    }

    ~Temp() {

        std::error_code error;
        fs::remove_all(path_,error);
    }

    const fs::path& path() const noexcept {
        return path_;
    }

    Temp(const Temp&)=delete;
    Temp& operator=(const Temp&)=delete;

private:

    fs::path path_;
};

fl::Id id(unsigned number) {

    fl::Id result{};

    result[0]=static_cast<std::byte>(number);

    return result;
}

ej::Digest digest(unsigned number) {

    ej::Digest result{};

    result[0]=static_cast<std::byte>(number);

    return result;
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

bw::Envelope envelope(
    const ej::Identity& identity,
    const fl::Reservation& ticket,
    std::uint32_t stage,
    rw::Kind kind,
    std::uint64_t sequence,
    std::uint64_t argument=0,
    std::uint64_t extra=0,
    std::uint64_t serial=0
) {

    bw::Envelope value{};

    value.identity=identity;
    value.reservation=ticket;
    value.incarnation=1;
    value.stage=stage;

    auto& command=value.command;

    command.kind=kind;
    command.device=ticket.owner.device;
    command.epoch=ticket.owner.epoch;
    command.sequence=sequence;
    command.model=identity.model;
    command.argument=argument;
    command.extra=extra;
    command.serial=serial;

    if (
        kind!=rw::Kind::load &&
        kind!=rw::Kind::unload
    ) {

        command.request=identity.request;
        command.session=identity.session;
    }

    return value;
}

void authorization() {

    Temp directory;
    Temp unrelated_directory;

    es::Store store(
        directory.path(),
        es::OpenMode::create_new
    );

    df::JournalPersistence persistence(store);

    const fl::Resources capacity{
        1024*reg::mib,4
    };

    std::array<fl::Enrollment,3> roster{};

    for (std::size_t i=0;i<roster.size();++i) {

        roster[i]={
            id(static_cast<unsigned>(i)+1),
            id(static_cast<unsigned>(i)+20),
            capacity
        };
    }

    fl::Registry registry(roster,15,&persistence);

    const fl::Offer offer{
        capacity,capacity,capacity,true,false
    };

    const ej::Identity identity{
        id(40),id(41),digest(42)
    };

    ej::Begin spec{};

    spec.seed=11;
    spec.eos=2;
    spec.output_limit=3;
    spec.prompt_count=3;
    spec.prefill_rows=2;
    spec.prompt[0]=1;
    spec.prompt[1]=42;
    spec.prompt[2]=123;

    append(store,identity,spec);

    std::array<fl::Reservation,3> tickets{};

    for (std::size_t i=0;i<tickets.size();++i) {

        const auto connection=registry.connect(
            roster[i].device,offer,0
        );

        check(
            connection.has_value(),
            "Authorization fixture connection failed"
        );

        const auto ticket=registry.reserve(
            *connection,
            {reg::stage_memory[i],1},
            fl::Allocation::active,0
        );

        check(
            ticket.has_value(),
            "Authorization fixture reservation failed"
        );

        tickets[i]=*ticket;
    }

    bw::Guard guard(
        tickets[0].owner,1,identity.model
    );

    const auto load=envelope(
        identity,tickets[0],0,
        rw::Kind::load,1,
        0,reg::stage_memory[0]
    );

    auto authorize=[&](
        const bw::Envelope& value,
        fl::Tick now
    ) {

        ba::authorize(
            persistence,registry,
            guard,value,now
        );
    };

    rejects([&] { authorize(load,0); });

    persistence.bind_execution(identity,tickets[0],0);

    rejects([&] { authorize(load,0); });

    persistence.bind_execution(identity,tickets[1],1);
    persistence.bind_execution(identity,tickets[2],2);

    authorize(load,0);

    auto invalid=load;

    ++invalid.reservation.serial;

    rejects([&] { authorize(invalid,0); });

    invalid=load;
    invalid.identity.request=id(99);

    rejects([&] { authorize(invalid,0); });

    // A separate store can generate the same incarnation,
    // device epoch and reservation serial. It must not be
    // accepted as the owning Registry.
    es::Store unrelated(
        unrelated_directory.path(),
        es::OpenMode::create_new
    );

    df::JournalPersistence other_persistence(unrelated);

    fl::Registry other(
        roster,15,&other_persistence
    );

    const auto other_connection=other.connect(
        roster[0].device,offer,0
    );

    check(
        other_connection.has_value(),
        "Other registry connection failed"
    );

    const auto other_ticket=other.reserve(
        *other_connection,
        tickets[0].resources,
        fl::Allocation::active,0
    );

    check(
        other_ticket &&
        *other_ticket==tickets[0],
        "Expected identical cross-store ticket fixture"
    );

    rejects([&] {

        ba::authorize(
            persistence,other,guard,load,0
        );
    });

    std::cout<<"EXACT STORE REGISTRY OWNERSHIP: PASSED\n";
    std::cout<<"UNBOUND AND INCOMPLETE ROUTE REJECTED: PASSED\n";

    guard.complete(load,{false,100,100});

    const auto open=envelope(
        identity,tickets[0],0,
        rw::Kind::open,2,128
    );

    authorize(open,0);

    guard.complete(open,{false,7,200});

    const auto first=envelope(
        identity,tickets[0],0,
        rw::Kind::execute,3,0,2,7
    );

    invalid=first;
    invalid.command.extra=3;

    rejects([&] { authorize(invalid,0); });

    authorize(first,0);

    guard.complete(first,{false,2,200});

    const auto second=envelope(
        identity,tickets[0],0,
        rw::Kind::execute,4,2,1,7
    );

    authorize(second,0);

    guard.complete(second,{false,3,200});

    const auto next=envelope(
        identity,tickets[0],0,
        rw::Kind::execute,5,3,1,7
    );

    rejects([&] { authorize(next,0); });

    // Metadata fixture only. In the actual transport
    // integration all stage outputs must be validated
    // before appending Ready or Commit.
    append(store,identity,ej::Ready{
        3,11,digest(10)
    });

    invalid=next;
    invalid.command.extra=2;

    rejects([&] { authorize(invalid,0); });

    authorize(next,0);

    auto paused=offer;
    paused.enabled=false;

    check(
        registry.heartbeat(
            tickets[0].owner,1,paused,1
        ),
        "Pause heartbeat rejected"
    );

    rejects([&] { authorize(next,1); });

    auto withdrawn=offer;

    withdrawn.consent.memory_bytes=1;

    check(
        registry.heartbeat(
            tickets[0].owner,2,withdrawn,1
        ),
        "Consent heartbeat rejected"
    );

    rejects([&] { authorize(next,1); });

    auto draining=offer;
    draining.draining=true;

    check(
        registry.heartbeat(
            tickets[0].owner,3,draining,1
        ),
        "Drain heartbeat rejected"
    );

    rejects([&] { authorize(next,1); });

    auto allocated=offer;
    allocated.available={0,0};

    check(
        registry.heartbeat(
            tickets[0].owner,4,allocated,1
        ),
        "Allocated memory heartbeat rejected"
    );

    // Existing resident allocation is not charged twice.
    authorize(next,1);

    guard.complete(next,{false,4,200});

    append(store,identity,ej::Commit{
        0,3,9,11,11,digest(20)
    });

    const auto following=envelope(
        identity,tickets[0],0,
        rw::Kind::execute,6,4,1,7
    );

    authorize(following,1);

    std::cout<<"PERSISTED REPLAY AND GENERATION BOUNDARIES: PASSED\n";
    std::cout<<"LIVE CONSENT CAPACITY AND DRAIN FENCING: PASSED\n";

    // Worker 1 was never renewed and expires at tick 15.
    // Worker 0 was renewed at tick 1 and remains fresh.
    bw::Guard expired(
        tickets[1].owner,1,identity.model
    );

    const auto stale=envelope(
        identity,tickets[1],1,
        rw::Kind::load,1,
        1,reg::stage_memory[1]
    );

    const auto view=registry.device(
        tickets[1].owner.device,15
    );

    check(
        view && !view->fresh,
        "Expected expired worker lease"
    );

    rejects([&] {

        ba::authorize(
            persistence,registry,expired,stale,15
        );
    });

    append(store,identity,ej::Stop{
        ej::StopReason::cancelled
    });

    rejects([&] { authorize(following,15); });

    const auto close=envelope(
        identity,tickets[0],0,
        rw::Kind::close,6,0,0,7
    );

    authorize(close,15);

    guard.complete(close,{false,0,100});

    const auto unload=envelope(
        identity,tickets[0],0,
        rw::Kind::unload,7
    );

    authorize(unload,15);

    guard.complete(unload,{false,0,0});

    // These are deterministic ownership fixtures, not
    // actual worker processes. Production cleanup proof
    // must come from the trusted supervisor.
    for (const auto& ticket:tickets) {

        check(
            registry.confirm_stopped(ticket),
            "Authorization fixture cleanup failed"
        );
    }

    check(
        registry.snapshot(15).outstanding_reservations==0 &&
        store.snapshot().get(identity).output_count==1,
        "Cleanup lost committed execution history"
    );

    check(
        other.confirm_stopped(*other_ticket),
        "Unrelated fixture cleanup failed"
    );

    std::cout<<"EXPIRED LEASE AND TERMINAL EXECUTION FENCING: PASSED\n";
    std::cout<<"EXACT TERMINAL CLEANUP AUTHORIZATION: PASSED\n";
}


void standby_authorization() {

    Temp directory;

    es::Store store(
        directory.path(),
        es::OpenMode::create_new
    );

    df::JournalPersistence persistence(store);

    const fl::Resources capacity{
        1024*reg::mib,4
    };

    std::array<fl::Enrollment,4> roster{};

    for (std::size_t i=0;i<roster.size();++i) {
        roster[i]={
            id(static_cast<unsigned>(i)+1),
            id(static_cast<unsigned>(i)+20),
            capacity
        };
    }

    fl::Registry registry(roster,15,&persistence);

    const fl::Offer offer{
        capacity,capacity,capacity,true,false
    };

    const ej::Identity identity{
        id(40),id(41),digest(42)
    };

    ej::Begin spec{};
    spec.seed=11;
    spec.eos=2;
    spec.output_limit=3;
    spec.prompt_count=3;
    spec.prefill_rows=2;
    spec.prompt[0]=1;
    spec.prompt[1]=42;
    spec.prompt[2]=123;

    append(store,identity,spec);

    std::array<fl::Reservation,4> tickets{};

    for (std::size_t i=0;i<4;++i) {

        const auto connection=registry.connect(
            roster[i].device,offer,0
        );

        check(
            connection.has_value(),
            "Standby fixture connection failed"
        );

        const auto stage=static_cast<std::uint32_t>(
            i==3 ? 1 : i
        );

        const auto ticket=registry.reserve(
            *connection,
            {reg::stage_memory[stage],1},
            i==3
                ? fl::Allocation::standby
                : fl::Allocation::active,
            0
        );

        check(
            ticket.has_value(),
            "Standby fixture reservation failed"
        );

        tickets[i]=*ticket;

        if (i<3) {
            persistence.bind_execution(
                identity,*ticket,stage
            );
        }
    }

    bw::Guard standby(
        tickets[3].owner,1,identity.model
    );

    const auto load=envelope(
        identity,tickets[3],1,
        rw::Kind::load,1,
        1,reg::stage_memory[1]
    );

    rejects([&] {
        ba::authorize(
            persistence,registry,standby,load,0
        );
    });

    persistence.bind_execution(identity,tickets[3],1);

    // Metadata-only Ready fixture. Actual neural replay
    // and validated output digests are tested separately.
    append(store,identity,ej::Ready{
        3,11,digest(10)
    });

    ba::authorize(
        persistence,registry,standby,load,0
    );

    standby.complete(load,{false,100,100});

    auto forbidden=envelope(
        identity,tickets[3],1,
        rw::Kind::open,2,128
    );

    rejects([&] {
        ba::authorize(
            persistence,registry,standby,forbidden,0
        );
    });

    auto forged=tickets[3];
    forged.allocation=fl::Allocation::active;
    ++forged.serial;

    auto early=envelope(
        identity,forged,1,
        rw::Kind::open,2,128
    );

    early.transition=bw::Transition::promote;

    rejects([&] {
        ba::authorize(
            persistence,registry,standby,early,0
        );
    });

    check(
        registry.disconnect(tickets[1].owner,1),
        "Primary disconnect failed"
    );

    check(
        registry.snapshot(1).outstanding_reservations==4,
        "Disconnect prematurely released reservation"
    );

    const auto promoted=registry.promote_standby(
        tickets[3],1
    );

    check(
        promoted &&
        promoted->serial>tickets[3].serial &&
        promoted->allocation==fl::Allocation::active,
        "Durable standby promotion failed"
    );

    const auto state=store.snapshot();

    check(
        state.get(identity).phase==ej::Phase::needs_replay &&
        !state.binding_current(identity,tickets[1],1) &&
        !state.binding_current(identity,tickets[3],1) &&
        state.binding_current(identity,*promoted,1) &&
        state.active_route_complete(identity),
        "Durable promotion did not fence obsolete ownership"
    );

    auto opened=envelope(
        identity,*promoted,1,
        rw::Kind::open,2,128
    );

    rejects([&] {
        ba::authorize(
            persistence,registry,standby,opened,1
        );
    });

    opened.transition=bw::Transition::promote;

    ba::authorize(
        persistence,registry,standby,opened,1
    );

    standby.complete(opened,{false,1,200});

    const auto replay=envelope(
        identity,*promoted,1,
        rw::Kind::execute,3,0,2,1
    );

    ba::authorize(
        persistence,registry,standby,replay,1
    );

    standby.complete(replay,{false,2,200});

    auto wrong=replay;
    wrong.command.sequence=4;
    wrong.command.argument=2;
    wrong.command.extra=2;

    rejects([&] {
        ba::authorize(
            persistence,registry,standby,wrong,1
        );
    });

    const auto remaining=envelope(
        identity,*promoted,1,
        rw::Kind::execute,4,2,1,1
    );

    ba::authorize(
        persistence,registry,standby,remaining,1
    );

    standby.complete(remaining,{false,3,200});

    // Synthetic cleanup proof for this metadata fixture
    // only, not a remote-process termination assertion.
    check(
        registry.confirm_stopped(tickets[1]),
        "Old primary fixture cleanup failed"
    );

    check(
        !registry.confirm_stopped(tickets[3]),
        "Obsolete standby ticket released active allocation"
    );

    append(store,identity,ej::Ready{
        3,11,digest(10)
    });

    const auto close=envelope(
        identity,*promoted,1,
        rw::Kind::close,5,0,0,1
    );

    ba::authorize(
        persistence,registry,standby,close,1
    );

    standby.complete(close,{false,0,100});

    auto reopen=envelope(
        identity,*promoted,1,
        rw::Kind::open,6,128
    );

    reopen.transition=bw::Transition::replay_open;

    rejects([&] {
        ba::authorize(
            persistence,registry,standby,reopen,1
        );
    });

    // A ready execution cannot arbitrarily reset its
    // resident session. An authorized route change must
    // first place it into needs_replay.
    check(
        registry.confirm_stopped(tickets[0]),
        "Fixture route invalidation failed"
    );

    check(
        store.snapshot().get(identity).phase==
            ej::Phase::needs_replay,
        "Expected durable replay phase"
    );

    rejects([&] {
        ba::authorize(
            persistence,registry,standby,reopen,1
        );
    });

    // Incomplete routes remain unauthorized.
    const auto replacement=registry.reserve(
        tickets[0].owner,
        tickets[0].resources,
        fl::Allocation::active,1
    );

    check(
        replacement.has_value(),
        "Fixture route reassignment failed"
    );

    persistence.bind_execution(identity,*replacement,0);

    ba::authorize(
        persistence,registry,standby,reopen,1
    );

    standby.complete(reopen,{false,2,200});

    check(
        standby.position()==0,
        "Authorized replay session did not reset"
    );

    check(
        store.snapshot().get(identity).output_count==0,
        "Metadata-only test created output commitments"
    );

    std::cout<<"DURABLE STANDBY PREPARATION AUTHORIZATION: PASSED\n";
    std::cout<<"DURABLE PROMOTION AND OBSOLETE TICKET REJECTION: PASSED\n";
    std::cout<<"REPLAY REOPEN REQUIRES COMPLETE REPLAY ROUTE: PASSED\n";
}

} // namespace

int main() {

    try {

        authorization();
        standby_authorization();

        return EXIT_SUCCESS;

    } catch (const std::exception& error) {

        std::cerr<<error.what()<<'\n';
        return EXIT_FAILURE;
    }
}
