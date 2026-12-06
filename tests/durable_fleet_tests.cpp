#include "brainkoala/distributed/durable_fleet.hpp"

#include <array>
#include <cerrno>
#include <csignal>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include <sys/resource.h>
#include <sys/wait.h>

namespace fl=brainkoala::distributed::fleet;
namespace ej=brainkoala::distributed::execution_journal;
namespace es=brainkoala::distributed::execution_store;
namespace df=brainkoala::distributed::durable_fleet;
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

    check(rejected,"Invalid durable operation accepted");
}

class Temp final {

public:

    Temp() {

        const auto pattern=(
            fs::current_path()/"bk-fleet-durable.XXXXXX"
        ).string();

        std::vector<char> chars(
            pattern.begin(),pattern.end()
        );

        chars.push_back('\0');

        const auto* result=::mkdtemp(chars.data());

        check(result!=nullptr,"mkdtemp failed");

        path_=result;
    }

    ~Temp() {

        std::error_code error;
        fs::remove_all(path_,error);
    }

    Temp(const Temp&)=delete;
    Temp& operator=(const Temp&)=delete;

    const fs::path& path() const noexcept {
        return path_;
    }

    fs::path file() const {
        return path_/es::journal_name;
    }

private:

    fs::path path_;
};

fl::Id id(unsigned value) {

    fl::Id result{};

    result[0]=static_cast<std::byte>(value);

    return result;
}

std::array<fl::Enrollment,4> roster(
    bool distinct=false
) {

    std::array<fl::Enrollment,4> result{};

    for (std::size_t i=0;i<result.size();++i) {

        result[i]={
            id(static_cast<unsigned>(i+1)),
            id(
                distinct
                ? static_cast<unsigned>(i+20)
                : 20U
            ),
            {1000,8}
        };
    }

    return result;
}

fl::Offer offer() {

    return {
        {1000,8},
        {1000,8},
        {1000,8},
        true,
        false
    };
}

template<std::size_t N>
std::array<fl::Connection,N> connect_workers(
    fl::Registry& registry,
    const std::array<fl::Enrollment,4>& enrollments,
    fl::Tick now=0
) {

    static_assert(N<=4);

    std::array<fl::Connection,N> result{};

    for (std::size_t i=0;i<N;++i) {

        const auto connection=registry.connect(
            enrollments[i].device,offer(),now
        );

        check(
            connection.has_value(),
            "Expected authenticated connection"
        );

        result[i]=*connection;
    }

    return result;
}

const std::array<fl::Resources,3> needs{{
    {300,2},{300,2},{300,2}
}};

const std::array<fl::Allocation,3> roles{{
    fl::Allocation::active,
    fl::Allocation::active,
    fl::Allocation::standby
}};

template<class Fn>
void crash_child(Fn&& fn) {

    const auto pid=::fork();

    check(pid>=0,"fork failed");

    if (pid==0) {

        try {

            fn();

            ::_exit(90);

        } catch (const std::exception& error) {

            std::cerr<<error.what()<<'\n';
            ::_exit(91);
        }
    }

    int status=0;
    pid_t waited=0;

    do {
        waited=::waitpid(pid,&status,0);
    } while (waited<0 && errno==EINTR);

    check(
        waited==pid &&
        WIFSIGNALED(status) &&
        WTERMSIG(status)==SIGKILL,
        "Expected actual child SIGKILL"
    );
}

[[noreturn]]
void terminate_now() {

    (void)::raise(SIGKILL);

    ::_exit(92);
}

void cleanup(
    fl::Registry& registry,
    const fl::DurableSnapshot& state
) {

    for (std::size_t i=0;i<state.count;++i) {

        if (state.entries[i].reservation) {

            check(
                registry.confirm_stopped(
                    *state.entries[i].reservation
                ),
                "Exact trusted cleanup failed"
            );
        }
    }
}

void group() {

    Temp temp;

    es::Store store(
        temp.path(),es::OpenMode::create_new
    );

    df::JournalPersistence persistence(store);

    const auto enrollments=roster();

    fl::Registry registry(
        enrollments,15,&persistence
    );

    const auto connections=connect_workers<4>(
        registry,enrollments
    );

    const auto before=store.snapshot().sequence();

    const std::array<fl::Resources,4> oversized{{
        {300,2},{300,2},{300,2},{300,2}
    }};

    const std::array<fl::Resources,4> fitting{{
        {250,2},{250,2},{250,2},{250,2}
    }};

    const std::array<fl::Allocation,4> allocations{{
        fl::Allocation::active,
        fl::Allocation::active,
        fl::Allocation::active,
        fl::Allocation::standby
    }};

    check(
        !registry.reserve_group(
            connections,oversized,0,allocations
        ),
        "Oversized group accepted"
    );

    auto duplicate=connections;
    duplicate[1]=duplicate[0];

    check(
        !registry.reserve_group(
            duplicate,fitting,0,allocations
        ),
        "Duplicate group device accepted"
    );

    check(
        store.snapshot().sequence()==before,
        "Rejected group wrote journal records"
    );

    const auto tickets=registry.reserve_group(
        connections,fitting,0,allocations
    );

    check(
        tickets.has_value() && tickets->size()==4,
        "Valid four-worker group rejected"
    );

    const auto state=store.snapshot();

    check(
        state.sequence()==before+1,
        "Group was not committed as one record"
    );

    const auto durable=state.fleet_snapshot();

    check(
        durable.next_serial==5 &&
        durable.count==4,
        "Durable serial accounting incorrect"
    );

    for (std::size_t i=0;i<4;++i) {

        check(
            durable.entries[i].reservation==
                (*tickets)[i],
            "Registry and durable ownership differ"
        );
    }

    const auto snapshot=registry.snapshot(0);

    check(
        snapshot.outstanding_reservations==4 &&
        snapshot.reserved==fl::Resources{1000,8} &&
        snapshot.schedulable_domains==0,
        "Four-worker capacity accounting incorrect"
    );

    cleanup(registry,durable);

    std::cout<<"ATOMIC DURABLE GROUP ADMISSION: PASSED\n";
}

void recovery() {

    Temp temp;

    const auto enrollments=roster();

    crash_child([&] {

        es::Store store(
            temp.path(),es::OpenMode::create_new
        );

        df::JournalPersistence persistence(store);

        fl::Registry registry(
            enrollments,15,&persistence
        );

        const auto connections=connect_workers<3>(
            registry,enrollments
        );

        check(
            registry.reserve_group(
                connections,needs,0,roles
            ).has_value(),
            "Initial durable group rejected"
        );

        terminate_now();
    });

    es::Store store(
        temp.path(),es::OpenMode::recover_existing
    );

    df::JournalPersistence persistence(store);

    fl::Registry registry(
        enrollments,15,&persistence
    );

    const auto durable=store.snapshot().fleet_snapshot();

    const auto snapshot=registry.snapshot(0);

    check(
        store.snapshot().incarnation()==2 &&
        snapshot.fresh_connections==0 &&
        snapshot.outstanding_reservations==3 &&
        snapshot.reserved==fl::Resources{900,6},
        "Restart lost ownership or restored stale connections"
    );

    check(
        durable.entries[0].reservation.has_value() &&
        durable.entries[2].reservation.has_value(),
        "Expected recovered resource tickets"
    );

    const auto old=*durable.entries[0].reservation;

    check(
        !registry.connect(
            enrollments[0].device,offer(),0
        ),
        "Reserved device reconnected before cleanup"
    );

    check(
        !registry.heartbeat(old.owner,1,offer(),0),
        "Previous connection heartbeat accepted"
    );

    const auto sibling=registry.connect(
        enrollments[3].device,offer(),0
    );

    check(
        sibling.has_value(),
        "Sibling connection rejected"
    );

    check(
        !registry.reserve(
            *sibling,{100,1},fl::Allocation::active,0
        ),
        "Unresolved shared capacity was reused"
    );

    auto wrong=old;
    ++wrong.serial;

    check(
        !registry.confirm_stopped(wrong),
        "Wrong cleanup ticket accepted"
    );

    const auto standby=*durable.entries[2].reservation;

    check(
        !registry.promote_standby(standby,0),
        "Offline standby promoted after restart"
    );

    cleanup(registry,durable);

    check(
        registry.snapshot(0).outstanding_reservations==0,
        "Verified cleanup did not release ownership"
    );

    const auto replacement=registry.reserve(
        *sibling,{100,1},fl::Allocation::active,0
    );

    check(
        replacement.has_value() &&
        replacement->serial==4,
        "Reservation serial was reused"
    );

    check(
        registry.confirm_stopped(*replacement),
        "Replacement cleanup failed"
    );

    const auto reconnect=registry.connect(
        enrollments[0].device,offer(),1
    );

    check(
        reconnect.has_value() &&
        reconnect->epoch==2,
        "Worker epoch was reused after restart"
    );

    const auto fresh=registry.reserve(
        *reconnect,{100,1},fl::Allocation::active,1
    );

    check(
        fresh.has_value() &&
        fresh->serial==5 &&
        !registry.confirm_stopped(old),
        "Old cleanup affected new reservation"
    );

    check(
        registry.confirm_stopped(*fresh),
        "Fresh reservation cleanup failed"
    );

    std::cout<<"SIGKILL RESERVATION RECONCILIATION: PASSED\n";
}

void promotion() {

    Temp temp;

    const auto enrollments=roster(true);

    fl::Reservation promoted{};

    {
        es::Store store(
            temp.path(),es::OpenMode::create_new
        );

        df::JournalPersistence persistence(store);

        fl::Registry registry(
            enrollments,15,&persistence
        );

        const auto connections=connect_workers<3>(
            registry,enrollments
        );

        std::array<std::uint64_t,3> sequences{};

        check(
            registry.heartbeat(
                connections[1],1,offer(),1
            ),
            "Fresh heartbeat failed"
        );

        const auto before=store.snapshot().sequence();

        check(
            !registry.reserve_distinct(
                connections,sequences,needs,roles,1
            ),
            "Stale heartbeat plan accepted"
        );

        check(
            store.snapshot().sequence()==before,
            "Stale admission modified durable state"
        );

        sequences[1]=1;

        const auto tickets=registry.reserve_distinct(
            connections,sequences,needs,roles,1
        );

        check(
            tickets.has_value(),
            "Distinct-domain admission failed"
        );

        const auto active=registry.promote_standby(
            (*tickets)[2],1
        );

        check(
            active.has_value() &&
            active->serial==4 &&
            active->allocation==fl::Allocation::active,
            "Durable promotion failed"
        );

        promoted=*active;

        check(
            !registry.confirm_stopped((*tickets)[2]),
            "Superseded standby ticket accepted"
        );

        check(
            registry.confirm_stopped((*tickets)[0]) &&
            registry.confirm_stopped((*tickets)[1]),
            "Primary cleanup failed"
        );
    }

    {
        es::Store store(
            temp.path(),es::OpenMode::recover_existing
        );

        df::JournalPersistence persistence(store);

        fl::Registry registry(
            enrollments,15,&persistence
        );

        check(
            registry.snapshot(0).outstanding_reservations==1 &&
            store.snapshot().fleet_snapshot().next_serial==5,
            "Promotion serial not restored"
        );

        check(
            registry.confirm_stopped(promoted),
            "Promoted ticket not recovered"
        );
    }

    std::cout<<"DURABLE STANDBY PROMOTION FENCING: PASSED\n";
}

void partial() {

    Temp temp;

    const auto enrollments=roster();

    crash_child([&] {

        es::Store store(
            temp.path(),es::OpenMode::create_new
        );

        df::JournalPersistence persistence(store);

        fl::Registry registry(
            enrollments,15,&persistence
        );

        const auto connections=connect_workers<3>(
            registry,enrollments
        );

        const auto prefix=fs::file_size(temp.file());

        check(
            prefix==4*es::frame_bytes,
            "Unexpected pre-admission journal boundary"
        );

        struct rlimit limits{};

        check(
            ::getrlimit(RLIMIT_FSIZE,&limits)==0,
            "getrlimit failed"
        );

        limits.rlim_cur=static_cast<rlim_t>(prefix+113);

        check(
            ::signal(SIGXFSZ,SIG_IGN)!=SIG_ERR,
            "SIGXFSZ setup failed"
        );

        check(
            ::setrlimit(RLIMIT_FSIZE,&limits)==0,
            "setrlimit failed"
        );

        bool failed=false;

        try {

            (void)registry.reserve_group(
                connections,needs,0,roles
            );

        } catch (const std::system_error& error) {

            check(
                error.code().value()==EFBIG,
                "Unexpected storage error"
            );

            failed=true;
        }

        check(
            failed &&
            store.poisoned() &&
            fs::file_size(temp.file())==prefix+113,
            "Real partial group write not detected"
        );

        rejects([&] {
            (void)registry.snapshot(0);
        });

        rejects([&] {
            (void)registry.reserve_group(
                connections,needs,0,roles
            );
        });

        rejects([&] {
            (void)registry.confirm_stopped(
                fl::Reservation{}
            );
        });

        terminate_now();
    });

    es::Store store(
        temp.path(),es::OpenMode::recover_existing
    );

    df::JournalPersistence persistence(store);

    fl::Registry registry(
        enrollments,15,&persistence
    );

    const auto restored=store.snapshot().fleet_snapshot();

    check(
        restored.count==3 &&
        restored.next_serial==1 &&
        registry.snapshot(0).outstanding_reservations==0,
        "Partial group became partially committed"
    );

    const auto connections=connect_workers<3>(
        registry,enrollments
    );

    for (const auto& connection:connections) {

        check(connection.epoch==2,"Lost durable epoch");
    }

    const auto tickets=registry.reserve_group(
        connections,needs,0,roles
    );

    check(
        tickets.has_value() &&
        (*tickets)[0].serial==1 &&
        (*tickets)[2].serial==3,
        "Recovered atomic group rejected"
    );

    cleanup(
        registry,
        store.snapshot().fleet_snapshot()
    );

    std::cout<<"PARTIAL GROUP WRITE FAIL-CLOSED: PASSED\n";
}

void enrollment() {

    Temp temp;

    const auto enrollments=roster();

    {
        es::Store store(
            temp.path(),es::OpenMode::create_new
        );

        df::JournalPersistence persistence(store);

        fl::Registry registry(
            enrollments,15,&persistence
        );

        const auto connections=connect_workers<3>(
            registry,enrollments
        );

        check(
            registry.reserve_group(
                connections,needs,0,roles
            ).has_value(),
            "Initial ownership missing"
        );
    }

    es::Store store(
        temp.path(),es::OpenMode::recover_existing
    );

    const auto before=store.snapshot().sequence();

    auto changed=enrollments;
    changed[0].domain=id(99);

    rejects([&] {

        df::JournalPersistence persistence(store);

        fl::Registry registry(
            changed,15,&persistence
        );
    });

    rejects([&] {

        df::JournalPersistence persistence(store);

        fl::Registry registry(
            std::span<const fl::Enrollment>(
                enrollments
            ).subspan(1),
            15,&persistence
        );
    });

    check(
        store.snapshot().sequence()==before,
        "Invalid enrollment changed durable state"
    );

    df::JournalPersistence persistence(store);

    fl::Registry registry(
        enrollments,15,&persistence
    );

    check(
        registry.snapshot(0).outstanding_reservations==3,
        "Roster rejection released ownership"
    );

    // Reject a second registry using the same adapter.
    rejects([&] {

        fl::Registry duplicate(
            enrollments,15,&persistence
        );
    });

    // Also reject a second, independent adapter.
    rejects([&] {

        df::JournalPersistence competitor(store);

        fl::Registry duplicate(
            enrollments,15,&competitor
        );
    });

    check(
        store.snapshot().sequence()==before,
        "Competing registry changed durable state"
    );

    cleanup(
        registry,
        store.snapshot().fleet_snapshot()
    );

    std::cout<<"DURABLE ENROLLMENT AND OWNER GUARDS: PASSED\n";
    std::cout<<"SEPARATE ADAPTER OWNERSHIP FENCING: PASSED\n";
}

void interleave() {

    Temp temp;

    const auto enrollments=roster();

    ej::Identity execution{};

    execution.request=id(40);
    execution.session=id(41);
    execution.model[0]=std::byte{42};

    ej::Digest digest{};
    digest[0]=std::byte{43};

    {
        es::Store store(
            temp.path(),es::OpenMode::create_new
        );

        df::JournalPersistence persistence(store);

        fl::Registry registry(
            enrollments,15,&persistence
        );

        auto append=[&](const ej::Payload& payload) {

            const auto state=store.snapshot();

            store.append({
                state.sequence()+1,
                state.incarnation(),
                execution,payload
            });
        };

        ej::Begin begin{};

        begin.seed=11;
        begin.output_limit=3;
        begin.eos=2;
        begin.prompt_count=3;
        begin.prefill_rows=2;
        begin.prompt[0]=1;
        begin.prompt[1]=42;
        begin.prompt[2]=123;

        append(begin);

        const auto connections=connect_workers<3>(
            registry,enrollments
        );

        check(
            registry.reserve_group(
                connections,needs,0,roles
            ).has_value(),
            "Interleaved reservation failed"
        );

        append(ej::Ready{3,11,digest});

        append(
            ej::Commit{0,3,7,11,11,digest}
        );

        check(
            store.snapshot().sequence()==8,
            "Combined journal sequence incorrect"
        );
    }

    {
        es::Store store(
            temp.path(),es::OpenMode::recover_existing
        );

        df::JournalPersistence persistence(store);

        fl::Registry registry(
            enrollments,15,&persistence
        );

        const auto state=store.snapshot();

        check(
            state.sequence()==9 &&
            state.incarnation()==2 &&
            state.get(execution).output_count==1 &&
            state.get(execution).output[0]==7 &&
            state.get(execution).phase==
                ej::Phase::needs_replay &&
            registry.snapshot(0).outstanding_reservations==3,
            "Combined execution and ownership recovery failed"
        );

        cleanup(
            registry,
            state.fleet_snapshot()
        );

        check(
            store.snapshot().get(execution).output_count==1,
            "Resource cleanup changed committed output"
        );
    }

    std::cout<<"UNIFIED EXECUTION AND FLEET JOURNAL: PASSED\n";
}

void codec() {

    ej::State state;

    state.apply({1,1,{},ej::Restart{}});

    const auto enrollments=roster();

    auto push=[&](const ej::Payload& payload) {

        const ej::Record record{
            state.sequence()+1,
            state.incarnation(),
            {},
            payload
        };

        const auto bytes=ej::encode(record);

        const auto decoded=ej::decode(bytes);

        check(
            ej::encode(decoded)==bytes,
            "Fleet journal encoding changed"
        );

        state.apply(decoded);
    };

    for (std::size_t i=0;i<3;++i) {

        push(
            ej::FleetConnected{
                enrollments[i],1
            }
        );
    }

    ej::FleetReserved group{};

    group.count=3;

    for (std::size_t i=0;i<3;++i) {

        group.reservations[i]={
            {enrollments[i].device,1},
            static_cast<std::uint64_t>(i)+1,
            needs[i],
            roles[i]
        };
    }

    auto duplicate=group;

    duplicate.reservations[1].owner=
        duplicate.reservations[0].owner;

    rejects([&] { push(duplicate); });

    auto too_large=group;

    too_large.reservations[0].resources.memory_bytes=500;

    rejects([&] { push(too_large); });

    auto wrong_serial=group;

    wrong_serial.reservations[1].serial=9;

    rejects([&] { push(wrong_serial); });

    auto invalid_unused=group;

    invalid_unused.reservations[3].serial=99;

    rejects([&] { push(invalid_unused); });

    check(
        state.sequence()==4 &&
        state.fleet_snapshot().next_serial==1,
        "Rejected group advanced ownership state"
    );

    auto encoded=ej::encode({
        state.sequence()+1,1,{},group
    });

    // The first ticket's reserved padding starts at 141.
    encoded[141]=std::byte{1};

    rejects([&] {
        (void)ej::decode(encoded);
    });

    state.apply({
        state.sequence()+1,2,{},ej::Restart{}
    });

    rejects([&] {
        push(group);
    });

    for (std::size_t i=0;i<3;++i) {

        push(
            ej::FleetConnected{
                enrollments[i],2
            }
        );

        group.reservations[i].owner.epoch=2;
    }

    push(group);

    const auto standby=group.reservations[2];

    auto active=standby;
    active.allocation=fl::Allocation::active;
    active.serial=4;

    push(ej::FleetPromoted{standby,active});

    rejects([&] {
        push(ej::FleetStopped{standby});
    });

    push(ej::FleetStopped{active});

    check(
        state.fleet_snapshot().next_serial==5 &&
        !state.fleet_snapshot().entries[2].reservation,
        "Canonical promotion or cleanup failed"
    );

    std::cout<<"CANONICAL FLEET RECORD AND EPOCH GUARDS: PASSED\n";
}


ej::Identity binding_identity() {

    ej::Identity result{};

    result.request=id(40);
    result.session=id(41);
    result.model[0]=std::byte{42};

    return result;
}

ej::Begin binding_specification() {

    ej::Begin spec{};

    spec.seed=11;
    spec.output_limit=3;
    spec.eos=2;
    spec.prompt_count=3;
    spec.prefill_rows=2;
    spec.prompt[0]=1;
    spec.prompt[1]=42;
    spec.prompt[2]=123;

    return spec;
}

ej::Digest binding_digest(unsigned value) {

    ej::Digest result{};
    result[0]=static_cast<std::byte>(value);

    return result;
}

void append_execution(
    es::Store& store,
    const ej::Identity& execution,
    const ej::Payload& payload
) {

    const auto state=store.snapshot();

    store.append({
        state.sequence()+1,
        state.incarnation(),
        execution,payload
    });
}

void binding_crash() {

    Temp temp;

    const auto enrollments=roster();
    const auto execution=binding_identity();

    const std::array<fl::Allocation,3> active{{
        fl::Allocation::active,
        fl::Allocation::active,
        fl::Allocation::active
    }};

    crash_child([&] {

        es::Store store(
            temp.path(),es::OpenMode::create_new
        );

        df::JournalPersistence persistence(store);

        fl::Registry registry(
            enrollments,15,&persistence
        );

        append_execution(
            store,execution,binding_specification()
        );

        const auto connections=
            connect_workers<3>(registry,enrollments);

        const auto tickets=registry.reserve_group(
            connections,needs,0,active
        );

        check(
            tickets.has_value(),
            "Initial binding route reservation failed"
        );

        for (std::uint32_t stage=0;stage<3;++stage) {

            persistence.bind_execution(
                execution,(*tickets)[stage],stage
            );
        }

        check(
            store.snapshot().active_route_complete(execution),
            "Durable route not committed"
        );

        append_execution(
            store,execution,
            ej::Ready{3,11,binding_digest(10)}
        );

        append_execution(
            store,execution,
            ej::Commit{0,3,7,11,11,binding_digest(20)}
        );

        terminate_now();
    });

    {
        es::Store store(
            temp.path(),es::OpenMode::recover_existing
        );

        df::JournalPersistence persistence(store);

        fl::Registry registry(
            enrollments,15,&persistence
        );

        const auto restored=store.snapshot();
        const auto ownership=restored.fleet_snapshot();

        check(
            restored.incarnation()==2 &&
            restored.get(execution).requires_bindings &&
            restored.get(execution).phase==ej::Phase::needs_replay &&
            restored.get(execution).output_count==1 &&
            restored.get(execution).output[0]==7 &&
            restored.get(execution).sampler_state==11 &&
            !restored.active_route_complete(execution) &&
            registry.snapshot(0).outstanding_reservations==3,
            "Controller death lost execution or ownership"
        );

        for (std::uint32_t stage=0;stage<3;++stage) {

            check(
                ownership.entries[stage].reservation.has_value(),
                "Recovered reservation missing"
            );

            const auto old=
                *ownership.entries[stage].reservation;

            const auto binding=restored.binding_for(old);

            check(
                binding &&
                binding->identity==execution &&
                binding->incarnation==1 &&
                !restored.binding_current(
                    execution,old,stage
                ),
                "Previous binding lost or remained current"
            );

            rejects([&] {
                persistence.bind_execution(
                    execution,old,stage
                );
            });
        }

        rejects([&] {
            append_execution(
                store,execution,
                ej::Ready{4,11,binding_digest(20)}
            );
        });

        cleanup(registry,ownership);

        const auto connections=
            connect_workers<3>(registry,enrollments);

        const auto tickets=registry.reserve_group(
            connections,needs,0,active
        );

        check(
            tickets.has_value(),
            "Reconstructed route reservation failed"
        );

        for (std::uint32_t stage=0;stage<3;++stage) {

            check(
                (*tickets)[stage].owner.epoch==2 &&
                (*tickets)[stage].serial==stage+4,
                "Reconstructed ownership reused identifiers"
            );

            persistence.bind_execution(
                execution,(*tickets)[stage],stage
            );
        }

        append_execution(
            store,execution,
            ej::Ready{4,11,binding_digest(20)}
        );

        append_execution(
            store,execution,
            ej::Commit{1,4,8,11,11,binding_digest(21)}
        );

        check(
            store.snapshot().get(execution).output_count==2 &&
            store.snapshot().get(execution).output[0]==7 &&
            store.snapshot().get(execution).output[1]==8,
            "Recovered commitment history incorrect"
        );

        cleanup(
            registry,
            store.snapshot().fleet_snapshot()
        );
    }

    {
        es::Store store(
            temp.path(),es::OpenMode::recover_existing
        );

        const auto state=store.snapshot();

        check(
            state.incarnation()==3 &&
            state.get(execution).output_count==2 &&
            state.get(execution).requires_bindings &&
            state.get(execution).phase==ej::Phase::needs_replay &&
            !state.active_route_complete(execution),
            "Second reopening lost committed history"
        );
    }

    std::cout<<"ACTUAL BOUND JOURNAL SIGKILL RECOVERY: PASSED\n";
    std::cout<<"OBSOLETE INCARNATION BINDING FENCING: PASSED\n";
    std::cout<<"DURABLE COMMITTED HISTORY PRESERVED: PASSED\n";
}

void binding_partial() {

    Temp temp;

    const auto enrollments=roster();
    const auto execution=binding_identity();

    crash_child([&] {

        es::Store store(
            temp.path(),es::OpenMode::create_new
        );

        df::JournalPersistence persistence(store);

        fl::Registry registry(
            enrollments,15,&persistence
        );

        append_execution(
            store,execution,binding_specification()
        );

        const auto connections=
            connect_workers<1>(registry,enrollments);

        const auto ticket=registry.reserve(
            connections[0],{300,2},
            fl::Allocation::active,0
        );

        check(ticket.has_value(),"Initial ticket missing");

        const auto prefix=fs::file_size(temp.file());

        check(
            prefix==4*es::frame_bytes,
            "Unexpected binding journal boundary"
        );

        struct rlimit limits{};

        check(
            ::getrlimit(RLIMIT_FSIZE,&limits)==0,
            "getrlimit failed"
        );

        limits.rlim_cur=static_cast<rlim_t>(
            prefix+113
        );

        check(
            ::signal(SIGXFSZ,SIG_IGN)!=SIG_ERR,
            "SIGXFSZ setup failed"
        );

        check(
            ::setrlimit(RLIMIT_FSIZE,&limits)==0,
            "setrlimit failed"
        );

        bool failed=false;

        try {

            persistence.bind_execution(
                execution,*ticket,0
            );

        } catch (const std::system_error& error) {

            check(
                error.code().value()==EFBIG,
                "Unexpected partial binding error"
            );

            failed=true;
        }

        check(
            failed &&
            store.poisoned() &&
            !persistence.healthy() &&
            fs::file_size(temp.file())==prefix+113,
            "Partial binding did not poison storage"
        );

        rejects([&] {
            persistence.bind_execution(
                execution,*ticket,0
            );
        });

        rejects([&] {
            (void)registry.snapshot(0);
        });

        terminate_now();
    });

    es::Store store(
        temp.path(),es::OpenMode::recover_existing
    );

    df::JournalPersistence persistence(store);

    fl::Registry registry(
        enrollments,15,&persistence
    );

    const auto state=store.snapshot();
    const auto ownership=state.fleet_snapshot();

    check(
        fs::file_size(temp.file())==5*es::frame_bytes &&
        state.incarnation()==2 &&
        state.size()==1 &&
        ownership.count==1 &&
        ownership.entries[0].reservation.has_value() &&
        !state.get(execution).requires_bindings &&
        registry.snapshot(0).outstanding_reservations==1,
        "Partial binding became committed"
    );

    const auto old=*ownership.entries[0].reservation;

    check(
        !state.binding_for(old),
        "Incomplete binding survived recovery"
    );

    rejects([&] {
        persistence.bind_execution(execution,old,0);
    });

    cleanup(registry,ownership);

    const auto connections=
        connect_workers<1>(registry,enrollments);

    const auto fresh=registry.reserve(
        connections[0],{300,2},
        fl::Allocation::active,0
    );

    check(
        fresh && fresh->serial==2 &&
        fresh->owner.epoch==2,
        "Recovered storage reused ownership identifiers"
    );

    persistence.bind_execution(execution,*fresh,0);

    check(
        store.snapshot().binding_current(
            execution,*fresh,0
        ),
        "Valid binding after recovery rejected"
    );

    cleanup(
        registry,
        store.snapshot().fleet_snapshot()
    );

    std::cout<<"PARTIAL BINDING WRITE FAIL-CLOSED: PASSED\n";
    std::cout<<"PARTIAL BINDING RECOVERY: PASSED\n";
}

} // namespace

int main(int argc,char** argv) {

    try {

        check(argc==2,"Expected durable fleet test name");

        const std::string_view name=argv[1];

        if (name=="group") group();
        else if (name=="recovery") recovery();
        else if (name=="promotion") promotion();
        else if (name=="partial") partial();
        else if (name=="enrollment") enrollment();
        else if (name=="interleave") interleave();
        else if (name=="codec") codec();
        else if (name=="binding-crash") binding_crash();
        else if (name=="binding-partial") binding_partial();
        else throw std::runtime_error("Unknown test case");

        return EXIT_SUCCESS;

    } catch (const std::exception& error) {

        std::cerr<<error.what()<<'\n';

        return EXIT_FAILURE;
    }
}
