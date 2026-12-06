#include "brainkoala/distributed/execution_journal.hpp"

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace ej=brainkoala::distributed::execution_journal;
namespace rg=brainkoala::distributed::resident_generation;

namespace {

void check(bool valid,const char* message) {
    if (!valid) throw std::runtime_error(message);
}

template<class Fn>
void rejects(Fn&& fn) {

    bool rejected=false;

    try {
        fn();
    } catch (const std::invalid_argument&) {
        rejected=true;
    }

    check(rejected,"Invalid operation was accepted");
}

ej::Identity identity(unsigned number) {

    ej::Identity result{};

    result.request[0]=static_cast<ej::Byte>(number);
    result.session[0]=static_cast<ej::Byte>(number);
    result.session[1]=ej::Byte{2};
    result.model[0]=ej::Byte{3};

    return result;
}

ej::Digest digest(unsigned number) {

    ej::Digest result{};
    result[0]=static_cast<ej::Byte>(number);
    return result;
}

ej::Begin specification() {

    ej::Begin result{};

    result.seed=11;
    result.output_limit=3;
    result.eos=2;

    result.prompt_count=3;
    result.prefill_rows=2;

    result.prompt[0]=1;
    result.prompt[1]=42;
    result.prompt[2]=123;

    return result;
}

void push(
    ej::State& state,
    const ej::Identity& id,
    const ej::Payload& payload
) {

    const ej::Record record{
        state.sequence()+1,
        state.incarnation(),
        id,payload
    };

    state.apply(
        ej::decode(ej::encode(record))
    );
}

void restart(ej::State& state) {

    const ej::Record record{
        state.sequence()+1,
        state.incarnation()+1,
        {},ej::Restart{}
    };

    state.apply(
        ej::decode(ej::encode(record))
    );
}

void open(
    ej::State& state,
    const ej::Identity& id,
    const ej::Begin& spec
) {

    push(state,id,spec);

    push(
        state,id,
        ej::Ready{
            spec.prompt_count,
            spec.seed,
            digest(10)
        }
    );
}

void codec() {

    auto spec=specification();

    spec.seed=0xfedcba9876543210ULL;
    spec.sampling.temperature=0.7;
    spec.sampling.top_k=32;
    spec.sampling.top_p=0.9;

    const auto id=identity(1);

    const std::array<ej::Record,5> records{{
        {1,1,{},ej::Restart{}},
        {2,1,id,spec},
        {3,1,id,ej::Ready{3,spec.seed,digest(1)}},
        {4,1,id,ej::Commit{0,3,7,spec.seed,17,digest(2)}},
        {5,1,id,ej::Stop{ej::StopReason::failed}}
    }};

    for (const auto& record:records) {

        const auto bytes=ej::encode(record);

        check(
            ej::encode(ej::decode(bytes))==bytes,
            "Journal record did not round-trip"
        );

        check(
            bytes[0]==ej::Byte{'B'} &&
            bytes[3]==ej::Byte{'1'} &&
            bytes[5]==ej::Byte{1},
            "Unexpected journal version"
        );

        auto bad=bytes;

        bad[6]=ej::Byte{1};

        rejects([&] { (void)ej::decode(bad); });

        bad=bytes;
        bad[0]=ej::Byte{'X'};

        rejects([&] { (void)ej::decode(bad); });

        bad=bytes;
        bad[5]=ej::Byte{2};

        rejects([&] { (void)ej::decode(bad); });
    }

    const auto bytes=ej::encode(records[1]);

    check(
        bytes[15]==ej::Byte{2} &&
        bytes[23]==ej::Byte{1},
        "Journal integer encoding is not big-endian"
    );

    const auto decoded=ej::decode(bytes);

    const auto& begin=std::get<ej::Begin>(decoded.payload);

    check(
        begin.seed==spec.seed &&
        begin.prompt==spec.prompt &&
        begin.sampling.temperature==0.7 &&
        begin.sampling.top_k==32 &&
        begin.sampling.top_p==0.9 &&
        begin.prefill_rows==2,
        "Execution specification changed during encoding"
    );

    auto bad=bytes;
    bad[128]=ej::Byte{255};

    rejects([&] { (void)ej::decode(bad); });

    bad=bytes;
    bad[104]=ej::Byte{255};

    rejects([&] { (void)ej::decode(bad); });

    bad=bytes;
    bad[644]=ej::Byte{1};

    rejects([&] { (void)ej::decode(bad); });

    bad=bytes;
    bad[4]=ej::Byte{255};

    rejects([&] { (void)ej::decode(bad); });

    std::cout << "CANONICAL JOURNAL CODEC: PASSED\n";
}

void commits() {

    ej::State state;

    restart(state);

    const auto id=identity(1);

    auto spec=specification();
    spec.output_limit=2;

    open(state,id,spec);

    const ej::Record first{
        state.sequence()+1,
        state.incarnation(),
        id,ej::Commit{0,3,7,11,11,digest(20)}
    };

    state.apply(first);

    rejects([&] { state.apply(first); });

    const auto sequence=state.sequence();

    rejects([&] {
        push(
            state,id,
            ej::Commit{0,4,9,11,11,digest(21)}
        );
    });

    rejects([&] {
        push(
            state,id,
            ej::Commit{1,4,9,12,12,digest(21)}
        );
    });

    rejects([&] {
        push(
            state,id,
            ej::Commit{1,4,9,11,12,digest(21)}
        );
    });

    check(
        state.sequence()==sequence &&
        state.get(id).output_count==1 &&
        state.get(id).position()==4 &&
        state.get(id).sampler_state==11,
        "Rejected commitment changed state"
    );

    push(
        state,id,
        ej::Commit{1,4,9,11,11,digest(21)}
    );

    const auto& result=state.get(id);

    check(
        result.phase==ej::Phase::output_limit &&
        result.position()==5 &&
        result.output_count==2 &&
        result.output[0]==7 &&
        result.output[1]==9,
        "Committed output or terminal limit is wrong"
    );

    rejects([&] {
        push(
            state,id,
            ej::Commit{2,5,8,11,11,digest(22)}
        );
    });

    std::cout << "ATOMIC TOKEN COMMITMENTS: PASSED\n";
}

void fencing() {

    ej::State state;

    const auto id=identity(1);

    rejects([&] {
        state.apply(
            {1,1,id,specification()}
        );
    });

    restart(state);

    auto spec=specification();
    spec.sampling.temperature=0.8;

    open(state,id,spec);

    push(
        state,id,
        ej::Commit{0,3,7,11,17,digest(20)}
    );

    restart(state);

    check(
        state.incarnation()==2 &&
        state.get(id).phase==ej::Phase::needs_replay &&
        state.get(id).output_count==1 &&
        state.get(id).sampler_state==17,
        "Restart lost committed progress"
    );

    rejects([&] {
        state.apply({
            state.sequence()+1,1,id,
            ej::Commit{1,4,9,17,18,digest(21)}
        });
    });

    rejects([&] {
        push(
            state,id,
            ej::Commit{1,4,9,17,18,digest(21)}
        );
    });

    rejects([&] {
        push(state,id,ej::Ready{4,17,digest(99)});
    });

    rejects([&] {
        push(state,id,ej::Ready{3,17,digest(20)});
    });

    rejects([&] {
        push(state,id,ej::Ready{4,11,digest(20)});
    });

    push(state,id,ej::Ready{4,17,digest(20)});

    rejects([&] {
        push(state,id,ej::Ready{4,17,digest(20)});
    });

    push(
        state,id,
        ej::Commit{1,4,2,17,18,digest(21)}
    );

    check(
        state.get(id).phase==ej::Phase::eos,
        "EOS was not preserved"
    );

    restart(state);

    check(
        state.get(id).phase==ej::Phase::eos &&
        state.get(id).output_count==2,
        "Restart revived a terminal execution"
    );

    rejects([&] {
        push(state,id,ej::Ready{5,18,digest(21)});
    });

    std::cout << "CONTROLLER INCARNATION FENCING: PASSED\n";
}

void isolation() {

    ej::State state;

    restart(state);

    const auto a=identity(1);
    const auto b=identity(2);

    auto spec_b=specification();
    spec_b.seed=27;

    open(state,a,specification());
    open(state,b,spec_b);

    push(
        state,a,
        ej::Commit{0,3,7,11,11,digest(20)}
    );

    check(
        state.get(b).output_count==0 &&
        state.get(b).position()==3 &&
        state.get(b).sampler_state==27,
        "Cross-session progress leakage"
    );

    auto wrong_model=a;
    wrong_model.model[1]=ej::Byte{9};

    rejects([&] {
        push(
            state,wrong_model,
            ej::Commit{1,4,9,11,11,digest(21)}
        );
    });

    auto reused_request=identity(3);
    reused_request.request=a.request;

    rejects([&] {
        push(state,reused_request,specification());
    });

    auto reused_session=identity(4);
    reused_session.session=b.session;

    rejects([&] {
        push(state,reused_session,specification());
    });

    push(
        state,a,
        ej::Stop{ej::StopReason::cancelled}
    );

    push(
        state,b,
        ej::Commit{0,3,8,27,27,digest(30)}
    );

    check(
        state.get(a).phase==ej::Phase::cancelled &&
        state.get(a).output_count==1 &&
        state.get(b).phase==ej::Phase::ready &&
        state.get(b).output_count==1 &&
        state.get(b).output[0]==8,
        "Cancellation affected another execution"
    );

    std::cout << "JOURNAL EXECUTION ISOLATION: PASSED\n";
}

void boundaries() {

    ej::State state;

    restart(state);

    auto spec=specification();
    spec.prompt_count=
        static_cast<std::uint32_t>(ej::prompt_capacity);

    spec.output_limit=24;

    const auto id=identity(1);

    open(state,id,spec);

    push(
        state,id,
        ej::Commit{
            0,spec.prompt_count,7,11,11,digest(20)
        }
    );

    check(
        state.get(id).phase==ej::Phase::context_limit &&
        state.get(id).position()==rg::context_capacity,
        "Context boundary was not enforced"
    );

    auto invalid=specification();

    invalid.prompt_count=128;

    rejects([&] {
        push(state,identity(2),invalid);
    });

    invalid=specification();
    invalid.prompt[5]=1;

    rejects([&] {
        push(state,identity(2),invalid);
    });

    invalid=specification();
    invalid.prompt[0]=49152;

    rejects([&] {
        push(state,identity(2),invalid);
    });

    invalid=specification();
    invalid.prefill_rows=9;

    rejects([&] {
        push(state,identity(2),invalid);
    });

    invalid=specification();
    invalid.sampling.temperature=
        std::numeric_limits<double>::quiet_NaN();

    rejects([&] {
        push(state,identity(2),invalid);
    });

    spec.output_limit=1;

    const auto eos_id=identity(2);

    open(state,eos_id,spec);

    push(
        state,eos_id,
        ej::Commit{
            0,spec.prompt_count,2,11,11,digest(21)
        }
    );

    check(
        state.get(eos_id).phase==ej::Phase::eos,
        "EOS precedence differs from resident generation"
    );

    push(state,identity(3),specification());

    push(
        state,identity(3),
        ej::Stop{ej::StopReason::failed}
    );

    check(
        state.get(identity(3)).phase==ej::Phase::failed,
        "Interrupted prefill could not be terminated"
    );

    std::cout << "JOURNAL GENERATION BOUNDARIES: PASSED\n";
}

void replay() {

    const auto id=identity(1);

    auto spec=specification();
    spec.sampling.temperature=0.7;

    const std::array<ej::Record,8> records{{
        {1,1,{},ej::Restart{}},
        {2,1,id,spec},
        {3,1,id,ej::Ready{3,11,digest(10)}},
        {4,1,id,ej::Commit{0,3,7,11,17,digest(20)}},
        {5,2,{},ej::Restart{}},
        {6,2,id,ej::Ready{4,17,digest(20)}},
        {7,2,id,ej::Commit{1,4,8,17,23,digest(21)}},
        {8,2,id,ej::Stop{ej::StopReason::failed}}
    }};

    std::vector<ej::RecordBytes> journal;

    ej::State original;

    for (const auto& record:records) {
        original.apply(record);
        journal.push_back(ej::encode(record));
    }

    ej::State reconstructed;

    for (const auto& bytes:journal) {
        reconstructed.apply(ej::decode(bytes));
    }

    const auto& a=original.get(id);
    const auto& b=reconstructed.get(id);

    check(
        original.sequence()==reconstructed.sequence() &&
        original.incarnation()==reconstructed.incarnation() &&
        a.identity==b.identity &&
        a.specification.prompt==b.specification.prompt &&
        a.specification.prefill_rows==
            b.specification.prefill_rows &&
        a.output==b.output &&
        a.output_count==b.output_count &&
        a.position()==b.position() &&
        a.phase==b.phase &&
        a.sampler_state==b.sampler_state &&
        a.logits_digest==b.logits_digest &&
        b.phase==ej::Phase::failed,
        "Journal reconstruction changed execution progress"
    );

    ej::State incomplete;

    incomplete.apply(
        ej::decode(journal[0])
    );

    rejects([&] {
        incomplete.apply(
            ej::decode(journal[2])
        );
    });

    check(
        incomplete.sequence()==1 &&
        incomplete.size()==0,
        "Missing record changed reconstructed state"
    );

    std::cout << "DETERMINISTIC JOURNAL RECONSTRUCTION: PASSED\n";
}

void capacity() {

    ej::State state;

    restart(state);

    for (std::size_t i=1;i<=ej::maximum_executions;++i) {

        push(
            state,
            identity(static_cast<unsigned>(i)),
            specification()
        );
    }

    const auto sequence=state.sequence();

    rejects([&] {
        push(state,identity(65),specification());
    });

    check(
        state.size()==ej::maximum_executions &&
        state.sequence()==sequence,
        "Execution limit changed accepted state"
    );

    ej::State bounded;

    for (
        std::uint64_t i=1;
        i<=ej::maximum_records;
        ++i
    ) {
        bounded.apply(
            {i,i,{},ej::Restart{}}
        );
    }

    rejects([&] { restart(bounded); });

    check(
        bounded.sequence()==ej::maximum_records &&
        bounded.incarnation()==ej::maximum_records,
        "Journal sequence exhaustion changed state"
    );

    std::cout << "BOUNDED JOURNAL CAPACITY: PASSED\n";
}


void binding_codec() {

    const auto execution=identity(1);

    const ej::fl::Reservation ticket{
        {identity(20).request,1},
        7,{300,2},ej::fl::Allocation::active
    };

    const ej::Record record{
        10,1,execution,
        ej::BindReservation{ticket,2}
    };

    const auto bytes=ej::encode(record);
    const auto decoded=ej::decode(bytes);

    const auto& binding=
        std::get<ej::BindReservation>(decoded.payload);

    check(
        bytes.size()==648 &&
        bytes[4]==ej::Byte{10} &&
        decoded.identity==execution &&
        binding.reservation==ticket &&
        binding.stage==2 &&
        ej::encode(decoded)==bytes,
        "Binding record round trip failed"
    );

    for (const std::size_t offset:{137U,148U,647U}) {

        auto invalid=bytes;
        invalid[offset]=ej::Byte{1};

        rejects([&] { (void)ej::decode(invalid); });
    }

    auto invalid=record;

    invalid.identity={};

    rejects([&] { (void)ej::encode(invalid); });

    invalid=record;

    std::get<ej::BindReservation>(
        invalid.payload
    ).stage=3;

    rejects([&] { (void)ej::encode(invalid); });

    invalid=record;

    std::get<ej::BindReservation>(
        invalid.payload
    ).reservation.serial=0;

    rejects([&] { (void)ej::encode(invalid); });

    std::cout<<"DURABLE BINDING CODEC: PASSED\n";
}

void binding_route() {

    namespace fl=ej::fl;

    ej::State state;

    restart(state);

    const auto execution=identity(1);
    const auto unrelated=identity(2);
    const auto spec=specification();

    push(state,execution,spec);
    push(state,unrelated,spec);

    ej::FleetReserved group{};

    group.count=4;

    for (std::size_t i=0;i<4;++i) {

        const fl::Enrollment enrollment{
            identity(static_cast<unsigned>(20+i)).request,
            identity(30).request,
            {1000,8}
        };

        push(
            state,{},
            ej::FleetConnected{enrollment,1}
        );

        group.reservations[i]={
            {enrollment.device,1},
            static_cast<std::uint64_t>(i)+1,
            {200,1},
            i==3
                ? fl::Allocation::standby
                : fl::Allocation::active
        };
    }

    push(state,{},group);

    const auto& a=group.reservations[0];
    const auto& b=group.reservations[1];
    const auto& c=group.reservations[2];
    const auto& standby=group.reservations[3];

    const auto before=state.sequence();

    rejects([&] {
        push(
            state,identity(99),
            ej::BindReservation{a,0}
        );
    });

    auto wrong_model=execution;
    wrong_model.model[1]=ej::Byte{42};

    rejects([&] {
        push(
            state,wrong_model,
            ej::BindReservation{a,0}
        );
    });

    auto invalid=a;
    ++invalid.serial;

    rejects([&] {
        push(state,execution,ej::BindReservation{invalid,0});
    });

    invalid=a;
    ++invalid.owner.epoch;

    rejects([&] {
        push(state,execution,ej::BindReservation{invalid,0});
    });

    invalid=a;
    ++invalid.resources.memory_bytes;

    rejects([&] {
        push(state,execution,ej::BindReservation{invalid,0});
    });

    invalid=a;
    invalid.owner.device=identity(77).request;

    rejects([&] {
        push(state,execution,ej::BindReservation{invalid,0});
    });

    check(
        state.sequence()==before,
        "Rejected binding mutated journal sequence"
    );

    push(state,execution,ej::BindReservation{a,0});

    check(
        state.binding_current(execution,a,0) &&
        !state.binding_current(unrelated,a,0) &&
        !state.binding_current(execution,a,1) &&
        !state.active_route_complete(execution),
        "Exact binding identity mismatch"
    );

    rejects([&] {
        push(state,unrelated,ej::BindReservation{a,0});
    });

    rejects([&] {
        push(state,execution,ej::BindReservation{a,0});
    });

    rejects([&] {
        push(state,execution,ej::BindReservation{b,0});
    });

    rejects([&] {
        push(state,execution,ej::Ready{3,11,digest(10)});
    });

    push(state,execution,ej::BindReservation{b,1});
    push(state,execution,ej::BindReservation{c,2});
    push(state,execution,ej::BindReservation{standby,1});

    check(
        state.active_route_complete(execution),
        "Complete durable route not recognized"
    );

    push(state,execution,ej::Ready{3,11,digest(10)});

    push(
        state,execution,
        ej::Commit{0,3,7,11,11,digest(20)}
    );

    auto replacement=standby;
    replacement.serial=5;
    replacement.allocation=fl::Allocation::active;

    push(
        state,{},
        ej::FleetPromoted{standby,replacement}
    );

    const auto old=state.binding_for(b);

    check(
        old &&
        old->fenced &&
        !state.binding_current(execution,b,1) &&
        !state.binding_for(standby) &&
        state.binding_current(execution,replacement,1) &&
        state.active_route_complete(execution) &&
        state.get(execution).phase==ej::Phase::needs_replay &&
        state.get(execution).output_count==1 &&
        state.get(execution).output[0]==7 &&
        state.fleet_snapshot().entries[1].reservation==b,
        "Promotion failed to fence old ownership"
    );

    rejects([&] {
        push(
            state,execution,
            ej::Commit{1,4,8,11,11,digest(21)}
        );
    });

    rejects([&] {
        push(
            state,execution,
            ej::Ready{4,11,digest(99)}
        );
    });

    push(
        state,execution,
        ej::Ready{4,11,digest(20)}
    );

    // Releasing an already fenced primary does not
    // invalidate the correctly reconstructed route.
    push(state,{},ej::FleetStopped{b});

    check(
        !state.binding_for(b) &&
        state.get(execution).phase==ej::Phase::ready,
        "Fenced cleanup invalidated replacement"
    );

    push(state,{},ej::FleetStopped{a});

    check(
        state.get(execution).phase==ej::Phase::needs_replay &&
        !state.active_route_complete(execution) &&
        !state.binding_for(a),
        "Active cleanup failed to invalidate route"
    );

    rejects([&] {
        push(
            state,execution,
            ej::Ready{4,11,digest(20)}
        );
    });

    rejects([&] {
        push(state,unrelated,ej::BindReservation{a,0});
    });

    push(
        state,execution,
        ej::Stop{ej::StopReason::cancelled}
    );

    check(
        state.get(execution).requires_bindings &&
        state.get(execution).output_count==1 &&
        !state.binding_current(execution,c,2),
        "Terminal execution remained current"
    );

    push(state,{},ej::FleetStopped{c});
    push(state,{},ej::FleetStopped{replacement});

    check(
        !state.active_route_complete(execution) &&
        state.get(execution).requires_bindings,
        "Cleanup restored legacy execution mode"
    );

    std::cout<<"EXACT EXECUTION RESERVATION IDENTITY: PASSED\n";
    std::cout<<"BOUND STANDBY PROMOTION FENCING: PASSED\n";
    std::cout<<"ACTIVE ROUTE RECONSTRUCTION GUARD: PASSED\n";
}

} // namespace

int main(int argc,char** argv) {

    try {

        check(argc==2,"Expected one journal test case");

        const std::string_view name=argv[1];

        if (name=="codec") codec();
        else if (name=="commit") commits();
        else if (name=="fencing") fencing();
        else if (name=="isolation") isolation();
        else if (name=="boundaries") boundaries();
        else if (name=="replay") replay();
        else if (name=="capacity") capacity();
        else if (name=="binding-codec") binding_codec();
        else if (name=="binding-route") binding_route();
        else throw std::runtime_error("Unknown test case");

        return EXIT_SUCCESS;

    } catch (const std::exception& error) {

        std::cerr << error.what() << '\n';

        return EXIT_FAILURE;
    }
}
