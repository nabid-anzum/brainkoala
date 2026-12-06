#include "brainkoala/distributed/placement.hpp"

#include <iostream>

namespace fl=brainkoala::distributed::fleet;
namespace pl=brainkoala::distributed::placement;
namespace bp=brainkoala::protocol;

void check(bool valid,const char* message) {
    if (!valid) throw std::runtime_error(message);
}

fl::Id id(unsigned number) {

    fl::Id value{};

    value[0]=static_cast<std::byte>(number);

    return value;
}

bp::ModelDigest digest(unsigned number) {

    bp::ModelDigest value{};

    value[0]=static_cast<std::byte>(number);

    return value;
}

void measurement_tests() {

    std::array<pl::Probe,5> samples{};

    for (std::size_t i=0;i<4;++i) {

        const auto duration=
            static_cast<std::uint64_t>(i+1)*100;

        samples[i]={
            true,
            duration,
            10000,
            duration,
            20000,
            duration*2
        };
    }

    const auto result=pl::summarize(samples);

    check(
        result &&
        result->attempts==5 &&
        result->successful==4 &&
        result->round_trip_p95_us==400 &&
        result->jitter_us==200 &&
        result->upload_bytes_per_second==25000000 &&
        result->download_bytes_per_second==25000000,
        "Incorrect bounded measurement summary"
    );

    check(
        pl::transfer_us(1,3000000)==1,
        "Transfer duration was rounded down"
    );

    auto invalid=samples;

    invalid[1].upload_us=0;

    check(
        !pl::summarize(invalid),
        "Invalid transfer duration accepted"
    );

    invalid=samples;

    invalid[2].completed=false;
    invalid[3].completed=false;

    check(
        !pl::summarize(invalid),
        "Insufficient successful observations accepted"
    );

    check(
        !pl::summarize(
            std::span(samples).first(2)
        ),
        "Insufficient probe attempts accepted"
    );

    std::cout
        << "BOUNDED MEASUREMENT SUMMARY: PASSED\n";
}

const fl::Offer normal{
    {1024,8},
    {800,6},
    {600,4},
    true,false
};

std::array<fl::Enrollment,9> roster() {

    std::array<fl::Enrollment,9> result{};

    for (std::size_t i=0;i<result.size();++i) {

        const auto device=
            static_cast<unsigned>(i+1);

        // Devices two and five intentionally share
        // one trusted hardware capacity domain.
        const auto domain=
            device==5 ? 2 : device;

        result[i]={
            id(device),
            id(domain+20),
            {800,6}
        };
    }

    return result;
}

pl::Request request_for(unsigned stage=1) {

    pl::Request request{};

    request.model=digest(1);

    request.protected_stage=stage;

    request.max_age_seconds=3;

    request.max_step_us=1000000;

    request.stages[0]={
        {320,1},
        108,
        2412
    };

    request.stages[1]={
        {192,1},
        2412,
        2412
    };

    request.stages[2]={
        {320,1},
        2412,
        196716
    };

    return request;
}

struct Fixture final {

    const std::array<fl::Enrollment,9> enrolled=roster();

    fl::Registry registry{enrolled,10};

    std::array<pl::Profile,9> profiles{};

    Fixture() {

        for (std::size_t i=0;i<profiles.size();++i) {

            const auto connection=registry.connect(
                enrolled[i].device,normal,10
            );

            check(
                connection.has_value(),
                "Cannot enroll placement fixture"
            );

            profiles[i].owner=*connection;

            profiles[i].model=digest(1);

            profiles[i].measured_at=10;

            profiles[i].link={
                10,10,
                1000,100,
                100000000,100000000
            };
        }

        profiles[0].decode_us[0]=2000;
        profiles[1].decode_us[1]=2000;
        profiles[2].decode_us[2]=2000;

        profiles[3].decode_us[1]=4000;

        // Attractive compute time, but the same physical
        // domain as the main middle-partition candidate.
        profiles[4].decode_us[2]=1;

        // Invalid network latency.
        profiles[5].decode_us[1]=1;
        profiles[5].link.round_trip_p95_us=900000;

        // Old measurement.
        profiles[6].decode_us[1]=1;
        profiles[6].measured_at=0;

        // Incompatible model binding.
        profiles[7].decode_us[1]=1;
        profiles[7].model=digest(2);

        // Fast compute cannot compensate for a link
        // too slow to return the final vocabulary logits.
        profiles[8].decode_us[2]=1;
        profiles[8].link.download_bytes_per_second=10000;
    }
};

void expect_plan(const pl::Plan& plan) {

    for (std::size_t i=0;i<4;++i) {

        check(
            plan.slots[i].owner.device==
                id(static_cast<unsigned>(i+1)),
            "Incorrect primary or standby device"
        );
    }

    check(
        plan.slots[3].stage==1 &&
        plan.slots[3].allocation==fl::Allocation::standby &&
        plan.estimated_step_us>0 &&
        plan.estimated_replacement_step_us>
            plan.estimated_step_us,
        "Incorrect placement score or standby role"
    );
}

void deterministic_placement_tests() {

    Fixture fixture;

    const auto request=request_for();

    const auto result=pl::choose(
        fixture.registry,
        fixture.profiles,
        request,
        10
    );

    check(result.has_value(),"Expected feasible plan");

    expect_plan(*result);

    auto shuffled=fixture.profiles;

    std::reverse(shuffled.begin(),shuffled.end());

    const auto reordered=pl::choose(
        fixture.registry,shuffled,request,10
    );

    check(
        reordered.has_value(),
        "Reordered profiles lost feasible plan"
    );

    expect_plan(*reordered);

    check(
        reordered->estimated_step_us==
            result->estimated_step_us &&
        reordered->estimated_replacement_step_us==
            result->estimated_replacement_step_us,
        "Placement depends on input order"
    );

    check(
        result->estimated_step_us==11370 &&
        result->estimated_replacement_step_us==13370,
        "Unexpected serialized cost estimate"
    );

    auto without_spare=fixture.profiles;

    without_spare[3].decode_us={};

    check(
        !pl::choose(
            fixture.registry,
            without_spare,
            request,
            10
        ),
        "Missing recovery capacity was ignored"
    );

    auto duplicate=fixture.profiles;

    duplicate[8]=duplicate[0];

    bool rejected=false;

    try {

        (void)pl::choose(
            fixture.registry,duplicate,request,10
        );

    } catch (const std::invalid_argument&) {
        rejected=true;
    }

    check(rejected,"Duplicate identity accepted");

    std::cout
        << "DETERMINISTIC LATENCY-AWARE PLACEMENT: PASSED\n"
        << "SHARED-DOMAIN AND BANDWIDTH GUARDS: PASSED\n"
        << "MANDATORY RECOVERY CAPACITY: PASSED\n";
}

void telemetry_guards() {

    Fixture fixture;

    const auto request=request_for();

    auto profiles=fixture.profiles;

    profiles[3].link.successful=7;

    check(
        !pl::choose(
            fixture.registry,profiles,request,10
        ),
        "Excessive probe failures accepted"
    );

    profiles=fixture.profiles;
    profiles[3].measured_at=11;

    check(
        !pl::choose(
            fixture.registry,profiles,request,10
        ),
        "Future measurement accepted"
    );

    profiles=fixture.profiles;
    ++profiles[3].owner.epoch;

    check(
        !pl::choose(
            fixture.registry,profiles,request,10
        ),
        "Obsolete connection measurement accepted"
    );

    profiles=fixture.profiles;
    profiles[3].model=digest(2);

    check(
        !pl::choose(
            fixture.registry,profiles,request,10
        ),
        "Incompatible standby model accepted"
    );

    profiles=fixture.profiles;
    profiles[3].link.upload_bytes_per_second=0;

    check(
        !pl::choose(
            fixture.registry,profiles,request,10
        ),
        "Unmeasured upload capability accepted"
    );

    auto tight=request;
    tight.max_step_us=12370;

    check(
        !pl::choose(
            fixture.registry,fixture.profiles,tight,10
        ),
        "Recovery path exceeded latency ceiling"
    );

    auto paused=normal;
    paused.enabled=false;

    check(
        fixture.registry.heartbeat(
            fixture.profiles[3].owner,
            1,paused,11
        ),
        "Consent withdrawal failed"
    );

    check(
        !pl::choose(
            fixture.registry,
            fixture.profiles,
            request,
            11
        ),
        "Paused standby was considered eligible"
    );

    std::cout
        << "FRESHNESS, MODEL AND CONSENT GUARDS: PASSED\n"
        << "NETWORK RELIABILITY AND RECOVERY BOUNDS: PASSED\n";
}

void admission_tests() {

    Fixture fixture;

    const auto request=request_for();

    const auto initial=pl::choose(
        fixture.registry,
        fixture.profiles,
        request,
        10
    );

    check(initial.has_value(),"Missing initial plan");

    // Any newer capacity report invalidates the plan's
    // corresponding heartbeat observation.
    check(
        fixture.registry.heartbeat(
            fixture.profiles[1].owner,
            1,normal,11
        ),
        "Heartbeat update failed"
    );

    check(
        !pl::admit(fixture.registry,*initial,11),
        "Obsolete placement admission succeeded"
    );

    check(
        fixture.registry.snapshot(11)
            .outstanding_reservations==0,
        "Rejected plan partially reserved resources"
    );

    const auto refreshed=pl::choose(
        fixture.registry,
        fixture.profiles,
        request,
        11
    );

    check(
        refreshed.has_value(),
        "Placement refresh failed"
    );

    expect_plan(*refreshed);

    const auto group=pl::admit(
        fixture.registry,*refreshed,11
    );

    check(
        group && group->size()==4,
        "Cross-domain admission failed"
    );

    const auto snapshot=fixture.registry.snapshot(11);

    check(
        snapshot.outstanding_reservations==4 &&
        snapshot.reserved==fl::Resources{1024,4} &&
        (*group)[3].allocation==
            fl::Allocation::standby,
        "Primary or recovery capacity was misaccounted"
    );

    check(
        !pl::admit(
            fixture.registry,*refreshed,11
        ),
        "Duplicate placement reservation accepted"
    );

    // Simulate trusted cleanup of a completed or failed
    // primary assignment before promoting the reserved spare.
    check(
        fixture.registry.confirm_stopped((*group)[1]),
        "Primary reservation cleanup failed"
    );

    const auto promoted=fixture.registry.promote_standby(
        (*group)[3],11
    );

    check(
        promoted &&
        promoted->allocation==fl::Allocation::active &&
        promoted->resources==(*group)[3].resources &&
        promoted->serial!=(*group)[3].serial,
        "Cross-domain standby promotion failed"
    );

    check(
        !fixture.registry.confirm_stopped((*group)[3]),
        "Obsolete standby reservation remained authoritative"
    );

    check(
        fixture.registry.confirm_stopped((*group)[0]) &&
        fixture.registry.confirm_stopped((*group)[2]) &&
        fixture.registry.confirm_stopped(*promoted),
        "Cross-domain cleanup failed"
    );

    check(
        fixture.registry.snapshot(11).reserved==
            fl::Resources{},
        "Placement reservation leaked"
    );

    check(
        !pl::admit(fixture.registry,*refreshed,14),
        "Expired measurement plan admitted"
    );

    std::cout
        << "ATOMIC CROSS-DOMAIN ADMISSION: PASSED\n"
        << "HEARTBEAT SNAPSHOT AND EXPIRY FENCING: PASSED\n"
        << "STANDBY PROMOTION AND CLEANUP: PASSED\n";
}

void direct_domain_guards() {

    Fixture fixture;

    const std::array<fl::Connection,2> connections{
        fixture.profiles[1].owner,
        fixture.profiles[4].owner
    };

    const std::array<std::uint64_t,2> sequences{0,0};

    const std::array<fl::Resources,2> needs{{
        {192,1},{192,1}
    }};

    const std::array<fl::Allocation,2> roles{
        fl::Allocation::active,
        fl::Allocation::standby
    };

    check(
        !fixture.registry.reserve_distinct(
            connections,sequences,needs,roles,10
        ),
        "Overlapping hardware domains reserved"
    );

    check(
        fixture.registry.snapshot(10)
            .outstanding_reservations==0,
        "Domain conflict partially committed"
    );

    const std::array<fl::Connection,2> separate{
        fixture.profiles[0].owner,
        fixture.profiles[1].owner
    };

    auto excessive=needs;
    excessive[1].memory_bytes=601;

    check(
        !fixture.registry.reserve_distinct(
            separate,sequences,excessive,roles,10
        ),
        "Local memory consent exceeded"
    );

    auto invalid_roles=roles;

    invalid_roles[1]=static_cast<fl::Allocation>(99);

    check(
        !fixture.registry.reserve_distinct(
            separate,sequences,needs,invalid_roles,10
        ),
        "Unknown allocation role accepted"
    );

    check(
        fixture.registry.snapshot(10).reserved==
            fl::Resources{},
        "Invalid atomic allocation leaked resources"
    );

    std::cout
        << "DIRECT RESERVATION SAFETY GUARDS: PASSED\n";
}

void all_partition_roles() {

    for (unsigned stage=0;stage<3;++stage) {

        Fixture fixture;

        auto profiles=fixture.profiles;

        // Create one slower compatible standby for
        // the requested partition, not a universal spare.
        profiles[3].decode_us={};
        profiles[3].decode_us[stage]=5000;

        // Keep only the four unambiguous candidates.
        const auto pool=std::span(profiles).first(4);

        const auto plan=pl::choose(
            fixture.registry,pool,request_for(stage),10
        );

        check(
            plan &&
            plan->protected_stage==stage &&
            plan->slots[3].stage==stage &&
            plan->slots[3].owner.device==id(4),
            "Partition-specific standby planning failed"
        );

        const auto reservations=pl::admit(
            fixture.registry,*plan,10
        );

        check(
            reservations && reservations->size()==4,
            "Partition-specific placement admission failed"
        );

        for (const auto& reservation:*reservations) {

            check(
                fixture.registry.confirm_stopped(
                    reservation
                ),
                "Partition-specific cleanup failed"
            );
        }
    }

    std::cout
        << "ALL THREE STANDBY PARTITION ROLES: PASSED\n";
}

int main() {

    try {

        measurement_tests();

        deterministic_placement_tests();

        telemetry_guards();

        admission_tests();

        direct_domain_guards();

        all_partition_roles();

        std::cout
            << "PLACEMENT FOUNDATION ACCEPTANCE: PASSED\n";

        return 0;

    } catch (const std::exception& error) {

        std::cerr << "FAIL: " << error.what() << '\n';

        return 1;
    }
}
