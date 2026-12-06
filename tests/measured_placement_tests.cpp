#include "brainkoala/distributed/placement.hpp"

#include <iostream>

namespace fl=brainkoala::distributed::fleet;
namespace pl=brainkoala::distributed::placement;
namespace bp=brainkoala::protocol;

void check(bool valid,const char* message) {
    if (!valid) throw std::runtime_error(message);
}

fl::Id id(unsigned value) {

    fl::Id result{};

    result[0]=static_cast<std::byte>(value);

    return result;
}

bp::ModelDigest model() {

    bp::ModelDigest result{};

    result[0]=std::byte{1};

    return result;
}

constexpr fl::Offer normal{
    {2000,8},
    {1500,6},
    {800,4},
    true,false
};

std::array<fl::Enrollment,4> roster(
    bool shared,
    std::uint64_t ceiling
) {

    std::array<fl::Enrollment,4> result{};

    for (std::size_t i=0;i<result.size();++i) {

        const auto n=static_cast<unsigned>(i);

        result[i]={
            id(n+1),
            id(shared ? 20 : 20+n),
            {ceiling,4}
        };
    }

    return result;
}

pl::Request request_for(bool shared=false) {

    pl::Request request{};

    request.model=model();

    request.stages={{
        {{320,1},108,2412},
        {{192,1},2412,2412},
        {{320,1},2412,196716}
    }};

    request.basis=pl::CostBasis::acknowledged_service;

    request.domain_mode=
        shared
            ? pl::DomainMode::private_shared
            : pl::DomainMode::distinct;

    request.protected_stage=1;
    request.max_age_seconds=3;
    request.max_step_us=1000000;

    return request;
}

struct Fixture final {

    const std::array<fl::Enrollment,4> enrolled;

    fl::Registry registry;

    pl::Request request;

    std::array<pl::Profile,4> profiles{};

    explicit Fixture(
        bool shared=false,
        std::uint64_t ceiling=1200
    ) :
        enrolled(roster(shared,ceiling)),
        registry(enrolled,10),
        request(request_for(shared)) {

        for (std::size_t i=0;i<profiles.size();++i) {

            const auto connection=registry.connect(
                enrolled[i].device,normal,10
            );

            check(
                connection.has_value(),
                "Cannot create measured fixture"
            );

            auto& profile=profiles[i];

            profile.owner=*connection;
            profile.model=model();
            profile.measured_at=10;

            profile.link={
                5,5,
                1000,100,
                100000000,100000000
            };

            const auto view=registry.device(
                connection->device,10
            );

            check(
                view.has_value(),
                "Missing fixture view"
            );

            profile.policy_revision=view->policy_revision;
        }

        record(0,0,10000);
        record(1,1,22000);
        record(2,2,30000);
        record(3,1,15000);

        // Fast, compatible but already needed for stage 0.
        record(0,1,5000);
    }

    void record(
        std::size_t worker,
        std::size_t stage,
        std::uint64_t maximum
    ) {

        auto& profile=profiles[worker];

        const auto view=registry.device(
            profile.owner.device,10
        );

        check(
            view &&
            pl::record_calibration(
                profile,*view,stage,
                {
                    request.stages[stage],
                    10,
                    {maximum-2,maximum-1,maximum}
                }
            ),
            "Cannot record calibration"
        );
    }

    std::optional<pl::Plan> choose(
        fl::Tick now=10
    ) {

        return pl::choose(
            registry,profiles,request,now
        );
    }
};

void expect_protected(const pl::Plan& plan) {

    check(
        plan.count==4 &&
        plan.slots[0].owner.device==id(1) &&
        plan.slots[1].owner.device==id(4) &&
        plan.slots[2].owner.device==id(3) &&
        plan.slots[3].owner.device==id(2) &&
        plan.slots[3].allocation==fl::Allocation::standby &&
        plan.estimated_step_us==55000 &&
        plan.estimated_replacement_step_us==62000,
        "Incorrect measured alternative selection or cost"
    );
}

void measured_selection() {

    Fixture fixture;

    const auto plan=fixture.choose();

    check(plan.has_value(),"Missing measured plan");

    expect_protected(*plan);

    auto reordered=fixture.profiles;

    std::reverse(reordered.begin(),reordered.end());

    const auto again=pl::choose(
        fixture.registry,reordered,
        fixture.request,10
    );

    check(
        again.has_value(),
        "Profile ordering changed feasibility"
    );

    expect_protected(*again);

    auto incompatible=fixture.profiles;

    incompatible[3].calibration[1]->need.output_bytes++;

    check(
        !pl::choose(
            fixture.registry,incompatible,
            fixture.request,10
        ),
        "Incompatible calibrated shape accepted"
    );

    auto missing=fixture.profiles;

    missing[3].calibration[1].reset();

    missing[3].decode_us[1]=1;

    check(
        !pl::choose(
            fixture.registry,missing,
            fixture.request,10
        ),
        "Compute-only estimate substituted for calibration"
    );

    auto slow=fixture.profiles;

    slow[2].link.download_bytes_per_second=1000;

    check(
        !pl::choose(
            fixture.registry,slow,
            fixture.request,10
        ),
        "Network floor ignored"
    );

    auto stale=fixture.profiles;

    stale[3].calibration[1]->measured_at=6;

    check(
        !pl::choose(
            fixture.registry,stale,
            fixture.request,10
        ),
        "Expired calibration accepted"
    );

    stale=fixture.profiles;

    stale[3].measured_at=6;

    check(
        !pl::choose(
            fixture.registry,stale,
            fixture.request,10
        ),
        "Expired link observation accepted"
    );

    stale=fixture.profiles;

    stale[3].calibration[1]->measured_at=11;

    check(
        !pl::choose(
            fixture.registry,stale,
            fixture.request,10
        ),
        "Future calibration accepted"
    );

    auto tight=fixture.request;

    tight.max_step_us=60000;

    check(
        !pl::choose(
            fixture.registry,fixture.profiles,tight,10
        ),
        "Replacement service ceiling ignored"
    );

    std::cout
        << "MEASURED COST WITHOUT DOUBLE COUNTING: PASSED\n"
        << "ALTERNATIVE PARTITION SELECTION: PASSED\n"
        << "INDEPENDENT PROFILE VALIDITY: PASSED\n";
}

void consent_fencing() {

    Fixture fixture;

    const auto initial=fixture.choose();

    check(initial.has_value(),"Missing initial plan");

    const auto owner=fixture.profiles[1].owner;

    check(
        fixture.registry.heartbeat(owner,1,normal,11),
        "Unchanged policy heartbeat failed"
    );

    check(
        !pl::admit(fixture.registry,*initial,11) &&
        fixture.registry.snapshot(11)
            .outstanding_reservations==0,
        "Obsolete heartbeat admission succeeded"
    );

    const auto refreshed=fixture.choose(11);

    check(
        refreshed.has_value(),
        "Unchanged policy invalidated calibration"
    );

    auto paused=normal;

    paused.enabled=false;

    check(
        fixture.registry.heartbeat(owner,2,paused,11),
        "Consent pause failed"
    );

    check(
        fixture.registry.heartbeat(owner,3,normal,11),
        "Consent resume failed"
    );

    check(
        !fixture.choose(11),
        "Old profile revived after consent change"
    );

    check(
        !pl::admit(fixture.registry,*refreshed,11),
        "Old consent plan remained admissible"
    );

    fixture.request.require_standby=false;

    const auto reduced=fixture.choose(11);

    check(
        reduced &&
        reduced->count==3 &&
        reduced->protected_stage==pl::stage_count &&
        reduced->estimated_replacement_step_us==0,
        "Explicit reduced-redundancy selection failed"
    );

    const auto reservations=pl::admit(
        fixture.registry,*reduced,11
    );

    check(
        reservations &&
        reservations->size()==3 &&
        fixture.registry.snapshot(11).reserved==
            fl::Resources{832,3},
        "Three-primary distinct admission failed"
    );

    for (const auto& reservation:*reservations) {

        check(
            fixture.registry.confirm_stopped(reservation),
            "Reduced plan cleanup failed"
        );
    }

    check(
        !pl::admit(fixture.registry,*reduced,14),
        "Expired plan admitted"
    );

    check(
        fixture.registry.snapshot(14).reserved==
            fl::Resources{},
        "Rejected plan leaked resources"
    );

    std::cout
        << "CONSENT REVISION FENCING: PASSED\n"
        << "EXPLICIT THREE-PRIMARY ADMISSION: PASSED\n";
}

void shared_domain() {

    Fixture fixture(true);

    const auto plan=fixture.choose();

    check(plan.has_value(),"Missing shared measured plan");

    expect_protected(*plan);

    auto distinct=fixture.request;

    distinct.domain_mode=pl::DomainMode::distinct;

    check(
        !pl::choose(
            fixture.registry,fixture.profiles,
            distinct,10
        ),
        "Shared capacity treated as independent domains"
    );

    check(
        fixture.registry.heartbeat(
            fixture.profiles[3].owner,
            1,normal,11
        ),
        "Shared heartbeat fixture failed"
    );

    check(
        !pl::admit(fixture.registry,*plan,11) &&
        fixture.registry.snapshot(11).reserved==
            fl::Resources{},
        "Shared admission ignored heartbeat fencing"
    );

    const auto current=fixture.choose(11);

    check(
        current.has_value(),
        "Shared plan refresh failed"
    );

    const auto admitted=pl::admit(
        fixture.registry,*current,11
    );

    check(
        admitted &&
        admitted->size()==4 &&
        fixture.registry.snapshot(11).reserved==
            fl::Resources{1024,4} &&
        fixture.registry.snapshot(11).schedulable_domains==0,
        "Shared capacity misaccounted"
    );

    check(
        fixture.registry.confirm_stopped((*admitted)[1]),
        "Shared primary cleanup failed"
    );

    const auto promoted=fixture.registry.promote_standby(
        (*admitted)[3],11
    );

    check(
        promoted &&
        promoted->allocation==fl::Allocation::active &&
        !fixture.registry.confirm_stopped((*admitted)[3]),
        "Shared promotion fencing failed"
    );

    check(
        fixture.registry.confirm_stopped((*admitted)[0]) &&
        fixture.registry.confirm_stopped((*admitted)[2]) &&
        fixture.registry.confirm_stopped(*promoted),
        "Shared reservation cleanup failed"
    );

    Fixture tight(true,900);

    check(
        !tight.choose(),
        "Aggregate physical ceiling exceeded"
    );

    tight.request.require_standby=false;

    const auto reduced=tight.choose();

    check(
        reduced && reduced->count==3,
        "Valid reduced shared capacity rejected"
    );

    const auto three=pl::admit(
        tight.registry,*reduced,10
    );

    check(
        three &&
        three->size()==3 &&
        tight.registry.snapshot(10).reserved==
            fl::Resources{832,3},
        "Reduced shared admission incorrect"
    );

    for (const auto& reservation:*three) {

        check(
            tight.registry.confirm_stopped(reservation),
            "Shared reduced cleanup failed"
        );
    }

    check(
        tight.registry.snapshot(10).reserved==
            fl::Resources{},
        "Shared reduced resources leaked"
    );

    std::cout
        << "SHARED-DOMAIN CAPACITY CEILING: PASSED\n"
        << "SHARED ATOMIC ADMISSION AND PROMOTION: PASSED\n";
}

int main() {

    try {

        measured_selection();

        consent_fencing();

        shared_domain();

        std::cout
            << "MEASURED PLACEMENT ACCEPTANCE: PASSED\n";

        return 0;

    } catch (const std::exception& error) {

        std::cerr << "FAIL: " << error.what() << '\n';

        return 1;
    }
}
