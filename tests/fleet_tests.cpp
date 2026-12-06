#include "brainkoala/distributed/fleet.hpp"

#include <iostream>

namespace fl=brainkoala::distributed::fleet;

void check(bool value,const char* message) {
    if (!value) {
        throw std::runtime_error(message);
    }
}

fl::Id id(unsigned number) {

    fl::Id result{};

    result[0]=static_cast<std::byte>(number&255U);
    result[1]=static_cast<std::byte>((number>>8U)&255U);

    return result;
}

const std::array<fl::Enrollment,3> enrollments{{
    {id(1),id(10),{50,3}},
    {id(2),id(10),{50,3}},
    {id(3),id(20),{100,8}}
}};

const fl::Offer normal{
    {100,8},
    {80,6},
    {60,4},
    true,false
};

fl::Connection connect(
    fl::Registry& registry,
    unsigned device,
    fl::Tick now
) {

    const auto connection=registry.connect(
        id(device),normal,now
    );

    check(
        connection.has_value(),
        "Expected authorized device connection"
    );

    return *connection;
}

fl::DeviceView view(
    fl::Registry& registry,
    unsigned device,
    fl::Tick now
) {

    const auto result=registry.device(id(device),now);

    check(result.has_value(),"Expected device record");

    return *result;
}

void enrollment_and_heartbeat() {

    auto duplicate=enrollments;
    duplicate[1].device=duplicate[0].device;

    bool rejected=false;

    try {

        fl::Registry invalid(duplicate);
        (void)invalid;

    } catch (const std::invalid_argument&) {
        rejected=true;
    }

    check(rejected,"Duplicate enrollment accepted");

    auto inconsistent=enrollments;
    inconsistent[1].domain_limit={99,3};

    rejected=false;

    try {

        fl::Registry invalid(inconsistent);
        (void)invalid;

    } catch (const std::invalid_argument&) {
        rejected=true;
    }

    check(rejected,"Inconsistent domain limits accepted");

    fl::Registry registry(enrollments);

    auto snapshot=registry.snapshot(0);

    check(
        snapshot.registered==3 &&
        snapshot.fresh_connections==0,
        "Initial authorized device count incorrect"
    );

    check(
        !registry.connect(id(99),normal,0),
        "Unknown device connected"
    );

    auto invalid=normal;
    invalid.available.memory_bytes=101;

    check(
        !registry.connect(id(1),invalid,0),
        "Impossible capability offer accepted"
    );

    const auto first=connect(registry,1,1);

    check(first.epoch==1,"Initial epoch incorrect");

    check(
        !registry.connect(id(1),normal,2),
        "Duplicate live device connection accepted"
    );

    check(
        registry.heartbeat(first,1,normal,3),
        "Valid heartbeat rejected"
    );

    check(
        view(registry,1,3).lease_until==18,
        "Heartbeat did not renew lease"
    );

    check(
        !registry.heartbeat(first,1,normal,4),
        "Replayed heartbeat accepted"
    );

    check(
        !registry.heartbeat(first,3,normal,5),
        "Skipped heartbeat sequence accepted"
    );

    check(
        !registry.heartbeat(first,2,invalid,6),
        "Invalid heartbeat offer accepted"
    );

    check(
        view(registry,1,6).lease_until==18,
        "Rejected heartbeat extended lease"
    );

    check(
        view(registry,1,18).state==fl::State::stale,
        "Expired device not marked stale"
    );

    check(
        !registry.heartbeat(first,2,normal,18),
        "Expired connection revived by heartbeat"
    );

    const auto second=connect(registry,1,19);

    check(second.epoch==2,"Reconnect epoch not advanced");

    check(
        !registry.heartbeat(first,2,normal,19),
        "Obsolete connection updated device"
    );

    check(
        !registry.disconnect(first,19),
        "Obsolete connection disconnected new device"
    );

    check(
        registry.heartbeat(second,1,normal,20),
        "New connection heartbeat failed"
    );

    check(
        registry.disconnect(second,21),
        "Current connection disconnect failed"
    );

    check(
        view(registry,1,21).state==fl::State::offline,
        "Disconnected device state incorrect"
    );

    check(
        !registry.heartbeat(second,2,normal,21),
        "Disconnected connection revived"
    );

    std::cout
        << "Enrollment, heartbeat and reconnect fencing: PASSED\n";
}

void shared_capacity_and_reservations() {

    fl::Registry registry(enrollments);

    const auto a=connect(registry,1,0);
    const auto b=connect(registry,2,0);
    const auto c=connect(registry,3,0);

    auto reduced=normal;

    reduced.available={30,2};

    check(
        registry.heartbeat(b,1,reduced,1),
        "Capacity update failed"
    );

    auto snapshot=registry.snapshot(1);

    check(
        snapshot.registered==3 &&
        snapshot.fresh_connections==3 &&
        snapshot.schedulable_domains==2 &&
        snapshot.schedulable==fl::Resources{110,7},
        "Shared capacity was double-counted"
    );

    check(
        !registry.reserve(
            a,{51,3},fl::Allocation::active,1
        ),
        "Domain memory limit exceeded"
    );

    check(
        !registry.reserve(
            a,{50,4},fl::Allocation::active,1
        ),
        "Domain CPU limit exceeded"
    );

    const auto active=registry.reserve(
        a,{40,2},fl::Allocation::active,1
    );

    check(active.has_value(),"Active reservation failed");

    check(
        view(registry,1,1).state==fl::State::active,
        "Active device state incorrect"
    );

    check(
        !registry.reserve(
            b,{10,1},fl::Allocation::active,1
        ),
        "Shared physical domain was allocated twice"
    );

    snapshot=registry.snapshot(1);

    check(
        snapshot.reserved==fl::Resources{40,2} &&
        snapshot.schedulable==fl::Resources{60,4} &&
        snapshot.schedulable_domains==1,
        "Active reservation capacity incorrect"
    );

    const auto spare=registry.reserve(
        c,{30,2},fl::Allocation::standby,1
    );

    check(spare.has_value(),"Standby reservation failed");

    check(
        view(registry,3,1).state==fl::State::standby,
        "Standby device state incorrect"
    );

    snapshot=registry.snapshot(1);

    check(
        snapshot.reserved==fl::Resources{70,4} &&
        snapshot.schedulable==fl::Resources{} &&
        snapshot.outstanding_reservations==2 &&
        snapshot.schedulable_domains==0,
        "Standby capacity remained available for scheduling"
    );

    check(
        registry.confirm_stopped(*active),
        "Confirmed active cleanup failed"
    );

    check(
        registry.confirm_stopped(*spare),
        "Confirmed standby cleanup failed"
    );

    check(
        registry.snapshot(1).reserved==fl::Resources{} &&
        registry.snapshot(1).schedulable==
            fl::Resources{110,7},
        "Confirmed cleanup did not restore capacity"
    );

    check(
        !registry.confirm_stopped(*active),
        "Duplicate cleanup accepted"
    );

    std::cout
        << "Shared capacity deduplication and standby accounting: PASSED\n";
}

void consent_and_cleanup_fencing() {

    fl::Registry registry(enrollments);

    const auto first=connect(registry,1,0);
    const auto other=connect(registry,2,0);

    const auto active=registry.reserve(
        first,{40,2},fl::Allocation::active,1
    );

    check(active.has_value(),"Active reservation failed");

    auto reduced=normal;
    reduced.consent={20,1};

    check(
        registry.heartbeat(first,1,reduced,2),
        "Consent reduction not recorded"
    );

    check(
        view(registry,1,2).state==fl::State::draining,
        "Consent reduction did not require draining"
    );

    reduced.enabled=false;

    check(
        registry.heartbeat(first,2,reduced,3),
        "Consent withdrawal not recorded"
    );

    check(
        view(registry,1,3).state==fl::State::paused,
        "Withdrawn device not paused"
    );

    check(
        registry.snapshot(3).reserved==fl::Resources{40,2},
        "Consent withdrawal released active reservation"
    );

    check(
        registry.disconnect(first,4),
        "Active disconnect failed"
    );

    check(
        registry.snapshot(4).reserved==fl::Resources{40,2},
        "Disconnect prematurely released reservation"
    );

    check(
        !registry.connect(id(1),normal,4),
        "Reconnect bypassed outstanding reservation"
    );

    check(
        !registry.reserve(
            other,{10,1},fl::Allocation::active,4
        ),
        "Shared domain reused before confirmed cleanup"
    );

    auto forged=*active;
    ++forged.serial;

    check(
        !registry.confirm_stopped(forged),
        "Incorrect cleanup ticket accepted"
    );

    check(
        registry.confirm_stopped(*active),
        "Confirmed disconnected cleanup failed"
    );

    const auto second=connect(registry,1,5);

    check(second.epoch==2,"Reconnect epoch incorrect");

    const auto newer=registry.reserve(
        second,{40,2},fl::Allocation::active,5
    );

    check(newer.has_value(),"New reservation failed");

    check(
        newer->serial>active->serial,
        "Reservation serial reused"
    );

    check(
        !registry.confirm_stopped(*active),
        "Obsolete cleanup affected new reservation"
    );

    check(
        !registry.disconnect(first,6),
        "Obsolete disconnect affected new connection"
    );

    check(
        registry.snapshot(20).reserved==
            fl::Resources{40,2},
        "Lease expiry released unconfirmed execution"
    );

    check(
        view(registry,1,20).state==fl::State::stale,
        "Expired active connection not stale"
    );

    check(
        !registry.connect(id(1),normal,20),
        "Expired active reservation bypassed"
    );

    check(
        registry.confirm_stopped(*newer),
        "Confirmed expired execution cleanup failed"
    );

    check(
        registry.snapshot(20).reserved==fl::Resources{},
        "Residual reservations after cleanup"
    );

    std::cout
        << "Consent withdrawal and stale reservation fencing: PASSED\n";
}

void idle_policy_and_clock_guards() {

    fl::Registry registry(enrollments,5);

    const auto connection=connect(registry,1,10);

    auto offer=normal;
    offer.draining=true;

    check(
        registry.heartbeat(connection,1,offer,11),
        "Drain policy update failed"
    );

    check(
        view(registry,1,11).state==fl::State::draining,
        "Idle draining state incorrect"
    );

    check(
        registry.snapshot(11).schedulable==
            fl::Resources{},
        "Draining device remained schedulable"
    );

    offer.draining=false;
    offer.available={0,0};

    check(
        registry.heartbeat(connection,2,offer,12),
        "Unavailable capacity report rejected"
    );

    check(
        view(registry,1,12).state==fl::State::ineligible,
        "Unavailable device remained eligible"
    );

    check(
        registry.heartbeat(connection,3,normal,13),
        "Resource availability recovery failed"
    );

    check(
        view(registry,1,13).state==fl::State::idle,
        "Healthy device did not return to idle"
    );

    bool rejected=false;

    try {
        (void)registry.snapshot(12);
    } catch (const std::invalid_argument&) {
        rejected=true;
    }

    check(rejected,"Backward monotonic clock accepted");

    check(
        view(registry,1,18).state==fl::State::stale,
        "Configured lease expiry incorrect"
    );

    std::cout
        << "Idle policy, capacity changes and clock guards: PASSED\n";
}

int main() {

    try {

        enrollment_and_heartbeat();
        shared_capacity_and_reservations();
        consent_and_cleanup_fencing();
        idle_policy_and_clock_guards();

        std::cout
            << "FLEET REGISTRY ACCEPTANCE: PASSED\n";

        return 0;

    } catch (const std::exception& error) {

        std::cerr << "FAIL: " << error.what() << '\n';

        return 1;
    }
}
