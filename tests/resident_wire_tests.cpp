#include "brainkoala/distributed/resident_wire.hpp"

#include <iostream>

namespace fl=brainkoala::distributed::fleet;
namespace rw=brainkoala::distributed::resident_wire;

void check(bool valid,const char* message) {
    if (!valid) throw std::runtime_error(message);
}

fl::Id id(unsigned value) {
    fl::Id result{};
    result[0]=static_cast<std::byte>(value);
    return result;
}

template<class Function>
void rejects(Function&& action) {

    bool rejected=false;

    try {
        action();
    } catch (const std::invalid_argument&) {
        rejected=true;
    }

    check(rejected,"Invalid wire record accepted");
}

void group_tests() {

    const std::array<fl::Enrollment,3> roster{{
        {id(1),id(10),{1000,3}},
        {id(2),id(10),{1000,3}},
        {id(3),id(10),{1000,3}}
    }};

    fl::Registry registry(roster,10);

    const fl::Offer offer{
        {2000,8},{1000,8},{400,1},true,false
    };

    std::array<fl::Connection,3> connections{};

    for (std::size_t i=0;i<3;++i) {

        const auto c=registry.connect(
            roster[i].device,offer,0
        );

        check(c.has_value(),"Connect failed");

        connections[i]=*c;
    }

    const std::array<fl::Resources,3> excess{{
        {400,1},{400,1},{400,1}
    }};

    check(
        !registry.reserve_group(connections,excess,0),
        "Shared capacity overcommitted"
    );

    check(
        registry.snapshot(0).outstanding_reservations==0,
        "Failed group partially committed"
    );

    const std::array<fl::Resources,3> needs{{
        {300,1},{300,1},{300,1}
    }};

    auto duplicate=connections;
    duplicate[2]=duplicate[1];

    check(
        !registry.reserve_group(duplicate,needs,0),
        "Duplicate group device accepted"
    );

    auto obsolete=connections;
    ++obsolete[1].epoch;

    check(
        !registry.reserve_group(obsolete,needs,0),
        "Invalid group epoch accepted"
    );

    const auto group=registry.reserve_group(
        connections,needs,0
    );

    check(group && group->size()==3,"Group admission failed");

    const auto reserved=registry.snapshot(0);

    check(
        reserved.outstanding_reservations==3 &&
        reserved.reserved==fl::Resources{900,3} &&
        reserved.schedulable==fl::Resources{},
        "Invalid shared group accounting"
    );

    check(
        !registry.reserve_group(connections,needs,0),
        "Second group accepted in occupied domain"
    );

    check(
        registry.disconnect(connections[1],1),
        "Group member disconnect failed"
    );

    check(
        registry.snapshot(1).outstanding_reservations==3,
        "Disconnect released a group reservation"
    );

    for (const auto& reservation:*group) {

        check(
            registry.confirm_stopped(reservation),
            "Group cleanup failed"
        );

        check(
            !registry.confirm_stopped(reservation),
            "Duplicate group cleanup accepted"
        );
    }

    check(
        registry.snapshot(1).reserved==fl::Resources{},
        "Group reservation leaked"
    );
}

void wire_tests() {

    rw::Command load{};

    load.kind=rw::Kind::load;
    load.device=id(1);
    load.epoch=1;
    load.sequence=1;
    load.model[0]=std::byte{1};
    load.argument=0;
    load.extra=320*rw::reg::mib;

    const auto raw=rw::encode(load);

    check(rw::decode(raw)==load,"Load round trip failed");

    auto open=load;

    open.kind=rw::Kind::open;
    open.sequence=2;
    open.request=id(2);
    open.session=id(3);
    open.argument=128;
    open.extra=0;

    check(
        rw::decode(rw::encode(open))==open,
        "Open round trip failed"
    );

    auto execute=open;

    execute.kind=rw::Kind::execute;
    execute.sequence=3;
    execute.serial=1;
    execute.argument=127;
    execute.extra=1;

    check(
        rw::decode(rw::encode(execute))==execute,
        "Execute round trip failed"
    );

    auto invalid=execute;
    invalid.extra=2;

    rejects([&] { (void)rw::encode(invalid); });

    invalid=open;
    invalid.epoch=0;

    rejects([&] { (void)rw::encode(invalid); });

    invalid=load;
    invalid.extra=321*rw::reg::mib;

    rejects([&] { (void)rw::encode(invalid); });

    auto corrupt=raw;
    corrupt[7]=std::byte{1};

    rejects([&] { (void)rw::decode(corrupt); });

    const rw::Reply accepted{false,1,123456};

    const auto response=rw::encode_reply(open,accepted);

    check(
        rw::decode_reply(response,open)==accepted,
        "Reply round trip failed"
    );

    auto replay=open;
    ++replay.sequence;

    rejects([&] {
        (void)rw::decode_reply(response,replay);
    });

    auto old_epoch=open;
    ++old_epoch.epoch;

    rejects([&] {
        (void)rw::decode_reply(response,old_epoch);
    });

    const rw::Reply denied{true,0,123456};

    check(
        rw::decode_reply(
            rw::encode_reply(open,denied),open
        )==denied,
        "Denied reply round trip failed"
    );
}

int main() {

    try {

        group_tests();
        wire_tests();

        std::cout
            << "RESIDENT GROUP AND WIRE ACCEPTANCE: PASSED\n";

        return 0;

    } catch (const std::exception& error) {

        std::cerr << "FAIL: " << error.what() << '\n';

        return 1;
    }
}
