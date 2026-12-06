#include "brainkoala/distributed/resident_replay.hpp"

#include <iostream>

namespace fl=brainkoala::distributed::fleet;
namespace bp=brainkoala::protocol;
namespace bc=brainkoala::core;
namespace rw=brainkoala::distributed::resident_wire;
namespace replay=brainkoala::distributed::resident_replay;

void check(bool valid,const char* message) {
    if (!valid) throw std::runtime_error(message);
}

fl::Id id(unsigned value) {

    fl::Id result{};
    result[0]=static_cast<std::byte>(value);

    return result;
}

void promotion_tests() {

    const std::array<fl::Enrollment,2> roster{{
        {id(1),id(10),{1000,2}},
        {id(2),id(10),{1000,2}}
    }};

    fl::Registry registry(roster,10);

    const fl::Offer offer{
        {2000,4},{1000,4},{500,1},true,false
    };

    const auto a=registry.connect(id(1),offer,0);
    const auto b=registry.connect(id(2),offer,0);

    check(a && b,"Enrollment failed");

    const std::array<fl::Connection,2> connections{
        *a,*b
    };

    const std::array<fl::Resources,2> needs{{
        {400,1},{400,1}
    }};

    const std::array<fl::Allocation,2> roles{
        fl::Allocation::active,
        fl::Allocation::standby
    };

    check(
        !registry.reserve_group(
            connections,needs,0,
            std::span(roles).first(1)
        ),
        "Invalid role count accepted"
    );

    auto invalid=roles;

    invalid[1]=static_cast<fl::Allocation>(99);

    check(
        !registry.reserve_group(
            connections,needs,0,invalid
        ),
        "Invalid allocation role accepted"
    );

    check(
        registry.snapshot(0).outstanding_reservations==0,
        "Rejected group partially committed"
    );

    const auto group=registry.reserve_group(
        connections,needs,0,roles
    );

    check(group && group->size()==2,"Group admission failed");

    check(
        !registry.promote_standby((*group)[0],0),
        "Active allocation promoted as standby"
    );

    auto paused=offer;
    paused.enabled=false;

    check(
        registry.heartbeat(*b,1,paused,1),
        "Standby pause failed"
    );

    check(
        !registry.promote_standby((*group)[1],1),
        "Paused standby promoted"
    );

    check(
        registry.heartbeat(*b,2,offer,2),
        "Standby consent restore failed"
    );

    const auto before=registry.snapshot(2);

    const auto promoted=registry.promote_standby(
        (*group)[1],2
    );

    check(
        promoted &&
        promoted->allocation==fl::Allocation::active &&
        promoted->serial!=(*group)[1].serial &&
        promoted->resources==(*group)[1].resources,
        "Invalid standby promotion"
    );

    check(
        registry.snapshot(2).reserved==before.reserved,
        "Promotion changed reserved capacity"
    );

    check(
        !registry.promote_standby((*group)[1],2) &&
        !registry.confirm_stopped((*group)[1]),
        "Old standby ticket remained authoritative"
    );

    check(
        registry.confirm_stopped((*group)[0]) &&
        registry.confirm_stopped(*promoted),
        "Promoted reservation cleanup failed"
    );

    check(
        registry.snapshot(2).reserved==fl::Resources{},
        "Promotion leaked reservations"
    );
}

void replay_tests() {

    const bc::MemoryBudget budget(8*1024*1024);

    bp::Binding identity{};

    identity.request=id(1);
    identity.session=id(2);
    identity.model[0]=std::byte{1};
    identity.epoch=1;
    identity.sequence=1;

    replay::History history(identity,0);

    bp::ModelDigest fingerprint{};

    fingerprint[0]=std::byte{2};

    const std::array<std::uint32_t,2> tokens{1,42};

    auto input=bp::Frame::make_tokens(
        identity,0,tokens,rw::limits,budget
    );

    history.append(std::move(input),fingerprint);

    check(
        history.size()==1 && history.position()==2,
        "History append failed"
    );

    auto new_binding=identity;

    new_binding.epoch=2;
    new_binding.sequence=7;

    {
        const auto rebound=replay::rebind_input(
            *history.at(0).input,new_binding,budget
        );

        check(
            rebound->header().binding==new_binding,
            "Replacement transport binding failed"
        );

        std::array<std::uint32_t,2> copied{};

        rebound->copy_tokens(copied);

        check(copied==tokens,"Replayed tokens changed");
    }

    bool rejected=false;

    try {

        auto other=new_binding;
        other.session=id(3);

        (void)replay::rebind_input(
            *history.at(0).input,other,budget
        );

    } catch (const std::invalid_argument&) {
        rejected=true;
    }

    check(rejected,"Cross-session replay accepted");

    rejected=false;

    try {

        history.append(
            bp::Frame::make_tokens(
                identity,0,tokens,rw::limits,budget
            ),
            fingerprint
        );

    } catch (const std::invalid_argument&) {
        rejected=true;
    }

    check(
        rejected &&
        history.size()==1 &&
        history.position()==2,
        "Duplicate history entry accepted"
    );

    history.verify(0,fingerprint);

    rejected=false;

    try {

        auto wrong=fingerprint;
        wrong[0]=std::byte{3};

        history.verify(0,wrong);

    } catch (const std::runtime_error&) {
        rejected=true;
    }

    check(rejected,"Incorrect replay digest accepted");

    history.clear();

    check(
        history.position()==0 &&
        budget.snapshot().used_bytes==0,
        "Replay journal leaked payload memory"
    );
}

int main() {

    try {

        promotion_tests();
        replay_tests();

        std::cout
            << "STANDBY AND REPLAY PORTABLE ACCEPTANCE: PASSED\n";

        return 0;

    } catch (const std::exception& error) {

        std::cerr << "FAIL: " << error.what() << '\n';

        return 1;
    }
}
