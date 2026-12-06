#include "brainkoala/distributed/bound_resident_wire.hpp"

#include <cstdlib>
#include <iostream>
#include <stdexcept>

namespace bw=brainkoala::distributed::bound_resident_wire;
namespace rw=bw::rw;
namespace fl=bw::fl;
namespace reg=bw::reg;

namespace {

void check(bool valid,const char* message) {
    if (!valid) throw std::runtime_error(message);
}

template<class Fn>
void rejects(Fn&& action) {

    bool rejected=false;

    try {
        action();
    } catch (const std::invalid_argument&) {
        rejected=true;
    }

    check(rejected,"Invalid bound operation accepted");
}

bw::Envelope initial() {

    bw::Envelope value{};

    value.identity.request[0]=std::byte{1};
    value.identity.session[0]=std::byte{2};
    value.identity.model[0]=std::byte{3};

    value.reservation.owner.device[0]=std::byte{4};
    value.reservation.owner.epoch=2;
    value.reservation.serial=17;
    value.reservation.resources={
        reg::stage_memory[0],1
    };

    value.incarnation=3;
    value.stage=0;

    value.command.device=value.reservation.owner.device;
    value.command.epoch=2;
    value.command.sequence=1;
    value.command.model=value.identity.model;
    value.command.argument=0;
    value.command.extra=reg::stage_memory[0];

    return value;
}

bw::Envelope command(
    const bw::Envelope& base,
    rw::Kind kind,
    std::uint64_t sequence,
    std::uint64_t argument=0,
    std::uint64_t extra=0,
    std::uint64_t serial=0
) {

    auto result=base;

    auto& c=result.command;

    c.kind=kind;
    c.sequence=sequence;
    c.argument=argument;
    c.extra=extra;
    c.serial=serial;

    if (
        kind!=rw::Kind::load &&
        kind!=rw::Kind::unload
    ) {

        c.request=base.identity.request;
        c.session=base.identity.session;

    } else {

        c.request={};
        c.session={};
    }

    return result;
}

void codec() {

    const auto load=initial();

    const auto packet=bw::encode(load);

    check(
        packet.prefix.size()==128 &&
        packet.resident.size()==128 &&
        bw::is_prefix(packet.prefix) &&
        rw::is_command(packet.resident) &&
        bw::decode(packet)==load,
        "Canonical bound packet failed"
    );

    for (const std::size_t offset:
        {0U,4U,5U,6U,7U,28U,31U,112U,127U}
    ) {

        auto invalid=packet;
        invalid.prefix[offset]^=std::byte{0x80};

        rejects([&] {
            (void)bw::decode(invalid);
        });
    }

    auto invalid=load;

    invalid.incarnation=0;

    rejects([&] { (void)bw::encode(invalid); });

    invalid=load;
    invalid.reservation.serial=0;

    rejects([&] { (void)bw::encode(invalid); });

    invalid=load;
    invalid.reservation.allocation=fl::Allocation::standby;

    rejects([&] { (void)bw::encode(invalid); });

    invalid=load;
    ++invalid.reservation.resources.memory_bytes;

    rejects([&] { (void)bw::encode(invalid); });

    invalid=load;
    invalid.stage=1;

    rejects([&] { (void)bw::encode(invalid); });

    invalid=load;
    ++invalid.command.epoch;

    rejects([&] { (void)bw::encode(invalid); });

    const rw::Reply reply{false,100,100};

    const auto encoded=bw::encode_reply(load,reply);

    check(
        bw::decode_reply(encoded,load)==reply,
        "Bound reply round trip failed"
    );

    invalid=load;
    ++invalid.reservation.serial;

    rejects([&] {
        (void)bw::decode_reply(encoded,invalid);
    });

    invalid=load;
    ++invalid.incarnation;

    rejects([&] {
        (void)bw::decode_reply(encoded,invalid);
    });

    rejects([&] {
        (void)bw::decode(encoded);
    });

    rejects([&] {
        (void)bw::encode_reply(
            load,{
                false,1,
                load.reservation.resources.memory_bytes+1
            }
        );
    });

    std::cout<<"CANONICAL BKB1 ENVELOPE: PASSED\n";
    std::cout<<"BOUND REPLY OWNERSHIP CHECKS: PASSED\n";
}

void lifecycle() {

    const auto load=initial();

    bw::Guard guard(
        load.reservation.owner,
        load.incarnation,
        load.identity.model
    );

    auto invalid=load;
    ++invalid.incarnation;

    rejects([&] { guard.verify(invalid); });

    invalid=load;
    ++invalid.command.sequence;

    rejects([&] { guard.verify(invalid); });

    const auto open=command(
        load,rw::Kind::open,2,128
    );

    rejects([&] { guard.verify(open); });

    guard.complete(load,{false,100,100});

    rejects([&] { guard.verify(load); });

    invalid=open;
    ++invalid.reservation.serial;

    rejects([&] { guard.verify(invalid); });

    invalid=open;
    invalid.identity.session[0]=std::byte{9};
    invalid.command.session=invalid.identity.session;

    rejects([&] { guard.verify(invalid); });

    guard.complete(open,{false,41,200});

    const auto execute=command(
        load,rw::Kind::execute,3,0,3,41
    );

    invalid=execute;
    ++invalid.command.serial;

    rejects([&] { guard.verify(invalid); });

    invalid=execute;
    ++invalid.command.argument;

    rejects([&] { guard.verify(invalid); });

    guard.complete(execute,{false,3,200});

    check(
        guard.position()==3,
        "Bound position not advanced"
    );

    rejects([&] { guard.verify(execute); });

    const auto close=command(
        load,rw::Kind::close,4,0,0,41
    );

    const auto early_unload=command(
        load,rw::Kind::unload,4
    );

    rejects([&] { guard.verify(early_unload); });

    guard.complete(close,{false,0,100});

    const auto unload=command(
        load,rw::Kind::unload,5
    );

    guard.complete(unload,{false,0,0});

    rejects([&] { guard.verify(unload); });

    bw::Guard failed(
        load.reservation.owner,
        load.incarnation,
        load.identity.model
    );

    rejects([&] {
        failed.complete(load,{true,0,0});
    });

    check(
        failed.failed(),
        "Denied reply did not fence connection"
    );

    rejects([&] { failed.verify(load); });

    bw::Guard ambiguous(
        load.reservation.owner,
        load.incarnation,
        load.identity.model
    );

    ambiguous.fail();

    rejects([&] { ambiguous.verify(load); });

    std::cout<<"BOUND COMMAND LIFECYCLE: PASSED\n";
    std::cout<<"BOUND SEQUENCE AND POSITION FENCING: PASSED\n";
    std::cout<<"AMBIGUOUS COMMAND FAIL-CLOSED: PASSED\n";
}

} // namespace

int main() {

    try {

        codec();
        lifecycle();

        return EXIT_SUCCESS;

    } catch (const std::exception& error) {

        std::cerr<<error.what()<<'\n';
        return EXIT_FAILURE;
    }
}
