#include "brainkoala/distributed/calibration_wire.hpp"

#include <iostream>

namespace cw=brainkoala::distributed::calibration_wire;
namespace rw=brainkoala::distributed::resident_wire;
namespace fl=brainkoala::distributed::fleet;

void check(bool valid,const char* message) {
    if (!valid) throw std::runtime_error(message);
}

template<class Action>
void reject(Action&& action) {

    bool rejected=false;

    try {
        action();
    } catch (const std::invalid_argument&) {
        rejected=true;
    }

    check(rejected,"Invalid calibration accepted");
}

int main() {

    try {

        cw::Command command{};

        command.owner.device[0]=std::byte{1};
        command.owner.epoch=3;
        command.model[0]=std::byte{2};

        command.sequence=1;
        command.stage=0;
        command.reservation=10;

        const auto first=cw::encode(command);

        check(
            cw::is_record(first) &&
            cw::decode(first)==command,
            "Calibration round trip failed"
        );

        for (const auto offset:
             std::array<std::size_t,6>{0,4,5,6,112,127}) {

            auto corrupt=first;

            corrupt[offset]=std::byte{255};

            reject([&] {
                (void)cw::decode(corrupt);
            });
        }

        auto changed=command;

        changed.stage=3;

        reject([&] {
            (void)cw::encode(changed);
        });

        changed=command;
        changed.owner.epoch=0;

        reject([&] {
            (void)cw::encode(changed);
        });

        changed=command;
        changed.reservation=0;

        reject([&] {
            (void)cw::encode(changed);
        });

        changed=command;
        changed.sequence=25;

        reject([&] {
            (void)cw::encode(changed);
        });

        cw::State state;

        for (std::uint64_t stage=0;stage<3;++stage) {

            for (std::uint64_t phase=1;phase<=8;++phase) {

                command.stage=stage;
                command.reservation=10+stage;
                command.sequence=stage*8+phase;

                const auto raw=cw::encode(command);

                check(
                    cw::decode(raw)==command,
                    "Canonical calibration command mismatch"
                );

                state.require(command);

                const auto resident=
                    cw::resident_command(command);

                check(
                    resident.sequence==phase,
                    "Separate resident sequence mismatch"
                );

                cw::Reply reply{};

                if (phase==1) {

                    reply.result=100;
                    reply.used=100;

                    check(
                        resident.kind==rw::Kind::load &&
                        resident.argument==stage,
                        "Calibration load mapping failed"
                    );

                } else if (phase==2) {

                    reply.result=1;
                    reply.used=120;

                    check(
                        resident.kind==rw::Kind::open,
                        "Calibration open mapping failed"
                    );

                } else if (phase<=6) {

                    reply.result=phase-2;
                    reply.used=120;
                    reply.local_forward_us=1000;

                    check(
                        resident.kind==rw::Kind::execute &&
                        resident.argument==phase-3 &&
                        resident.extra==1,
                        "Calibration execution mapping failed"
                    );

                    auto invalid=reply;

                    invalid.local_forward_us=0;

                    reject([&] {
                        (void)cw::encode_reply(
                            command,invalid
                        );
                    });

                } else if (phase==7) {

                    reply.used=100;

                    check(
                        resident.kind==rw::Kind::close,
                        "Calibration close mapping failed"
                    );

                } else {

                    check(
                        resident.kind==rw::Kind::unload,
                        "Calibration unload mapping failed"
                    );

                    auto invalid=reply;
                    invalid.used=1;

                    reject([&] {
                        (void)cw::encode_reply(
                            command,invalid
                        );
                    });
                }

                const auto acknowledgement=
                    cw::encode_reply(command,reply);

                check(
                    cw::decode_reply(
                        acknowledgement,command
                    )==reply,
                    "Calibration acknowledgement mismatch"
                );

                changed=command;
                ++changed.owner.epoch;

                reject([&] {
                    (void)cw::decode_reply(
                        acknowledgement,changed
                    );
                });

                changed=command;
                ++changed.reservation;

                reject([&] {
                    (void)cw::decode_reply(
                        acknowledgement,changed
                    );
                });

                changed=command;
                changed.model[0]=std::byte{9};

                reject([&] {
                    (void)cw::decode_reply(
                        acknowledgement,changed
                    );
                });

                if (phase>1) {

                    changed=command;
                    changed.stage=(stage+1)%3;

                    reject([&] {
                        state.require(changed);
                    });
                }

                state.commit(command);

                reject([&] {
                    state.require(command);
                });

                check(
                    state.active()==(phase<8),
                    "Calibration round lifecycle mismatch"
                );
            }
        }

        cw::State duplicate;

        command.stage=1;
        command.reservation=20;

        for (std::uint64_t n=1;n<=8;++n) {

            command.sequence=n;
            duplicate.commit(command);
        }

        command.sequence=9;
        command.reservation=21;

        reject([&] {
            duplicate.require(command);
        });

        command.stage=2;
        command.reservation=20;

        reject([&] {
            duplicate.require(command);
        });

        std::cout
            << "CALIBRATION CANONICAL RECORDS: PASSED\n"
            << "CALIBRATION IDENTITY AND MODEL FENCING: PASSED\n"
            << "CALIBRATION RESERVATION AND REPLAY GUARDS: PASSED\n"
            << "CALIBRATION BOUNDED LIFECYCLE: PASSED\n"
            << "CALIBRATION CLEANUP GUARDS: PASSED\n"
            << "CALIBRATION WIRE ACCEPTANCE: PASSED\n";

        return 0;

    } catch (const std::exception& error) {

        std::cerr << "FAIL: " << error.what() << '\n';

        return 1;
    }
}
