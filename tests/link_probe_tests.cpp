#include "brainkoala/distributed/link_probe.hpp"

#include <iostream>

namespace lp=brainkoala::distributed::link_probe;
namespace fl=brainkoala::distributed::fleet;
namespace bp=brainkoala::protocol;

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

    check(rejected,"Invalid probe operation accepted");
}

int main() {

    try {

        fl::Connection owner{};

        owner.device[0]=std::byte{1};
        owner.epoch=3;

        bp::ModelDigest model{};

        model[0]=std::byte{2};

        for (
            std::uint64_t sequence=1;
            sequence<=lp::maximum_commands;
            ++sequence
        ) {

            const auto request=lp::encode(
                owner,model,sequence
            );

            const auto reply=lp::encode(
                owner,model,sequence,true
            );

            check(
                lp::is_probe(request) &&
                request!=reply,
                "Invalid probe framing"
            );

            lp::require_request(
                request,owner,model,sequence
            );

            lp::require_acknowledgement(
                reply,owner,model,sequence
            );

            reject([&] {
                lp::require_request(
                    reply,owner,model,sequence
                );
            });
        }

        const auto first=lp::encode(
            owner,model,1
        );

        reject([&] {

            lp::require_request(
                first,owner,model,2
            );
        });

        auto changed=owner;

        ++changed.epoch;

        reject([&] {
            lp::require_request(
                first,changed,model,1
            );
        });

        changed=owner;
        changed.device[0]=std::byte{9};

        reject([&] {
            lp::require_request(
                first,changed,model,1
            );
        });

        auto wrong_model=model;

        wrong_model[0]=std::byte{8};

        reject([&] {
            lp::require_request(
                first,owner,wrong_model,1
            );
        });

        for (const auto offset:
             std::array<std::size_t,5>{0,4,5,72,127}) {

            auto corrupt=first;

            corrupt[offset]=std::byte{255};

            reject([&] {
                lp::require_request(
                    corrupt,owner,model,1
                );
            });
        }

        reject([&] {
            (void)lp::encode(owner,model,0);
        });

        reject([&] {
            (void)lp::encode(
                owner,model,
                lp::maximum_commands+1
            );
        });

        reject([&] {
            (void)lp::block(
                2,lp::payload_bytes
            );
        });

        reject([&] {
            (void)lp::block(2,1);
        });

        check(
            lp::phase(1)==lp::Phase::ping &&
            lp::phase(2)==lp::Phase::upload &&
            lp::phase(3)==lp::Phase::download &&
            lp::phase(4)==lp::Phase::ping,
            "Probe phase ordering incorrect"
        );

        check(
            lp::block(2,0)!=lp::block(3,0) &&
            lp::block(2,0)!=
                lp::block(2,lp::block_bytes),
            "Probe payload is not sequence-bound"
        );

        std::cout
            << "PROBE COMMAND BOUNDS: PASSED\n"
            << "PROBE IDENTITY AND MODEL FENCING: PASSED\n"
            << "PROBE REPLAY AND CANONICAL GUARDS: PASSED\n"
            << "LINK PROBE PROTOCOL ACCEPTANCE: PASSED\n";

        return 0;

    } catch (const std::exception& error) {

        std::cerr << "FAIL: " << error.what() << '\n';

        return 1;
    }
}
