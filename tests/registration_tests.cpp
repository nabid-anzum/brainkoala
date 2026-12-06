#include "brainkoala/distributed/registration.hpp"

#include <iostream>

using namespace brainkoala::distributed;
using namespace brainkoala::distributed::registration;

template<class Action>
void rejects(Action action) {

    try {
        action();
    } catch (const std::invalid_argument&) {
        return;
    }

    throw std::runtime_error(
        "Expected registration rejection missing"
    );
}

int main() {

    try {

        Offer small{
            16*1024*mib,
            4*1024*mib,
            192*mib,8,1,128,true
        };

        auto large=small;
        large.consent_memory=320*mib;

        require(
            decode_offer(encode_offer(small))==small,
            "Offer round trip failed"
        );

        auto invalid=encode_offer(small);
        invalid[127]=Byte{1};

        rejects([&]{
            (void)decode_offer(invalid);
        });

        invalid=encode_offer(small);
        invalid[0]=Byte{0};

        rejects([&]{
            (void)decode_offer(invalid);
        });

        auto impossible=small;
        impossible.available_memory=
            impossible.physical_memory+1;

        rejects([&]{
            (void)encode_offer(impossible);
        });

        auto limited=large;
        limited.available_memory=128*mib;

        require(
            eligible_memory(limited)==128*mib,
            "Available memory ceiling ignored"
        );

        const auto plan=choose_plan(
            {small,large,large}
        );

        require(
            plan && *plan==Plan{1,0,2},
            "Capability-aware placement failed"
        );

        require(
            !choose_plan({small,small,small}),
            "Impossible placement accepted"
        );

        auto disabled=large;
        disabled.enabled=false;

        require(
            eligible_memory(disabled)==0 &&
            !choose_plan({small,disabled,large}),
            "Disabled worker scheduled"
        );

        Binding binding{};
        binding.request[0]=Byte{1};
        binding.session[0]=Byte{2};
        binding.model[0]=Byte{3};
        binding.epoch=2;

        const auto assignment=make_assignment(
            binding,1,192*mib
        );

        const auto encoded=encode_assignment(assignment);
        const auto decoded=decode_assignment(encoded);

        require(
            encode_assignment(decoded)==encoded &&
            decoded.binding==binding,
            "Assignment round trip failed"
        );

        const auto consent=authorize(
            decoded,small,binding.model
        );

        require(
            consent.max_memory_bytes==192*mib,
            "Independent consent ceiling mismatch"
        );

        const auto excessive=make_assignment(
            binding,0,320*mib
        );

        rejects([&]{
            (void)authorize(
                excessive,small,binding.model
            );
        });

        rejects([&]{
            (void)authorize(
                assignment,disabled,binding.model
            );
        });

        auto wrong_model=binding.model;
        wrong_model[1]=Byte{9};

        rejects([&]{
            (void)authorize(
                assignment,small,wrong_model
            );
        });

        auto bad_assignment=encoded;
        bad_assignment[115]=Byte{99};

        rejects([&]{
            (void)decode_assignment(bad_assignment);
        });

        rejects([&]{
            (void)make_assignment(
                binding,0,320*mib,128,121
            );
        });

        std::cout
            << "Registration encoding, resource limits, "
            << "placement and authorization: PASSED\n";

        return 0;

    } catch (const std::exception& e) {

        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
