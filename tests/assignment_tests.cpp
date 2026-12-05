#include "brainkoala/distributed/assignment.hpp"

#include <array>
#include <iostream>
#include <utility>

using namespace brainkoala::distributed;
using namespace brainkoala::protocol;
using namespace brainkoala::core;
using namespace std::chrono_literals;

template<class Action>
void rejects(Action action) {

    try {
        action();
    } catch (const std::invalid_argument&) {
        return;
    }

    throw std::runtime_error("Expected rejection missing");
}

int main() {

    try {

        const MemoryBudget memory(65536);

        Binding binding;
        binding.request[0]=Byte{1};
        binding.session[0]=Byte{2};
        binding.model[0]=Byte{3};
        binding.epoch=2;

        const Limits limits{3,5,8,8,1024};

        const Assignment assignment{
            0,3,0,10,30,
            limits,binding,
            1024,1,10s
        };

        const Consent consent{true,2048,8,1};

        const auto now=LeaseClock::now();

        rejects([&] {

            auto denied=consent;
            denied.enabled=false;

            WorkerState state(assignment,denied,now);
            (void)state;
        });

        rejects([&] {

            auto insufficient=consent;
            insufficient.max_memory_bytes=512;

            WorkerState state(
                assignment,insufficient,now
            );

            (void)state;
        });

        rejects([&] {

            auto invalid=assignment;
            invalid.first_layer=1;

            WorkerState state(invalid,consent,now);
            (void)state;
        });

        WorkerState state(assignment,consent,now);

        state.mark_ready(now);

        auto incoming=binding;
        incoming.sequence=1;

        const std::array<std::uint32_t,2> ids{1,2};

        auto stale=incoming;
        stale.epoch=1;

        auto stale_frame=Frame::make_tokens(
            stale,0,ids,limits,memory
        );

        rejects([&] {
            (void)state.begin(*stale_frame,now);
        });

        auto wrong_session=incoming;
        wrong_session.session[1]=Byte{1};

        auto wrong_frame=Frame::make_tokens(
            wrong_session,0,ids,limits,memory
        );

        rejects([&] {
            (void)state.begin(*wrong_frame,now);
        });

        auto wrong_position=Frame::make_tokens(
            incoming,1,ids,limits,memory
        );

        rejects([&] {
            (void)state.begin(*wrong_position,now);
        });

        auto frame=Frame::make_tokens(
            incoming,0,ids,limits,memory
        );

        const auto first=state.begin(*frame,now);

        require(
            first.position==0 &&
            first.rows==2 &&
            first.response.sequence==2 &&
            state.position()==0,
            "Invalid pending execution state"
        );

        rejects([&] {
            (void)state.begin(*frame,now);
        });

        state.complete(now);

        require(
            state.position()==2 &&
            state.phase()==Phase::ready,
            "Invalid worker state advancement"
        );

        rejects([&] {
            (void)state.begin(*frame,now);
        });

        incoming.sequence=5;

        auto next=Frame::make_tokens(
            incoming,2,ids,limits,memory
        );

        rejects([&] {
            (void)state.begin(*next,now+10s);
        });

        auto cancel=Frame::make_control(
            Kind::cancel,incoming,limits,memory
        );

        const auto ending=state.begin(*cancel,now);

        require(
            ending.response.sequence==6 &&
            ending.rows==0,
            "Invalid cancellation response"
        );

        state.complete(now);

        require(
            state.phase()==Phase::closed &&
            state.position()==2,
            "Invalid cancellation transition"
        );

        rejects([&] {
            (void)state.begin(*next,now);
        });

        std::cout
            << "Consent, assignment, lease, binding, "
            << "sequence, position and closure: PASSED\n";

        return 0;

    } catch (const std::exception& e) {

        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
