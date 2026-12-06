#include "brainkoala/distributed/lifecycle.hpp"

#include <chrono>
#include <iostream>

using namespace brainkoala::distributed;
using namespace brainkoala::distributed::lifecycle;
using namespace std::chrono_literals;

template<class Action>
void rejects(Action action) {

    try {
        action();
    } catch (const std::invalid_argument&) {
        return;
    }

    throw std::runtime_error(
        "Expected lifecycle rejection missing"
    );
}

int main() {

    try {

        Binding binding{};
        binding.request[0]=Byte{1};
        binding.session[0]=Byte{2};
        binding.model[0]=Byte{3};
        binding.epoch=2;

        const auto assignment=reg::make_assignment(
            binding,0,320*reg::mib,128,6
        );

        const LeaseTime now{};

        WorkerState state(
            assignment,
            Consent{true,320*reg::mib,128,1},
            now
        );

        state.mark_ready(now+1s);

        auto next=binding;
        next.sequence=1;

        const Pulse pulse{next,0,0,15};

        const auto record=encode_pulse(pulse);

        require(
            decode_pulse(record)==pulse,
            "Pulse round trip mismatch"
        );

        const auto ack=encode_ack(pulse,250*reg::mib);

        require(
            validate_ack(ack,pulse)==250*reg::mib,
            "Acknowledgement mismatch"
        );

        auto malformed=record;
        malformed[127]=Byte{1};

        rejects([&] {
            (void)decode_pulse(malformed);
        });

        auto wrong=pulse;
        wrong.binding.epoch=1;

        rejects([&] {
            (void)validate_ack(ack,wrong);
        });

        wrong=pulse;
        wrong.seconds=16;

        rejects([&] {
            (void)encode_pulse(wrong);
        });

        state.renew(next,0,15s,now+2s);

        require(
            state.expires()==now+17s,
            "Lease extension failed"
        );

        rejects([&] {
            state.renew(next,0,15s,now+3s);
        });

        const brainkoala::core::MemoryBudget budget(4096);

        const std::array<std::uint32_t,1> ids{42};

        const auto frame=Frame::make_tokens(
            next,0,ids,assignment.limits,budget
        );

        // The original assignment would have expired
        // at six seconds. The renewed assignment can
        // execute at eight seconds.

        (void)state.begin(*frame,now+8s);
        state.complete(now+8s);

        require(
            state.position()==1,
            "Renewed execution failed"
        );

        rejects([&] {
            state.renew(next,0,15s,now+9s);
        });

        next.sequence=5;

        auto stale=next;
        stale.epoch=1;

        rejects([&] {
            state.renew(stale,1,15s,now+9s);
        });

        rejects([&] {
            state.renew(next,0,15s,now+9s);
        });

        rejects([&] {
            state.renew(next,1,16s,now+9s);
        });

        rejects([&] {
            state.renew(next,1,15s,now+17s);
        });

        reg::Offer offer{
            16*1024*reg::mib,
            70*reg::mib,
            320*reg::mib,
            8,1,128,true
        };

        validate_capacity(
            offer,320*reg::mib,250*reg::mib,128,1
        );

        auto unavailable=offer;
        unavailable.available_memory--;

        rejects([&] {
            validate_capacity(
                unavailable,320*reg::mib,
                250*reg::mib,128,1
            );
        });

        auto withdrawn=offer;
        withdrawn.enabled=false;

        rejects([&] {
            validate_capacity(
                withdrawn,320*reg::mib,
                250*reg::mib,128,1
            );
        });

        auto reduced=offer;
        reduced.consent_memory=256*reg::mib;

        rejects([&] {
            validate_capacity(
                reduced,320*reg::mib,
                250*reg::mib,128,1
            );
        });

        std::cout
            << "Lifecycle protocol, renewal, expiry, "
            << "replay and current consent: PASSED\n";

        return 0;

    } catch (const std::exception& e) {

        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
