#include "../src/distributed/registration_runtime.hpp"

#include <iostream>

using namespace brainkoala::core;
using namespace brainkoala::protocol;
using namespace brainkoala::transport;
using namespace brainkoala::distributed;
using namespace brainkoala::distributed::runtime;

int main(int argc,char** argv) {

    try {

        require(argc==4,"Expected request, session, model");

        signal_policy();

        const auto binding=identity(
            argv[1],argv[2],argv[3],"2"
        );

        const auto listener=listen_private();
        const auto deadline=Clock::now()+30s;

        std::cout
            << "PORT " << port(listener)
            << std::endl;

        const TlsContext context(
            Role::controller,
            {"ca.pem","controller.pem","controller.key"}
        );

        TlsChannel channel(
            context,
            accept_private(listener,deadline),
            worker_names[0],
            deadline
        );

        const auto offer=registration::decode_offer(
            registration_runtime::read_record(
                channel,deadline
            )
        );

        require(
            offer.enabled &&
            offer.consent_memory==192*registration::mib,
            "Unexpected negative-test worker policy"
        );

        // Deliberately send an authenticated grant
        // exceeding the independently reported policy.

        const auto invalid=registration::make_assignment(
            binding,0,320*registration::mib
        );

        channel.write_wire(
            registration::encode_assignment(invalid),
            deadline
        );

        std::cout
            << "AUTHENTICATED_EXCESSIVE_ASSIGNMENT_SENT"
            << std::endl;

        const MemoryBudget budget(4096);

        try {

            (void)channel.receive(
                chat_limits,budget,deadline
            );

        } catch (const Error& e) {

            require(
                e.reason()==Failure::tls ||
                e.reason()==Failure::io ||
                e.reason()==Failure::peer_closed,
                "Unexpected rejection failure"
            );

            require(
                !channel.is_open(),
                "Rejected connection remained open"
            );

            std::cout
                << "EXCESSIVE_ASSIGNMENT_REJECTED: PASSED"
                << std::endl;

            return 0;
        }

        throw std::runtime_error(
            "Excessive assignment was acknowledged"
        );

    } catch (const std::exception& e) {

        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
