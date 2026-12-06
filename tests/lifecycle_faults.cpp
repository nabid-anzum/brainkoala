#include "../src/distributed/lifecycle_runtime.hpp"

#include <filesystem>
#include <iostream>
#include <thread>

using namespace brainkoala::core;
using namespace brainkoala::protocol;
using namespace brainkoala::transport;
using namespace brainkoala::distributed;
using namespace brainkoala::distributed::runtime;

namespace lc=brainkoala::distributed::lifecycle;
namespace lr=brainkoala::distributed::lifecycle_runtime;
namespace rr=brainkoala::distributed::registration_runtime;
namespace reg=brainkoala::distributed::registration;

template<class Action>
void expect_disconnect(
    TlsChannel& channel,
    Action action
) {
    try {

        action();

    } catch (const Error& e) {

        require(
            e.reason()==Failure::tls ||
            e.reason()==Failure::io ||
            e.reason()==Failure::peer_closed,
            "Unexpected fault-test transport outcome"
        );

        require(
            !channel.is_open(),
            "Failed connection remained open"
        );

        return;
    }

    throw std::runtime_error(
        "Fault unexpectedly received a successful response"
    );
}

void await_barrier(
    const char* path,
    Deadline deadline
) {
    while (Clock::now()<deadline) {

        if (std::filesystem::exists(path)) return;

        std::this_thread::sleep_for(20ms);
    }

    throw std::runtime_error(
        "Local test-policy barrier timed out"
    );
}

int main(int argc,char** argv) {

    try {

        require(
            argc==6,
            "Expected mode, request, session, model, barrier"
        );

        signal_policy();

        const std::string mode(argv[1]);

        require(
            mode=="extend" ||
            mode=="stale" ||
            mode=="replay" ||
            mode=="withdraw" ||
            mode=="reduce" ||
            mode=="expire" ||
            mode=="controller_disconnect" ||
            mode=="worker_disconnect",
            "Invalid lifecycle fault mode"
        );

        const auto binding=identity(
            argv[2],argv[3],argv[4],"2"
        );

        const auto hard=Clock::now()+60s;
        const auto listener=listen_private();

        std::cout
            << "PORT " << port(listener)
            << std::endl;

        const TlsContext context(
            Role::controller,
            {"ca.pem","controller.pem","controller.key"}
        );

        TlsChannel channel(
            context,
            accept_private(listener,operation(hard)),
            worker_names[0],
            operation(hard)
        );

        const auto offer=reg::decode_offer(
            rr::read_record(channel,operation(hard))
        );

        require(
            offer.enabled &&
            offer.consent_memory==320*reg::mib,
            "Unexpected lifecycle test policy"
        );

        const auto assignment=reg::make_assignment(
            binding,0,320*reg::mib,128,
            mode=="extend" ? 6U : 15U
        );

        const auto original_expiry=
            Clock::now()+assignment.lease;

        channel.write_wire(
            reg::encode_assignment(assignment),
            operation(original_expiry)
        );

        const MemoryBudget budget(16*reg::mib);

        {
            auto ready=channel.receive(
                chat_limits,budget,
                operation(original_expiry),
                Expected{Kind::acknowledgement,binding}
            );

            require(
                ready->header().payload_bytes==0,
                "Invalid readiness acknowledgement"
            );
        }

        const lc::Pulse first{
            sequence(binding,1),0,0,15
        };

        auto renewal=lr::renew_peer(
            channel,first,320*reg::mib,
            original_expiry,hard
        );

        auto send_token=[
            &
        ](
            std::uint64_t sequence_number,
            std::uint32_t position,
            Deadline deadline
        ) {
            const std::array<std::uint32_t,1> ids{42};

            auto frame=Frame::make_tokens(
                sequence(binding,sequence_number),
                position,ids,chat_limits,budget
            );

            channel.send(*frame,operation(deadline));

            auto response=channel.receive(
                chat_limits,budget,operation(deadline),
                Expected{
                    Kind::activation,
                    sequence(binding,sequence_number+1)
                }
            );

            require(
                response->layout().position==position &&
                response->layout().rows==1 &&
                response->layout().width==576,
                "Unexpected real worker activation"
            );
        };

        if (mode=="extend") {

            std::this_thread::sleep_until(
                original_expiry+1s
            );

            require(
                Clock::now()>original_expiry &&
                Clock::now()<renewal.expires,
                "Extension test outside expected window"
            );
        }

        send_token(1,0,renewal.expires);

        std::cout
            << "FIRST_REAL_BATCH: PASSED"
            << std::endl;

        const lc::Pulse second{
            sequence(binding,5),0,1,
            mode=="expire" ? 2U : 15U
        };

        if (mode=="extend") {

            renewal=lr::renew_peer(
                channel,second,320*reg::mib,
                renewal.expires,hard
            );

            auto cancel=Frame::make_control(
                Kind::cancel,second.binding,
                chat_limits,budget
            );

            channel.send(
                *cancel,operation(renewal.expires)
            );

            auto ack=channel.receive(
                chat_limits,budget,
                operation(renewal.expires),
                Expected{
                    Kind::acknowledgement,
                    sequence(binding,6)
                }
            );

            require(
                ack->header().payload_bytes==0,
                "Invalid close acknowledgement"
            );

            channel.shutdown(
                operation(renewal.expires)
            );

            std::cout
                << "EXECUTION_AFTER_ORIGINAL_EXPIRY: PASSED"
                << std::endl;

        } else if (mode=="stale" || mode=="replay") {

            auto rejected=mode=="replay" ? first : second;

            if (mode=="stale") {
                rejected.binding.epoch--;
            }

            expect_disconnect(channel,[&] {

                channel.write_wire(
                    lc::encode_pulse(rejected),
                    operation(renewal.expires)
                );

                (void)rr::read_record(
                    channel,operation(renewal.expires)
                );
            });

        } else if (
            mode=="withdraw" || mode=="reduce"
        ) {

            renewal=lr::renew_peer(
                channel,second,320*reg::mib,
                renewal.expires,hard
            );

            // The shell test harness acts as the local
            // contributor. The controller does not edit
            // or provision the worker's policy.

            std::cout
                << "FAULT_READY"
                << std::endl;

            await_barrier(
                argv[5],renewal.expires
            );

            // This data arrives AFTER an acknowledged
            // renewal but AFTER local consent changed.

            expect_disconnect(channel,[&] {
                send_token(5,1,renewal.expires);
            });

        } else if (mode=="expire") {

            renewal=lr::renew_peer(
                channel,second,320*reg::mib,
                renewal.expires,hard
            );

            std::this_thread::sleep_until(
                renewal.expires+500ms
            );

            expect_disconnect(channel,[&] {

                // Observe closure only. No inference
                // or renewal is sent after expiry.

                (void)rr::read_record(
                    channel,Clock::now()+5s
                );
            });

        } else if (mode=="controller_disconnect") {

            channel.close();

        } else if (mode=="worker_disconnect") {

            std::cout
                << "FAULT_READY"
                << std::endl;

            await_barrier(
                argv[5],renewal.expires
            );

            expect_disconnect(channel,[&] {

                (void)lr::renew_peer(
                    channel,second,320*reg::mib,
                    renewal.expires,hard
                );
            });
        }

        std::cout
            << "LIFECYCLE_SCENARIO " << mode
            << ": PASSED" << std::endl;

        return 0;

    } catch (const std::exception& e) {

        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
