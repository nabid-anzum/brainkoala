#include "private_runtime.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <string_view>

using namespace brainkoala::core;
using namespace brainkoala::protocol;
using namespace brainkoala::transport;
using namespace brainkoala::distributed;
using namespace brainkoala::distributed::runtime;

int main(int argc,char** argv) {

    try {

        static_assert(
            std::endian::native==std::endian::little
        );

        require(
            argc==6,
            "Expected mode, request, session, model, epoch"
        );

        const std::string_view mode(argv[1]);

        require(
            mode=="normal" || mode=="stale",
            "Invalid controller mode"
        );

        signal_policy();

        const auto binding=identity(
            argv[2],argv[3],argv[4],argv[5]
        );

        require(
            binding.epoch>=2,
            "Test requires a positive obsolete epoch"
        );

        const auto lease=Clock::now()+90s;

        const MemoryBudget budget(16U*1024U*1024U);

        const TlsContext context(
            Role::controller,
            {"ca.pem","controller.pem","controller.key"}
        );

        std::array<std::unique_ptr<TlsChannel>,3> workers;

        {
            std::array<Socket,3> listeners{
                listen_private(),
                listen_private(),
                listen_private()
            };

            std::cout
                << "CONTROLLER pid=" << ::getpid()
                << std::endl;

            std::cout
                << "PORTS "
                << port(listeners[0]) << ' '
                << port(listeners[1]) << ' '
                << port(listeners[2])
                << std::endl;

            for (std::size_t i=0;i<workers.size();++i) {

                workers[i]=std::make_unique<TlsChannel>(
                    context,
                    accept_private(
                        listeners[i],operation(lease)
                    ),
                    worker_names[i],
                    operation(lease)
                );

                auto ready=workers[i]->receive(
                    limits,budget,operation(lease),
                    Expected{
                        Kind::acknowledgement,binding
                    }
                );

                require(
                    ready->header().payload_bytes==0,
                    "Invalid worker readiness acknowledgement"
                );

                std::cout
                    << "REGISTERED stage=" << i
                    << " identity=" << worker_names[i]
                    << std::endl;
            }
        }

        // This executable never loads model weights.
        // It only routes validated frames.

        constexpr std::array<std::uint32_t,8> input{
            1,42,42,123,49151,7,198,123
        };

        Tensor result(
            std::array<std::size_t,2>{8,49152},
            budget
        );

        std::uint32_t position=0;
        std::uint64_t step=0;
        std::size_t transfers=0;
        std::size_t logical_bytes=0;

        while (position<input.size()) {

            const std::uint32_t rows=
                position==0 ? 3U : 1U;

            auto frame=Frame::make_tokens(
                sequence(binding,1U+step*4U),
                position,
                std::span<const std::uint32_t>(input)
                    .subspan(position,rows),
                limits,budget
            );

            for (std::size_t i=0;i<workers.size();++i) {

                auto& worker=*workers[i];

                const auto incoming_sequence=
                    1U+step*4U+i;

                require_expected(
                    frame->header(),
                    Expected{
                        i==0 ? Kind::tokens : Kind::activation,
                        sequence(binding,incoming_sequence)
                    }
                );

                if (mode=="stale" && step==1 && i==1) {

                    auto obsolete=frame->header().binding;
                    --obsolete.epoch;

                    auto activation=
                        frame->decode_tensor(budget);

                    auto invalid=Frame::make_tensor(
                        Kind::activation,
                        obsolete,position,
                        activation,limits,budget
                    );

                    worker.send(
                        *invalid,operation(lease)
                    );

                    try {

                        (void)worker.receive(
                            limits,budget,operation(lease)
                        );

                    } catch (const Error& e) {

                        require(
                            e.reason()==Failure::tls ||
                            e.reason()==Failure::io ||
                            e.reason()==Failure::peer_closed,
                            "Unexpected obsolete-assignment result"
                        );

                        require(
                            !worker.is_open(),
                            "Rejected worker channel remained open"
                        );

                        std::cout
                            << "STALE EPOCH REJECTED: PASSED"
                            << std::endl;

                        std::cout
                            << "FAULT RUN ABORTED WITHOUT RESULT"
                            << std::endl;

                        return 42;
                    }

                    throw std::runtime_error(
                        "Obsolete assignment was accepted"
                    );
                }

                logical_bytes+=frame->wire().size();

                worker.send(*frame,operation(lease));

                ++transfers;

                frame=worker.receive(
                    limits,budget,operation(lease),
                    Expected{
                        i==2 ? Kind::logits : Kind::activation,
                        sequence(
                            binding,incoming_sequence+1U
                        )
                    }
                );

                ++transfers;

                logical_bytes+=frame->wire().size();

                require(
                    frame->layout().position==position &&
                    frame->layout().rows==rows,
                    "Worker response position mismatch"
                );
            }

            auto logits=frame->decode_tensor(budget);

            require(
                logits.values().size()==
                    static_cast<std::size_t>(rows)*49152,
                "Incorrect final tensor size"
            );

            std::copy(
                logits.values().begin(),
                logits.values().end(),
                result.values().begin()+
                    static_cast<std::size_t>(position)*49152
            );

            std::cout
                << "BATCH position=" << position
                << " rows=" << rows
                << " completed=1"
                << std::endl;

            position+=rows;
            ++step;
        }

        require(
            mode=="normal" &&
            position==8 &&
            step==6 &&
            transfers==36,
            "Incomplete pipeline execution"
        );

        for (std::size_t i=0;i<workers.size();++i) {

            const auto seq=1U+step*4U+i;

            auto cancel=Frame::make_control(
                Kind::cancel,
                sequence(binding,seq),
                limits,budget
            );

            workers[i]->send(
                *cancel,operation(lease)
            );

            auto ack=workers[i]->receive(
                limits,budget,operation(lease),
                Expected{
                    Kind::acknowledgement,
                    sequence(binding,seq+1U)
                }
            );

            workers[i]->shutdown(operation(lease));
        }

        // A result file is emitted only after all
        // pipeline batches and worker closures succeed.

        std::ofstream output(
            "/out/normal.f32",
            std::ios::binary|std::ios::trunc
        );

        require(bool(output),"Cannot open distributed output");

        output.write(
            reinterpret_cast<const char*>(
                result.values().data()
            ),
            static_cast<std::streamsize>(
                result.values().size_bytes()
            )
        );

        output.close();

        require(bool(output),"Distributed output write failed");

        std::cout
            << "Distributed token positions: 8\n"
            << "Data frame transfers: " << transfers << '\n'
            << "Logical data frame bytes: " << logical_bytes << '\n'
            << "Controller peak accounted bytes: "
            << budget.snapshot().peak_bytes << '\n'
            << "THREE-PROCESS PIPELINE: PASSED"
            << std::endl;

        return 0;

    } catch (const std::exception& e) {

        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
