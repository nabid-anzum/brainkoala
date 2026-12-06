#include "registration_runtime.hpp"

#include "brainkoala/core/model_loader.hpp"

#include <array>
#include <iostream>
#include <memory>
#include <string>

using namespace brainkoala::core;
using namespace brainkoala::protocol;
using namespace brainkoala::transport;
using namespace brainkoala::distributed;
using namespace brainkoala::distributed::runtime;
using namespace brainkoala::distributed::registration_runtime;

int main(int argc,char** argv) {

    try {

        const bool registered=
            argc==5 &&
            std::string_view(argv[1])=="REGISTER";

        require(
            registered ||
            argc==9 ||
            (argc==10 &&
             std::string_view(argv[9])=="CHAT"),
            "Invalid private worker launch"
        );

        signal_policy();

        struct Launch final {
            Assignment assignment;
            Consent consent;
            unsigned port;
            std::unique_ptr<TlsChannel> channel;
        };

        auto launch=[&]() -> Launch {

            if (registered) {

                const auto index=number(argv[2]);
                const auto p=number(argv[3]);

                require(
                    index<3 && p>0 && p<=65535,
                    "Invalid registration endpoint"
                );

                auto result=register_worker(
                    static_cast<std::size_t>(index),
                    static_cast<unsigned>(p),
                    argv[4]
                );

                return {
                    result.assignment,
                    result.consent,
                    static_cast<unsigned>(p),
                    std::move(result.channel)
                };
            }

            const Limits selected=
                argc==10
                    ? runtime::chat_limits
                    : runtime::limits;

            const auto stage_value=number(argv[1]);
            const auto p=number(argv[2]);
            const auto memory_mib=number(argv[7]);

            require(
                stage_value<3 &&
                p>0 && p<=65535 &&
                memory_mib>0 && memory_mib<=512,
                "Invalid private worker configuration"
            );

            const auto stage=
                static_cast<std::uint32_t>(stage_value);

            const auto bytes=
                static_cast<std::size_t>(memory_mib)
                *1024U*1024U;

            const Assignment assignment{
                stage,3,stage*10U,10,30,
                selected,
                identity(
                    argv[3],argv[4],argv[5],argv[6]
                ),
                bytes,1,std::chrono::seconds(90)
            };

            return {
                assignment,
                Consent{
                    std::string_view(argv[8])=="YES",
                    bytes,selected.context_limit,1
                },
                static_cast<unsigned>(p),
                nullptr
            };
        }();

        const auto& assignment=launch.assignment;
        const auto& binding=assignment.binding;
        const auto& limits=assignment.limits;
        const auto stage=assignment.index;
        const auto budget_bytes=assignment.memory_bytes;

        WorkerState state(
            assignment,launch.consent,Clock::now()
        );

        const MemoryBudget budget(budget_bytes);

        {
            const auto config=
                read_llama_config("/model/config.json");

            require(
                config.model.layer_count==30 &&
                config.model.decoder.hidden_size==576 &&
                config.model.vocabulary_size==49152 &&
                config.model.max_context>=limits.context_limit,
                "Unexpected pinned model configuration"
            );

            auto model=[&] {

                SafeTensorsReader reader(
                    "/model/model.safetensors"
                );

                return load_llama_partition(
                    reader,config.model,
                    assignment.first_layer,
                    assignment.layer_count,
                    budget
                );
            }();

            require(
                model->first_layer()==assignment.first_layer &&
                model->end_layer()==
                    assignment.first_layer+assignment.layer_count,
                "Loaded partition differs from assignment"
            );

            auto session=model->create_session(
                limits.context_limit
            );

            if (!launch.channel) {

                const std::string filename=
                    "worker-"+std::to_string(stage);

                const TlsContext context(
                    Role::worker,
                    {
                        "ca.pem",
                        filename+".pem",
                        filename+".key"
                    }
                );

                launch.channel=std::make_unique<TlsChannel>(
                    context,
                    connect_private(
                        launch.port,
                        operation(state.expires())
                    ),
                    controller_name,
                    operation(state.expires())
                );
            }

            auto& channel=*launch.channel;

            state.mark_ready(Clock::now());

            {
                auto ready=Frame::make_control(
                    Kind::acknowledgement,
                    binding,limits,budget
                );

                channel.send(
                    *ready,operation(state.expires())
                );
            }

            std::cout
                << "READY stage=" << stage
                << " pid=" << ::getpid()
                << " first=" << model->first_layer()
                << " end=" << model->end_layer()
                << " budget=" << budget_bytes
                << std::endl;

            for (;;) {

                auto input=channel.receive(
                    limits,budget,
                    operation(state.expires())
                );

                const auto step=state.begin(
                    *input,Clock::now()
                );

                require(
                    session.length()==state.position(),
                    "Worker cache position mismatch"
                );

                if (step.kind==Kind::cancel) {

                    auto ack=Frame::make_control(
                        Kind::acknowledgement,
                        step.response,limits,budget
                    );

                    channel.send(
                        *ack,operation(state.expires())
                    );

                    state.complete(Clock::now());

                    channel.shutdown(
                        operation(state.expires())
                    );

                    break;
                }

                const auto output=[&]() -> Tensor {

                    if (stage==0) {

                        std::array<std::uint32_t,8> ids{};

                        auto selected=
                            std::span<std::uint32_t>(ids)
                                .first(step.rows);

                        input->copy_tokens(selected);

                        return model->forward_tokens(
                            selected,session
                        );
                    }

                    auto hidden=
                        input->decode_tensor(budget);

                    return model->forward_hidden(
                        hidden,session
                    );
                }();

                require(
                    session.length()==
                        step.position+step.rows,
                    "Worker cache advancement mismatch"
                );

                const auto output_kind=
                    stage==2 ? Kind::logits : Kind::activation;

                auto frame=Frame::make_tensor(
                    output_kind,
                    step.response,
                    step.position,
                    output,
                    limits,budget
                );

                channel.send(
                    *frame,operation(state.expires())
                );

                state.complete(Clock::now());

                std::cout
                    << "EXEC stage=" << stage
                    << " position=" << step.position
                    << " rows=" << step.rows
                    << std::endl;
            }

            require(
                state.phase()==Phase::closed,
                "Worker did not close its assignment"
            );

            std::cout
                << "CLOSED stage=" << stage
                << " position=" << state.position()
                << " peak=" << budget.snapshot().peak_bytes
                << std::endl;
        }

        require(
            budget.snapshot().used_bytes==0,
            "Worker memory reservations leaked"
        );

        std::cout
            << "RELEASED stage=" << stage
            << " bytes=0" << std::endl;

        return 0;

    } catch (const std::exception& e) {

        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
