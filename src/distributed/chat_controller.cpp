#include "lifecycle_runtime.hpp"

#include "brainkoala/core/generation.hpp"
#include "brainkoala/core/tokenizer.hpp"

#include <array>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

using namespace brainkoala::core;
using namespace brainkoala::protocol;
using namespace brainkoala::transport;
using namespace brainkoala::distributed;
using namespace brainkoala::distributed::runtime;

namespace {

using Id=std::uint32_t;

constexpr auto vocabulary=49152U;

constexpr auto context_capacity=
    chat_limits.context_limit;

constexpr auto maximum_output=24U;

std::string bounded_line() {

    std::string result;

    for (;;) {

        const auto value=std::cin.get();

        require(
            value!=std::char_traits<char>::eof(),
            "Incomplete prompt input"
        );

        if (value=='\n') return result;

        require(
            result.size()<8192,
            "Prompt line exceeds byte limit"
        );

        require(value!=0,"NUL in prompt");

        result.push_back(static_cast<char>(value));
    }
}

std::vector<ChatMessage> read_messages() {

    const auto system=bounded_line();
    const auto user=bounded_line();

    require(
        std::cin.peek()==std::char_traits<char>::eof(),
        "Unexpected extra prompt data"
    );

    require(!user.empty(),"Empty user prompt");

    std::vector<ChatMessage> messages;

    if (!system.empty()) {
        messages.push_back({"system",system});
    }

    messages.push_back({"user",user});

    return messages;
}

class Pipeline final {
public:

    explicit Pipeline(Binding binding,bool registered)
        : binding_(binding),
          lease_(Clock::now()+90s),
          registered_(registered) {

        const TlsContext context(
            Role::controller,
            {"ca.pem","controller.pem","controller.key"}
        );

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

        std::array<registration::Offer,3> offers{};

        for (std::size_t i=0;i<workers_.size();++i) {

            workers_[i]=std::make_unique<TlsChannel>(
                context,
                accept_private(
                    listeners[i],
                    operation(lease_)
                ),
                worker_names[i],
                operation(lease_)
            );

            if (registered) {

                offers[i]=registration::decode_offer(
                    registration_runtime::read_record(
                        *workers_[i],operation(lease_)
                    )
                );

                std::cout
                    << "CAPABILITY identity=" << i
                    << " physical=" << offers[i].physical_memory
                    << " available=" << offers[i].available_memory
                    << " consent=" << offers[i].consent_memory
                    << " eligible="
                    << registration::eligible_memory(offers[i])
                    << " cpu_affinity=" << offers[i].logical_cpus
                    << " consent_threads=" << offers[i].consent_threads
                    << " context=" << offers[i].consent_context
                    << std::endl;

            } else {

            auto ready=workers_[i]->receive(
                chat_limits,budget_,operation(lease_),
                Expected{
                    Kind::acknowledgement,binding_
                }
            );

            require(
                ready->header().payload_bytes==0,
                "Invalid readiness acknowledgement"
            );

            std::cout
                << "REGISTERED stage=" << i
                << " identity=" << worker_names[i]
                << std::endl;

            }
        }

        if (registered) {

            const auto plan=registration::choose_plan(offers);

            require(
                plan.has_value(),
                "No eligible three-worker placement"
            );

            auto connections=std::move(workers_);

            for (std::size_t stage=0;stage<3;++stage) {

                const auto selected=(*plan)[stage];

                workers_[stage]=std::move(
                    connections[selected]
                );

                const auto assignment=
                    registration::make_assignment(
                        binding_,
                        static_cast<std::uint32_t>(stage),
                        registration::stage_memory[stage],
                        registration::max_context,
                        lifecycle::maximum_lease_seconds
                    );

                require(
                    assignment.memory_bytes<=
                        registration::eligible_memory(
                            offers[selected]
                        ),
                    "Controller reservation exceeds offer"
                );

                worker_leases_[stage]=
                    Clock::now()+assignment.lease;

                workers_[stage]->write_wire(
                    registration::encode_assignment(assignment),
                    worker_deadline(stage)
                );

                std::cout
                    << "ASSIGNED stage=" << stage
                    << " identity=" << selected
                    << " memory=" << assignment.memory_bytes
                    << std::endl;
            }

            // All workers receive their grants before
            // waiting for partition-load acknowledgements.

            for (std::size_t stage=0;stage<3;++stage) {

                auto ready=workers_[stage]->receive(
                    chat_limits,budget_,worker_deadline(stage),
                    Expected{
                        Kind::acknowledgement,binding_
                    }
                );

                require(
                    ready->header().payload_bytes==0,
                    "Invalid registered worker acknowledgement"
                );

                std::cout
                    << "REGISTERED stage=" << stage
                    << " identity="
                    << worker_names[(*plan)[stage]]
                    << std::endl;
            }
        }
    }

    Pipeline(const Pipeline&)=delete;
    Pipeline& operator=(const Pipeline&)=delete;

    [[nodiscard]]
    std::uint32_t position() const noexcept {
        return position_;
    }

    [[nodiscard]]
    std::uint64_t batches() const noexcept {
        return batches_;
    }

    [[nodiscard]]
    std::size_t logical_bytes() const noexcept {
        return logical_bytes_;
    }

    [[nodiscard]]
    const MemoryBudget& budget() const noexcept {
        return budget_;
    }

    [[nodiscard]]
    Tensor forward(std::span<const Id> tokens) {

        require(!closed_,"Pipeline already closed");

        require(
            !tokens.empty() &&
            tokens.size()<=chat_limits.max_rows &&
            tokens.size()<=context_capacity-position_,
            "Invalid pipeline batch"
        );

        const auto rows=
            static_cast<std::uint32_t>(tokens.size());

        auto frame=Frame::make_tokens(
            sequence(binding_,1U+batches_*4U),
            position_,
            tokens,chat_limits,budget_
        );

        for (std::size_t i=0;i<workers_.size();++i) {

            const auto incoming=
                1U+batches_*4U+i;

            heartbeat(i,incoming);

            require_expected(
                frame->header(),
                Expected{
                    i==0
                        ? Kind::tokens
                        : Kind::activation,
                    sequence(binding_,incoming)
                }
            );

            logical_bytes_+=frame->wire().size();

            workers_[i]->send(
                *frame,worker_deadline(i)
            );

            frame=workers_[i]->receive(
                chat_limits,budget_,worker_deadline(i),
                Expected{
                    i==2
                        ? Kind::logits
                        : Kind::activation,
                    sequence(binding_,incoming+1U)
                }
            );

            logical_bytes_+=frame->wire().size();

            require(
                frame->layout().position==position_ &&
                frame->layout().rows==rows,
                "Incorrect worker execution position"
            );
        }

        auto result=frame->decode_tensor(budget_);

        require(
            result.shape().rank()==2 &&
            result.shape().dimension(0)==rows &&
            result.shape().dimension(1)==vocabulary,
            "Unexpected distributed logits"
        );

        // The entire pipeline has now returned.
        // Commit the controller's position only here.

        position_+=rows;
        ++batches_;

        return result;
    }

    void finish() {

        require(!closed_,"Pipeline already closed");

        for (std::size_t i=0;i<workers_.size();++i) {

            const auto incoming=
                1U+batches_*4U+i;

            heartbeat(i,incoming);

            auto cancel=Frame::make_control(
                Kind::cancel,
                sequence(binding_,incoming),
                chat_limits,budget_
            );

            workers_[i]->send(
                *cancel,worker_deadline(i)
            );

            auto ack=workers_[i]->receive(
                chat_limits,budget_,worker_deadline(i),
                Expected{
                    Kind::acknowledgement,
                    sequence(binding_,incoming+1U)
                }
            );

            workers_[i]->shutdown(worker_deadline(i));
        }

        closed_=true;
    }

private:

    Deadline worker_deadline(std::size_t stage) const {

        return operation(
            registered_
                ? std::min(lease_,worker_leases_[stage])
                : lease_
        );
    }

    void heartbeat(
        std::size_t stage,
        std::uint64_t incoming
    ) {
        if (!registered_) return;

        const lifecycle::Pulse pulse{
            sequence(binding_,incoming),
            static_cast<std::uint32_t>(stage),
            position_,
            lifecycle::maximum_lease_seconds
        };

        const auto reserved=
            registration::stage_memory[stage];

        const auto renewal=lifecycle_runtime::renew_peer(
            *workers_[stage],
            pulse,reserved,
            worker_leases_[stage],
            lease_
        );

        worker_leases_[stage]=renewal.expires;

        std::cout
            << "HEARTBEAT stage=" << stage
            << " position=" << position_
            << " sequence=" << incoming
            << " consent=" << renewal.offer.consent_memory
            << " available=" << renewal.offer.available_memory
            << " used=" << renewal.used
            << " reserved=" << reserved
            << std::endl;
    }

    Binding binding_;
    Deadline lease_;
    bool registered_;
    std::array<Deadline,3> worker_leases_{};

    MemoryBudget budget_{16U*1024U*1024U};

    std::array<std::unique_ptr<TlsChannel>,3> workers_;

    std::uint32_t position_=0;
    std::uint64_t batches_=0;
    std::size_t logical_bytes_=0;
    bool closed_=false;
};

struct Result final {

    std::vector<Id> generated;

    std::string stop;

    double ttft_ms=0;
    double prefill_ms=0;
    double generation_ms=0;
    double decode_tokens_per_second=0;
};

double milliseconds(
    Clock::time_point from,
    Clock::time_point to
) {
    return std::chrono::duration<
        double,std::milli
    >(to-from).count();
}

Result generate(
    Pipeline& pipeline,
    std::span<const Id> prompt,
    Id eos,
    std::size_t output_limit
) {
    require(
        !prompt.empty() &&
        prompt.size()<context_capacity &&
        output_limit>0 &&
        output_limit<=maximum_output,
        "Invalid generation limits"
    );

    require(
        eos<vocabulary,
        "Invalid EOS token"
    );

    std::optional<Tensor> logits;

    Result result;
    result.generated.reserve(output_limit);

    const auto started=Clock::now();

    // Chunked prefill bounds intermediate
    // activation and output-logit allocations.

    for (std::size_t offset=0;
         offset<prompt.size();) {

        const auto count=std::min(
            static_cast<std::size_t>(
                chat_limits.max_rows
            ),
            prompt.size()-offset
        );

        logits.emplace(
            pipeline.forward(
                prompt.subspan(offset,count)
            )
        );

        offset+=count;
    }

    require(
        pipeline.position()==prompt.size(),
        "Prefill position mismatch"
    );

    const auto prefilled=Clock::now();

    result.prefill_ms=
        milliseconds(started,prefilled);

    Sampler sampler;

    // The existing independently validated sampler
    // performs greedy token selection.

    const SamplingConfig sampling{};

    auto first_commit=prefilled;

    while (
        result.generated.size()<output_limit &&
        pipeline.position()<context_capacity
    ) {

        const auto values=logits->values();

        require(
            values.size()>=vocabulary,
            "Missing next-token logits"
        );

        const auto last=
            std::span<const float>(values)
                .last(vocabulary);

        const Id selected=sampler.select(
            last,sampling,pipeline.budget()
        );

        logits.reset();

        // Even EOS or the last allowed output token
        // is executed by all three workers before
        // becoming an accepted generated token.

        logits.emplace(
            pipeline.forward(
                std::array<Id,1>{selected}
            )
        );

        result.generated.push_back(selected);

        if (result.generated.size()==1) {

            first_commit=Clock::now();

            result.ttft_ms=
                milliseconds(started,first_commit);
        }

        if (selected==eos) {

            result.stop="eos";
            break;
        }
    }

    if (result.stop.empty()) {

        result.stop=
            result.generated.size()==output_limit
                ? "output_limit"
                : "context_limit";
    }

    const auto completed=Clock::now();

    result.generation_ms=
        milliseconds(prefilled,completed);

    if (result.generated.size()>1) {

        const auto seconds=
            std::chrono::duration<double>(
                completed-first_commit
            ).count();

        if (seconds>0) {

            result.decode_tokens_per_second=
                static_cast<double>(
                    result.generated.size()-1
                )/seconds;
        }
    }

    require(
        !result.generated.empty() &&
        pipeline.position()==
            prompt.size()+result.generated.size(),
        "Generation accounting mismatch"
    );

    return result;
}

void print_ids(
    const char* label,
    std::span<const Id> ids
) {
    std::cout << label;

    for (const auto id:ids) {
        std::cout << ' ' << id;
    }

    std::cout << '\n';
}

std::string hex_text(std::string_view value) {

    constexpr char digits[]="0123456789abcdef";

    std::string result;
    result.reserve(value.size()*2);

    for (const unsigned char byte:value) {
        result.push_back(digits[byte>>4U]);
        result.push_back(digits[byte&15U]);
    }

    return result;
}

} // namespace

int main(int argc,char** argv) {

    try {

        require(
            argc==6 ||
            (argc==7 &&
             std::string_view(argv[6])=="REGISTER"),
            "Expected request, session, model, epoch, max output"
        );

        signal_policy();

        const auto binding=identity(
            argv[1],argv[2],argv[3],argv[4]
        );

        const auto output_limit=number(argv[5]);

        require(
            output_limit>0 &&
            output_limit<=maximum_output,
            "Output limit rejected"
        );

        const ByteLevelTokenizer tokenizer(
            "/assets/tokenizer.json",
            "/assets/tokenizer_config.json",
            vocabulary
        );

        require(
            tokenizer.eos_token_id()==2,
            "Unexpected model EOS"
        );

        // Parse and tokenize the prompt before
        // opening any worker connection.

        const auto messages=read_messages();

        const auto prompt=tokenizer.encode_chat(
            messages,context_capacity-1U
        );

        require(
            !prompt.empty() &&
            prompt.size()<context_capacity,
            "Prompt context limit exceeded"
        );

        Pipeline pipeline(binding,argc==7);

        const auto result=generate(
            pipeline,prompt,
            tokenizer.eos_token_id(),
            static_cast<std::size_t>(output_limit)
        );

        const auto text=tokenizer.decode(
            result.generated,true
        );

        // Do not publish a completed result if a
        // worker closure or acknowledgement fails.

        pipeline.finish();

        print_ids("INPUT_IDS",prompt);
        print_ids("OUTPUT_IDS",result.generated);

        std::cout
            << "RESPONSE_HEX " << hex_text(text) << '\n'
            << "STOP " << result.stop << '\n'
            << "COUNTS " << prompt.size() << ' '
            << result.generated.size() << ' '
            << pipeline.position() << '\n'
            << "BATCHES " << pipeline.batches() << '\n'
            << "DATA_FRAMES " << pipeline.batches()*6U << '\n'
            << "LOGICAL_BYTES " << pipeline.logical_bytes() << '\n'
            << "CONTROLLER_PEAK "
            << pipeline.budget().snapshot().peak_bytes << '\n'
            << std::fixed << std::setprecision(3)
            << "PREFILL_MS " << result.prefill_ms << '\n'
            << "TTFT_MS " << result.ttft_ms << '\n'
            << "GENERATION_MS " << result.generation_ms << '\n'
            << "DECODE_TPS "
            << result.decode_tokens_per_second << '\n';

        require(
            pipeline.budget().snapshot().used_bytes==0,
            "Controller frame memory leak"
        );

        std::cout
            << "CONTROLLER_MEMORY_RELEASED: PASSED\n"
            << "DISTRIBUTED CHAT: PASSED"
            << std::endl;

        return 0;

    } catch (const std::exception& e) {

        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
