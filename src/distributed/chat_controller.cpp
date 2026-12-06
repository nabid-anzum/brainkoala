#include "lifecycle_runtime.hpp"
#include "brainkoala/distributed/recovery.hpp"

#include <openssl/evp.h>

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

    explicit Pipeline(
        Binding binding,bool registered,bool recover=false
    )
        : binding_(binding),
          lease_(Clock::now()+90s),
          registered_(registered),
          recover_(recover),
          peer_bindings_{binding,binding,binding} {

        require(
            !recover_ || registered_,
            "Recovery requires registered workers"
        );

        if (recover_) {

            // Allocate journal metadata before execution.
            // Retained frame payloads use the existing budget.

            for (auto& entries:journal_) {
                entries.reserve(context_capacity);
            }

            output_hashes_.reserve(context_capacity);
        }

        const TlsContext context(
            Role::controller,
            {"ca.pem","controller.pem","controller.key"}
        );

        std::array<Socket,3> listeners{
            listen_private(),
            listen_private(),
            listen_private()
        };

        std::optional<Socket> spare_listener;

        if (recover_) {
            spare_listener.emplace(listen_private());
        }

        std::cout
            << "CONTROLLER pid=" << ::getpid()
            << std::endl;

        std::cout
            << "PORTS "
            << port(listeners[0]) << ' '
            << port(listeners[1]) << ' '
            << port(listeners[2]);

        if (spare_listener) {
            std::cout << ' ' << port(*spare_listener);
        }

        std::cout << std::endl;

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

        if (recover_) {

            standby_=std::make_unique<TlsChannel>(
                context,
                accept_private(
                    *spare_listener,operation(lease_)
                ),
                registration_runtime::standby_name,
                operation(lease_)
            );

            standby_offer_=registration::decode_offer(
                registration_runtime::read_record(
                    *standby_,operation(lease_)
                )
            );

            std::cout
                << "STANDBY_REGISTERED identity=3"
                << " eligible="
                << registration::eligible_memory(standby_offer_)
                << std::endl;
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

        if (recover_) {
            return recovery_forward(tokens);
        }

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

    bool recovery_enabled() const noexcept {
        return recover_;
    }

    void finish() {

        require(!closed_,"Pipeline already closed");

        for (std::size_t i=0;i<workers_.size();++i) {

            const auto incoming=
                1U+batches_*4U+i;

            heartbeat(i,incoming);

            auto cancel=Frame::make_control(
                Kind::cancel,
                sequence(peer_bindings_[i],incoming),
                chat_limits,budget_
            );

            workers_[i]->send(
                *cancel,worker_deadline(i)
            );

            auto ack=workers_[i]->receive(
                chat_limits,budget_,worker_deadline(i),
                Expected{
                    Kind::acknowledgement,
                    sequence(peer_bindings_[i],incoming+1U)
                }
            );

            workers_[i]->shutdown(worker_deadline(i));
        }

        if (recover_) {

            retire_spare();

            for (auto& entries:journal_) {
                entries.clear();
            }

            output_hashes_.clear();

            std::cout
                << "RECOVERY_SUMMARY replacements=" << replacements_
                << " replay_batches=" << replay_batches_
                << " replay_positions=" << replay_positions_
                << " replay_bytes=" << replay_bytes_
                << std::endl;
        }

        closed_=true;
    }

private:

    using Digest=std::array<unsigned char,32>;
    using BatchDigests=std::array<Digest,3>;


    static Digest payload_digest(const Frame& frame) {

        const auto payload=
            frame.wire().subspan(brainkoala::protocol::header_bytes);

        Digest digest{};
        std::size_t length=0;

        require(
            EVP_Q_digest(
                nullptr,"SHA256",nullptr,
                payload.data(),payload.size(),
                digest.data(),&length
            )==1 && length==digest.size(),
            "Recovery payload digest failed"
        );

        return digest;
    }

    std::unique_ptr<Frame> execute_stage(
        std::size_t stage,
        const Frame& source,
        std::uint64_t batch,
        bool replay
    ) {
        require(stage<3,"Invalid recovery stage");

        const auto incoming=1U+batch*4U+stage;
        const auto kind=
            stage==0 ? Kind::tokens : Kind::activation;

        require(
            source.header().kind==kind,
            "Incorrect journal input kind"
        );

        const auto layout=source.layout();

        auto outgoing=recovery::rebind(
            source,
            sequence(peer_bindings_[stage],incoming),
            chat_limits,budget_
        );

        heartbeat_at(stage,incoming,layout.position);

        workers_[stage]->send(
            *outgoing,worker_deadline(stage)
        );

        auto response=workers_[stage]->receive(
            chat_limits,budget_,worker_deadline(stage),
            Expected{
                stage==2 ? Kind::logits : Kind::activation,
                sequence(peer_bindings_[stage],incoming+1U)
            }
        );

        require(
            response->layout().position==layout.position &&
            response->layout().rows==layout.rows,
            "Incorrect recovery response position"
        );

        const auto bytes=
            outgoing->wire().size()+response->wire().size();

        if (replay) {
            replay_bytes_+=bytes;
        } else {
            logical_bytes_+=bytes;
        }

        return response;
    }

    static bool recoverable(const Error& error) noexcept {

        const auto reason=error.reason();

        return
            reason==Failure::tls ||
            reason==Failure::io ||
            reason==Failure::peer_closed ||
            reason==Failure::deadline;
    }

    void replace_worker(std::size_t stage) {

        require(
            standby_ && standby_->is_open() &&
            replacements_==0,
            "No remaining replacement worker"
        );

        require(
            recovery::compatible(standby_offer_,stage),
            "No compatible replacement capacity"
        );

        require(
            Clock::now()<lease_,
            "Recovery request deadline expired"
        );

        require(
            journal_[stage].size()==batches_ &&
            output_hashes_.size()==batches_,
            "Committed recovery journal inconsistent"
        );

        const auto obsolete=peer_bindings_[stage];
        const auto replacement=recovery::next_epoch(obsolete);

        std::cout
            << "RECOVERY_BEGIN stage=" << stage
            << " old_epoch=" << obsolete.epoch
            << " new_epoch=" << replacement.epoch
            << " committed=" << position_
            << " batches=" << batches_
            << std::endl;

        // Fence the failed channel before accepting
        // any result from a replacement assignment.

        workers_[stage]->close();
        workers_[stage].reset();

        peer_bindings_[stage]=replacement;

        workers_[stage]=std::move(standby_);

        const auto assignment=registration::make_assignment(
            replacement,
            static_cast<std::uint32_t>(stage),
            registration::stage_memory[stage],
            registration::max_context,
            lifecycle::maximum_lease_seconds
        );

        worker_leases_[stage]=
            Clock::now()+assignment.lease;

        workers_[stage]->write_wire(
            registration::encode_assignment(assignment),
            worker_deadline(stage)
        );

        {
            auto ready=workers_[stage]->receive(
                chat_limits,budget_,worker_deadline(stage),
                Expected{Kind::acknowledgement,replacement}
            );

            require(
                ready->header().payload_bytes==0,
                "Invalid replacement readiness"
            );
        }

        std::cout
            << "RECOVERY_READY stage=" << stage
            << " identity=3"
            << " epoch=" << replacement.epoch
            << std::endl;

        std::uint32_t restored=0;

        for (std::size_t batch=0;batch<batches_;++batch) {

            const auto& input=*journal_[stage][batch];
            const auto layout=input.layout();

            require(
                layout.position==restored,
                "Recovery journal position gap"
            );

            auto output=execute_stage(
                stage,input,batch,true
            );

            // Verify the exact canonical payload against
            // the digest recorded at the original commit.

            require(
                payload_digest(*output)==
                    output_hashes_[batch][stage],
                "Replayed model output differs from commit"
            );

            restored+=layout.rows;
            ++replay_batches_;
            replay_positions_+=layout.rows;

            std::cout
                << "RECOVERY_REPLAY stage=" << stage
                << " batch=" << batch
                << " position=" << layout.position
                << " rows=" << layout.rows
                << " epoch=" << replacement.epoch
                << " digest=exact"
                << std::endl;
        }

        require(
            restored==position_,
            "Replacement cache position mismatch"
        );

        ++replacements_;

        std::cout
            << "RECOVERY_COMPLETE stage=" << stage
            << " epoch=" << replacement.epoch
            << " committed=" << position_
            << " replay_batches=" << replay_batches_
            << " replay_positions=" << restored
            << std::endl;
    }

    Tensor recovery_forward(std::span<const Id> tokens) {

        require(
            batches_<context_capacity &&
            output_hashes_.size()==batches_,
            "Recovery journal capacity exhausted"
        );

        const auto rows=
            static_cast<std::uint32_t>(tokens.size());

        std::array<std::unique_ptr<Frame>,3> pending;
        BatchDigests digests{};

        auto frame=Frame::make_tokens(
            sequence(peer_bindings_[0],1U+batches_*4U),
            position_,tokens,chat_limits,budget_
        );

        for (std::size_t stage=0;stage<3;++stage) {

            require(
                journal_[stage].size()==batches_,
                "Recovery journal batch mismatch"
            );

            pending[stage]=std::move(frame);

            try {

                frame=execute_stage(
                    stage,*pending[stage],batches_,false
                );

            } catch (const Error& error) {

                if (!recoverable(error)) throw;

                std::cout
                    << "WORKER_FAILURE stage=" << stage
                    << " committed=" << position_
                    << std::endl;

                replace_worker(stage);

                // Retry the same pending input.
                // Do not sample or commit another token.

                frame=execute_stage(
                    stage,*pending[stage],batches_,false
                );
            }

            digests[stage]=payload_digest(*frame);
        }

        auto result=frame->decode_tensor(budget_);

        require(
            result.shape().rank()==2 &&
            result.shape().dimension(0)==rows &&
            result.shape().dimension(1)==vocabulary,
            "Invalid recovered pipeline logits"
        );

        // All stage results have now succeeded.
        // Journal metadata was reserved at admission.

        for (std::size_t stage=0;stage<3;++stage) {
            journal_[stage].push_back(
                std::move(pending[stage])
            );
        }

        output_hashes_.push_back(digests);

        position_+=rows;
        ++batches_;

        return result;
    }

    void retire_spare() {

        if (!standby_) return;

        try {

            const auto deadline=operation(lease_);

            standby_->write_wire(
                recovery::release_spare(),deadline
            );

            require(
                registration_runtime::read_record(
                    *standby_,deadline
                )==recovery::spare_released(),
                "Invalid spare release acknowledgement"
            );

            standby_->shutdown(deadline);

            std::cout
                << "UNUSED_SPARE_RELEASED"
                << std::endl;

        } catch (const Error&) {

            standby_->close();

            std::cout
                << "UNUSED_SPARE_DISCONNECTED"
                << std::endl;
        }

        standby_.reset();
    }

    Deadline worker_deadline(std::size_t stage) const {

        return operation(
            registered_
                ? std::min(lease_,worker_leases_[stage])
                : lease_
        );
    }

    void heartbeat(
        std::size_t stage,std::uint64_t incoming
    ) {
        heartbeat_at(stage,incoming,position_);
    }

    void heartbeat_at(
        std::size_t stage,
        std::uint64_t incoming,
        std::uint32_t position
    ) {
        if (!registered_) return;

        const lifecycle::Pulse pulse{
            sequence(peer_bindings_[stage],incoming),
            static_cast<std::uint32_t>(stage),
            position,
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
            << " position=" << position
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
    bool recover_;
    std::array<Binding,3> peer_bindings_;

    MemoryBudget budget_{16U*1024U*1024U};

    std::array<std::unique_ptr<TlsChannel>,3> workers_;

    std::uint32_t position_=0;
    std::uint64_t batches_=0;
    std::size_t logical_bytes_=0;
    bool closed_=false;

    std::unique_ptr<TlsChannel> standby_;
    registration::Offer standby_offer_{};

    std::array<
        std::vector<std::unique_ptr<Frame>>,3
    > journal_;

    std::vector<BatchDigests> output_hashes_;

    std::size_t replacements_=0;
    std::size_t replay_batches_=0;
    std::size_t replay_positions_=0;
    std::size_t replay_bytes_=0;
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

        if (pipeline.recovery_enabled()) {

            std::cout
                << "COMMITTED_TOKEN index="
                << result.generated.size()
                << " position=" << pipeline.position()
                << " token=" << selected
                << " sampler=" << sampler.state()
                << std::endl;
        }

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
             (std::string_view(argv[6])=="REGISTER" ||
             std::string_view(argv[6])=="RECOVER")),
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

        Pipeline pipeline(
            binding,argc==7,
            argc==7 &&
            std::string_view(argv[6])=="RECOVER"
        );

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
