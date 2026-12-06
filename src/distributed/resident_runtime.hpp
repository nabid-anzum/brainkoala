#pragma once

#include <chrono>

#include "fleet_control_runtime.hpp"
#include "brainkoala/distributed/resident_partition.hpp"
#include "brainkoala/distributed/resident_wire.hpp"
#include "brainkoala/distributed/lifecycle.hpp"

#ifdef BRAINKOALA_RESIDENT_TEST_FAULTS
#include <cstdlib>
#include <csignal>
#endif

namespace brainkoala::distributed::resident_runtime {

namespace fr=fleet_runtime;
namespace fl=fleet;
namespace rw=resident_wire;
namespace rp=resident;
namespace lc=lifecycle;
namespace rr=registration_runtime;
namespace reg=registration;
namespace tr=brainkoala::transport;

class Executor final {

public:

    Executor(
        fl::Id device,
        std::uint64_t epoch,
        protocol::ModelDigest pin,
        const char* policy
    ) :
        device_(device),
        epoch_(epoch),
        pin_(pin),
        policy_(policy),
        frames_(rw::frame_budget) {}

    bool loaded() const noexcept {
        return bool(model_);
    }

    void ensure_live(tr::Deadline deadline) {

        fr::check(
            tr::Clock::now()<deadline,
            "Resident execution lease expired"
        );

        if (!model_) return;

        const auto policy=rr::read_policy(policy_);

        fr::check(
            policy.model==pin_,
            "Local model authorization withdrawn"
        );

        lc::validate_capacity(
            rr::detect(policy),
            reserved_,
            used(),
            128,1
        );

        fr::check(
            tr::Clock::now()<deadline,
            "Resident execution lease expired"
        );
    }

    rw::Reply process(
        tr::TlsChannel& channel,
        const rw::Record& raw,
        tr::Deadline deadline,
        std::uint64_t* calibration_local=nullptr,
        bool bound_reply=false
    ) {

        if (calibration_local) {
            *calibration_local=0;
        }

        const auto command=rw::decode(raw);

        fr::check(
            command.device==device_ &&
            command.epoch==epoch_ &&
            command.model==pin_ &&
            sequence_<std::numeric_limits<std::uint64_t>::max() &&
            command.sequence==sequence_+1,
            "Invalid resident connection binding or sequence"
        );

        ensure_live(deadline);

        rw::Reply reply{};

        switch (command.kind) {

            case rw::Kind::load: {

                fr::check(
                    !model_ && !loaded_once_,
                    "Connection already loaded a model"
                );

                const auto policy=rr::read_policy(policy_);

                fr::check(
                    policy.model==pin_,
                    "Local model authorization mismatch"
                );

                lc::validate_capacity(
                    rr::detect(policy),
                    command.extra,0,128,1
                );

                const auto config=
                    core::read_llama_config("/model/config.json");

                fr::check(
                    config.model.layer_count==30 &&
                    config.model.decoder.hidden_size==576 &&
                    config.model.vocabulary_size==49152,
                    "Unexpected resident architecture"
                );

                core::SafeTensorsReader reader(
                    "/model/model.safetensors"
                );

                stage_=static_cast<std::size_t>(
                    command.argument
                );

                reserved_=command.extra;

                model_=std::make_unique<rp::Partition>(
                    reader,
                    config.model,
                    stage_*10,10,
                    static_cast<std::size_t>(
                        reserved_-rw::frame_budget
                    ),
                    pin_,epoch_
                );

                loaded_once_=true;

                reply.result=model_->resident_bytes();

                std::cout
                    << (
                        calibration_local
                            ? "CALIBRATION_MODEL_LOAD stage="
                            : "REMOTE_MODEL_LOAD stage="
                    ) << stage_
                    << " bytes=" << reply.result
                    << " pid=" << ::getpid()
                    << std::endl;

                break;
            }

            case rw::Kind::open: {

                require_model();

                const auto ticket=model_->open(
                    rw::binding(command,0),
                    static_cast<std::size_t>(
                        command.argument
                    )
                );

                if (ticket) {
                    reply.result=ticket->serial;
                } else {
                    reply.denied=true;
                }

                break;
            }

            case rw::Kind::execute: {

                require_model();

                const auto ticket=make_ticket(command);

                fr::check(
                    model_->position(ticket)==command.argument,
                    "Remote session position mismatch"
                );

                const auto binding=rw::binding(
                    command,command.sequence
                );

                const auto expected_kind=
                    stage_==0
                    ? protocol::Kind::tokens
                    : protocol::Kind::activation;

                const auto frame=channel.receive(
                    rw::limits,
                    frames_,
                    deadline,
                    protocol::Expected{
                        expected_kind,binding
                    }
                );

                fr::check(
                    frame->layout().position==command.argument &&
                    frame->layout().rows==command.extra,
                    "Remote execution frame layout mismatch"
                );

#ifdef BRAINKOALA_RESIDENT_TEST_FAULTS
                if (!calibration_local) {
                    inject_disconnect(command,"before");
                }
#endif

                const auto local_started=
                    tr::Clock::now();

                const auto result=[&]() -> core::Tensor {

                    if (stage_==0) {

                        std::array<std::uint32_t,8> tokens{};

                        auto ids=std::span(tokens).first(
                            static_cast<std::size_t>(
                                command.extra
                            )
                        );

                        frame->copy_tokens(ids);

                        return model_->forward_tokens(
                            ticket,command.argument,ids
                        );
                    }

                    const auto hidden=
                        frame->decode_tensor(frames_);

                    return model_->forward_hidden(
                        ticket,command.argument,hidden
                    );
                }();

                const auto local_elapsed=
                    std::chrono::ceil<
                        std::chrono::microseconds
                    >(
                        tr::Clock::now()-local_started
                    ).count();

                const std::uint64_t local_us=
                    local_elapsed>0
                        ? static_cast<std::uint64_t>(
                            local_elapsed
                        )
                        : std::uint64_t{1};

                if (calibration_local) {
                    *calibration_local=local_us;
                }

                reply.result=model_->position(ticket);

                fr::check(
                    reply.result==
                        command.argument+command.extra,
                    "Remote session commit mismatch"
                );

                const auto output=protocol::Frame::make_tensor(
                    stage_==2
                        ? protocol::Kind::logits
                        : protocol::Kind::activation,
                    binding,
                    static_cast<std::uint32_t>(
                        command.argument
                    ),
                    result,rw::limits,frames_
                );

                ensure_live(deadline);

                channel.send(*output,deadline);

                std::cout
                    << (
                        calibration_local
                            ? "CALIBRATION_LOCAL epoch="
                            : "PARTITION_LOCAL epoch="
                    ) << epoch_
                    << " sequence=" << command.sequence
                    << " stage=" << stage_
                    << " serial=" << command.serial
                    << " position=" << command.argument
                    << " rows=" << command.extra
                    << " elapsed_us=" << local_us
                    << std::endl;

                std::cout
                    << (
                        calibration_local
                            ? "CALIBRATION_EXEC stage="
                            : "REMOTE_EXEC stage="
                    ) << stage_
                    << " serial=" << command.serial
                    << " position=" << command.argument
                    << " rows=" << command.extra
                    << std::endl;

#ifdef BRAINKOALA_RESIDENT_TEST_FAULTS
                if (!calibration_local) {
                    inject_disconnect(command,"after");
                }
#endif

                break;
            }

            case rw::Kind::close:

                require_model();

                reply.denied=!model_->close(
                    make_ticket(command)
                );

                break;

            case rw::Kind::unload:

                require_model();

                if (
                    frames_.snapshot().used_bytes!=0 ||
                    !model_->unload()
                ) {
                    reply.denied=true;
                } else {

                    fr::check(
                        model_->memory().used_bytes==0,
                        "Resident unload leaked payload memory"
                    );

                    model_.reset();
                    reserved_=0;

                    std::cout
                        << (
                            calibration_local
                                ? "CALIBRATION_MODEL_UNLOAD stage="
                                : "REMOTE_MODEL_UNLOAD stage="
                        )
                        << stage_ << " bytes=0"
                        << std::endl;
                }

                break;
        }

        ensure_live(deadline);

        reply.used=used();

        if (!calibration_local && !bound_reply) {

            channel.write_wire(
                rw::encode_reply(command,reply),
                deadline
            );
        }

        sequence_=command.sequence;

        return reply;
    }

private:

#ifdef BRAINKOALA_RESIDENT_TEST_FAULTS
    // Compiled exclusively into the private fault-test worker.
    // Cannot be triggered in the ordinary resident worker.
    void inject_disconnect(
        const rw::Command& command,
        std::string_view phase
    ) const {

        const auto* setting=std::getenv(
            "BK_TEST_RESIDENT_FAILURE"
        );

        if (!setting) return;

        if (
            command.request[0]!=std::byte{1} ||
            command.session[0]!=std::byte{101} ||
            std::to_string(command.argument)!=
                (
                    std::getenv("BK_TEST_RESIDENT_POSITION")
                        ? std::getenv("BK_TEST_RESIDENT_POSITION")
                        : "2"
                ) ||
            command.extra!=1 ||
            device_[0]!=static_cast<std::byte>(stage_+1)
        ) {
            return;
        }

        const auto expected=
            std::string(phase)+"-"+std::to_string(stage_);

        if (expected!=setting) return;

        std::cout
            << "TEST_INFLIGHT_DISCONNECT phase=" << phase
            << " stage=" << stage_
            << " position=" << command.argument
            << std::endl;

        // Terminate only this isolated test worker.
        (void)std::raise(SIGKILL);

        throw std::runtime_error(
            "Test worker termination did not occur"
        );
    }
#endif

    void require_model() const {

        fr::check(
            bool(model_),
            "No resident partition loaded"
        );
    }

    rp::Ticket make_ticket(
        const rw::Command& command
    ) const {

        return {
            rw::binding(command,0),
            command.serial,
            stage_*10,
            stage_*10+10
        };
    }

    std::uint64_t used() const {

        return
            frames_.snapshot().used_bytes+
            (model_ ? model_->memory().used_bytes : 0);
    }

    const fl::Id device_;
    const std::uint64_t epoch_;
    const protocol::ModelDigest pin_;
    const char* const policy_;

    core::MemoryBudget frames_;

    std::unique_ptr<rp::Partition> model_;

    std::uint64_t reserved_=0;
    std::uint64_t sequence_=0;
    std::size_t stage_=0;
    bool loaded_once_=false;
};

} // namespace brainkoala::distributed::resident_runtime
