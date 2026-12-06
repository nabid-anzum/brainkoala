#pragma once

#include "brainkoala/core/model_loader.hpp"
#include "brainkoala/protocol/frame.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>

namespace brainkoala::distributed::resident {

inline constexpr std::size_t maximum_sessions=2;
inline constexpr std::size_t maximum_context=128;
inline constexpr std::size_t maximum_batch_rows=8;

struct Ticket final {

    protocol::Binding binding{};
    std::uint64_t serial=0;
    std::size_t first_layer=0;
    std::size_t end_layer=0;

    bool operator==(const Ticket&) const=default;
};

// All operations are serialized by the owning worker.
// The caller must enforce live local consent and leases.
// Model files must be verified before construction.
class Partition final {

public:

    Partition(
        core::SafeTensorsReader& reader,
        const core::ModelConfig& config,
        std::size_t first_layer,
        std::size_t layer_count,
        std::size_t memory_limit,
        const protocol::ModelDigest& pin,
        std::uint64_t connection_epoch
    ) :
        budget_(memory_limit),
        pin_(pin),
        epoch_(connection_epoch) {

        if (!nonzero(pin_) || epoch_==0) {

            throw std::invalid_argument(
                "Invalid resident model or connection binding"
            );
        }

        model_=core::load_llama_partition(
            reader,config,first_layer,layer_count,budget_
        );

        resident_bytes_=budget_.snapshot().used_bytes;
    }

    Partition(const Partition&)=delete;
    Partition& operator=(const Partition&)=delete;

    bool loaded() const noexcept {
        return bool(model_);
    }

    std::size_t resident_bytes() const noexcept {
        return resident_bytes_;
    }

    core::MemoryBudget::Snapshot memory() const {
        return budget_.snapshot();
    }

    std::size_t active_sessions() const noexcept {

        std::size_t count=0;

        for (const auto& slot:slots_) {

            if (slot.session) ++count;
        }

        return count;
    }

    std::optional<Ticket> open(
        const protocol::Binding& binding,
        std::size_t capacity
    ) {

        if (
            !model_ ||
            binding.model!=pin_ ||
            binding.epoch!=epoch_ ||
            binding.sequence!=0 ||
            !nonzero(binding.request) ||
            !nonzero(binding.session) ||
            capacity==0 ||
            capacity>maximum_context ||
            capacity>model_->config().max_context ||
            next_serial_==
                std::numeric_limits<std::uint64_t>::max()
        ) {

            return std::nullopt;
        }

        Slot* free_slot=nullptr;

        for (auto& slot:slots_) {

            if (slot.ticket) {

                if (
                    slot.ticket->binding.request==
                        binding.request ||
                    slot.ticket->binding.session==
                        binding.session
                ) {

                    return std::nullopt;
                }

            } else if (!free_slot) {

                free_slot=&slot;
            }
        }

        if (!free_slot) return std::nullopt;

        // Session is nonmovable. Construct it directly
        // using guaranteed C++17+ copy elision.
        // No slot is committed before allocation succeeds.
        auto session=
            std::unique_ptr<core::ModelPartition::Session>(
                new core::ModelPartition::Session(
                    model_->create_session(capacity)
                )
            );

        const Ticket ticket{
            binding,
            next_serial_,
            model_->first_layer(),
            model_->end_layer()
        };

        free_slot->ticket=ticket;
        free_slot->session=std::move(session);

        ++next_serial_;

        return ticket;
    }

    std::size_t position(const Ticket& ticket) {

        auto* slot=find(ticket);

        if (!slot) {

            throw std::invalid_argument(
                "Unknown or obsolete resident session"
            );
        }

        return slot->session->length();
    }

    core::Tensor forward_tokens(
        const Ticket& ticket,
        std::size_t position,
        std::span<const std::uint32_t> tokens
    ) {

        auto& session=checked_session(ticket,position);

        if (
            !model_->is_first() ||
            tokens.empty() ||
            tokens.size()>maximum_batch_rows
        ) {

            throw std::invalid_argument(
                "Invalid resident token batch"
            );
        }

        return model_->forward_tokens(tokens,session);
    }

    core::Tensor forward_hidden(
        const Ticket& ticket,
        std::size_t position,
        const core::Tensor& hidden
    ) {

        auto& session=checked_session(ticket,position);

        if (
            model_->is_first() ||
            hidden.shape().rank()!=2 ||
            hidden.shape().dimension(0)>maximum_batch_rows
        ) {

            throw std::invalid_argument(
                "Invalid resident activation batch"
            );
        }

        return model_->forward_hidden(hidden,session);
    }

    bool close(const Ticket& ticket) {

        auto* slot=find(ticket);

        if (!slot) return false;

        slot->session.reset();
        slot->ticket.reset();

        return true;
    }

    // Returned tensors also own payload reservations.
    // Unload requires no sessions or outstanding outputs.
    bool unload() {

        if (
            !model_ ||
            active_sessions()!=0 ||
            budget_.snapshot().used_bytes!=resident_bytes_
        ) {

            return false;
        }

        model_.reset();
        resident_bytes_=0;

        if (budget_.snapshot().used_bytes!=0) {

            throw std::logic_error(
                "Resident model unload leaked payload memory"
            );
        }

        return true;
    }

private:

    struct Slot final {

        std::optional<Ticket> ticket;

        std::unique_ptr<core::ModelPartition::Session> session;
    };

    template<class Bytes>
    static bool nonzero(const Bytes& value) noexcept {

        return std::any_of(
            value.begin(),value.end(),
            [](std::byte byte) {
                return byte!=std::byte{0};
            }
        );
    }

    Slot* find(const Ticket& ticket) noexcept {

        for (auto& slot:slots_) {

            if (
                slot.session &&
                slot.ticket &&
                *slot.ticket==ticket
            ) {

                return &slot;
            }
        }

        return nullptr;
    }

    core::ModelPartition::Session& checked_session(
        const Ticket& ticket,
        std::size_t position
    ) {

        auto* slot=find(ticket);

        if (
            !model_ ||
            !slot ||
            slot->session->length()!=position
        ) {

            throw std::invalid_argument(
                "Invalid resident session ticket or position"
            );
        }

        return *slot->session;
    }

    const core::MemoryBudget budget_;
    const protocol::ModelDigest pin_;
    const std::uint64_t epoch_;

    std::unique_ptr<core::ModelPartition> model_;

    std::size_t resident_bytes_=0;
    std::uint64_t next_serial_=1;

    // Destroy session caches before model weights.
    std::array<Slot,maximum_sessions> slots_{};
};

} // namespace brainkoala::distributed::resident
