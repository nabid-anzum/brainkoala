#pragma once

#include "brainkoala/core/decoder.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace brainkoala::core {

struct ModelConfig final {
    DecoderConfig decoder;
    std::size_t vocabulary_size;
    std::size_t layer_count;
    std::size_t max_context;
    bool tied_embeddings;
};

// Owns only a contiguous range of decoder layers.
//
// First partition: token embeddings.
// Middle partitions: assigned decoder layers only.
// Last partition: final norm and vocabulary projection.
//
// A single partition may also own the complete model.
class ModelPartition final {
    struct Identity final {};

public:
    class Session final {
    public:
        Session(const Session&) = delete;
        Session& operator=(const Session&) = delete;
        Session(Session&&) = delete;
        Session& operator=(Session&&) = delete;

        [[nodiscard]]
        std::size_t capacity() const noexcept;

        [[nodiscard]]
        std::size_t length() const noexcept;

        [[nodiscard]]
        const KVCache& cache(
            std::size_t local_layer
        ) const;

        void rollback(std::size_t length);
        void clear();

    private:
        friend class ModelPartition;

        Session(
            std::shared_ptr<const Identity> identity,
            const DecoderConfig& config,
            std::size_t layers,
            std::size_t capacity,
            const MemoryBudget& budget
        );

        std::shared_ptr<const Identity> identity_;
        std::size_t capacity_;
        std::size_t length_ = 0;

        std::vector<std::unique_ptr<KVCache>> caches_;
    };

    ModelPartition(
        ModelConfig config,
        std::size_t first_layer,
        std::vector<DecoderWeights> layers,
        std::optional<Tensor> embeddings,
        std::optional<Tensor> final_norm,
        std::optional<Tensor> output_weight,
        const MemoryBudget& budget
    );

    ModelPartition(const ModelPartition&) = delete;
    ModelPartition& operator=(const ModelPartition&) = delete;
    ModelPartition(ModelPartition&&) = delete;
    ModelPartition& operator=(ModelPartition&&) = delete;

    [[nodiscard]]
    std::size_t first_layer() const noexcept;

    [[nodiscard]]
    std::size_t end_layer() const noexcept;

    [[nodiscard]]
    bool is_first() const noexcept;

    [[nodiscard]]
    bool is_last() const noexcept;

    [[nodiscard]]
    const ModelConfig& config() const noexcept {
        return config_;
    }

    [[nodiscard]]
    const MemoryBudget& memory_budget() const noexcept {
        return budget_;
    }

    [[nodiscard]]
    Session create_session(std::size_t capacity) const;

    // First partition only.
    [[nodiscard]]
    Tensor forward_tokens(
        std::span<const std::uint32_t> tokens,
        Session& session
    ) const;

    // Non-first partitions only.
    [[nodiscard]]
    Tensor forward_hidden(
        const Tensor& hidden,
        Session& session
    ) const;

private:
    void validate_session(
        const Session& session,
        std::size_t tokens
    ) const;

    [[nodiscard]]
    Tensor execute(
        const Tensor& hidden,
        Session& session
    ) const;

    const ModelConfig config_;
    const std::size_t first_layer_;
    const MemoryBudget budget_;

    const std::shared_ptr<const Identity> identity_;

    std::vector<std::unique_ptr<DecoderLayer>> layers_;

    const std::optional<Tensor> embeddings_;
    const std::optional<Tensor> final_norm_;
    const std::optional<Tensor> output_weight_;
};

} // namespace brainkoala::core
