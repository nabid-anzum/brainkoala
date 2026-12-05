#include "brainkoala/core/model.hpp"
#include "brainkoala/core/ops.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <utility>

namespace brainkoala::core {

namespace {

void validate_tensor(
    const Tensor& tensor,
    std::initializer_list<std::size_t> dimensions
) {
    const auto& shape = tensor.shape();

    if (shape.rank() != dimensions.size()) {
        throw std::invalid_argument(
            "Model weight rank mismatch"
        );
    }

    std::size_t axis = 0;

    for (const auto dimension : dimensions) {
        if (shape.dimension(axis++) != dimension) {
            throw std::invalid_argument(
                "Model weight shape mismatch"
            );
        }
    }

    for (const float value : tensor.values()) {
        if (!std::isfinite(value)) {
            throw std::invalid_argument(
                "Nonfinite model weight"
            );
        }
    }
}

} // namespace

ModelPartition::Session::Session(
    std::shared_ptr<const Identity> identity,
    const DecoderConfig& config,
    std::size_t layers,
    std::size_t capacity,
    const MemoryBudget& budget
)
    : identity_(std::move(identity)),
      capacity_(capacity) {

    caches_.reserve(layers);

    for (std::size_t i = 0; i < layers; ++i) {
        caches_.push_back(
            std::make_unique<KVCache>(
                capacity,
                config.kv_heads,
                config.head_dimension,
                budget
            )
        );
    }
}

std::size_t
ModelPartition::Session::capacity() const noexcept {
    return capacity_;
}

std::size_t
ModelPartition::Session::length() const noexcept {
    return length_;
}

const KVCache&
ModelPartition::Session::cache(
    std::size_t local_layer
) const {
    return *caches_.at(local_layer);
}

void ModelPartition::Session::rollback(
    std::size_t length
) {
    if (length > length_) {
        throw std::out_of_range(
            "Invalid model session rollback position"
        );
    }

    for (const auto& cache : caches_) {
        if (cache->length() < length) {
            throw std::logic_error(
                "Inconsistent layer cache state"
            );
        }
    }

    for (auto& cache : caches_) {
        cache->rollback(length);
    }

    length_ = length;
}

void ModelPartition::Session::clear() {
    rollback(0);
}

ModelPartition::ModelPartition(
    ModelConfig config,
    std::size_t first_layer,
    std::vector<DecoderWeights> layers,
    std::optional<Tensor> embeddings,
    std::optional<Tensor> final_norm,
    std::optional<Tensor> output_weight,
    const MemoryBudget& budget
)
    : config_(config),
      first_layer_(first_layer),
      budget_(budget),
      identity_(std::make_shared<const Identity>()),
      embeddings_(std::move(embeddings)),
      final_norm_(std::move(final_norm)),
      output_weight_(std::move(output_weight)) {

    const auto& c = config_;

    if (c.vocabulary_size == 0 ||
        c.layer_count == 0 ||
        c.max_context == 0 ||
        c.decoder.hidden_size == 0 ||
        first_layer_ >= c.layer_count ||
        layers.empty() ||
        layers.size() > c.layer_count - first_layer_) {
        throw std::invalid_argument(
            "Invalid model partition configuration"
        );
    }

    if (static_cast<std::uint64_t>(
            c.vocabulary_size - 1
        ) > std::numeric_limits<std::uint32_t>::max()) {
        throw std::length_error(
            "Vocabulary exceeds token identifier range"
        );
    }

    const bool first = first_layer_ == 0;

    const bool last =
        first_layer_ + layers.size() == c.layer_count;

    const bool need_embeddings =
        first || (last && c.tied_embeddings);

    if (embeddings_.has_value() != need_embeddings ||
        final_norm_.has_value() != last ||
        output_weight_.has_value() !=
            (last && !c.tied_embeddings)) {
        throw std::invalid_argument(
            "Incorrect partition weight ownership"
        );
    }

    if (embeddings_) {
        validate_tensor(
            *embeddings_,
            {
                c.vocabulary_size,
                c.decoder.hidden_size
            }
        );
    }

    if (final_norm_) {
        validate_tensor(
            *final_norm_,
            {c.decoder.hidden_size}
        );
    }

    if (output_weight_) {
        validate_tensor(
            *output_weight_,
            {
                c.vocabulary_size,
                c.decoder.hidden_size
            }
        );
    }

    layers_.reserve(layers.size());

    for (auto& weights : layers) {
        layers_.push_back(
            std::make_unique<DecoderLayer>(
                c.decoder,
                std::move(weights)
            )
        );
    }
}

std::size_t
ModelPartition::first_layer() const noexcept {
    return first_layer_;
}

std::size_t
ModelPartition::end_layer() const noexcept {
    return first_layer_ + layers_.size();
}

bool ModelPartition::is_first() const noexcept {
    return first_layer_ == 0;
}

bool ModelPartition::is_last() const noexcept {
    return end_layer() == config_.layer_count;
}

ModelPartition::Session
ModelPartition::create_session(
    std::size_t capacity
) const {
    if (capacity == 0 ||
        capacity > config_.max_context) {
        throw std::invalid_argument(
            "Unsupported session capacity"
        );
    }

    return Session(
        identity_,
        config_.decoder,
        layers_.size(),
        capacity,
        budget_
    );
}

void ModelPartition::validate_session(
    const Session& session,
    std::size_t tokens
) const {
    if (session.identity_.get() != identity_.get()) {
        throw std::invalid_argument(
            "Session belongs to another partition"
        );
    }

    if (tokens == 0) {
        throw std::invalid_argument(
            "Empty model input"
        );
    }

    if (tokens > session.capacity_ - session.length_) {
        throw std::length_error(
            "Session context capacity exceeded"
        );
    }

    for (const auto& cache : session.caches_) {
        if (cache->length() != session.length_) {
            throw std::logic_error(
                "Inconsistent model session cache"
            );
        }
    }
}

Tensor ModelPartition::forward_tokens(
    std::span<const std::uint32_t> tokens,
    Session& session
) const {
    if (!is_first()) {
        throw std::logic_error(
            "Only the first partition accepts token IDs"
        );
    }

    validate_session(session, tokens.size());

    for (const auto token : tokens) {
        if (static_cast<std::size_t>(token) >=
            config_.vocabulary_size) {
            throw std::out_of_range(
                "Token identifier outside vocabulary"
            );
        }
    }

    const auto width = config_.decoder.hidden_size;

    Tensor hidden(
        std::array<std::size_t, 2>{
            tokens.size(), width
        },
        budget_
    );

    const auto table = embeddings_->values();
    auto destination = hidden.values();

    for (std::size_t i = 0; i < tokens.size(); ++i) {
        const auto offset =
            static_cast<std::size_t>(tokens[i]) * width;

        std::copy_n(
            table.data() + offset,
            width,
            destination.data() + i * width
        );
    }

    return execute(hidden, session);
}

Tensor ModelPartition::forward_hidden(
    const Tensor& hidden,
    Session& session
) const {
    if (is_first()) {
        throw std::logic_error(
            "First partition requires token IDs"
        );
    }

    if (hidden.shape().rank() != 2 ||
        hidden.shape().dimension(1) !=
            config_.decoder.hidden_size) {
        throw std::invalid_argument(
            "Incorrect partition input shape"
        );
    }

    validate_session(
        session,
        hidden.shape().dimension(0)
    );

    return execute(hidden, session);
}

Tensor ModelPartition::execute(
    const Tensor& hidden,
    Session& session
) const {
    const auto prefix = session.length_;

    const auto tokens =
        hidden.shape().dimension(0);

    try {
        std::optional<Tensor> current;

        for (std::size_t i = 0;
             i < layers_.size(); ++i) {

            const Tensor& input =
                current ? *current : hidden;

            auto next = layers_[i]->forward(
                input,
                *session.caches_[i],
                budget_
            );

            current.emplace(std::move(next));
        }

        if (is_last()) {
            const auto normalized = ops::rms_norm(
                *current,
                *final_norm_,
                config_.decoder.rms_epsilon,
                budget_
            );

            const Tensor& projection =
                config_.tied_embeddings
                    ? *embeddings_
                    : *output_weight_;

            auto logits = linear(
                normalized,
                projection,
                budget_
            );

            session.length_ = prefix + tokens;

            return logits;
        }

        session.length_ = prefix + tokens;

        return std::move(*current);

    } catch (...) {
        // Restore every layer owned by this partition,
        // including layers completed before a later
        // decoder or output projection failed.
        session.rollback(prefix);
        throw;
    }
}

} // namespace brainkoala::core
