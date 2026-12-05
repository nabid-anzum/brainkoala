#pragma once

#include "brainkoala/core/model.hpp"
#include "brainkoala/core/safetensors.hpp"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>

namespace brainkoala::core {

struct PretrainedConfig final {
    ModelConfig model;
    std::uint32_t bos_token_id;
    std::uint32_t eos_token_id;
    std::optional<std::uint32_t> pad_token_id;
};

// Supports a deliberately restricted, bias-free,
// unscaled-RoPE Llama-compatible architecture.
[[nodiscard]]
PretrainedConfig read_llama_config(
    const std::filesystem::path& path
);

// Validate the complete source inventory before
// loading any partition weight payload.
void validate_llama_inventory(
    const SafeTensorsReader& reader,
    const ModelConfig& config
);

// Loads only the requested contiguous layer range
// and its required endpoint tensors.
//
// Source files must already have been integrity
// verified by the trusted caller.
[[nodiscard]]
std::unique_ptr<ModelPartition> load_llama_partition(
    SafeTensorsReader& reader,
    const ModelConfig& config,
    std::size_t first_layer,
    std::size_t layer_count,
    const MemoryBudget& budget
);

} // namespace brainkoala::core
