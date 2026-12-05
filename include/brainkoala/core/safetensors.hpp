#pragma once

#include "brainkoala/core/tensor.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace brainkoala::core {

enum class WeightDType {
    f32,
    f16,
    bf16
};

struct TensorInfo final {
    WeightDType dtype;
    std::vector<std::size_t> shape;
    std::uint64_t begin;
    std::uint64_t end;
};

// Strict reader for the currently supported floating
// point subset of the SafeTensors format.
//
// Files must remain immutable for the reader's lifetime.
// Access to one reader must be serialized by its owner.
class SafeTensorsReader final {
public:
    using Entries = std::map<
        std::string,
        TensorInfo,
        std::less<>
    >;

    explicit SafeTensorsReader(
        const std::filesystem::path& path
    );

    SafeTensorsReader(const SafeTensorsReader&) = delete;
    SafeTensorsReader& operator=(
        const SafeTensorsReader&
    ) = delete;

    [[nodiscard]]
    const Entries& entries() const noexcept;

    [[nodiscard]]
    const TensorInfo& info(std::string_view name) const;

    // Expected dimensions are supplied by the model
    // loader, not inferred blindly from untrusted files.
    [[nodiscard]]
    Tensor load(
        std::string_view name,
        std::span<const std::size_t> expected_dimensions,
        const MemoryBudget& budget
    );

private:
    void read_exact(char* output, std::size_t bytes);

    std::ifstream file_;

    std::uint64_t data_start_ = 0;
    std::uint64_t file_size_ = 0;

    Entries entries_;
};

} // namespace brainkoala::core
