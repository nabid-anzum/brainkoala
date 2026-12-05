#pragma once

#include "brainkoala/core/matrix.hpp"

#include <cstddef>
#include <string_view>

namespace brainkoala::core {

class ComputeBackend {
public:
    virtual ~ComputeBackend() = default;

    [[nodiscard]]
    virtual std::string_view id() const noexcept = 0;

    [[nodiscard]]
    virtual Matrix matmul(
        const Matrix& left,
        const Matrix& right,
        std::size_t max_output_bytes
    ) const = 0;
};

class PortableCpuBackend final : public ComputeBackend {
public:
    [[nodiscard]]
    std::string_view id() const noexcept override;

    [[nodiscard]]
    Matrix matmul(
        const Matrix& left,
        const Matrix& right,
        std::size_t max_output_bytes
    ) const override;
};

} // namespace brainkoala::core
