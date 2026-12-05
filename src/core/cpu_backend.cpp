#include "brainkoala/core/backend.hpp"

#include <stdexcept>

namespace brainkoala::core {

std::string_view PortableCpuBackend::id() const noexcept {
    return "portable-cpu-fp32";
}

Matrix PortableCpuBackend::matmul(
    const Matrix& left,
    const Matrix& right,
    std::size_t max_output_bytes
) const {
    if (left.rows() == 0 ||
        left.columns() == 0 ||
        right.rows() == 0 ||
        right.columns() == 0 ||
        left.columns() != right.rows()) {
        throw std::invalid_argument(
            "Incompatible matrix dimensions"
        );
    }

    Matrix result(
        left.rows(),
        right.columns(),
        max_output_bytes
    );

    const auto a = left.values();
    const auto b = right.values();
    auto c = result.values();

    const auto m = left.rows();
    const auto n = right.columns();
    const auto k = left.columns();

    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t p = 0; p < k; ++p) {
            const float value = a[i * k + p];

            for (std::size_t j = 0; j < n; ++j) {
                c[i * n + j] += value * b[p * n + j];
            }
        }
    }

    return result;
}

} // namespace brainkoala::core
