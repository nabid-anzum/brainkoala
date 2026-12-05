#include "brainkoala/core/backend.hpp"
#include "brainkoala/accounting/credits.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <utility>

using brainkoala::core::Matrix;
using brainkoala::core::ComputeBackend;
using brainkoala::core::PortableCpuBackend;
using brainkoala::accounting::CreditAmount;
using brainkoala::accounting::TokenUsage;

namespace {

constexpr std::size_t budget = 1024 * 1024;

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template<typename Exception, typename Function>
void expect_exception(Function&& function) {
    try {
        function();
    } catch (const Exception&) {
        return;
    }

    throw std::runtime_error(
        "Expected exception was not raised"
    );
}

void test_matrix() {
    Matrix matrix(2, 3, budget);

    require(matrix.rows() == 2, "Incorrect rows");
    require(matrix.columns() == 3, "Incorrect columns");

    require(
        matrix.bytes() == 6 * sizeof(float),
        "Incorrect memory accounting"
    );

    require(
        matrix.at(0, 0) == 0.0F,
        "Matrix not initialized to zero"
    );

    matrix.at(1, 2) = 7.5F;

    const Matrix& view = matrix;

    require(
        view.at(1, 2) == 7.5F,
        "Matrix value mismatch"
    );

    Matrix moved(std::move(matrix));

    require(moved.at(1, 2) == 7.5F, "Move failed");
    require(matrix.rows() == 0, "Invalid moved state");
}

void test_bounds() {
    expect_exception<std::invalid_argument>([] {
        Matrix invalid(0, 2, budget);
    });

    expect_exception<std::length_error>([] {
        Matrix invalid(
            std::numeric_limits<std::size_t>::max(),
            2,
            budget
        );
    });

    expect_exception<std::length_error>([] {
        Matrix invalid(2, 2, 15);
    });

    Matrix matrix(2, 2, budget);

    expect_exception<std::out_of_range>([&] {
        (void)matrix.at(2, 0);
    });

    expect_exception<std::out_of_range>([&] {
        (void)matrix.at(0, 2);
    });
}

void test_backend() {
    PortableCpuBackend implementation;
    const ComputeBackend& backend = implementation;

    require(
        backend.id() == "portable-cpu-fp32",
        "Incorrect backend identifier"
    );

    Matrix a(2, 3, budget);
    Matrix b(3, 2, budget);

    const std::array<float, 6> av{1, 2, 3, 4, 5, 6};
    const std::array<float, 6> bv{7, 8, 9, 10, 11, 12};

    std::copy(av.begin(), av.end(), a.values().begin());
    std::copy(bv.begin(), bv.end(), b.values().begin());

    const auto c = backend.matmul(a, b, budget);

    require(
        c.rows() == 2 && c.columns() == 2,
        "Incorrect output dimensions"
    );

    require(std::abs(c.at(0, 0) - 58.0F) < 1e-6F,
            "Incorrect multiplication result");

    require(std::abs(c.at(0, 1) - 64.0F) < 1e-6F,
            "Incorrect multiplication result");

    require(std::abs(c.at(1, 0) - 139.0F) < 1e-6F,
            "Incorrect multiplication result");

    require(std::abs(c.at(1, 1) - 154.0F) < 1e-6F,
            "Incorrect multiplication result");

    expect_exception<std::invalid_argument>([&] {
        (void)backend.matmul(a, a, budget);
    });

    expect_exception<std::length_error>([&] {
        (void)backend.matmul(a, b, 15);
    });
}

void test_credits() {
    const CreditAmount balance(1000);

    const auto increased = balance.add(CreditAmount(250));

    require(
        increased.units() == 1250,
        "Incorrect credit addition"
    );

    const auto remaining =
        increased.subtract(CreditAmount(300));

    require(
        remaining.units() == 950,
        "Incorrect credit deduction"
    );

    expect_exception<std::invalid_argument>([] {
        (void)CreditAmount(-1);
    });

    expect_exception<std::underflow_error>([&] {
        (void)balance.subtract(CreditAmount(1001));
    });

    expect_exception<std::overflow_error>([] {
        const CreditAmount maximum(
            std::numeric_limits<std::int64_t>::max()
        );

        (void)maximum.add(CreditAmount(1));
    });

    require(
        balance.subtract(balance).units() == 0,
        "Incorrect zero balance"
    );
}

void test_tokens() {
    const TokenUsage usage{1250, 750};

    require(usage.total() == 2000, "Incorrect token count");

    require(TokenUsage{}.total() == 0, "Incorrect empty usage");

    expect_exception<std::overflow_error>([] {
        const TokenUsage invalid{
            std::numeric_limits<std::uint64_t>::max(),
            1
        };

        (void)invalid.total();
    });
}

} // namespace

int main(int argc, char** argv) {
    try {
        require(argc == 2, "Expected test case name");

        const std::string_view name(argv[1]);

        if (name == "matrix") {
            test_matrix();
        } else if (name == "bounds") {
            test_bounds();
        } else if (name == "backend") {
            test_backend();
        } else if (name == "credits") {
            test_credits();
        } else if (name == "tokens") {
            test_tokens();
        } else {
            throw std::invalid_argument("Unknown test case");
        }

        std::cout << "PASS: " << name << '\n';
        return 0;

    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
