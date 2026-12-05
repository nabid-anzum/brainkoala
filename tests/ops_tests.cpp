#include "brainkoala/core/ops.hpp"

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>

using namespace brainkoala::core;

namespace {

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void near(float actual, double expected) {
    const double error =
        std::abs(static_cast<double>(actual) - expected);

    require(error <= 1e-5, "Numerical mismatch");
}

template<class Exception, class Function>
void expect_exception(Function&& function) {
    try {
        function();
    } catch (const Exception&) {
        return;
    }

    throw std::runtime_error(
        "Expected exception not raised"
    );
}

Tensor make_tensor(
    std::initializer_list<std::size_t> dimensions,
    std::initializer_list<float> values,
    const MemoryBudget& budget
) {
    Tensor tensor(
        std::span<const std::size_t>(
            dimensions.begin(),
            dimensions.size()
        ),
        budget
    );

    require(
        tensor.values().size() == values.size(),
        "Test tensor shape mismatch"
    );

    std::copy(
        values.begin(),
        values.end(),
        tensor.values().begin()
    );

    return tensor;
}

void test_add() {
    const MemoryBudget budget(128);

    const auto a =
        make_tensor({3}, {1, -2, 3}, budget);

    const auto b =
        make_tensor({3}, {4, 5, -6}, budget);

    const auto result = ops::add(a, b, budget);

    near(result.values()[0], 5.0);
    near(result.values()[1], 3.0);
    near(result.values()[2], -3.0);

    near(a.values()[1], -2.0);

    require(
        budget.snapshot().used_bytes == 36,
        "Output not charged to shared budget"
    );
}

void test_rms() {
    const MemoryBudget budget(256);

    const auto input =
        make_tensor(
            {2, 2}, {3, 4, -3, -4}, budget
        );

    const auto scale =
        make_tensor({2}, {2, 0.5F}, budget);

    const auto result =
        ops::rms_norm(input, scale, 0.25, budget);

    const double denominator = std::sqrt(12.75);

    near(result.values()[0], 6.0 / denominator);
    near(result.values()[1], 2.0 / denominator);
    near(result.values()[2], -6.0 / denominator);
    near(result.values()[3], -2.0 / denominator);
}

void test_silu() {
    const MemoryBudget budget(128);

    const auto input =
        make_tensor(
            {5}, {-1000, -1, 0, 1, 1000}, budget
        );

    const auto result = ops::silu(input, budget);

    near(result.values()[0], 0.0);
    near(result.values()[1], -0.2689414214);
    near(result.values()[2], 0.0);
    near(result.values()[3], 0.7310585786);
    near(result.values()[4], 1000.0);
}

void test_gate() {
    const MemoryBudget budget(128);

    const auto gate =
        make_tensor({3}, {-1, 0, 1}, budget);

    const auto up =
        make_tensor({3}, {2, -3, 4}, budget);

    const auto result =
        ops::swiglu(gate, up, budget);

    near(result.values()[0], -0.5378828428);
    near(result.values()[1], 0.0);
    near(result.values()[2], 2.9242343144);
}

void test_softmax() {
    const MemoryBudget budget(256);

    const auto input = make_tensor(
        {3, 3},
        {
            1000, 1001, 1002,
            -2, -1, 0,
            -1000, 0, 1000
        },
        budget
    );

    const auto result =
        ops::softmax_last(input, budget);

    for (std::size_t row = 0; row < 2; ++row) {
        const auto base = row * 3;

        near(result.values()[base], 0.0900305732);
        near(result.values()[base + 1], 0.2447284711);
        near(result.values()[base + 2], 0.6652409558);

        near(
            result.values()[base] +
            result.values()[base + 1] +
            result.values()[base + 2],
            1.0
        );
    }

    near(result.values()[6], 0.0);
    near(result.values()[7], 0.0);
    near(result.values()[8], 1.0);
}

void test_rope() {
    const MemoryBudget budget(256);

    const auto input = make_tensor(
        {2, 2, 4},
        {
            1, 2, 3, 4,
            1, 2, 3, 4,
            1, 2, 3, 4,
            1, 2, 3, 4
        },
        budget
    );

    const auto result =
        ops::rope_llama(input, 0, 10000.0, budget);

    for (std::size_t i = 0; i < 8; ++i) {
        near(result.values()[i], input.values()[i]);
    }

    for (std::size_t base = 8; base < 16; base += 4) {
        near(result.values()[base], -1.9841106486);
        near(result.values()[base + 1], 1.9599006675);
        near(result.values()[base + 2], 2.4623779024);
        near(result.values()[base + 3], 4.0197996683);
    }

    const auto shifted =
        ops::rope_llama(input, 1, 10000.0, budget);

    near(shifted.values()[0], -1.9841106486);
}

void test_guards() {
    const MemoryBudget budget(256);

    auto input =
        make_tensor({2}, {1, 2}, budget);

    const auto wrong =
        make_tensor({3}, {1, 2, 3}, budget);

    const auto before =
        budget.snapshot().used_bytes;

    expect_exception<std::invalid_argument>([&] {
        (void)ops::add(input, wrong, budget);
    });

    expect_exception<std::invalid_argument>([&] {
        (void)ops::swiglu(input, wrong, budget);
    });

    expect_exception<std::invalid_argument>([&] {
        (void)ops::rms_norm(input, wrong, 1e-5, budget);
    });

    expect_exception<std::invalid_argument>([&] {
        (void)ops::rms_norm(input, input, 0.0, budget);
    });

    expect_exception<std::invalid_argument>([&] {
        (void)ops::rope_llama(input, 0, 10000.0, budget);
    });

    input.values()[0] =
        std::numeric_limits<float>::quiet_NaN();

    expect_exception<std::invalid_argument>([&] {
        (void)ops::softmax_last(input, budget);
    });

    require(
        budget.snapshot().used_bytes == before,
        "Failed operation leaked its reservation"
    );

    input.values()[0] =
        std::numeric_limits<float>::max();

    expect_exception<std::overflow_error>([&] {
        (void)ops::add(input, input, budget);
    });

    require(
        budget.snapshot().used_bytes == before,
        "Overflow leaked its reservation"
    );

    const MemoryBudget tight(4);

    expect_exception<std::length_error>([&] {
        (void)ops::silu(input, tight);
    });

    require(
        tight.snapshot().used_bytes == 0,
        "Rejected allocation changed budget"
    );

    const auto odd =
        make_tensor({1, 1, 3}, {1, 2, 3}, budget);

    expect_exception<std::invalid_argument>([&] {
        (void)ops::rope_llama(odd, 0, 10000.0, budget);
    });

    const auto valid =
        make_tensor({1, 1, 2}, {1, 2}, budget);

    expect_exception<std::length_error>([&] {
        (void)ops::rope_llama(
            valid,
            std::numeric_limits<std::uint64_t>::max(),
            10000.0,
            budget
        );
    });
}

} // namespace

int main(int argc, char** argv) {
    try {
        require(argc == 2, "Expected test name");

        const std::string_view name(argv[1]);

        if (name == "add") {
            test_add();
        } else if (name == "rms") {
            test_rms();
        } else if (name == "silu") {
            test_silu();
        } else if (name == "gate") {
            test_gate();
        } else if (name == "softmax") {
            test_softmax();
        } else if (name == "rope") {
            test_rope();
        } else if (name == "guards") {
            test_guards();
        } else {
            throw std::invalid_argument("Unknown test");
        }

        std::cout << "PASS: " << name << '\n';
        return 0;

    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
