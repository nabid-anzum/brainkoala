#include "brainkoala/core/decoder.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <future>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <utility>

using namespace brainkoala::core;

namespace {

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void near(float actual, double expected) {
    require(
        std::abs(
            static_cast<double>(actual) - expected
        ) <= 2e-5,
        "Decoder numerical mismatch"
    );
}

template<class Exception, class Function>
void expect_exception(Function&& function) {
    try {
        function();
    } catch (const Exception&) {
        return;
    }

    throw std::runtime_error("Expected exception missing");
}

Tensor make_tensor(
    std::initializer_list<std::size_t> dimensions,
    std::initializer_list<float> values,
    const MemoryBudget& budget
) {
    Tensor result(
        std::span<const std::size_t>(
            dimensions.begin(), dimensions.size()
        ),
        budget
    );

    require(
        result.values().size() == values.size(),
        "Invalid fixture size"
    );

    std::copy(
        values.begin(),
        values.end(),
        result.values().begin()
    );

    return result;
}

DecoderConfig config() {
    return {4, 3, 2, 1, 2, 0.125, 10000.0};
}

DecoderWeights fixture_weights(
    const MemoryBudget& b
) {
    return {
        make_tensor({4}, {1,.5F,1.5F,1}, b),

        make_tensor(
            {4,4},
            {
                .5F,0,.25F,0,
                0,.5F,0,-.25F,
                .25F,.25F,0,0,
                0,0,.5F,.5F
            }, b
        ),

        make_tensor(
            {2,4},
            {.5F,0,.5F,0, 0,.5F,0,.5F}, b
        ),

        make_tensor(
            {2,4},
            {.5F,0,0,.5F, 0,.5F,.5F,0}, b
        ),

        make_tensor(
            {4,4},
            {
                .5F,0,.25F,0,
                0,.5F,0,.25F,
                .25F,0,.5F,0,
                0,.25F,0,.5F
            }, b
        ),

        make_tensor({4}, {.5F,1,1,1.5F}, b),

        make_tensor(
            {3,4},
            {
                .5F,0,.25F,0,
                0,.5F,0,.25F,
                .25F,.25F,.25F,.25F
            }, b
        ),

        make_tensor(
            {3,4},
            {
                0,.5F,0,.25F,
                .5F,0,.25F,0,
                .5F,-.5F,.25F,-.25F
            }, b
        ),

        make_tensor(
            {4,3},
            {
                .5F,0,.25F,
                0,.5F,.25F,
                .25F,0,.5F,
                0,.25F,.5F
            }, b
        )
    };
}

DecoderLayer fixture(const MemoryBudget& b) {
    return DecoderLayer(config(), fixture_weights(b));
}

DecoderLayer zero_layer(const MemoryBudget& b) {
    auto c = config();
    c.intermediate_size = 64;

    auto zeros = [&b](
        std::size_t rows,
        std::size_t columns
    ) {
        return Tensor(
            std::array<std::size_t, 2>{rows, columns},
            b
        );
    };

    return DecoderLayer(
        c,
        DecoderWeights{
            Tensor(std::array<std::size_t,1>{4}, b),
            zeros(4,4),
            zeros(2,4),
            zeros(2,4),
            zeros(4,4),
            Tensor(std::array<std::size_t,1>{4}, b),
            zeros(64,4),
            zeros(64,4),
            zeros(4,64)
        }
    );
}

Tensor sample(const MemoryBudget& b) {
    return make_tensor(
        {2,4},
        {1,2,-1,.5F, -.5F,1,2,-1},
        b
    );
}

Tensor slice(
    const Tensor& input,
    std::size_t row,
    const MemoryBudget& b
) {
    require(
        row < input.shape().dimension(0),
        "Invalid fixture row"
    );

    Tensor result(
        std::array<std::size_t,2>{1,4}, b
    );

    const auto source =
        input.values().subspan(row * 4, 4);

    std::copy(
        source.begin(),
        source.end(),
        result.values().begin()
    );

    return result;
}

void test_linear() {
    const MemoryBudget b(1024);

    const auto input = make_tensor(
        {2,3}, {1,2,3,-1,0,2}, b
    );

    const auto weight = make_tensor(
        {2,3}, {1,0,-1,2,1,0}, b
    );

    const auto result = linear(input, weight, b);

    near(result.values()[0], -2);
    near(result.values()[1], 4);
    near(result.values()[2], -3);
    near(result.values()[3], -2);

    require(
        result.shape().dimension(0) == 2 &&
        result.shape().dimension(1) == 2,
        "Incorrect linear shape"
    );
}

void test_reference() {
    const MemoryBudget b(32768);
    const auto layer = fixture(b);
    KVCache cache(2,1,2,b);

    const auto input = sample(b);

    const auto output =
        layer.forward(input, cache, b);

    // Independent scalar double-precision reference:
    // RMSNorm, matrix projections, explicit causal
    // softmax attention, RoPE and SwiGLU.
    const std::array<double,8> expected{
         1.4199175915032236,
         1.8536248706960985,
        -0.6512004725345400,
         0.2769780324670844,
        -0.4451618576355601,
         1.4201143435855340,
         2.0619257758758636,
        -0.6295548001051661
    };

    for (std::size_t i = 0; i < expected.size(); ++i) {
        near(output.values()[i], expected[i]);
    }

    const std::array<double,4> expected_keys{
        -0.1924500897298752,
         0.5773502691896257,
         0.6818473027592762,
         0.7057246054112488
    };

    const std::array<double,4> expected_values{
         0.5773502691896257,
        -0.1924500897298752,
        -0.5773502691896257,
         1.3471506281091268
    };

    require(cache.length() == 2, "Wrong cache length");

    for (std::size_t i = 0; i < 4; ++i) {
        near(cache.keys()[i], expected_keys[i]);
        near(cache.values()[i], expected_values[i]);
    }
}

void test_incremental() {
    const MemoryBudget b(32768);
    const auto layer = fixture(b);
    const auto input = sample(b);

    KVCache full_cache(2,1,2,b);
    KVCache incremental_cache(2,1,2,b);

    const auto full =
        layer.forward(input, full_cache, b);

    for (std::size_t row = 0; row < 2; ++row) {
        const auto token = slice(input, row, b);

        const auto output =
            layer.forward(token, incremental_cache, b);

        for (std::size_t i = 0; i < 4; ++i) {
            near(
                output.values()[i],
                full.values()[row * 4 + i]
            );
        }
    }

    require(
        full_cache.length() == incremental_cache.length(),
        "Incremental cache length mismatch"
    );

    for (std::size_t i = 0; i < full_cache.keys().size(); ++i) {
        near(
            incremental_cache.keys()[i],
            full_cache.keys()[i]
        );

        near(
            incremental_cache.values()[i],
            full_cache.values()[i]
        );
    }
}

void test_rollback() {
    const MemoryBudget b(32768);
    const auto layer = zero_layer(b);

    KVCache cache(3,1,2,b);

    const auto input =
        make_tensor({1,4}, {1,2,3,4}, b);

    const auto first = layer.forward(input, cache, b);

    require(cache.length() == 1, "Initial execution failed");
    near(first.values()[0], 1.0);

    const std::array<float,2> saved_keys{
        cache.keys()[0], cache.keys()[1]
    };

    const std::array<float,2> saved_values{
        cache.values()[0], cache.values()[1]
    };

    // Attention fits within this execution budget.
    // The following 64-element FFN projection does not.
    const MemoryBudget tight(96);

    expect_exception<std::length_error>([&] {
        (void)layer.forward(input, cache, tight);
    });

    require(
        tight.snapshot().peak_bytes == 80,
        "Unexpected failure boundary"
    );

    require(
        tight.snapshot().used_bytes == 0,
        "Failed decoder leaked reservations"
    );

    require(
        cache.length() == 1,
        "Failed decoder advanced cache"
    );

    for (std::size_t i = 0; i < 2; ++i) {
        near(cache.keys()[i], saved_keys[i]);
        near(cache.values()[i], saved_values[i]);
    }

    const auto resumed = layer.forward(input, cache, b);

    require(cache.length() == 2, "Decoder recovery failed");
    near(resumed.values()[0], 1.0);
}

void test_guards() {
    const MemoryBudget b(32768);

    auto invalid = config();
    invalid.kv_heads = 0;

    expect_exception<std::invalid_argument>([&] {
        const DecoderLayer rejected(
            invalid, fixture_weights(b)
        );
        (void)rejected;
    });

    {
        auto weights = fixture_weights(b);
        weights.query.values()[0] =
            std::numeric_limits<float>::quiet_NaN();

        expect_exception<std::invalid_argument>([&] {
            const DecoderLayer rejected(
                config(), std::move(weights)
            );
            (void)rejected;
        });
    }

    const auto layer = fixture(b);
    const auto input = sample(b);

    KVCache incompatible(2,2,2,b);

    expect_exception<std::invalid_argument>([&] {
        (void)layer.forward(input, incompatible, b);
    });

    KVCache too_small(1,1,2,b);

    expect_exception<std::length_error>([&] {
        (void)layer.forward(input, too_small, b);
    });

    require(too_small.length() == 0, "Rejected call mutated cache");

    auto bad_input =
        make_tensor({1,4}, {1,2,3,4}, b);

    bad_input.values()[0] =
        std::numeric_limits<float>::infinity();

    KVCache valid(2,1,2,b);

    expect_exception<std::invalid_argument>([&] {
        (void)layer.forward(bad_input, valid, b);
    });

    require(valid.length() == 0, "Nonfinite input mutated cache");
}

void test_memory() {
    const MemoryBudget b(32768);

    {
        const auto layer = fixture(b);
        KVCache cache(2,1,2,b);
        const auto input = sample(b);

        const auto before = b.snapshot().used_bytes;

        {
            const auto output =
                layer.forward(input, cache, b);

            require(
                b.snapshot().used_bytes ==
                    before + output.shape().bytes(),
                "Decoder temporary allocation leaked"
            );
        }

        require(
            b.snapshot().used_bytes == before,
            "Decoder output reservation leaked"
        );
    }

    require(
        b.snapshot().used_bytes == 0,
        "Decoder ownership leaked memory"
    );

    const auto input =
        make_tensor({1,1}, {1}, b);

    const auto weight =
        make_tensor({1,1}, {2}, b);

    const MemoryBudget tight(3);

    expect_exception<std::length_error>([&] {
        (void)linear(input, weight, tight);
    });

    require(tight.snapshot().used_bytes == 0,
            "Rejected projection leaked reservation");
}

void test_isolation() {
    const MemoryBudget b(65536);
    const auto layer = fixture(b);
    const auto input = sample(b);

    const auto a = slice(input, 0, b);
    const auto z = slice(input, 1, b);

    auto execute = [&layer, &b](const Tensor& token) {
        KVCache cache(2,1,2,b);

        const auto first =
            layer.forward(token, cache, b);

        const auto second =
            layer.forward(token, cache, b);

        require(cache.length() == 2, "Session cache corrupted");

        std::array<float,8> result{};

        for (std::size_t i = 0; i < 4; ++i) {
            result[i] = first.values()[i];
            result[i + 4] = second.values()[i];
        }

        return result;
    };

    const auto expected_a = execute(a);
    const auto expected_z = execute(z);

    auto fa = std::async(
        std::launch::async,
        [&] { return execute(a); }
    );

    auto fz = std::async(
        std::launch::async,
        [&] { return execute(z); }
    );

    const auto result_a = fa.get();
    const auto result_z = fz.get();

    for (std::size_t i = 0; i < 8; ++i) {
        near(result_a[i], expected_a[i]);
        near(result_z[i], expected_z[i]);
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        require(argc == 2, "Expected test name");
        const std::string_view name(argv[1]);

        if (name == "linear") {
            test_linear();
        } else if (name == "reference") {
            test_reference();
        } else if (name == "incremental") {
            test_incremental();
        } else if (name == "rollback") {
            test_rollback();
        } else if (name == "guards") {
            test_guards();
        } else if (name == "memory") {
            test_memory();
        } else if (name == "isolation") {
            test_isolation();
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
