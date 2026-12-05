#include "brainkoala/core/attention.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <future>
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
    require(
        std::abs(
            static_cast<double>(actual) - expected
        ) <= 1e-5,
        "Attention numerical mismatch"
    );
}

template<class Exception, class Function>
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
        "Test tensor shape mismatch"
    );

    std::copy(
        values.begin(),
        values.end(),
        result.values().begin()
    );

    return result;
}

Tensor token_slice(
    const Tensor& input,
    std::size_t position,
    const MemoryBudget& budget
) {
    const auto heads = input.shape().dimension(1);
    const auto width = input.shape().dimension(2);
    const auto stride = heads * width;

    require(
        position < input.shape().dimension(0),
        "Invalid token slice"
    );

    Tensor result(
        std::array<std::size_t, 3>{1, heads, width},
        budget
    );

    const auto source =
        input.values().subspan(
            position * stride, stride
        );

    std::copy(
        source.begin(),
        source.end(),
        result.values().begin()
    );

    return result;
}

void test_causal() {
    const MemoryBudget budget(4096);
    KVCache cache(2, 1, 1, budget);

    const auto q =
        make_tensor({2, 2, 1}, {0, 0, 0, 0}, budget);

    const auto k =
        make_tensor({2, 1, 1}, {0, 0}, budget);

    const auto v =
        make_tensor({2, 1, 1}, {2, 6}, budget);

    const auto result =
        causal_attention(q, k, v, cache, budget);

    near(result.values()[0], 2.0);
    near(result.values()[1], 2.0);
    near(result.values()[2], 4.0);
    near(result.values()[3], 4.0);

    require(cache.length() == 2, "Incorrect cache length");
    require(cache.keys().size() == 2, "Incorrect cache prefix");
}

void test_grouped() {
    const MemoryBudget budget(4096);
    KVCache cache(1, 2, 2, budget);

    const auto q = make_tensor(
        {1, 4, 2},
        {0, 0, 0, 0, 0, 0, 0, 0},
        budget
    );

    const auto k =
        make_tensor({1, 2, 2}, {0, 0, 0, 0}, budget);

    const auto v =
        make_tensor({1, 2, 2}, {1, 2, 9, 10}, budget);

    const auto result =
        causal_attention(q, k, v, cache, budget);

    const std::array<float, 8> expected{
        1, 2, 1, 2, 9, 10, 9, 10
    };

    for (std::size_t i = 0;
         i < expected.size(); ++i) {
        near(result.values()[i], expected[i]);
    }
}

void test_numeric() {
    const MemoryBudget budget(4096);
    KVCache cache(2, 1, 2, budget);

    const auto q =
        make_tensor({2, 1, 2}, {1, 1, 1, 1}, budget);

    const auto k =
        make_tensor({2, 1, 2}, {0, 0, 1, 1}, budget);

    const auto v =
        make_tensor({2, 1, 2}, {2, 4, 6, 8}, budget);

    const auto result =
        causal_attention(q, k, v, cache, budget);

    const double exponential = std::exp(std::sqrt(2.0));
    const double weight = exponential / (1.0 + exponential);

    near(result.values()[0], 2.0);
    near(result.values()[1], 4.0);
    near(result.values()[2], 2.0 + 4.0 * weight);
    near(result.values()[3], 4.0 + 4.0 * weight);

    KVCache extreme_cache(2, 1, 1, budget);

    const auto eq =
        make_tensor({2, 1, 1}, {1000, 1000}, budget);

    const auto ek =
        make_tensor({2, 1, 1}, {-1000, 1000}, budget);

    const auto ev =
        make_tensor({2, 1, 1}, {-3, 7}, budget);

    const auto extreme =
        causal_attention(
            eq, ek, ev, extreme_cache, budget
        );

    near(extreme.values()[0], -3.0);
    near(extreme.values()[1], 7.0);
}

void test_incremental() {
    const MemoryBudget budget(16384);

    KVCache full_cache(3, 2, 2, budget);
    KVCache incremental_cache(3, 2, 2, budget);

    const auto q = make_tensor(
        {3, 4, 2},
        {
            1, 2, 2, 1, 0, 1, 1, 0,
            1, -1, 2, -2, 0, 2, 2, 0,
            3, 1, -1, 2, 1, 3, 2, -1
        },
        budget
    );

    const auto k = make_tensor(
        {3, 2, 2},
        {
            1, 0, 0, 1,
            1, 1, -1, 1,
            2, 1, 1, 2
        },
        budget
    );

    const auto v = make_tensor(
        {3, 2, 2},
        {
            1, 2, 3, 4,
            5, 6, 7, 8,
            9, 10, 11, 12
        },
        budget
    );

    const auto full =
        causal_attention(q, k, v, full_cache, budget);

    for (std::size_t t = 0; t < 3; ++t) {

        const auto qt = token_slice(q, t, budget);
        const auto kt = token_slice(k, t, budget);
        const auto vt = token_slice(v, t, budget);

        const auto incremental =
            causal_attention(
                qt, kt, vt, incremental_cache, budget
            );

        for (std::size_t i = 0;
             i < incremental.values().size(); ++i) {

            near(
                incremental.values()[i],
                full.values()[t * 8 + i]
            );
        }
    }

    require(
        full_cache.length() == incremental_cache.length(),
        "Incremental cache length mismatch"
    );

    require(
        std::equal(
            full_cache.keys().begin(),
            full_cache.keys().end(),
            incremental_cache.keys().begin()
        ),
        "Incremental key cache mismatch"
    );

    require(
        std::equal(
            full_cache.values().begin(),
            full_cache.values().end(),
            incremental_cache.values().begin()
        ),
        "Incremental value cache mismatch"
    );
}

void test_restore() {
    const MemoryBudget budget(4096);

    KVCache original(3, 1, 1, budget);
    KVCache replacement(3, 1, 1, budget);

    const auto keys =
        make_tensor({2, 1, 1}, {0, 0}, budget);

    const auto values =
        make_tensor({2, 1, 1}, {2, 6}, budget);

    original.append(keys, values);

    Tensor saved_keys(
        std::array<std::size_t, 3>{2, 1, 1},
        budget
    );

    Tensor saved_values(
        std::array<std::size_t, 3>{2, 1, 1},
        budget
    );

    std::copy(
        original.keys().begin(),
        original.keys().end(),
        saved_keys.values().begin()
    );

    std::copy(
        original.values().begin(),
        original.values().end(),
        saved_values.values().begin()
    );

    replacement.append(saved_keys, saved_values);

    const auto q =
        make_tensor({1, 1, 1}, {0}, budget);

    const auto k =
        make_tensor({1, 1, 1}, {0}, budget);

    const auto v =
        make_tensor({1, 1, 1}, {14}, budget);

    const auto restored =
        causal_attention(
            q, k, v, replacement, budget
        );

    near(restored.values()[0], 22.0 / 3.0);

    original.rollback(1);

    require(
        original.length() == 1,
        "Rollback position incorrect"
    );

    const auto resumed =
        causal_attention(
            q, k, v, original, budget
        );

    near(resumed.values()[0], 8.0);

    require(
        replacement.length() == 3,
        "Original mutation affected replacement cache"
    );

    expect_exception<std::out_of_range>([&] {
        original.rollback(3);
    });

    original.clear();

    require(original.length() == 0, "Cache clear failed");
    require(original.keys().empty(), "Cache prefix not empty");

    const auto fresh =
        causal_attention(
            q, k, v, original, budget
        );

    near(fresh.values()[0], 14.0);
}

void test_guards() {
    const MemoryBudget budget(4096);
    KVCache cache(1, 2, 1, budget);

    auto q =
        make_tensor({1, 4, 1}, {0, 0, 0, 0}, budget);

    const auto k =
        make_tensor({1, 2, 1}, {0, 0}, budget);

    auto v =
        make_tensor({1, 2, 1}, {2, 3}, budget);

    const auto invalid_heads =
        make_tensor({1, 3, 1}, {0, 0, 0}, budget);

    expect_exception<std::invalid_argument>([&] {
        (void)causal_attention(
            invalid_heads, k, v, cache, budget
        );
    });

    q.values()[0] =
        std::numeric_limits<float>::quiet_NaN();

    expect_exception<std::invalid_argument>([&] {
        (void)causal_attention(q, k, v, cache, budget);
    });

    q.values()[0] = 0.0F;

    v.values()[0] =
        std::numeric_limits<float>::infinity();

    expect_exception<std::invalid_argument>([&] {
        (void)causal_attention(q, k, v, cache, budget);
    });

    require(cache.length() == 0, "Invalid input mutated cache");

    v.values()[0] = 2.0F;

    const auto result =
        causal_attention(q, k, v, cache, budget);

    near(result.values()[0], 2.0);

    expect_exception<std::length_error>([&] {
        (void)causal_attention(q, k, v, cache, budget);
    });

    require(cache.length() == 1, "Rejected append mutated cache");
    near(cache.values()[0], 2.0);
}

void test_budget() {
    const MemoryBudget budget(80);

    {
        KVCache cache(2, 1, 2, budget);

        require(
            budget.snapshot().used_bytes == 32,
            "Incorrect cache reservation"
        );

        const auto q =
            make_tensor({1, 1, 2}, {0, 0}, budget);

        const auto k =
            make_tensor({1, 1, 2}, {0, 0}, budget);

        const auto v =
            make_tensor({1, 1, 2}, {2, 4}, budget);

        require(
            budget.snapshot().used_bytes == 56,
            "Incorrect input allocation accounting"
        );

        {
            const auto result =
                causal_attention(q, k, v, cache, budget);

            near(result.values()[0], 2.0);

            require(
                budget.snapshot().used_bytes == 64,
                "Incorrect output reservation"
            );

            require(
                budget.snapshot().peak_bytes == 80,
                "Attention scratch memory not accounted"
            );
        }

        cache.clear();

        require(
            budget.snapshot().used_bytes == 56,
            "Unexpected fixed-cache reservation change"
        );
    }

    require(
        budget.snapshot().used_bytes == 0,
        "Cache destruction leaked memory"
    );

    const MemoryBudget constructor_budget(16);

    expect_exception<std::length_error>([&] {
        const KVCache rejected(
            2, 1, 2, constructor_budget
        );
        (void)rejected;
    });

    require(
        constructor_budget.snapshot().used_bytes == 0,
        "Partial cache construction leaked memory"
    );

    const MemoryBudget tight(64);

    KVCache cache(2, 1, 2, tight);

    const auto q =
        make_tensor({1, 1, 2}, {0, 0}, tight);

    const auto k =
        make_tensor({1, 1, 2}, {0, 0}, tight);

    const auto v =
        make_tensor({1, 1, 2}, {2, 4}, tight);

    expect_exception<std::length_error>([&] {
        (void)causal_attention(q, k, v, cache, tight);
    });

    require(cache.length() == 0, "Budget failure mutated cache");

    require(
        tight.snapshot().used_bytes == 56,
        "Budget failure leaked memory"
    );
}

void test_isolation() {
    const MemoryBudget budget(4096);

    auto run_session = [&budget](float value) {
        KVCache cache(2, 1, 1, budget);

        const auto q =
            make_tensor({1, 1, 1}, {0}, budget);

        const auto k =
            make_tensor({1, 1, 1}, {0}, budget);

        const auto v =
            make_tensor({1, 1, 1}, {value}, budget);

        const auto first =
            causal_attention(q, k, v, cache, budget);

        const auto second =
            causal_attention(q, k, v, cache, budget);

        near(first.values()[0], value);
        near(second.values()[0], value);

        require(cache.length() == 2, "Session cache corrupted");

        return second.values()[0];
    };

    auto first = std::async(
        std::launch::async, run_session, 3.0F
    );

    auto second = std::async(
        std::launch::async, run_session, 99.0F
    );

    near(first.get(), 3.0);
    near(second.get(), 99.0);

    require(
        budget.snapshot().used_bytes == 0,
        "Concurrent sessions leaked memory"
    );
}

} // namespace

int main(int argc, char** argv) {
    try {
        require(argc == 2, "Expected test name");

        const std::string_view name(argv[1]);

        if (name == "causal") {
            test_causal();
        } else if (name == "grouped") {
            test_grouped();
        } else if (name == "numeric") {
            test_numeric();
        } else if (name == "incremental") {
            test_incremental();
        } else if (name == "restore") {
            test_restore();
        } else if (name == "guards") {
            test_guards();
        } else if (name == "budget") {
            test_budget();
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
