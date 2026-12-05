#include "brainkoala/core/model.hpp"

#include <array>
#include <cmath>
#include <future>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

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
        ) <= 5e-5,
        "Model numerical mismatch"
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

ModelConfig config(
    bool tied = true,
    std::size_t vocabulary = 5
) {
    return {
        {4, 3, 2, 1, 2, 0.125, 10000.0},
        vocabulary,
        3,
        8,
        tied
    };
}

Tensor weight(
    std::size_t rows,
    std::size_t columns,
    std::size_t seed,
    const MemoryBudget& b
) {
    Tensor result(
        std::array<std::size_t, 2>{rows, columns},
        b
    );

    for (std::size_t i = 0;
         i < result.values().size(); ++i) {

        const int value =
            static_cast<int>(
                (i * 7 + seed * 3) % 11
            ) - 5;

        result.values()[i] =
            static_cast<float>(value) * 0.125F;
    }

    return result;
}

Tensor scale(
    std::size_t seed,
    const MemoryBudget& b
) {
    Tensor result(
        std::array<std::size_t, 1>{4},
        b
    );

    for (std::size_t i = 0; i < 4; ++i) {
        result.values()[i] =
            1.0F + static_cast<float>(
                (i + seed) % 3
            ) * 0.125F;
    }

    return result;
}

DecoderWeights layer_weights(
    std::size_t layer,
    const MemoryBudget& b
) {
    const std::size_t s = 1 + 9 * layer;

    return {
        scale(s, b),
        weight(4, 4, s + 1, b),
        weight(2, 4, s + 2, b),
        weight(2, 4, s + 3, b),
        weight(4, 4, s + 4, b),
        scale(s + 5, b),
        weight(3, 4, s + 6, b),
        weight(3, 4, s + 7, b),
        weight(4, 3, s + 8, b)
    };
}

ModelPartition fixture(
    const MemoryBudget& b,
    std::size_t first = 0,
    std::size_t count = 3,
    bool tied = true,
    std::size_t vocabulary = 5
) {
    const auto c = config(tied, vocabulary);

    std::vector<DecoderWeights> layers;

    layers.reserve(count);

    for (std::size_t i = 0; i < count; ++i) {
        layers.push_back(
            layer_weights(first + i, b)
        );
    }

    std::optional<Tensor> embeddings;
    std::optional<Tensor> final_norm;
    std::optional<Tensor> output;

    const bool last =
        first + count == c.layer_count;

    if (first == 0 || (last && tied)) {
        embeddings.emplace(
            weight(vocabulary, 4, 11, b)
        );
    }

    if (last) {
        final_norm.emplace(scale(7, b));

        if (!tied) {
            output.emplace(
                weight(vocabulary, 4, 17, b)
            );
        }
    }

    return ModelPartition(
        c,
        first,
        std::move(layers),
        std::move(embeddings),
        std::move(final_norm),
        std::move(output),
        b
    );
}

constexpr std::array<std::uint32_t, 3>
    sample{0, 2, 1};

void equal_tensors(
    const Tensor& left,
    const Tensor& right
) {
    require(
        left.shape().rank() == right.shape().rank(),
        "Tensor rank mismatch"
    );

    for (std::size_t i = 0;
         i < left.shape().rank(); ++i) {
        require(
            left.shape().dimension(i) ==
                right.shape().dimension(i),
            "Tensor dimension mismatch"
        );
    }

    for (std::size_t i = 0;
         i < left.values().size(); ++i) {

        near(
            left.values()[i],
            right.values()[i]
        );
    }
}

void test_reference() {
    const MemoryBudget b(65536);

    const auto model = fixture(b);
    auto session = model.create_session(8);

    const auto logits =
        model.forward_tokens(sample, session);

    // Independent scalar double-precision reference
    // calculated using Python's standard math library.
    const std::array<double, 15> expected{
         0.541937314042,
        -0.119619037589,
        -0.295858512353,
         0.000361676874,
        -0.175877797890,

        -1.613808824155,
         0.301451651188,
         0.838005333360,
         0.344683522265,
         0.881237204437,

        -1.741364868420,
         0.289471861365,
        -0.056893489408,
         0.451287055410,
         0.104921704637
    };

    require(
        logits.shape().dimension(0) == 3 &&
        logits.shape().dimension(1) == 5,
        "Incorrect vocabulary output shape"
    );

    for (std::size_t i = 0; i < expected.size(); ++i) {
        near(logits.values()[i], expected[i]);
    }

    require(session.length() == 3, "Wrong session length");

    for (std::size_t i = 0; i < 3; ++i) {
        require(
            session.cache(i).length() == 3,
            "Layer cache not synchronized"
        );
    }
}

void test_untied() {
    const MemoryBudget b(65536);

    const auto model =
        fixture(b, 0, 3, false);

    auto session = model.create_session(8);

    const auto logits =
        model.forward_tokens(sample, session);

    const std::array<double, 15> expected{
         0.000361676874,
        -0.175877797890,
         0.114730505174,
        -0.055897083428,
         0.234711219636,

         0.344683522265,
         0.881237204437,
        -0.759647088329,
         0.924469075515,
        -0.716415217252,

         0.451287055410,
         0.104921704637,
         0.035632371668,
         0.266736898682,
         0.197447565713
    };

    for (std::size_t i = 0; i < expected.size(); ++i) {
        near(logits.values()[i], expected[i]);
    }
}

void test_incremental() {
    const MemoryBudget b(65536);
    const auto model = fixture(b);

    auto full_session = model.create_session(8);
    auto incremental_session = model.create_session(8);

    const auto full =
        model.forward_tokens(sample, full_session);

    for (std::size_t t = 0; t < sample.size(); ++t) {
        const std::array<std::uint32_t, 1>
            token{sample[t]};

        const auto output =
            model.forward_tokens(
                token, incremental_session
            );

        for (std::size_t v = 0; v < 5; ++v) {
            near(
                output.values()[v],
                full.values()[t * 5 + v]
            );
        }
    }

    for (std::size_t l = 0; l < 3; ++l) {
        const auto& a = full_session.cache(l);
        const auto& z = incremental_session.cache(l);

        require(
            a.length() == z.length(),
            "Incremental cache length mismatch"
        );

        for (std::size_t i = 0;
             i < a.keys().size(); ++i) {
            near(a.keys()[i], z.keys()[i]);
            near(a.values()[i], z.values()[i]);
        }
    }
}

void test_partition() {
    const MemoryBudget b(131072);

    for (const bool tied : {true, false}) {
        const auto full =
            fixture(b, 0, 3, tied);

        const auto a =
            fixture(b, 0, 1, tied);

        const auto m =
            fixture(b, 1, 1, tied);

        const auto z =
            fixture(b, 2, 1, tied);

        require(
            a.is_first() && !a.is_last() &&
            !m.is_first() && !m.is_last() &&
            !z.is_first() && z.is_last(),
            "Incorrect partition role"
        );

        require(
            a.end_layer() == m.first_layer() &&
            m.end_layer() == z.first_layer(),
            "Incorrect partition boundaries"
        );

        auto fs = full.create_session(8);
        auto as = a.create_session(8);
        auto ms = m.create_session(8);
        auto zs = z.create_session(8);

        const auto expected =
            full.forward_tokens(sample, fs);

        const auto x =
            a.forward_tokens(sample, as);

        const auto y =
            m.forward_hidden(x, ms);

        const auto actual =
            z.forward_hidden(y, zs);

        equal_tensors(actual, expected);

        require(
            as.length() == 3 &&
            ms.length() == 3 &&
            zs.length() == 3,
            "Partition session positions differ"
        );

        // Verify partitioned incremental decoding.
        const std::array<std::uint32_t, 1> next{4};

        const auto e =
            full.forward_tokens(next, fs);

        const auto h1 =
            a.forward_tokens(next, as);

        const auto h2 =
            m.forward_hidden(h1, ms);

        const auto result =
            z.forward_hidden(h2, zs);

        equal_tensors(result, e);
    }
}

void test_rollback() {
    const MemoryBudget b(262144);

    // Large vocabulary ensures that the final
    // output projection requires more memory
    // than the tiny decoder layers.
    const auto model =
        fixture(b, 0, 3, true, 1024);

    auto session = model.create_session(8);

    const std::array<std::uint32_t, 1> a{0};
    const std::array<std::uint32_t, 1> z{2};

    {
        const auto first =
            model.forward_tokens(a, session);

        require(first.values().size() == 1024,
                "Invalid initial output");
    }

    std::array<std::array<float, 2>, 3>
        saved_keys{};

    std::array<std::array<float, 2>, 3>
        saved_values{};

    for (std::size_t l = 0; l < 3; ++l) {
        for (std::size_t d = 0; d < 2; ++d) {
            saved_keys[l][d] =
                session.cache(l).keys()[d];

            saved_values[l][d] =
                session.cache(l).values()[d];
        }
    }

    {
        const auto snap = b.snapshot();

        // Leave enough memory for the tiny decoder
        // but insufficient memory for 1024 logits.
        const auto blocker = b.reserve(
            snap.limit_bytes -
            snap.used_bytes -
            512
        );

        const auto before =
            b.snapshot().used_bytes;

        expect_exception<std::length_error>([&] {
            (void)model.forward_tokens(z, session);
        });

        require(
            session.length() == 1,
            "Failed model execution advanced session"
        );

        for (std::size_t l = 0; l < 3; ++l) {
            const auto& cache = session.cache(l);

            require(
                cache.length() == 1,
                "Failed model execution advanced layer"
            );

            for (std::size_t d = 0; d < 2; ++d) {
                near(cache.keys()[d], saved_keys[l][d]);
                near(cache.values()[d], saved_values[l][d]);
            }
        }

        require(
            b.snapshot().used_bytes == before,
            "Failed model execution leaked memory"
        );
    }

    const auto resumed =
        model.forward_tokens(z, session);

    require(session.length() == 2, "Recovery failed");

    auto reference = model.create_session(8);

    const std::array<std::uint32_t, 2>
        prefix{0, 2};

    const auto expected =
        model.forward_tokens(prefix, reference);

    for (std::size_t i = 0; i < 1024; ++i) {
        near(
            resumed.values()[i],
            expected.values()[1024 + i]
        );
    }
}

void test_replay() {
    const MemoryBudget b(65536);
    const auto model = fixture(b);

    auto session = model.create_session(8);

    const auto original =
        model.forward_tokens(sample, session);

    require(original.values().size() == 15,
            "Initial execution failed");

    session.rollback(1);

    for (std::size_t l = 0; l < 3; ++l) {
        require(
            session.cache(l).length() == 1,
            "Rollback did not restore every layer"
        );
    }

    const std::array<std::uint32_t, 2>
        replacement{3, 4};

    const auto replay =
        model.forward_tokens(replacement, session);

    auto clean = model.create_session(8);

    const std::array<std::uint32_t, 3>
        revised{0, 3, 4};

    const auto expected =
        model.forward_tokens(revised, clean);

    for (std::size_t i = 0; i < 10; ++i) {
        near(
            replay.values()[i],
            expected.values()[5 + i]
        );
    }

    session.clear();

    require(session.length() == 0, "Clear failed");

    expect_exception<std::out_of_range>([&] {
        session.rollback(1);
    });
}

void test_guards() {
    const MemoryBudget b(65536);

    const auto a = fixture(b);
    const auto z = fixture(b);

    auto session = a.create_session(3);
    auto wrong = z.create_session(3);

    expect_exception<std::invalid_argument>([&] {
        (void)a.create_session(0);
    });

    expect_exception<std::invalid_argument>([&] {
        (void)a.create_session(9);
    });

    expect_exception<std::invalid_argument>([&] {
        (void)a.forward_tokens(sample, wrong);
    });

    expect_exception<std::invalid_argument>([&] {
        (void)a.forward_tokens(
            std::span<const std::uint32_t>{},
            session
        );
    });

    const std::array<std::uint32_t, 1> invalid{5};

    expect_exception<std::out_of_range>([&] {
        (void)a.forward_tokens(invalid, session);
    });

    require(session.length() == 0,
            "Invalid request mutated session");

    const auto output =
        a.forward_tokens(sample, session);

    require(output.values().size() == 15,
            "Valid request failed");

    const std::array<std::uint32_t, 1> extra{1};

    expect_exception<std::length_error>([&] {
        (void)a.forward_tokens(extra, session);
    });

    require(session.length() == 3,
            "Context limit failure mutated session");

    const auto middle = fixture(b, 1, 1);
    auto ms = middle.create_session(3);

    expect_exception<std::logic_error>([&] {
        (void)middle.forward_tokens(extra, ms);
    });

    const auto incompatible =
        weight(1, 3, 1, b);

    expect_exception<std::invalid_argument>([&] {
        (void)middle.forward_hidden(incompatible, ms);
    });

    expect_exception<std::invalid_argument>([&] {
        (void)fixture(b, 3, 1);
    });

    expect_exception<std::invalid_argument>([&] {
        std::vector<DecoderWeights> layers;
        layers.push_back(layer_weights(0, b));

        const ModelPartition rejected(
            config(),
            0,
            std::move(layers),
            std::nullopt,
            std::nullopt,
            std::nullopt,
            b
        );

        (void)rejected;
    });
}

void test_memory() {
    const MemoryBudget b(65536);

    {
        const auto model = fixture(b);

        const auto model_bytes =
            b.snapshot().used_bytes;

        {
            auto session = model.create_session(8);

            // 3 layers, 2 cache tensors,
            // 8 tokens, 1 KV head, 2 dimensions.
            constexpr std::size_t cache_bytes =
                3 * 2 * 8 * 1 * 2 * sizeof(float);

            require(
                b.snapshot().used_bytes ==
                    model_bytes + cache_bytes,
                "Incorrect model cache accounting"
            );

            const auto before =
                b.snapshot().used_bytes;

            {
                const auto logits =
                    model.forward_tokens(sample, session);

                require(
                    b.snapshot().used_bytes ==
                        before + logits.shape().bytes(),
                    "Temporary model allocation leaked"
                );
            }

            require(
                b.snapshot().used_bytes == before,
                "Model output reservation leaked"
            );
        }

        require(
            b.snapshot().used_bytes == model_bytes,
            "Session cache was not released"
        );

        {
            const auto snap = b.snapshot();

            // Allow one complete layer cache,
            // but reject construction of later caches.
            const auto blocker = b.reserve(
                snap.limit_bytes -
                snap.used_bytes -
                160
            );

            const auto before =
                b.snapshot().used_bytes;

            expect_exception<std::length_error>([&] {
                auto rejected = model.create_session(8);
                (void)rejected;
            });

            require(
                b.snapshot().used_bytes == before,
                "Failed session construction leaked memory"
            );
        }
    }

    require(
        b.snapshot().used_bytes == 0,
        "Model destruction leaked reservations"
    );
}

void test_isolation() {
    const MemoryBudget b(131072);
    const auto model = fixture(b);

    const std::array<std::uint32_t, 3>
        other{4, 3, 2};

    auto run = [&model](
        std::array<std::uint32_t, 3> input
    ) {
        auto session = model.create_session(8);

        auto result =
            model.forward_tokens(input, session);

        require(session.length() == 3,
                "Concurrent session position invalid");

        return result;
    };

    const auto expected_a = run(sample);
    const auto expected_b = run(other);

    auto fa = std::async(
        std::launch::async, run, sample
    );

    auto fb = std::async(
        std::launch::async, run, other
    );

    const auto actual_a = fa.get();
    const auto actual_b = fb.get();

    equal_tensors(actual_a, expected_a);
    equal_tensors(actual_b, expected_b);
}

} // namespace

int main(int argc, char** argv) {
    try {
        require(argc == 2, "Expected test name");

        const std::string_view name(argv[1]);

        if (name == "reference") {
            test_reference();
        } else if (name == "untied") {
            test_untied();
        } else if (name == "incremental") {
            test_incremental();
        } else if (name == "partition") {
            test_partition();
        } else if (name == "rollback") {
            test_rollback();
        } else if (name == "replay") {
            test_replay();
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
