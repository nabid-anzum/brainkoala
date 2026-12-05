#include "brainkoala/core/generation.hpp"
#include "brainkoala/core/model_loader.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <future>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

using namespace brainkoala::core;

namespace {

void require(bool ok, const char* message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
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

Tensor matrix(
    std::size_t rows,
    std::size_t columns,
    const MemoryBudget& budget
) {
    return Tensor(
        std::array<std::size_t,2>{rows,columns},
        budget
    );
}

Tensor norm(const MemoryBudget& budget) {
    Tensor result(
        std::array<std::size_t,1>{2},
        budget
    );

    std::fill(
        result.values().begin(),
        result.values().end(),
        1.0F
    );

    return result;
}

ModelPartition fixture(const MemoryBudget& b) {
    const ModelConfig config{
        {2,64,1,1,2,1e-5,10000.0},
        4,1,8,true
    };

    auto embeddings = matrix(4,2,b);

    const std::array<float,8> values{
        1.0F,0.0F,
        0.0F,1.0F,
       -1.0F,0.0F,
        0.0F,-1.0F
    };

    std::copy(
        values.begin(),
        values.end(),
        embeddings.values().begin()
    );

    std::vector<DecoderWeights> layers;

    layers.push_back(DecoderWeights{
        norm(b),
        matrix(2,2,b),
        matrix(2,2,b),
        matrix(2,2,b),
        matrix(2,2,b),
        norm(b),
        matrix(64,2,b),
        matrix(64,2,b),
        matrix(2,64,b)
    });

    return ModelPartition(
        config,
        0,
        std::move(layers),
        std::optional<Tensor>(std::move(embeddings)),
        std::optional<Tensor>(norm(b)),
        std::nullopt,
        b
    );
}

GenerationOptions options(std::size_t maximum = 3) {
    GenerationOptions result;
    result.max_output_tokens = maximum;
    return result;
}

void test_greedy() {
    const MemoryBudget b(65536);

    Sampler sampler(42);

    const std::array<float,4> logits{
        -100.0F,10.0F,10.0F,-4.0F
    };

    require(
        sampler.select(logits,SamplingConfig{},b) == 1,
        "Greedy tie-breaking failed"
    );

    require(sampler.state() == 42,
            "Greedy sampling changed random state");

    require(b.snapshot().used_bytes == 0,
            "Greedy sampling allocated scratch memory");
}

void test_sampling() {
    const MemoryBudget b(65536);

    const std::array<float,4> logits{
        3.0F,2.0F,1.0F,0.0F
    };

    const SamplingConfig config{1.0,2,1.0};

    Sampler a(123456);
    Sampler z(123456);

    bool saw_second = false;

    for (std::size_t i = 0; i < 128; ++i) {
        const auto x = a.select(logits,config,b);
        const auto y = z.select(logits,config,b);

        require(x == y && a.state() == z.state(),
                "Sampling reproducibility failed");

        require(x < 2, "Top-k constraint violated");

        saw_second = saw_second || x == 1;
    }

    require(saw_second,
            "Probabilistic sampling never selected second token");

    require(a.state() != 123456,
            "Sampling did not advance random state");

    const auto saved = a.state();
    Sampler restored(saved);

    require(
        a.select(logits,config,b) ==
            restored.select(logits,config,b),
        "Sampler state restoration failed"
    );

    const std::array<float,3> probabilities{
        static_cast<float>(std::log(0.6)),
        static_cast<float>(std::log(0.3)),
        static_cast<float>(std::log(0.1))
    };

    for (std::size_t i = 0; i < 16; ++i) {
        require(
            a.select(
                probabilities,
                SamplingConfig{1.0,0,0.5},
                b
            ) == 0,
            "Top-p constraint violated"
        );
    }

    const std::array<float,2> extreme{
        10000.0F,-10000.0F
    };

    require(
        a.select(
            extreme,SamplingConfig{1e-6,0,1.0},b
        ) == 0,
        "Numerically unstable sampling"
    );

    require(b.snapshot().used_bytes == 0,
            "Sampling scratch allocation leaked");
}

void test_guards() {
    const MemoryBudget b(65536);
    Sampler sampler(999);

    const std::array<float,2> valid{1.0F,0.0F};

    const std::array<SamplingConfig,5> invalid{{
        {-1.0,0,1.0},
        {0.00000001,0,1.0},
        {1.0,3,1.0},
        {1.0,0,0.0},
        {1.0,0,1.1}
    }};

    for (const auto& config : invalid) {
        expect_exception<std::invalid_argument>([&] {
            (void)sampler.select(valid,config,b);
        });
    }

    const std::array<float,2> nonfinite{
        0.0F,
        std::numeric_limits<float>::quiet_NaN()
    };

    expect_exception<std::invalid_argument>([&] {
        (void)sampler.select(
            nonfinite,SamplingConfig{},b
        );
    });

    expect_exception<std::invalid_argument>([&] {
        (void)sampler.select(
            std::span<const float>{},
            SamplingConfig{},b
        );
    });

    require(sampler.state() == 999,
            "Invalid sampling advanced random state");

    const auto model = fixture(b);

    expect_exception<std::invalid_argument>([&] {
        GenerationSession invalid_session(
            model,0,options()
        );
    });

    expect_exception<std::invalid_argument>([&] {
        GenerationSession invalid_session(
            model,8,options(0)
        );
    });

    auto invalid_eos = options();
    invalid_eos.eos_token_id = 4;

    expect_exception<std::invalid_argument>([&] {
        GenerationSession invalid_session(
            model,8,invalid_eos
        );
    });

    GenerationSession session(model,8,options());

    expect_exception<std::logic_error>([&] {
        (void)session.next();
    });

    expect_exception<std::invalid_argument>([&] {
        session.start(std::span<const std::uint32_t>{});
    });

    const std::array<std::uint32_t,1> bad{4};

    expect_exception<std::out_of_range>([&] {
        session.start(bad);
    });

    require(
        session.position() == 0 &&
        session.input_tokens() == 0 &&
        session.output_tokens() == 0,
        "Invalid prompt advanced generation state"
    );

    const std::array<std::uint32_t,1> good{1};
    session.start(good);

    expect_exception<std::logic_error>([&] {
        session.start(good);
    });
}

void test_limits() {
    const MemoryBudget b(65536);
    const auto model = fixture(b);

    const std::array<std::uint32_t,2> prompt{0,1};

    {
        GenerationSession session(model,8,options(3));

        session.start(prompt);

        for (std::size_t i = 0; i < 3; ++i) {
            const auto token = session.next();

            require(token && *token == 1,
                    "Unexpected greedy generated token");
        }

        require(
            session.state() ==
                GenerationState::output_limit &&
            session.input_tokens() == 2 &&
            session.output_tokens() == 3 &&
            session.position() == 5 &&
            !session.next(),
            "Output limit enforcement failed"
        );
    }

    {
        GenerationSession session(model,3,options(5));

        session.start(prompt);

        require(session.next().has_value(),
                "Expected final context token");

        require(
            session.state() ==
                GenerationState::context_limit &&
            session.position() == 3 &&
            session.output_tokens() == 1 &&
            !session.next(),
            "Context limit enforcement failed"
        );
    }

    {
        GenerationSession session(model,2,options(5));

        session.start(prompt);

        require(
            session.state() ==
                GenerationState::context_limit &&
            session.output_tokens() == 0 &&
            !session.next(),
            "Full prompt capacity handling failed"
        );
    }

    {
        auto opts = options(5);
        opts.eos_token_id = 1;

        GenerationSession session(model,8,opts);
        session.start(prompt);

        require(session.next() == 1U,
                "Expected EOS token");

        require(
            session.state() == GenerationState::eos &&
            session.output_tokens() == 1 &&
            session.position() == 3 &&
            !session.next(),
            "EOS handling failed"
        );
    }
}

void test_cancellation() {
    const MemoryBudget b(65536);
    const auto model = fixture(b);

    const std::array<std::uint32_t,1> prompt{0};

    GenerationSession session(model,8,options(6));

    session.start(prompt);
    require(session.next().has_value(),
            "Initial generation failed");

    const auto position = session.position();
    const auto state = session.sampler_state();

    session.cancel();
    session.cancel();

    require(
        session.state() == GenerationState::cancelled &&
        !session.next() &&
        session.position() == position &&
        session.sampler_state() == state &&
        session.output_tokens() == 1,
        "Cancellation changed committed token state"
    );

    GenerationSession early(model,8,options());

    early.cancel();

    expect_exception<std::logic_error>([&] {
        early.start(prompt);
    });
}

void test_rollback() {
    const MemoryBudget b(65536);
    const auto model = fixture(b);

    auto opts = options(4);
    opts.seed = 123;
    opts.sampling = SamplingConfig{1.0,0,1.0};

    GenerationSession session(model,8,opts);

    const std::array<std::uint32_t,1> prompt{1};

    session.start(prompt);

    const auto position = session.position();
    const auto random_state = session.sampler_state();

    {
        const auto snapshot = b.snapshot();

        // Sampling scratch fits, but the wider FFN
        // intermediate allocation cannot fit.
        const auto blocker = b.reserve(
            snapshot.limit_bytes -
            snapshot.used_bytes - 128
        );

        const auto before = b.snapshot().used_bytes;

        expect_exception<std::length_error>([&] {
            (void)session.next();
        });

        require(
            session.position() == position &&
            session.output_tokens() == 0 &&
            session.sampler_state() == random_state &&
            session.state() == GenerationState::ready,
            "Failed token advanced committed state"
        );

        require(
            b.snapshot().used_bytes == before,
            "Failed generation leaked memory"
        );
    }

    GenerationSession reference(model,8,opts);
    reference.start(prompt);

    const auto actual = session.next();
    const auto expected = reference.next();

    require(
        actual && actual == expected &&
        session.sampler_state() ==
            reference.sampler_state() &&
        session.position() == 2,
        "Generation retry diverged"
    );
}

void test_isolation() {
    const MemoryBudget b(65536);
    const auto model = fixture(b);

    auto generate = [&model](std::uint32_t id) {
        GenerationSession session(model,8,options(3));

        const std::array<std::uint32_t,1> prompt{id};

        session.start(prompt);

        std::vector<std::uint32_t> tokens;

        while (const auto token = session.next()) {
            tokens.push_back(*token);
        }

        require(session.position() == 4,
                "Concurrent session position mismatch");

        return tokens;
    };

    auto a = std::async(
        std::launch::async,generate,0U
    );

    auto z = std::async(
        std::launch::async,generate,1U
    );

    require(
        a.get() == std::vector<std::uint32_t>{0,0,0} &&
        z.get() == std::vector<std::uint32_t>{1,1,1},
        "Concurrent generation sessions interfered"
    );
}

void test_memory() {
    const MemoryBudget b(65536);

    {
        const auto model = fixture(b);
        const auto model_bytes = b.snapshot().used_bytes;

        {
            GenerationSession session(
                model,8,options(3)
            );

            const std::array<std::uint32_t,1> prompt{1};

            {
                const auto snapshot = b.snapshot();

                const auto blocker = b.reserve(
                    snapshot.limit_bytes -
                    snapshot.used_bytes - 1
                );

                const auto before = b.snapshot().used_bytes;

                expect_exception<std::length_error>([&] {
                    session.start(prompt);
                });

                require(
                    session.position() == 0 &&
                    session.input_tokens() == 0 &&
                    session.state() ==
                        GenerationState::awaiting_prompt,
                    "Failed prompt advanced generation"
                );

                require(
                    b.snapshot().used_bytes == before,
                    "Failed prompt leaked reservations"
                );
            }

            session.start(prompt);
            session.cancel();
        }

        require(
            b.snapshot().used_bytes == model_bytes,
            "Generation session memory was not released"
        );
    }

    require(b.snapshot().used_bytes == 0,
            "Generation model memory leaked");
}

void test_real(
    const std::filesystem::path& config_path,
    const std::filesystem::path& weight_path
) {
    const auto c = read_llama_config(config_path);

    require(
        c.model.vocabulary_size == 49152 &&
        c.model.layer_count == 30,
        "Incorrect real generation model"
    );

    SafeTensorsReader reader(weight_path);

    const MemoryBudget b(
        768U * 1024U * 1024U
    );

    {
        const auto model = load_llama_partition(
            reader,c.model,0,30,b
        );

        const std::vector<std::vector<std::uint32_t>> prompts{
            {1,42,123},
            {1,198,42,123,100,200,300,400}
        };

        for (std::size_t i = 0; i < prompts.size(); ++i) {

            auto opts = options(8);
            opts.eos_token_id = c.eos_token_id;

            GenerationSession session(*model,32,opts);
            session.start(prompts[i]);

            std::vector<std::uint32_t> generated;

            while (const auto token = session.next()) {
                generated.push_back(*token);
            }

            require(
                !generated.empty() &&
                generated.size() <= 8 &&
                session.input_tokens() ==
                    prompts[i].size() &&
                session.output_tokens() ==
                    generated.size() &&
                session.position() ==
                    prompts[i].size() + generated.size(),
                "Real generation accounting mismatch"
            );

            std::cout
                << "case=" << i
                << " input=" << session.input_tokens()
                << " output=" << session.output_tokens()
                << " stop="
                << generation_state_name(session.state())
                << " tokens=";

            for (std::size_t t = 0;
                 t < generated.size(); ++t) {

                if (t != 0) {
                    std::cout << ',';
                }

                std::cout << generated[t];
            }

            std::cout << '\n';
        }

        std::cout << "Peak accounted generation bytes: "
                  << b.snapshot().peak_bytes << '\n';
    }

    require(
        b.snapshot().used_bytes == 0,
        "Real generation memory leaked"
    );

    std::cout << "REAL GENERATION: PASSED\n";
}

} // namespace

int main(int argc, char** argv) {
    try {
        require(argc >= 2,"Expected test name");

        const std::string_view name(argv[1]);

        if (name == "real") {
            require(argc == 4,
                    "Expected config and model paths");

            test_real(argv[2],argv[3]);

        } else {
            require(argc == 2,"Unexpected arguments");

            if (name == "greedy") {
                test_greedy();
            } else if (name == "sampling") {
                test_sampling();
            } else if (name == "guards") {
                test_guards();
            } else if (name == "limits") {
                test_limits();
            } else if (name == "cancellation") {
                test_cancellation();
            } else if (name == "rollback") {
                test_rollback();
            } else if (name == "isolation") {
                test_isolation();
            } else if (name == "memory") {
                test_memory();
            } else {
                throw std::invalid_argument(
                    "Unknown generation test"
                );
            }
        }

        std::cout << "PASS: " << name << '\n';
        return 0;

    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
