#include "brainkoala/core/model_loader.hpp"

#include <json.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using namespace brainkoala::core;

namespace {

using Json = nlohmann::json;

void require(bool condition, const char* message) {
    if (!condition) {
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

    throw std::runtime_error("Expected exception missing");
}

struct Fixture final {
    std::filesystem::path config;
    std::filesystem::path weights;

    explicit Fixture(std::string_view name)
        : config(
            "bk-loader-" + std::string(name) + ".json"
          ),
          weights(
            "bk-loader-" + std::string(name) + ".safetensors"
          ) {}

    ~Fixture() {
        std::error_code error;
        std::filesystem::remove(config, error);
        std::filesystem::remove(weights, error);
    }

    void write_config(const std::string& text) const {
        std::ofstream out(
            config, std::ios::binary | std::ios::trunc
        );

        out.write(
            text.data(),
            static_cast<std::streamsize>(text.size())
        );

        out.close();

        require(static_cast<bool>(out),
                "Fixture configuration write failed");
    }
};

Json config_json(bool tied = true) {
    return Json{
        {"architectures",Json::array({"LlamaForCausalLM"})},
        {"model_type","llama"},
        {"hidden_act","silu"},
        {"hidden_size",4},
        {"intermediate_size",3},
        {"num_attention_heads",2},
        {"num_key_value_heads",1},
        {"num_hidden_layers",3},
        {"vocab_size",5},
        {"max_position_embeddings",8},
        {"rms_norm_eps",0.125},
        {"rope_theta",10000.0},
        {"rope_scaling",nullptr},
        {"rope_interleaved",false},
        {"attention_bias",false},
        {"mlp_bias",false},
        {"tie_word_embeddings",tied},
        {"bos_token_id",0},
        {"eos_token_id",1},
        {"pad_token_id",1}
    };
}

void write_weights(
    const Fixture& f,
    bool tied = true,
    std::string_view flaw = ""
) {
    Json header = Json::object();

    std::vector<unsigned char> data;
    std::size_t seed = 0;

    auto add = [&](
        const std::string& name,
        const std::vector<std::size_t>& shape
    ) {
        ++seed;

        std::size_t count = 1;

        for (const auto dimension : shape) {
            count *= dimension;
        }

        const auto begin = data.size();

        for (std::size_t i = 0; i < count; ++i) {
            const int v = static_cast<int>(
                (i * 7 + seed * 3) % 11
            ) - 5;

            const float value =
                static_cast<float>(v) * 0.125F;

            const auto bits =
                std::bit_cast<std::uint32_t>(value);

            for (std::size_t b = 0; b < 4; ++b) {
                data.push_back(
                    static_cast<unsigned char>(
                        (bits >> (8 * b)) & 0xFFU
                    )
                );
            }
        }

        header[name] = {
            {"dtype","F32"},
            {"shape",shape},
            {"data_offsets",Json::array({begin,data.size()})}
        };
    };

    add("model.embed_tokens.weight",{5,4});
    add("model.norm.weight",{4});

    if (!tied) {
        add("lm_head.weight",{5,4});
    }

    for (std::size_t l = 0; l < 3; ++l) {
        const auto p =
            "model.layers." + std::to_string(l) + ".";

        add(p+"input_layernorm.weight",{4});

        if (l == 1 && flaw == "rename") {
            add(p+"unknown.weight",{4,4});
        } else if (l == 1 && flaw == "shape") {
            add(p+"self_attn.q_proj.weight",{2,8});
        } else {
            add(p+"self_attn.q_proj.weight",{4,4});
        }

        add(p+"self_attn.k_proj.weight",{2,4});
        add(p+"self_attn.v_proj.weight",{2,4});
        add(p+"self_attn.o_proj.weight",{4,4});
        add(p+"post_attention_layernorm.weight",{4});
        add(p+"mlp.gate_proj.weight",{3,4});
        add(p+"mlp.up_proj.weight",{3,4});

        if (!(l == 2 && flaw == "missing")) {
            add(p+"mlp.down_proj.weight",{4,3});
        }
    }

    if (flaw == "extra") {
        add("unexpected.weight",{1});
    }

    auto text = header.dump();

    while (text.size() % 8 != 0) {
        text.push_back(' ');
    }

    const auto length =
        static_cast<std::uint64_t>(text.size());

    std::array<unsigned char,8> bytes{};

    for (std::size_t i = 0; i < bytes.size(); ++i) {
        bytes[i] = static_cast<unsigned char>(
            (length >> (8 * i)) & 0xFFU
        );
    }

    std::ofstream out(
        f.weights, std::ios::binary | std::ios::trunc
    );

    out.write(
        reinterpret_cast<const char*>(bytes.data()),
        static_cast<std::streamsize>(bytes.size())
    );

    out.write(
        text.data(),
        static_cast<std::streamsize>(text.size())
    );

    out.write(
        reinterpret_cast<const char*>(data.data()),
        static_cast<std::streamsize>(data.size())
    );

    out.close();

    require(static_cast<bool>(out),
            "Fixture weights write failed");
}

double compare(
    std::span<const float> actual,
    std::span<const float> expected
) {
    require(actual.size() == expected.size(),
            "Logit size mismatch");

    double max_error = 0.0;

    for (std::size_t i = 0; i < actual.size(); ++i) {
        const double a = static_cast<double>(actual[i]);
        const double e = static_cast<double>(expected[i]);
        const double error = std::abs(a-e);

        require(
            std::isfinite(a) && std::isfinite(e) &&
            error <= 1e-4 + 1e-5 * std::abs(e),
            "Model logit parity failed"
        );

        max_error = std::max(max_error,error);
    }

    return max_error;
}

void test_config() {
    const Fixture f("config");

    f.write_config(config_json().dump());

    const auto c = read_llama_config(f.config);

    require(
        c.model.decoder.hidden_size == 4 &&
        c.model.decoder.head_dimension == 2 &&
        c.model.decoder.kv_heads == 1 &&
        c.model.layer_count == 3 &&
        c.model.vocabulary_size == 5 &&
        c.model.max_context == 8 &&
        c.model.tied_embeddings,
        "Incorrect parsed model configuration"
    );

    require(
        c.bos_token_id == 0 &&
        c.eos_token_id == 1 &&
        c.pad_token_id == 1U,
        "Incorrect special token identifiers"
    );
}

void test_guards() {
    const Fixture f("guards");

    auto reject = [&](
        const std::string& key,
        const Json& value
    ) {
        auto j = config_json();
        j[key] = value;
        f.write_config(j.dump());

        expect_exception<std::invalid_argument>([&] {
            (void)read_llama_config(f.config);
        });
    };

    reject("model_type","mistral");
    reject("attention_bias",true);
    reject("mlp_bias",true);
    reject("rope_interleaved",true);
    reject("rope_scaling",Json{{"factor",2}});
    reject("hidden_act","gelu");
    reject("num_attention_heads",0);
    reject("num_key_value_heads",3);
    reject("hidden_size",5);
    reject("vocab_size",-1);
    reject("eos_token_id",5);
    reject("head_dim",4);
    reject("tie_word_embeddings",1);
    reject("max_position_embeddings",0);
    reject("num_hidden_layers",1025);
    reject("sliding_window",1024);
    reject("auto_map",Json::object());

    auto text = config_json().dump();
    text.insert(1,"\"hidden_size\":4,");

    f.write_config(text);

    expect_exception<std::invalid_argument>([&] {
        (void)read_llama_config(f.config);
    });

    auto missing = config_json();
    missing.erase("rope_theta");

    f.write_config(missing.dump());

    expect_exception<std::invalid_argument>([&] {
        (void)read_llama_config(f.config);
    });

    f.write_config(std::string(65537,' '));

    expect_exception<std::length_error>([&] {
        (void)read_llama_config(f.config);
    });
}

void test_inventory() {
    const Fixture f("inventory");

    f.write_config(config_json().dump());

    const auto c = read_llama_config(f.config);

    for (const auto flaw : {
        "rename","shape","missing","extra"
    }) {
        write_weights(f,true,flaw);

        SafeTensorsReader reader(f.weights);
        const MemoryBudget b(65536);

        expect_exception<std::invalid_argument>([&] {
            (void)load_llama_partition(
                reader,c.model,0,1,b
            );
        });

        require(b.snapshot().used_bytes == 0,
                "Invalid inventory allocated weights");
    }
}

void test_load() {
    const Fixture f("load");

    for (const bool tied : {true,false}) {
        f.write_config(config_json(tied).dump());
        write_weights(f,tied);

        const auto c = read_llama_config(f.config);
        SafeTensorsReader reader(f.weights);

        const MemoryBudget b(65536);

        {
            const auto model =
                load_llama_partition(
                    reader,c.model,0,3,b
                );

            require(
                model->is_first() && model->is_last(),
                "Incorrect complete model role"
            );

            auto session = model->create_session(8);

            const std::array<std::uint32_t,3>
                tokens{0,2,1};

            const auto logits =
                model->forward_tokens(tokens,session);

            require(
                logits.values().size() == 15 &&
                session.length() == 3,
                "Loaded model execution failed"
            );

            for (const auto value : logits.values()) {
                require(std::isfinite(value),
                        "Nonfinite loaded model output");
            }
        }

        require(b.snapshot().used_bytes == 0,
                "Loaded model leaked reservations");
    }
}

void test_partition() {
    const Fixture f("partition");

    const std::array<std::uint32_t,3> tokens{0,2,1};

    for (const bool tied : {true,false}) {
        f.write_config(config_json(tied).dump());
        write_weights(f,tied);

        const auto c = read_llama_config(f.config);
        SafeTensorsReader reader(f.weights);

        const MemoryBudget b(131072);

        const auto full =
            load_llama_partition(reader,c.model,0,3,b);

        const auto a =
            load_llama_partition(reader,c.model,0,1,b);

        const auto m =
            load_llama_partition(reader,c.model,1,1,b);

        const auto z =
            load_llama_partition(reader,c.model,2,1,b);

        auto fs = full->create_session(8);
        auto as = a->create_session(8);
        auto ms = m->create_session(8);
        auto zs = z->create_session(8);

        const auto expected =
            full->forward_tokens(tokens,fs);

        const auto x = a->forward_tokens(tokens,as);
        const auto y = m->forward_hidden(x,ms);
        const auto actual = z->forward_hidden(y,zs);

        (void)compare(actual.values(),expected.values());

        require(
            as.length() == 3 &&
            ms.length() == 3 &&
            zs.length() == 3,
            "Loaded partition positions inconsistent"
        );
    }
}

void test_budget() {
    const Fixture f("budget");

    f.write_config(config_json().dump());
    write_weights(f);

    const auto c = read_llama_config(f.config);
    SafeTensorsReader reader(f.weights);

    const MemoryBudget b(500);

    expect_exception<std::length_error>([&] {
        (void)load_llama_partition(
            reader,c.model,0,3,b
        );
    });

    require(
        b.snapshot().used_bytes == 0 &&
        b.snapshot().peak_bytes > 0,
        "Partial model loading leaked memory"
    );

    expect_exception<std::invalid_argument>([&] {
        (void)load_llama_partition(
            reader,c.model,3,1,b
        );
    });

    expect_exception<std::invalid_argument>([&] {
        (void)load_llama_partition(
            reader,c.model,0,0,b
        );
    });

    require(b.snapshot().used_bytes == 0,
            "Invalid partition allocated memory");
}

void test_real(
    const std::filesystem::path& config_path,
    const std::filesystem::path& weight_path
) {
    constexpr std::size_t mib = 1024U * 1024U;

    const auto c = read_llama_config(config_path);

    require(
        c.model.layer_count == 30 &&
        c.model.vocabulary_size == 49152 &&
        c.model.decoder.hidden_size == 576 &&
        c.model.decoder.query_heads == 9 &&
        c.model.decoder.kv_heads == 3 &&
        c.model.decoder.head_dimension == 64 &&
        c.model.tied_embeddings,
        "Unexpected real model configuration"
    );

    SafeTensorsReader reader(weight_path);

    validate_llama_inventory(reader,c.model);

    require(reader.entries().size() == 272,
            "Incorrect real model inventory");

    std::cout << "Complete model inventory: PASSED\n";

    const std::array<std::uint32_t,3> tokens{
        c.bos_token_id,42,123
    };

    const MemoryBudget full_budget(768U * mib);

    double incremental_error = 0.0;

    auto baseline = [&]() {
        const auto full = load_llama_partition(
            reader,c.model,0,30,full_budget
        );

        require(
            full_budget.snapshot().used_bytes == 538060032U,
            "Incorrect complete model weight allocation"
        );

        std::cout
            << "Full model FP32 weight bytes: "
            << full_budget.snapshot().used_bytes
            << '\n';

        auto session = full->create_session(8);

        auto logits =
            full->forward_tokens(tokens,session);

        require(
            logits.shape().dimension(0) == tokens.size() &&
            logits.shape().dimension(1) ==
                c.model.vocabulary_size,
            "Unexpected real logit shape"
        );

        auto incremental = full->create_session(8);

        for (std::size_t t = 0; t < tokens.size(); ++t) {
            const std::array<std::uint32_t,1>
                token{tokens[t]};

            const auto result =
                full->forward_tokens(token,incremental);

            incremental_error = std::max(
                incremental_error,
                compare(
                    result.values(),
                    logits.values().subspan(
                        t*c.model.vocabulary_size,
                        c.model.vocabulary_size
                    )
                )
            );
        }

        require(
            session.length() == tokens.size() &&
            incremental.length() == tokens.size(),
            "Incorrect real model session length"
        );

        std::cout << "Real full model inference: PASSED\n";

        return logits;
    }();

    require(
        full_budget.snapshot().used_bytes ==
            baseline.shape().bytes(),
        "Full model destruction leaked weights or caches"
    );

    const MemoryBudget first_budget(256U*mib);
    const MemoryBudget middle_budget(160U*mib);
    const MemoryBudget final_budget(256U*mib);

    {
        const auto first = load_llama_partition(
            reader,c.model,0,10,first_budget
        );

        const auto middle = load_llama_partition(
            reader,c.model,10,10,middle_budget
        );

        const auto final = load_llama_partition(
            reader,c.model,20,10,final_budget
        );

        require(
            first_budget.snapshot().used_bytes == 254850048U &&
            middle_budget.snapshot().used_bytes == 141603840U &&
            final_budget.snapshot().used_bytes == 254852352U,
            "Incorrect real partition weight ownership"
        );

        std::cout
            << "First partition weight bytes: "
            << first_budget.snapshot().used_bytes << '\n'
            << "Middle partition weight bytes: "
            << middle_budget.snapshot().used_bytes << '\n'
            << "Final partition weight bytes: "
            << final_budget.snapshot().used_bytes << '\n';

        auto as = first->create_session(8);
        auto ms = middle->create_session(8);
        auto zs = final->create_session(8);

        const auto x = first->forward_tokens(tokens,as);
        const auto y = middle->forward_hidden(x,ms);
        const auto logits = final->forward_hidden(y,zs);

        const auto partition_error =
            compare(logits.values(),baseline.values());

        require(
            as.length() == tokens.size() &&
            ms.length() == tokens.size() &&
            zs.length() == tokens.size(),
            "Real partition positions inconsistent"
        );

        const auto last_row =
            logits.values().last(c.model.vocabulary_size);

        const auto minimum =
            std::min_element(last_row.begin(),last_row.end());

        const auto maximum =
            std::max_element(last_row.begin(),last_row.end());

        require(
            std::isfinite(*minimum) &&
            std::isfinite(*maximum) &&
            *maximum > *minimum,
            "Degenerate real model logits"
        );

        std::cout << std::setprecision(10)
            << "Input token IDs: "
            << tokens[0] << ' '
            << tokens[1] << ' '
            << tokens[2] << '\n'
            << "Vocabulary logits per position: "
            << c.model.vocabulary_size << '\n'
            << "Last-position greedy token ID: "
            << std::distance(last_row.begin(),maximum) << '\n'
            << "Last-position minimum logit: "
            << *minimum << '\n'
            << "Last-position maximum logit: "
            << *maximum << '\n'
            << "Full versus incremental maximum error: "
            << incremental_error << '\n'
            << "Full versus partitioned maximum error: "
            << partition_error << '\n'
            << "First partition peak accounted bytes: "
            << first_budget.snapshot().peak_bytes << '\n'
            << "Middle partition peak accounted bytes: "
            << middle_budget.snapshot().peak_bytes << '\n'
            << "Final partition peak accounted bytes: "
            << final_budget.snapshot().peak_bytes << '\n';

        std::cout
            << "Real incremental inference parity: PASSED\n"
            << "Real three-partition inference parity: PASSED\n";
    }

    require(
        first_budget.snapshot().used_bytes == 0 &&
        middle_budget.snapshot().used_bytes == 0 &&
        final_budget.snapshot().used_bytes == 0,
        "Real partition destruction leaked memory"
    );

    std::cout << "Real partition memory cleanup: PASSED\n";
}

} // namespace

int main(int argc, char** argv) {
    try {
        require(argc >= 2,"Expected test name");

        const std::string_view name(argv[1]);

        if (name == "real") {
            require(argc == 4,"Expected config and model paths");
            test_real(argv[2],argv[3]);
        } else {
            require(argc == 2,"Unexpected arguments");

            if (name == "config") {
                test_config();
            } else if (name == "guards") {
                test_guards();
            } else if (name == "inventory") {
                test_inventory();
            } else if (name == "load") {
                test_load();
            } else if (name == "partition") {
                test_partition();
            } else if (name == "budget") {
                test_budget();
            } else {
                throw std::invalid_argument("Unknown test");
            }
        }

        std::cout << "PASS: " << name << '\n';
        return 0;

    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
