#include "brainkoala/core/model_loader.hpp"

#include <json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace brainkoala::core {

namespace {

using Json = nlohmann::json;

constexpr std::size_t max_config_bytes = 65536;
constexpr std::size_t max_layers = 1024;

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::invalid_argument(message);
    }
}

Json read_config_json(
    const std::filesystem::path& path
) {
    std::ifstream input(path, std::ios::binary);

    if (!input) {
        throw std::runtime_error(
            "Cannot open model configuration"
        );
    }

    std::array<char, max_config_bytes + 1> buffer{};

    input.read(
        buffer.data(),
        static_cast<std::streamsize>(buffer.size())
    );

    const auto count = input.gcount();

    if (input.bad() || count <= 0 ||
        count > static_cast<std::streamsize>(
            max_config_bytes
        )) {
        throw std::length_error(
            "Invalid configuration file length"
        );
    }

    const std::string text(
        buffer.data(),
        static_cast<std::size_t>(count)
    );

    require(
        text.find('\0') == std::string::npos,
        "Configuration contains raw NUL"
    );

    std::vector<std::set<std::string>> objects;
    std::size_t events = 0;

    const Json::parser_callback_t callback =
        [&](int depth,
            Json::parse_event_t event,
            Json& value) {

            require(
                depth >= 0 && depth <= 12 &&
                ++events <= 20000,
                "Configuration complexity exceeded"
            );

            if (event == Json::parse_event_t::object_start) {
                objects.emplace_back();
            } else if (
                event == Json::parse_event_t::object_end
            ) {
                require(!objects.empty(),
                        "Invalid configuration object");
                objects.pop_back();
            } else if (
                event == Json::parse_event_t::key
            ) {
                const auto& key =
                    value.get_ref<const std::string&>();

                require(
                    !objects.empty() &&
                    key.find('\0') == std::string::npos &&
                    objects.back().insert(key).second,
                    "Duplicate or invalid configuration key"
                );
            }

            return true;
        };

    try {
        auto result = Json::parse(
            text, callback, true, false
        );

        require(
            result.is_object() && objects.empty(),
            "Invalid configuration root"
        );

        return result;
    } catch (const Json::exception&) {
        throw std::invalid_argument(
            "Malformed model configuration JSON"
        );
    }
}

std::size_t integer(const Json& value) {
    require(value.is_number_unsigned(),
            "Expected unsigned configuration integer");

    const auto number = value.get<std::uint64_t>();

    if (!std::in_range<std::size_t>(number)) {
        throw std::length_error(
            "Configuration integer overflow"
        );
    }

    return static_cast<std::size_t>(number);
}

double number(const Json& value) {
    require(value.is_number(),
            "Expected numeric configuration value");

    const double result = value.get<double>();

    require(std::isfinite(result),
            "Nonfinite configuration number");

    return result;
}

bool boolean(const Json& value) {
    require(value.is_boolean(),
            "Expected configuration boolean");

    return value.get<bool>();
}

std::uint32_t token_id(
    const Json& value,
    std::size_t vocabulary
) {
    const auto id = integer(value);

    require(
        id < vocabulary &&
        std::in_range<std::uint32_t>(id),
        "Special token outside vocabulary"
    );

    return static_cast<std::uint32_t>(id);
}

void validate_config(const ModelConfig& c) {
    const auto& d = c.decoder;

    require(
        c.layer_count > 0 &&
        c.layer_count <= max_layers &&
        c.vocabulary_size > 0 &&
        std::in_range<std::uint32_t>(
            c.vocabulary_size - 1
        ) &&
        c.max_context > 0 &&
        d.hidden_size > 0 &&
        d.intermediate_size > 0 &&
        d.query_heads > 0 &&
        d.kv_heads > 0 &&
        d.head_dimension > 0,
        "Invalid model dimensions"
    );

    require(
        d.hidden_size % d.query_heads == 0 &&
        d.hidden_size / d.query_heads ==
            d.head_dimension &&
        d.query_heads % d.kv_heads == 0 &&
        d.head_dimension % 2 == 0,
        "Invalid attention dimensions"
    );

    require(
        std::isfinite(d.rms_epsilon) &&
        d.rms_epsilon > 0.0 &&
        std::isfinite(d.rope_theta) &&
        d.rope_theta >= 1.0,
        "Invalid normalization or RoPE settings"
    );

    // Validate decoded FP32 tensor sizes before loading.
    const TensorShape embeddings(
        std::array<std::size_t,2>{
            c.vocabulary_size, d.hidden_size
        }
    );

    const TensorShape attention(
        std::array<std::size_t,2>{
            d.hidden_size, d.hidden_size
        }
    );

    const TensorShape feed_forward(
        std::array<std::size_t,2>{
            d.intermediate_size, d.hidden_size
        }
    );

    (void)embeddings;
    (void)attention;
    (void)feed_forward;
}

std::string prefix(std::size_t layer) {
    return "model.layers." +
        std::to_string(layer) + ".";
}

void expect_tensor(
    const SafeTensorsReader& reader,
    const std::string& name,
    std::initializer_list<std::size_t> dimensions
) {
    const auto found = reader.entries().find(name);

    if (found == reader.entries().end()) {
        throw std::invalid_argument(
            "Missing expected tensor: " + name
        );
    }

    const auto& shape = found->second.shape;

    if (
        shape.size() != dimensions.size() ||
        !std::equal(
            shape.begin(),
            shape.end(),
            dimensions.begin()
        )
    ) {
        throw std::invalid_argument(
            "Unexpected tensor shape: " + name
        );
    }
}

Tensor load_tensor(
    SafeTensorsReader& reader,
    const std::string& name,
    std::initializer_list<std::size_t> dimensions,
    const MemoryBudget& budget
) {
    return reader.load(
        name,
        std::span<const std::size_t>(
            dimensions.begin(), dimensions.size()
        ),
        budget
    );
}

} // namespace

PretrainedConfig read_llama_config(
    const std::filesystem::path& path
) {
    const auto j = read_config_json(path);

    // Reject unknown architecture options instead of
    // silently executing an unsupported model variant.
    const std::set<std::string> allowed{
        "architectures",
        "model_type",
        "hidden_act",
        "hidden_size",
        "intermediate_size",
        "num_attention_heads",
        "num_key_value_heads",
        "num_hidden_layers",
        "vocab_size",
        "max_position_embeddings",
        "rms_norm_eps",
        "rope_theta",
        "rope_scaling",
        "rope_interleaved",
        "attention_bias",
        "mlp_bias",
        "attention_dropout",
        "tie_word_embeddings",
        "pretraining_tp",
        "head_dim",
        "bos_token_id",
        "eos_token_id",
        "pad_token_id",
        "torch_dtype",
        "initializer_range",
        "is_llama_config",
        "transformers_version",
        "transformers.js_config",
        "use_cache"
    };

    for (auto item = j.begin(); item != j.end(); ++item) {
        if (!allowed.contains(item.key())) {
            throw std::invalid_argument(
                "Unsupported configuration field: " +
                item.key()
            );
        }
    }

    try {
        require(
            j.at("model_type") == "llama" &&
            j.at("architectures") ==
                Json::array({"LlamaForCausalLM"}) &&
            j.at("hidden_act") == "silu",
            "Unsupported model architecture"
        );

        for (const auto key : {
            "attention_bias",
            "mlp_bias",
            "rope_interleaved"
        }) {
            if (j.contains(key)) {
                require(
                    !boolean(j.at(key)),
                    "Unsupported bias or interleaved RoPE"
                );
            }
        }

        if (j.contains("rope_scaling")) {
            require(j.at("rope_scaling").is_null(),
                    "Scaled RoPE is not supported");
        }

        if (j.contains("pretraining_tp")) {
            require(integer(j.at("pretraining_tp")) == 1,
                    "Unsupported pretraining_tp");
        }

        if (j.contains("attention_dropout")) {
            require(number(j.at("attention_dropout")) == 0.0,
                    "Unsupported attention dropout");
        }

        if (j.contains("use_cache")) {
            require(boolean(j.at("use_cache")),
                    "Cache-disabled model unsupported");
        }

        if (j.contains("is_llama_config")) {
            require(boolean(j.at("is_llama_config")),
                    "Unsupported Llama configuration");
        }

        if (j.contains("torch_dtype")) {
            const auto& dtype = j.at("torch_dtype");

            require(
                dtype == "float32" ||
                dtype == "float16" ||
                dtype == "bfloat16",
                "Unsupported configured weight dtype"
            );
        }

        const auto hidden =
            integer(j.at("hidden_size"));

        const auto heads =
            integer(j.at("num_attention_heads"));

        require(
            heads > 0 && hidden > 0 &&
            hidden % heads == 0,
            "Invalid hidden size or attention heads"
        );

        const auto head_dimension = hidden / heads;

        if (j.contains("head_dim")) {
            require(
                integer(j.at("head_dim")) == head_dimension,
                "Unsupported explicit head dimension"
            );
        }

        const ModelConfig c{
            {
                hidden,
                integer(j.at("intermediate_size")),
                heads,
                integer(j.at("num_key_value_heads")),
                head_dimension,
                number(j.at("rms_norm_eps")),
                number(j.at("rope_theta"))
            },
            integer(j.at("vocab_size")),
            integer(j.at("num_hidden_layers")),
            integer(j.at("max_position_embeddings")),
            boolean(j.at("tie_word_embeddings"))
        };

        validate_config(c);

        std::optional<std::uint32_t> pad;

        if (j.contains("pad_token_id") &&
            !j.at("pad_token_id").is_null()) {
            pad = token_id(
                j.at("pad_token_id"), c.vocabulary_size
            );
        }

        return {
            c,
            token_id(j.at("bos_token_id"),
                     c.vocabulary_size),
            token_id(j.at("eos_token_id"),
                     c.vocabulary_size),
            pad
        };

    } catch (const Json::exception&) {
        throw std::invalid_argument(
            "Missing or malformed configuration field"
        );
    }
}

void validate_llama_inventory(
    const SafeTensorsReader& reader,
    const ModelConfig& config
) {
    validate_config(config);

    const auto& d = config.decoder;

    const auto h = d.hidden_size;
    const auto k = d.kv_heads * d.head_dimension;
    const auto m = d.intermediate_size;

    const auto expected =
        9 * config.layer_count +
        (config.tied_embeddings ? 2U : 3U);

    require(
        reader.entries().size() == expected,
        "Unexpected model tensor count"
    );

    expect_tensor(
        reader, "model.embed_tokens.weight",
        {config.vocabulary_size,h}
    );

    expect_tensor(reader, "model.norm.weight", {h});

    if (!config.tied_embeddings) {
        expect_tensor(
            reader, "lm_head.weight",
            {config.vocabulary_size,h}
        );
    }

    for (std::size_t l = 0;
         l < config.layer_count; ++l) {

        const auto p = prefix(l);

        expect_tensor(reader,p+"input_layernorm.weight",{h});
        expect_tensor(reader,p+"self_attn.q_proj.weight",{h,h});
        expect_tensor(reader,p+"self_attn.k_proj.weight",{k,h});
        expect_tensor(reader,p+"self_attn.v_proj.weight",{k,h});
        expect_tensor(reader,p+"self_attn.o_proj.weight",{h,h});
        expect_tensor(reader,p+"post_attention_layernorm.weight",{h});
        expect_tensor(reader,p+"mlp.gate_proj.weight",{m,h});
        expect_tensor(reader,p+"mlp.up_proj.weight",{m,h});
        expect_tensor(reader,p+"mlp.down_proj.weight",{h,m});
    }
}

std::unique_ptr<ModelPartition> load_llama_partition(
    SafeTensorsReader& reader,
    const ModelConfig& config,
    std::size_t first_layer,
    std::size_t layer_count,
    const MemoryBudget& budget
) {
    validate_config(config);

    require(
        first_layer < config.layer_count &&
        layer_count > 0 &&
        layer_count <= config.layer_count - first_layer,
        "Invalid requested model partition"
    );

    validate_llama_inventory(reader, config);

    const auto& d = config.decoder;
    const auto h = d.hidden_size;
    const auto k = d.kv_heads * d.head_dimension;
    const auto m = d.intermediate_size;

    const bool first = first_layer == 0;
    const bool last =
        first_layer + layer_count == config.layer_count;

    std::optional<Tensor> embeddings;
    std::optional<Tensor> final_norm;
    std::optional<Tensor> output;

    if (first || (last && config.tied_embeddings)) {
        embeddings.emplace(load_tensor(
            reader, "model.embed_tokens.weight",
            {config.vocabulary_size,h}, budget
        ));
    }

    if (last) {
        final_norm.emplace(load_tensor(
            reader, "model.norm.weight", {h}, budget
        ));

        if (!config.tied_embeddings) {
            output.emplace(load_tensor(
                reader, "lm_head.weight",
                {config.vocabulary_size,h}, budget
            ));
        }
    }

    std::vector<DecoderWeights> layers;
    layers.reserve(layer_count);

    for (std::size_t l = first_layer;
         l < first_layer + layer_count; ++l) {

        const auto p = prefix(l);

        layers.push_back(DecoderWeights{
            load_tensor(reader,p+"input_layernorm.weight",{h},budget),
            load_tensor(reader,p+"self_attn.q_proj.weight",{h,h},budget),
            load_tensor(reader,p+"self_attn.k_proj.weight",{k,h},budget),
            load_tensor(reader,p+"self_attn.v_proj.weight",{k,h},budget),
            load_tensor(reader,p+"self_attn.o_proj.weight",{h,h},budget),
            load_tensor(reader,p+"post_attention_layernorm.weight",{h},budget),
            load_tensor(reader,p+"mlp.gate_proj.weight",{m,h},budget),
            load_tensor(reader,p+"mlp.up_proj.weight",{m,h},budget),
            load_tensor(reader,p+"mlp.down_proj.weight",{h,m},budget)
        });
    }

    return std::make_unique<ModelPartition>(
        config,
        first_layer,
        std::move(layers),
        std::move(embeddings),
        std::move(final_norm),
        std::move(output),
        budget
    );
}

} // namespace brainkoala::core
