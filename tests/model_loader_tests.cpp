#include "brainkoala/core/model_loader.hpp"
#include "brainkoala/distributed/resident_partition.hpp"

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


namespace rp=brainkoala::distributed::resident;
namespace bp=brainkoala::protocol;

bp::Binding resident_binding(
    const bp::ModelDigest& digest,
    unsigned identity
) {

    bp::Binding result{};

    result.request[0]=static_cast<std::byte>(identity);

    result.session[0]=
        static_cast<std::byte>(identity+100U);

    result.epoch=1;
    result.sequence=0;
    result.model=digest;

    return result;
}

void test_resident() {

    const Fixture f("resident");

    f.write_config(config_json().dump());
    write_weights(f,true);

    const auto config=read_llama_config(f.config);

    SafeTensorsReader reader(f.weights);

    bp::ModelDigest pin{};
    pin[0]=std::byte{1};

    rp::Partition model(
        reader,config.model,0,3,131072,pin,1
    );

    const auto baseline=model.resident_bytes();

    require(
        baseline>0 &&
        model.memory().used_bytes==baseline,
        "Resident weight accounting failed"
    );

    const auto a=resident_binding(pin,1);
    const auto b=resident_binding(pin,2);

    auto invalid=a;
    invalid.epoch=2;

    require(
        !model.open(invalid,8),
        "Obsolete connection accepted"
    );

    invalid=a;
    invalid.model[0]=std::byte{2};

    require(
        !model.open(invalid,8),
        "Incorrect model revision accepted"
    );

    invalid=a;
    invalid.sequence=1;

    require(
        !model.open(invalid,8),
        "Nonzero initial sequence accepted"
    );

    require(
        !model.open(a,0) &&
        !model.open(a,9) &&
        model.memory().used_bytes==baseline,
        "Invalid capacity allocated session memory"
    );

    const auto first=model.open(a,8);

    require(first.has_value(),"First session failed");

    require(!model.open(a,8),"Duplicate session accepted");

    invalid=b;
    invalid.request=a.request;

    require(
        !model.open(invalid,8),
        "Duplicate request accepted"
    );

    invalid=b;
    invalid.session=a.session;

    require(
        !model.open(invalid,8),
        "Duplicate session identity accepted"
    );

    const auto second=model.open(b,8);

    require(
        second.has_value() &&
        model.active_sessions()==2,
        "Second session failed"
    );

    require(
        !model.open(resident_binding(pin,3),8),
        "Session slot limit exceeded"
    );

    require(!model.unload(),"Active model was unloaded");

    const std::array<std::uint32_t,1> token{2};

    expect_exception<std::invalid_argument>([&] {

        (void)model.forward_tokens(*first,1,token);

    });

    require(
        model.position(*first)==0 &&
        model.position(*second)==0,
        "Invalid position changed session state"
    );

    {
        const auto output=model.forward_tokens(
            *first,0,token
        );

        require(
            output.values().size()==5 &&
            model.position(*first)==1 &&
            model.position(*second)==0,
            "Independent session position failed"
        );

        require(
            model.close(*first) &&
            model.close(*second),
            "Session cleanup failed"
        );

        require(
            !model.unload(),
            "Model unloaded with an outstanding output"
        );
    }

    require(
        model.memory().used_bytes==baseline,
        "Session cleanup leaked payload memory"
    );

    const auto replacement=model.open(a,8);

    require(
        replacement.has_value() &&
        replacement->serial>first->serial &&
        model.position(*replacement)==0,
        "New session ticket was not fenced"
    );

    require(
        !model.close(*first),
        "Stale close affected replacement session"
    );

    expect_exception<std::invalid_argument>([&] {

        (void)model.position(*first);

    });

    require(
        model.close(*replacement) &&
        model.memory().used_bytes==baseline &&
        model.unload() &&
        !model.loaded() &&
        model.memory().used_bytes==0,
        "Complete resident model cleanup failed"
    );

    require(
        !model.open(a,8),
        "Unloaded model accepted another session"
    );

    std::cout
        << "RESIDENT PORTABLE ACCEPTANCE: PASSED\n";
}

bp::ModelDigest resident_digest(std::string_view hex) {

    require(hex.size()==64,"Invalid model digest length");

    const auto digit=[](char value)->unsigned {

        if (value>='0' && value<='9') {
            return static_cast<unsigned>(value-'0');
        }

        if (value>='a' && value<='f') {
            return static_cast<unsigned>(value-'a'+10);
        }

        throw std::invalid_argument("Invalid model digest");
    };

    bp::ModelDigest result{};

    for (std::size_t i=0;i<result.size();++i) {

        result[i]=static_cast<std::byte>(
            digit(hex[2*i])*16U+digit(hex[2*i+1])
        );
    }

    return result;
}

void test_resident_real(
    const char* config_path,
    const char* weights_path,
    const char* output_path,
    const char* digest
) {

    require(
        std::endian::native==std::endian::little &&
        sizeof(float)==4,
        "Real reference export requires little-endian FP32"
    );

    const auto pin=resident_digest(digest);

    const auto config=read_llama_config(config_path);

    require(
        config.model.layer_count==30 &&
        config.model.decoder.hidden_size==576 &&
        config.model.vocabulary_size==49152,
        "Unexpected real model configuration"
    );

    const std::array<std::size_t,3> limits{
        320ULL*1024*1024,
        192ULL*1024*1024,
        320ULL*1024*1024
    };

    const std::array<std::size_t,3> expected_weights{
        254850048,141603840,254852352
    };

    std::array<std::unique_ptr<rp::Partition>,3> models;

    {

        SafeTensorsReader reader(weights_path);

        validate_llama_inventory(reader,config.model);

        for (std::size_t i=0;i<models.size();++i) {

            models[i]=std::make_unique<rp::Partition>(
                reader,config.model,
                i*10,10,limits[i],pin,1
            );

            require(
                models[i]->resident_bytes()==expected_weights[i],
                "Unexpected retained partition weight bytes"
            );

            std::cout
                << "RESIDENT_LOAD stage=" << i
                << " bytes=" << models[i]->resident_bytes()
                << std::endl;
        }

    } // Close weight-file reader before session execution.

    using Tickets=std::array<rp::Ticket,3>;

    const auto open=[&](unsigned identity) {

        Tickets tickets{};

        for (std::size_t i=0;i<models.size();++i) {

            const auto ticket=models[i]->open(
                resident_binding(pin,identity),128
            );

            require(
                ticket.has_value(),
                "Real resident session open failed"
            );

            tickets[i]=*ticket;

            require(
                models[i]->position(tickets[i])==0,
                "New session did not start at zero"
            );
        }

        return tickets;
    };

    const auto usage=[&] {

        std::array<std::size_t,3> bytes{};

        for (std::size_t i=0;i<models.size();++i) {
            bytes[i]=models[i]->memory().used_bytes;
        }

        return bytes;
    };

    const auto close=[&](const Tickets& tickets) {

        for (std::size_t i=0;i<models.size();++i) {

            require(
                models[i]->close(tickets[i]),
                "Real resident session close failed"
            );
        }
    };

    const auto position=[&](
        const Tickets& tickets,std::size_t expected
    ) {

        for (std::size_t i=0;i<models.size();++i) {

            require(
                models[i]->position(tickets[i])==expected,
                "Real partition session position mismatch"
            );
        }
    };

    const auto execute=[&](
        const Tickets& tickets,
        std::size_t pos,
        std::uint32_t id,
        std::ofstream& output
    ) {

        const std::array<std::uint32_t,1> token{id};

        const auto x=models[0]->forward_tokens(
            tickets[0],pos,token
        );

        const auto y=models[1]->forward_hidden(
            tickets[1],pos,x
        );

        const auto z=models[2]->forward_hidden(
            tickets[2],pos,y
        );

        require(
            z.values().size()==49152,
            "Unexpected resident output size"
        );

        output.write(
            reinterpret_cast<const char*>(z.values().data()),
            static_cast<std::streamsize>(
                z.values().size()*sizeof(float)
            )
        );

        require(bool(output),"Real output write failed");

        position(tickets,pos+1);
    };

    const std::filesystem::path out(output_path);

    std::ofstream a_file(
        out/"a.f32",std::ios::binary
    );

    std::ofstream b_file(
        out/"b.f32",std::ios::binary
    );

    std::ofstream c_file(
        out/"c.f32",std::ios::binary
    );

    require(
        bool(a_file) && bool(b_file) && bool(c_file),
        "Cannot open real numerical results"
    );

    const std::array<std::uint32_t,8> a_tokens{
        1,42,42,123,49151,7,198,123
    };

    const std::array<std::uint32_t,3> b_tokens{
        1,42,123
    };

    const auto a=open(1);
    const auto a_only=usage();

    const auto b=open(2);
    const auto both=usage();

    for (std::size_t i=0;i<models.size();++i) {

        require(
            both[i]>a_only[i] &&
            a_only[i]>expected_weights[i] &&
            models[i]->active_sessions()==2,
            "Independent KV allocations not observed"
        );
    }

    for (std::size_t i=0;i<b_tokens.size();++i) {

        execute(a,i,a_tokens[i],a_file);

        position(b,i);

        execute(b,i,b_tokens[i],b_file);

        position(a,i+1);
    }

    close(b);

    require(
        usage()==a_only,
        "Closing B changed A or leaked B cache memory"
    );

    position(a,b_tokens.size());

    for (
        std::size_t i=b_tokens.size();
        i<a_tokens.size();
        ++i
    ) {

        execute(a,i,a_tokens[i],a_file);
    }

    close(a);

    require(
        usage()==expected_weights,
        "First two sessions leaked payload memory"
    );

    std::cout
        << "INTERLEAVED_REAL_SESSIONS: PASSED\n"
        << "SESSION_RELEASE_RETAINS_WEIGHTS: PASSED\n";

    // Deliberately reuse A's logical binding to verify
    // the local serial fences the old execution ticket.
    const auto c=open(1);

    for (std::size_t i=0;i<models.size();++i) {

        require(
            c[i].serial>a[i].serial &&
            !models[i]->close(a[i]),
            "Obsolete session cleanup accepted"
        );
    }

    for (std::size_t i=0;i<a_tokens.size();++i) {

        execute(c,i,a_tokens[i],c_file);
    }

    close(c);

    require(
        usage()==expected_weights,
        "Repeated session leaked payload memory"
    );

    a_file.close();
    b_file.close();
    c_file.close();

    require(
        bool(a_file) && bool(b_file) && bool(c_file),
        "Numerical output close failed"
    );

    std::cout
        << "REPEATED_SESSION_WITHOUT_RELOAD: PASSED\n"
        << "OBSOLETE_SESSION_TICKETS: REJECTED\n";

    for (std::size_t i=0;i<models.size();++i) {

        const auto peak=models[i]->memory().peak_bytes;

        require(
            models[i]->active_sessions()==0 &&
            peak<=limits[i] &&
            models[i]->unload() &&
            models[i]->memory().used_bytes==0,
            "Real resident model unload failed"
        );

        std::cout
            << "RESIDENT_UNLOAD stage=" << i
            << " peak=" << peak
            << " bytes=0\n";
    }

    std::cout
        << "REAL_RESIDENT_ACCEPTANCE: PASSED\n";
}


} // namespace

int main(int argc, char** argv) {
    try {
        require(argc >= 2,"Expected test name");

        const std::string_view name(argv[1]);

        if (name == "resident-real") {

            require(
                argc == 6,
                "Expected config, weights, output and model digest"
            );

            test_resident_real(
                argv[2],argv[3],argv[4],argv[5]
            );

        } else if (name == "resident") {

            require(argc == 2,"Unexpected resident arguments");

            test_resident();

        } else if (name == "real") {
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
