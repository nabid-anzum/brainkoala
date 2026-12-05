#include "brainkoala/core/safetensors.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using namespace brainkoala::core;

namespace {

using Bytes = std::vector<unsigned char>;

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

    throw std::runtime_error(
        "Expected exception was not raised"
    );
}

struct Fixture final {
    std::filesystem::path path;

    explicit Fixture(std::string_view name)
        : path(
            std::string("bk-weights-") +
            std::string(name) +
            ".safetensors"
        ) {}

    ~Fixture() {
        std::error_code error;
        std::filesystem::remove(path, error);
    }

    void write(
        const std::string& header,
        const Bytes& payload,
        std::uint64_t declared_length =
            std::numeric_limits<std::uint64_t>::max()
    ) const {

        std::ofstream out(
            path,
            std::ios::binary | std::ios::trunc
        );

        require(
            static_cast<bool>(out),
            "Fixture open failed"
        );

        const auto length =
            declared_length ==
                std::numeric_limits<std::uint64_t>::max()
            ? static_cast<std::uint64_t>(header.size())
            : declared_length;

        std::array<unsigned char, 8> prefix{};

        for (std::size_t i = 0; i < 8; ++i) {
            prefix[i] = static_cast<unsigned char>(
                (length >> (8 * i)) & 0xFFU
            );
        }

        out.write(
            reinterpret_cast<const char*>(prefix.data()),
            static_cast<std::streamsize>(prefix.size())
        );

        out.write(
            header.data(),
            static_cast<std::streamsize>(header.size())
        );

        if (!payload.empty()) {
            out.write(
                reinterpret_cast<const char*>(
                    payload.data()
                ),
                static_cast<std::streamsize>(
                    payload.size()
                )
            );
        }

        out.close();

        require(
            static_cast<bool>(out),
            "Fixture write failed"
        );
    }
};

std::string descriptor(
    std::string_view dtype,
    std::string_view shape,
    std::string_view offsets
) {
    return
        "{\"dtype\":\"" + std::string(dtype) +
        "\",\"shape\":" + std::string(shape) +
        ",\"data_offsets\":" +
        std::string(offsets) + "}";
}

std::string entry(
    std::string_view name,
    std::string_view dtype,
    std::string_view shape,
    std::string_view offsets
) {
    return "\"" + std::string(name) + "\":" +
        descriptor(dtype, shape, offsets);
}

std::string one(
    std::string_view dtype = "F32",
    std::string_view shape = "[1]",
    std::string_view offsets = "[0,4]"
) {
    return "{" + entry("weight", dtype, shape, offsets)
        + "}";
}

void reject(
    const Fixture& fixture,
    const std::string& header,
    const Bytes& payload
) {
    fixture.write(header, payload);

    bool rejected = false;

    try {
        const SafeTensorsReader reader(fixture.path);
        (void)reader;

    } catch (const std::invalid_argument&) {
        rejected = true;

    } catch (const std::length_error&) {
        rejected = true;
    }

    require(rejected, "Malformed model was accepted");
}

void test_formats() {
    const Fixture f("formats");

    const auto header =
        "{" +
        entry("float", "F32", "[2]", "[0,8]") + "," +
        entry("half", "F16", "[2]", "[8,12]") + "," +
        entry("brain", "BF16", "[2]", "[12,16]") +
        ",\"__metadata__\":{\"format\":\"pt\"}}";

    f.write(
        header + "   ",
        {
            0x00,0x00,0x80,0x3F,
            0x00,0x00,0x20,0xC0,
            0x00,0x3C,0x00,0xC1,
            0x80,0x3F,0x20,0xC0
        }
    );

    const MemoryBudget budget(4096);
    SafeTensorsReader reader(f.path);

    require(reader.entries().size() == 3,
            "Tensor count mismatch");

    const std::array<std::size_t,1> shape{2};

    for (const auto name : {"float", "half", "brain"}) {

        const auto tensor =
            reader.load(name, shape, budget);

        require(
            tensor.values()[0] == 1.0F &&
            tensor.values()[1] == -2.5F,
            "Weight decoding mismatch"
        );
    }

    require(budget.snapshot().used_bytes == 0,
            "Weight loading leaked memory");
}

void test_numeric() {
    const Fixture f("numeric");

    f.write(
        one("F16", "[4]", "[0,8]"),
        {
            0x01,0x00,
            0x00,0x80,
            0xFF,0x7B,
            0x00,0xBC
        }
    );

    const MemoryBudget budget(4096);
    SafeTensorsReader reader(f.path);

    const auto tensor = reader.load(
        "weight",
        std::array<std::size_t,1>{4},
        budget
    );

    require(
        tensor.values()[0] == std::ldexp(1.0F,-24),
        "FP16 subnormal mismatch"
    );

    require(
        tensor.values()[1] == 0.0F &&
        std::signbit(tensor.values()[1]),
        "FP16 signed zero mismatch"
    );

    require(tensor.values()[2] == 65504.0F,
            "FP16 maximum mismatch");

    require(tensor.values()[3] == -1.0F,
            "FP16 negative value mismatch");
}

void test_header() {
    const Fixture f("header");

    f.write("{}", {}, 0);

    expect_exception<std::length_error>([&] {
        const SafeTensorsReader reader(f.path);
        (void)reader;
    });

    f.write("{}", {}, 5000000);

    expect_exception<std::length_error>([&] {
        const SafeTensorsReader reader(f.path);
        (void)reader;
    });

    f.write("{}", {}, 100);

    expect_exception<std::length_error>([&] {
        const SafeTensorsReader reader(f.path);
        (void)reader;
    });

    reject(f, "{}", {});
    reject(f, " " + one(), Bytes(4));
}

void test_json() {
    const Fixture f("json");

    reject(
        f,
        "{" +
        entry("weight","F32","[1]","[0,4]") + "," +
        entry("weight","F32","[1]","[0,4]") + "}",
        Bytes(4)
    );

    reject(
        f,
        R"({"weight":{"dtype":"F16","dtype":"F32","shape":[1],"data_offsets":[0,4]}})",
        Bytes(4)
    );

    auto embedded_nul = one();
    embedded_nul.push_back('\0');
    embedded_nul += "unexpected";

    reject(f, embedded_nul, Bytes(4));

    reject(f, one() + "{}", Bytes(4));

    reject(
        f,
        R"({"__metadata__":{"nested":[[[[[[[[[[1]]]]]]]]]]}})",
        {}
    );

    reject(
        f,
        R"({"__metadata__":{"not_string":42}})",
        {}
    );
}

void test_schema() {
    const Fixture f("schema");

    reject(f, one("I8"), Bytes(4));
    reject(f, one("F32","[-1]"), Bytes(4));
    reject(f, one("F32","[0]"), Bytes(4));
    reject(f, one("F32","[]"), Bytes(4));
    reject(f, one("F32","[1.0]"), Bytes(4));

    reject(
        f,
        one("F32","[18446744073709551615,2]"),
        Bytes(4)
    );

    reject(
        f,
        one("F32","[1,1,1,1,1,1,1,1,1,1,1,1]"),
        Bytes(4)
    );

    reject(
        f,
        R"({"weight":{"dtype":"F32","shape":[1],"data_offsets":[0,4],"extra":true}})",
        Bytes(4)
    );
}

void test_ranges() {
    const Fixture f("ranges");

    reject(f, one(), Bytes(3));
    reject(f, one(), Bytes(5));

    reject(
        f,
        one("F32","[1]","[1,5]"),
        Bytes(5)
    );

    reject(
        f,
        one("F32","[1]","[0,8]"),
        Bytes(8)
    );

    reject(
        f,
        "{" +
        entry("a","F32","[1]","[0,4]") + "," +
        entry("b","F32","[1]","[2,6]") + "}",
        Bytes(6)
    );

    reject(
        f,
        "{" +
        entry("a","F32","[1]","[0,4]") + "," +
        entry("b","F32","[1]","[8,12]") + "}",
        Bytes(12)
    );
}

void test_selective() {
    const Fixture f("selective");

    f.write(
        "{" +
        entry("valid","F32","[1]","[0,4]") + "," +
        entry("invalid","F32","[1]","[4,8]") +
        "}",
        {
            0x00,0x00,0x80,0x3F,
            0x00,0x00,0x80,0x7F
        }
    );

    const MemoryBudget budget(4096);
    SafeTensorsReader reader(f.path);

    const std::array<std::size_t,1> shape{1};

    {
        const auto valid =
            reader.load("valid", shape, budget);

        require(valid.values()[0] == 1.0F,
                "Selective loading failed");
    }

    expect_exception<std::invalid_argument>([&] {
        (void)reader.load("invalid", shape, budget);
    });

    expect_exception<std::out_of_range>([&] {
        (void)reader.load("missing", shape, budget);
    });

    expect_exception<std::invalid_argument>([&] {
        (void)reader.load(
            "valid",
            std::array<std::size_t,1>{2},
            budget
        );
    });

    require(budget.snapshot().used_bytes == 0,
            "Failed load leaked memory");
}

void test_budget() {
    const Fixture f("budget");

    f.write(
        one("F32","[1]","[0,4]"),
        {0x00,0x00,0x80,0x3F}
    );

    SafeTensorsReader reader(f.path);

    const std::array<std::size_t,1> shape{1};

    const MemoryBudget insufficient(4);

    expect_exception<std::length_error>([&] {
        (void)reader.load(
            "weight", shape, insufficient
        );
    });

    require(
        insufficient.snapshot().used_bytes == 0,
        "Failed scratch allocation leaked memory"
    );

    const MemoryBudget exact(8);

    {
        const auto weight =
            reader.load("weight", shape, exact);

        require(weight.values()[0] == 1.0F,
                "Exact-budget load failed");

        require(exact.snapshot().used_bytes == 4,
                "Scratch reservation was not released");

        require(exact.snapshot().peak_bytes == 8,
                "Scratch allocation was not accounted");
    }

    require(exact.snapshot().used_bytes == 0,
            "Weight reservation was not released");
}

// Integration probe for the previously selected,
// pinned SmolLM2-135M-Instruct revision.
//
// These dimensions are model-specific test fixtures,
// not hardcoded engine dimensions.
void test_real(const std::filesystem::path& path) {
    SafeTensorsReader reader(path);

    const MemoryBudget budget(
        16ULL * 1024ULL * 1024ULL
    );

    const auto& embedding =
        reader.info("model.embed_tokens.weight");

    require(
        embedding.shape ==
            std::vector<std::size_t>{49152,576},
        "Unexpected model embedding shape"
    );

    {
        const auto query = reader.load(
            "model.layers.10.self_attn.q_proj.weight",
            std::array<std::size_t,2>{576,576},
            budget
        );

        const auto key = reader.load(
            "model.layers.10.self_attn.k_proj.weight",
            std::array<std::size_t,2>{192,576},
            budget
        );

        const auto gate = reader.load(
            "model.layers.10.mlp.gate_proj.weight",
            std::array<std::size_t,2>{1536,576},
            budget
        );

        for (const Tensor* tensor : {&query,&key,&gate}) {
            require(
                std::any_of(
                    tensor->values().begin(),
                    tensor->values().end(),
                    [](float value) {
                        return value != 0.0F;
                    }
                ),
                "Unexpected all-zero model tensor"
            );
        }

        std::cout
            << "Model tensor descriptors: "
            << reader.entries().size()
            << '\n'
            << "Real decoded FP32 payload bytes: "
            << budget.snapshot().used_bytes
            << '\n'
            << "Peak decoded payload and scratch: "
            << budget.snapshot().peak_bytes
            << '\n';
    }

    require(
        budget.snapshot().used_bytes == 0,
        "Real weight loading leaked reservations"
    );

    std::cout
        << "Real selective weight loading: PASSED\n";
}

} // namespace

int main(int argc, char** argv) {
    try {
        require(argc >= 2, "Expected test name");

        const std::string_view name(argv[1]);

        if (name == "real") {
            require(argc == 3, "Expected model path");
            test_real(argv[2]);

        } else {
            require(argc == 2, "Unexpected arguments");

            if (name == "formats") {
                test_formats();
            } else if (name == "numeric") {
                test_numeric();
            } else if (name == "header") {
                test_header();
            } else if (name == "json") {
                test_json();
            } else if (name == "schema") {
                test_schema();
            } else if (name == "ranges") {
                test_ranges();
            } else if (name == "selective") {
                test_selective();
            } else if (name == "budget") {
                test_budget();
            } else {
                throw std::invalid_argument(
                    "Unknown test"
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
