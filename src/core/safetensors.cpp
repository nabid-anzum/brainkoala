#include "brainkoala/core/safetensors.hpp"

#include <json.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <set>
#include <stdexcept>
#include <utility>

namespace brainkoala::core {

namespace {

using Json = nlohmann::json;

constexpr std::uint64_t max_header_bytes =
    4ULL * 1024ULL * 1024ULL;

constexpr std::size_t max_tensors = 16384;
constexpr std::size_t max_json_events = 500000;
constexpr int max_json_depth = 8;
constexpr std::size_t decode_chunk_bytes = 4096;

static_assert(sizeof(float) == 4);
static_assert(std::numeric_limits<float>::is_iec559);

std::uint64_t little_endian(
    const unsigned char* bytes,
    std::size_t count
) {
    std::uint64_t result = 0;

    for (std::size_t i = 0; i < count; ++i) {
        result |=
            static_cast<std::uint64_t>(bytes[i])
            << (8 * i);
    }

    return result;
}

std::uint64_t unsigned_integer(const Json& value) {
    if (!value.is_number_unsigned()) {
        throw std::invalid_argument(
            "Expected unsigned JSON integer"
        );
    }

    return value.get<std::uint64_t>();
}

WeightDType parse_dtype(const Json& value) {
    if (!value.is_string()) {
        throw std::invalid_argument("Invalid tensor dtype");
    }

    const auto& dtype =
        value.get_ref<const std::string&>();

    if (dtype == "F32") {
        return WeightDType::f32;
    }

    if (dtype == "F16") {
        return WeightDType::f16;
    }

    if (dtype == "BF16") {
        return WeightDType::bf16;
    }

    throw std::invalid_argument(
        "Unsupported weight dtype"
    );
}

std::size_t element_bytes(WeightDType dtype) {
    return dtype == WeightDType::f32 ? 4 : 2;
}

Json parse_header(const std::string& header) {
    if (header.empty() ||
        header.front() != '{' ||
        header.find('\0') != std::string::npos) {
        throw std::invalid_argument(
            "Invalid SafeTensors JSON header"
        );
    }

    std::size_t events = 0;

    // The default JSON object representation would
    // otherwise overwrite duplicate keys.
    std::vector<std::set<std::string>> objects;

    const Json::parser_callback_t callback =
        [&](int depth,
            Json::parse_event_t event,
            Json& value) {

            if (depth < 0 ||
                depth > max_json_depth ||
                ++events > max_json_events) {
                throw std::length_error(
                    "JSON complexity limit exceeded"
                );
            }

            switch (event) {
                case Json::parse_event_t::object_start:
                    objects.emplace_back();
                    break;

                case Json::parse_event_t::object_end:
                    if (objects.empty()) {
                        throw std::invalid_argument(
                            "Invalid JSON object state"
                        );
                    }

                    objects.pop_back();
                    break;

                case Json::parse_event_t::key: {
                    if (objects.empty()) {
                        throw std::invalid_argument(
                            "Invalid JSON key state"
                        );
                    }

                    const auto& key =
                        value.get_ref<const std::string&>();

                    if (key.find('\0') != std::string::npos ||
                        !objects.back().insert(key).second) {
                        throw std::invalid_argument(
                            "Duplicate or invalid JSON key"
                        );
                    }

                    break;
                }

                default:
                    break;
            }

            return true;
        };

    try {
        auto result = Json::parse(
            header,
            callback,
            true,
            false
        );

        if (!result.is_object() || !objects.empty()) {
            throw std::invalid_argument(
                "Invalid SafeTensors root object"
            );
        }

        return result;

    } catch (const Json::exception&) {
        throw std::invalid_argument(
            "Malformed SafeTensors JSON"
        );
    }
}

float decode_element(
    const unsigned char* bytes,
    WeightDType dtype
) {
    float result = 0.0F;

    if (dtype == WeightDType::f32) {

        result = std::bit_cast<float>(
            static_cast<std::uint32_t>(
                little_endian(bytes, 4)
            )
        );

    } else if (dtype == WeightDType::bf16) {

        const auto bits =
            static_cast<std::uint32_t>(
                little_endian(bytes, 2)
            ) << 16;

        result = std::bit_cast<float>(bits);

    } else {

        const auto bits =
            static_cast<std::uint16_t>(
                little_endian(bytes, 2)
            );

        const bool negative =
            (bits & 0x8000U) != 0;

        const auto exponent =
            static_cast<int>(
                (bits >> 10) & 0x1FU
            );

        const auto mantissa =
            static_cast<unsigned int>(
                bits & 0x03FFU
            );

        if (exponent == 31) {
            throw std::invalid_argument(
                "Nonfinite FP16 weight"
            );
        }

        if (exponent == 0) {
            result = std::ldexp(
                static_cast<float>(mantissa),
                -24
            );
        } else {
            result = std::ldexp(
                static_cast<float>(
                    1024U + mantissa
                ),
                exponent - 25
            );
        }

        if (negative) {
            result = -result;
        }
    }

    if (!std::isfinite(result)) {
        throw std::invalid_argument(
            "Nonfinite model weight"
        );
    }

    return result;
}

} // namespace

void SafeTensorsReader::read_exact(
    char* output,
    std::size_t bytes
) {
    if (bytes >
        static_cast<std::size_t>(
            std::numeric_limits<std::streamsize>::max()
        )) {
        throw std::length_error(
            "File read length exceeds stream limit"
        );
    }

    if (!file_.read(
            output,
            static_cast<std::streamsize>(bytes)
        )) {
        throw std::runtime_error(
            "Incomplete SafeTensors file read"
        );
    }
}

SafeTensorsReader::SafeTensorsReader(
    const std::filesystem::path& path
)
    : file_(path, std::ios::binary) {

    if (!file_) {
        throw std::runtime_error(
            "Cannot open SafeTensors file"
        );
    }

    file_.seekg(0, std::ios::end);

    const auto end = file_.tellg();

    if (end < std::streampos(8)) {
        throw std::invalid_argument(
            "Truncated SafeTensors file"
        );
    }

    file_size_ = static_cast<std::uint64_t>(
        static_cast<std::streamoff>(end)
    );

    file_.seekg(0, std::ios::beg);

    std::array<unsigned char, 8> prefix{};

    read_exact(
        reinterpret_cast<char*>(prefix.data()),
        prefix.size()
    );

    const auto header_size =
        little_endian(prefix.data(), prefix.size());

    if (header_size == 0 ||
        header_size > max_header_bytes ||
        header_size > file_size_ - 8) {
        throw std::length_error(
            "Invalid SafeTensors header length"
        );
    }

    std::string header(
        static_cast<std::size_t>(header_size),
        '\0'
    );

    read_exact(header.data(), header.size());

    data_start_ = 8 + header_size;

    const auto payload_size =
        file_size_ - data_start_;

    const auto root = parse_header(header);

    std::vector<
        std::pair<std::uint64_t, std::uint64_t>
    > ranges;

    for (auto item = root.begin();
         item != root.end(); ++item) {

        const auto& name = item.key();
        const auto& descriptor = item.value();

        if (name == "__metadata__") {

            if (!descriptor.is_object()) {
                throw std::invalid_argument(
                    "Invalid SafeTensors metadata"
                );
            }

            for (const auto& value : descriptor) {
                if (!value.is_string()) {
                    throw std::invalid_argument(
                        "Metadata values must be strings"
                    );
                }
            }

            continue;
        }

        if (entries_.size() >= max_tensors ||
            name.empty() ||
            name.size() > 1024 ||
            !descriptor.is_object() ||
            descriptor.size() != 3 ||
            !descriptor.contains("dtype") ||
            !descriptor.contains("shape") ||
            !descriptor.contains("data_offsets")) {
            throw std::invalid_argument(
                "Invalid tensor descriptor"
            );
        }

        TensorInfo info{
            parse_dtype(descriptor.at("dtype")),
            {},
            0,
            0
        };

        const auto& dimensions =
            descriptor.at("shape");

        if (!dimensions.is_array() ||
            dimensions.empty() ||
            dimensions.size() > TensorShape::max_rank) {
            throw std::invalid_argument(
                "Unsupported tensor rank"
            );
        }

        for (const auto& dimension : dimensions) {

            const auto value =
                unsigned_integer(dimension);

            if (value == 0 ||
                value >
                    std::numeric_limits<std::size_t>::max()) {
                throw std::length_error(
                    "Invalid tensor dimension"
                );
            }

            info.shape.push_back(
                static_cast<std::size_t>(value)
            );
        }

        const TensorShape shape(
            std::span<const std::size_t>(info.shape)
        );

        const auto& offsets =
            descriptor.at("data_offsets");

        if (!offsets.is_array() ||
            offsets.size() != 2) {
            throw std::invalid_argument(
                "Invalid tensor offsets"
            );
        }

        info.begin = unsigned_integer(offsets.at(0));
        info.end = unsigned_integer(offsets.at(1));

        const auto width = element_bytes(info.dtype);

        if (shape.elements() >
            std::numeric_limits<std::uint64_t>::max() /
                width) {
            throw std::length_error(
                "Tensor byte length overflow"
            );
        }

        const auto expected_bytes =
            static_cast<std::uint64_t>(
                shape.elements()
            ) * width;

        if (info.begin >= info.end ||
            info.end > payload_size ||
            info.end - info.begin != expected_bytes) {
            throw std::invalid_argument(
                "Invalid tensor payload range"
            );
        }

        ranges.emplace_back(info.begin, info.end);

        entries_.emplace(name, std::move(info));
    }

    if (entries_.empty()) {
        throw std::invalid_argument(
            "Model contains no supported tensors"
        );
    }

    std::sort(ranges.begin(), ranges.end());

    std::uint64_t previous_end = 0;

    for (const auto& range : ranges) {

        if (range.first != previous_end) {
            throw std::invalid_argument(
                "Overlapping or unindexed payload bytes"
            );
        }

        previous_end = range.second;
    }

    if (previous_end != payload_size) {
        throw std::invalid_argument(
            "Unindexed trailing model payload"
        );
    }
}

const SafeTensorsReader::Entries&
SafeTensorsReader::entries() const noexcept {
    return entries_;
}

const TensorInfo&
SafeTensorsReader::info(std::string_view name) const {
    const auto found = entries_.find(name);

    if (found == entries_.end()) {
        throw std::out_of_range(
            "Model tensor not found"
        );
    }

    return found->second;
}

Tensor SafeTensorsReader::load(
    std::string_view name,
    std::span<const std::size_t> expected_dimensions,
    const MemoryBudget& budget
) {
    const auto& descriptor = info(name);

    if (expected_dimensions.size() !=
            descriptor.shape.size() ||
        !std::equal(
            expected_dimensions.begin(),
            expected_dimensions.end(),
            descriptor.shape.begin()
        )) {
        throw std::invalid_argument(
            "Model tensor shape mismatch"
        );
    }

    Tensor output(expected_dimensions, budget);

    const auto width =
        element_bytes(descriptor.dtype);

    const auto chunk_size =
        static_cast<std::size_t>(
            std::min<std::uint64_t>(
                descriptor.end - descriptor.begin,
                decode_chunk_bytes
            )
        );

    const auto scratch_lease =
        budget.reserve(chunk_size);

    std::vector<unsigned char> scratch(chunk_size);

    file_.clear();

    file_.seekg(
        static_cast<std::streamoff>(
            data_start_ + descriptor.begin
        ),
        std::ios::beg
    );

    if (!file_) {
        throw std::runtime_error(
            "Cannot seek to tensor payload"
        );
    }

    auto destination = output.values();

    std::size_t offset = 0;

    while (offset < destination.size()) {

        const auto count = std::min(
            destination.size() - offset,
            chunk_size / width
        );

        read_exact(
            reinterpret_cast<char*>(scratch.data()),
            count * width
        );

        for (std::size_t i = 0; i < count; ++i) {

            destination[offset + i] = decode_element(
                scratch.data() + i * width,
                descriptor.dtype
            );
        }

        offset += count;
    }

    return output;
}

} // namespace brainkoala::core
