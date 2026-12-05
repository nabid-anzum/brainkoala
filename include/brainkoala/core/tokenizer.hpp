#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace brainkoala::core {

enum class SpecialTokenPolicy {
    recognize,
    literal,
    reject
};

struct ChatMessage final {
    std::string role;
    std::string content;
};

class ByteLevelTokenizer final {
public:
    static constexpr std::size_t max_input_bytes = 16384;
    static constexpr std::size_t max_token_count = 65536;
    static constexpr std::size_t max_decoded_bytes = 1048576;

    ByteLevelTokenizer(
        const std::filesystem::path& tokenizer,
        const std::filesystem::path& tokenizer_config,
        std::size_t vocabulary_size
    );

    ~ByteLevelTokenizer();

    ByteLevelTokenizer(const ByteLevelTokenizer&) = delete;
    ByteLevelTokenizer& operator=(
        const ByteLevelTokenizer&
    ) = delete;

    [[nodiscard]]
    std::size_t vocabulary_size() const noexcept;

    [[nodiscard]]
    std::uint32_t bos_token_id() const noexcept;

    [[nodiscard]]
    std::uint32_t eos_token_id() const noexcept;

    [[nodiscard]]
    std::vector<std::uint32_t> encode(
        std::string_view text,
        SpecialTokenPolicy policy =
            SpecialTokenPolicy::reject,
        std::size_t token_limit = 8192
    ) const;

    [[nodiscard]]
    std::string decode(
        std::span<const std::uint32_t> ids,
        bool skip_special = true
    ) const;

    [[nodiscard]]
    std::string format_chat(
        std::span<const ChatMessage> messages,
        bool generation_prompt = true
    ) const;

    [[nodiscard]]
    std::vector<std::uint32_t> encode_chat(
        std::span<const ChatMessage> messages,
        std::size_t token_limit = 8192
    ) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace brainkoala::core
