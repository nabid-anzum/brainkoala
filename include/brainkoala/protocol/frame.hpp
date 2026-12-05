#pragma once

#include "brainkoala/core/tensor.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>

namespace brainkoala::protocol {

using Byte = std::byte;
using Identifier = std::array<Byte,16>;
using ModelDigest = std::array<Byte,32>;

inline constexpr std::size_t header_bytes = 96;
inline constexpr std::uint16_t wire_version = 1;

inline constexpr std::uint32_t hard_payload_limit =
    16U*1024U*1024U;

enum class Kind : std::uint16_t {
    tokens = 1,
    activation = 2,
    logits = 3,
    cancel = 4,
    acknowledgement = 5
};

struct Binding final {
    Identifier request{};
    Identifier session{};
    std::uint64_t epoch = 0;
    std::uint64_t sequence = 0;
    ModelDigest model{};

    bool operator==(const Binding&) const = default;
};

struct Header final {
    Kind kind = Kind::tokens;
    Binding binding{};
    std::uint32_t payload_bytes = 0;
};

struct Expected final {
    Kind kind;
    Binding binding;
};

struct Limits final {
    std::uint32_t hidden_size;
    std::uint32_t vocabulary_size;
    std::uint32_t context_limit;
    std::uint32_t max_rows = 256;

    std::uint32_t max_payload_bytes =
        hard_payload_limit;
};

struct Layout final {
    std::uint32_t position = 0;
    std::uint32_t rows = 0;
    std::uint32_t width = 0;
};

void validate_limits(const Limits& limits);

// An exact expected-message check, not an
// authentication or replay-protection mechanism.
void require_expected(
    const Header& header,
    const Expected& expected
);

class Decoder;

class Frame final {
public:
    Frame(const Frame&) = delete;
    Frame& operator=(const Frame&) = delete;
    Frame(Frame&&) = delete;
    Frame& operator=(Frame&&) = delete;

    ~Frame() = default;

    [[nodiscard]]
    const Header& header() const noexcept;

    [[nodiscard]]
    std::span<const Byte> wire() const noexcept;

    [[nodiscard]]
    Layout layout() const;

    void copy_tokens(
        std::span<std::uint32_t> destination
    ) const;

    [[nodiscard]]
    core::Tensor decode_tensor(
        const core::MemoryBudget& budget
    ) const;

    [[nodiscard]]
    static std::unique_ptr<Frame> make_tokens(
        const Binding& binding,
        std::uint32_t position,
        std::span<const std::uint32_t> ids,
        const Limits& limits,
        const core::MemoryBudget& budget
    );

    [[nodiscard]]
    static std::unique_ptr<Frame> make_tensor(
        Kind kind,
        const Binding& binding,
        std::uint32_t position,
        const core::Tensor& tensor,
        const Limits& limits,
        const core::MemoryBudget& budget
    );

    [[nodiscard]]
    static std::unique_ptr<Frame> make_control(
        Kind kind,
        const Binding& binding,
        const Limits& limits,
        const core::MemoryBudget& budget
    );

private:
    friend class Decoder;

    Frame(
        const Header& header,
        const core::MemoryBudget& budget
    );

    const Header header_;
    core::MemoryBudget::Lease reservation_;
    std::unique_ptr<Byte[]> bytes_;
};

// Serialized, incremental decoder.
//
// feed() consumes at most one frame and returns the
// number of bytes consumed. Unconsumed input belongs
// to the caller. take() transfers the complete frame.
//
// Any malformed input or resource failure poisons
// the decoder. The transport must close that stream.
//
// An optional Expected binding is fixed for the
// lifetime of the decoder. Session-level sequencing
// and changing assignments belong to a higher layer.

class Decoder final {
public:
    Decoder(
        Limits limits,
        const core::MemoryBudget& budget,
        std::optional<Expected> expected =
            std::nullopt
    );

    Decoder(const Decoder&) = delete;
    Decoder& operator=(const Decoder&) = delete;
    Decoder(Decoder&&) = delete;
    Decoder& operator=(Decoder&&) = delete;

    [[nodiscard]]
    std::size_t feed(std::span<const Byte> input);

    [[nodiscard]]
    bool ready() const noexcept;

    [[nodiscard]]
    bool failed() const noexcept;

    [[nodiscard]]
    std::unique_ptr<Frame> take();

    // Call at end-of-stream. Rejects truncated input.
    void finish();

private:
    Limits limits_;
    core::MemoryBudget budget_;
    std::optional<Expected> expected_;

    std::array<Byte,header_bytes+12> prefix_{};

    std::size_t prefix_used_ = 0;
    std::size_t prefix_needed_ = header_bytes;
    std::size_t filled_ = 0;

    std::optional<Header> header_;
    std::unique_ptr<Frame> frame_;

    bool failed_ = false;
};

} // namespace brainkoala::protocol
