#include "brainkoala/protocol/frame.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace brainkoala::protocol {
namespace {

static_assert(
    sizeof(float) == 4 &&
    std::numeric_limits<float>::is_iec559
);

constexpr std::array<Byte,4> magic{
    Byte{0x42},Byte{0x4B},Byte{0x50},Byte{0x31}
};

void require(bool ok,const char* message) {
    if (!ok) {
        throw std::invalid_argument(message);
    }
}

std::uint64_t read_be(
    std::span<const Byte> input,
    std::size_t offset,
    std::size_t count
) {
    std::uint64_t value = 0;

    for (std::size_t i=0; i<count; ++i) {
        value = (value << 8U) |
            std::to_integer<std::uint64_t>(
                input[offset+i]
            );
    }

    return value;
}

std::uint32_t read32(
    std::span<const Byte> input,
    std::size_t offset
) {
    return static_cast<std::uint32_t>(
        read_be(input,offset,4)
    );
}

void write_be(
    std::span<Byte> output,
    std::size_t offset,
    std::size_t count,
    std::uint64_t value
) {
    for (std::size_t i=count; i>0; --i) {

        output[offset+i-1] = static_cast<Byte>(
            static_cast<unsigned char>(value & 0xFFU)
        );

        value >>= 8U;
    }
}

template<std::size_t N>
bool nonzero(const std::array<Byte,N>& value) {

    return std::any_of(
        value.begin(),value.end(),
        [](Byte b) { return b != Byte{0}; }
    );
}

bool control(Kind kind) {
    return kind == Kind::cancel ||
        kind == Kind::acknowledgement;
}

bool tensor_kind(Kind kind) {
    return kind == Kind::activation ||
        kind == Kind::logits;
}

std::size_t prefix_bytes(Kind kind) {
    switch (kind) {
        case Kind::tokens:
            return 8;
        case Kind::activation:
        case Kind::logits:
            return 12;
        case Kind::cancel:
        case Kind::acknowledgement:
            return 0;
    }

    throw std::invalid_argument(
        "Unknown protocol message type"
    );
}

std::uint32_t expected_width(
    Kind kind,const Limits& limits
) {
    require(tensor_kind(kind),"Not a tensor frame");

    return kind == Kind::activation
        ? limits.hidden_size
        : limits.vocabulary_size;
}

std::uint32_t checked_payload(
    Kind kind,
    const Layout& shape,
    const Limits& limits
) {
    if (control(kind)) {
        require(
            shape.position == 0 &&
            shape.rows == 0 &&
            shape.width == 0,
            "Unexpected control payload"
        );

        return 0;
    }

    require(
        shape.rows > 0 &&
        shape.rows <= limits.max_rows &&
        shape.position < limits.context_limit &&
        shape.rows <=
            limits.context_limit-shape.position,
        "Invalid token position or row count"
    );

    std::uint64_t length = 0;

    if (kind == Kind::tokens) {

        require(shape.width == 0,
                "Unexpected token width");

        length = 8ULL+4ULL*shape.rows;

    } else {

        require(
            tensor_kind(kind) &&
            shape.width == expected_width(
                kind,limits
            ),
            "Unexpected tensor width"
        );

        length = 12ULL+
            4ULL*shape.rows*shape.width;
    }

    require(
        length <= limits.max_payload_bytes,
        "Payload exceeds configured limit"
    );

    return static_cast<std::uint32_t>(length);
}

void validate_header(
    const Header& h,const Limits& limits
) {
    require(
        nonzero(h.binding.request) &&
        nonzero(h.binding.session) &&
        nonzero(h.binding.model) &&
        h.binding.epoch != 0,
        "Invalid request/session/model binding"
    );

    require(
        h.payload_bytes <= limits.max_payload_bytes,
        "Oversized protocol payload"
    );

    if (control(h.kind)) {

        require(
            h.payload_bytes == 0,
            "Control frames must have empty payload"
        );

    } else if (h.kind == Kind::tokens) {

        require(
            h.payload_bytes >= 12 &&
            (h.payload_bytes-8U)%4U == 0 &&
            (h.payload_bytes-8U)/4U <=
                limits.max_rows,
            "Invalid token payload length"
        );

    } else {

        require(
            tensor_kind(h.kind),
            "Unknown protocol message type"
        );

        const std::uint64_t stride =
            4ULL*expected_width(h.kind,limits);

        require(
            h.payload_bytes > 12 &&
            (h.payload_bytes-12U)%stride == 0 &&
            (h.payload_bytes-12U)/stride <=
                limits.max_rows,
            "Invalid tensor payload length"
        );
    }
}

void write_header(
    const Header& h,std::span<Byte> output
) {
    std::copy(
        magic.begin(),magic.end(),output.begin()
    );

    write_be(output,4,2,wire_version);

    write_be(
        output,6,2,
        static_cast<std::uint16_t>(h.kind)
    );

    write_be(output,8,4,h.payload_bytes);
    write_be(output,12,4,0);

    std::copy(
        h.binding.request.begin(),
        h.binding.request.end(),
        output.begin()+16
    );

    std::copy(
        h.binding.session.begin(),
        h.binding.session.end(),
        output.begin()+32
    );

    write_be(output,48,8,h.binding.epoch);
    write_be(output,56,8,h.binding.sequence);

    std::copy(
        h.binding.model.begin(),
        h.binding.model.end(),
        output.begin()+64
    );
}

Header read_header(
    std::span<const Byte> input,
    const Limits& limits
) {
    require(
        input.size() == header_bytes,
        "Incomplete protocol header"
    );

    require(
        std::equal(
            magic.begin(),magic.end(),
            input.begin()
        ),
        "Invalid protocol magic"
    );

    require(
        read_be(input,4,2) == wire_version,
        "Unsupported protocol version"
    );

    require(
        read32(input,12) == 0,
        "Reserved header bits must be zero"
    );

    Header h;

    h.kind = static_cast<Kind>(
        read_be(input,6,2)
    );

    h.payload_bytes = read32(input,8);

    std::copy_n(
        input.begin()+16,16,
        h.binding.request.begin()
    );

    std::copy_n(
        input.begin()+32,16,
        h.binding.session.begin()
    );

    h.binding.epoch = read_be(input,48,8);
    h.binding.sequence = read_be(input,56,8);

    std::copy_n(
        input.begin()+64,32,
        h.binding.model.begin()
    );

    validate_header(h,limits);

    return h;
}

Layout read_layout(
    Kind kind,std::span<const Byte> prefix
) {
    if (control(kind)) {
        return {};
    }

    Layout result{
        read32(prefix,0),
        read32(prefix,4),
        0
    };

    if (tensor_kind(kind)) {
        result.width = read32(prefix,8);
    }

    return result;
}

void validate_data(
    const Frame& frame,const Limits& limits
) {
    const auto kind = frame.header().kind;

    if (control(kind)) return;

    const auto payload =
        frame.wire().subspan(header_bytes);

    if (kind == Kind::tokens) {

        for (std::size_t i=8;
             i<payload.size(); i+=4) {

            require(
                read32(payload,i) <
                    limits.vocabulary_size,
                "Token outside model vocabulary"
            );
        }

    } else {

        for (std::size_t i=12;
             i<payload.size(); i+=4) {

            const float value =
                std::bit_cast<float>(
                    read32(payload,i)
                );

            require(
                std::isfinite(value),
                "Non-finite tensor value"
            );
        }
    }
}

} // namespace

void validate_limits(const Limits& limits) {
    require(
        limits.hidden_size > 0 &&
        limits.hidden_size <= 262144 &&
        limits.vocabulary_size > 0 &&
        limits.vocabulary_size <= 262144 &&
        limits.context_limit > 0 &&
        limits.context_limit <= 1048576 &&
        limits.max_rows > 0 &&
        limits.max_rows <= 256 &&
        limits.max_payload_bytes >= 16 &&
        limits.max_payload_bytes <=
            hard_payload_limit,
        "Unsupported protocol limits"
    );
}

void require_expected(
    const Header& header,
    const Expected& expected
) {
    require(
        header.kind == expected.kind &&
        header.binding == expected.binding,
        "Unexpected frame identity or sequence"
    );
}

Frame::Frame(
    const Header& header,
    const core::MemoryBudget& budget
)
    : header_(header),
      reservation_(
          budget.reserve(
              header_bytes+header.payload_bytes
          )
      ),
      bytes_(
          std::make_unique<Byte[]>(
              header_bytes+header.payload_bytes
          )
      ) {

    write_header(
        header_,
        std::span<Byte>(
            bytes_.get(),header_bytes
        )
    );
}

const Header& Frame::header() const noexcept {
    return header_;
}

std::span<const Byte>
Frame::wire() const noexcept {

    return {
        bytes_.get(),
        header_bytes+header_.payload_bytes
    };
}

Layout Frame::layout() const {

    return read_layout(
        header_.kind,
        wire().subspan(header_bytes)
    );
}

std::unique_ptr<Frame> Frame::make_tokens(
    const Binding& binding,
    std::uint32_t position,
    std::span<const std::uint32_t> ids,
    const Limits& limits,
    const core::MemoryBudget& budget
) {
    validate_limits(limits);

    require(
        !ids.empty() &&
        ids.size() <= limits.max_rows,
        "Invalid token batch size"
    );

    const Layout shape{
        position,
        static_cast<std::uint32_t>(ids.size()),
        0
    };

    const Header h{
        Kind::tokens,binding,
        checked_payload(Kind::tokens,shape,limits)
    };

    validate_header(h,limits);

    for (const auto id : ids) {
        require(
            id < limits.vocabulary_size,
            "Token outside model vocabulary"
        );
    }

    auto result = std::unique_ptr<Frame>(
        new Frame(h,budget)
    );

    std::span<Byte> data(
        result->bytes_.get()+header_bytes,
        h.payload_bytes
    );

    write_be(data,0,4,position);
    write_be(data,4,4,shape.rows);

    for (std::size_t i=0;i<ids.size();++i) {
        write_be(data,8+i*4,4,ids[i]);
    }

    return result;
}

std::unique_ptr<Frame> Frame::make_tensor(
    Kind kind,
    const Binding& binding,
    std::uint32_t position,
    const core::Tensor& tensor,
    const Limits& limits,
    const core::MemoryBudget& budget
) {
    validate_limits(limits);

    require(tensor_kind(kind),"Invalid tensor kind");

    const auto& dims = tensor.shape();

    require(
        dims.rank() == 2 &&
        dims.dimension(0) <= limits.max_rows &&
        dims.dimension(1) ==
            expected_width(kind,limits),
        "Unsupported wire tensor shape"
    );

    const Layout shape{
        position,
        static_cast<std::uint32_t>(
            dims.dimension(0)
        ),
        static_cast<std::uint32_t>(
            dims.dimension(1)
        )
    };

    const Header h{
        kind,binding,
        checked_payload(kind,shape,limits)
    };

    validate_header(h,limits);

    for (const auto value : tensor.values()) {
        require(
            std::isfinite(value),
            "Non-finite tensor value"
        );
    }

    auto result = std::unique_ptr<Frame>(
        new Frame(h,budget)
    );

    std::span<Byte> data(
        result->bytes_.get()+header_bytes,
        h.payload_bytes
    );

    write_be(data,0,4,position);
    write_be(data,4,4,shape.rows);
    write_be(data,8,4,shape.width);

    const auto values = tensor.values();

    for (std::size_t i=0;i<values.size();++i) {

        write_be(
            data,12+i*4,4,
            std::bit_cast<std::uint32_t>(
                values[i]
            )
        );
    }

    return result;
}

std::unique_ptr<Frame> Frame::make_control(
    Kind kind,
    const Binding& binding,
    const Limits& limits,
    const core::MemoryBudget& budget
) {
    validate_limits(limits);

    require(control(kind),"Invalid control kind");

    const Header h{kind,binding,0};

    validate_header(h,limits);

    return std::unique_ptr<Frame>(
        new Frame(h,budget)
    );
}

void Frame::copy_tokens(
    std::span<std::uint32_t> destination
) const {
    require(
        header_.kind == Kind::tokens &&
        destination.size() == layout().rows,
        "Incorrect token destination"
    );

    const auto data =
        wire().subspan(header_bytes);

    for (std::size_t i=0;i<destination.size();++i) {
        destination[i] = read32(data,8+i*4);
    }
}

core::Tensor Frame::decode_tensor(
    const core::MemoryBudget& budget
) const {
    require(
        tensor_kind(header_.kind),
        "Frame does not contain a tensor"
    );

    const auto dims = layout();

    core::Tensor result(
        std::array<std::size_t,2>{
            dims.rows,dims.width
        },
        budget
    );

    const auto payload =
        wire().subspan(header_bytes);

    auto output = result.values();

    for (std::size_t i=0;i<output.size();++i) {

        output[i] = std::bit_cast<float>(
            read32(payload,12+i*4)
        );
    }

    return result;
}

Decoder::Decoder(
    Limits limits,
    const core::MemoryBudget& budget,
    std::optional<Expected> expected
)
    : limits_(limits),
      budget_(budget),
      expected_(std::move(expected)) {

    validate_limits(limits_);
}

bool Decoder::ready() const noexcept {

    return !failed_ && frame_ &&
        filled_ == frame_->wire().size();
}

bool Decoder::failed() const noexcept {
    return failed_;
}

std::size_t Decoder::feed(
    std::span<const Byte> input
) {
    if (failed_) {
        throw std::logic_error("Decoder is poisoned");
    }

    if (ready()) return 0;

    std::size_t consumed = 0;

    try {

        // Validate the fixed header and small shape
        // prefix before allocating a complete frame.

        while (!frame_) {

            const auto amount = std::min(
                input.size()-consumed,
                prefix_needed_-prefix_used_
            );

            if (amount != 0) {

                const auto part =
                    input.subspan(consumed,amount);

                std::copy(
                    part.begin(),part.end(),
                    prefix_.data()+prefix_used_
                );

                consumed += amount;
                prefix_used_ += amount;
            }

            if (prefix_used_ < prefix_needed_) {
                return consumed;
            }

            if (!header_) {

                header_ = read_header(
                    std::span<const Byte>(prefix_)
                        .first(header_bytes),
                    limits_
                );

                if (expected_) {
                    require_expected(
                        *header_,*expected_
                    );
                }

                prefix_needed_ = header_bytes+
                    prefix_bytes(header_->kind);

                if (prefix_used_ < prefix_needed_) {
                    continue;
                }
            }

            const auto shape = read_layout(
                header_->kind,
                std::span<const Byte>(prefix_)
                    .subspan(
                        header_bytes,
                        prefix_needed_-header_bytes
                    )
            );

            require(
                checked_payload(
                    header_->kind,shape,limits_
                ) == header_->payload_bytes,
                "Payload length and shape disagree"
            );

            frame_ = std::unique_ptr<Frame>(
                new Frame(*header_,budget_)
            );

            std::copy_n(
                prefix_.begin(),prefix_needed_,
                frame_->bytes_.get()
            );

            filled_ = prefix_needed_;
        }

        const auto amount = std::min(
            input.size()-consumed,
            frame_->wire().size()-filled_
        );

        if (amount != 0) {

            const auto part =
                input.subspan(consumed,amount);

            std::copy(
                part.begin(),part.end(),
                frame_->bytes_.get()+filled_
            );

            consumed += amount;
            filled_ += amount;
        }

        if (filled_ == frame_->wire().size()) {
            validate_data(*frame_,limits_);
        }

        return consumed;

    } catch (...) {

        frame_.reset();
        failed_ = true;

        throw;
    }
}

std::unique_ptr<Frame> Decoder::take() {

    if (!ready()) {
        throw std::logic_error(
            "No complete validated frame"
        );
    }

    auto result = std::move(frame_);

    header_.reset();

    prefix_used_ = 0;
    prefix_needed_ = header_bytes;
    filled_ = 0;

    return result;
}

void Decoder::finish() {

    if (failed_) {
        throw std::logic_error("Decoder is poisoned");
    }

    if (prefix_used_ != 0 && !ready()) {

        frame_.reset();
        failed_ = true;

        throw std::invalid_argument(
            "Truncated protocol frame"
        );
    }
}

} // namespace brainkoala::protocol
