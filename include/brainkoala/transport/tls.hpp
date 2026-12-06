#pragma once

#include "brainkoala/protocol/frame.hpp"

#include <chrono>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <string_view>

namespace brainkoala::transport {

using Clock = std::chrono::steady_clock;
using Deadline = Clock::time_point;

enum class Role {
    controller,
    worker
};

enum class Failure {
    authentication,
    tls,
    io,
    deadline,
    cancelled,
    peer_closed,
    closed
};

class Error final : public std::runtime_error {
public:
    Error(Failure reason,const char* message);

    [[nodiscard]]
    Failure reason() const noexcept;

private:
    Failure reason_;
};

struct Credentials final {
    std::string trust_file;
    std::string certificate_file;
    std::string private_key_file;
};

// Owns an already-connected native socket descriptor.
// Ownership transfers to TlsChannel on construction.

class Socket final {
public:
    explicit Socket(int descriptor) noexcept;
    ~Socket() noexcept;

    Socket(Socket&& other) noexcept;

    Socket(const Socket&) = delete;
    Socket& operator=(const Socket&) = delete;
    Socket& operator=(Socket&&) = delete;

    [[nodiscard]]
    int get() const noexcept;

private:
    int descriptor_;
};

class TlsContext final {
public:
    TlsContext(Role role,const Credentials& credentials);
    ~TlsContext();

    TlsContext(const TlsContext&) = delete;
    TlsContext& operator=(const TlsContext&) = delete;
    TlsContext(TlsContext&&) = delete;
    TlsContext& operator=(TlsContext&&) = delete;

private:
    friend class TlsChannel;

    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Initial Linux socket backend.
//
// A channel has one serialized I/O owner. Concurrent
// operations on one channel are not supported.
//
// The executable must ignore SIGPIPE before creating
// channels and preserve that process signal policy.
//
// A different thread may request cancellation through
// the supplied stop_token.
//
// Every failed I/O operation permanently closes the
// connection. No stream resynchronization is attempted.

class TlsChannel final {
public:
    TlsChannel(
        const TlsContext& context,
        Socket socket,
        std::string_view expected_peer,
        Deadline deadline,
        std::stop_token stop = {}
    );

    ~TlsChannel();

    TlsChannel(const TlsChannel&) = delete;
    TlsChannel& operator=(const TlsChannel&) = delete;
    TlsChannel(TlsChannel&&) = delete;
    TlsChannel& operator=(TlsChannel&&) = delete;

    [[nodiscard]]
    bool is_open() const noexcept;

    void send(
        const protocol::Frame& frame,
        Deadline deadline,
        std::stop_token stop = {}
    );

    // Low-level stream adapter, also used to exercise
    // fragmentation and combined frames in tests.
    // Incoming bytes always pass through the codec.

    void write_wire(
        std::span<const protocol::Byte> bytes,
        Deadline deadline,
        std::stop_token stop = {}
    );

    [[nodiscard]]
    std::unique_ptr<protocol::Frame> receive(
        const protocol::Limits& limits,
        const core::MemoryBudget& budget,
        Deadline deadline,
        std::optional<protocol::Expected> expected =
            std::nullopt,
        std::stop_token stop = {}
    );

    // Exact bounded control-record read.
    // The caller defines and validates the control schema.
    // Unconsumed plaintext remains buffered.
    void read_wire_exact(
        std::span<protocol::Byte> destination,
        Deadline deadline,
        std::stop_token stop = {}
    );

    // Bounded TLS close_notify exchange.
    void shutdown(
        Deadline deadline,
        std::stop_token stop = {}
    );

    // Immediate nonblocking connection disposal.
    void close() noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace brainkoala::transport
