#include "brainkoala/transport/tls.hpp"

#include <openssl/ssl.h>
#include <openssl/err.h>
#include <openssl/x509v3.h>
#include <openssl/opensslv.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <csignal>
#include <utility>

#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

static_assert(OPENSSL_VERSION_MAJOR == 3);
static_assert(OPENSSL_VERSION_MINOR == 5);
static_assert(OPENSSL_VERSION_PATCH == 10);

namespace brainkoala::transport {
namespace {

using namespace std::chrono_literals;

using NativeContext =
    std::unique_ptr<SSL_CTX,decltype(&SSL_CTX_free)>;

using NativeConnection =
    std::unique_ptr<SSL,decltype(&SSL_free)>;

using Certificate =
    std::unique_ptr<X509,decltype(&X509_free)>;

constexpr unsigned host_flags =
    X509_CHECK_FLAG_NO_WILDCARDS |
    X509_CHECK_FLAG_NEVER_CHECK_SUBJECT;

constexpr std::size_t buffer_size = 16384;

void require(bool ok,const char* message) {
    if (!ok) {
        throw Error(Failure::tls,message);
    }
}

void check_time(
    Deadline deadline,
    std::stop_token stop
) {
    if (stop.stop_requested()) {
        throw Error(
            Failure::cancelled,
            "Transport operation cancelled"
        );
    }

    if (Clock::now() >= deadline) {
        throw Error(
            Failure::deadline,
            "Transport deadline exceeded"
        );
    }
}

void begin_operation(
    Deadline deadline,
    std::stop_token stop
) {
    check_time(deadline,stop);

    if (deadline > Clock::now()+120s) {
        throw std::invalid_argument(
            "Transport deadline exceeds 120 seconds"
        );
    }
}

bool valid_path(const std::string& path) {
    return !path.empty() &&
           path.size() <= 4096 &&
           path.find('\0') == std::string::npos;
}

bool valid_name(std::string_view name) {
    if (
        name.empty() ||
        name.size()>253 ||
        name.front()=='.' ||
        name.back()=='.'
    ) {
        return false;
    }

    std::size_t start = 0;

    while (start < name.size()) {

        auto end = name.find('.',start);

        if (end==std::string_view::npos) {
            end=name.size();
        }

        const auto label =
            name.substr(start,end-start);

        if (
            label.empty() ||
            label.size()>63 ||
            label.front()=='-' ||
            label.back()=='-'
        ) {
            return false;
        }

        for (const char c : label) {
            if (
                !((c>='a' && c<='z') ||
                  (c>='A' && c<='Z') ||
                  (c>='0' && c<='9') ||
                  c=='-')
            ) {
                return false;
            }
        }

        start=end+1;
    }

    return true;
}

void configure_socket(int fd) {

    // OpenSSL's ordinary socket BIO may write to
    // a disconnected socket. Fail safely unless
    // the owning application established SIG_IGN.

    struct sigaction action {};

    if (
        ::sigaction(SIGPIPE,nullptr,&action)!=0 ||
        action.sa_handler!=SIG_IGN
    ) {
        throw Error(
            Failure::io,
            "Application must ignore SIGPIPE"
        );
    }

    int type=0;
    socklen_t size=sizeof(type);

    if (
        ::getsockopt(
            fd,SOL_SOCKET,SO_TYPE,&type,&size
        )!=0 ||
        type!=SOCK_STREAM
    ) {
        throw Error(
            Failure::io,
            "Expected connected stream socket"
        );
    }

    int protocol=0;
    size=sizeof(protocol);

    if (
        ::getsockopt(
            fd,SOL_SOCKET,SO_PROTOCOL,
            &protocol,&size
        )!=0 ||
        protocol!=IPPROTO_TCP
    ) {
        throw Error(
            Failure::io,
            "Expected TCP socket"
        );
    }

    sockaddr_storage peer {};
    size=sizeof(peer);

    if (
        ::getpeername(
            fd,reinterpret_cast<sockaddr*>(&peer),
            &size
        )!=0 ||
        (peer.ss_family!=AF_INET &&
         peer.ss_family!=AF_INET6)
    ) {
        throw Error(
            Failure::io,
            "Socket is not connected"
        );
    }

    const int flags=::fcntl(fd,F_GETFL);
    const int fdflags=::fcntl(fd,F_GETFD);

    if (
        flags<0 ||
        fdflags<0 ||
        ::fcntl(fd,F_SETFL,flags|O_NONBLOCK)<0 ||
        ::fcntl(fd,F_SETFD,fdflags|FD_CLOEXEC)<0
    ) {
        throw Error(
            Failure::io,
            "Socket configuration failed"
        );
    }
}

void wait_ready(
    int fd,
    short events,
    Deadline deadline,
    std::stop_token stop
) {
    for (;;) {

        check_time(deadline,stop);

        const auto remaining =
            std::chrono::ceil<
                std::chrono::milliseconds
            >(deadline-Clock::now());

        const int timeout = static_cast<int>(
            std::clamp(
                remaining.count(),
                decltype(remaining.count()){1},
                decltype(remaining.count()){25}
            )
        );

        pollfd item{fd,events,0};

        const int result=::poll(
            &item,1,timeout
        );

        if (result<0) {

            if (errno==EINTR) continue;

            throw Error(
                Failure::io,
                "Socket poll failed"
            );
        }

        if (result==0) continue;

        if ((item.revents&POLLNVAL)!=0) {
            throw Error(
                Failure::io,
                "Invalid socket descriptor"
            );
        }

        // Let OpenSSL handle readable data and
        // report connection closure or TLS errors.

        if (
            (item.revents&
             (events|POLLERR|POLLHUP))!=0
        ) {
            return;
        }
    }
}

} // namespace

Error::Error(
    Failure reason,const char* message
) : std::runtime_error(message),
    reason_(reason) {}

Failure Error::reason() const noexcept {
    return reason_;
}

Socket::Socket(int descriptor) noexcept
    : descriptor_(descriptor) {}

Socket::~Socket() noexcept {
    if (descriptor_>=0) {
        ::close(descriptor_);
    }
}

Socket::Socket(Socket&& other) noexcept
    : descriptor_(
        std::exchange(other.descriptor_,-1)
    ) {}

int Socket::get() const noexcept {
    return descriptor_;
}

struct TlsContext::Impl final {

    Role role;

    NativeContext context;

    Impl(
        Role selected,
        const Credentials& credentials
    )
        : role(selected),
          context(
              SSL_CTX_new(
                  selected==Role::controller
                      ? TLS_server_method()
                      : TLS_client_method()
              ),
              SSL_CTX_free
          ) {

        if (
            role!=Role::controller &&
            role!=Role::worker
        ) {
            throw std::invalid_argument(
                "Invalid TLS role"
            );
        }

        if (
            !valid_path(credentials.trust_file) ||
            !valid_path(credentials.certificate_file) ||
            !valid_path(credentials.private_key_file)
        ) {
            throw std::invalid_argument(
                "Explicit TLS credentials required"
            );
        }

        require(
            OpenSSL_version_num()==OPENSSL_VERSION_NUMBER,
            "OpenSSL runtime version mismatch"
        );

        require(
            bool(context),
            "TLS context allocation failed"
        );

        auto* ctx=context.get();

        require(
            SSL_CTX_set_min_proto_version(
                ctx,TLS1_3_VERSION
            )==1 &&
            SSL_CTX_set_max_proto_version(
                ctx,TLS1_3_VERSION
            )==1,
            "Cannot enforce TLS 1.3"
        );

        SSL_CTX_set_security_level(ctx,2);

        SSL_CTX_set_verify(
            ctx,
            role==Role::controller
                ? SSL_VERIFY_PEER |
                  SSL_VERIFY_FAIL_IF_NO_PEER_CERT
                : SSL_VERIFY_PEER,
            nullptr
        );

        SSL_CTX_set_verify_depth(ctx,2);
        SSL_CTX_set_max_cert_list(ctx,65536);

        SSL_CTX_set_session_cache_mode(
            ctx,SSL_SESS_CACHE_OFF
        );

        SSL_CTX_set_options(
            ctx,
            SSL_OP_NO_TICKET |
            SSL_OP_NO_COMPRESSION |
            SSL_OP_NO_RENEGOTIATION
        );

        require(
            SSL_CTX_set_max_early_data(ctx,0)==1,
            "Cannot disable TLS early data"
        );

        if (role==Role::controller) {
            require(
                SSL_CTX_set_num_tickets(ctx,0)==1,
                "Cannot disable TLS session tickets"
            );
        }

        // No interactive password prompt from a
        // background connection-handling operation.

        SSL_CTX_set_default_passwd_cb(
            ctx,
            [](char*,int,int,void*) -> int {
                return 0;
            }
        );

        require(
            SSL_CTX_load_verify_locations(
                ctx,
                credentials.trust_file.c_str(),
                nullptr
            )==1,
            "Explicit trust anchor loading failed"
        );

        require(
            SSL_CTX_use_certificate_chain_file(
                ctx,
                credentials.certificate_file.c_str()
            )==1 &&
            SSL_CTX_use_PrivateKey_file(
                ctx,
                credentials.private_key_file.c_str(),
                SSL_FILETYPE_PEM
            )==1 &&
            SSL_CTX_check_private_key(ctx)==1,
            "Certificate/private key loading failed"
        );
    }
};

TlsContext::TlsContext(
    Role role,const Credentials& credentials
) : impl_(std::make_unique<Impl>(
        role,credentials
    )) {}

TlsContext::~TlsContext()=default;

struct TlsChannel::Impl final {

    Socket socket;
    NativeConnection connection;

    std::array<protocol::Byte,buffer_size> input{};

    std::size_t offset=0;
    std::size_t available=0;

    Impl(
        Socket owned,
        const TlsContext::Impl& context,
        std::string_view expected,
        Deadline deadline,
        std::stop_token stop
    )
        : socket(std::move(owned)),
          connection(
              SSL_new(context.context.get()),
              SSL_free
          ) {

        begin_operation(deadline,stop);

        if (!valid_name(expected)) {
            throw std::invalid_argument(
                "Invalid expected peer DNS identity"
            );
        }

        configure_socket(socket.get());

        require(
            bool(connection),
            "TLS connection allocation failed"
        );

        auto* ssl=connection.get();

        require(
            SSL_set_fd(ssl,socket.get())==1,
            "TLS socket attachment failed"
        );

        SSL_set_mode(
            ssl,SSL_MODE_ENABLE_PARTIAL_WRITE
        );

        SSL_set_hostflags(ssl,host_flags);

        const std::string name(expected);

        if (context.role==Role::worker) {

            SSL_set_connect_state(ssl);

            require(
                SSL_set1_host(
                    ssl,name.c_str()
                )==1 &&
                SSL_set_tlsext_host_name(
                    ssl,name.c_str()
                )==1,
                "Cannot configure controller identity"
            );

        } else {

            SSL_set_accept_state(ssl);
        }

        for (;;) {

            check_time(deadline,stop);

            ERR_clear_error();

            const int result=SSL_do_handshake(ssl);

            if (result==1) break;

            retry(result,deadline,stop);
        }

        check_time(deadline,stop);

        require(
            SSL_version(ssl)==TLS1_3_VERSION &&
            SSL_session_reused(ssl)==0,
            "Unexpected negotiated TLS policy"
        );

        Certificate peer(
            SSL_get1_peer_certificate(ssl),
            X509_free
        );

        if (
            !peer ||
            SSL_get_verify_result(ssl)!=X509_V_OK ||
            X509_check_host(
                peer.get(),
                name.c_str(),
                name.size(),
                host_flags,
                nullptr
            )!=1
        ) {
            throw Error(
                Failure::authentication,
                "Peer certificate identity rejected"
            );
        }

        // No application I/O is possible through
        // this object before all checks succeed.
    }

    void retry(
        int result,
        Deadline deadline,
        std::stop_token stop
    ) {
        auto* ssl=connection.get();

        const int error=SSL_get_error(
            ssl,result
        );

        if (error==SSL_ERROR_WANT_READ) {
            wait_ready(
                socket.get(),POLLIN,deadline,stop
            );
            return;
        }

        if (error==SSL_ERROR_WANT_WRITE) {
            wait_ready(
                socket.get(),POLLOUT,deadline,stop
            );
            return;
        }

        if (SSL_get_verify_result(ssl)!=X509_V_OK) {
            throw Error(
                Failure::authentication,
                "Peer certificate verification failed"
            );
        }

        if (error==SSL_ERROR_ZERO_RETURN) {
            throw Error(
                Failure::peer_closed,
                "Peer closed TLS connection"
            );
        }

        if (error==SSL_ERROR_SYSCALL) {
            throw Error(
                Failure::io,
                "TLS socket I/O failed"
            );
        }

        throw Error(
            Failure::tls,
            "TLS operation failed"
        );
    }

    void refill(
        Deadline deadline,
        std::stop_token stop
    ) {
        offset=0;
        available=0;

        for (;;) {

            check_time(deadline,stop);
            ERR_clear_error();

            std::size_t count=0;

            const int result=SSL_read_ex(
                connection.get(),
                input.data(),
                input.size(),
                &count
            );

            if (result==1) {

                require(
                    count>0 && count<=input.size(),
                    "Invalid TLS read count"
                );

                available=count;
                return;
            }

            retry(result,deadline,stop);
        }
    }
};

TlsChannel::TlsChannel(
    const TlsContext& context,
    Socket socket,
    std::string_view expected_peer,
    Deadline deadline,
    std::stop_token stop
) : impl_(std::make_unique<Impl>(
        std::move(socket),
        *context.impl_,
        expected_peer,
        deadline,
        stop
    )) {}

TlsChannel::~TlsChannel()=default;

bool TlsChannel::is_open() const noexcept {
    return bool(impl_);
}

void TlsChannel::close() noexcept {
    impl_.reset();
}

void TlsChannel::send(
    const protocol::Frame& frame,
    Deadline deadline,
    std::stop_token stop
) {
    write_wire(frame.wire(),deadline,stop);
}

void TlsChannel::write_wire(
    std::span<const protocol::Byte> bytes,
    Deadline deadline,
    std::stop_token stop
) {
    if (!impl_) {
        throw Error(
            Failure::closed,
            "TLS channel closed"
        );
    }

    try {

        begin_operation(deadline,stop);

        if (
            bytes.empty() ||
            bytes.size() >
                protocol::header_bytes+
                protocol::hard_payload_limit
        ) {
            throw std::invalid_argument(
                "Invalid wire write size"
            );
        }

        std::size_t offset=0;

        while (offset<bytes.size()) {

            check_time(deadline,stop);

            const auto count=std::min(
                buffer_size,bytes.size()-offset
            );

            std::size_t written=0;

            ERR_clear_error();

            const int result=SSL_write_ex(
                impl_->connection.get(),
                bytes.data()+offset,
                count,
                &written
            );

            if (result==1) {

                require(
                    written>0 && written<=count,
                    "Invalid TLS write count"
                );

                offset+=written;

            } else {

                // Retry using the same pointer and
                // length after WANT_READ/WANT_WRITE.
                impl_->retry(result,deadline,stop);
            }
        }

        check_time(deadline,stop);

    } catch (...) {

        close();
        throw;
    }
}

std::unique_ptr<protocol::Frame>
TlsChannel::receive(
    const protocol::Limits& limits,
    const core::MemoryBudget& budget,
    Deadline deadline,
    std::optional<protocol::Expected> expected,
    std::stop_token stop
) {
    if (!impl_) {
        throw Error(
            Failure::closed,
            "TLS channel closed"
        );
    }

    try {

        begin_operation(deadline,stop);

        protocol::Decoder decoder(
            limits,budget,std::move(expected)
        );

        while (!decoder.ready()) {

            check_time(deadline,stop);

            if (impl_->offset==impl_->available) {
                impl_->refill(deadline,stop);
            }

            const auto data=
                std::span<const protocol::Byte>(
                    impl_->input
                ).subspan(
                    impl_->offset,
                    impl_->available-impl_->offset
                );

            const auto used=decoder.feed(data);

            if (
                used>data.size() ||
                (used==0 && !decoder.ready())
            ) {
                throw std::logic_error(
                    "Protocol decoder made no progress"
                );
            }

            impl_->offset+=used;
        }

        check_time(deadline,stop);

        // Any unread bytes remain in the fixed-size
        // buffer for the next frame receive operation.

        return decoder.take();

    } catch (...) {

        close();
        throw;
    }
}

void TlsChannel::read_wire_exact(
    std::span<protocol::Byte> destination,
    Deadline deadline,
    std::stop_token stop
) {
    if (!impl_) {
        throw Error(Failure::closed,"TLS channel closed");
    }

    try {
        begin_operation(deadline,stop);

        if (destination.empty() || destination.size()>4096) {
            throw std::invalid_argument(
                "Invalid control record read size"
            );
        }

        std::size_t written=0;

        while (written<destination.size()) {

            check_time(deadline,stop);

            if (impl_->offset==impl_->available) {
                impl_->refill(deadline,stop);
            }

            const auto count=std::min(
                destination.size()-written,
                impl_->available-impl_->offset
            );

            std::copy_n(
                impl_->input.data()+impl_->offset,
                count,
                destination.data()+written
            );

            impl_->offset+=count;
            written+=count;
        }

        check_time(deadline,stop);

    } catch (...) {
        close();
        throw;
    }
}

void TlsChannel::shutdown(
    Deadline deadline,
    std::stop_token stop
) {
    if (!impl_) {
        throw Error(
            Failure::closed,
            "TLS channel closed"
        );
    }

    try {

        begin_operation(deadline,stop);

        if (impl_->offset!=impl_->available) {
            throw std::logic_error(
                "Unread application data at shutdown"
            );
        }

        for (;;) {

            check_time(deadline,stop);
            ERR_clear_error();

            const int result=SSL_shutdown(
                impl_->connection.get()
            );

            if (result==1) break;

            if (result==0) continue;

            impl_->retry(result,deadline,stop);
        }

        close();

    } catch (...) {

        close();
        throw;
    }
}

} // namespace brainkoala::transport
