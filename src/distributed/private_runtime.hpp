#pragma once

#include "brainkoala/distributed/assignment.hpp"
#include "brainkoala/transport/tls.hpp"

#include <array>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <string>
#include <string_view>

#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

namespace brainkoala::distributed::runtime {

using namespace std::chrono_literals;

using transport::Clock;
using transport::Deadline;
using transport::Socket;

inline constexpr Limits limits{
    576,49152,8,8,2U*1024U*1024U
};

// Separate bounded chat execution profile.
inline constexpr Limits chat_limits{
    576,49152,128,8,2U*1024U*1024U
};

inline constexpr const char* controller_name=
    "controller.test.brainkoala.invalid";

inline constexpr std::array<const char*,3> worker_names{
    "worker-001.test.brainkoala.invalid",
    "worker-002.test.brainkoala.invalid",
    "worker-003.test.brainkoala.invalid"
};

inline std::uint64_t number(std::string_view text) {

    std::uint64_t value=0;

    const auto result=std::from_chars(
        text.data(),text.data()+text.size(),value
    );

    require(
        !text.empty() &&
        result.ec==std::errc{} &&
        result.ptr==text.data()+text.size(),
        "Invalid numeric argument"
    );

    return value;
}

inline unsigned digit(char c) {

    if (c>='0' && c<='9') {
        return static_cast<unsigned>(c-'0');
    }

    if (c>='a' && c<='f') {
        return 10U+static_cast<unsigned>(c-'a');
    }

    throw std::invalid_argument("Invalid hexadecimal digit");
}

template<std::size_t N>
std::array<protocol::Byte,N> hex(std::string_view text) {

    require(text.size()==N*2,"Invalid hexadecimal length");

    std::array<protocol::Byte,N> result{};

    for (std::size_t i=0;i<N;++i) {
        result[i]=static_cast<protocol::Byte>(
            (digit(text[i*2])<<4U) | digit(text[i*2+1])
        );
    }

    return result;
}

inline Binding identity(
    const char* request,
    const char* session,
    const char* model,
    const char* epoch
) {
    Binding b;

    b.request=hex<16>(request);
    b.session=hex<16>(session);
    b.model=hex<32>(model);
    b.epoch=number(epoch);

    require(b.epoch>0,"Invalid epoch");

    return b;
}

inline Binding sequence(Binding binding,std::uint64_t value) {

    binding.sequence=value;
    return binding;
}

inline Deadline operation(Deadline lease) {
    return std::min(lease,Clock::now()+30s);
}

inline void signal_policy() {

    require(
        std::signal(SIGPIPE,SIG_IGN)!=SIG_ERR,
        "Cannot establish SIGPIPE policy"
    );
}

inline void wait_socket(
    int fd,short events,Deadline deadline
) {
    while (Clock::now()<deadline) {

        pollfd item{fd,events,0};

        const auto result=::poll(&item,1,25);

        if (result<0 && errno==EINTR) continue;

        require(result>=0,"Socket poll failed");

        if (result>0) {

            require(
                (item.revents&POLLNVAL)==0,
                "Invalid socket"
            );

            if ((item.revents&(events|POLLERR|POLLHUP))!=0) {
                return;
            }
        }
    }

    throw std::runtime_error("Private socket deadline exceeded");
}

inline Socket listen_private() {

    Socket socket(
        ::socket(
            AF_INET,
            SOCK_STREAM|SOCK_CLOEXEC|SOCK_NONBLOCK,
            IPPROTO_TCP
        )
    );

    require(socket.get()>=0,"Listener creation failed");

    sockaddr_in address{};
    address.sin_family=AF_INET;
    address.sin_addr.s_addr=htonl(INADDR_LOOPBACK);
    address.sin_port=0;

    require(
        ::bind(
            socket.get(),
            reinterpret_cast<sockaddr*>(&address),
            sizeof(address)
        )==0 &&
        ::listen(socket.get(),1)==0,
        "Private listener setup failed"
    );

    return socket;
}

inline unsigned port(const Socket& socket) {

    sockaddr_in address{};
    socklen_t length=sizeof(address);

    require(
        ::getsockname(
            socket.get(),
            reinterpret_cast<sockaddr*>(&address),
            &length
        )==0 &&
        address.sin_addr.s_addr==htonl(INADDR_LOOPBACK) &&
        address.sin_port!=0,
        "Unexpected listener address"
    );

    return ntohs(address.sin_port);
}

inline Socket accept_private(
    const Socket& listener,Deadline deadline
) {
    for (;;) {

        wait_socket(listener.get(),POLLIN,deadline);

        sockaddr_in peer{};
        socklen_t length=sizeof(peer);

        const int fd=::accept4(
            listener.get(),
            reinterpret_cast<sockaddr*>(&peer),
            &length,
            SOCK_CLOEXEC|SOCK_NONBLOCK
        );

        if (fd<0 &&
            (errno==EINTR ||
             errno==EAGAIN ||
             errno==EWOULDBLOCK)) {
            continue;
        }

        Socket socket(fd);

        require(
            fd>=0 &&
            peer.sin_family==AF_INET &&
            peer.sin_addr.s_addr==htonl(INADDR_LOOPBACK),
            "Non-loopback or invalid worker connection"
        );

        return socket;
    }
}

inline Socket connect_private(
    unsigned selected_port,Deadline deadline
) {
    require(
        selected_port>0 && selected_port<=65535,
        "Invalid private controller port"
    );

    Socket socket(
        ::socket(
            AF_INET,
            SOCK_STREAM|SOCK_CLOEXEC|SOCK_NONBLOCK,
            IPPROTO_TCP
        )
    );

    require(socket.get()>=0,"Worker socket creation failed");

    sockaddr_in address{};
    address.sin_family=AF_INET;
    address.sin_addr.s_addr=htonl(INADDR_LOOPBACK);
    address.sin_port=htons(
        static_cast<std::uint16_t>(selected_port)
    );

    const auto result=::connect(
        socket.get(),
        reinterpret_cast<sockaddr*>(&address),
        sizeof(address)
    );

    if (result!=0) {

        require(
            errno==EINPROGRESS,
            "Private controller connection failed"
        );

        wait_socket(socket.get(),POLLOUT,deadline);

        int error=0;
        socklen_t length=sizeof(error);

        require(
            ::getsockopt(
                socket.get(),SOL_SOCKET,SO_ERROR,
                &error,&length
            )==0 && error==0,
            "Private controller connection rejected"
        );
    }

    return socket;
}

} // namespace brainkoala::distributed::runtime
