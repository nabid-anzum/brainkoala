#include "brainkoala/transport/tls.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <csignal>
#include <exception>
#include <future>
#include <iostream>
#include <limits>
#include <thread>
#include <utility>
#include <vector>

#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>

using namespace brainkoala::core;
using namespace brainkoala::protocol;
using namespace brainkoala::transport;
using namespace std::chrono_literals;

namespace {

constexpr const char* controller_name =
    "controller.test.brainkoala.invalid";

constexpr const char* worker_name =
    "worker-001.test.brainkoala.invalid";

constexpr Limits limits{576,49152,8192};

void check(bool ok,const char* message) {
    if (!ok) throw std::runtime_error(message);
}

Deadline later(
    std::chrono::milliseconds duration=8000ms
) {
    return Clock::now()+duration;
}

Binding binding(std::uint64_t sequence=0) {
    Binding b;

    b.request[0]=Byte{1};
    b.session[0]=Byte{2};
    b.model[0]=Byte{3};
    b.epoch=1;
    b.sequence=sequence;

    return b;
}

Expected expected(
    Kind kind,std::uint64_t sequence
) {
    return Expected{kind,binding(sequence)};
}

auto tokens(const MemoryBudget& budget) {

    return Frame::make_tokens(
        binding(1),0,
        std::array<std::uint32_t,2>{1,42},
        limits,budget
    );
}

void buffers(int fd) {
    int send_size=16384;
    int receive_size=32768;
    int enable=1;

    check(
        ::setsockopt(
            fd,SOL_SOCKET,SO_SNDBUF,
            &send_size,sizeof(send_size)
        )==0 &&
        ::setsockopt(
            fd,SOL_SOCKET,SO_RCVBUF,
            &receive_size,sizeof(receive_size)
        )==0 &&
        ::setsockopt(
            fd,IPPROTO_TCP,TCP_NODELAY,
            &enable,sizeof(enable)
        )==0,
        "Socket buffer configuration failed"
    );
}

struct Pair final {
    Socket server;
    Socket client;
};

Pair tcp_pair() {

    Socket listener(
        ::socket(
            AF_INET,
            SOCK_STREAM|SOCK_CLOEXEC,
            IPPROTO_TCP
        )
    );

    check(
        listener.get()>=0,
        "Listener creation failed"
    );

    sockaddr_in address {};

    address.sin_family=AF_INET;
    address.sin_addr.s_addr=htonl(INADDR_LOOPBACK);
    address.sin_port=0;

    check(
        ::bind(
            listener.get(),
            reinterpret_cast<sockaddr*>(&address),
            sizeof(address)
        )==0 &&
        ::listen(listener.get(),1)==0,
        "Private loopback bind failed"
    );

    socklen_t length=sizeof(address);

    check(
        ::getsockname(
            listener.get(),
            reinterpret_cast<sockaddr*>(&address),
            &length
        )==0 &&
        address.sin_addr.s_addr==
            htonl(INADDR_LOOPBACK) &&
        address.sin_port!=0,
        "Loopback address verification failed"
    );

    Socket client(
        ::socket(
            AF_INET,
            SOCK_STREAM|SOCK_CLOEXEC,
            IPPROTO_TCP
        )
    );

    check(client.get()>=0,"Client socket failed");

    buffers(client.get());

    check(
        ::connect(
            client.get(),
            reinterpret_cast<sockaddr*>(&address),
            sizeof(address)
        )==0,
        "Loopback connection failed"
    );

    Socket server(
        ::accept4(
            listener.get(),nullptr,nullptr,
            SOCK_CLOEXEC
        )
    );

    check(server.get()>=0,"Accept failed");
    buffers(server.get());

    return {
        std::move(server),
        std::move(client)
    };
}

struct Results final {
    std::exception_ptr server;
    std::exception_ptr client;
};

template<class S,class C>
Results run_pair(
    const TlsContext& server,
    const TlsContext& client,
    std::string_view authorized_worker,
    std::string_view authorized_controller,
    S server_action,
    C client_action
) {
    auto pair=tcp_pair();

    auto background=std::async(
        std::launch::async,
        [
            &server,
            authorized_worker,
            action=std::move(server_action),
            socket=std::move(pair.server)
        ]() mutable -> std::exception_ptr {

            try {

                TlsChannel channel(
                    server,std::move(socket),
                    authorized_worker,later()
                );

                action(channel);

                return {};

            } catch (...) {

                return std::current_exception();
            }
        }
    );

    std::exception_ptr client_error;

    try {

        TlsChannel channel(
            client,
            std::move(pair.client),
            authorized_controller,later()
        );

        client_action(channel);

    } catch (...) {

        client_error=std::current_exception();
    }

    return {
        background.get(),
        client_error
    };
}

void successful(const Results& result) {

    if (result.server) {
        std::rethrow_exception(result.server);
    }

    if (result.client) {
        std::rethrow_exception(result.client);
    }
}

void failed(
    const std::exception_ptr& error,
    Failure reason
) {
    check(bool(error),"Expected TLS rejection");

    try {

        std::rethrow_exception(error);

    } catch (const Error& e) {

        check(
            e.reason()==reason,
            "Unexpected transport failure category"
        );
    }
}

template<class Action>
void expect_failure(
    TlsChannel& channel,
    Failure reason,
    Action action
) {
    try {

        action();

    } catch (const Error& e) {

        check(
            e.reason()==reason,
            "Incorrect transport failure category"
        );

        check(
            !channel.is_open(),
            "Failed channel remained open"
        );

        return;
    }

    throw std::runtime_error(
        "Expected transport failure missing"
    );
}

template<class Exception,class Action>
void expect_rejection(
    TlsChannel& channel,
    Action action
) {
    try {

        action();

    } catch (const Exception&) {

        check(
            !channel.is_open(),
            "Rejected frame did not close channel"
        );

        return;
    }

    throw std::runtime_error(
        "Expected protocol rejection missing"
    );
}

void must_not_enter(TlsChannel&) {
    throw std::logic_error(
        "Unauthorized peer reached application I/O"
    );
}

void brief_wait(TlsChannel&) {
    std::this_thread::sleep_for(300ms);
}

void test_frames(
    const TlsContext& controller,
    const TlsContext& worker
) {
    successful(run_pair(
        controller,worker,
        worker_name,controller_name,

        [](TlsChannel& channel) {

            const MemoryBudget budget(1U<<20);

            {
                auto first=channel.receive(
                    limits,budget,later(),
                    expected(Kind::tokens,1)
                );

                std::array<std::uint32_t,2> ids{};

                first->copy_tokens(ids);

                check(
                    ids==
                        std::array<std::uint32_t,2>{1,42},
                    "Token wire mismatch"
                );

                auto second=channel.receive(
                    limits,budget,later(),
                    expected(Kind::activation,2)
                );

                auto tensor=second->decode_tensor(
                    budget
                );

                check(
                    tensor.shape().dimension(0)==2 &&
                    tensor.shape().dimension(1)==576,
                    "Activation shape mismatch"
                );

                for (std::size_t i=0;
                     i<tensor.values().size();++i) {

                    check(
                        tensor.values()[i]==
                            static_cast<float>(i%31)/8.0F,
                        "Activation value mismatch"
                    );
                }

                auto third=channel.receive(
                    limits,budget,later(),
                    expected(Kind::cancel,3)
                );

                check(
                    third->header().payload_bytes==0,
                    "Control payload mismatch"
                );

                auto ack=Frame::make_control(
                    Kind::acknowledgement,
                    binding(4),limits,budget
                );

                channel.send(*ack,later());
            }

            check(
                budget.snapshot().used_bytes==0,
                "Server frame memory leak"
            );
        },

        [](TlsChannel& channel) {

            const MemoryBudget budget(1U<<20);

            auto first=tokens(budget);

            // Deliberate application-level fragments.

            channel.write_wire(
                first->wire().first(7),later()
            );

            channel.write_wire(
                first->wire().subspan(7,53),later()
            );

            channel.write_wire(
                first->wire().subspan(60),later()
            );

            Tensor activation(
                std::array<std::size_t,2>{2,576},
                budget
            );

            for (std::size_t i=0;
                 i<activation.values().size();++i) {

                activation.values()[i]=
                    static_cast<float>(i%31)/8.0F;
            }

            auto second=Frame::make_tensor(
                Kind::activation,binding(2),0,
                activation,limits,budget
            );

            auto third=Frame::make_control(
                Kind::cancel,binding(3),
                limits,budget
            );

            // Two complete frames in one write.
            // The receiver must preserve leftovers.

            std::vector<Byte> joined(
                second->wire().begin(),
                second->wire().end()
            );

            joined.insert(
                joined.end(),
                third->wire().begin(),
                third->wire().end()
            );

            channel.write_wire(joined,later());

            auto ack=channel.receive(
                limits,budget,later(),
                expected(Kind::acknowledgement,4)
            );

            check(
                ack->header().kind==
                    Kind::acknowledgement,
                "Acknowledgement mismatch"
            );
        }
    ));
}

void test_large(
    const TlsContext& controller,
    const TlsContext& worker
) {
    successful(run_pair(
        controller,worker,
        worker_name,controller_name,

        [](TlsChannel& channel) {

            const MemoryBudget budget(8U<<20);

            auto frame=channel.receive(
                limits,budget,later(),
                expected(Kind::logits,1)
            );

            auto tensor=frame->decode_tensor(
                budget
            );

            check(
                tensor.values().size()==4U*49152U,
                "Large tensor size mismatch"
            );

            for (std::size_t i=0;
                 i<tensor.values().size();++i) {

                const auto expected_value=
                    static_cast<float>(i%127)/16.0F;

                check(
                    std::bit_cast<std::uint32_t>(
                        tensor.values()[i]
                    )==
                    std::bit_cast<std::uint32_t>(
                        expected_value
                    ),
                    "Large tensor FP32 mismatch"
                );
            }

            std::cout
                << "Large encrypted tensor bytes: "
                << frame->wire().size() << '\n'
                << "Exact network FP32 comparisons: "
                << tensor.values().size() << '\n';

            auto ack=Frame::make_control(
                Kind::acknowledgement,
                binding(2),limits,budget
            );

            channel.send(*ack,later());
        },

        [](TlsChannel& channel) {

            const MemoryBudget budget(8U<<20);

            Tensor tensor(
                std::array<std::size_t,2>{
                    4,49152
                },
                budget
            );

            for (std::size_t i=0;
                 i<tensor.values().size();++i) {

                tensor.values()[i]=
                    static_cast<float>(i%127)/16.0F;
            }

            auto frame=Frame::make_tensor(
                Kind::logits,binding(1),0,
                tensor,limits,budget
            );

            channel.send(*frame,later());

            auto ack=channel.receive(
                limits,budget,later(),
                expected(Kind::acknowledgement,2)
            );
        }
    ));
}

} // namespace

int main() {
    try {

        // Executable-owned policy. The reusable
        // transport library changes no signal handlers.

        check(
            std::signal(SIGPIPE,SIG_IGN)!=SIG_ERR,
            "Cannot configure SIGPIPE policy"
        );

        const TlsContext controller(
            Role::controller,
            {"ca.pem","controller.pem","controller.key"}
        );

        const TlsContext worker(
            Role::worker,
            {"ca.pem","worker.pem","worker.key"}
        );

        const TlsContext rogue_worker(
            Role::worker,
            {
                "ca.pem",
                "rogue-worker.pem",
                "rogue-worker.key"
            }
        );

        const TlsContext wrong_trust(
            Role::worker,
            {
                "rogue-ca.pem",
                "worker.pem",
                "worker.key"
            }
        );

        unsigned passed=0;

        auto scenario=[&](
            const char* name,auto action
        ) {
            action();
            ++passed;
            std::cout << name << ": PASSED\n";
        };

        scenario("Fragmented and combined TLS frames",[&] {
            test_frames(controller,worker);
        });

        scenario("Large encrypted FP32 tensor",[&] {
            test_large(controller,worker);
        });

        scenario("Wrong controller identity",[&] {

            const auto result=run_pair(
                controller,worker,
                worker_name,
                "wrong.test.brainkoala.invalid",
                brief_wait,must_not_enter
            );

            failed(
                result.client,
                Failure::authentication
            );
        });

        scenario("Untrusted controller CA",[&] {

            const auto result=run_pair(
                controller,wrong_trust,
                worker_name,controller_name,
                brief_wait,must_not_enter
            );

            failed(
                result.client,
                Failure::authentication
            );
        });

        scenario("Untrusted worker CA",[&] {

            const auto result=run_pair(
                controller,rogue_worker,
                worker_name,controller_name,
                must_not_enter,brief_wait
            );

            failed(
                result.server,
                Failure::authentication
            );
        });

        scenario("Unauthorized worker identity",[&] {

            const auto result=run_pair(
                controller,worker,
                "worker-002.test.brainkoala.invalid",
                controller_name,
                must_not_enter,brief_wait
            );

            failed(
                result.server,
                Failure::authentication
            );
        });

        scenario("Malformed encrypted frame",[&] {

            successful(run_pair(
                controller,worker,
                worker_name,controller_name,

                [](TlsChannel& channel) {

                    const MemoryBudget budget(4096);

                    expect_rejection<
                        std::invalid_argument
                    >(channel,[&] {

                        (void)channel.receive(
                            limits,budget,later()
                        );
                    });

                    check(
                        budget.snapshot().peak_bytes==0,
                        "Malformed header allocated memory"
                    );
                },

                [](TlsChannel& channel) {

                    const MemoryBudget budget(4096);
                    auto frame=tokens(budget);

                    std::vector<Byte> wire(
                        frame->wire().begin(),
                        frame->wire().end()
                    );

                    wire[0]=Byte{0};

                    channel.write_wire(wire,later());
                }
            ));
        });

        scenario("Unexpected frame binding",[&] {

            successful(run_pair(
                controller,worker,
                worker_name,controller_name,

                [](TlsChannel& channel) {

                    const MemoryBudget budget(4096);

                    expect_rejection<
                        std::invalid_argument
                    >(channel,[&] {

                        (void)channel.receive(
                            limits,budget,later(),
                            expected(Kind::tokens,999)
                        );
                    });

                    check(
                        budget.snapshot().peak_bytes==0,
                        "Wrong binding allocated memory"
                    );
                },

                [](TlsChannel& channel) {

                    const MemoryBudget budget(4096);
                    auto frame=tokens(budget);

                    channel.send(*frame,later());
                }
            ));
        });

        scenario("Receive memory budget exhausted",[&] {

            successful(run_pair(
                controller,worker,
                worker_name,controller_name,

                [](TlsChannel& channel) {

                    const MemoryBudget budget(111);

                    expect_rejection<
                        std::length_error
                    >(channel,[&] {

                        (void)channel.receive(
                            limits,budget,later()
                        );
                    });

                    check(
                        budget.snapshot().used_bytes==0,
                        "Failed reservation leaked memory"
                    );
                },

                [](TlsChannel& channel) {

                    const MemoryBudget budget(4096);
                    auto frame=tokens(budget);

                    channel.send(*frame,later());
                }
            ));
        });

        scenario("Peer disconnect during frame",[&] {

            successful(run_pair(
                controller,worker,
                worker_name,controller_name,

                [](TlsChannel& channel) {

                    const MemoryBudget budget(4096);

                    bool rejected=false;

                    try {

                        (void)channel.receive(
                            limits,budget,later()
                        );

                    } catch (const Error& error) {

                        rejected=
                            error.reason()==Failure::tls ||
                            error.reason()==Failure::io ||
                            error.reason()==Failure::peer_closed;
                    }

                    check(
                        rejected &&
                        !channel.is_open() &&
                        budget.snapshot().used_bytes==0,
                        "Truncated transfer was not cleaned up"
                    );
                },

                [](TlsChannel& channel) {

                    const MemoryBudget budget(4096);
                    auto frame=tokens(budget);

                    channel.write_wire(
                        frame->wire().first(
                            header_bytes+8
                        ),
                        later()
                    );

                    channel.close();
                }
            ));
        });

        scenario("Receive deadline",[&] {

            successful(run_pair(
                controller,worker,
                worker_name,controller_name,

                [](TlsChannel& channel) {

                    const MemoryBudget budget(4096);

                    expect_failure(
                        channel,Failure::deadline,[&] {

                            (void)channel.receive(
                                limits,budget,later(150ms)
                            );
                        }
                    );

                    check(
                        budget.snapshot().used_bytes==0,
                        "Timed-out receive leaked memory"
                    );
                },

                [](TlsChannel&) {
                    std::this_thread::sleep_for(400ms);
                }
            ));
        });

        scenario("Receive cancellation",[&] {

            successful(run_pair(
                controller,worker,
                worker_name,controller_name,

                [](TlsChannel& channel) {

                    const MemoryBudget budget(4096);

                    std::stop_source cancel;

                    std::jthread trigger([&] {

                        std::this_thread::sleep_for(100ms);
                        cancel.request_stop();
                    });

                    expect_failure(
                        channel,Failure::cancelled,[&] {

                            (void)channel.receive(
                                limits,budget,later(2000ms),
                                std::nullopt,
                                cancel.get_token()
                            );
                        }
                    );
                },

                [](TlsChannel&) {
                    std::this_thread::sleep_for(400ms);
                }
            ));
        });

        scenario("Send backpressure deadline",[&] {

            successful(run_pair(
                controller,worker,
                worker_name,controller_name,

                [](TlsChannel&) {
                    // Intentionally do not read.
                    std::this_thread::sleep_for(1200ms);
                },

                [](TlsChannel& channel) {

                    const MemoryBudget budget(16U<<20);

                    Tensor tensor(
                        std::array<std::size_t,2>{
                            32,49152
                        },
                        budget
                    );

                    auto frame=Frame::make_tensor(
                        Kind::logits,binding(1),0,
                        tensor,limits,budget
                    );

                    expect_failure(
                        channel,Failure::deadline,[&] {

                            channel.send(
                                *frame,later(200ms)
                            );
                        }
                    );
                }
            ));
        });

        scenario("Handshake deadline and cancellation",[&] {

            {
                auto pair=tcp_pair();

                bool rejected=false;

                try {

                    TlsChannel channel(
                        controller,
                        std::move(pair.server),
                        worker_name,later(150ms)
                    );

                } catch (const Error& error) {

                    rejected=
                        error.reason()==Failure::deadline;
                }

                check(
                    rejected,
                    "Silent peer handshake did not time out"
                );
            }

            {
                auto pair=tcp_pair();

                std::stop_source cancel;
                cancel.request_stop();

                bool rejected=false;

                try {

                    TlsChannel channel(
                        controller,
                        std::move(pair.server),
                        worker_name,later(),
                        cancel.get_token()
                    );

                } catch (const Error& error) {

                    rejected=
                        error.reason()==Failure::cancelled;
                }

                check(
                    rejected,
                    "Pre-cancelled handshake was accepted"
                );
            }
        });

        scenario("Authenticated TLS close_notify",[&] {

            successful(run_pair(
                controller,worker,
                worker_name,controller_name,

                [](TlsChannel& channel) {

                    channel.shutdown(later());

                    check(
                        !channel.is_open(),
                        "Server shutdown incomplete"
                    );
                },

                [](TlsChannel& channel) {

                    channel.shutdown(later());

                    check(
                        !channel.is_open(),
                        "Client shutdown incomplete"
                    );
                }
            ));
        });

        check(
            passed==15,
            "Unexpected transport scenario count"
        );

        std::cout
            << "TCP transport scenarios: 15/15 PASSED\n"
            << "AUTHENTICATED TCP TRANSPORT: PASSED\n";

        return 0;

    } catch (const std::exception& e) {

        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
