#include "brainkoala/protocol/frame.hpp"
#include "brainkoala/core/model_loader.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <vector>

using namespace brainkoala::core;
using namespace brainkoala::protocol;

namespace {

using Id = std::uint32_t;

constexpr Limits limits{3,5,16,8,1024};

void check(bool ok,const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template<class Error,class Function>
void rejects(Function&& action) {

    try {
        action();
    } catch (const Error&) {
        return;
    }

    throw std::runtime_error(
        "Expected rejection missing"
    );
}

Binding identity() {

    Binding result;

    result.request[0] = Byte{1};
    result.session[0] = Byte{2};
    result.model[0] = Byte{3};

    result.epoch = 7;
    result.sequence = 9;

    return result;
}

std::unique_ptr<Frame> token_frame(
    const MemoryBudget& budget
) {
    return Frame::make_tokens(
        identity(),2,
        std::array<Id,2>{1,4},
        limits,budget
    );
}

std::unique_ptr<Frame> transmit(
    const Frame& source,
    const Limits& settings,
    const MemoryBudget& budget
) {
    Decoder decoder(
        settings,budget,
        Expected{
            source.header().kind,
            source.header().binding
        }
    );

    const auto wire = source.wire();

    std::size_t offset = 0;

    while (offset < wire.size()) {

        const auto part =
            wire.subspan(
                offset,
                std::min(
                    std::size_t{257},
                    wire.size()-offset
                )
            );

        const auto used = decoder.feed(part);

        check(
            used == part.size(),
            "Fragment consumption mismatch"
        );

        offset += used;
    }

    decoder.finish();

    check(decoder.ready(),"Frame incomplete");

    auto received = decoder.take();

    check(
        received->wire().size() == wire.size() &&
        std::equal(
            wire.begin(),wire.end(),
            received->wire().begin()
        ),
        "Wire round-trip mismatch"
    );

    decoder.finish();

    return received;
}

void same_tensor(
    const Tensor& first,
    const Tensor& second
) {
    const auto a = first.values();
    const auto b = second.values();

    check(a.size()==b.size(),"Tensor size mismatch");

    for (std::size_t i=0;i<a.size();++i) {

        check(
            std::bit_cast<Id>(a[i]) ==
                std::bit_cast<Id>(b[i]),
            "FP32 bits differ"
        );
    }
}

void wire_test() {

    const MemoryBudget budget(4096);
    auto frame = token_frame(budget);

    constexpr std::array<unsigned char,16> golden{
        0x42,0x4B,0x50,0x31,
        0,1,0,1,
        0,0,0,16,
        0,0,0,0
    };

    check(
        frame->wire().size()==112,
        "Unexpected wire length"
    );

    for (std::size_t i=0;i<golden.size();++i) {

        check(
            std::to_integer<unsigned char>(
                frame->wire()[i]
            )==golden[i],
            "Golden header mismatch"
        );
    }

    check(
        frame->wire()[16]==Byte{1} &&
        frame->wire()[32]==Byte{2} &&
        frame->wire()[55]==Byte{7} &&
        frame->wire()[63]==Byte{9} &&
        frame->wire()[64]==Byte{3},
        "Incorrect binding byte order"
    );

    for (const auto kind : {
        Kind::cancel,Kind::acknowledgement
    }) {
        auto sent = Frame::make_control(
            kind,identity(),limits,budget
        );

        auto received = transmit(
            *sent,limits,budget
        );

        check(
            received->wire().size()==header_bytes &&
            received->header().kind==kind,
            "Control frame mismatch"
        );
    }
}

void tokens_test() {

    const MemoryBudget budget(4096);

    auto source = token_frame(budget);

    auto received = transmit(
        *source,limits,budget
    );

    std::array<Id,2> ids{};

    received->copy_tokens(ids);

    check(
        ids == std::array<Id,2>{1,4} &&
        received->layout().position == 2 &&
        received->layout().rows == 2,
        "Token round trip failed"
    );

    rejects<std::invalid_argument>([&] {

        (void)Frame::make_tokens(
            identity(),0,
            std::array<Id,1>{5},
            limits,budget
        );
    });

    rejects<std::invalid_argument>([&] {

        (void)Frame::make_tokens(
            identity(),15,
            std::array<Id,2>{1,2},
            limits,budget
        );
    });

    rejects<std::invalid_argument>([&] {

        (void)Frame::make_tokens(
            identity(),0,
            std::span<const Id>{},
            limits,budget
        );
    });
}

void tensors_test() {

    const MemoryBudget budget(8192);

    Tensor source(
        std::array<std::size_t,2>{2,3},
        budget
    );

    const std::array<Id,6> patterns{
        0x00000000U,
        0x80000000U,
        0x00000001U,
        0x3F800000U,
        0xC0200000U,
        0x7F7FFFFFU
    };

    for (std::size_t i=0;i<patterns.size();++i) {
        source.values()[i] =
            std::bit_cast<float>(patterns[i]);
    }

    auto encoded = Frame::make_tensor(
        Kind::activation,identity(),4,
        source,limits,budget
    );

    auto received = transmit(
        *encoded,limits,budget
    );

    check(
        received->layout().position==4 &&
        received->layout().rows==2 &&
        received->layout().width==3,
        "Tensor shape mismatch"
    );

    auto decoded = received->decode_tensor(budget);

    same_tensor(source,decoded);

    rejects<std::invalid_argument>([&] {

        (void)Frame::make_tensor(
            Kind::logits,identity(),4,
            source,limits,budget
        );
    });

    source.values()[0] =
        std::numeric_limits<float>::infinity();

    rejects<std::invalid_argument>([&] {

        (void)Frame::make_tensor(
            Kind::activation,identity(),4,
            source,limits,budget
        );
    });
}

void fragmentation_test() {

    const MemoryBudget budget(8192);

    auto source = token_frame(budget);

    const auto wire = source->wire();

    // Exercise every possible two-chunk split.

    for (std::size_t split=0;
         split<=wire.size();++split) {

        Decoder decoder(limits,budget);

        check(
            decoder.feed(wire.first(split))
                == split,
            "First fragment not consumed"
        );

        check(
            decoder.feed(wire.subspan(split))
                == wire.size()-split,
            "Second fragment not consumed"
        );

        auto received = decoder.take();

        check(
            received->header().binding ==
                identity(),
            "Fragmented binding mismatch"
        );
    }

    {
        Decoder decoder(limits,budget);

        for (std::size_t i=0;i<wire.size();++i) {
            check(
                decoder.feed(wire.subspan(i,1))==1,
                "Single-byte fragment failed"
            );
        }

        check(decoder.ready(),"Single-byte frame incomplete");
    }

    std::vector<Byte> joined(
        wire.begin(),wire.end()
    );

    joined.insert(
        joined.end(),wire.begin(),wire.end()
    );

    Decoder decoder(limits,budget);

    const auto used = decoder.feed(joined);

    check(
        used==wire.size() && decoder.ready(),
        "Decoder consumed multiple frames"
    );

    auto first = decoder.take();

    check(
        decoder.feed(
            std::span<const Byte>(joined)
                .subspan(used)
        )==wire.size(),
        "Second combined frame failed"
    );

    auto second = decoder.take();

    check(
        first->header().binding ==
            second->header().binding,
        "Combined frame mismatch"
    );

    decoder.finish();
}

void invalid_header_test() {

    const MemoryBudget sender(8192);
    auto source = token_frame(sender);

    const auto wire = source->wire();

    auto reject_mutation = [&](std::size_t offset,
                               Byte value) {

        std::vector<Byte> altered(
            wire.begin(),wire.end()
        );

        altered[offset] = value;

        const MemoryBudget receiver(8192);
        Decoder decoder(limits,receiver);

        rejects<std::invalid_argument>([&] {
            (void)decoder.feed(altered);
        });

        check(
            decoder.failed() &&
            receiver.snapshot().peak_bytes == 0,
            "Invalid header caused allocation"
        );

        rejects<std::logic_error>([&] {
            (void)decoder.feed(wire);
        });
    };

    reject_mutation(0,Byte{0});
    reject_mutation(5,Byte{2});
    reject_mutation(7,Byte{99});
    reject_mutation(8,Byte{0xFF});
    reject_mutation(11,Byte{15});
    reject_mutation(12,Byte{1});
    reject_mutation(16,Byte{0});
    reject_mutation(32,Byte{0});
    reject_mutation(55,Byte{0});
    reject_mutation(64,Byte{0});

    rejects<std::invalid_argument>([] {

        auto invalid = limits;
        invalid.max_payload_bytes =
            hard_payload_limit+1U;

        validate_limits(invalid);
    });
}

void invalid_payload_test() {

    const MemoryBudget sender(8192);

    auto source = token_frame(sender);
    const auto wire = source->wire();

    for (const std::size_t offset : {
        std::size_t{header_bytes+3},
        std::size_t{header_bytes+7},
        std::size_t{header_bytes+11}
    }) {
        std::vector<Byte> altered(
            wire.begin(),wire.end()
        );

        altered[offset] = Byte{0xFF};

        const MemoryBudget receiver(8192);
        Decoder decoder(limits,receiver);

        rejects<std::invalid_argument>([&] {
            (void)decoder.feed(altered);
        });

        check(
            decoder.failed() &&
            receiver.snapshot().used_bytes==0,
            "Malformed payload leaked memory"
        );

        if (offset < header_bytes+8) {
            check(
                receiver.snapshot().peak_bytes==0,
                "Invalid shape allocated memory"
            );
        }
    }

    Tensor tensor(
        std::array<std::size_t,2>{1,3},
        sender
    );

    auto encoded = Frame::make_tensor(
        Kind::activation,identity(),0,
        tensor,limits,sender
    );

    const auto data = encoded->wire();

    std::vector<Byte> altered(
        data.begin(),data.end()
    );

    // Inject a quiet NaN into the first FP32 value.

    altered[header_bytes+12] = Byte{0x7F};
    altered[header_bytes+13] = Byte{0xC0};

    const MemoryBudget receiver(8192);
    Decoder decoder(limits,receiver);

    rejects<std::invalid_argument>([&] {
        (void)decoder.feed(altered);
    });

    check(
        decoder.failed() &&
        receiver.snapshot().used_bytes==0,
        "Non-finite payload was retained"
    );

    // Every nonempty truncated prefix must fail.

    for (std::size_t length=1;
         length<wire.size();++length) {

        Decoder partial(limits,receiver);

        check(
            partial.feed(wire.first(length))==length,
            "Partial frame consumption mismatch"
        );

        rejects<std::invalid_argument>([&] {
            partial.finish();
        });

        check(
            partial.failed() &&
            receiver.snapshot().used_bytes==0,
            "Truncated frame leaked memory"
        );
    }
}

void binding_test() {

    const MemoryBudget sender(8192);
    auto source = token_frame(sender);

    for (unsigned field=0;field<6;++field) {

        Expected expected{
            Kind::tokens,identity()
        };

        switch (field) {
            case 0:
                expected.kind = Kind::activation;
                break;
            case 1:
                expected.binding.request[1] =
                    Byte{1};
                break;
            case 2:
                expected.binding.session[1] =
                    Byte{1};
                break;
            case 3:
                ++expected.binding.epoch;
                break;
            case 4:
                ++expected.binding.sequence;
                break;
            case 5:
                expected.binding.model[1] =
                    Byte{1};
                break;
        }

        const MemoryBudget receiver(8192);

        Decoder decoder(
            limits,receiver,expected
        );

        rejects<std::invalid_argument>([&] {
            (void)decoder.feed(source->wire());
        });

        check(
            decoder.failed() &&
            receiver.snapshot().peak_bytes==0,
            "Unexpected binding allocated memory"
        );
    }
}

void budget_test() {

    const MemoryBudget shared(223);

    auto sent = token_frame(shared);

    check(
        shared.snapshot().used_bytes==112,
        "Outgoing frame accounting mismatch"
    );

    Decoder receiver(limits,shared);

    rejects<std::length_error>([&] {
        (void)receiver.feed(sent->wire());
    });

    check(
        receiver.failed() &&
        shared.snapshot().used_bytes==112,
        "Failed receive leaked reservation"
    );

    sent.reset();

    check(
        shared.snapshot().used_bytes==0,
        "Frame destruction leaked reservation"
    );

    const MemoryBudget exact(224);

    auto a = token_frame(exact);
    auto b = transmit(*a,limits,exact);

    check(
        exact.snapshot().used_bytes==224 &&
        exact.snapshot().peak_bytes==224,
        "Combined frame accounting mismatch"
    );

    a.reset();
    b.reset();

    check(
        exact.snapshot().used_bytes==0,
        "Successful transfer leaked memory"
    );
}

ModelDigest parse_digest(std::string_view text) {

    check(text.size()==64,"Invalid model digest");

    auto digit = [](char c) -> unsigned {

        if (c>='0' && c<='9') {
            return static_cast<unsigned>(c-'0');
        }

        if (c>='a' && c<='f') {
            return 10U+
                static_cast<unsigned>(c-'a');
        }

        throw std::invalid_argument(
            "Invalid digest digit"
        );
    };

    ModelDigest result{};

    for (std::size_t i=0;i<result.size();++i) {

        result[i] = static_cast<Byte>(
            (digit(text[i*2])<<4U) |
            digit(text[i*2+1])
        );
    }

    return result;
}

void real_test(std::string_view digest) {

    const auto config =
        read_llama_config("/assets/config.json");

    check(
        config.model.layer_count==30 &&
        config.model.decoder.hidden_size==576 &&
        config.model.vocabulary_size==49152,
        "Unexpected acceptance model"
    );

    const Limits settings{
        576,49152,8192
    };

    const MemoryBudget budget(
        1024U*1024U*1024U
    );

    const std::array<Id,3> prompt{1,42,123};
    const std::array<Id,1> next{198};

    std::size_t transferred_bytes = 0;
    std::size_t compared_values = 0;
    std::size_t frames = 0;

    {
        std::optional<Tensor> expected_prompt;
        std::optional<Tensor> expected_next;

        {
            SafeTensorsReader reader(
                "/model/model.safetensors"
            );

            auto model = load_llama_partition(
                reader,config.model,0,30,budget
            );

            auto session =
                model->create_session(8);

            expected_prompt.emplace(
                model->forward_tokens(prompt,session)
            );

            expected_next.emplace(
                model->forward_tokens(next,session)
            );
        }

        SafeTensorsReader reader(
            "/model/model.safetensors"
        );

        auto p0 = load_llama_partition(
            reader,config.model,0,10,budget
        );

        auto p1 = load_llama_partition(
            reader,config.model,10,10,budget
        );

        auto p2 = load_llama_partition(
            reader,config.model,20,10,budget
        );

        auto s0 = p0->create_session(8);
        auto s1 = p1->create_session(8);
        auto s2 = p2->create_session(8);

        Binding binding = identity();

        binding.model = parse_digest(digest);
        binding.sequence = 0;

        auto exchange_tensor = [&](
            Kind kind,
            const Tensor& tensor,
            Id position
        ) {

            auto sent = Frame::make_tensor(
                kind,binding,position,
                tensor,settings,budget
            );

            auto received = transmit(
                *sent,settings,budget
            );

            transferred_bytes += sent->wire().size();

            ++frames;
            ++binding.sequence;

            check(
                received->layout().position==position,
                "Tensor position changed"
            );

            auto result =
                received->decode_tensor(budget);

            same_tensor(tensor,result);

            compared_values += result.values().size();

            return result;
        };

        auto step = [&](
            std::span<const Id> input,
            Id position,
            const Tensor& expected
        ) {

            std::array<Id,3> decoded_ids{};

            {
                auto sent = Frame::make_tokens(
                    binding,position,input,
                    settings,budget
                );

                auto received = transmit(
                    *sent,settings,budget
                );

                auto destination =
                    std::span<Id>(decoded_ids)
                        .first(input.size());

                received->copy_tokens(destination);

                check(
                    std::equal(
                        input.begin(),input.end(),
                        destination.begin()
                    ),
                    "Real input tokens changed"
                );

                transferred_bytes += sent->wire().size();

                ++frames;
                ++binding.sequence;
            }

            const auto h0 = p0->forward_tokens(
                std::span<const Id>(decoded_ids)
                    .first(input.size()),
                s0
            );

            const auto decoded_h0 =
                exchange_tensor(
                    Kind::activation,h0,position
                );

            const auto h1 =
                p1->forward_hidden(decoded_h0,s1);

            const auto decoded_h1 =
                exchange_tensor(
                    Kind::activation,h1,position
                );

            const auto logits =
                p2->forward_hidden(decoded_h1,s2);

            const auto decoded_logits =
                exchange_tensor(
                    Kind::logits,logits,position
                );

            same_tensor(
                expected,decoded_logits
            );

            compared_values +=
                decoded_logits.values().size();

            check(
                s0.length()==position+input.size() &&
                s1.length()==s0.length() &&
                s2.length()==s0.length(),
                "Partition position disagreement"
            );

            std::cout
                << "Position " << position
                << ": exact full-model agreement\n";
        };

        step(prompt,0,*expected_prompt);
        step(next,3,*expected_next);

        check(
            frames==8 &&
            binding.sequence==8,
            "Unexpected real frame count"
        );

        check(
            compared_values==397824,
            "Unexpected FP32 comparison count"
        );

        std::cout
            << "Real frames transferred: "
            << frames << '\n'
            << "Logical wire bytes: "
            << transferred_bytes << '\n'
            << "Exact FP32 comparisons: "
            << compared_values << '\n'
            << "Peak accounted bytes: "
            << budget.snapshot().peak_bytes << '\n';
    }

    check(
        budget.snapshot().used_bytes==0,
        "Real protocol inference leaked memory"
    );

    std::cout
        << "Real prefill and incremental logits: EXACT\n"
        << "Memory reservations released: VERIFIED\n"
        << "REAL MODEL WIRE ROUND TRIP: PASSED\n";
}

} // namespace

int main(int argc,char** argv) {

    try {

        check(argc>=2,"Expected test mode");

        const std::string_view mode(argv[1]);

        if (mode=="wire") wire_test();
        else if (mode=="tokens") tokens_test();
        else if (mode=="tensors") tensors_test();
        else if (mode=="fragmentation") {
            fragmentation_test();
        }
        else if (mode=="invalid-header") {
            invalid_header_test();
        }
        else if (mode=="invalid-payload") {
            invalid_payload_test();
        }
        else if (mode=="binding") binding_test();
        else if (mode=="budget") budget_test();
        else if (mode=="real") {

            check(argc==3,"Expected model digest");

            real_test(argv[2]);

        } else {
            throw std::invalid_argument(
                "Unknown protocol test"
            );
        }

        std::cout << "PASS: " << mode << '\n';

        return 0;

    } catch (const std::exception& error) {

        std::cerr << "FAIL: "
                  << error.what() << '\n';

        return 1;
    }
}
