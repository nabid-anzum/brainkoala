#include "brainkoala/distributed/fleet_control.hpp"

#include <iostream>

namespace fc=brainkoala::distributed::fleet_control;
namespace fl=brainkoala::distributed::fleet;

void check(bool value,const char* message) {
    if (!value) {
        throw std::runtime_error(message);
    }
}

void reject(const fc::Record& bytes) {

    bool rejected=false;

    try {
        (void)fc::decode(bytes);
    } catch (const std::invalid_argument&) {
        rejected=true;
    }

    check(rejected,"Invalid fleet wire record accepted");
}

int main() {

    try {

        fl::Id device{};
        device[0]=std::byte{1};

        const fl::Offer offer{
            {1024,8},{512,4},{256,2},true,false
        };

        const std::array<fc::Message,8> messages{{
            {fc::Kind::hello,device,0,0,offer},
            {fc::Kind::welcome,device,1,0,{}},
            {fc::Kind::poll,device,1,1,{}},
            {fc::Kind::update,device,1,1,offer},
            {fc::Kind::accepted,device,1,1,{}},
            {fc::Kind::stop,device,1,2,{}},
            {fc::Kind::stopped,device,1,2,{}},
            {fc::Kind::rejected,device,0,0,{}}
        }};

        for (const auto& message:messages) {

            const auto wire=fc::encode(message);

            check(
                fc::decode(wire)==message,
                "Fleet message round trip failed"
            );
        }

        const auto hello=fc::encode(messages[0]);

        for (const std::size_t offset:
            std::array<std::size_t,5>{0,5,6,89,127}
        ) {

            auto corrupt=hello;
            corrupt[offset]=std::byte{255};

            reject(corrupt);
        }

        auto unknown=hello;
        unknown[4]=std::byte{255};
        reject(unknown);

        auto flags=hello;
        flags[88]=std::byte{4};
        reject(flags);

        auto identity=hello;

        std::fill(
            identity.begin()+8,
            identity.begin()+24,
            std::byte{0}
        );

        reject(identity);

        auto epoch=hello;
        epoch[31]=std::byte{1};
        reject(epoch);

        auto sequence=fc::encode(messages[2]);

        std::fill(
            sequence.begin()+32,
            sequence.begin()+40,
            std::byte{0}
        );

        reject(sequence);

        auto invalid_offer=hello;

        fc::reg::detail::put(
            invalid_offer,56,8,2048
        );

        reject(invalid_offer);

        auto control=fc::encode(messages[2]);

        fc::reg::detail::put(
            control,40,8,1024
        );

        reject(control);

        std::cout
            << "FLEET CONTROL CODEC ACCEPTANCE: PASSED\n";

        return 0;

    } catch (const std::exception& error) {

        std::cerr << "FAIL: " << error.what() << '\n';

        return 1;
    }
}
