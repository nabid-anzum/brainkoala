#include "brainkoala/distributed/recovery.hpp"

#include <iostream>

using namespace brainkoala::distributed;
using namespace brainkoala::distributed::recovery;
using namespace brainkoala::protocol;
using namespace brainkoala::core;

template<class Action>
void rejects(Action action) {
    try {
        action();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("Expected rejection missing");
}

int main() {

    try {

        const MemoryBudget budget(65536);

        Binding old{};
        old.request[0]=Byte{1};
        old.session[0]=Byte{2};
        old.model[0]=Byte{3};
        old.epoch=2;

        auto fresh=next_epoch(old);

        require(
            fresh.epoch==3 &&
            same_request(old,fresh),
            "Invalid replacement epoch"
        );

        auto overflow=old;
        overflow.epoch=
            std::numeric_limits<std::uint64_t>::max();

        rejects([&] {
            (void)next_epoch(overflow);
        });

        const Limits limits{3,5,8,8,1024};

        old.sequence=1;
        fresh.sequence=1;

        {
            const std::array<std::uint32_t,2> ids{1,4};

            const auto original=Frame::make_tokens(
                old,0,ids,limits,budget
            );

            auto replacement=rebind(
                *original,fresh,limits,budget
            );

            require_expected(
                replacement->header(),
                Expected{Kind::tokens,fresh}
            );

            rejects([&] {
                require_expected(
                    original->header(),
                    Expected{Kind::tokens,fresh}
                );
            });

            std::array<std::uint32_t,2> restored{};
            replacement->copy_tokens(restored);

            require(restored==ids,"Token replay mismatch");

            auto other=fresh;
            other.session[0]=Byte{9};

            rejects([&] {
                (void)rebind(
                    *original,other,limits,budget
                );
            });

            other=fresh;
            ++other.sequence;

            rejects([&] {
                (void)rebind(
                    *original,other,limits,budget
                );
            });

            Tensor activation(
                std::array<std::size_t,2>{2,3},budget
            );

            for (
                std::size_t i=0;
                i<activation.values().size();
                ++i
            ) {
                activation.values()[i]=
                    static_cast<float>(i)-2.5F;
            }

            auto frame=Frame::make_tensor(
                Kind::activation,old,0,
                activation,limits,budget
            );

            auto replay=rebind(
                *frame,fresh,limits,budget
            );

            const auto a=frame->wire().subspan(header_bytes);
            const auto b=replay->wire().subspan(header_bytes);

            require(
                std::equal(a.begin(),a.end(),b.begin(),b.end()),
                "Activation replay bytes changed"
            );
        }

        require(
            budget.snapshot().used_bytes==0,
            "Recovery test memory leak"
        );

        reg::Offer offer{
            16*1024*reg::mib,
            4*1024*reg::mib,
            320*reg::mib,
            8,1,128,true
        };

        for (std::size_t stage=0;stage<3;++stage) {
            require(
                compatible(offer,stage),
                "Compatible spare rejected"
            );
        }

        offer.consent_memory=192*reg::mib;

        require(
            !compatible(offer,0) &&
            compatible(offer,1) &&
            !compatible(offer,2),
            "Replacement memory requirement ignored"
        );

        offer.enabled=false;

        require(
            !compatible(offer,1),
            "Withdrawn spare accepted"
        );

        std::cout
            << "Recovery epoch, stale frame, session isolation, "
            << "rebind and capacity tests: PASSED\n";

        return 0;

    } catch (const std::exception& e) {

        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
