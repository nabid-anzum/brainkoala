#include "brainkoala/distributed/resident_generation.hpp"

#include <iostream>

namespace rg=brainkoala::distributed::resident_generation;
namespace bc=brainkoala::core;

void check(bool valid,const char* message) {
    if (!valid) throw std::runtime_error(message);
}

bc::Tensor logits(const bc::MemoryBudget& budget) {

    const std::array<std::size_t,2> shape{
        1,rg::vocabulary
    };

    bc::Tensor result(shape,budget);

    std::fill(
        result.values().begin(),
        result.values().end(),
        -100.0F
    );

    result.values()[17]=2.0F;
    result.values()[23]=2.0F;

    return result;
}

int main() {

    try {

        const bc::MemoryBudget budget(8*1024*1024);

        {
            const bc::SamplingConfig options{0.8,2,1.0};

            rg::Session session(
                budget,options,123,2,2
            );

            rg::Session other(
                budget,{},0,3,2
            );

            session.prime(3,logits(budget));
            other.prime(4,logits(budget));

            bool rejected=false;

            try {

                (void)session.next(
                    [](std::span<const std::uint32_t>)
                        -> bc::Tensor {

                        throw std::runtime_error(
                            "Injected unrecovered forward failure"
                        );
                    }
                );

            } catch (const std::runtime_error&) {
                rejected=true;
            }

            check(
                rejected &&
                session.position()==3 &&
                session.output().empty() &&
                session.sampler_state()==123 &&
                session.ready(),
                "Failed operation changed committed generation"
            );

            bc::Sampler reference(123);

            const auto reference_logits=logits(budget);

            const auto expected=reference.select(
                reference_logits.values(),
                options,budget
            );

            const auto first=session.next(
                [&](std::span<const std::uint32_t> ids) {

                    check(
                        ids.size()==1 && ids[0]==expected,
                        "Unexpected sampled token"
                    );

                    return logits(budget);
                }
            );

            check(
                first.index==0 &&
                first.position==3 &&
                first.token==expected &&
                first.sampler_before==123 &&
                first.sampler_after==reference.state() &&
                first.sampler_before!=first.sampler_after &&
                session.position()==4 &&
                session.output().size()==1,
                "Invalid committed sampling state"
            );

            session.cancel();

            check(
                session.status()=="cancelled" &&
                session.output().size()==1 &&
                session.position()==4,
                "Cancellation changed committed output"
            );

            rejected=false;

            try {

                (void)session.next(
                    [&](std::span<const std::uint32_t>) {
                        return logits(budget);
                    }
                );

            } catch (const std::invalid_argument&) {
                rejected=true;
            }

            check(rejected,"Cancelled session generated a token");

            const auto event=other.next(
                [&](std::span<const std::uint32_t>) {
                    return logits(budget);
                }
            );

            check(
                event.token==17 &&
                other.position()==5 &&
                other.output().size()==1 &&
                other.ready(),
                "Cancellation affected another session"
            );

            other.cancel();
        }

        check(
            budget.snapshot().used_bytes==0,
            "Generation payload memory leaked"
        );

        {
            rg::Session limited(budget,{},0,1,2);

            limited.prime(3,logits(budget));

            (void)limited.next(
                [&](std::span<const std::uint32_t>) {
                    return logits(budget);
                }
            );

            check(
                limited.status()=="output_limit" &&
                limited.position()==4 &&
                limited.output().size()==1,
                "Output limit was not enforced"
            );
        }

        check(
            budget.snapshot().used_bytes==0,
            "Final generation memory leaked"
        );

        std::cout
            << "RESIDENT GENERATION STATE ACCEPTANCE: PASSED\n";

        return 0;

    } catch (const std::exception& error) {

        std::cerr << "FAIL: " << error.what() << '\n';

        return 1;
    }
}
