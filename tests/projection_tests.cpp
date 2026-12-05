#include "brainkoala/core/decoder.hpp"
#include "brainkoala/core/projection.hpp"

#include <array>
#include <bit>
#include <cstdint>
#include <future>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>

using namespace brainkoala::core;

namespace {

void require(bool ok,const char* message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

template<class Error,class Function>
void rejects(Function&& action) {
    try {
        action();
    } catch (const Error&) {
        return;
    }

    throw std::runtime_error("Expected rejection missing");
}

void compare(
    ProjectionMode mode,
    std::size_t rows,
    std::size_t width,
    std::size_t outputs
) {
    const MemoryBudget budget(16U*1024U*1024U);

    {
        Tensor x(
            std::array<std::size_t,2>{rows,width},
            budget
        );

        Tensor w(
            std::array<std::size_t,2>{outputs,width},
            budget
        );

        for (std::size_t i=0; i<x.values().size(); ++i) {
            x.values()[i] =
                static_cast<float>(
                    static_cast<int>(i%97)-48
                ) / 31.0F;
        }

        for (std::size_t i=0; i<w.values().size(); ++i) {
            w.values()[i] =
                static_cast<float>(
                    static_cast<int>(i%113)-56
                ) / 29.0F;
        }

        const auto reference = [&] {
            const ScopedProjectionMode scope(
                ProjectionMode::scalar
            );

            return linear(x,w,budget);
        }();

        const auto actual = [&] {
            const ScopedProjectionMode scope(mode);
            return linear(x,w,budget);
        }();

        require(
            reference.values().size() ==
                actual.values().size(),
            "Projection output shape mismatch"
        );

        for (std::size_t i=0;
             i<reference.values().size(); ++i) {

            require(
                std::bit_cast<std::uint32_t>(
                    reference.values()[i]
                ) ==
                std::bit_cast<std::uint32_t>(
                    actual.values()[i]
                ),
                "Optimized projection is not bit-exact"
            );
        }
    }

    require(
        budget.snapshot().used_bytes == 0,
        "Projection memory reservation leak"
    );
}

void guards(ProjectionMode mode) {
    require(
        current_projection_mode() ==
            ProjectionMode::scalar,
        "Default projection mode changed"
    );

    {
        const ScopedProjectionMode scope(mode);

        require(
            current_projection_mode() == mode,
            "Projection policy was not applied"
        );

        {
            const ScopedProjectionMode nested(
                ProjectionMode::scalar
            );

            require(
                current_projection_mode() ==
                    ProjectionMode::scalar,
                "Nested policy was not applied"
            );
        }

        require(
            current_projection_mode() == mode,
            "Nested policy was not restored"
        );

        const MemoryBudget budget(65536);

        Tensor x(
            std::array<std::size_t,2>{1,1},
            budget
        );

        Tensor w(
            std::array<std::size_t,2>{1,1},
            budget
        );

        x.values()[0] =
            std::numeric_limits<float>::quiet_NaN();

        rejects<std::invalid_argument>([&] {
            (void)linear(x,w,budget);
        });

        x.values()[0] =
            std::numeric_limits<float>::max();

        w.values()[0] = 2.0F;

        const auto used = budget.snapshot().used_bytes;

        rejects<std::overflow_error>([&] {
            (void)linear(x,w,budget);
        });

        require(
            budget.snapshot().used_bytes == used,
            "Projection failure leaked memory"
        );

        x.values()[0] = 1.0F;
        w.values()[0] = 1.0F;

        const MemoryBudget small(1);

        rejects<std::length_error>([&] {
            (void)linear(x,w,small);
        });

        require(
            small.snapshot().used_bytes == 0,
            "Failed allocation leaked memory"
        );
    }

    require(
        current_projection_mode() ==
            ProjectionMode::scalar,
        "Projection scope was not restored"
    );

    rejects<std::invalid_argument>([] {
        const ScopedProjectionMode invalid(
            static_cast<ProjectionMode>(99)
        );
    });
}

} // namespace

int main(int argc,char** argv) {
    try {
        require(argc==2,"Expected projection test mode");

        const std::string_view name(argv[1]);

        require(
            name=="blocked" || name=="parallel",
            "Invalid test mode"
        );

        const auto mode = name=="blocked"
            ? ProjectionMode::blocked
            : ProjectionMode::parallel;

        for (const auto& shape :
            std::array<std::array<std::size_t,3>,7>{
                std::array<std::size_t,3>{1,1,1},
                {1,7,9},
                {3,17,5},
                {4,576,16},
                {5,577,513},
                {7,1536,257},
                {8,576,1536}
            }
        ) {
            compare(mode,shape[0],shape[1],shape[2]);
        }

        guards(mode);

        if (mode == ProjectionMode::parallel) {
            auto first = std::async(
                std::launch::async,
                [=] { compare(mode,5,577,513); }
            );

            auto second = std::async(
                std::launch::async,
                [=] { compare(mode,7,577,513); }
            );

            first.get();
            second.get();
        }

        std::cout << "Projection tests: "
                  << name << " PASSED\n";

        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
