#include "brainkoala/core/backend.hpp"
#include "brainkoala/core/memory.hpp"
#include "brainkoala/core/tensor.hpp"

#include <array>
#include <future>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

using namespace brainkoala::core;

namespace {

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template<typename Exception, typename Function>
void expect_exception(Function&& function) {
    try {
        function();
    } catch (const Exception&) {
        return;
    }

    throw std::runtime_error(
        "Expected exception was not raised"
    );
}

void test_shape() {
    const std::array<std::size_t, 3> dims{2, 3, 4};
    const TensorShape shape(dims);

    require(shape.rank() == 3, "Incorrect rank");
    require(shape.elements() == 24, "Incorrect elements");
    require(shape.bytes() == 96, "Incorrect bytes");
    require(shape.dimension(1) == 3, "Incorrect dimension");

    require(
        shape.offset(
            std::array<std::size_t, 3>{1, 2, 3}
        ) == 23,
        "Incorrect row-major offset"
    );

    expect_exception<std::out_of_range>([&] {
        (void)shape.offset(
            std::array<std::size_t, 3>{2, 0, 0}
        );
    });

    expect_exception<std::out_of_range>([&] {
        (void)shape.dimension(3);
    });

    expect_exception<std::invalid_argument>([&] {
        (void)shape.offset(
            std::array<std::size_t, 2>{0, 0}
        );
    });

    expect_exception<std::invalid_argument>([] {
        const TensorShape invalid(
            std::array<std::size_t, 2>{2, 0}
        );
        (void)invalid;
    });

    expect_exception<std::invalid_argument>([] {
        const TensorShape invalid(
            std::span<const std::size_t>{}
        );
        (void)invalid;
    });

    expect_exception<std::invalid_argument>([] {
        std::array<std::size_t, 9> dims{};
        dims.fill(1);
        const TensorShape invalid(dims);
        (void)invalid;
    });

    expect_exception<std::length_error>([] {
        const TensorShape invalid(
            std::array<std::size_t, 2>{
                std::numeric_limits<std::size_t>::max(),
                2
            }
        );
        (void)invalid;
    });

    expect_exception<std::length_error>([] {
        const TensorShape invalid(
            std::array<std::size_t, 1>{
                std::numeric_limits<std::size_t>::max()
            }
        );
        (void)invalid;
    });
}

void test_budget() {
    const MemoryBudget budget(128);
    const auto shared = budget;

    {
        const auto first = budget.reserve(80);

        require(first.bytes() == 80, "Incorrect reservation");
        require(shared.snapshot().used_bytes == 80,
                "Budget state not shared");

        expect_exception<std::length_error>([&] {
            (void)shared.reserve(49);
        });

        {
            const auto second = shared.reserve(48);
            require(second.bytes() == 48, "Incorrect lease");
            require(budget.snapshot().used_bytes == 128,
                    "Incorrect aggregate allocation");
        }

        require(budget.snapshot().used_bytes == 80,
                "Lease did not release memory");
    }

    const auto snapshot = budget.snapshot();

    require(snapshot.limit_bytes == 128, "Incorrect limit");
    require(snapshot.used_bytes == 0, "Leaked reservation");
    require(snapshot.peak_bytes == 128, "Incorrect peak");

    expect_exception<std::invalid_argument>([&] {
        (void)budget.reserve(0);
    });

    const MemoryBudget empty(0);

    expect_exception<std::length_error>([&] {
        (void)empty.reserve(1);
    });
}

void test_tensor_move() {
    const MemoryBudget budget(128);
    const std::array<std::size_t, 3> dims{2, 3, 4};

    {
        Tensor tensor(dims, budget);

        require(tensor.values().size() == 24,
                "Incorrect tensor storage");

        require(tensor.values()[0] == 0.0F,
                "Tensor not zero initialized");

        tensor.at(
            std::array<std::size_t, 3>{1, 2, 3}
        ) = 7.5F;

        require(budget.snapshot().used_bytes == 96,
                "Tensor not charged to budget");

        expect_exception<std::length_error>([&] {
            const Tensor second(dims, budget);
            (void)second;
        });

        require(budget.snapshot().used_bytes == 96,
                "Failed allocation changed accounting");

        Tensor moved(std::move(tensor));

        require(tensor.values().empty(),
                "Invalid moved-from storage");

        expect_exception<std::logic_error>([&] {
            (void)tensor.shape();
        });

        require(moved.values()[23] == 7.5F,
                "Tensor move lost data");

        require(budget.snapshot().used_bytes == 96,
                "Move duplicated reservation");
    }

    require(budget.snapshot().used_bytes == 0,
            "Tensor memory not released");

    // A lease must remain valid after its original
    // budget handle has gone out of scope.
    auto lease = [] {
        const MemoryBudget temporary(16);
        return temporary.reserve(16);
    }();

    require(lease.bytes() == 16,
            "Lease lifetime is invalid");
}

void test_backend_budget() {
    const MemoryBudget budget(48);
    const PortableCpuBackend backend;

    {
        Matrix left(2, 2, budget);
        Matrix right(2, 2, budget);

        left.at(0, 0) = 2.0F;
        right.at(0, 0) = 3.0F;

        {
            const Matrix result =
                backend.matmul(left, right, budget);

            require(result.at(0, 0) == 6.0F,
                    "Incorrect computation");

            require(budget.snapshot().used_bytes == 48,
                    "Output not included in shared budget");

            expect_exception<std::length_error>([&] {
                (void)backend.matmul(left, right, budget);
            });
        }

        require(budget.snapshot().used_bytes == 32,
                "Output allocation not released");
    }

    require(budget.snapshot().used_bytes == 0,
            "Matrix allocation leaked");
}

void test_concurrent_reservations() {
    const MemoryBudget budget(64);

    using Lease = MemoryBudget::Lease;

    std::vector<std::future<Lease>> futures;
    std::vector<Lease> successful;

    futures.reserve(8);
    successful.reserve(8);

    for (int i = 0; i < 8; ++i) {
        futures.push_back(
            std::async(std::launch::async, [&budget] {
                return budget.reserve(32);
            })
        );
    }

    std::size_t rejected = 0;

    for (auto& future : futures) {
        try {
            successful.push_back(future.get());
        } catch (const std::length_error&) {
            ++rejected;
        }
    }

    require(successful.size() == 2,
            "Incorrect concurrent acceptance count");

    require(rejected == 6,
            "Incorrect concurrent rejection count");

    require(budget.snapshot().used_bytes == 64,
            "Concurrent memory accounting incorrect");

    require(budget.snapshot().peak_bytes == 64,
            "Incorrect concurrent peak");

    successful.clear();

    require(budget.snapshot().used_bytes == 0,
            "Concurrent reservation leaked");
}

} // namespace

int main(int argc, char** argv) {
    try {
        require(argc == 2, "Expected test name");

        const std::string_view name(argv[1]);

        if (name == "shape") {
            test_shape();
        } else if (name == "budget") {
            test_budget();
        } else if (name == "move") {
            test_tensor_move();
        } else if (name == "backend") {
            test_backend_budget();
        } else if (name == "concurrency") {
            test_concurrent_reservations();
        } else {
            throw std::invalid_argument("Unknown test");
        }

        std::cout << "PASS: " << name << '\n';
        return 0;

    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
