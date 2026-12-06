#include "brainkoala/distributed/admission.hpp"

#include <atomic>
#include <iostream>
#include <thread>
#include <vector>

namespace adm=brainkoala::distributed::admission;

void check(bool value,const char* message) {
    if (!value) {
        throw std::runtime_error(message);
    }
}

adm::Id id(unsigned value) {

    adm::Id result{};

    result[0]=static_cast<std::byte>(value&255U);
    result[1]=static_cast<std::byte>((value>>8U)&255U);

    return result;
}

adm::Request request(
    unsigned account,
    unsigned req,
    unsigned session,
    adm::Resources resources={40,3,3}
) {
    return {
        id(account),id(req),id(session),resources
    };
}

adm::Ticket submit(
    adm::Controller& controller,
    const adm::Request& value
) {
    const auto result=controller.submit(value);

    check(
        result.status==adm::Submission::queued,
        "Expected queue admission"
    );

    return result.ticket;
}

adm::Dispatch dispatch(adm::Controller& controller) {

    const auto result=controller.admit_next();

    check(
        result.has_value(),
        "Expected active dispatch"
    );

    return *result;
}

void empty(adm::Controller& controller) {

    const auto state=controller.snapshot();

    check(
        state.active==0 &&
        state.queued==0 &&
        state.cancelling==0 &&
        state.reserved==adm::Resources{},
        "Admission resources not fully released"
    );
}

void limits_and_identity() {

    try {

        adm::Controller invalid({
            64,64,1,1,{100,8,8}
        });

        (void)invalid;

        throw std::runtime_error(
            "Invalid limit accepted"
        );

    } catch (const std::invalid_argument&) {
    }

    adm::Controller controller({
        2,3,1,2,{100,8,8}
    });

    check(
        controller.submit(
            request(0,1,1)
        ).status==adm::Submission::invalid,
        "Invalid account identity accepted"
    );

    check(
        controller.submit(
            request(1,1,1,{0,3,3})
        ).status==adm::Submission::invalid,
        "Zero resource reservation accepted"
    );

    check(
        controller.submit(
            request(1,1,1,{101,3,3})
        ).status==adm::Submission::impossible_capacity,
        "Impossible memory request accepted"
    );

    check(
        controller.submit(
            request(1,1,1,{40,9,3})
        ).status==adm::Submission::impossible_capacity,
        "Impossible worker request accepted"
    );

    check(
        controller.submit(
            request(1,1,1,{40,3,9})
        ).status==adm::Submission::impossible_capacity,
        "Impossible CPU request accepted"
    );

    const auto a=submit(
        controller,request(1,1,1)
    );

    check(
        controller.submit(
            request(2,1,2)
        ).status==adm::Submission::duplicate_request,
        "Duplicate outstanding request accepted"
    );

    check(
        controller.submit(
            request(2,2,1)
        ).status==adm::Submission::session_busy,
        "Overlapping session accepted"
    );

    const auto b=submit(
        controller,request(1,2,2)
    );

    check(
        controller.submit(
            request(1,3,3)
        ).status==adm::Submission::account_queue_full,
        "Per-account queue limit ignored"
    );

    const auto c=submit(
        controller,request(2,3,3)
    );

    check(
        controller.submit(
            request(3,4,4)
        ).status==adm::Submission::queue_full,
        "Global queue limit ignored"
    );

    for (const auto& ticket:{a,b,c}) {

        check(
            controller.cancel(ticket)==
                adm::Cancellation::removed_queued,
            "Queued cancellation failed"
        );
    }

    empty(controller);

    std::cout
        << "Admission limits and identity: PASSED\n";
}

void fifo_and_account_limits() {

    adm::Controller controller({
        2,4,1,3,{100,8,8}
    });

    const auto a=submit(
        controller,request(1,1,1)
    );

    check(
        dispatch(controller).ticket==a,
        "First request not dispatched"
    );

    const auto b=submit(
        controller,request(1,2,2)
    );

    const auto c=submit(
        controller,request(2,3,3)
    );

    check(
        !controller.admit_next(),
        "Account cap or FIFO head ignored"
    );

    check(
        controller.finish(a),
        "First request cleanup failed"
    );

    check(
        dispatch(controller).ticket==b,
        "FIFO order violated"
    );

    check(
        dispatch(controller).ticket==c,
        "Independent account not dispatched"
    );

    auto snapshot=controller.snapshot();

    check(
        snapshot.active==2 &&
        snapshot.reserved==adm::Resources{80,6,6},
        "Concurrent reservations incorrect"
    );

    const auto d=submit(
        controller,request(3,4,4)
    );

    check(
        !controller.admit_next(),
        "Global active limit ignored"
    );

    check(controller.finish(b),"Cleanup B failed");

    check(
        dispatch(controller).ticket==d,
        "Waiting request not admitted after release"
    );

    check(controller.finish(c),"Cleanup C failed");
    check(controller.finish(d),"Cleanup D failed");

    empty(controller);

    std::cout
        << "FIFO and account concurrency: PASSED\n";
}

void aggregate_capacity() {

    const std::array<adm::Resources,3> blocked{{
        {70,3,3},
        {40,6,3},
        {40,3,6}
    }};

    for (const auto& need:blocked) {

        adm::Controller controller({
            2,4,1,2,{100,8,8}
        });

        const auto a=submit(
            controller,request(1,1,1)
        );

        (void)dispatch(controller);

        const auto b=submit(
            controller,request(2,2,2,need)
        );

        check(
            !controller.admit_next(),
            "Aggregate resource capacity exceeded"
        );

        check(
            controller.snapshot().reserved==
                adm::Resources{40,3,3},
            "Rejected dispatch changed reservations"
        );

        check(controller.finish(a),"Cleanup A failed");

        check(
            dispatch(controller).ticket==b,
            "Capacity release did not unblock queue"
        );

        check(controller.finish(b),"Cleanup B failed");

        empty(controller);
    }

    std::cout
        << "Memory, worker and CPU capacity: PASSED\n";
}

void cancellation_and_stale_cleanup() {

    adm::Controller controller({
        2,4,1,2,{100,8,8}
    });

    const auto original=request(1,1,1,{70,4,4});

    const auto old=submit(controller,original);

    (void)dispatch(controller);

    const auto waiting=submit(
        controller,request(2,2,2)
    );

    check(
        !controller.finish(waiting),
        "Queued request incorrectly completed"
    );

    check(
        controller.cancel(old)==
            adm::Cancellation::stop_requested,
        "Active cancellation not recorded"
    );

    check(
        controller.cancel(old)==
            adm::Cancellation::already_requested,
        "Repeated cancellation not idempotent"
    );

    check(
        controller.state(old)==adm::State::cancelling,
        "Cancellation state incorrect"
    );

    const auto current=controller.snapshot();

    check(
        current.active==1 &&
        current.cancelling==1 &&
        current.reserved==adm::Resources{70,4,4},
        "Cancellation prematurely released capacity"
    );

    check(
        !controller.admit_next(),
        "Cancelling request overcommitted capacity"
    );

    check(
        controller.finish(old),
        "Confirmed cancellation cleanup failed"
    );

    check(
        dispatch(controller).ticket==waiting,
        "Queue not released after confirmed stop"
    );

    check(
        controller.finish(waiting),
        "Waiting request cleanup failed"
    );

    const auto fresh=submit(controller,original);

    check(
        fresh.ordinal>old.ordinal,
        "Admission ticket reused"
    );

    (void)dispatch(controller);

    check(
        !controller.finish(old),
        "Stale cleanup released newer request"
    );

    check(
        controller.cancel(old)==
            adm::Cancellation::not_found,
        "Stale cancellation affected newer request"
    );

    check(
        controller.state(fresh)==adm::State::active,
        "Newer request state corrupted"
    );

    check(
        controller.finish(fresh),
        "Fresh request cleanup failed"
    );

    check(
        !controller.finish(fresh),
        "Double cleanup accepted"
    );

    empty(controller);

    std::cout
        << "Cancellation and stale cleanup fencing: PASSED\n";
}

// Use the widely supported std::thread API rather
// than requiring std::jthread from the standard library.
// The caller's captured state remains alive until every
// successfully launched thread has been joined.
template<class Action>
void run_parallel(std::size_t count, Action action) {

    std::vector<std::thread> threads;
    threads.reserve(count);

    try {

        for (std::size_t i=0;i<count;++i) {

            threads.emplace_back([&action,i] {
                action(i);
            });
        }

    } catch (...) {

        // If a later thread cannot be created, join
        // all earlier threads before propagating failure.
        for (auto& thread:threads) {

            if (thread.joinable()) {
                thread.join();
            }
        }

        throw;
    }

    for (auto& thread:threads) {
        thread.join();
    }
}

void concurrent_admission() {

    adm::Controller controller({
        2,8,1,2,{100,8,8}
    });

    std::array<adm::SubmitResult,8> submissions{};


    run_parallel(submissions.size(),[&](std::size_t i) {

        submissions[i]=controller.submit(
            request(1,1,1)
        );

    });

    const auto accepted=std::count_if(
        submissions.begin(),submissions.end(),
        [](const auto& result) {
            return result.status==adm::Submission::queued;
        }
    );

    check(
        accepted==1,
        "Concurrent duplicate request admission"
    );

    for (const auto& result:submissions) {

        if (result.status==adm::Submission::queued) {

            check(
                controller.cancel(result.ticket)==
                    adm::Cancellation::removed_queued,
                "Concurrent admission cleanup failed"
            );

        } else {

            check(
                result.status==
                    adm::Submission::duplicate_request,
                "Unexpected duplicate admission outcome"
            );
        }
    }

    empty(controller);

    for (unsigned i=1;i<=8;++i) {
        (void)submit(controller,request(i,i,i));
    }

    std::array<
        std::optional<adm::Dispatch>,8
    > dispatched{};

    run_parallel(dispatched.size(),[&](std::size_t i) {

        dispatched[i]=controller.admit_next();

    });

    std::vector<adm::Ticket> active;

    for (const auto& item:dispatched) {
        if (item) active.push_back(item->ticket);
    }

    check(
        active.size()==2,
        "Concurrent dispatch exceeded active limit"
    );

    const auto snapshot=controller.snapshot();

    check(
        snapshot.active==2 &&
        snapshot.queued==6 &&
        snapshot.reserved==adm::Resources{80,6,6},
        "Concurrent dispatch accounting corrupted"
    );

    for (const auto& ticket:active) {
        check(
            controller.finish(ticket),
            "Concurrent dispatch cleanup failed"
        );
    }

    while (const auto item=controller.admit_next()) {

        check(
            controller.finish(item->ticket),
            "Remaining queue cleanup failed"
        );
    }

    empty(controller);

    std::cout
        << "Concurrent duplicate and dispatch races: PASSED\n";
}

int main() {

    try {

        limits_and_identity();
        fifo_and_account_limits();
        aggregate_capacity();
        cancellation_and_stale_cleanup();

        for (int repeat=0;repeat<32;++repeat) {
            concurrent_admission();
        }

        std::cout
            << "BOUNDED ADMISSION ACCEPTANCE: PASSED\n";

        return 0;

    } catch (const std::exception& e) {

        std::cerr << "FAIL: " << e.what() << '\n';

        return 1;
    }
}
