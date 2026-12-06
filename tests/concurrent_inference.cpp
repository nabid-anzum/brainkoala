#include "../src/distributed/private_supervisor.hpp"

#include <thread>

namespace ps=brainkoala::distributed::private_supervisor;
namespace adm=brainkoala::distributed::admission;

using namespace std::chrono_literals;

adm::Id identity(unsigned group,unsigned number) {

    adm::Id result{};

    result[0]=static_cast<std::byte>(group);
    result[1]=static_cast<std::byte>(number);

    return result;
}

adm::Request request(
    unsigned group,unsigned account,unsigned number
) {
    return {
        identity(group,account),
        identity(group+16U,number),
        identity(group+32U,number),
        {}
    };
}

adm::Ticket submit(
    ps::Supervisor& supervisor,
    adm::Request request,
    const std::string& label,
    const std::string& prompt
) {

    const auto result=supervisor.submit(
        request,label,prompt
    );

    ps::check(
        result.status==adm::Submission::queued,
        "Expected private request submission"
    );

    return result.ticket;
}

bool successful(
    const ps::Completion& result,
    int failed_identity=-1
) {

    if (
        result.cancelled ||
        result.timed_out ||
        result.controller_code!=0
    ) {
        return false;
    }

    for (
        std::size_t i=0;
        i<result.worker_codes.size();
        ++i
    ) {
        const auto expected=
            static_cast<int>(i)==failed_identity
                ? 137 : 0;

        if (result.worker_codes[i]!=expected) return false;
    }

    return true;
}

void run(
    const ps::Configuration& config,
    const std::string& scenario,
    unsigned group
) {

    std::cout
        << "SCENARIO_BEGIN " << scenario
        << std::endl;

    const adm::Limits limits{
        2,2,1,1,
        {3072*ps::mib,8,8}
    };

    ps::Supervisor supervisor(config,limits);

    const bool normal=scenario=="normal";

    const auto req_a=request(group,1,1);
    const auto req_b=request(group,2,2);

    const auto a=submit(
        supervisor,req_a,scenario+"-a",
        normal ? "/inputs/case0.txt" : "/inputs/case1.txt"
    );

    const auto b=submit(
        supervisor,req_b,scenario+"-b",
        normal ? "/inputs/case1.txt" : "/inputs/case0.txt"
    );

    supervisor.dispatch();

    const auto initial=supervisor.snapshot();

    ps::check(
        initial.active==2 &&
        initial.queued==0 &&
        initial.reserved==
            adm::Resources{3072*ps::mib,8,8},
        "Concurrent resource reservations incorrect"
    );

    std::optional<adm::Ticket> queued;

    if (normal) {

        const auto req_c=request(group,1,3);

        queued=submit(
            supervisor,req_c,
            scenario+"-c","/inputs/case1.txt"
        );

        ps::check(
            supervisor.submit(
                req_c,scenario+"-duplicate","/inputs/case1.txt"
            ).status==adm::Submission::duplicate_request,
            "Duplicate live request accepted"
        );

        auto overlapping=request(group,3,4);
        overlapping.session=req_a.session;

        ps::check(
            supervisor.submit(
                overlapping,scenario+"-session","/inputs/case1.txt"
            ).status==adm::Submission::session_busy,
            "Overlapping live session accepted"
        );

        ps::check(
            supervisor.submit(
                request(group,1,4),
                scenario+"-account","/inputs/case1.txt"
            ).status==adm::Submission::account_queue_full,
            "Live account queue limit ignored"
        );

        const auto removed=submit(
            supervisor,request(group,3,4),
            scenario+"-removed","/inputs/case1.txt"
        );

        ps::check(
            supervisor.submit(
                request(group,4,5),
                scenario+"-overflow","/inputs/case1.txt"
            ).status==adm::Submission::queue_full,
            "Live global queue limit ignored"
        );

        supervisor.dispatch();

        ps::check(
            supervisor.snapshot().active==2 &&
            supervisor.snapshot().queued==2,
            "Queued execution bypassed capacity"
        );

        (void)supervisor.cancel(removed);

        ps::check(
            supervisor.snapshot().queued==1,
            "Queued cancellation failed"
        );

        std::cout
            << "LIVE_QUEUE_AND_CAPACITY_GATES: PASSED"
            << std::endl;
    }

    std::vector<ps::Completion> results;
    results.reserve(3);

    bool overlap=false;
    bool injected=false;

    const auto deadline=ps::Clock::now()+180s;

    while (ps::Clock::now()<deadline) {

        auto completed=supervisor.tick();

        for (auto& result:completed) {
            results.push_back(std::move(result));
        }

        const auto pa=supervisor.progress(a);
        const auto pb=supervisor.progress(b);

        if (
            pa && pb &&
            pa->executing && pb->executing &&
            pa->controller_running &&
            pb->controller_running
        ) {

            if (!overlap) {

                overlap=true;

                std::cout
                    << "REAL_EXECUTION_OVERLAP scenario="
                    << scenario
                    << " a_commits=" << pa->commits
                    << " b_commits=" << pb->commits
                    << std::endl;
            }

            if (
                !normal && !injected &&
                pa->commits>=2 &&
                pb->commits<17
            ) {

                injected=true;

                std::cout
                    << "ISOLATED_FAULT scenario=" << scenario
                    << " a_commits=" << pa->commits
                    << " b_commits=" << pb->commits
                    << std::endl;

                if (scenario=="recover") {

                    // Existing capability placement assigns
                    // identity 0 to the middle partition.

                    supervisor.disconnect_worker(a,0);

                } else {

                    ps::check(
                        scenario=="cancel",
                        "Unknown concurrent scenario"
                    );

                    auto stopped=supervisor.cancel(a);

                    ps::check(
                        stopped.has_value() &&
                        stopped->cancelled,
                        "Live cancellation did not complete"
                    );

                    results.push_back(std::move(*stopped));
                }
            }
        }

        supervisor.dispatch();

        const auto state=supervisor.snapshot();

        ps::check(
            state.active<=2 &&
            state.reserved.memory_bytes<=3072*ps::mib &&
            state.reserved.worker_slots<=8 &&
            state.reserved.cpu_threads<=8,
            "Aggregate resources overcommitted"
        );

        if (state.active==0 && state.queued==0) break;

        std::this_thread::sleep_for(20ms);
    }

    ps::check(overlap,"No real execution overlap observed");

    ps::check(
        normal || injected,
        "Required fault was not injected during overlap"
    );

    const auto final=supervisor.snapshot();

    ps::check(
        final.active==0 &&
        final.queued==0 &&
        final.cancelling==0 &&
        final.reserved==adm::Resources{},
        "Outstanding reservations after execution"
    );

    ps::check(
        results.size()==(normal ? 3U : 2U),
        "Unexpected completed execution count"
    );

    bool saw_a=false;
    bool saw_b=false;
    bool saw_c=false;

    for (const auto& result:results) {

        if (result.ticket==a) {

            ps::check(!saw_a,"Duplicate A completion");
            saw_a=true;

            if (scenario=="cancel") {

                ps::check(
                    result.cancelled &&
                    !result.timed_out &&
                    result.controller_code==137 &&
                    std::all_of(
                        result.worker_codes.begin(),
                        result.worker_codes.end(),
                        [](int code) {
                            return code>=0;
                        }
                    ),
                    "Cancelled execution not fully reaped"
                );

            } else {

                ps::check(
                    successful(
                        result,scenario=="recover" ? 0 : -1
                    ),
                    "Conversation A failed"
                );
            }

        } else if (result.ticket==b) {

            ps::check(!saw_b,"Duplicate B completion");
            saw_b=true;

            ps::check(
                successful(result),
                "Independent conversation B failed"
            );

        } else if (queued && result.ticket==*queued) {

            ps::check(!saw_c,"Duplicate queued completion");
            saw_c=true;

            ps::check(
                successful(result),
                "Previously queued conversation failed"
            );

        } else {

            throw std::runtime_error(
                "Unexpected request completion"
            );
        }
    }

    ps::check(
        saw_a && saw_b && (saw_c==normal),
        "Missing expected completion"
    );

    ps::check(
        !supervisor.cancel(a),
        "Stale cancellation unexpectedly succeeded"
    );

    ps::check(
        supervisor.snapshot().reserved==adm::Resources{},
        "Stale cancellation changed resources"
    );

    std::cout
        << "ALL_RESERVATIONS_RELEASED scenario="
        << scenario << std::endl;

    std::cout
        << "CONCURRENT_SCENARIO " << scenario
        << ": PASSED" << std::endl;
}

int main(int argc,char** argv) {

    try {

        ps::check(argc==6,"Invalid private driver arguments");

        const ps::Configuration config{
            argv[1],argv[2],"/out",
            {argv[3],argv[4]},
            argv[5]
        };

        {
            ps::Supervisor insufficient(
                config,
                {1,1,1,1,{1024*ps::mib,4,4}}
            );

            ps::check(
                insufficient.submit(
                    request(9,1,1),
                    "impossible","/inputs/case0.txt"
                ).status==adm::Submission::impossible_capacity,
                "Impossible execution capacity accepted"
            );

            ps::check(
                insufficient.snapshot().reserved==
                    adm::Resources{},
                "Rejected capacity request reserved memory"
            );

            std::cout
                << "IMPOSSIBLE_EXECUTION_CAPACITY: REJECTED"
                << std::endl;
        }

        run(config,"normal",1);
        run(config,"recover",2);
        run(config,"cancel",3);

        std::cout
            << "REAL CONCURRENT INFERENCE SCENARIOS: 3/3 PASSED"
            << std::endl;

        return 0;

    } catch (const std::exception& error) {

        std::cerr << "FAIL: " << error.what() << '\n';

        return 1;
    }
}
