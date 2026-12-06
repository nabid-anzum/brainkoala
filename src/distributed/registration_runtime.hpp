#pragma once

#include "private_runtime.hpp"
#include "brainkoala/distributed/recovery.hpp"

#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <string>

#include <sched.h>
#include <unistd.h>

namespace brainkoala::distributed::registration_runtime {

namespace reg=registration;

using namespace runtime;

struct LocalPolicy final {
    bool enabled;
    std::uint64_t memory;
    std::uint32_t threads;
    std::uint32_t context;
    protocol::ModelDigest model;
};

inline std::string read_small(const char* path) {

    std::ifstream input(path,std::ios::binary);

    require(bool(input),"Cannot read local policy or resource file");

    std::array<char,1025> data{};

    input.read(data.data(),data.size());

    const auto count=input.gcount();

    require(
        count>0 && count<=1024 &&
        !input.bad() && input.eof(),
        "Invalid local policy or resource file size"
    );

    std::string text(
        data.data(),static_cast<std::size_t>(count)
    );

    require(
        text.find('\0')==std::string::npos,
        "NUL in local resource configuration"
    );

    return text;
}

inline LocalPolicy read_policy(const char* path) {

    std::istringstream input(read_small(path));

    std::string enabled,memory,threads,context,model,extra;

    require(
        bool(input>>enabled>>memory>>threads>>context>>model) &&
        !(input>>extra),
        "Invalid local resource policy schema"
    );

    const auto e=number(enabled);
    const auto m=number(memory);
    const auto t=number(threads);
    const auto c=number(context);

    require(
        e<=1 &&
        m<=512 &&
        t<=1 &&
        c<=reg::max_context,
        "Unsupported local resource policy"
    );

    return {
        e==1,
        m*reg::mib,
        static_cast<std::uint32_t>(t),
        static_cast<std::uint32_t>(c),
        hex<32>(model)
    };
}

inline std::string resource_word(const char* path) {

    std::istringstream input(read_small(path));

    std::string value,extra;

    require(
        bool(input>>value) && !(input>>extra),
        "Invalid Linux resource counter"
    );

    return value;
}

inline std::uint64_t page_bytes(long pages,long size) {

    require(
        pages>=0 && size>0,
        "Cannot inspect host memory"
    );

    const auto p=static_cast<std::uint64_t>(pages);
    const auto s=static_cast<std::uint64_t>(size);

    require(
        p<=std::numeric_limits<std::uint64_t>::max()/s,
        "Host memory counter overflow"
    );

    return p*s;
}

inline reg::Offer detect(const LocalPolicy& policy) {

    const auto page=::sysconf(_SC_PAGESIZE);

    const auto physical=page_bytes(
        ::sysconf(_SC_PHYS_PAGES),page
    );

    auto available=std::min(
        physical,
        page_bytes(::sysconf(_SC_AVPHYS_PAGES),page)
    );

    // Initial acceptance targets a cgroup-v2
    // isolated Linux container. Missing counters
    // fail closed rather than invent capacity.

    const auto limit=resource_word(
        "/sys/fs/cgroup/memory.max"
    );

    const auto current=number(
        resource_word("/sys/fs/cgroup/memory.current")
    );

    if (limit!="max") {

        const auto maximum=number(limit);

        const auto headroom=
            current>=maximum ? 0 : maximum-current;

        available=std::min(available,headroom);
    }

    cpu_set_t affinity;
    CPU_ZERO(&affinity);

    require(
        ::sched_getaffinity(
            0,sizeof(affinity),&affinity
        )==0,
        "Cannot inspect CPU affinity"
    );

    const auto cpus=CPU_COUNT(&affinity);

    require(cpus>0,"No eligible logical CPU");

    reg::Offer offer{
        physical,available,policy.memory,
        static_cast<std::uint32_t>(cpus),
        policy.threads,policy.context,policy.enabled
    };

    reg::validate(offer);

    return offer;
}

inline reg::Record read_record(
    transport::TlsChannel& channel,
    Deadline deadline
) {
    reg::Record record{};

    channel.read_wire_exact(record,deadline);

    return record;
}

inline constexpr const char* standby_name=
    "worker-004.test.brainkoala.invalid";

struct StandbyReleased final {};

struct RegisteredLaunch final {
    Assignment assignment;
    Consent consent;
    std::unique_ptr<transport::TlsChannel> channel;
};

inline RegisteredLaunch register_worker(
    std::size_t identity_index,
    unsigned selected_port,
    const char* policy_path
) {
    require(
        identity_index<=worker_names.size(),
        "Unknown private worker identity"
    );

    // Local policy and actual resource inspection
    // take place before controller assignment.

    const auto policy=read_policy(policy_path);
    const auto offer=detect(policy);

    const auto deadline=Clock::now()+30s;

    const std::string filename=
        "worker-"+std::to_string(identity_index);

    const transport::TlsContext context(
        transport::Role::worker,
        {
            "ca.pem",
            filename+".pem",
            filename+".key"
        }
    );

    auto channel=std::make_unique<transport::TlsChannel>(
        context,
        connect_private(selected_port,deadline),
        controller_name,
        deadline
    );

    channel->write_wire(
        reg::encode_offer(offer),deadline
    );

    std::cout
        << "LOCAL_OFFER identity=" << identity_index
        << " physical=" << offer.physical_memory
        << " available=" << offer.available_memory
        << " consent=" << offer.consent_memory
        << " eligible=" << reg::eligible_memory(offer)
        << std::endl;

    const auto assignment_deadline=
        identity_index==worker_names.size()
            ? Clock::now()+90s
            : deadline;

    const auto record=read_record(
        *channel,assignment_deadline
    );

    if (
        identity_index==worker_names.size() &&
        record==recovery::release_spare()
    ) {
        channel->write_wire(
            recovery::spare_released(),
            assignment_deadline
        );

        channel->shutdown(assignment_deadline);

        throw StandbyReleased{};
    }

    const auto assignment=reg::decode_assignment(record);

    // Reinspect resources before accepting the grant.
    // An authenticated controller cannot increase
    // the local policy ceiling.

    const auto fresh_policy=read_policy(policy_path);
    const auto fresh=detect(fresh_policy);

    const auto consent=reg::authorize(
        assignment,fresh,fresh_policy.model
    );

    require(
        assignment.lease<=std::chrono::seconds(15),
        "Registered assignment lease exceeds local limit"
    );

    std::cout
        << "LOCAL_ASSIGNMENT_ACCEPTED identity="
        << identity_index
        << " stage=" << assignment.index
        << " memory=" << assignment.memory_bytes
        << std::endl;

    return {
        assignment,consent,std::move(channel)
    };
}

} // namespace brainkoala::distributed::registration_runtime
