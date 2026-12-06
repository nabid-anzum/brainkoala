#pragma once

#include "brainkoala/distributed/fleet.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

namespace brainkoala::distributed::placement {

namespace fl=fleet;
namespace bp=protocol;

inline constexpr std::uint64_t microseconds=1000000;

inline constexpr std::uint64_t maximum_duration_us=
    60*microseconds;

inline constexpr std::uint64_t maximum_payload=
    16*1024*1024;

inline constexpr std::uint64_t maximum_rate=
    1000000000000ULL;

inline constexpr std::size_t maximum_probes=64;

inline constexpr std::size_t stage_count=3;

inline constexpr std::size_t slot_count=4;

// Samples must originate from a trusted controller-side
// measurement implementation, not unverified worker claims.
//
// These are application-level probe outcomes and effective
// payload goodput observations, not raw packet-loss counters.
struct Probe final {

    bool completed=false;

    std::uint64_t round_trip_us=0;

    std::uint64_t upload_bytes=0;
    std::uint64_t upload_us=0;

    std::uint64_t download_bytes=0;
    std::uint64_t download_us=0;
};

struct LinkMetrics final {

    std::uint32_t attempts=0;
    std::uint32_t successful=0;

    std::uint64_t round_trip_p95_us=0;

    // Conservative latency spread: p95 minus lower median.
    std::uint64_t jitter_us=0;

    std::uint64_t upload_bytes_per_second=0;
    std::uint64_t download_bytes_per_second=0;
};

inline bool valid_duration(std::uint64_t duration) noexcept {

    return duration>0 &&
        duration<=maximum_duration_us;
}

inline bool valid_transfer(
    std::uint64_t bytes,
    std::uint64_t duration
) noexcept {

    return bytes>0 &&
        bytes<=maximum_payload &&
        valid_duration(duration);
}

inline std::optional<LinkMetrics> summarize(
    std::span<const Probe> samples
) {

    if (
        samples.size()<3 ||
        samples.size()>maximum_probes
    ) {
        return std::nullopt;
    }

    std::array<std::uint64_t,maximum_probes> round_trips{};

    std::size_t successful=0;

    std::uint64_t upload=maximum_rate;
    std::uint64_t download=maximum_rate;

    for (const auto& sample:samples) {

        if (!sample.completed) continue;

        if (
            !valid_duration(sample.round_trip_us) ||
            !valid_transfer(
                sample.upload_bytes,sample.upload_us
            ) ||
            !valid_transfer(
                sample.download_bytes,sample.download_us
            )
        ) {
            return std::nullopt;
        }

        round_trips[successful++]=sample.round_trip_us;

        upload=std::min(
            upload,
            sample.upload_bytes*microseconds/
                sample.upload_us
        );

        download=std::min(
            download,
            sample.download_bytes*microseconds/
                sample.download_us
        );
    }

    if (
        successful<3 ||
        upload==0 ||
        download==0
    ) {
        return std::nullopt;
    }

    const auto ordered=
        std::span(round_trips).first(successful);

    std::sort(ordered.begin(),ordered.end());

    const auto p95_index=(95*successful+99)/100-1;

    const auto median_index=(successful-1)/2;

    return LinkMetrics{
        static_cast<std::uint32_t>(samples.size()),
        static_cast<std::uint32_t>(successful),
        ordered[p95_index],
        ordered[p95_index]-ordered[median_index],
        upload,
        download
    };
}

// Profile pins a measurement to an authenticated connection
// epoch and exact model binding.
//
// A zero stage service time means that the device has not
// demonstrated compatibility with that partition.
struct Profile final {

    fl::Connection owner{};

    bp::ModelDigest model{};

    fl::Tick measured_at=0;

    LinkMetrics link{};

    std::array<std::uint64_t,stage_count>
        decode_us{};
};

struct StageNeed final {

    fl::Resources resources{};

    // Expected application-frame sizes for one decode row.
    std::uint64_t input_bytes=0;
    std::uint64_t output_bytes=0;
};

struct Request final {

    bp::ModelDigest model{};

    std::array<StageNeed,stage_count> stages{};

    std::size_t protected_stage=1;

    fl::Tick max_age_seconds=5;

    std::uint64_t max_round_trip_us=500000;
    std::uint64_t max_jitter_us=100000;

    // Maximum application probe failure proportion.
    std::uint32_t max_failure_ppm=100000;

    std::uint64_t max_step_us=1000000;
};

struct Slot final {

    fl::Connection owner{};

    fl::Id domain{};

    std::uint64_t heartbeat_sequence=0;

    fl::Resources resources{};

    std::size_t stage=0;

    fl::Allocation allocation=fl::Allocation::active;

    std::uint64_t estimated_us=0;
};

struct Plan final {

    std::array<Slot,slot_count> slots{};

    bp::ModelDigest model{};

    std::size_t protected_stage=0;

    fl::Tick planned_at=0;
    fl::Tick valid_through=0;

    std::uint64_t estimated_step_us=0;

    // Predicted steady-state service time once the prepared
    // standby has recovered. Replay delay is not included.
    std::uint64_t estimated_replacement_step_us=0;
};

inline bool valid_request(const Request& request) noexcept {

    if (
        request.model==bp::ModelDigest{} ||
        request.protected_stage>=stage_count ||
        request.max_age_seconds==0 ||
        request.max_age_seconds>60 ||
        !valid_duration(request.max_round_trip_us) ||
        request.max_jitter_us>maximum_duration_us ||
        request.max_failure_ppm>1000000 ||
        request.max_step_us==0 ||
        request.max_step_us>600*microseconds
    ) {
        return false;
    }

    for (const auto& stage:request.stages) {

        if (
            !fl::positive(stage.resources) ||
            !fl::bounded(stage.resources) ||
            stage.input_bytes==0 ||
            stage.input_bytes>maximum_payload ||
            stage.output_bytes==0 ||
            stage.output_bytes>maximum_payload
        ) {
            return false;
        }
    }

    return true;
}

inline bool eligible_link(
    const LinkMetrics& link,
    const Request& request
) noexcept {

    if (
        link.attempts<3 ||
        link.attempts>maximum_probes ||
        link.successful<3 ||
        link.successful>link.attempts ||
        link.round_trip_p95_us==0 ||
        link.round_trip_p95_us>
            request.max_round_trip_us ||
        link.jitter_us>link.round_trip_p95_us ||
        link.jitter_us>request.max_jitter_us ||
        link.upload_bytes_per_second==0 ||
        link.upload_bytes_per_second>maximum_rate ||
        link.download_bytes_per_second==0 ||
        link.download_bytes_per_second>maximum_rate
    ) {
        return false;
    }

    const auto failed=
        static_cast<std::uint64_t>(
            link.attempts-link.successful
        );

    return failed*microseconds<=
        static_cast<std::uint64_t>(
            request.max_failure_ppm
        )*link.attempts;
}

inline std::uint64_t transfer_us(
    std::uint64_t bytes,
    std::uint64_t rate
) {

    if (
        bytes==0 ||
        bytes>maximum_payload ||
        rate==0 ||
        rate>maximum_rate
    ) {
        throw std::invalid_argument(
            "Invalid placement transfer estimate"
        );
    }

    const auto scaled=bytes*microseconds;

    return scaled/rate+
        static_cast<std::uint64_t>(scaled%rate!=0);
}

inline fl::Tick saturating_add(
    fl::Tick first,
    fl::Tick second
) noexcept {

    constexpr auto maximum=
        std::numeric_limits<fl::Tick>::max();

    return second>maximum-first
        ? maximum
        : first+second;
}

struct Candidate final {

    fl::DeviceView view{};

    Profile profile{};

    // Zero denotes an ineligible partition assignment.
    std::array<std::uint64_t,stage_count> cost{};

    fl::Tick valid_through=0;
};

// This initial planner models serialized controller-relayed
// execution. A direct peer-to-peer topology will require
// path-specific measurements and a different cost model.
inline std::optional<Plan> choose(
    fl::Registry& registry,
    std::span<const Profile> profiles,
    const Request& request,
    fl::Tick now
) {

    if (!valid_request(request)) {

        throw std::invalid_argument(
            "Invalid placement request"
        );
    }

    if (profiles.size()>fl::maximum_devices) {

        throw std::invalid_argument(
            "Too many placement profiles"
        );
    }

    std::vector<Profile> ordered(
        profiles.begin(),profiles.end()
    );

    std::sort(
        ordered.begin(),ordered.end(),
        [](const Profile& a,const Profile& b) {
            return a.owner.device<b.owner.device;
        }
    );

    std::vector<Candidate> candidates;

    candidates.reserve(ordered.size());

    for (std::size_t i=0;i<ordered.size();++i) {

        const auto& profile=ordered[i];

        if (
            i>0 &&
            profile.owner.device==
                ordered[i-1].owner.device
        ) {
            throw std::invalid_argument(
                "Duplicate placement device profile"
            );
        }

        if (
            !fl::nonzero(profile.owner.device) ||
            profile.owner.epoch==0 ||
            profile.model!=request.model ||
            profile.measured_at>now ||
            now-profile.measured_at>
                request.max_age_seconds ||
            !eligible_link(profile.link,request)
        ) {
            continue;
        }

        const auto view=registry.device(
            profile.owner.device,now
        );

        if (
            !view ||
            !view->fresh ||
            view->epoch!=profile.owner.epoch ||
            view->state!=fl::State::idle ||
            view->reservation.has_value() ||
            view->lease_until<=now ||
            !fl::nonzero(view->domain) ||
            !fl::positive(view->schedulable)
        ) {
            continue;
        }

        Candidate candidate{};

        candidate.view=*view;

        candidate.profile=profile;

        candidate.valid_through=std::min(
            saturating_add(
                profile.measured_at,
                request.max_age_seconds
            ),
            view->lease_until-1
        );

        for (std::size_t stage=0;
             stage<stage_count;++stage) {

            const auto& need=request.stages[stage];

            const auto compute=profile.decode_us[stage];

            if (
                !valid_duration(compute) ||
                !fl::fits(
                    need.resources,
                    view->schedulable
                )
            ) {
                continue;
            }

            const auto& link=profile.link;

            // Conservative serialized service estimate.
            // This is a ranking heuristic, not a measured
            // end-to-end p95 or a throughput guarantee.
            const auto estimate=
                compute+
                link.round_trip_p95_us+
                link.jitter_us+
                transfer_us(
                    need.input_bytes,
                    link.upload_bytes_per_second
                )+
                transfer_us(
                    need.output_bytes,
                    link.download_bytes_per_second
                );

            if (estimate<=request.max_step_us) {
                candidate.cost[stage]=estimate;
            }
        }

        if (
            std::any_of(
                candidate.cost.begin(),
                candidate.cost.end(),
                [](std::uint64_t value) {
                    return value!=0;
                }
            )
        ) {
            candidates.push_back(candidate);
        }
    }

    // One compatible prepared standby is mandatory.
    // Four different trusted hardware domains are required.
    if (candidates.size()<slot_count) {
        return std::nullopt;
    }

    const auto spare_stage=request.protected_stage;

    std::vector<std::size_t> spares;

    for (std::size_t i=0;i<candidates.size();++i) {

        if (candidates[i].cost[spare_stage]!=0) {
            spares.push_back(i);
        }
    }

    std::sort(
        spares.begin(),spares.end(),
        [&](std::size_t a,std::size_t b) {

            const auto first=candidates[a].cost[spare_stage];
            const auto second=candidates[b].cost[spare_stage];

            if (first!=second) return first<second;

            return
                candidates[a].view.device<
                candidates[b].view.device;
        }
    );

    std::optional<Plan> best;

    std::array<fl::Id,slot_count> best_ids{};

    const auto count=candidates.size();

    const auto make_slot=[&](
        std::size_t index,
        std::size_t stage,
        fl::Allocation role
    ) {

        const auto& candidate=candidates[index];

        return Slot{
            candidate.profile.owner,
            candidate.view.domain,
            candidate.view.heartbeat_sequence,
            request.stages[stage].resources,
            stage,
            role,
            candidate.cost[stage]
        };
    };

    for (std::size_t i=0;i<count;++i) {

        const auto& first=candidates[i];

        if (first.cost[0]==0) continue;

        for (std::size_t j=0;j<count;++j) {

            const auto& middle=candidates[j];

            if (
                middle.cost[1]==0 ||
                middle.view.domain==first.view.domain
            ) {
                continue;
            }

            for (std::size_t k=0;k<count;++k) {

                const auto& last=candidates[k];

                if (
                    last.cost[2]==0 ||
                    last.view.domain==first.view.domain ||
                    last.view.domain==middle.view.domain
                ) {
                    continue;
                }

                const std::array<std::size_t,stage_count>
                    primary{i,j,k};

                const auto primary_cost=
                    first.cost[0]+
                    middle.cost[1]+
                    last.cost[2];

                if (
                    primary_cost>request.max_step_us ||
                    (
                        best &&
                        primary_cost>best->estimated_step_us
                    )
                ) {
                    continue;
                }

                const auto replaced_cost=
                    candidates[
                        primary[spare_stage]
                    ].cost[spare_stage];

                for (const auto spare_index:spares) {

                    const auto& spare=
                        candidates[spare_index];

                    const auto replacement_cost=
                        primary_cost-replaced_cost+
                        spare.cost[spare_stage];

                    // Spares are sorted by cost. Later
                    // entries cannot improve this bound.
                    if (
                        replacement_cost>request.max_step_us
                    ) {
                        break;
                    }

                    if (
                        spare.view.domain==
                            first.view.domain ||
                        spare.view.domain==
                            middle.view.domain ||
                        spare.view.domain==
                            last.view.domain
                    ) {
                        continue;
                    }

                    const std::array<fl::Id,slot_count> ids{
                        first.view.device,
                        middle.view.device,
                        last.view.device,
                        spare.view.device
                    };

                    const bool better=
                        !best ||
                        primary_cost<
                            best->estimated_step_us ||
                        (
                            primary_cost==
                                best->estimated_step_us &&
                            (
                                replacement_cost<
                                    best->estimated_replacement_step_us ||
                                (
                                    replacement_cost==
                                        best->estimated_replacement_step_us &&
                                    ids<best_ids
                                )
                            )
                        );

                    if (better) {

                        Plan plan{};

                        plan.model=request.model;

                        plan.protected_stage=spare_stage;

                        plan.planned_at=now;

                        plan.valid_through=std::min({
                            first.valid_through,
                            middle.valid_through,
                            last.valid_through,
                            spare.valid_through
                        });

                        plan.estimated_step_us=primary_cost;

                        plan.estimated_replacement_step_us=
                            replacement_cost;

                        for (std::size_t stage=0;
                             stage<stage_count;++stage) {

                            plan.slots[stage]=make_slot(
                                primary[stage],
                                stage,
                                fl::Allocation::active
                            );
                        }

                        plan.slots[3]=make_slot(
                            spare_index,
                            spare_stage,
                            fl::Allocation::standby
                        );

                        best=plan;

                        best_ids=ids;
                    }

                    // For this primary triple, the first
                    // compatible spare is optimal.
                    break;
                }
            }
        }
    }

    return best;
}

// Plans are trusted internal values, not public wire input.
// Admission atomically rechecks live resource consent,
// connection epochs, heartbeat sequences and domain exclusivity.
inline std::optional<std::vector<fl::Reservation>> admit(
    fl::Registry& registry,
    const Plan& plan,
    fl::Tick now
) {

    if (
        now<plan.planned_at ||
        now>plan.valid_through ||
        plan.protected_stage>=stage_count ||
        plan.model==bp::ModelDigest{}
    ) {
        return std::nullopt;
    }

    std::array<fl::Connection,slot_count> connections{};

    std::array<std::uint64_t,slot_count> sequences{};

    std::array<fl::Resources,slot_count> needs{};

    std::array<fl::Allocation,slot_count> roles{};

    for (std::size_t i=0;i<slot_count;++i) {

        const auto& slot=plan.slots[i];

        const auto expected_role=
            i<stage_count
                ? fl::Allocation::active
                : fl::Allocation::standby;

        const auto expected_stage=
            i<stage_count ? i : plan.protected_stage;

        if (
            slot.allocation!=expected_role ||
            slot.stage!=expected_stage ||
            slot.estimated_us==0
        ) {
            return std::nullopt;
        }

        connections[i]=slot.owner;
        sequences[i]=slot.heartbeat_sequence;
        needs[i]=slot.resources;
        roles[i]=slot.allocation;
    }

    return registry.reserve_distinct(
        connections,sequences,needs,roles,now
    );
}

} // namespace brainkoala::distributed::placement
