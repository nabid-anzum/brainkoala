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

struct StageNeed final {

    fl::Resources resources{};

    // Application bytes in each direction for one row.
    std::uint64_t input_bytes=0;
    std::uint64_t output_bytes=0;

    bool operator==(const StageNeed&) const=default;
};

// These are controller-observed acknowledged service
// durations, not worker-reported neural kernel timing.
struct Calibration final {

    StageNeed need{};
    fl::Tick measured_at=0;

    std::array<std::uint64_t,3> service_us{};
};

struct Profile final {

    fl::Connection owner{};
    bp::ModelDigest model{};

    // Independent link observation timestamp.
    fl::Tick measured_at=0;

    LinkMetrics link{};

    // Legacy compute-only estimates, retained for the
    // existing portable placement foundation.
    std::array<std::uint64_t,stage_count> decode_us{};

    // Measured admission requires a matching live
    // resource-policy revision and calibrated stages.
    std::uint64_t policy_revision=0;

    std::array<
        std::optional<Calibration>,
        stage_count
    > calibration{};
};

enum class CostBasis {
    compute_only,
    acknowledged_service
};

enum class DomainMode {
    distinct,
    private_shared
};

inline bool fresh_measurement(
    fl::Tick measured_at,
    fl::Tick now,
    fl::Tick maximum_age
) noexcept {

    return measured_at<=now &&
        now-measured_at<=maximum_age;
}

inline bool valid_need(const StageNeed& need) noexcept {

    return
        fl::positive(need.resources) &&
        fl::bounded(need.resources) &&
        need.input_bytes>0 &&
        need.input_bytes<=maximum_payload &&
        need.output_bytes>0 &&
        need.output_bytes<=maximum_payload;
}

inline bool valid_calibration(
    const Calibration& value
) noexcept {

    return valid_need(value.need) &&
        std::all_of(
            value.service_us.begin(),
            value.service_us.end(),
            valid_duration
        );
}

// Trusted controller-side recording after validated
// execution and confirmed temporary resource release.
inline bool record_calibration(
    Profile& profile,
    const fl::DeviceView& view,
    std::size_t stage,
    const Calibration& value
) {

    if (
        stage>=stage_count ||
        profile.calibration[stage] ||
        profile.owner.device!=view.device ||
        profile.owner.epoch!=view.epoch ||
        profile.model==bp::ModelDigest{} ||
        profile.policy_revision==0 ||
        profile.policy_revision!=view.policy_revision ||
        !view.fresh ||
        view.state!=fl::State::idle ||
        view.reservation ||
        !valid_calibration(value) ||
        value.measured_at>=view.lease_until ||
        !fl::fits(
            value.need.resources,
            view.schedulable
        )
    ) {
        return false;
    }

    profile.calibration[stage]=value;

    return true;
}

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

    CostBasis basis=CostBasis::compute_only;

    DomainMode domain_mode=DomainMode::distinct;

    // Reduced redundancy must be explicitly requested.
    // No implicit fallback from protected admission.
    bool require_standby=true;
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

    std::size_t count=slot_count;

    DomainMode domain_mode=DomainMode::distinct;
};

inline bool valid_request(const Request& request) noexcept {

    if (
        request.model==bp::ModelDigest{} ||
        request.protected_stage>=stage_count ||
        (
            request.basis!=CostBasis::compute_only &&
            request.basis!=CostBasis::acknowledged_service
        ) ||
        (
            request.domain_mode!=DomainMode::distinct &&
            request.domain_mode!=DomainMode::private_shared
        ) ||
        (
            request.basis==CostBasis::compute_only &&
            (
                request.domain_mode!=DomainMode::distinct ||
                !request.require_standby
            )
        ) ||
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

    std::array<fl::Tick,stage_count> valid_through{};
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
            !fl::positive(view->schedulable) ||
            (
                request.basis==CostBasis::acknowledged_service &&
                (
                    profile.policy_revision==0 ||
                    profile.policy_revision!=view->policy_revision
                )
            )
        ) {
            continue;
        }

        Candidate candidate{};

        candidate.view=*view;

        candidate.profile=profile;

        const auto link_expiry=std::min(
            saturating_add(
                profile.measured_at,
                request.max_age_seconds
            ),
            view->lease_until-1
        );

        for (std::size_t stage=0;
             stage<stage_count;++stage) {

            const auto& need=request.stages[stage];

            if (
                !fl::fits(
                    need.resources,
                    view->schedulable
                )
            ) {
                continue;
            }

            const auto& link=profile.link;

            const auto network_floor=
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

            std::uint64_t estimate=0;

            auto expires=link_expiry;

            if (
                request.basis==
                    CostBasis::acknowledged_service
            ) {

                const auto& observed=
                    profile.calibration[stage];

                if (
                    !observed ||
                    !valid_calibration(*observed) ||
                    observed->need!=need ||
                    !fresh_measurement(
                        observed->measured_at,
                        now,
                        request.max_age_seconds
                    )
                ) {
                    continue;
                }

                const auto service_max=
                    *std::max_element(
                        observed->service_us.begin(),
                        observed->service_us.end()
                    );

                // The acknowledged service measurement
                // already includes transport. The live
                // network estimate is a separate floor,
                // never another additive full-service cost.
                estimate=std::max(
                    service_max,network_floor
                );

                expires=std::min(
                    expires,
                    saturating_add(
                        observed->measured_at,
                        request.max_age_seconds
                    )
                );

            } else {

                const auto compute=
                    profile.decode_us[stage];

                if (!valid_duration(compute)) continue;

                estimate=compute+network_floor;
            }

            if (estimate<=request.max_step_us) {

                candidate.cost[stage]=estimate;
                candidate.valid_through[stage]=expires;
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

    const auto selected_count=
        request.require_standby
            ? slot_count
            : stage_count;

    if (candidates.size()<selected_count) {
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

    const auto compatible=[&](
        std::size_t a,std::size_t b
    ) {

        if (a==b) return false;

        const bool shared=
            candidates[a].view.domain==
            candidates[b].view.domain;

        return request.domain_mode==DomainMode::distinct
            ? !shared
            : shared;
    };

    const auto shared_capacity=[&](
        const std::array<std::size_t,slot_count>& selected
    ) {

        if (
            request.domain_mode==DomainMode::distinct
        ) {
            return true;
        }

        fl::Resources total{};

        fl::Resources available{
            fl::maximum_memory,
            fl::maximum_threads
        };

        for (std::size_t n=0;n<selected_count;++n) {

            const auto stage=
                n<stage_count ? n : spare_stage;

            const auto& need=request.stages[stage];

            const auto& view=
                candidates[selected[n]].view;

            total.memory_bytes+=
                need.resources.memory_bytes;

            total.cpu_threads+=
                need.resources.cpu_threads;

            available=fl::minimum(
                available,
                fl::minimum(
                    view.offer.available,
                    view.domain_limit
                )
            );
        }

        // All workers still share one genuine capacity
        // domain. Overlapping availability is not summed.
        return fl::fits(total,available);
    };

    std::optional<Plan> best;

    std::array<fl::Id,slot_count> best_ids{};

    const auto consider=[&](
        const std::array<std::size_t,slot_count>& selected,
        std::uint64_t primary_cost,
        std::uint64_t replacement_cost
    ) {

        if (!shared_capacity(selected)) return false;

        std::array<fl::Id,slot_count> ids{};

        for (std::size_t n=0;n<selected_count;++n) {

            ids[n]=candidates[selected[n]].view.device;
        }

        const bool better=
            !best ||
            primary_cost<best->estimated_step_us ||
            (
                primary_cost==best->estimated_step_us &&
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

            plan.count=selected_count;
            plan.domain_mode=request.domain_mode;
            plan.model=request.model;
            plan.protected_stage=
                request.require_standby
                    ? spare_stage
                    : stage_count;

            plan.planned_at=now;
            plan.valid_through=
                std::numeric_limits<fl::Tick>::max();

            plan.estimated_step_us=primary_cost;

            plan.estimated_replacement_step_us=
                replacement_cost;

            for (std::size_t n=0;n<selected_count;++n) {

                const auto stage=
                    n<stage_count ? n : spare_stage;

                const auto& candidate=
                    candidates[selected[n]];

                plan.valid_through=std::min(
                    plan.valid_through,
                    candidate.valid_through[stage]
                );

                plan.slots[n]=Slot{
                    candidate.profile.owner,
                    candidate.view.domain,
                    candidate.view.heartbeat_sequence,
                    request.stages[stage].resources,
                    stage,
                    n<stage_count
                        ? fl::Allocation::active
                        : fl::Allocation::standby,
                    candidate.cost[stage]
                };
            }

            best=plan;
            best_ids=ids;
        }

        return true;
    };

    const auto count=candidates.size();

    for (std::size_t i=0;i<count;++i) {

        if (candidates[i].cost[0]==0) continue;

        for (std::size_t j=0;j<count;++j) {

            if (
                candidates[j].cost[1]==0 ||
                !compatible(i,j)
            ) {
                continue;
            }

            for (std::size_t k=0;k<count;++k) {

                if (
                    candidates[k].cost[2]==0 ||
                    !compatible(i,k) ||
                    !compatible(j,k)
                ) {
                    continue;
                }

                const std::array<std::size_t,stage_count>
                    primary{i,j,k};

                const auto primary_cost=
                    candidates[i].cost[0]+
                    candidates[j].cost[1]+
                    candidates[k].cost[2];

                if (
                    primary_cost>request.max_step_us ||
                    (
                        best &&
                        primary_cost>best->estimated_step_us
                    )
                ) {
                    continue;
                }

                if (!request.require_standby) {

                    (void)consider(
                        {i,j,k,0},primary_cost,0
                    );

                    continue;
                }

                for (const auto spare:spares) {

                    const auto replacement=
                        primary_cost-
                        candidates[
                            primary[spare_stage]
                        ].cost[spare_stage]+
                        candidates[spare].cost[spare_stage];

                    if (replacement>request.max_step_us) {
                        break;
                    }

                    if (
                        !compatible(i,spare) ||
                        !compatible(j,spare) ||
                        !compatible(k,spare)
                    ) {
                        continue;
                    }

                    if (
                        consider(
                            {i,j,k,spare},
                            primary_cost,
                            replacement
                        )
                    ) {
                        break;
                    }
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
        (
            plan.count!=stage_count &&
            plan.count!=slot_count
        ) ||
        (
            plan.count==slot_count &&
            plan.protected_stage>=stage_count
        ) ||
        (
            plan.count==stage_count &&
            (
                plan.protected_stage!=stage_count ||
                plan.estimated_replacement_step_us!=0
            )
        ) ||
        (
            plan.domain_mode!=DomainMode::distinct &&
            plan.domain_mode!=DomainMode::private_shared
        ) ||
        plan.model==bp::ModelDigest{}
    ) {
        return std::nullopt;
    }

    std::array<fl::Connection,slot_count> connections{};

    std::array<std::uint64_t,slot_count> sequences{};

    std::array<fl::Resources,slot_count> needs{};

    std::array<fl::Allocation,slot_count> roles{};

    for (std::size_t i=0;i<plan.count;++i) {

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

    const auto selected=
        std::span(connections).first(plan.count);

    const auto observed=
        std::span(sequences).first(plan.count);

    const auto resources=
        std::span(needs).first(plan.count);

    const auto allocations=
        std::span(roles).first(plan.count);

    if (plan.domain_mode==DomainMode::private_shared) {

        return registry.reserve_group(
            selected,resources,now,
            allocations,observed
        );
    }

    return registry.reserve_distinct(
        selected,observed,resources,allocations,now
    );
}

} // namespace brainkoala::distributed::placement
