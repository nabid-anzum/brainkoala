#pragma once

#include "brainkoala/protocol/frame.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

namespace brainkoala::distributed::fleet {

using Id=protocol::Identifier;

// Monotonic seconds from the trusted controller clock.
using Tick=std::uint64_t;

inline constexpr std::size_t maximum_devices=64;
inline constexpr Tick maximum_lease_seconds=15;

inline constexpr std::uint64_t maximum_memory=
    std::uint64_t{1}<<50;

inline constexpr std::uint64_t maximum_threads=65536;

struct Resources final {
    std::uint64_t memory_bytes=0;
    std::uint64_t cpu_threads=0;

    bool operator==(const Resources&) const=default;
};

struct Enrollment final {

    // Stable device and shared capacity-domain identities
    // are assigned by the trusted enrollment authority.
    Id device{};
    Id domain{};
    Resources domain_limit{};

    bool operator==(const Enrollment&) const=default;
};

struct Offer final {

    Resources physical{};
    Resources available{};
    Resources consent{};

    bool enabled=false;
    bool draining=false;

    bool operator==(const Offer&) const=default;
};

struct Connection final {
    Id device{};
    std::uint64_t epoch=0;

    bool operator==(const Connection&) const=default;
};

enum class Allocation {
    active,
    standby
};

struct Reservation final {
    Connection owner{};
    std::uint64_t serial=0;
    Resources resources{};
    Allocation allocation=Allocation::active;

    bool operator==(const Reservation&) const=default;
};

// Persistent resource ownership is independent of
// live connections and monotonic-clock leases.
inline constexpr std::size_t maximum_durable_group=4;

struct DurableEntry final {
    Enrollment enrollment{};
    std::uint64_t epoch=0;
    std::uint64_t connected_incarnation=0;
    std::optional<Reservation> reservation;
};

struct DurableSnapshot final {
    std::array<DurableEntry,maximum_devices> entries{};
    std::size_t count=0;
    std::uint64_t next_serial=1;
    std::uint64_t controller_incarnation=0;
};

class Persistence {
public:

    virtual ~Persistence()=default;

    virtual DurableSnapshot restore(
        std::span<const Enrollment> roster
    )=0;

    virtual bool healthy() const noexcept=0;

    virtual void connected(
        const Enrollment& enrollment,
        const Connection& connection
    )=0;

    virtual void reserved(
        std::span<const Reservation> reservations
    )=0;

    virtual void promoted(
        const Reservation& previous,
        const Reservation& replacement
    )=0;

    virtual void stopped(
        const Reservation& reservation
    )=0;
};

enum class State : std::size_t {
    registered,
    offline,
    stale,
    paused,
    draining,
    ineligible,
    idle,
    active,
    standby
};

inline constexpr std::size_t state_count=9;

struct DeviceView final {
    Id device{};
    Id domain{};
    State state=State::registered;
    bool fresh=false;
    std::uint64_t epoch=0;
    std::uint64_t heartbeat_sequence=0;
    Tick lease_until=0;
    Offer offer{};
    std::optional<Reservation> reservation;
    Resources schedulable{};
    Resources domain_limit{};
    std::uint64_t policy_revision=0;
};

struct Snapshot final {
    std::size_t registered=0;
    std::size_t fresh_connections=0;
    std::size_t schedulable_domains=0;
    std::size_t outstanding_reservations=0;

    std::array<std::size_t,state_count> states{};

    Resources reserved{};

    // One representative idle device per free domain.
    // These are planning totals, not pooled device RAM.
    Resources schedulable{};
};

inline bool nonzero(const Id& id) noexcept {

    return std::any_of(
        id.begin(),id.end(),
        [](std::byte value) {
            return value!=std::byte{0};
        }
    );
}

inline bool fits(
    const Resources& need,
    const Resources& available
) noexcept {

    return
        need.memory_bytes<=available.memory_bytes &&
        need.cpu_threads<=available.cpu_threads;
}

inline bool positive(const Resources& value) noexcept {

    return
        value.memory_bytes>0 &&
        value.cpu_threads>0;
}

inline bool bounded(const Resources& value) noexcept {

    return
        value.memory_bytes<=maximum_memory &&
        value.cpu_threads<=maximum_threads;
}

inline Resources minimum(
    const Resources& a,
    const Resources& b
) noexcept {

    return {
        std::min(a.memory_bytes,b.memory_bytes),
        std::min(a.cpu_threads,b.cpu_threads)
    };
}

inline bool valid_offer(const Offer& offer) noexcept {

    return
        positive(offer.physical) &&
        bounded(offer.physical) &&
        fits(offer.available,offer.physical) &&
        fits(offer.consent,offer.physical);
}

class Registry final {

public:

    explicit Registry(
        std::span<const Enrollment> enrollments,
        Tick lease_seconds=maximum_lease_seconds,
        Persistence* persistence=nullptr
    ) : lease_seconds_(lease_seconds),
        persistence_(persistence) {

        if (
            enrollments.empty() ||
            enrollments.size()>maximum_devices ||
            lease_seconds_==0 ||
            lease_seconds_>maximum_lease_seconds
        ) {
            throw std::invalid_argument(
                "Invalid fleet registry configuration"
            );
        }

        for (const auto& enrollment:enrollments) {

            if (
                !nonzero(enrollment.device) ||
                !nonzero(enrollment.domain) ||
                !positive(enrollment.domain_limit) ||
                !bounded(enrollment.domain_limit)
            ) {
                throw std::invalid_argument(
                    "Invalid device enrollment"
                );
            }

            for (std::size_t i=0;i<count_;++i) {

                const auto& existing=records_[i].enrollment;

                if (existing.device==enrollment.device) {

                    throw std::invalid_argument(
                        "Duplicate device enrollment"
                    );
                }

                if (
                    existing.domain==enrollment.domain &&
                    existing.domain_limit!=
                        enrollment.domain_limit
                ) {
                    throw std::invalid_argument(
                        "Inconsistent shared domain limits"
                    );
                }
            }

            records_[count_++].enrollment=enrollment;
        }

        if (persistence_) {
            restore_ownership(
                persistence_->restore(enrollments)
            );
        }
    }

    // Zero denotes the explicitly nondurable registry.
    std::uint64_t controller_incarnation() const noexcept {
        return controller_incarnation_;
    }

    // Controller ownership checks must distinguish
    // separate stores even if incarnation values match.
    bool uses_persistence(
        const Persistence& owner
    ) const noexcept {
        return persistence_==&owner;
    }

    Registry(const Registry&)=delete;
    Registry& operator=(const Registry&)=delete;

    // The device identity must come from an already
    // authenticated, authorized transport connection.
    // It must not be copied from an untrusted message.
    std::optional<Connection> connect(
        const Id& authenticated_device,
        const Offer& offer,
        Tick now
    ) {

        const std::lock_guard lock(mutex_);

        advance(now);

        auto* record=find(authenticated_device);

        if (
            !record ||
            !valid_offer(offer) ||
            fresh(*record,now) ||
            record->reservation ||
            record->epoch==
                std::numeric_limits<std::uint64_t>::max() ||
            !can_renew(now)
        ) {
            return std::nullopt;
        }

        const Connection pending{
            record->enrollment.device,
            record->epoch+1
        };

        if (persistence_) {
            persistence_->connected(
                record->enrollment,pending
            );
        }

        ++record->epoch;

        record->connected=true;
        record->sequence=0;
        record->policy_revision=1;
        record->offer=offer;
        record->lease_until=now+lease_seconds_;

        return Connection{
            record->enrollment.device,
            record->epoch
        };
    }

    bool heartbeat(
        const Connection& connection,
        std::uint64_t sequence,
        const Offer& offer,
        Tick now
    ) {

        const std::lock_guard lock(mutex_);

        advance(now);

        auto* record=find(connection.device);

        if (
            !matches(record,connection) ||
            !fresh(*record,now) ||
            !valid_offer(offer) ||
            record->sequence==
                std::numeric_limits<std::uint64_t>::max() ||
            sequence!=record->sequence+1 ||
            !can_renew(now)
        ) {
            return false;
        }

        // Ordinary available-memory fluctuations do
        // not invalidate an otherwise compatible profile.
        // Changes to consent, physical capabilities or
        // local enable/drain policy do invalidate it.
        const bool changed=
            record->offer.physical!=offer.physical ||
            record->offer.consent!=offer.consent ||
            record->offer.enabled!=offer.enabled ||
            record->offer.draining!=offer.draining;

        if (changed) {

            if (
                record->policy_revision==
                    std::numeric_limits<std::uint64_t>::max()
            ) {
                return false;
            }

            ++record->policy_revision;
        }

        record->sequence=sequence;
        record->offer=offer;
        record->lease_until=now+lease_seconds_;

        return true;
    }

    bool disconnect(
        const Connection& connection,
        Tick now
    ) {

        const std::lock_guard lock(mutex_);

        advance(now);

        auto* record=find(connection.device);

        if (
            !matches(record,connection) ||
            !record->connected
        ) {
            return false;
        }

        record->connected=false;

        // A disconnected device is not necessarily stopped.
        // Keep outstanding resource reservations fenced.
        return true;
    }

    std::optional<Reservation> reserve(
        const Connection& connection,
        const Resources& need,
        Allocation allocation,
        Tick now
    ) {

        const std::lock_guard lock(mutex_);

        advance(now);

        auto* record=find(connection.device);

        if (
            !matches(record,connection) ||
            !positive(need) ||
            (
                allocation!=Allocation::active &&
                allocation!=Allocation::standby
            ) ||
            !fits(need,schedulable(*record,now)) ||
            next_serial_==
                std::numeric_limits<std::uint64_t>::max()
        ) {
            return std::nullopt;
        }

        const Reservation reservation{
            connection,next_serial_,need,allocation
        };

        if (persistence_) {
            persistence_->reserved(
                std::span<const Reservation>(&reservation,1)
            );
        }

        ++next_serial_;
        record->reservation=reservation;

        return reservation;
    }


    // Explicit atomic group allocation within ONE trusted
    // shared hardware domain. Ordinary reserve() remains
    // exclusive. A group never sums overlapping offers.
    //
    // CPU fields represent reserved logical thread slots,
    // not measured CPU throughput or CPU-equivalent quota.
    std::optional<std::vector<Reservation>> reserve_group(
        std::span<const Connection> connections,
        std::span<const Resources> needs,
        Tick now,
        std::span<const Allocation> roles={},
        std::span<const std::uint64_t> heartbeat_sequences={}
    ) {
        const std::lock_guard lock(mutex_);
        advance(now);

        const auto count=connections.size();

        if (
            count<2 ||
            count>maximum_devices ||
            (persistence_ && count>maximum_durable_group) ||
            needs.size()!=count ||
            (!roles.empty() && roles.size()!=count) ||
            (
                !heartbeat_sequences.empty() &&
                heartbeat_sequences.size()!=count
            ) ||
            next_serial_>
                std::numeric_limits<std::uint64_t>::max()-count
        ) {
            return std::nullopt;
        }

        std::array<Record*,maximum_devices> selected{};
        Resources total{};
        Resources shared{maximum_memory,maximum_threads};
        Id domain{};

        for (std::size_t i=0;i<count;++i) {
            if (
                !roles.empty() &&
                roles[i]!=Allocation::active &&
                roles[i]!=Allocation::standby
            ) {
                return std::nullopt;
            }

            auto* record=find(connections[i].device);

            if (
                !matches(record,connections[i]) ||
                (
                    !heartbeat_sequences.empty() &&
                    record->sequence!=heartbeat_sequences[i]
                ) ||
                !positive(needs[i]) ||
                !fits(needs[i],schedulable(*record,now))
            ) {
                return std::nullopt;
            }

            if (i==0) {
                domain=record->enrollment.domain;
            }

            if (record->enrollment.domain!=domain) {
                return std::nullopt;
            }

            for (std::size_t j=0;j<i;++j) {
                if (selected[j]==record) {
                    return std::nullopt;
                }
            }

            selected[i]=record;

            shared=minimum(
                shared,
                minimum(
                    record->offer.available,
                    record->enrollment.domain_limit
                )
            );

            add(total,needs[i]);
        }

        if (!fits(total,shared)) {
            return std::nullopt;
        }

        // Complete all potentially allocating operations
        // before mutating any registry reservation.
        std::vector<Reservation> result;
        result.reserve(count);

        for (std::size_t i=0;i<count;++i) {
            result.push_back({
                connections[i],
                next_serial_+i,
                needs[i],
                roles.empty() ? Allocation::active : roles[i]
            });
        }

        if (persistence_) {
            persistence_->reserved(
                std::span<const Reservation>(result)
            );
        }

        for (std::size_t i=0;i<count;++i) {
            selected[i]->reservation=result[i];
        }

        next_serial_+=count;

        return result;
    }


    // Promotion reuses an existing fully reserved allocation.
    // The trusted controller must separately verify compatible
    // resident model weights and live worker authorization.
    // A new reservation serial fences the old standby ticket.
    std::optional<Reservation> promote_standby(
        const Reservation& standby,
        Tick now
    ) {
        const std::lock_guard lock(mutex_);
        advance(now);

        auto* record=find(standby.owner.device);

        if (
            !matches(record,standby.owner) ||
            !record->reservation ||
            *record->reservation!=standby ||
            standby.allocation!=Allocation::standby ||
            state(*record,now)!=State::standby ||
            next_serial_==
                std::numeric_limits<std::uint64_t>::max()
        ) {
            return std::nullopt;
        }

        const Reservation active{
            standby.owner,
            next_serial_,
            standby.resources,
            Allocation::active
        };

        if (persistence_) {
            persistence_->promoted(standby,active);
        }

        ++next_serial_;
        record->reservation=active;

        return active;
    }


    // Reserve a geographically distributed group atomically.
    // Every selected device must belong to a distinct trusted
    // hardware capacity domain. This is separate from the
    // existing shared-domain private integration allocation.
    //
    // Heartbeat sequences fence a placement observation that
    // became obsolete between planning and admission.
    std::optional<std::vector<Reservation>> reserve_distinct(
        std::span<const Connection> connections,
        std::span<const std::uint64_t> heartbeat_sequences,
        std::span<const Resources> needs,
        std::span<const Allocation> roles,
        Tick now
    ) {

        const std::lock_guard lock(mutex_);

        advance(now);

        const auto count=connections.size();

        if (
            count<2 ||
            count>maximum_devices ||
            (persistence_ && count>maximum_durable_group) ||
            heartbeat_sequences.size()!=count ||
            needs.size()!=count ||
            roles.size()!=count ||
            next_serial_>
                std::numeric_limits<std::uint64_t>::max()-count
        ) {
            return std::nullopt;
        }

        std::array<Record*,maximum_devices> selected{};

        for (std::size_t i=0;i<count;++i) {

            auto* record=find(connections[i].device);

            if (
                !matches(record,connections[i]) ||
                record->sequence!=heartbeat_sequences[i] ||
                !positive(needs[i]) ||
                !fits(needs[i],schedulable(*record,now)) ||
                (
                    roles[i]!=Allocation::active &&
                    roles[i]!=Allocation::standby
                )
            ) {
                return std::nullopt;
            }

            for (std::size_t j=0;j<i;++j) {

                if (
                    selected[j]->enrollment.domain==
                    record->enrollment.domain
                ) {
                    return std::nullopt;
                }
            }

            selected[i]=record;
        }

        // All potentially allocating operations precede
        // changes to the authoritative reservation records.
        std::vector<Reservation> result;

        result.reserve(count);

        for (std::size_t i=0;i<count;++i) {

            result.push_back({
                connections[i],
                next_serial_+i,
                needs[i],
                roles[i]
            });
        }

        if (persistence_) {
            persistence_->reserved(
                std::span<const Reservation>(result)
            );
        }

        for (std::size_t i=0;i<count;++i) {
            selected[i]->reservation=result[i];
        }

        next_serial_+=count;

        return result;
    }

    // Only the trusted execution supervisor may call this
    // after proving the assignment has stopped and released
    // its allocated resources.
    bool confirm_stopped(
        const Reservation& reservation
    ) {

        const std::lock_guard lock(mutex_);

        require_healthy();

        auto* record=find(reservation.owner.device);

        if (
            !record ||
            !record->reservation ||
            *record->reservation!=reservation
        ) {
            return false;
        }

        if (persistence_) {
            persistence_->stopped(reservation);
        }

        record->reservation.reset();

        return true;
    }

    std::optional<DeviceView> device(
        const Id& id,
        Tick now
    ) {

        const std::lock_guard lock(mutex_);

        advance(now);

        auto* record=find(id);

        if (!record) return std::nullopt;

        return DeviceView{
            record->enrollment.device,
            record->enrollment.domain,
            state(*record,now),
            fresh(*record,now),
            record->epoch,
            record->sequence,
            record->lease_until,
            record->offer,
            record->reservation,
            schedulable(*record,now),
            record->enrollment.domain_limit,
            record->policy_revision
        };
    }

    Snapshot snapshot(Tick now) {

        const std::lock_guard lock(mutex_);

        advance(now);

        Snapshot result{};

        result.registered=count_;

        for (std::size_t i=0;i<count_;++i) {

            const auto& record=records_[i];

            ++result.states[
                static_cast<std::size_t>(state(record,now))
            ];

            if (fresh(record,now)) {
                ++result.fresh_connections;
            }

            if (record.reservation) {

                ++result.outstanding_reservations;

                add(
                    result.reserved,
                    record.reservation->resources
                );
            }

            const auto& domain=record.enrollment.domain;

            bool first=true;

            for (std::size_t j=0;j<i;++j) {

                if (records_[j].enrollment.domain==domain) {
                    first=false;
                    break;
                }
            }

            if (!first) continue;

            Resources representative{};

            // Select one feasible idle representative.
            // Never add overlapping reports from one domain.
            for (std::size_t j=0;j<count_;++j) {

                if (records_[j].enrollment.domain!=domain) {
                    continue;
                }

                const auto candidate=schedulable(
                    records_[j],now
                );

                if (
                    candidate.memory_bytes>
                        representative.memory_bytes ||
                    (
                        candidate.memory_bytes==
                            representative.memory_bytes &&
                        candidate.cpu_threads>
                            representative.cpu_threads
                    )
                ) {
                    representative=candidate;
                }
            }

            if (positive(representative)) {

                ++result.schedulable_domains;

                add(result.schedulable,representative);
            }
        }

        return result;
    }

private:

    struct Record final {
        Enrollment enrollment{};
        Offer offer{};
        std::uint64_t epoch=0;
        std::uint64_t sequence=0;
        std::uint64_t policy_revision=0;
        Tick lease_until=0;
        bool connected=false;

        std::optional<Reservation> reservation;
    };

    static void add(
        Resources& total,
        const Resources& value
    ) noexcept {

        // The maximum device count and per-device bounds
        // guarantee that these sums fit in uint64_t.
        total.memory_bytes+=value.memory_bytes;
        total.cpu_threads+=value.cpu_threads;
    }

    void require_healthy() const {

        if (persistence_ && !persistence_->healthy()) {
            throw std::runtime_error(
                "Durable fleet ownership requires recovery"
            );
        }
    }

    void restore_ownership(const DurableSnapshot& recovered) {

        require_healthy();

        if (
            recovered.count>count_ ||
            recovered.next_serial==0 ||
            recovered.controller_incarnation==0
        ) {
            throw std::invalid_argument(
                "Invalid recovered fleet ownership"
            );
        }

        for (std::size_t i=0;i<recovered.count;++i) {

            const auto& entry=recovered.entries[i];

            auto* record=find(entry.enrollment.device);

            if (
                !record ||
                record->enrollment!=entry.enrollment ||
                record->epoch!=0 ||
                entry.epoch==0 ||
                entry.connected_incarnation==0
            ) {
                throw std::invalid_argument(
                    "Durable enrollment identity mismatch"
                );
            }

            if (entry.reservation) {

                const auto& ticket=*entry.reservation;

                if (
                    ticket.owner.device!=entry.enrollment.device ||
                    ticket.owner.epoch!=entry.epoch ||
                    ticket.serial==0 ||
                    ticket.serial>=recovered.next_serial ||
                    !positive(ticket.resources) ||
                    !fits(ticket.resources,entry.enrollment.domain_limit) ||
                    (
                        ticket.allocation!=Allocation::active &&
                        ticket.allocation!=Allocation::standby
                    )
                ) {
                    throw std::invalid_argument(
                        "Invalid recovered reservation"
                    );
                }
            }

            record->epoch=entry.epoch;
            record->reservation=entry.reservation;

            // Do not restore offers, connections, heartbeat
            // sequences, policy revisions or lease deadlines.
        }

        next_serial_=recovered.next_serial;
        controller_incarnation_=
            recovered.controller_incarnation;
    }

    void advance(Tick now) {

        require_healthy();

        if (now<last_tick_) {
            throw std::invalid_argument(
                "Controller monotonic clock moved backwards"
            );
        }

        last_tick_=now;
    }

    bool can_renew(Tick now) const noexcept {

        return now<=
            std::numeric_limits<Tick>::max()-lease_seconds_;
    }

    Record* find(const Id& id) noexcept {

        for (std::size_t i=0;i<count_;++i) {

            if (records_[i].enrollment.device==id) {
                return &records_[i];
            }
        }

        return nullptr;
    }

    static bool matches(
        const Record* record,
        const Connection& connection
    ) noexcept {

        return
            record &&
            connection.epoch!=0 &&
            record->epoch==connection.epoch;
    }

    static bool fresh(
        const Record& record,
        Tick now
    ) noexcept {

        return
            record.connected &&
            now<record.lease_until;
    }

    Resources capacity(
        const Record& record
    ) const noexcept {

        return minimum(
            minimum(
                record.offer.available,
                record.offer.consent
            ),
            record.enrollment.domain_limit
        );
    }

    bool domain_busy(const Id& domain) const noexcept {

        for (std::size_t i=0;i<count_;++i) {

            if (
                records_[i].enrollment.domain==domain &&
                records_[i].reservation
            ) {
                return true;
            }
        }

        return false;
    }

    State state(
        const Record& record,
        Tick now
    ) const noexcept {

        if (record.epoch==0) return State::registered;

        if (!record.connected) return State::offline;

        if (!fresh(record,now)) return State::stale;

        if (!record.offer.enabled) return State::paused;

        if (
            record.offer.draining ||
            (
                record.reservation &&
                !fits(
                    record.reservation->resources,
                    record.offer.consent
                )
            )
        ) {
            return State::draining;
        }

        if (record.reservation) {

            return
                record.reservation->allocation==
                    Allocation::active
                ? State::active
                : State::standby;
        }

        if (!positive(capacity(record))) {
            return State::ineligible;
        }

        return State::idle;
    }

    Resources schedulable(
        const Record& record,
        Tick now
    ) const noexcept {

        if (
            state(record,now)!=State::idle ||
            domain_busy(record.enrollment.domain)
        ) {
            return {};
        }

        return capacity(record);
    }

    const Tick lease_seconds_;
    Persistence* persistence_;
    std::uint64_t controller_incarnation_=0;

    std::mutex mutex_;

    std::array<Record,maximum_devices> records_{};

    std::size_t count_=0;
    Tick last_tick_=0;

    std::uint64_t next_serial_=1;
};

} // namespace brainkoala::distributed::fleet
