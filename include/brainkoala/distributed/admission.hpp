#pragma once

#include "brainkoala/protocol/frame.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>
#include <optional>
#include <stdexcept>

namespace brainkoala::distributed::admission {

using Id=protocol::Identifier;

inline constexpr std::size_t maximum_entries=64;

struct Resources final {
    std::uint64_t memory_bytes=0;
    std::uint64_t worker_slots=0;
    std::uint64_t cpu_threads=0;

    bool operator==(const Resources&) const=default;
};

struct Limits final {
    std::size_t active=0;
    std::size_t queued=0;
    std::size_t account_active=0;
    std::size_t account_queued=0;
    Resources capacity{};
};

struct Request final {
    Id account{};
    Id request{};
    Id session{};
    Resources resources{};
};

struct Ticket final {
    Id request{};
    std::uint64_t ordinal=0;

    bool operator==(const Ticket&) const=default;
};

enum class Submission {
    queued,
    invalid,
    duplicate_request,
    session_busy,
    impossible_capacity,
    queue_full,
    account_queue_full,
    ticket_exhausted
};

struct SubmitResult final {
    Submission status=Submission::invalid;
    Ticket ticket{};
};

enum class State {
    queued,
    active,
    cancelling
};

enum class Cancellation {
    not_found,
    removed_queued,
    stop_requested,
    already_requested
};

struct Dispatch final {
    Request request;
    Ticket ticket;
};

struct Snapshot final {
    std::size_t active=0;
    std::size_t queued=0;
    std::size_t cancelling=0;
    Resources reserved{};
};

inline bool nonzero(const Id& id) noexcept {
    return std::any_of(
        id.begin(),id.end(),
        [](std::byte b) {
            return b!=std::byte{0};
        }
    );
}

inline bool positive(const Resources& value) noexcept {
    return
        value.memory_bytes>0 &&
        value.worker_slots>0 &&
        value.cpu_threads>0;
}

inline bool fits(
    const Resources& need,
    const Resources& available
) noexcept {
    return
        need.memory_bytes<=available.memory_bytes &&
        need.worker_slots<=available.worker_slots &&
        need.cpu_threads<=available.cpu_threads;
}

class Controller final {

public:

    explicit Controller(Limits limits)
        : limits_(limits) {

        if (
            limits_.active==0 ||
            limits_.queued==0 ||
            limits_.active>maximum_entries ||
            limits_.queued>maximum_entries ||
            limits_.active+limits_.queued>maximum_entries ||
            limits_.account_active==0 ||
            limits_.account_active>limits_.active ||
            limits_.account_queued==0 ||
            limits_.account_queued>limits_.queued ||
            !positive(limits_.capacity)
        ) {
            throw std::invalid_argument(
                "Invalid admission limits"
            );
        }
    }

    Controller(const Controller&)=delete;
    Controller& operator=(const Controller&)=delete;

    SubmitResult submit(const Request& request) {

        const std::lock_guard lock(mutex_);

        if (
            !nonzero(request.account) ||
            !nonzero(request.request) ||
            !nonzero(request.session) ||
            !positive(request.resources)
        ) {
            return {Submission::invalid,{}};
        }

        if (!fits(request.resources,limits_.capacity)) {
            return {Submission::impossible_capacity,{}};
        }

        for (const auto& entry:entries_) {

            if (
                entry &&
                entry->request.request==request.request
            ) {
                return {Submission::duplicate_request,{}};
            }
        }

        for (const auto& entry:entries_) {

            if (
                entry &&
                entry->request.session==request.session
            ) {
                return {Submission::session_busy,{}};
            }
        }

        const auto current=snapshot_locked();

        if (current.queued>=limits_.queued) {
            return {Submission::queue_full,{}};
        }

        std::size_t account_queued=0;

        for (const auto& entry:entries_) {

            if (
                entry &&
                entry->state==State::queued &&
                entry->request.account==request.account
            ) {
                ++account_queued;
            }
        }

        if (account_queued>=limits_.account_queued) {
            return {Submission::account_queue_full,{}};
        }

        if (
            next_ordinal_==
                std::numeric_limits<std::uint64_t>::max()
        ) {
            return {Submission::ticket_exhausted,{}};
        }

        for (auto& entry:entries_) {

            if (!entry) {

                const Ticket ticket{
                    request.request,next_ordinal_
                };

                entry.emplace(Entry{
                    request,ticket,State::queued
                });

                ++next_ordinal_;

                return {Submission::queued,ticket};
            }
        }

        throw std::logic_error(
            "Admission slot invariant violated"
        );
    }

    std::optional<Dispatch> admit_next() {

        const std::lock_guard lock(mutex_);

        const auto current=snapshot_locked();

        if (current.active>=limits_.active) {
            return std::nullopt;
        }

        Entry* head=nullptr;

        for (auto& entry:entries_) {

            if (
                entry &&
                entry->state==State::queued &&
                (
                    !head ||
                    entry->ticket.ordinal<head->ticket.ordinal
                )
            ) {
                head=&*entry;
            }
        }

        if (!head) return std::nullopt;

        std::size_t account_active=0;

        for (const auto& entry:entries_) {

            if (
                entry &&
                entry->state!=State::queued &&
                entry->request.account==head->request.account
            ) {
                ++account_active;
            }
        }

        if (account_active>=limits_.account_active) {
            return std::nullopt;
        }

        const Resources available{
            limits_.capacity.memory_bytes-reserved_.memory_bytes,
            limits_.capacity.worker_slots-reserved_.worker_slots,
            limits_.capacity.cpu_threads-reserved_.cpu_threads
        };

        // Strict FIFO: later requests cannot jump over
        // a temporarily blocked head-of-queue request.

        if (!fits(head->request.resources,available)) {
            return std::nullopt;
        }

        const auto& need=head->request.resources;

        reserved_.memory_bytes+=need.memory_bytes;
        reserved_.worker_slots+=need.worker_slots;
        reserved_.cpu_threads+=need.cpu_threads;

        head->state=State::active;

        return Dispatch{head->request,head->ticket};
    }

    Cancellation cancel(const Ticket& ticket) {

        const std::lock_guard lock(mutex_);

        auto* slot=find_locked(ticket);

        if (!slot) return Cancellation::not_found;

        auto& entry=slot->value();

        if (entry.state==State::queued) {

            slot->reset();

            return Cancellation::removed_queued;
        }

        if (entry.state==State::cancelling) {
            return Cancellation::already_requested;
        }

        // Cancellation is only a request to stop.
        // Do not release capacity until execution exits.

        entry.state=State::cancelling;

        return Cancellation::stop_requested;
    }

    bool finish(const Ticket& ticket) {

        const std::lock_guard lock(mutex_);

        auto* slot=find_locked(ticket);

        if (
            !slot ||
            slot->value().state==State::queued
        ) {
            return false;
        }

        const auto& need=slot->value().request.resources;

        reserved_.memory_bytes-=need.memory_bytes;
        reserved_.worker_slots-=need.worker_slots;
        reserved_.cpu_threads-=need.cpu_threads;

        slot->reset();

        return true;
    }

    std::optional<State> state(const Ticket& ticket) const {

        const std::lock_guard lock(mutex_);

        for (const auto& entry:entries_) {
            if (entry && entry->ticket==ticket) {
                return entry->state;
            }
        }

        return std::nullopt;
    }

    Snapshot snapshot() const {

        const std::lock_guard lock(mutex_);

        return snapshot_locked();
    }

private:

    struct Entry final {
        Request request;
        Ticket ticket;
        State state;
    };

    std::optional<Entry>* find_locked(
        const Ticket& ticket
    ) {

        for (auto& entry:entries_) {

            if (entry && entry->ticket==ticket) {
                return &entry;
            }
        }

        return nullptr;
    }

    Snapshot snapshot_locked() const {

        Snapshot result{};
        result.reserved=reserved_;

        for (const auto& entry:entries_) {

            if (!entry) continue;

            if (entry->state==State::queued) {
                ++result.queued;
            } else {

                ++result.active;

                if (entry->state==State::cancelling) {
                    ++result.cancelling;
                }
            }
        }

        return result;
    }

    const Limits limits_;
    mutable std::mutex mutex_;

    std::array<
        std::optional<Entry>,maximum_entries
    > entries_{};

    Resources reserved_{};

    std::uint64_t next_ordinal_=1;
};

} // namespace brainkoala::distributed::admission
