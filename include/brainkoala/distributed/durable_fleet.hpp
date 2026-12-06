#pragma once

#include "brainkoala/distributed/execution_store.hpp"

#include <algorithm>
#include <span>
#include <stdexcept>

namespace brainkoala::distributed::durable_fleet {

namespace fl=fleet;
namespace ej=execution_journal;
namespace es=execution_store;

// Single-owner serialized controller interface.
// Direct fleet journal writes outside this adapter are
// unsupported. The store must outlive the adapter and
// the adapter must outlive its registry.
class JournalPersistence final : public fl::Persistence {

public:

    explicit JournalPersistence(es::Store& store)
        : store_(store) {}

    JournalPersistence(const JournalPersistence&)=delete;

    JournalPersistence& operator=(
        const JournalPersistence&
    )=delete;

    fl::DurableSnapshot restore(
        std::span<const fl::Enrollment> roster
    ) override {

        if (claimed_) {
            throw std::logic_error(
                "Durable fleet adapter already claimed"
            );
        }

        const auto result=
            store_.snapshot().fleet_snapshot();

        // A failed trusted-roster check must not consume
        // the store's exclusive fleet claim.
        for (std::size_t i=0;i<result.count;++i) {

            const auto& enrollment=
                result.entries[i].enrollment;

            if (
                std::find(
                    roster.begin(),
                    roster.end(),
                    enrollment
                )==roster.end()
            ) {
                throw std::invalid_argument(
                    "Durable enrollment identity mismatch"
                );
            }
        }

        // Separate adapter objects cannot bypass ownership.
        store_.claim_fleet();

        claimed_=true;

        return result;
    }

    bool healthy() const noexcept override {

        return claimed_ && !store_.poisoned();
    }

    void connected(
        const fl::Enrollment& enrollment,
        const fl::Connection& connection
    ) override {

        if (enrollment.device!=connection.device) {
            throw std::invalid_argument(
                "Durable connection identity mismatch"
            );
        }

        append(
            ej::FleetConnected{
                enrollment,
                connection.epoch
            }
        );
    }

    void reserved(
        std::span<const fl::Reservation> reservations
    ) override {

        if (
            reservations.empty() ||
            reservations.size()>fl::maximum_durable_group
        ) {
            throw std::invalid_argument(
                "Invalid durable reservation count"
            );
        }

        ej::FleetReserved group{};

        group.count=static_cast<std::uint32_t>(
            reservations.size()
        );

        std::copy(
            reservations.begin(),
            reservations.end(),
            group.reservations.begin()
        );

        append(group);
    }

    void promoted(
        const fl::Reservation& previous,
        const fl::Reservation& replacement
    ) override {

        append(
            ej::FleetPromoted{previous,replacement}
        );
    }

    void stopped(
        const fl::Reservation& reservation
    ) override {

        append(ej::FleetStopped{reservation});
    }

    ej::State authorization_snapshot(
        const fl::Registry& registry
    ) const {

        if (
            !healthy() ||
            !registry.uses_persistence(*this)
        ) {
            throw std::invalid_argument(
                "Authorization registry ownership mismatch"
            );
        }

        return store_.snapshot();
    }

    void bind_execution(
        const ej::Identity& identity,
        const fl::Reservation& reservation,
        std::uint32_t stage
    ) {

        if (!healthy()) {
            throw std::logic_error(
                "Durable fleet adapter unavailable"
            );
        }

        const auto state=store_.snapshot();

        store_.append({
            state.sequence()+1,
            state.incarnation(),
            identity,
            ej::BindReservation{reservation,stage}
        });
    }

private:

    void append(const ej::Payload& payload) {

        if (!healthy()) {
            throw std::logic_error(
                "Durable fleet adapter unavailable"
            );
        }

        const auto state=store_.snapshot();

        store_.append({
            state.sequence()+1,
            state.incarnation(),
            {},
            payload
        });
    }

    es::Store& store_;
    bool claimed_=false;
};

} // namespace brainkoala::distributed::durable_fleet
