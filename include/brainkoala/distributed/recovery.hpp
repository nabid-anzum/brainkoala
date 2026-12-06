#pragma once

#include "brainkoala/distributed/registration.hpp"

#include <limits>
#include <memory>
#include <span>

namespace brainkoala::distributed::recovery {

namespace reg=registration;

inline Binding next_epoch(Binding binding) {

    require(
        binding.epoch>0 &&
        binding.sequence==0 &&
        binding.epoch<
            std::numeric_limits<std::uint64_t>::max(),
        "Replacement epoch exhausted or invalid"
    );

    ++binding.epoch;
    return binding;
}

inline bool compatible(
    const reg::Offer& offer,
    std::size_t stage
) {
    require(stage<3,"Invalid replacement stage");

    return
        reg::eligible_memory(offer)>=reg::stage_memory[stage] &&
        offer.consent_context>=reg::max_context &&
        offer.consent_threads>=1;
}

inline bool same_request(
    const Binding& a,
    const Binding& b
) noexcept {
    return
        a.request==b.request &&
        a.session==b.session &&
        a.model==b.model;
}

inline std::unique_ptr<Frame> rebind(
    const Frame& source,
    const Binding& target,
    const Limits& limits,
    const core::MemoryBudget& budget
) {
    require(
        same_request(source.header().binding,target) &&
        source.header().binding.sequence==target.sequence &&
        target.epoch>0,
        "Recovery frame identity mismatch"
    );

    const auto layout=source.layout();

    if (source.header().kind==Kind::tokens) {

        std::array<std::uint32_t,256> ids{};

        require(
            layout.rows>0 && layout.rows<=ids.size(),
            "Invalid recovery token count"
        );

        auto selected=std::span(ids).first(layout.rows);

        source.copy_tokens(selected);

        return Frame::make_tokens(
            target,layout.position,selected,limits,budget
        );
    }

    require(
        source.header().kind==Kind::activation,
        "Invalid recovery input kind"
    );

    auto tensor=source.decode_tensor(budget);

    return Frame::make_tensor(
        Kind::activation,target,layout.position,
        tensor,limits,budget
    );
}

// These records apply only to an authenticated,
// unassigned spare connection.

inline reg::Record release_spare() {
    return reg::detail::start(5);
}

inline reg::Record spare_released() {
    return reg::detail::start(6);
}

} // namespace brainkoala::distributed::recovery
