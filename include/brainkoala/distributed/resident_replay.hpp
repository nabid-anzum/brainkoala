#pragma once

#include "brainkoala/distributed/resident_wire.hpp"

#include <memory>
#include <vector>

namespace brainkoala::distributed::resident_replay {

namespace rw=resident_wire;
namespace bp=protocol;
namespace bc=core;

inline bool same_session(
    const bp::Binding& a,
    const bp::Binding& b
) noexcept {

    return
        a.request==b.request &&
        a.session==b.session &&
        a.model==b.model;
}

// Re-encode a retained input for a replacement connection.
// Old transport sequence/epoch are not reused.
inline std::unique_ptr<bp::Frame> rebind_input(
    const bp::Frame& input,
    const bp::Binding& target,
    const bc::MemoryBudget& budget
) {

    rw::check(
        same_session(input.header().binding,target),
        "Cross-session replay input rejected"
    );

    const auto layout=input.layout();

    rw::check(
        layout.rows>0 &&
        layout.rows<=8 &&
        layout.position<=128-layout.rows,
        "Replay input outside resident context"
    );

    if (input.header().kind==bp::Kind::tokens) {

        std::array<std::uint32_t,8> ids{};

        auto span=std::span(ids).first(layout.rows);

        input.copy_tokens(span);

        return bp::Frame::make_tokens(
            target,layout.position,span,rw::limits,budget
        );
    }

    rw::check(
        input.header().kind==bp::Kind::activation,
        "Invalid replay input kind"
    );

    const auto hidden=input.decode_tensor(budget);

    return bp::Frame::make_tensor(
        bp::Kind::activation,
        target,layout.position,hidden,rw::limits,budget
    );
}

// A journal owns bounded input frames. Their allocations
// are charged to the controller's existing memory budget.
// The caller supplies SHA-256 of canonical output payloads.
class History final {

public:

    struct Entry final {
        std::unique_ptr<bp::Frame> input;
        bp::ModelDigest output_digest;
    };

    History(bp::Binding identity,std::size_t stage)
        : identity_(identity),stage_(stage) {

        rw::check(
            stage_<3 &&
            rw::nonzero(identity_.request) &&
            rw::nonzero(identity_.session) &&
            rw::nonzero(identity_.model),
            "Invalid resident history identity"
        );

        entries_.reserve(128);
    }

    History(const History&)=delete;
    History& operator=(const History&)=delete;

    std::size_t size() const noexcept {
        return entries_.size();
    }

    std::uint32_t position() const noexcept {
        return position_;
    }

    const Entry& at(std::size_t index) const {
        return entries_.at(index);
    }

    void validate(
        const bp::Frame& input,
        const bp::ModelDigest& digest
    ) const {

        const auto layout=input.layout();

        rw::check(
            same_session(input.header().binding,identity_) &&
            input.header().kind==
                (stage_==0
                    ? bp::Kind::tokens
                    : bp::Kind::activation) &&
            layout.position==position_ &&
            layout.rows>0 &&
            layout.rows<=8 &&
            layout.rows<=128-position_ &&
            entries_.size()<128 &&
            rw::nonzero(digest),
            "Invalid or duplicate resident history entry"
        );
    }

    void append(
        std::unique_ptr<bp::Frame> input,
        const bp::ModelDigest& digest
    ) {

        rw::check(bool(input),"Missing history input");

        validate(*input,digest);

        const auto rows=input->layout().rows;

        entries_.push_back({
            std::move(input),digest
        });

        position_+=rows;
    }

    void verify(
        std::size_t index,
        const bp::ModelDigest& observed
    ) const {

        if (at(index).output_digest!=observed) {

            throw std::runtime_error(
                "Resident replay output digest mismatch"
            );
        }
    }

    void clear() noexcept {

        entries_.clear();
        position_=0;
    }

private:

    const bp::Binding identity_;
    const std::size_t stage_;

    std::vector<Entry> entries_;

    std::uint32_t position_=0;
};

} // namespace brainkoala::distributed::resident_replay
