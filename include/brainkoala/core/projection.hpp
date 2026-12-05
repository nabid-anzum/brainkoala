#pragma once

namespace brainkoala::core {

enum class ProjectionMode {
    scalar,
    blocked,
    parallel
};

[[nodiscard]]
ProjectionMode current_projection_mode() noexcept;

// Applies only to the calling thread. The scope must
// be destroyed on the thread on which it was created.
//
// The default remains scalar. Parallel execution can
// use one auxiliary thread, subject to availability.

class ScopedProjectionMode final {
public:
    explicit ScopedProjectionMode(ProjectionMode mode);

    ~ScopedProjectionMode() noexcept;

    ScopedProjectionMode(const ScopedProjectionMode&) = delete;

    ScopedProjectionMode& operator=(
        const ScopedProjectionMode&
    ) = delete;

private:
    ProjectionMode previous_;
};

} // namespace brainkoala::core
