# Portable CPU projection modes

The original scalar implementation remains the default.

ScopedProjectionMode selects the scalar, blocked or
parallel mode for the calling thread. The scope must
be created and destroyed on that same thread.

Blocked execution reuses weight values across four
input rows and input values across four output rows.

Every dot product retains double-precision accumulation
and the original summation order. Existing finite-input,
shape, output-range and memory checks are preserved.

Parallel execution divides independent output columns
between the caller and one optional auxiliary thread.

A process-wide slot limits auxiliary projection threads
to one. If the slot is occupied or thread creation
fails with a system error, blocked serial execution
is used instead.

This does not limit the number of external caller
threads. Global inference concurrency, local resource
consent and scheduler admission remain separate work.

The scalar path is used when the floating-point
rounding mode is not the supported default.

No mandatory accelerator or external compute library
is introduced.

Thread stacks and standard-library thread bookkeeping
are not included in the tensor payload memory budget.
Production resource management must also account for
these allocations and actual resident memory.

No platform-specific SIMD performance claim is made.
Measured performance and correctness are evaluated
with the same pretrained-model benchmark workloads.
