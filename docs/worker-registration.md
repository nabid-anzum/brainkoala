# Private worker registration and resource policy

The initial control plane exchanges fixed 128-byte,
versioned, canonical binary records over an authenticated
TLS connection before ordinary inference frames.

The registered worker launch is:

    bk_partition_worker REGISTER IDENTITY_INDEX PORT POLICY_FILE

The policy file is local trusted configuration:

    ENABLED MEMORY_MIB CPU_THREADS CONTEXT MODEL_DIGEST

The initial supported policy is deliberately limited to
512 MiB of tensor/frame payload, one scalar execution
thread and 128 context positions.

The local model digest is an allowlist entry for the
already verified pinned model. The private launcher
verifies the model file hashes before execution.

Workers inspect host-reported physical and available
memory, cgroup-v2 memory headroom and CPU affinity.
CPU affinity is not a measurement of CPU quota or
performance. Physical memory is not contributed memory.

The offer distinguishes physical capacity, availability,
local consent and eligible payload capacity. No GPU,
storage or bandwidth capacity is inferred.

The controller receives offers from three authenticated
private identities and selects a feasible permutation.
For the pinned model, the initial reservations are
320 MiB, 192 MiB and 320 MiB.

A lower-memory worker may receive the middle partition
even when it registered first. The assigned stage is
independent of the certificate identity index.

The worker reinspects resource availability and validates
the received assignment against its own local policy
and allowed model before allocating model weights.

The controller cannot override the policy by sending a
larger authenticated grant.

Assignments have bounded local leases checked by
WorkerState. STEP 020F adds renewable leases and
operation-boundary consent checks; see
[worker lifecycle](worker-lifecycle.md).

Registration is private, static in identity enrollment,
and limited to a single three-worker request. Selection
is dynamic only among the three registered identities.

The same VPS/container hosts all acceptance workers.
Their host and cgroup capacities must not be summed
as though they were distinct physical machines.

Payload accounting is not complete RSS enforcement.
The acceptance container has its existing 4 GiB memory
and two-CPU limits. Separate per-device OS enforcement,
live withdrawal, thermal/battery controls, capability
refresh and production signed manifests remain pending.

The original legacy launch profiles are preserved for
regression testing only; they are not public enrollment
interfaces.
