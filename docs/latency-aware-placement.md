# Latency-aware placement foundation

The controller selects three primary model partitions
and one prepared standby for a specified partition.

Placement profiles must originate from a trusted
measurement path and identify an authenticated device,
connection epoch, model binding and observation time.

Bounded application probes summarize successful
round-trip timings, p95-minus-median latency spread,
minimum observed upload/download effective goodput
and failed application-probe proportion.

These are not raw network packet-loss measurements.

A candidate must have a fresh idle fleet connection,
sufficient consented resources, compatible model-stage
performance observations and acceptable network metrics.

The initial ranking estimates serialized relay service
time using compute time, RTT, latency spread and
directional payload transmission durations.

This is a deterministic conservative ranking heuristic,
not an end-to-end percentile or throughput guarantee.

Plans exceeding either primary or replacement
steady-state service limits are rejected.

The planner compares all feasible primary triples
within a maximum 64-device roster. Standby candidates
are ordered by compatible partition service cost.

Ties are resolved deterministically by device identity.

Four distinct trusted hardware capacity domains are
required. Multiple processes reporting overlapping
physical capacity cannot occupy independent roles.

The existing same-domain private integration reservation
method remains available and unchanged.

Admission atomically revalidates all selected connection
epochs, heartbeat sequences, capacity, consent and
hardware-domain exclusivity. An obsolete or infeasible
plan cannot leave partial reservations.

The first version uses one prepared compatible spare
for one specified partition. It does not claim that
every primary is simultaneously protected.

Replacement steady-state service estimates exclude
historical replay and model preparation delay.

Current tests use deterministic telemetry fixtures.
Authenticated live network measurement, actual
partition profiling and resident-pipeline placement
integration are the next acceptance gate.

Direct worker-to-worker paths require path-specific
metrics. Current scoring assumes controller relay.

This component does not establish worker trust or
validate remotely claimed computation. Measurement
authentication, durable profile storage, dishonest
worker detection and production scheduling remain
separate engineering requirements.

## Authenticated private link measurements

BKQ1 defines a fixed-size measurement command on an
existing authenticated resident fleet connection.

Every command is pinned to the enrolled device,
connection epoch, model binding and exact next sequence.
The command sequence determines its permitted phase.

Each observation includes a small application-level
round trip, a verified 64 KiB controller-to-worker
transfer and a verified 64 KiB worker-to-controller
transfer.

The placement component's upload and download fields
are interpreted from the controller's perspective.

All timings use the controller's monotonic clock.
The directional durations include request, processing,
payload validation and acknowledgement overhead.
They are conservative application goodput observations,
not isolated link bandwidth or raw packet-loss estimates.

Payload lengths are fixed. Buffers are bounded to 4 KiB
blocks. Each connection permits at most 64 observations.
Commands cannot renew the current fleet lease.

Only unloaded resident workers accept probes. They
recheck local resource consent before processing and
before acknowledgement.

Partition service measurements cover actual request
transmission, neural execution, output reception and
successful acknowledgement. They are end-to-end service
durations, not isolated neural compute timings.

The private acceptance measures five observations per
connection and tests live replay and consent rejection.

All test workers share one physical VPS resource domain.
The tests deliberately retain that shared-domain identity.
No independent physical devices or geographic network
performance are claimed.

The production planner is not yet selecting the live
resident pipeline. Separate compute calibration,
profile lifetime management, measurement scheduling,
production protocol negotiation, multi-domain placement
and physical-device acceptance remain pending.

## Interactive fleet socket policy and local timing

Private fleet TCP connections enable TCP_NODELAY on
both connected endpoints, with socket-option readback.
This is a per-socket policy, not a host sysctl change.

The motivation is a recurring approximately 40 ms
application-level loopback measurement. Matched
before-and-after tests determine whether removing
Nagle buffering improves the observed behavior.

Resident workers measure local forward wall time
after the input frame has been received and before
output construction and transmission.

This duration includes local token copying or tensor
decoding, neural computation and local scheduling.
It is not a GPU kernel timing or proof of honest work.

Controller-observed service durations remain separate.
The private trusted test supervisor can correlate
local observations with acknowledged remote operations.

Worker-local timing is currently logged locally, not
exported in a new authenticated reply field. It must
not be used as authoritative contribution accounting
or trusted remote calibration on untrusted devices.

Pre-admission calibration, live scheduler integration
and physical-network acceptance remain future steps.

## Bounded pre-admission partition calibration

BKC1 defines a separate canonical calibration protocol
on an existing authenticated private fleet connection.

Each round binds the device, connection epoch, model,
partition, reservation serial and exact next sequence.

A round consists of load, open, four single-row forward
operations, close and unload. The first row is a warmup.
At most one round per partition and three rounds per
connection epoch are permitted.

The controller reserves actual consented capacity before
calibration. The worker uses a temporary resident executor.
It checks existing local authorization, capacity and lease
restrictions. Calibration cannot renew the fleet lease.

Normal inference cannot interleave with a calibration
round. Calibration cannot begin after ordinary resident
execution has started. The ordinary resident executor
retains its independent model load and session lifecycle.

Calibration uses actual pinned pretrained model partitions
and a fixed non-user token sequence. Downstream partitions
receive real preceding partition activations.

The controller measures the complete acknowledged service
duration, including transport and response validation.

Worker-local forward timing is authenticated telemetry,
not independently verified computation or proof of work.
It is retained separately from controller observations.

Do not add another complete network-service estimate to
the already measured end-to-end calibration service time.
Integration of the two measurement bases requires explicit
cost-model semantics and profile freshness rules.

All three measured rows contribute to a conservative
maximum service duration. This tiny bounded sample is a
calibration estimate, not a production latency percentile
or a representative long-context benchmark.

Alternative workers are checked against identical
partition inputs and output payload digests.

The trusted private supervisor checks failed-child
termination before releasing a fenced reservation.
Successful temporary unloads report zero allocations.

This is not yet a production remote cleanup proof,
dishonest-worker detection mechanism or credit receipt.

The existing test workload continues into normal resident
execution on the same connection epochs after calibration.

Live planner-controlled placement, persistent profile
management, geographically distributed execution and
physical-device acceptance remain separate pending gates.

## Measured profile admission

The controller retains live authenticated link observations
and per-partition acknowledged calibration observations.

The measured planner requires compatible model identity,
connection epoch, resource and frame requirements, independent
observation freshness and matching consent-policy revision.

Changes to physical capability, consent, enable or drain
policy invalidate previous measurements. Restoring a policy
does not revive an obsolete profile.

Admission additionally fences the exact heartbeat sequence
observed by the plan. A changed heartbeat requires replanning.

The measured stage estimate is the maximum of the acknowledged
service maximum and the current application-network estimate.

This avoids adding another complete network-service cost
to a calibration observation that already includes transport.
It is a ranking heuristic, not a guaranteed latency bound.

Strict distinct-domain placement remains the default.
Shared-domain placement is explicitly selected only by the
private integration supervisor.

Three-primary execution is an explicit reduced-redundancy
policy. It cannot satisfy a protected request and makes no
prepared replacement guarantee.

The private controller assigns actual loaded partitions
from admitted measured roles, including alternative workers.
Prepared replacement follows the assigned logical role,
not a predetermined physical worker identity.

Profiles are volatile and scoped to authenticated epochs.
Durable restart fencing, secure persistent profile storage,
dishonest-worker detection, geographic measurements and
physical-device acceptance remain separate engineering gates.
