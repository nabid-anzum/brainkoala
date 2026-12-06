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
