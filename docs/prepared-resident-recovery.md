# Prepared resident standby recovery

An explicitly reserved standby worker loads a compatible
immutable model partition before primary execution begins.

Active and standby allocations consume the same bounded
shared-domain resource pool. Promotion reuses the already
reserved capacity and produces a new reservation serial.

The controller must independently verify model compatibility,
authenticated connection identity, current consent and
the readiness of the resident replacement.

Per-session, per-stage replay journals retain bounded input
frames and SHA-256 digests of canonical output payloads.

Committed positions are advanced only after the complete
pipeline has returned successfully.

When a primary disconnects at a committed boundary, the
private supervisor verifies termination, retains the old
reservation until confirmed cleanup, and promotes the
prepared replacement.

Each affected session is reopened on the replacement.
Only the failed partition's inputs are replayed. Historical
output digests must match exactly. Healthy partition caches
are neither reset nor replayed.

Replay does not publish additional logical results.

This test supports one prepared replacement for one known
partition and at most two active sessions per worker.
It includes separate failure scenarios for all three
partition positions, but not simultaneous failures.

The controller remains a serialized private test driver.
Journals are volatile and bounded by the existing context
and payload budget. It does not yet recover mid-operation
partial pipeline progress or survive controller restart.

A fourth worker identity is accepted only in the private
resident-worker build. It is not public enrollment.

The tested worker processes share one VPS container.
Physical-device isolation, geographic latency, heterogeneous
backend numerical tolerance, signed model distribution,
remote process cleanup trust, durable token commitments,
credit settlement and production scheduling remain pending.
