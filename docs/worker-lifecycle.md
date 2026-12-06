# Authenticated worker lifecycle

The REGISTER execution profile now uses an initial
assignment lease of at most fifteen seconds and
renewable operation-boundary heartbeats.

The controller maintains a conservative monotonic
deadline for each worker. The original ninety-second
request deadline remains a separate hard bound.

Each heartbeat exchanges three fixed 128-byte records:

- Assignment-bound renewal request.
- Matching acknowledgement with accounted used memory.
- Fresh resource capability offer.

The renewal includes the request ID, session ID,
model digest, epoch, stage, operation sequence,
current token position and requested lease duration.

The worker accepts renewal only while ready, before
the previous lease expires, and for its next expected
operation. Repeated and obsolete renewals are rejected.

The worker rereads its trusted local policy:

- Before accepting the initial assignment.
- Before marking the loaded model ready.
- On every renewal.
- After receiving each inference frame.
- Before sending a computed result.

A withdrawn or reduced policy aborts the assignment.
The worker releases its accounted model, KV-cache and
frame allocations during ordinary exception unwinding.

A worker reports available headroom independently of
its consent ceiling. Already allocated payload memory
is not charged against available headroom a second
time when validating the remaining reservation.

The registered controller reports live heartbeat
records with current consent, available memory,
accounted usage and reserved capacity.

Heartbeat traffic is reported separately from existing
logical inference-frame traffic.

Fault acceptance uses actual pinned-model worker
processes and real mutual-TLS TCP connections.

This is synchronized operation-boundary lifecycle
management, not a background heartbeat service or
persistent fleet registry. An idle assignment expires
rather than remaining connected indefinitely.

Policy changes are observed at the next checked
boundary. A running CPU kernel is not interrupted
asynchronously. Local file policies must be replaced
atomically by the trusted contributor-side application.

The worker policy is a trusted local configuration;
the remote controller cannot edit it through this
protocol.

Graceful cancellation uses the existing close exchange.
Automatic recovery, idle fleet heartbeats, independent
drain scheduling, immediate process interruption and
durable controller state remain outstanding.

The REGISTER wire exchange changes from STEP 020E.
There are no deployed public workers yet. Production
version negotiation is still required.

Legacy non-REGISTER profiles are retained solely for
numerical and historical regression acceptance.

No physical deployment or public worker enrollment
is provided by this milestone.
