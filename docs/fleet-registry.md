# Fleet registry and resource freshness

The portable controller-side registry maintains an
authorized device roster independently of inference
request lifetimes.

The initial implementation supports at most 64
preauthorized device records.

Device and shared capacity-domain identities are
assigned by a trusted enrollment authority. The
registry accepts authenticated identities from a
trusted transport caller. It does not authenticate
untrusted messages by itself.

An active connection receives a monotonically
increasing connection epoch.

A duplicate live connection cannot replace the
existing connection. An expired or disconnected
connection can reconnect only after outstanding
execution reservations have been confirmed released.

Heartbeat sequence numbers must advance exactly
once per accepted update.

Invalid, replayed, skipped and expired heartbeats
do not renew a connection lease.

The maximum connection lease is 15 seconds.

All time arguments come from the trusted controller
monotonic clock. Backward clock movement is rejected.

Device states include registered, offline, stale,
paused, draining, ineligible, idle, active and standby.

Connection freshness, reservation ownership and
device state are separate attributes.

A paused, stale, offline or draining device may
still retain an outstanding execution reservation.

Reported resource availability, independent local
consent and trusted domain limits bound idle
schedulable capacity.

Devices belonging to one shared physical capacity
domain cannot be allocated simultaneously in this
initial conservative implementation.

Aggregate idle capacity selects one representative
device per free domain rather than summing duplicate
physical resource reports.

These totals are planning information, not pooled
contiguous memory or measured inference throughput.

Active and standby assignments both reserve capacity.

Withdrawal of consent, disconnection and lease
expiry do not automatically release an outstanding
reservation. The trusted execution supervisor must
confirm actual execution termination.

Reservation identity includes the connection epoch
and a monotonically increasing serial number.

Stale and duplicate cleanup cannot release a newer
reservation.

The registry is currently process-memory only.

Persistent enrollment storage, authenticated
long-lived TLS connections, independent idle
heartbeat transport and remote assignment execution
require further integration.

No public enrollment or network listener is added
by this milestone.

This implementation does not prove that resource
reports are truthful or that hardware domains have
been correctly identified.

No physical deployment or changes to the existing
inference algorithms are required.
