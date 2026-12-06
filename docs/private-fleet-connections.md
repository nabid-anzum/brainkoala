# Private persistent fleet connections

The fleet control protocol uses bounded canonical
128-byte records over existing mutually authenticated
TLS 1.3 channels.

Device identities are bound to trusted enrollment
records and independently verified certificate names.

The initial private runtime loads a bounded,
read-only enrollment roster from disk. Enrollment
identity and shared capacity-domain identity are
separate. Duplicate device and certificate identities
are rejected.

The trusted roster remains available across process
restarts. Runtime connection epochs, heartbeat state
and reservations are still process-memory only.

This is not a dynamic enrollment database or durable
controller recovery implementation.

The private controller test driver owns one serialized
I/O loop. It maintains multiple idle worker channels
independently of model assignments.

A controller poll carries an exact device identity,
connection epoch and heartbeat sequence.

The worker rereads its local resource policy and
refreshes Linux memory and CPU-affinity information
before responding. The worker renews its local lease
only after receiving the matching authenticated
acknowledgement.

The private integration uses a ten-second connection
lease, within the registry's fifteen-second maximum.

The controller rejects duplicate live connections,
wrong certificate identities, false device claims,
replayed heartbeat sequences and obsolete epochs.

The worker has no arbitrary command execution
interface. Supported controller operations are
resource polling and orderly connection shutdown.

The test-only executable deliberately supports
replay and obsolete-epoch fault injection. That
code is excluded from the normal worker executable.

All acceptance processes share one physical container
capacity domain. Aggregate schedulable resources
must not count them as independent physical devices.

The disconnect reservation test uses a logical
planning reservation. No neural model is executed
during this acceptance.

An outstanding reservation is retained after worker
disconnection and released only after the trusted
local supervisor has reaped the original process.

This implementation demonstrates real long-lived
private authenticated idle connections. It is not
yet a continuously running production fleet service.

A slow connection can delay this single-owner
polling loop. Scalable event-driven networking,
per-peer connection quotas, persistent epochs,
production enrollment and revocation remain pending.

Repeated remote model assignments, reusable loaded
weights, session-specific caches, prepared standby
weights, latency-aware scheduling and physical
MacBook deployment require further integration.
