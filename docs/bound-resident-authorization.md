# Durable resident command authorization

BKB1 is a canonical 128-byte binding prefix followed by
the existing 128-byte BKA1 resident command or reply.

The prefix carries controller incarnation, reservation
serial, model partition, resource allocation, request,
session and model identity.

The inner command carries authenticated device identity,
worker epoch, sequence, local session serial, operation
and token position. Load and unload receive their
execution identity from the binding prefix.

The controller derives authorization from the same
exclusive Store and Registry ownership adapter. Matching
incarnation and ticket values in another Store are not
sufficient.

Live authorization additionally requires a fresh lease,
enabled consent, non-draining state and exact reservation
resources. Existing allocation is not charged again
against a fluctuating available-memory report.

The connection-local Guard enforces load/open/execute/
close/unload order, exact ownership, command sequence,
local session serial and monotonically advancing position.

The controller authorizer checks the persisted replay
chunk boundary or next uncommitted generation position.
Terminal executions permit exact current cleanup only.

Ambiguous dispatch or acknowledgement must fence the
Guard and close its connection. No speculative retry.

The initial envelope accepts active reservations only.
Prepared standby traffic and authenticated promotion
transitions need explicit subsequent integration.

The controller owner must serialize authorization with
dispatch and ownership mutations. No asynchronous reusable
permission token is produced.

This milestone establishes the portable codec, lifecycle
and real Store/Registry authorization checks. It does
not enable new commands in the TLS worker loop.

Existing BKF1 behavior is unchanged. BKF2 still rejects
unbound resident traffic.

No durable model execution or distributed crash replay
acceptance is claimed by this milestone.
