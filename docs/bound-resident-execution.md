# Authenticated bound resident execution

BKB1 is accepted by the resident worker after authenticated
BKF2 welcome. Existing unbound resident, calibration and
link-probe commands remain prohibited on durable connections.

One connection-local Guard binds execution identity,
controller incarnation, worker epoch, active reservation,
partition, command sequence, session and token position.

The controller owns one BoundDispatch per authenticated
Peer. The same JournalPersistence and Registry authorize
the operation before dispatch and again before success.

The existing resident Executor performs actual model
operations and local consent, memory and lease checks.
Its unbound acknowledgement is replaced by a bound reply.

Frame identities, layout, journal replay token values,
output size, finite output values and the authenticated
bound acknowledgement must validate.

An ambiguous dispatched operation closes the connection.
The durable reservation remains until trusted cleanup.

The private driver performs real three-partition inference.
A generated token is committed only after the entire route
has returned validated neural outputs and acknowledgements.

The loss fixture terminates the private fault worker after
forward computation and output transfer but before its
acknowledgement. No unconfirmed token is committed.
The failed reservation is retained until process reaping.

This implementation is serialized, active-only and uses
one physical VPS capacity domain. The test driver owns
sampling and cross-stage activation routing.

A production execution coordinator, prepared standby
commands, persistent worker controller pinning, independent
remote cleanup proof and controller-crash reconstruction
remain separate requirements.

No physical deployment or production readiness is implied.


## Actual controller-crash reconstruction

The private Linux restart fixture runs an uninterrupted
two-token reference and a separate crash/recovery case.

The crash controller durably commits the first generated
token and then stops at that exact boundary. A surviving
local subreaper sends SIGKILL to the controller and verifies
its termination. Parent-death protection terminates its
workers; the subreaper verifies the exact three descendant
process exits before permitting reservation reconciliation.

The surviving process never owned the old Store or model
state. It opens the persisted journal in recovery mode,
verifies the next controller incarnation and fenced old
ownership, reconciles the independently reaped processes,
and authenticates new workers with new epochs and tickets.

All persisted prompt and output tokens are replayed. The
reconstructed logits digest must equal the durable boundary
digest before Ready is recorded and generation continues
using the restored sampler state.

The generated continuation is compared byte-for-byte with
the uninterrupted reference. This tests a real controller
process crash after a durable token commitment, using a
trusted local supervisor within one physical VPS domain.

This does not establish independent remote-machine cleanup
proof, recovery during a partially completed next command,
prepared standby support or production coordinator readiness.


### Incarnation fencing

Restart does not require setting the explicit fenced flag
on every retained reservation binding. An old controller
incarnation makes that binding noncurrent.

The restart fixture verifies binding_current() is false
for the exact retained ticket, rejects obsolete rebinding,
and rejects Ready until a new active route is established
and its actual replay digest has been validated.

The F1 fixture initially confused explicit promotion
fencing with incarnation-based fencing. The correction
does not modify the production authorization predicate.
