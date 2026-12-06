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


## Seeded partial-forward controller recovery

The private fixture additionally accepts
BK_PRIVATE_SEEDED_RESTART=1 for its restart scenarios.
The fixture uses seed 11, temperature 0.8, top-k 4
and top-p 1.0.

The first generated token is committed durably.
The controller samples the second token, advancing
its in-memory PRNG state, and executes stage zero
over the authenticated bound transport.

After receiving and validating the stage-zero reply,
but before dispatching stage one, the controller
stops at a deterministic partial-forward boundary.
Partition positions are 10, 9 and 9; the journal
still contains only the first output commitment.

The surviving supervisor kills and reaps the old
controller and workers. A fresh controller restores
the committed sampler state, replays the durable
prefix, resamples the unfinished token and executes
all three partitions.

The uninterrupted and recovered runs must agree
on generated tokens, sampler transitions, canonical
commitment payloads and actual numerical outputs.

This tests an unfinished distributed forward with
one acknowledged partition. It does not claim that
the controller was killed during an unacknowledged
remote operation or an active neural compute kernel.


## Unacknowledged remote operation recovery

The existing test-only resident fault worker supports
BK_PRIVATE_UNACKED_CRASH=1 in its seeded restart fixture.

At incarnation one, stage zero executes position nine
and transmits the actual activation tensor. The worker
completes its local binding guard, but stops before
transmitting the authenticated bound acknowledgement.

The surviving controller supervisor observes the exact
test boundary, captures the still-unchanged eleven-record
journal, kills its own controller child and verifies all
old worker process exits. No PID supplied by a remote
worker or user is used as a termination target.

Recovery restores the first committed output and sampler
state, obtains fresh reservations, reconstructs the
committed prefix and repeats the unfinished selection.

Acceptance requires exact agreement with the previously
accepted seeded references and journal chains, with no
second commitment under the original incarnation.

The fault is compiled exclusively under the existing
BRAINKOALA_RESIDENT_TEST_FAULTS definition. Production
worker behavior is unchanged by the conditional branch.
This fixture does not establish a crash during an active
neural compute kernel or remote-machine cleanup proof.


## Actual durable standby recovery

The private four-worker fixture prepares three active
partitions and a weight-only stage-one standby under
one durable group reservation.

The original stage-one test worker is terminated after
computing the second generated token but before its
authenticated acknowledgement. The surviving controller
retains the first committed token and sampler state.

The controller verifies the failed child exit, promotes
the prepared standby to a new active reservation serial,
reconciles the obsolete primary ticket and explicitly
reopens the surviving active sessions.

No surviving worker is restarted or reloads its model.
The committed prefix is replayed and its logits digest
must equal the durable commitment. The second sampled
token and PRNG transition must be reproduced.

Actual output tensors, worker logs and independent
journal decoding are compared with the accepted seeded
reference. All resources are released only after the
local supervisor verifies worker termination.

This test uses four processes in one trusted physical
VPS capacity domain. It does not claim independent
cleanup proof on remote physical machines.
