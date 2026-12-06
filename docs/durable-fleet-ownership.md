# Durable fleet ownership and reconciliation

The existing fleet registry supports optional persistence
backed by the Linux execution journal store.

Legacy nondurable registry operation remains available.

## Journal compatibility

Existing BKJ1 types 1-5 retain their encoding.

New record types:

- 6: device connection epoch and enrollment identity.
- 7: complete atomic reservation group.
- 8: standby promotion and replacement serial.
- 9: exact verified reservation release.

The 648-byte record and 680-byte storage frame remain
unchanged. Older readers reject the new record types.

Durable groups support up to four workers, matching the
three-primary plus optional standby topology. Nondurable
group limits are unchanged.

Every group is one journal frame. Validation and durable
append precede mutation of live resource ownership.

## Restart recovery

Recover device epochs, resource tickets, capacity domains
and the next reservation serial.

Never recover old connection freshness, offers, heartbeat
sequences, policy revisions or steady-clock lease deadlines.

Unresolved reservations remain assigned. Disconnect,
lease expiration and restart do not release them.

A sibling device cannot reserve an occupied capacity domain.

Previously recorded enrollment identities and limits must
match the trusted roster. Enrollment authorities must not
alias the same physical capacity under unrelated domains.

## Exclusive ownership

An exclusively owned Store permits one fleet registry claim.

Separate adapter objects cannot obtain additional claims.
A failed roster validation does not consume that claim.

The registry, adapter and Store have ordered lifetimes.
The controller owner serializes all registry and journal
operations, including operations on execution records.

Direct fleet appends outside the adapter are unsupported.

## Cleanup

Only the trusted supervisor may confirm that an assignment
has stopped and its allocated resources are released.

The exact reservation must match. Durable release precedes
live release. A ticket identifies ownership but is not
independent evidence of remote cleanup.

Standby promotion persists a replacement serial before
exposing the active reservation.

A poisoned store disables durable registry operations.
An ambiguous operation requires reopening and reconciliation,
not guessing whether the append succeeded.

## Acceptance boundary

Acceptance tests exercise the real Registry and Linux Store
with deterministic resource and authenticated-identity fixtures.

Actual SIGKILL and kernel-limited partial group writes are
tested. Four-member group capacity and separate-adapter
ownership rejection are also tested.

Remote worker cleanup verification, authenticated transport
incarnation fencing, execution-to-reservation binding and
actual distributed model replay require further integration.

No power-loss, hostile writer or production credit settlement
guarantee is established.
