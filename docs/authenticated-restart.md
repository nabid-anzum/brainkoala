# Authenticated controller restart fencing

The durable Registry exposes the controller incarnation
from the exclusively owned execution store.

## Control protocol

BKF1 remains the nondurable 128-byte format, with
unchanged canonical zero-incarnation encoding.

BKF2 carries a nonzero controller incarnation in bytes
96 through 103. Magic and version distinguish the formats.

Hello and rejection remain canonical BKF1 records.

After authenticated welcome, both endpoints check device
identity, epoch, controller incarnation and sequence.

The controller derives incarnation from its durable
registry. A stale or downgraded reply cannot renew a lease.

Persistent worker-side controller pinning and durable-only
production enrollment remain separate future requirements.

## Restart and cleanup

Exclusive journal reopening advances the controller
incarnation and recovers device epochs and reservations.

Previous connections, offers and leases are not restored.

Unresolved ownership prevents premature reconnect and
shared-domain resource reuse.

The private supervisor independently reaps worker children
before confirming exact reservation release.

Remote self-reports, disconnection and lease expiration
are not independent proof of resource release.

## Execution safety boundary

Durable resident, calibration and link-probe operations
remain disabled at both endpoints until execution identities
and resource tickets are bound to their commands.

The private acceptance fixture exercises actual controller
SIGKILL, journal reopening, authenticated reconnect,
stale control messages and supervised child cleanup.

Existing nondurable resident execution remains supported.

No production distributed inference restart, physical
device acceptance, remote cleanup attestation or
power-loss guarantee is implied.
