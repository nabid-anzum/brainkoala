# Crash-safe execution store

The first durable controller storage backend uses a
private Linux local-filesystem journal. The portable
BKJ1 reducer remains independent of this backend.

Each frame contains a 648-byte canonical BKJ1 record
followed by a 32-byte SHA256 digest.

The digest is SHA256(previous digest || record bytes).
The initial previous digest is 32 zero bytes.

The maximum file length is 44,564,480 bytes.

## Ownership

The caller supplies an existing trusted local directory.
The directory must belong to the effective user and have
mode 0700. The regular journal file must have mode 0600,
one hard link, and the same effective owner.

The last directory component and file cannot be symlinks.
The caller must trust and protect preceding path components.

Creation is explicit and exclusive. Recovery never
silently creates a missing journal.

An exclusive nonblocking flock is retained for the
lifetime of the store. A second cooperating process
cannot recover or append to the same journal.

Calls must be serialized. Do not share an instance across
fork or unsynchronized threads.

## Durable commitment

Validate each transition against a candidate copy of
the portable journal state. Invalid transitions write
no bytes.

Append the complete frame with checked positional writes.
Handle interrupted and short writes. Synchronize the
file using fsync before exposing the new committed state.

An ambiguous append or synchronization failure poisons
the store. No further state is returned or committed
until an exclusively owned recovery reconstructs it.

## Restart recovery

Verify every complete frame, its chained digest and its
canonical state transition before modifying the file.

Only an incomplete trailing frame can be truncated.
A full invalid frame causes recovery to fail closed.

Synchronize recovered storage and the parent directory.
Then durably append a new controller incarnation.

A complete valid final record found after an interrupted
append may be recovered even if the previous caller
did not receive successful acknowledgement. Consumers
must reconcile using durable execution identity and
committed output index rather than assume that a lost
response means the operation did not commit.

Nonterminal executions need replay after restart.
Terminal executions remain terminal.

## Acceptance and limitations

Tests exercise actual file creation, reopening, fsync,
cross-process locks, SIGKILL, kernel-limited partial
writes, poisoned-store rejection, file corruption,
unsafe paths and bounded file length.

SIGKILL tests are process-crash tests, not actual power
loss or storage-controller fault tests. Durability relies
on a trustworthy local filesystem and storage honoring
successful synchronization.

The digest chain detects tested corruption and ordering
problems. It is not authentication against a malicious
writer and does not detect rollback to a complete earlier
prefix. No untrusted network filesystem or hostile
directory writer is supported.

This implementation does not yet provide distributed
controller leadership, authenticated worker incarnation
fencing, persistent resource reservation reconciliation,
durable credit settlement or browser delivery semantics.

The storage journal retains execution prompts and token
IDs. It is not an account conversation history store.
Production access controls, retention, privacy, encryption
at rest and journal compaction require separate design.

The backend is initially available on Linux TLS-enabled
builds using the existing OpenSSL dependency. Default
cross-platform builds retain the portable journal.
