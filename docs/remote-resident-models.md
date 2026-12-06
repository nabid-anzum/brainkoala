# Persistent remote resident model execution

The private resident worker extends the existing
authenticated fleet control connection with canonical
128-byte BKA1 assignment records.

Supported operations are load, open, execute, close
and unload. Model, connection epoch, command sequence,
request/session identifiers and session serials are
checked independently of TLS authentication.

Execution uses the existing bounded BKP1 tensor and
token frame protocol. The controller routes actual
activations and does not execute neural layers.

One model partition is loaded per connection. Multiple
session lifetimes reuse the same immutable weights.

Two simultaneous session slots are supported.
Execution is interleaved, not continuous batching.
Context capacity remains limited to 128 tokens.

Every resident operation checks local model authorization,
resource consent, memory headroom and lease freshness.
The worker also checks resident consent when processing
ordinary fleet heartbeats.

A worker can refuse an additional session or stale
session close without disturbing another valid session.

The existing registry's ordinary exclusive domain
reservation remains unchanged. Explicit group admission
atomically reserves all participating members against
one trusted shared domain ceiling and minimum overlapping
availability, never a sum of physical capacity reports.

The local acceptance runs three worker processes in one
container. The three reserved logical thread slots are
not three dedicated CPU cores. The container remains
capped at two CPU-equivalents.

Resident model payload and protocol frame payload budgets
are included in each worker's reserved memory ceiling.
These allocations do not represent total process RSS.

Closing a session releases its caches but retains the
model reservation. A confirmed model unload releases
the reservation without disconnecting the worker.

For the private trusted test, the controller accepts the
known worker binary's unload acknowledgement. This is
not proof that an arbitrary untrusted remote contributor
has released resources.

Disconnect or consent withdrawal does not automatically
release reservations. The local supervisor confirms
process termination before releasing those reservations.

Model integrity is verified by the development harness
before read-only mounting of the assets. Signed remote
model distribution is not implemented here.

The controller remains a serialized private test driver.
Persistent epochs, crash recovery, production enrollment,
remote cleanup verification and scalable multiplexing
remain pending.

No physical MacBook, public network or production fleet
capacity has been validated by this milestone.
