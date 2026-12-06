# Resident model partitions

A resident partition owns immutable pretrained weights
and a dedicated payload memory budget.

Weights are loaded once for the lifetime of the resident
partition. Session creation allocates independent KV caches.

This initial implementation allows two simultaneous local
session records, a maximum context of 128 and at most
eight rows per execution batch.

Execution calls are serialized by the owning worker.
Interleaved session execution does not imply parallel
kernel execution or continuous batching.

Each session ticket is bound to the model digest, request,
session, connection epoch, partition range and local serial.

Duplicate outstanding request or session identifiers,
incorrect model bindings, invalid positions and obsolete
session tickets are rejected.

The trusted caller must verify model asset integrity before
construction and independently enforce resource consent,
connection freshness and execution leases.

The resident component is not a network authentication
mechanism or a durable request deduplication ledger.

Closing a session destroys its cache allocations without
unloading the shared weights. Returned tensors may retain
payload memory until their owners release them.

Explicit unload requires no remaining sessions or output
tensor allocations.

Memory accounting measures owned tensor payloads, not
complete process RSS or secure memory erasure.

The real acceptance uses three partitions in one bounded
VPS process, sharing one physical container. It compares
interleaved and repeated execution against previously
accepted native and independent reference logits.

Persistent TLS assignment integration, remote cleanup
confirmation and reservation accounting for resident
weights are the next milestone.
