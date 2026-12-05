# Multi-layer model and partition execution

BrainKoala provides a configurable reference model
execution engine built from independently owned
decoder layers.

A ModelPartition owns only its assigned contiguous
layer range and required endpoint weights.

First partition:

- Input token embedding table.
- Assigned decoder layers.

Middle partition:

- Assigned decoder layers only.

Last partition:

- Assigned decoder layers.
- Final RMS normalization.
- Output vocabulary projection.

A partition may own the complete model.

For tied embeddings, the output projection reuses
the embedding table. When input and output reside
on separate workers, both endpoints require
compatible copies of the tied weights.

## Sessions

Each partition creates independent session objects.

Sessions are bound to their originating partition
instance and cannot be used with another instance.

One session owns one KV cache for each local layer.

Session capacity is checked against the configured
model context limit.

Weights remain immutable during execution.
Different sessions can share the same model weights.

The caller must serialize operations within each
session and relinquish mutable aliases to weights.

## Transactional execution

All local layer caches advance together only after
successful partition execution.

If a later operation fails, earlier layer caches
are restored to the previous token boundary.

Explicit rollback and replay are also supported.

The current implementation provides transactions
within one partition. Distributed coordination
across several partitions remains a separate task.

## Memory

A partition retains a shared MemoryBudget handle.

Its session caches, intermediate tensors and output
tensors are charged to that budget.

Supplied model weights and incoming activation
tensors must also be allocated against the relevant
worker budget by their owners.

Metadata allocations, allocator overhead and complete
process memory are not yet covered.

The current output head calculates logits for every
input position. Last-position-only projection is a
future memory and computation optimization.

## Validation

Tests cover independent scalar numerical fixtures,
tied and untied embeddings, incremental execution,
partition equivalence, transactional rollback,
cache replay, invalid inputs, memory accounting
and concurrent independent sessions.

Partition equivalence currently runs in one process
using synthetic model weights.

No network transport, real pretrained model loading,
tokenization, sampling or text generation is
implemented by this component.

No specialized accelerator hardware is required.
