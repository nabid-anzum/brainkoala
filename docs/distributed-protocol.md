# BrainKoala binary protocol v1

The protocol library transports model execution data
without depending on a particular operating system
or networking library.

It does not implement a listening service.

## Wire representation

All multibyte integers and IEEE 754 binary32 bit
patterns use big-endian byte order.

Fixed header: 96 bytes.

| Offset | Bytes | Field |
|---:|---:|---|
| 0 | 4 | Magic: BKP1 |
| 4 | 2 | Version: 1 |
| 6 | 2 | Message kind |
| 8 | 4 | Payload byte count |
| 12 | 4 | Reserved: zero |
| 16 | 16 | Request identifier |
| 32 | 16 | Session identifier |
| 48 | 8 | Assignment epoch |
| 56 | 8 | Sequence number |
| 64 | 32 | Model manifest digest |

Identifiers and the digest must not be all zero.
Assignment epochs must be positive.

## Message kinds

1. Token batch:
   uint32 position, uint32 row count,
   followed by that many uint32 token IDs.

2. Activation tensor:
   uint32 position, uint32 rows, uint32 width,
   followed by row-major FP32 values.

3. Logit tensor:
   same layout as activation, with model vocabulary
   size as the required width.

4. Cancel: empty payload.

5. Acknowledgement: empty payload.

Control messages are only encoded by this library.
Their operational semantics require the future
controller/worker state machine.

## Bounds

The initial absolute payload ceiling is 16 MiB.
Configured limits may be lower.

A frame may contain at most 256 token rows.
The codec requires the configured activation width,
vocabulary size and context bounds.

Token IDs outside the vocabulary, non-finite floats,
unknown versions, unknown kinds, reserved bits,
malformed lengths and truncated frames are rejected.

Header identity and declared size are validated
before allocation. The fixed-size shape prefix is
also validated before allocation.

## Memory and streaming

Frame storage is reserved through the existing
shared MemoryBudget before allocation.

Decoded tensors use the same memory-accounting API.

Decoder::feed consumes at most one frame and reports
the consumed byte count. The caller retains any
unconsumed bytes. Decoder::take transfers ownership
of the validated frame.

The caller must serialize decoder operations.

Malformed input, resource failure and truncated
end-of-stream input poison the decoder.
Do not attempt stream resynchronization.
Close the associated connection.

Fixed object storage, allocator overhead, externally
owned input buffers and TLS allocations are not
included in frame payload accounting.

## Identity and security

An Expected object optionally binds a decoder to
an exact message kind, request, session, model digest,
assignment epoch and sequence number.

This comparison alone does not provide authentication,
authorization, sequencing state or replay protection.

Production transport must authenticate peers, manage
sequence progression, enforce assignment epochs,
verify signed deployment manifests and impose
deadlines, connection quotas and backpressure.

The real-model acceptance fixture hashes a record
of the pinned model revision, weights and metadata.
A production signed model manifest is not yet provided.

The codec must not be exposed as an unauthenticated
public service.

No arbitrary command execution, filesystem request
or general-purpose remote procedure invocation
is defined in this protocol.

## Acceptance

Automated tests exercise wire byte order, token and
tensor round trips, malformed data, fragmentation,
combined frames, binding checks and shared budgets.

The real-model test passes actual activations through
the codec between three local model partitions, and
compares their output to the full model.

This validates serialization, not networking,
physical-device performance or distributed failover.
