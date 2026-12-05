# Attention and session KV caches

BrainKoala provides a portable reference implementation
of scaled causal grouped-query attention.

Query layout:

    [tokens, query_heads, head_dimension]

Key and value layout:

    [tokens, kv_heads, head_dimension]

The query head count must be divisible by the KV head
count. Query heads are assigned contiguous KV groups.

Causal masking is implemented by restricting the
visible key and value sequence for each query position.

An online stable softmax avoids allocating a quadratic
attention score matrix.

Double-precision accumulation is used for the reference
implementation. Cache and output payloads use FP32.

## Cache lifecycle

Each cache belongs to one attention layer of one session.

Cache capacity, KV heads and head dimension are
configurable. There are no initial-model-specific
dimension constants.

Keys and values are stored in fixed-capacity tensors
using the supplied shared memory budget.

For each attention call:

1. Validate input dimensions and finite values.
2. Check cache capacity.
3. Reserve output and temporary memory.
4. Calculate causal attention.
5. Append keys and values only after successful output.

Failed validation or allocation must not advance cache
length or leak payload reservations.

Rollback discards cached tokens beyond a valid position.
Clear resets the cache without releasing its preallocated
storage. Destroying the cache releases its reservations.

Each cache requires serialized mutation by its owner.
Independent caches may execute concurrently using
a shared thread-safe memory budget.

## Memory planning

The raw FP32 cache payload for one layer is:

    2 * capacity * kv_heads * head_dimension * 4 bytes

The factor of two represents key and value storage.

A complete model session requires caches for its
assigned layers. The scheduler must include those
reservations when admitting concurrent users.

Immutable model weights should be accounted separately
from per-session caches.

The current implementation preallocates full cache
capacity. Paged allocation and cache compression are
future optimizations.

## Recovery foundation

Committed cache prefixes can be read through const
views and copied into a compatible replacement cache.

Views must not survive cache mutation or destruction.

Rollback supports recovery to a previous valid token
boundary. Future distributed recovery must additionally
validate model revision, layer identity, session identity,
cache format, token position and assignment epoch.

No network checkpoint protocol, durable state store,
authenticated cache transfer or automatic worker
failover is implemented here.

Cache memory is not a secure-erasure implementation.

## Validation

Tests cover causal masking, grouped-query mapping,
numerical stability, full versus incremental attention,
cache restoration, rollback, invalid inputs, allocation
failure and independent concurrent sessions.

This reference implementation is not optimized for
production inference throughput.
