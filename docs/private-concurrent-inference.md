# Private concurrent distributed inference

The Linux private execution supervisor integrates the
portable admission controller with actual distributed
chat and model-worker processes.

The supervisor is single-owner and maintains a bounded
job table. It dispatches only after the admission
controller atomically reserves the complete request
resource vector.

For this fixed 135M model profile, each request reserves
1536 MiB of planning capacity, four worker slots and
four logical active CPU threads. These reservations
include the three primary model partitions, one spare
and a conservative controller/overhead allowance.

Logical reservations are not measured RSS, physical
CPU ownership or guaranteed network throughput.

The private acceptance profile admits two concurrent
requests, queues at most two, and permits one active
and one queued request per account.

Each execution has separate controller process state,
request and session identifiers, worker processes,
temporary TLS trust fixtures and model caches.

The existing authenticated registration, independent
local worker consent, renewable leases and partition
recovery implementation remain unchanged.

The supervisor owns direct child PIDs and does not
invoke arbitrary shell commands. Child parent-death
signals and RAII cleanup reduce orphan-process risks.

Active cancellation marks the admission ticket as
cancelling, stops only its owned child processes,
reaps them, and releases reservations afterward.

Cancellation is currently process-based and abortive.
A graceful token-boundary cancellation protocol and
persistent remote-worker cancellation remain future
work. No claim of secure RAM erasure is made.

The private driver uses trusted local fixture paths
and fixed test prompts. It is not a public user API,
remote command service or production credential system.

Admission rejects impossible resource vectors,
duplicate outstanding requests and overlapping
session identities. Waiting requests are dispatched
in strict FIFO order when capacity becomes available.

Acceptance requires actual inference overlap, exact
reference tokens, recovery isolation, cancellation
isolation, queue execution and complete cleanup.

The initial integration uses independent model worker
groups. It does not implement shared-worker
multiplexing, continuous batching, persistent workers,
global fleet scheduling, durable controller state or
public browser delivery.

No physical worker deployment is performed.
