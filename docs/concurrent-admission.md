# Concurrent request admission

The portable admission controller maintains a bounded
table of outstanding requests and aggregate resource
reservations under one mutex.

Every request has distinct account, request and session
identities. The trusted controller supplies these
identities after authentication. They are not yet
authenticated by a public user-facing gateway.

Global active requests, queued requests, per-account
active requests and per-account queued requests have
independent configurable limits.

The current implementation supports at most 64 total
outstanding entries. This is an initial implementation
bound, not BrainKoala's intended production scale.

All submissions enter the queue. A dispatcher explicitly
calls admit_next to reserve capacity and activate the
oldest eligible request.

Strict FIFO intentionally does not allow later requests
to bypass the blocked head of the queue. More advanced
fair scheduling can be introduced with starvation and
resource-fragmentation tests.

Each request reserves memory, worker slots and CPU
threads as an atomic resource vector. Reservations must
represent schedulable resources, not unrestricted
physical capacity.

The future live dispatcher must calculate each request's
reservation from actual worker placement, controller
memory, model requirements and replacement capacity.

Worker-slot and CPU-thread counters are logical admission
reservations, not measured operating-system utilization.
They do not replace independent local worker consent or
full process-level enforcement.

The same outstanding request identity cannot be admitted
twice. The same session cannot execute overlapping
requests.

Cancellation removes queued requests immediately.
Cancellation of active requests marks them as cancelling
without releasing their reservations.

The execution supervisor must stop and reap the actual
execution before calling finish. Both cancellation and
completion require the admission ticket.

Unique monotonic ticket ordinals prevent old cleanup
messages from releasing newer requests that reused an
identifier during the controller's lifetime.

No durable request idempotency or controller restart
recovery is established by this module.

The table contains no prompts, generated content, neural
weights or model caches.

This milestone provides portable admission primitives
and multithreaded acceptance tests. It does not yet
launch concurrent distributed conversations.

The next integration milestone must test actual
overlapping model executions and cancellation or
recovery isolation, using separate worker assignments
and bounded aggregate resources.

Shared-worker multiplexing, continuous batching,
persistent fleet scheduling and public user enrollment
are not implemented by this module.
