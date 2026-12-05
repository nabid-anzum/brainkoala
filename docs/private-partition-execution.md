# Private partition execution milestone

The initial private execution runtime uses separate
controller and worker executables.

The controller routes validated token and activation
frames between three independent worker processes.
It has no model-loading or model-forward code.

Each worker receives a locally provisioned assignment,
explicit local consent, memory ceiling, model identity,
request/session identity and assignment epoch.

The initial worker uses one scalar CPU execution thread.
Its tensor/frame allocations share a MemoryBudget.
This is not a complete process RSS or CPU enforcement
mechanism.

The reference acceptance configuration is the pinned
SmolLM2-135M model, three ten-layer partitions and an
eight-position context. The first worker includes
embeddings and the final worker includes the output head.

Workers initiate outbound TCP connections to dedicated
private controller endpoints. Mutual TLS verifies the
exact pre-provisioned identities. A worker sends a
readiness acknowledgement only after loading its
assigned partition and authenticating the controller.

Registration is static and private in this milestone.
Dynamic enrollment, capability discovery and signed
assignment distribution are not implemented yet.

WorkerState validates consent, partition boundaries,
lease expiration, model/request/session identity,
assignment epoch, expected sequence and context position.

The controller uses a four-number sequence stride per
pipeline batch. For three stages, the output frame of
one stage is the input frame of the next stage.
This permits routing without rewriting activations.

A worker advances its local position only after
computation and successful response transmission.
The controller advances the pipeline position only
after receiving all three successful responses.

An exception abandons the assigned session and closes
the connection. Partial local cache advances are not
recoverable in this version. No distributed transaction
or automatic failover is claimed.

The lease is checked around operations, but does not
preempt a computation already running inside the core.

The private launcher verifies the existing pinned
model and dependency evidence before execution.
Production per-worker signed manifest verification
and independently enforced resource consent remain
outstanding.

The acceptance runner uses ephemeral loopback ports,
short-lived test certificates, a disposable isolated
network namespace and separate worker processes.

The fault test deliberately submits an obsolete
assignment epoch to the middle worker. It must reject
the message and the controller must abort without
publishing an additional result.

No public enrollment or public listener is enabled.
