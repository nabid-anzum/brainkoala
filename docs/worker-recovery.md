# Private partition replacement and recovery

The RECOVER chat profile admits three active model
workers and one authenticated, unassigned spare.

The spare reports its resource offer before the initial
pipeline is activated. It waits for a bounded assignment
or explicit release. It does not preload model weights.

The existing independent local policy is rechecked when
the spare receives its actual model assignment.

The controller retains the input frame for every
partition of every committed batch. All retained frames
are charged against the existing controller payload
memory budget.

The journal contains at most 128 batches in the current
private model profile. Metadata is reserved before
execution. SHA256 digests of canonical stage output
payloads are retained for deterministic replay checks.

A supported transport failure closes the failed channel.
The replacement receives a newer assignment epoch and
loads the same partition of the pinned model.

The controller replays only the failed stage's committed
inputs and verifies every reconstructed output digest.
The other stages retain their existing execution state.

The pending operation is then retried with the identical
input. No additional sampling or committed token occurs
during replay.

Every replacement response is checked against its exact
new assignment binding and expected sequence.

One replacement attempt is permitted per request.
The existing hard request deadline and local renewable
assignment leases remain in force. If compatible capacity
or recovery time is exhausted, the request fails safely.

For this deterministic small-model configuration, replay
requires exact canonical output agreement. Heterogeneous
hardware tolerance policies remain future work.

The original legacy and REGISTER profiles are preserved.

RECOVER reports committed token diagnostics, replay
batches, replay positions and successful replay traffic.
Normal logical frame counters exclude replay and
incomplete failed transfers.

Recovery state exists only in controller process memory.
This is not durable recovery after a controller crash,
public streaming, credit settlement or an idle fleet
management service.

The spare registration is bounded but has no independent
idle heartbeat service. The surviving workers can expire
during a sufficiently long replay.

The controller does not execute neural network layers.
No public listeners or physical-device deployment are
introduced by this private milestone.
