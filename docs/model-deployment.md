# Scalable model deployment requirements

BrainKoala aims to make large AI models accessible
through community-contributed computing resources.

Users must be able to access available models from
a low-resource device through the web interface,
using earned internal computing credits rather than
mandatory monetary token purchases.

The initial small models are engineering targets,
not permanent limits on model size.

## Administrator controls

The future model registry and deployment manager
must support:

- Register approved open-weight model revisions.
- Validate licenses and redistribution permissions.
- Validate supported architectures and weight formats.
- Estimate memory, compute and communication demand.
- Plan primary and replacement worker assignments.
- Reserve memory, compute and recovery capacity.
- Distribute and verify immutable model shards.
- Run numerical and performance acceptance tests.
- Activate approved model deployments.
- Drain, deactivate and roll back deployments.
- Manage model-specific internal credit rates.

For supported architectures, deploying another model
must not require reinstalling worker software.

Unsupported architectures, tokenizers and weight
formats may require additional implementation.

Existing inference sessions must remain pinned to
their compatible model revisions during a rollout.

## Capacity requirements

Raw weight size is estimated using parameter count
multiplied by bits per weight divided by eight.

Actual planning must additionally consider:

- Quantization metadata.
- Shared and duplicated model weights.
- Per-session KV caches.
- Concurrent session demand.
- Activation and temporary memory.
- Allocator and runtime overhead.
- Unified CPU/GPU memory without double counting.
- Contributor-authorized resource ceilings.
- Model shard placement and network topology.
- Storage and weight distribution bandwidth.
- Device compute throughput and reliability.
- Reserved failover capacity.

Mixture-of-experts total parameter storage and
active-parameter computation are distinct costs.

Aggregate memory alone does not establish that a
complete model can run within latency and throughput
requirements.

The controller must reject infeasible deployments
rather than exceed worker resource permissions.

## Deployment lifecycle

Proposed states:

Registered -> Validating -> Planned -> Staging ->
Testing -> Ready -> Active -> Draining -> Retired.

Failed validation or deployment must not silently
replace an already healthy active deployment.

Every model revision requires a validated immutable
manifest and verified model shard integrity.

Do not execute arbitrary model-provided code.

## Implementation status

This document defines requirements, not implemented
model deployment capabilities.

The long-term objective includes billion-parameter
and potentially trillion-parameter models, subject
to demonstrated compatibility and performance.

No claim of current large-model serving capacity
is made.
