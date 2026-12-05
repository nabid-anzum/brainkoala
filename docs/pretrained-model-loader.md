# Pretrained model and partition loading

BrainKoala supports a restricted Llama-compatible
pretrained model configuration.

Supported execution features include:

- Bias-free attention and feed-forward projections.
- SiLU and SwiGLU.
- Grouped-query attention.
- Standard split-half RoPE without scaling.
- RMS normalization.
- Tied or untied output embeddings.
- Configurable contiguous layer partitions.

The loader rejects unknown configuration fields and
unsupported architecture options rather than silently
approximating a different model architecture.

Configuration parsing uses the existing pinned JSON
dependency with a 64 KiB input limit, bounded nesting
and event count, duplicate-key rejection and checked
dimension arithmetic.

The complete source tensor inventory is checked before
any partition weight payload is allocated.

Only assigned layers and necessary endpoint weights
are decoded into FP32 tensors.

Weights, decoding scratch buffers, session caches and
execution tensors use the supplied memory budget.

Partial allocation failures release owned tensors.

## Integrity

The caller must verify immutable model revision,
configuration and weight file integrity before opening
the files. Structural validation is not cryptographic
authentication.

The development workflow checks SHA-256 digests and
mounts verified model files read-only.

No arbitrary model-provided code is executed.

Production signed model manifests and authenticated
distribution remain separate implementation tasks.

## Real model validation

The integration test supports the pinned initial
SmolLM2-135M-Instruct revision.

It compares complete model execution, incremental
execution and three independent contiguous partitions
using actual pretrained weights and deterministic
input token identifiers.

The test checks all returned vocabulary logits using
an absolute tolerance of 1e-4 plus relative tolerance
of 1e-5.

Agreement between paths in the same engine is a
self-consistency test, not independent proof of
pretrained-model numerical correctness.

Independent comparison against a trusted reference
engine is still required.

No tokenizer, text generation loop, network execution,
GPU acceleration or public inference service is
provided by this component.

The reference loader currently requires a complete
SafeTensors source inventory on disk. Selective
network delivery and independently verifiable
partition-only weight files remain future work.

Tensor payload budgets do not include all process
memory, parser metadata, driver or OS overhead.
