# BrainKoala

**Shared computing. Intelligence for everyone.**

BrainKoala is an independent C++ distributed AI
inference infrastructure designed to coordinate
voluntarily contributed consumer computing resources.

## Project goals

- Independent C++ inference engine.
- Centralized coordination and distributed execution.
- Cross-platform heterogeneous hardware support.
- Dynamic resource allocation.
- Centrally managed model selection.
- Verified resource contribution accounting.
- Internal computing credits redeemable for AI inference.
- Contributor-controlled resource limits.
- Secure and transparent operation.

## Current implementation

Version 0.0.1 establishes the initial engineering
foundation:

- Checked FP32 matrix representation.
- Portable CPU matrix multiplication.
- Replaceable computation backend interface.
- Checked integer credit arithmetic.
- Separate model token usage accounting types.
- Automated numerical and boundary tests.

Full transformer inference, distributed execution,
resource metering, the credit ledger and public worker
software are not implemented yet.

## Build

A C++20-compatible compiler, CMake and a suitable
native build tool are required for development.

    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
    cmake --build build
    ctest --test-dir build --output-on-failure

The production worker distribution will not require
users to install development tools.

## Licensing

BrainKoala source code is licensed under the
Apache License, Version 2.0.

See [LICENSE](LICENSE) for the full license text.

Model weights and third-party components are
subject to their respective licenses.

Public worker enrollment and production network
deployment have not yet been authorized.

## Development quality

The repository includes a cross-platform CI matrix
for Linux, macOS and Windows in Debug and Release
configurations.

Configured CI platforms are not claims of verified
runtime compatibility until their tests pass.

See [CONTRIBUTING.md](CONTRIBUTING.md) and
[SECURITY.md](SECURITY.md).

## Project website

https://brainkoala.com

## Aggregate memory management

The core includes checked multidimensional FP32
tensors and shared memory reservation budgets.
See [memory budgeting](docs/memory-budget.md).

Payload accounting is not yet a complete worker
resource limit or contribution settlement system.

## Transformer operations

The portable reference core includes residual
addition, RMS normalization, SiLU, SwiGLU,
stable softmax and Llama-style rotary embeddings.

See [transformer operations](docs/transformer-operations.md)
and [scalable model deployment](docs/model-deployment.md).

Complete language model inference is not implemented yet.

## Attention and session cache

The core includes scaled causal grouped-query attention
and bounded per-session key/value cache storage.

See [attention and cache](docs/attention-and-cache.md).

This is a numerical execution foundation. Full model
inference and distributed recovery remain pending.

## Reference decoder layer

The core includes configurable linear projections
and a Llama-compatible reference decoder layer
with per-session KV-cache rollback.

See [decoder layer](docs/decoder-layer.md).

## Consumer hardware first

Specialized accelerator purchases are not required.
BrainKoala targets existing consumer devices using
portable CPU execution and optional acceleration.

See [consumer hardware](docs/consumer-hardware.md).

## Multi-layer model execution

The reference core supports token embeddings,
configurable decoder-layer partitions, independent
session caches, final normalization and vocabulary
projection.

See [model execution](docs/model-execution.md).

Real pretrained model loading and distributed
network inference remain pending.

## Model weight loading

The reference core supports bounded SafeTensors
metadata parsing and selective FP32, FP16 and BF16
weight decoding.

See [weight loading](docs/weight-loading.md).

Complete pretrained-model execution remains pending.

## Pretrained model partitions

The core includes bounded Llama-compatible model
configuration parsing, complete tensor inventory
validation and selective pretrained partition loading.

See [pretrained model loader](docs/pretrained-model-loader.md).

The real-model integration test compares complete,
incremental and partitioned token-ID inference.
Independent reference validation and natural
language generation remain subsequent milestones.

## Independent token generation

BrainKoala includes deterministic greedy generation,
temperature/top-k/top-p sampling, bounded sessions,
transactional token commits and explicit token usage.

See [token generation](docs/token-generation.md).

Text tokenization and distributed generation remain
separate development milestones.

## Native text tokenization

BrainKoala implements bounded byte-level BPE encoding,
decoding, explicit special-token handling and supported
chat formatting in C++.

See [native text tokenization](docs/tokenizer.md).
