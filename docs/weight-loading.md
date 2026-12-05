# SafeTensors weight loading

BrainKoala's independent reference runtime includes
a selective SafeTensors reader.

Supported weight dtypes:

- F32.
- F16.
- BF16.

All supported weights are decoded to FP32.

The current supported format subset requires
nonempty tensors of positive dimensions within
the existing TensorShape rank limit.

It intentionally rejects unsupported dtypes,
scalar tensors and zero-sized tensors.

## Validation

The reader validates:

- Little-endian header length.
- Maximum 4 MiB JSON header.
- JSON nesting and event count.
- Duplicate object keys.
- Raw NUL bytes in the header.
- Tensor descriptor structure.
- Supported weight dtype.
- Positive checked tensor dimensions.
- Expected payload byte length.
- Complete, nonoverlapping payload coverage.
- String-to-string metadata.
- Requested tensor names and expected shapes.
- Finite decoded floating point values.

The reader does not execute model-provided code.

JSON parsing uses the pinned MIT-licensed
nlohmann/json 3.12.0 dependency.

The upstream header checksum is checked by CMake.

## Selective loading

Only explicitly requested tensor payloads are read.

Outputs and temporary decoding buffers use
the supplied shared MemoryBudget.

Metadata, stream internals and allocator overhead
are not covered by tensor payload accounting.

One reader owns one file stream. Its owner must
serialize access and keep the backing file immutable.

## Integrity and trust

File structure validation is not cryptographic
authentication or proof of model correctness.

The development workflow verifies model files
against pinned upstream revisions and SHA-256
checksums before loading.

Production signed model manifests, authenticated
distribution and immutable shard storage remain
future implementation tasks.

## Current limitations

This component does not implement all SafeTensors
dtypes or the complete Hugging Face model loader.

Complete model configuration validation,
architecture-specific tensor inventory checking,
partition construction, tokenizer and sampling
remain pending.

Real weight loading does not establish that the
model produces correct natural language responses.

Reference:

https://github.com/safetensors/safetensors

https://github.com/nlohmann/json
