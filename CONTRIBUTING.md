# Contributing to BrainKoala

BrainKoala welcomes contributions toward secure,
portable and efficient distributed AI inference.

## Engineering principles

- Preserve the independent C++ inference runtime.
- Prefer portable interfaces over hardware assumptions.
- Maintain CPU-only execution support.
- Measure performance rather than invent claims.
- Protect user-authorized resource limits.
- Treat external inputs as untrusted.
- Keep model tokens distinct from computing credits.
- Do not introduce arbitrary remote execution.
- Do not commit credentials or private runtime data.

## Development requirements

- C++20-compatible compiler.
- CMake 3.20 or newer.
- Supported native build tool.
- Git.

## Build and test

    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
    cmake --build build --config Release
    ctest --test-dir build -C Release --output-on-failure

All changes must include appropriate tests.

Numerical changes should include reference
calculations and explicitly defined tolerances.

Accounting changes must include overflow,
underflow and consistency tests.

## Pull requests

Explain the purpose, implementation, tests,
compatibility implications and known limitations.

Performance claims must include reproducible
benchmark configurations and measurements.

Third-party dependencies must be reviewed for
security, maintenance and licensing compatibility.

## Licensing

BrainKoala source contributions are intended to
be submitted under Apache License 2.0.

Third-party code and model artifacts must retain
their applicable licenses and notices.
