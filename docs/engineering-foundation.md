# Engineering foundation

## Core

The initial matrix implementation uses checked,
row-major FP32 storage with a per-allocation byte budget.

This is not yet a complete tensor engine or a
process-wide memory budget enforcement mechanism.

## Hardware independence

The ComputeBackend interface separates mathematical
operations from hardware-specific implementations.

The portable CPU implementation is the initial
reference backend. Additional backends require
numerical equivalence and platform-specific tests.

No architecture-specific compiler flags are required
for the initial implementation.

## Accounting

Model tokens and computing credits are different units.

CreditAmount implements checked nonnegative integer
arithmetic. It does not implement a wallet, persistence,
credit issuance, reservations or transaction settlement.

TokenUsage records input and output token counts.
Production counts must originate from validated
inference execution.

No conversion rates are established.

The future authoritative ledger must provide
transactionality, idempotency, durable persistence,
authorization and fraud-resistant work verification.

## Validation

Tests must remain active in Debug and Release builds.

Use deterministic reference calculations before
adding hardware-specific optimizations.

Cross-platform compatibility requires actual builds
and execution on each supported platform.

## Toolchain

The Linux development environment uses an official
Ubuntu container base.

The container base identity and installed package
versions are recorded privately at build time.

Exact package snapshot pinning and independent
reproducibility verification remain future tasks.

No user-facing worker release may require Docker.

## Subsequent memory foundation

See [memory-budget.md](memory-budget.md) for shared
allocation accounting and its current limitations.
