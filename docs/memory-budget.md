# Aggregate memory accounting

BrainKoala provides a thread-safe shared MemoryBudget
with move-only RAII reservation leases.

Tensor and Matrix payload allocations can share
one budget. Reservation occurs before allocation.

If an allocation fails, the lease is released during
exception unwinding. Tensor payload storage is
destroyed before its lease is released.

The budget reports its limit, current reservations,
and peak reservations.

Tensor storage is contiguous row-major IEEE FP32.
Ranks one through eight are supported.
Dimensions, byte counts and indices are checked.

The legacy per-allocation Matrix and matmul
overloads remain available for compatibility.
Production execution must pass the same shared
budget to all related tensor allocations.

## Limitations

This tracks reserved tensor payload bytes, not
complete process memory, allocator overhead,
GPU driver allocations, or operating-system RSS.

The budget is fixed for its lifetime. Dynamic
contributor limits and OS-specific enforcement
require additional resource management components.

These statistics are not independently verified
work receipts and must not directly issue credits.

No production contribution rate is established.
