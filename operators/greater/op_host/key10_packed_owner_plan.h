#ifndef GREATER_KEY10_PACKED_OWNER_PLAN_H
#define GREATER_KEY10_PACKED_OWNER_PLAN_H

#include "greater_tiling.h"

#ifndef GREATER_PACKED_INLINE
#define GREATER_PACKED_INLINE inline
#define GREATER_PACKED_UNDEF_INLINE
#endif

// Pure integer planner, shared by the device admission and native CPU checks.
// No new tiling key/ABI: the original Host/core ownership remains the control.
namespace greater_packed_owner {
constexpr uint32_t COMPUTE_ELEMENTS = 4096;
constexpr uint64_t UB_LIMIT = 184ULL * 1024ULL; // CANN 8.5 / dav-c220 explicit UB

GREATER_PACKED_INLINE uint32_t Align(uint32_t n, uint32_t alignment)
{ return (n + alignment - 1U) / alignment * alignment; }

struct Plan {
    uint32_t row = 0;
    uint32_t group = 0;
    uint32_t span = 0;
    uint32_t phaseStep = 0;
    uint32_t templateElements = 0;
    uint32_t indexElements = 0;
    uint32_t rawElements = 0;
    uint32_t panelRows = 0;
    uint32_t capacity = 0;
    uint32_t input0Elements = 0;
    uint32_t multiplier = 0;
    uint32_t shift = 0;
    uint64_t bytes = 0;
};

// Fixed arrays plus two INT32 transport slots. U8 output owns the consumed
// input slot until MTE3 completes; there is no separate output allocation.
GREATER_PACKED_INLINE uint64_t FixedBytes(const Plan &p)
{
    return 4ULL * p.rawElements + 4ULL * p.templateElements +
        4ULL * COMPUTE_ELEMENTS + Align(COMPUTE_ELEMENTS / 8U, 32U) + 256U;
}
GREATER_PACKED_INLINE uint64_t ResourceBytes(const Plan &p, uint32_t rows)
{
    const uint32_t capacity = Align(rows * p.row, 64U);
    const uint32_t input0 = capacity > p.indexElements ? capacity : p.indexElements;
    return FixedBytes(p) + 4ULL * input0 + 4ULL * capacity;
}

GREATER_PACKED_INLINE bool ExactReciprocal(uint32_t divisor, uint32_t count,
    uint32_t &multiplier, uint32_t &shift)
{
    if (divisor == 0 || count == 0) { return false; }
    // scale >= divisor*count, m = ceil(scale/divisor). For 0 <= i < count,
    // 0 <= i*m/scale - i/divisor < 1/divisor, so floor is exact. Reject any
    // product that could overflow the signed INT32 vector Muls intermediate.
    const uint64_t bound = static_cast<uint64_t>(divisor) * count;
    uint64_t scale = 1;
    shift = 0;
    while (scale < bound && shift < 30U) { scale <<= 1U; ++shift; }
    if (scale < bound) { return false; }
    const uint64_t m = (scale + divisor - 1U) / divisor;
    if (m > 0x7fffffffULL || static_cast<uint64_t>(count - 1U) * m > 0x7fffffffULL) {
        return false;
    }
    multiplier = static_cast<uint32_t>(m);
    return true;
}

GREATER_PACKED_INLINE bool MakePlan(const BroadcastTiling &t, uint64_t key,
    bool int32, Plan &p, uint64_t availableUb = UB_LIMIT)
{
    p = Plan{};
    if (!int32 || key != 10 || t.totalElements == 0 || t.segmentCount != 1 ||
        t.selfMode != 1 || t.otherMode != 1 || t.selfRowStep != 0 ||
        t.runElements < 32 || t.runElements >= t.tileElements ||
        t.otherRowStep != t.runElements || t.tileElements % 64U != 0 ||
        t.batchRows < 2 || t.batchRows >= t.periodRows ||
        t.periodRows == 0 || t.rowCount == 0 || t.rowCount % t.periodRows != 0 ||
        t.totalElements % t.runElements != 0 ||
        t.totalElements / t.runElements != t.rowCount) { return false; }
    const uint64_t budget = availableUb < UB_LIMIT ? availableUb : UB_LIMIT;
    // Bound all later 32-bit sizes BEFORE narrowing. This is a resource
    // limit, not a hidden-shape gate. R>=32 also bounds reciprocal setup work.
    if (t.runElements > budget / 4U) { return false; }
    p.row = static_cast<uint32_t>(t.runElements);
    p.group = (p.row & 1U) ? 8U : (p.row & 2U) ? 4U : (p.row & 4U) ? 2U : 1U;
    const uint64_t span = static_cast<uint64_t>(p.row) * p.group;
    if (span + COMPUTE_ELEMENTS + 63U > budget / 4U) { return false; }
    p.span = static_cast<uint32_t>(span);
    p.phaseStep = COMPUTE_ELEMENTS % p.span;
    p.templateElements = Align(p.span + COMPUTE_ELEMENTS, 64U);
    p.indexElements = Align(p.span, 64U);
    p.rawElements = Align(p.row, 8U);
    const uint64_t fixed = FixedBytes(p);
    if (fixed >= budget) { return false; }
    const uint64_t slots = budget - fixed;
    // Solve max(C,indexElements)+C <= slots/4 directly. C is aligned to
    // 64 elements. This replaces the per-core decrement/search loop.
    uint64_t maxCapacity;
    if (slots >= 8ULL * p.indexElements) {
        maxCapacity = slots / 8U;
    } else {
        if (slots <= 4ULL * p.indexElements) { return false; }
        maxCapacity = (slots - 4ULL * p.indexElements) / 4U;
    }
    maxCapacity = maxCapacity / 64U * 64U;
    uint32_t rows = static_cast<uint32_t>(maxCapacity / p.row);
    if (rows > t.periodRows) { rows = static_cast<uint32_t>(t.periodRows); }
    if (rows < t.batchRows) { return false; }
    if (!ExactReciprocal(p.row, p.indexElements, p.multiplier, p.shift)) { return false; }
    p.panelRows = rows;
    p.capacity = Align(rows * p.row, 64U);
    p.input0Elements = p.capacity > p.indexElements ? p.capacity : p.indexElements;
    p.bytes = ResourceBytes(p, rows);
    return true;
}

// Both offsets are multiples of 8 INT32 elements: the template period is
// lcm(R,8), while compute offsets advance by 4096. Thus arbitrary odd R does
// not produce an unaligned Vector source. The extra 4096 elements permit a
// single contiguous Max across the template wrap; no per-chunk Gather.
GREATER_PACKED_INLINE uint32_t AdvancePhase(const Plan &p, uint32_t phase)
{
    phase += p.phaseStep;
    return phase >= p.span ? phase - p.span : phase;
}
} // namespace greater_packed_owner

#ifdef GREATER_PACKED_UNDEF_INLINE
#undef GREATER_PACKED_INLINE
#undef GREATER_PACKED_UNDEF_INLINE
#endif
#endif
