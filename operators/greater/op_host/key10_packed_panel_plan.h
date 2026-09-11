#ifndef GREATER_KEY10_PACKED_PANEL_PLAN_H
#define GREATER_KEY10_PACKED_PANEL_PLAN_H

#include "greater_tiling.h"

#ifndef GREATER_PACKED_INLINE
#define GREATER_PACKED_INLINE inline
#define GREATER_PACKED_UNDEF_INLINE
#endif

// Pure integer planner, shared by the device admission and native CPU checks.
// No new tiling key/ABI: the original Host/core ownership remains the control.
namespace greater_packed_panel {
constexpr uint32_t COMPUTE_ELEMENTS = 2048;
constexpr uint64_t UB_LIMIT = 184ULL * 1024ULL; // CANN 8.5 / dav-c220 explicit UB

GREATER_PACKED_INLINE uint32_t Align(uint32_t n, uint32_t alignment)
{ return (n + alignment - 1U) / alignment * alignment; }

GREATER_PACKED_INLINE uint32_t Gcd(uint32_t a, uint32_t b)
{
    while (b != 0) { const uint32_t next = a % b; a = b; b = next; }
    return a;
}

struct Plan {
    uint32_t row = 0;
    uint32_t group = 0;
    uint32_t span = 0;
    uint32_t phaseStep = 0;
    uint32_t templateElements = 0;
    uint32_t rawElements = 0;
    uint32_t panelRows = 0;
    uint32_t capacity = 0;
    uint32_t input0Elements = 0;
    uint32_t multiplier = 0;
    uint32_t shift = 0;
    uint64_t bytes = 0;
};

GREATER_PACKED_INLINE uint64_t ResourceBytes(const Plan &p, uint32_t rows)
{
    const uint32_t capacity = Align(rows * p.row, 64U);
    const uint32_t input0 = capacity > p.templateElements ? capacity : p.templateElements;
    // raw + cyclic reused template + changing[0] + changing[1] + ONE U8
    // output panel + 2048-element extrema/half scratch + packed mask + zero.
    // Gather indices alias changing[0]; quotient aliases the dead template
    // during period preparation. Neither is a persistent extra allocation.
    return 4ULL * p.rawElements + 4ULL * p.templateElements +
        4ULL * input0 + 5ULL * capacity + 4ULL * COMPUTE_ELEMENTS +
        Align(COMPUTE_ELEMENTS / 8U, 32U) + 256U;
}

GREATER_PACKED_INLINE bool ExactReciprocal(uint32_t divisor, uint32_t count,
    uint32_t &multiplier, uint32_t &shift)
{
    for (uint32_t bits = 1; bits < 31U; ++bits) {
        const uint64_t scale = uint64_t{1} << bits;
        const uint64_t m = (scale + divisor - 1U) / divisor;
        if (static_cast<uint64_t>(count - 1U) * m > 0x7fffffffULL) { continue; }
        bool exact = true;
        // Lower endpoints cannot underestimate floor(i/divisor), because
        // m >= 2^bits/divisor. Check each interval's largest numerator to
        // rule out overestimation; all vector products stay in signed INT32.
        for (uint32_t q = 0; q <= (count - 1U) / divisor; ++q) {
            const uint32_t upper = (q + 1U) * divisor - 1U;
            const uint32_t end = upper < count ? upper : count - 1U;
            if ((static_cast<uint64_t>(end) * m >> bits) != q) { exact = false; break; }
        }
        if (exact) { multiplier = static_cast<uint32_t>(m); shift = bits; return true; }
    }
    return false;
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
    p.group = 8U / Gcd(p.row, 8U);
    const uint64_t span = static_cast<uint64_t>(p.row) * p.group;
    if (span + COMPUTE_ELEMENTS + 63U > budget / 4U) { return false; }
    p.span = static_cast<uint32_t>(span);
    p.phaseStep = COMPUTE_ELEMENTS % p.span;
    p.templateElements = Align(p.span + COMPUTE_ELEMENTS, 64U);
    p.rawElements = Align(p.row, 8U);
    // 9 bytes/element is a lower bound (two INT32 inputs and U8 output).
    // It bounds the search and rows*R arithmetic; exact aligned ledger wins.
    uint32_t rows = static_cast<uint32_t>(budget / (9ULL * p.row));
    if (rows > t.periodRows) { rows = static_cast<uint32_t>(t.periodRows); }
    while (rows != 0 && ResourceBytes(p, rows) > budget) { --rows; }
    if (rows < t.batchRows) { return false; } // never shrink original transport capacity
    if (!ExactReciprocal(p.row, p.templateElements, p.multiplier, p.shift)) { return false; }
    p.panelRows = rows;
    p.capacity = Align(rows * p.row, 64U);
    p.input0Elements = p.capacity > p.templateElements ? p.capacity : p.templateElements;
    p.bytes = ResourceBytes(p, rows);
    return true;
}

// Both offsets are multiples of 8 INT32 elements: the template period is
// lcm(R,8), while compute offsets advance by 2048. Thus arbitrary odd R does
// not produce an unaligned Vector source. The extra 2048 elements permit a
// single contiguous Max across the template wrap; no per-chunk Gather.
GREATER_PACKED_INLINE uint32_t AdvancePhase(const Plan &p, uint32_t phase)
{
    phase += p.phaseStep;
    return phase >= p.span ? phase - p.span : phase;
}
} // namespace greater_packed_panel

#ifdef GREATER_PACKED_UNDEF_INLINE
#undef GREATER_PACKED_INLINE
#undef GREATER_PACKED_UNDEF_INLINE
#endif
#endif
