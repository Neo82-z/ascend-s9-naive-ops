# B1 40-AIV phased quotient transport stop

## Question

The resident Case2 proxy has real same-order 512-byte changing-input window
overlap.  Earlier round-robin removed overlap but repeatedly reloaded resident
SELF rows, while reversing half the cores lost forward-stream bandwidth.
Commit `6645350` keeps every quotient-owned period, row load, queue depth and
forward segment unchanged, but circularly rotates each existing per-domain
segment once.

An offline search selected two phases per AIV.  In the phase-synchronous static
model it changes:

| metric | quotient | phased quotient |
|---|---:|---:|
| collided 512B window visits | 10041 | 3350 |
| exact duplicate starts | 357 | 94 |

## B1 wall result

Both variants use 40 AIVs, the same 2048 periods, 32 reused domains, 64
periods per domain, one resident 400-byte SELF load per quotient segment and
the same double-buffered 12000-byte changing transfers.  Five interleaved
runs use 100 warmups and 2000 timed launches each.

| repeat | quotient (us) | phased quotient (us) |
|---:|---:|---:|
| 1 | 9.21693 | 10.9601 |
| 2 | 9.34024 | 10.9308 |
| 3 | 9.25972 | 10.9778 |
| 4 | 9.28885 | 10.9578 |
| 5 | 9.31670 | 10.9556 |
| median | **9.28885** | **10.9578** |

The candidate regresses wall time by 17.97% despite removing roughly two
thirds of the static collision score.  The one-wrap access order and dynamic
phase traversal destroy more forward-stream efficiency than the collision
reduction recovers.

## Decision

Reject and revert.  Keep monotonic quotient order.  A future 512-byte planner
must preserve the physical forward stream; a lower static collision census is
not itself an admission metric.

Build artifacts remain on the B1 host under
`/data/ma-user/window-phase40/`.
