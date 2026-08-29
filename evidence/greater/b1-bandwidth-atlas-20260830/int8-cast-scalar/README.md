# INT8 cast-and-compare scalar path

## Contract

INT8 values are exactly representable as half. Scalar broadcasts therefore do
not need an INT8 tensor filled by per-element Scalar `SetValue`. The accepted
executor:

1. loads only the contiguous INT8 operand;
2. casts that operand to half in UB;
3. converts the register scalar to half;
4. emits half `vcmpvs_lt` or `vcmpvs_gt`;
5. materializes the packed predicate through the existing Select/Cast epilogue.

The scalar-side input queue is not initialized. Existing BF16/FP16/FP32,
non-scalar INT8 and INT32 paths retain their prior contracts.

## CANN 8.5 lowering detail

The CANN 8.5 high-level `CompareScalar` wrapper failed to preserve the UB
address-space type for the cast-produced half tensor in this dependent context.
The implementation uses the same half `vcmpvs` count-mode geometry directly,
including 252-repeat chunking. Explicit `PIPE_V` barriers are required around
the raw intrinsic because the compiler can no longer infer the
`Cast -> vcmpvs -> Select` dependency.

A rejected no-barrier build measured 16.12 us but intermittently produced an
all-false row in the two-sided `(32,1) > (1,64)` test. The accepted barrier
build is deterministic and is the only result recorded as a candidate.

## B1 results

All profiles use CANN 8.5.0, five profiler warmups and three independent
launches.

| proxy | baseline | accepted candidate | change |
|---|---:|---:|---:|
| INT8 scalar `(2024,3000) > ()` | 511.13 us | 16.60 us | -96.75% |
| BF16 scalar control | 23.30 us | 24.60 us | control |
| INT8 dense control | 19.58 us | 19.64 us | control |

The INT8 scalar stage means changed from approximately 500 us to 3.85 us.
The accepted candidate passed the 335-case standard matrix and the 441-case
large matrix, including both scalar sides, two-sided broadcasting, INT8 extrema
and boundary lengths.

Code candidate: `0b6af34`.
