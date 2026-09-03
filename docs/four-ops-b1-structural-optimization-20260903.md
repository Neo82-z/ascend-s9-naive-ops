# Four-operator B1 structural optimization ledger

Date: 2026-09-03

This round deliberately stops optimizing Concat and concentrates on the two
remaining large-score operators, IndexAdd and Transpose, while carrying the
new SquareSumV1 key-1 result to a B4/OJ gate.  The development machine is an
Ascend 910B1 with 64 GiB HBM, driver 25.5.1 and the strict CANN 8.5.0
toolchain.  Every percentage below is a paired B1 proxy result and is **not**
claimed as an OJ or 910B4 percentage.

The physical design rules come from two complementary sources:

- the CANN 8.5 Ascend C memory-access best-practice pages, especially large
  transfers, 512-byte GM windows, 2-D DataCopy and UB bank phase;
- the organizer/developer article on cross-core partition and L2 reuse:
  <https://www.hiascend.com/developer/blog/details/02200223658291993472>.

The second source is treated as a first-class constraint, not an optional
cache hint: a planner must describe which cores touch which physical windows,
in what order, and which data is expected to survive in L2.  This round first
fixes clearly wrong transaction geometry; explicit L2 policy remains a later
experiment because no result below depends on an unmeasured cache claim.

Raw paired numbers are in
[`four-ops-b1-structural-ab-20260903.csv`](data/four-ops-b1-structural-ab-20260903.csv).

## OJ state before this round

| Operator | Best/current useful score | Interpretation |
|---|---:|---|
| Concat | 892.05 us | Case5 is fixed; further work is frozen. |
| IndexAdd | 92,788.26 us production baseline | Case2 and Case5 remain dominant. |
| IndexAdd source-owned atomic | 145,844.43 us | Rejected: Case5 grew from about 50.2 ms to 103.3 ms. |
| Transpose | 48,953.48 us | Case3 17.1 ms and Case5 28.8 ms are the cliffs. |
| SquareSumV1 | 24,292.77 us | Case4 20.68 ms and Case5 3.15 ms remain. |

The source-owned IndexAdd path remains compiled for research but current Host
routing sets `useSourceOwned=false`.  B1 made collision-sensitive atomics look
cheap; the OJ result proved that its hidden duplicate distribution or B4
contention made that ownership graph unacceptable.

## 1. IndexAdd: price resident metadata against the tile it displaces

Commits:

- `746995e` -- stream long low-precision index tiles;
- `90b028c` -- select streaming only when it enlarges the data rectangle.

The destination-owned executor used to keep the complete INT32 index in UB.
For a long index, that apparently useful reuse can consume nearly all UB and
force every AIV to scan the same index once for each very small destination
tile.  The new key 3 caps the resident index slot at 16 KiB and spends the
released UB on `tileAxisElements`/`tileInnerElements`.

The Host constructs both plans and chooses the streamed plan only when the
resident plan is illegal or the data tile becomes strictly larger.  It keeps
destination ownership and original item order for FP16/BF16, unlike the
rejected source-owned atomic route.

Representative results:

| Dtype | Baseline | Candidate | Change |
|---|---:|---:|---:|
| FP16 | 3888.04 us | 1008.70 us | -74.1% |
| INT8 | 6359.22 us | 1455.54 us | -77.1% |

Correctness passed the public 30-case matrix and 15 long-index stress cases
across FP16, BF16, FP32, INT32 and INT8.

## 2. SquareSumV1 key 1: batch the physical prefix rows

Commit: `65d708e`.

The flat-inner general reduction already used `DataCopyPad`, but it invoked a
complete queue/MTE/Vector lifecycle for every prefix row.  Therefore “uses a
DMA API” was not equivalent to “forms a large physical transfer.”  The new
path fills spare UB with multiple equal-stride prefix rows, describes them in
one 2-D MTE2 transfer, squares the packed rectangle, and performs a flat RA
reduction per row batch.

For FP16 `[32,512,1024]`, axes `(0,2)`, Task fell from 253.44 us to 52.34 us
(-79.3%).  Mean MTE2 active bandwidth rose from 6.87 GB/s to 49.45 GB/s;
mean Scalar time fell from 80.94 us to 9.09 us.  This is direct evidence that
the prior bottleneck was transaction geometry and lifecycle overhead, not the
arithmetic itself.

The public/expanded matrix passes 33/33.  Long FP16, FP32 and BF16 cases pass
the official tolerance.

## 3. Transpose key 2: ownership follows 32-byte blocks, not logical rows

Commits:

- `c870728` -- parallelize aligned groups of short output rows;
- `9628bb0` -- flatten ownership across unaligned matrix batches;
- `c9935a6` -- grow each matrix tensor slot from 47 KiB to 94 KiB.

The previous planner serialized a complete matrix to one AIV whenever one
transposed output row was not 32-byte aligned.  That protected correctness but
confused logical-row ownership with physical-block ownership.  The new plan
assigns the minimum consecutive row group whose total bytes are 32-byte
aligned.  If a matrix boundary is also unaligned, ownership is flattened over
`[batch, output-row]` so the same AIV owns both sides of a shared block.

FP16 `[4097,8192]^T` improved from 5845.22 us at blockDim 1 to 154.34 us at
blockDim 48 (-97.4%).  The final 94 KiB input and output slots plus a 1 KiB
address table consume 189 KiB of the 192 KiB AIV UB, leaving 3 KiB.  The
expanded exact matrix passes 24/24 in addition to the public 28/28.

## 4. Transpose key 1: replace Scalar GM reads with MTE2 + UB Gather

Commit: `c5a90de`.

Key 1 has no input-contiguous output suffix.  The old generic kernel decoded
each output element and executed one Scalar `GlobalTensor::GetValue`, then one
UB `SetValue`.  The final output axis nevertheless always follows a constant
input stride.  The new executor therefore:

1. issues one 2-D `DataCopyPad` whose blocks contain one element;
2. pads every element to a 32-byte UB slot;
3. uses a precomputed byte-offset vector and UB `Gather` to compact the row;
4. emits one contiguous MTE3 write.

CANN 8.5 Gather offsets are byte offsets.  The offset table is generated as
signed INT32 because CANN 8.5 `Muls` rejects UINT32, then reinterpreted as
UINT32 without another allocation or copy.  INT8 retains the old path because
the CANN 8.5 A2 Gather interface does not support that dtype.

On `[16,257,64,65]`, permutation `(2,0,3,1)`, FP16 Task fell from
37,134.74 us to 1,341.20 us (-96.4%).  Per-core Scalar time fell from
35,399.36 us to 289.98 us; the candidate is now physically MTE2 dominated at
1,181.51 us.  The public matrix passes 28/28, nine larger key-1 cases are
bit-exact, and an additional 17-million-element case is bit-exact.

## 5. Transpose key 3: group contiguous suffix runs

Commit: `b8d7bfb`.

Key 3 already copied contiguous input suffixes, but allocated, copied, wrote
and freed one suffix run at a time.  Consecutive runs inside the immediately
enclosing output axis have a constant GM stride.  If one run is 32-byte
aligned, the new executor fills a 191 KiB slot with as many complete runs as
possible, uses one 2-D MTE2 descriptor, and writes the packed output with one
MTE3.  Unaligned or oversized runs use the exact contiguous fallback.

For INT8 `[1024,1024,128]`, permutation `(1,0,2)`, Task fell from 7734.72 us
to 212.32 us (-97.3%).  Mean active bandwidth changed as follows:

| Stage | Baseline | Candidate |
|---|---:|---:|
| MTE2 | 0.90 GB/s | 18.78 GB/s |
| MTE3 | 1.03 GB/s | 79.25 GB/s |

Twelve aligned/unaligned, rank-3/rank-4 cases across FP16, FP32, INT32 and
INT8 are bit-exact; the combined package also passes the public 28/28 matrix.

## B4/OJ validation order

These commits are deliberately independent attribution points even though the
current branch contains all of them.

1. Build/submit `b8d7bfb` first.  It contains every accepted candidate and is
   the best chance of removing both Transpose cliffs in one OJ use.
2. If attribution is needed, submit `c5a90de` to isolate key 1 from the later
   key-3 grouping.  Key-2 improvements are already in its ancestry.
3. Build `65d708e` for SquareSumV1 and `90b028c` for IndexAdd as separate
   operator packages.  Their OJ results do not require Transpose commits.
4. Never package `4205d88` alone as production IndexAdd; it is the rejected
   source-owned atomic design.

Every B4 package must be rebuilt from an empty operator-specific build tree
with GCC 10 and must pass the embedded-source identity audit before upload.

## B4 packaging and smoke verification

The three candidates were subsequently rebuilt on Ascend 910B4 under
EulerOS, CANN 8.5.0 and GCC 10.3.0.  Each package passed the embedded-kernel
source identity gate.  IndexAdd passed 30/30, SquareSumV1 passed 33/33 and
Transpose passed 28/28 on B4.

The same large Transpose proxies were also profiled against the previously
installed B4 baseline:

| Path | Baseline | `b8d7bfb` | Change | blockDim |
|---|---:|---:|---:|---:|
| key1 strided rows, FP16 | 45,900.82 us | 2,548.33 us | -94.45% | 40 -> 40 |
| key2 unaligned matrix rows, FP16 | 6,111.12 us | 271.17 us | -95.56% | 1 -> 40 |
| key3 suffix run groups, INT8 | 9,729.77 us | 603.57 us | -93.80% | 40 -> 40 |

These measurements close the B1/B4 transfer risk for the mechanism: all
three structural effects remain large on the 40-AIV, 96 MiB-L2 B4.  They do
not reveal the hidden shapes, so only OJ can determine score coverage.

Final package SHA-256 values:

| Package | SHA-256 |
|---|---|
| `index_add-streamed-index-90b028c-b4.zip` | `0a606711adb77041fa64065fe77cfe80801096ba924bf4b1a9fff1fdea70459c` |
| `square_sum-prefix-batch-65d708e-b4.zip` | `ecacadb03a986d57bd92bb9fa935119b37ae42dccbb2223d29e82c4a81b490aa` |
| `transpose-physical-keys123-b8d7bfb-b4.zip` | `cbf45701e0f1318888f3a01a05b09e818a85f328aef93db09747ceba40692692` |

Raw B4 A/B values are in
[`four-ops-b4-package-smoke-20260903.csv`](data/four-ops-b4-package-smoke-20260903.csv).

## Lessons to carry back to Greater

This round changes the Greater priority order in a concrete way:

1. **Physical ownership first.**  A logical row is not the minimum safe unit.
   Use `32 / gcd(32, rowBytes)` for correctness ownership and flatten across
   logical domains when a boundary shares a data block.
2. **Count descriptors and their blocks separately.**  One 2-D API can still
   mean many 400-byte requests.  The cost model needs block bytes, block count,
   stride, 512-byte window and per-core request order.
3. **Resident metadata has an opportunity cost.**  Index/LUT/reused-row bytes
   should be charged for the smaller data tile and extra rescans they cause.
4. **Batch equal-stride physical work before adding pipeline complexity.**
   SquareSum and Transpose gained orders of magnitude by changing descriptor
   geometry before double buffering or L2 hints.
5. **Separate 32-byte ownership from 512-byte throughput.**  The former avoids
   races; the latter controls request serialization and L2 behavior.  Greater
   still needs the article-guided per-core 512-byte window census.
6. **L2 reuse is next only when reuse is explicit.**  A future Greater plan
   should state which reused operand remains cacheable and which streaming
   operand bypasses or partitions L2.  No cache-mode change should be kept
   without L2 counters and Task improvement on B4.

The transferable conclusion is not “use a larger tile.”  It is that the Host
must lower logical work into a physical plan containing ownership unit,
transaction geometry, UB opportunity cost, cross-core phase and intended L2
lifetime.
