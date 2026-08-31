# Greater hidden Case2: current physical-key OJ probes

## Question and scope

The historical 9B OJ probe established this logical identity:

- INT32;
- logical key 9;
- reused SELF;
- changing OTHER is contiguous and has a nonzero row step;
- outside the 9A short-run intersection.

The production Host now partitions that old logical region into several
physical executors.  Local route census proves that constructed shapes can
reach some of them, but it does **not** identify the hidden Case2.  This round
therefore changes no planner threshold, UB layout, transport, computation, or
partitioning.  It only delays one exact physical key in each binary.

## Six exact-selector packages

| selector | physical key | meaning |
|---:|---|---|
| 20 | `INNER_RUN_REUSED_SELF_SINGLE_BUFFER` | nonresident row-pitched single buffer |
| 21 | `INNER_RUN_REUSED_SELF_COMPACT_GATHER` | nonresident compact gather |
| 22 | `INNER_RUN_REUSED_SELF_RESIDENT_GATHER` | resident compact gather |
| 23 | `INNER_RUN_REUSED_SELF_RESIDENT_SINGLE_BUFFER` | resident row-pitched single buffer |
| 25 | `INNER_RUN_REUSED_SELF_RESIDENT_PIPELINE` | resident row-pitched pipeline |
| 27 | `INNER_RUN_REUSED_SELF_CROSS_OUTER` | cross-outer loop interchange |

Selector `0` is the unmodified production baseline.  A selector is a kernel
compile definition, not a Host route override: the Host still chooses its
normal key.  In `RunKey<Key, T>`, an exact INT32 specialization whose `Key`
equals the selector waits for 1000 cycle-counter units immediately before its
normal executor.  No GM address, queue, UB byte, or output value changes.

The delay is inherited from the historical 9B calibration.  On Ascend 910B4,
one matching launch increased Task by about 18.58--21.24 us; the corresponding
OJ hit increased Case2 by about 19.9--22.4 us.  That calibration is the reason
not to invent a new amplification factor for this classification round.

## Build the packages

Run on the official-compatible B4 environment from a committed revision:

```bash
./scripts/package-greater-route-probes.sh \
  --case-dir /path/to/official/case_910b \
  --commit HEAD \
  --expected-soc Ascend910B4 \
  --destination /data/greater-route-probes
```

This produces six upload archives named
`greater-route-key<KEY>-<COMMIT>.zip`.  `ROUTE_PROBE_MATRIX.tsv`, each
`PACKAGE_INFO.txt`, `CMakeCache.txt`, and `build-identity.txt` bind the exact
commit and selector.  Add `--include-baseline` when a fresh no-probe package is
needed in the same build session.  `--keys 20,21` can resume a deliberately
smaller subset in a new destination.

The matrix builder explicitly passes `--int32-tile-elements 0`.  This is not a
zero-sized tile: it selects the current automatic Host policy and exposes the
validated 12160 candidate.  The older single-package script default of 10752
must not silently change the route while this census is being performed.

## OJ submission and interpretation

Use the same source commit for all six packages.  Do not insert an optimization
commit between them.  Prefer this order:

```text
baseline, K20, K21, K22, baseline, K23, K25, K27, baseline
```

The extra baselines are controls for the large OJ machine-state drift already
observed in Cases 1--5.  When submission budget cannot support them, compare
each probe with the closest available baseline and repeat only the apparent
winner.

- A repeatable Case2 increase near 20 us, while unrelated cases follow the
  adjacent baseline, is a strong hit.
- Less than 6 us is a miss at the historical amplification level.
- A 6--12 us increase is ambiguous and must be repeated; do not optimize from
  it.
- A much larger increase can mean multiple matching Greater launches and is
  still a hit, but it does not directly measure the executor's share of the
  original 417 us.

The selectors are mutually exclusive at build time, but the aggregate hidden
Case2 may contain several Greater launches or shapes.  One strong hit identifies
the tested physical key in Case2; several strong hits prove a mixture rather
than invalidating the experiment.  A larger delay delta mainly indicates more
matching launches, not that this executor owns the same fraction of the
original 417 us.  If all six are repeatable misses, the evidence supports a
current fallback outside these new specializations, most plausibly key 9 or
the older reused-SELF pipeline key 10.  Only then should a second, two-package
K9/K10 split be built.

## Stop condition

These archives are attribution probes, not candidate scores.  Never merge a
nonzero selector into a production submission.  After the route is identified,
return the selector to zero and optimize only the winning executor family.
