# Compact aligned compute groups

## Contract

This production candidate changes only the INT32 compact-gather executor
(`key21`). Packed GM-to-UB input and packed UB-to-GM output are unchanged.
Instead of materializing the reused row across all 30 period rows and running
one padded flat exact compare, it materializes the smallest row group whose
packed input and bool-output starts are both 32-byte aligned, then reuses that
pattern for the rest of the period.

For the measured `runElements=300` proxy:

- `gcd(300, 32) = 4`, therefore the physical group is eight rows;
- a 30-row period executes as `8 + 8 + 8 + 6` rows;
- the reused pattern and INT32 maximum scratch are separate, so exact compare
  cannot overwrite a pattern needed by a later group;
- the changing input is still loaded as one packed period and the bool result
  is still written as one packed period;
- each changing-input queue slot includes an explicit 63-element Vector tail
  guard, and the Host UB estimate accounts for both guarded slots;
- the existing TilingData payload is reused; no key or public field is added.

The executor-local group state is derived inside the compact path. Unrelated
keys do not carry another persistent Kernel member.

## B1 result

Both builds use the same Ascend 910B1, CANN/ops 8.5.0, 48 AIVs, five profiler
warmups, and five independent single-launch `msprof op` repetitions.

| proxy | production Task | candidate Task | change |
|---|---:|---:|---:|
| INT32 compact gather, run 300 | 86.50 us | 66.34 us | -23.31% |

The stage movement identifies the intended mechanism:

| build | Scalar | MTE2 | Vector | MTE3 |
|---|---:|---:|---:|---:|
| production | 19.282 us | 31.868 us | 60.602 us | 12.045 us |
| candidate | 30.218 us | 35.920 us | 37.913 us | 13.233 us |

Vector drops by 37.4%, more than paying for the extra four aligned group
launches and their Scalar/MTE overlap. The candidate's five Task samples are
`68.06, 67.62, 66.26, 66.94, 66.52 us`; the gain is not a single-run outlier.

## Controls and verification

- the standard correctness matrix passed `335/335`;
- the large correctness matrix passed `441/441`;
- every profiled launch passed its accuracy oracle;
- all target and control profiles covered all 48 requested AIVs;
- installed OPP hashes remained unchanged during profiling;
- a same-window `key9` control was noisy but overlapping: production samples
  ranged `488.40..548.18 us`, candidate samples `496.66..542.16 us`; their
  arithmetic means differ by only about 0.9%, so there is no demonstrated
  unrelated-path regression.

Production baseline: `24ce2b0`.

Code candidate: `a48f33d` (implementation in `0b1ec6f`, state isolation in
`f0a04e2`, guarded queue slots in `a48f33d`).

The raw five-repeat summaries and both correctness logs are retained beside
this file. B4/OJ coverage and performance remain a separate admission gate.
