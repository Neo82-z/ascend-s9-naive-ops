# INT32 zero-stride cross-period pipeline on Ascend 910B4

## Outcome

Commit `e4217fa9ce4847c62e55b5f417fd8f52278c62f5` is the packaged version. It extends the INT32 reused-row zero-stride path with a cross-period MTE2 pipeline: the changing input uses a depth-2 queue, while the reused row and VECOUT remain single-buffered. The next period's changing rectangle is prefetched before computing the current period, so removing `BroadcastRows` no longer leaves every period behind a serial MTE2 wait.

The routing is deliberately narrow and keeps the previous path as fallback. It requires exact INT32, one reused side, one segment, a legal direct strided Min/Max row pitch, a full-period batch, at least two period chunks per core, and a Host-side UB estimate that fits the actual queue layout.

## B4 profile result

All task times below are medians of five single-launch `msprof` repeats on Ascend 910B4 V1, CANN/910B ops 8.5.0, driver 25.5.1, 40 AIVs.

| Direction | Original key9 | Zero-stride key9 | Cross-period key10/11 | Incremental gain | Total gain |
|---|---:|---:|---:|---:|---:|
| reused SELF | 123.622 us | 117.862 us | 112.982 us | -4.14% | -8.61% |
| reused OTHER | 123.262 us | 119.782 us | 112.262 us | -6.28% | -8.92% |

These public proxy shapes do not yet reach a 10% end-to-end reduction, but the new pipeline adds a real 4.1–6.3% on top of the earlier zero-stride compute optimization. The increased aggregate MTE2 active-time counter is compatible with overlap and a longer batched activity window; the decisive task duration falls in both directions.

## Verification

- Final clean build: commit `e4217fa`, CANN 8.5.0, `Ascend-cann-910b-ops` 8.5.0, target `ascend910b`.
- Correctness matrix: 432/432 passed on B4.
- Added large INT32 reused-OTHER and reused-SELF cases both passed and selected keys 11 and 10 respectively.
- The organizer directory available on this machine exposed one runnable official case; it passed at 3.76 us. This is not represented as a five-case OJ result.
- Archive sources equal the clean staged sources; the RUN's embedded `greater.cpp` equals the repository kernel byte-for-byte.
- RUN contains one Greater source plus the expected five JSON and five object kernel entries.

The strict packaging controller successfully built the final RUN but could not rebuild the organizer's PyTorch wrapper because the server exposes GCC 7.3 while that PyTorch requires GCC 9 or newer. Packaging was therefore completed from the same clean worktree and final RUN, followed by the controller's equivalent source, RUN, archive-layout, embedded-source, and SHA-256 checks. See `package/validation.txt`.

## Files

- `profile/profile-summary-medians.csv`: five-repeat B4 profile medians.
- `ab-summary.csv`: comparison with the original and first zero-stride versions.
- `build/`: exact build identity and source/RUN hashes.
- `correctness/`: final 432-case correctness evidence.
- `official/`: the single organizer case exposed by the local runner.
- `package/`: staging manifest and archive validation record.
- Submission archive: `../../../submissions/greater-e4217fa-cross-period.zip` (not tracked by Git).
