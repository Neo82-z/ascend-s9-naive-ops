# Exact run-300 MTE2 roofline

The probe reproduces the key21 run-300 input geometry on 48 AIVs:

- 2024 complete periods;
- each period loads one 1200-byte reused SELF row;
- each period loads one contiguous 36000-byte changing rectangle;
- changing VECIN depth two and reused VECIN depth one;
- the same forward quotient period partition as the production executor.

Three CANN 8.5 `msprof op` runs report Task `51.92-52.10 us` and mean
per-AIV MTE2 windows `48.27-49.01 us`. Mean active bandwidth is
`29.95-30.53 GB/s/AIV`, or about `1.44 TB/s` across 48 AIVs.

The probe reads 75,292,800 mandatory input bytes. At the observed aggregate
rate, adding the production 18,216,000 output bytes gives a byte-only lower
bound near 64.6 us. The guarded group-eight Greater path measures 66.68 us.
Thus the current proxy is within roughly 3.3% of the combined mandatory-byte
roofline. This closes raw bandwidth as a source of another 10% win on this
shape unless a design removes GM bytes or changes their cache residency.

Code probe commit: `18351bc`.
