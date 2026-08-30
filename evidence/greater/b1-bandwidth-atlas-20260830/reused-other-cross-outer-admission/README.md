# Reused-OTHER cross-outer admission

## Diagnosis

The reverse single-period proxy satisfies the existing strict cross-outer
legality and profitability contract, but Host previously required a resident
or compact-gather base key before evaluating that contract.  Reused OTHER has
no reversed compact-gather Host key, so it remained on generic key9.

The production change admits only generic key9 with `otherRowStep == 0` and
`selfRowStep != 0` into the existing cross-outer check.  That check still owns
all dtype, layout, segment, batch, direct-count and profitability gates.

## B1 result

Five-repeat CANN 8.5.0 medians on Ascend910B1:

| proxy | before | after | delta |
|---|---:|---:|---:|
| reused-OTHER single-period cross-outer | key9, 463.70 us | key28, 67.46 us | -396.24 us (-85.45%) |
| reused-SELF control | key27, 41.22 us | key27, 40.42 us | no regression |

The gain is predominantly mandatory changing-period reuse: MTE2 mean falls
from 440.66 us to 21.17 us.  The candidate passed the complete 441/441 large
correctness matrix.

This is a real production cliff removal but is not claimed as hidden Case2:
