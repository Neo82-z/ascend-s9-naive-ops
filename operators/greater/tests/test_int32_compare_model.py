#!/usr/bin/env python3
"""Pure semantic checks for Greater's experimental INT32 Max/EQ formula.

These checks do not prove that CANN 8.5 accepts the selected AscendC APIs or
that a 910B kernel is correct.  They freeze the full-domain identity used by
the device implementation before that candidate is built on the server.
"""

from __future__ import annotations

import random
import unittest


INT32_MIN = -(1 << 31)
INT32_MAX = (1 << 31) - 1


def max_eq_greater(self_value: int, other_value: int) -> bool:
    """Mirror max(a, b) == a && a != b without narrowing conversions."""
    return max(self_value, other_value) == self_value and (
        self_value != other_value
    )


class Int32MaxEqCompareTest(unittest.TestCase):
    def test_boundary_cross_product(self) -> None:
        values = (
            INT32_MIN,
            INT32_MIN + 1,
            -(1 << 30),
            -(1 << 24) - 1,
            -(1 << 24),
            -1,
            0,
            1,
            (1 << 24) - 1,
            1 << 24,
            (1 << 24) + 1,
            1 << 30,
            INT32_MAX - 1,
            INT32_MAX,
        )
        for self_value in values:
            for other_value in values:
                with self.subTest(
                    self_value=self_value,
                    other_value=other_value,
                ):
                    self.assertEqual(
                        max_eq_greater(self_value, other_value),
                        self_value > other_value,
                    )

    def test_deterministic_random_pairs(self) -> None:
        random_source = random.Random(0x910B)
        for _ in range(100_000):
            self_value = random_source.randint(INT32_MIN, INT32_MAX)
            other_value = random_source.randint(INT32_MIN, INT32_MAX)
            self.assertEqual(
                max_eq_greater(self_value, other_value),
                self_value > other_value,
            )


if __name__ == "__main__":
    unittest.main()
