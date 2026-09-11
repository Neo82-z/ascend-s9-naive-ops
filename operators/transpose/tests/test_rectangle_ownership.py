"""Independent permutation/coverage oracle for two-axis rectangle ownership."""
import itertools
import math
import unittest

from test_grouped_matrix_model import strides, reference_permute


def rectangles(shape, perm, itemsize, high_tile=32, low_tile=32):
    out = tuple(shape[i] for i in perm)
    if not out or out[-1] * itemsize % 32 or perm[-1] == len(shape) - 1:
        return None
    axis = perm.index(len(shape) - 1)
    others = [i for i in range(len(shape) - 1) if i != axis]
    ins, outs = strides(shape), strides(out)
    result = []
    for outer in itertools.product(*(range(out[i]) for i in others)):
        input_base = sum(c * ins[perm[i]] for i, c in zip(others, outer))
        output_base = sum(c * outs[i] for i, c in zip(others, outer))
        for high in range(0, out[-1], high_tile):
            for low in range(0, out[axis], low_tile):
                pairs = []
                for row in range(high, min(high + high_tile, out[-1])):
                    for col in range(low, min(low + low_tile, out[axis])):
                        pairs.append((input_base + row * ins[perm[-1]] + col,
                                      output_base + col * outs[axis] + row))
                result.append(pairs)
    return result


class RectangleOwnershipTest(unittest.TestCase):
    def verify(self, shape, perm, itemsize):
        tasks = rectangles(shape, perm, itemsize)
        if tasks is None:
            return
        data = list(range(math.prod(shape)))
        actual = [-1] * len(data)
        block_owner = {}
        for task, pairs in enumerate(tasks):
            for source, dest in pairs:
                self.assertEqual(actual[dest], -1)
                actual[dest] = data[source]
                block = dest * itemsize // 32
                self.assertEqual(block_owner.setdefault(block, task), task)
        self.assertEqual(actual, reference_permute(data, shape, perm))

    def test_permutations_and_physical_ownership(self):
        for shape in ((32, 3, 35), (64, 2, 33), (3, 32, 17, 2),
                      (32, 2, 3, 35), (2, 3, 32, 17), (48, 3, 17)):
            for perm in itertools.permutations(range(len(shape))):
                for itemsize in (1, 2, 4):
                    with self.subTest(shape=shape, perm=perm, itemsize=itemsize):
                        self.verify(shape, perm, itemsize)

    def test_unaligned_output_keeps_fallback(self):
        self.assertIsNone(rectangles((33, 2, 65), (2, 1, 0), 2))

    def test_flat_groups_cross_outer_boundaries(self):
        for shape, perm in (((2, 17, 3, 19), (2, 0, 3, 1)),
                            ((5, 33, 7, 17), (0, 2, 3, 1)),
                            ((65, 3, 35), (1, 2, 0))):
            out = tuple(shape[i] for i in perm)
            ins, outs = strides(shape), strides(out)
            data = list(range(math.prod(shape)))
            for itemsize in (1, 2, 4):
                rows, columns = out[-1], out[-2]
                group = 32 // math.gcd(32, rows * itemsize)
                actual = [-1] * len(data)
                owners = {}
                for first in range(0, len(data) // rows, group):
                    for flat in range(first, min(first + group, len(data) // rows)):
                        outer, column = divmod(flat, columns)
                        base = 0
                        for axis in range(len(shape) - 3, -1, -1):
                            outer, coordinate = divmod(outer, out[axis])
                            base += coordinate * ins[perm[axis]]
                        for row in range(rows):
                            dest = flat * rows + row
                            source = base + column + row * ins[perm[-1]]
                            self.assertEqual(actual[dest], -1)
                            actual[dest] = data[source]
                            block = dest * itemsize // 32
                            self.assertEqual(owners.setdefault(block, first), first)
                self.assertEqual(actual, reference_permute(data, shape, perm))


if __name__ == "__main__":
    unittest.main()
