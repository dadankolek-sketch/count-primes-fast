"""Tests for the prime counter.

Covers the known values of pi(x), every edge case the contract names, agreement
with an independent segmented reference at both ends of the input domain, the
order and duplication rules of a batch, and the file-handling contract.
"""

import os
import random
import subprocess
import sys
import tempfile
import unittest
from math import isqrt

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

import main as primes  # noqa: E402

TOP = 999_999_999_999


def reference(a, b):
    """Independent reference: plain segmented sieve, no cost model, no Miller-Rabin."""
    if b < 2:
        return 0
    a = max(a, 1)
    n = isqrt(b)
    s = bytearray(b"\x01") * (n + 1)
    s[0] = s[1] = 0
    for i in range(2, isqrt(n) + 1):
        if s[i]:
            s[i * i::i] = b"\x00" * ((n - i * i) // i + 1)
    seg = bytearray(b"\x01") * (b - a + 1)
    for p in (i for i in range(2, n + 1) if s[i]):
        start = max(p * p, (a + p - 1) // p * p)
        if start > b:
            continue
        seg[start - a::p] = b"\x00" * ((b - start) // p + 1)
    if a == 1:
        seg[0] = 0
    return seg.count(1)


class KnownValues(unittest.TestCase):
    def test_pi_of_powers_of_ten(self):
        want = {10: 4, 100: 25, 1000: 168, 10000: 1229, 100000: 9592, 1000000: 78498}
        self.assertEqual(primes.solve([(1, k) for k in want]), list(want.values()))

    def test_one_trillion_window(self):
        self.assertEqual(primes.count_primes(TOP - 999_999, TOP), 36400)

    def test_largest_prime_below_one_trillion(self):
        self.assertEqual(primes.solve([(999999999989, 999999999989),
                                       (999999999990, TOP)]), [1, 0])

    def test_longest_gap_below_one_trillion(self):
        # 539 composites after 738,832,927,927
        self.assertEqual(primes.solve([(738832927928, 738832928466),
                                       (738832927927, 738832928467)]), [0, 2])

    def test_squares_and_products_of_large_primes(self):
        self.assertEqual(primes.solve([(999983 * 999983, 999983 * 999983),
                                       (999959 * 999961, 999959 * 999961)]), [0, 0])


class Edges(unittest.TestCase):
    def test_small_ranges(self):
        self.assertEqual(primes.solve([(1, 1), (2, 2), (3, 3), (4, 4), (1, 2), (1, 3)]),
                         [0, 1, 1, 0, 1, 2])

    def test_one_is_not_prime(self):
        self.assertEqual(primes.count_primes(1, 1), 0)

    def test_whole_domain_start(self):
        self.assertEqual(primes.count_primes(1, 2), 1)

    def test_single_composites_at_the_top(self):
        for n in (999_999_000_000, 999_999_999_998, 999_999_999_999):
            self.assertEqual(primes.count_primes(n, n), 0, n)

    def test_empty_batch(self):
        self.assertEqual(primes.solve([]), [])


class Batch(unittest.TestCase):
    def test_order_is_preserved(self):
        ranges = [(900000, 1000000), (1, 1000), (500000, 500100), (2, 2)]
        self.assertEqual(primes.solve(ranges),
                         [reference(a, b) for a, b in ranges])

    def test_duplicates_and_nesting(self):
        ranges = [(TOP - 999_999, TOP), (1, 1000000), (500, 600), (500, 600),
                  (TOP - 999_999, TOP), (999999999989, 999999999989)]
        got = primes.solve(ranges)
        self.assertEqual(got[0], got[4])
        self.assertEqual(got[2], got[3])
        self.assertEqual(got[1], 78498)
        self.assertEqual(got[5], 1)
        self.assertEqual(got[2], reference(500, 600))

    def test_full_contract_batch(self):
        # three million numbers, the contract's maximum
        ranges = [(10**11 + 7 * k, 10**11 + 7 * k + 999_999) for k in range(3)]
        self.assertEqual(primes.solve(ranges), [reference(a, b) for a, b in ranges])


class Reference(unittest.TestCase):
    def test_random_ranges_against_reference(self):
        rng = random.Random(20261212)
        ranges = []
        for _ in range(120):
            a = rng.randint(1, 2_000_000)
            ranges.append((a, min(a + rng.randint(0, 5000), 2_000_000)))
        for _ in range(40):
            a = rng.randint(10**11, TOP - 1_000_000)
            ranges.append((a, a + rng.randint(0, 3000)))
        self.assertEqual(primes.solve(ranges),
                         [reference(a, b) for a, b in ranges])

    def test_narrow_windows_across_the_domain(self):
        ranges = []
        for e in range(1, 13):
            a = 10**e
            ranges.append((a, min(a + 999, TOP)))
        self.assertEqual(primes.solve(ranges),
                         [reference(a, b) for a, b in ranges])


class Files(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = self.tmp.name

    def run_main(self, *args, env=None):
        return subprocess.run([sys.executable, os.path.join(HERE, "main.py")] + list(args),
                              capture_output=True, env=env)

    def test_positional_arguments(self):
        src = os.path.join(self.dir, "a.in")
        dst = os.path.join(self.dir, "a.out")
        with open(src, "w") as f:
            f.write("1 10\n100 200\n")
        r = self.run_main(src, dst)
        self.assertEqual(r.returncode, 0)
        with open(dst, "rb") as f:
            self.assertEqual(f.read(), b"4\n21\n")

    def test_environment_directories(self):
        indir = os.path.join(self.dir, "input")
        outdir = os.path.join(self.dir, "deep", "output")
        os.makedirs(indir)
        with open(os.path.join(indir, "case.in"), "w") as f:
            f.write("1 1000000\n")
        env = dict(os.environ, MAKEFUN_INPUT_DIR=indir, MAKEFUN_OUTPUT_DIR=outdir)
        r = self.run_main(env=env)
        self.assertEqual(r.returncode, 0)
        with open(os.path.join(outdir, "case.out"), "rb") as f:
            self.assertEqual(f.read(), b"78498\n")

    def test_output_is_lf_terminated_and_nothing_else(self):
        src = os.path.join(self.dir, "b.in")
        dst = os.path.join(self.dir, "b.out")
        with open(src, "w") as f:
            f.write("1 1\n2 2\n")
        self.assertEqual(self.run_main(src, dst).returncode, 0)
        with open(dst, "rb") as f:
            data = f.read()
        self.assertEqual(data, b"0\n1\n")
        self.assertTrue(data.endswith(b"\n"))

    def test_missing_input_fails_loudly(self):
        r = self.run_main(os.path.join(self.dir, "nope.in"), os.path.join(self.dir, "x.out"))
        self.assertNotEqual(r.returncode, 0)
        self.assertTrue(r.stderr)

    def test_import_has_no_side_effects(self):
        r = subprocess.run([sys.executable, "-c", "import main"], cwd=HERE,
                           capture_output=True)
        self.assertEqual(r.returncode, 0)
        self.assertEqual(r.stdout, b"")


if __name__ == "__main__":
    unittest.main()
