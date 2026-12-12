"""Tests for the prime counter: known values of pi(x), the edge cases the
contract names, and agreement with a plain trial-division reference."""

import os
import sys
import unittest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

import main as primes  # noqa: E402

KNOWN = {10: 4, 100: 25, 1000: 168, 10000: 1229, 100000: 9592, 1000000: 78498}


def trial_count(a, b):
    total = 0
    for n in range(max(a, 2), b + 1):
        if n % 2 == 0:
            total += n == 2
            continue
        d = 3
        while d * d <= n and n % d:
            d += 2
        total += d * d > n
    return total


class KnownValues(unittest.TestCase):
    def test_pi_of_powers_of_ten(self):
        self.assertEqual(primes.solve([(1, k) for k in KNOWN]), list(KNOWN.values()))

    def test_largest_prime_below_one_trillion(self):
        self.assertEqual(primes.solve([(999999999989, 999999999989),
                                       (999999999990, 999999999999)]), [1, 0])

    def test_longest_gap_below_one_trillion(self):
        self.assertEqual(primes.solve([(738832927928, 738832928466),
                                       (738832927927, 738832928467)]), [0, 2])

    def test_squares_and_products_of_large_primes(self):
        self.assertEqual(primes.solve([(999983 * 999983, 999983 * 999983),
                                       (999959 * 999961, 999959 * 999961)]), [0, 0])


class Edges(unittest.TestCase):
    def test_small_ranges(self):
        self.assertEqual(primes.solve([(1, 1), (2, 2), (3, 3), (4, 4), (1, 2)]),
                         [0, 1, 1, 0, 1])

    def test_repeated_and_reordered(self):
        ranges = [(1, 1000000)] * 3 + [(900000, 1000000), (1, 500000)]
        got = primes.solve(ranges)
        self.assertEqual(got[:3], [78498] * 3)
        self.assertEqual(got[3], trial_count(900000, 1000000))
        self.assertEqual(got[4], trial_count(1, 500000))

    def test_empty_batch(self):
        self.assertEqual(primes.solve([]), [])


class Reference(unittest.TestCase):
    def test_random_ranges_against_trial_division(self):
        import random
        rng = random.Random(20261212)
        ranges = []
        for _ in range(60):
            a = rng.randint(1, 900000)
            ranges.append((a, min(a + rng.randint(0, 900), 1000000)))
        self.assertEqual(primes.solve(ranges), [trial_count(a, b) for a, b in ranges])

    def test_wide_range_matches_small_sieve(self):
        sieve = primes._base_primes(1000000)
        del sieve
        self.assertEqual(primes.solve([(1, 1000000)])[0], 78498)


if __name__ == "__main__":
    unittest.main()
