#!/usr/bin/env python3
"""Count the primes in each range of a batch.

Odd-only segmented sieve.  The batch is read once, the ranges are merged (and
coalesced when sieving the gap between them is cheaper than sweeping every base
prime again), each resulting segment is sieved exactly once, and every answer is
read back out of the segment that covers it.

Index convention inside a segment: ``i`` stands for ``lo + 2*i`` with ``lo``
odd, so a segment of ``W`` numbers costs ``W/2`` bytes.

Three strategies, chosen per segment by a cost model:

* full sieve   -- every base prime up to sqrt(hi); the count is a slice count.
* partial sieve -- base primes up to B only, then Miller-Rabin on the survivors.
  Worth it when the segment is too narrow to amortise the whole prime list.
* no sieve     -- a handful of numbers: Miller-Rabin each one directly, which
  also means the base prime list is never built at all.
"""

import os
import sys
from bisect import bisect_left, bisect_right
from itertools import compress
from math import isqrt, log

__all__ = ["main", "solve", "count_primes"]

# Deterministic Miller-Rabin: for every n < 3_474_749_660_383 the test to these
# bases is exact (Jaeschke), and the contract caps b at 999_999_999_999.
_MR_BASES = (2, 3, 5, 7, 11, 13)
_SMALL_PRIMES = frozenset((3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47))

# Cost model, in microseconds, measured on the development box.  It only picks a
# strategy; a wrong pick costs time, never correctness.
_C_PRIME = 0.30      # one slice assignment in the sieving loop
_C_BYTE = 0.004      # one byte written by it
_C_MR = 44.0         # one candidate that survives and is confirmed prime
_C_COMPOSITE = 11.0  # one candidate rejected by the base-2 test
_MERTENS = 0.5615    # e^-gamma: a sieve up to B leaves W*0.5615/ln(B) survivors

# No segment is ever wider than this, so a pathological range cannot exhaust
# memory; the contract never asks for more than 1_000_000 anyway.
_MAX_WIDTH = 1 << 26


# --------------------------------------------------------------------------- #
# primality
# --------------------------------------------------------------------------- #

def _is_prime(n):
    """Exact for odd n < 3_474_749_660_383; only ever called on sieve survivors."""
    if n < 49:
        return n in _SMALL_PRIMES
    d = n - 1
    s = 0
    while not d & 1:
        d >>= 1
        s += 1
    for a in _MR_BASES:
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def _pi_est(x):
    """Rough number of primes <= x; only ever used to weigh two strategies."""
    if x < 4:
        return 1 if x >= 2 else 0
    return int(x / (log(x) - 1.1)) or 1


# --------------------------------------------------------------------------- #
# base primes
# --------------------------------------------------------------------------- #

def _base_primes(limit):
    """The odd primes 3..limit, by an odd-only sieve of Eratosthenes."""
    if limit < 3:
        return []
    H = limit >> 1                      # index i stands for 2*i + 1
    s = bytearray(b"\x01") * (H + 1)
    s[0] = 0                            # 1 is not prime
    for i in range(1, (isqrt(limit) >> 1) + 1):
        if s[i]:
            p = (i << 1) + 1
            st = (p * p) >> 1
            s[st::p] = b"\x00" * ((H - st) // p + 1)
    return list(compress(range(3, limit + 1, 2), s[1:]))


# --------------------------------------------------------------------------- #
# one segment
# --------------------------------------------------------------------------- #

def _sieve_odd(lo, hi, primes, k):
    """Sieve [lo, hi] (lo odd) with the first k base primes; i <-> lo + 2i."""
    L = ((hi - lo) >> 1) + 1
    seg = bytearray(b"\x01") * L
    if lo <= 1:
        seg[0] = 0                      # 1 is not prime
    if k <= 0:
        return seg
    pl = primes if k == len(primes) else primes[:k]
    neg = -lo
    # Three loops, split by how many multiples a prime can have in the segment.
    # The per-prime body stays as short as it can be: one slice assignment when
    # there are many multiples, up to three byte stores when there are few.
    k1 = bisect_right(pl, L // 3)
    k2 = bisect_right(pl, L)
    L2 = L + L
    for p in pl[:k1]:
        j = neg % p
        if j & 1:
            j += p
        i = j >> 1
        seg[i::p] = b"\x00" * ((L - i + p - 1) // p)
    for p in pl[k1:k2]:
        j = neg % p
        if j & 1:
            j += p
        i = j >> 1
        seg[i] = 0
        i += p
        if i < L:
            seg[i] = 0
            i += p
            if i < L:
                seg[i] = 0
    for p in pl[k2:]:
        j = neg % p
        if j & 1:
            j += p
        if j < L2:
            seg[j >> 1] = 0
    # A prime is crossed out only by its own sweep, which starts at the first
    # multiple of p at or above lo -- that is p itself when the segment reaches
    # down into the base primes.  Put every base prime in the segment back,
    # whether or not the sweep stopped short of sqrt(hi).
    if lo <= primes[-1]:
        for p in primes[bisect_left(primes, lo):bisect_right(primes, hi)]:
            seg[(p - lo) >> 1] = 1
    return seg


def _plan(lo, hi):
    """(cost, B) for sieving [lo, hi].  B = None: full sieve, 0: no sieve at all."""
    W = hi - lo + 1
    nb = _pi_est(isqrt(hi))
    if nb == 0:
        return (W * _C_MR, 0)
    best = (nb * _C_PRIME + W * 1.19 * _C_BYTE, None)
    if nb > 64:
        lhi = log(hi) if hi > 3 else 1.1
        for B in (300, 1000, 3000, 10000, 30000):
            if B >= isqrt(hi):
                break
            lb = log(B)
            surv = W * _MERTENS / lb
            frac = lb / (_MERTENS * lhi)     # share of survivors that are prime
            if frac > 1.0:
                frac = 1.0
            cost = (_pi_est(B) * _C_PRIME + W * _C_BYTE
                    + surv * (frac * _C_MR + (1.0 - frac) * _C_COMPOSITE))
            if cost < best[0]:
                best = (cost, B)
    if W <= 24:
        cost = W * _C_MR + W * _C_BYTE
        if cost < best[0]:
            best = (cost, 0)
    return best


def _run_segment(lo, hi, primes, B, items, out):
    """Sieve one segment and add its contribution to every range it covers."""
    if lo < 1:
        lo = 1
    if not lo & 1:
        lo += 1
    if lo > hi:
        return
    hits = [it for it in items if it[0] <= hi and it[1] >= lo]
    if not hits:
        return
    if B == 0:
        for a, b, idx in hits:
            n = a if a & 1 else a + 1
            if n < lo:
                n = lo
            if b > hi:
                b = hi
            while n <= b:
                if _is_prime(n):
                    out[idx] += 1
                n += 2
        return
    nb = bisect_right(primes, isqrt(hi))
    full = B is None or B >= isqrt(hi)
    k = nb if full else bisect_right(primes, B, 0, nb)
    seg = _sieve_odd(lo, hi, primes, k)
    if full:
        for a, b, idx in hits:
            if a < lo:
                a = lo
            if b > hi:
                b = hi
            i0 = (a - lo + 1) >> 1
            i1 = (b - lo) >> 1
            if i1 >= i0:
                out[idx] += seg.count(1, i0, i1 + 1)
    else:
        found = []
        find = seg.find
        pos = find(1)
        while pos >= 0:
            if _is_prime(lo + (pos << 1)):
                found.append(pos)
            pos = find(1, pos + 1)
        for a, b, idx in hits:
            if a < lo:
                a = lo
            if b > hi:
                b = hi
            i0 = (a - lo + 1) >> 1
            i1 = (b - lo) >> 1
            if i1 >= i0:
                out[idx] += bisect_right(found, i1) - bisect_left(found, i0)


# --------------------------------------------------------------------------- #
# the batch
# --------------------------------------------------------------------------- #

def _segments(items):
    """Merge overlapping/touching ranges, coalesce the worth-joining, then chunk."""
    merged = []
    for a, b, _idx in sorted(items):
        if merged and a <= merged[-1][1] + 1:
            if b > merged[-1][1]:
                merged[-1][1] = b
        else:
            merged.append([a, b])
    out = [tuple(merged[0])]
    for a, b in merged[1:]:
        pa, pb = out[-1]
        if _plan(pa, b)[0] <= _plan(pa, pb)[0] + _plan(a, b)[0]:
            out[-1] = (pa, b)
        else:
            out.append((a, b))
    chunks = []
    for lo, hi in out:
        while hi - lo + 1 > _MAX_WIDTH:
            chunks.append((lo, lo + _MAX_WIDTH - 1))
            lo += _MAX_WIDTH
        chunks.append((lo, hi))
    return chunks


def solve(ranges):
    """The prime count of every (a, b) in ranges, in the order given."""
    out = [0] * len(ranges)
    if not ranges:
        return out
    items = [(a, b, i) for i, (a, b) in enumerate(ranges)]
    plans = [(lo, hi) + _plan(lo, hi) for lo, hi in _segments(items)]
    need = 0
    for lo, hi, _cost, B in plans:
        b = isqrt(hi) if B is None else B
        if b > need:
            need = b
    primes = _base_primes(need) if need >= 3 else []
    for lo, hi, _cost, B in plans:
        _run_segment(lo, hi, primes, B, items, out)
    for i, (a, b) in enumerate(ranges):
        if a <= 2 <= b:
            out[i] += 1                     # 2 is the one prime no segment holds
    return out


def count_primes(a, b):
    """The number of primes in [a, b]."""
    return solve([(a, b)])[0]


# --------------------------------------------------------------------------- #
# files
# --------------------------------------------------------------------------- #

def _parse(data):
    tok = data.split()
    return [(int(tok[i]), int(tok[i + 1])) for i in range(0, len(tok) - 1, 2)]


def _resolve(args):
    """(input file, output file) from the arguments, the environment or defaults."""
    repo = os.path.dirname(os.path.abspath(__file__))
    outdir = os.environ.get("MAKEFUN_OUTPUT_DIR") or os.path.join(repo, "output")
    if len(args) >= 2:
        src, dst = args[0], args[1]
    elif len(args) == 1:
        src, dst = args[0], None
    else:
        src, dst = os.environ.get("MAKEFUN_INPUT_DIR") or "/input", None
    if os.path.isdir(src):
        names = sorted(n for n in os.listdir(src)
                       if os.path.isfile(os.path.join(src, n)))
        if names:
            src = os.path.join(src, names[0])
    if dst is None or os.path.isdir(dst):
        base = dst if dst is not None else outdir
        stem = os.path.splitext(os.path.basename(src))[0]
        dst = os.path.join(base, stem + ".out")
    parent = os.path.dirname(dst)
    if parent:
        os.makedirs(parent, exist_ok=True)
    return src, dst


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    src, dst = _resolve(args)
    try:
        with open(src, "rb") as f:
            data = f.read()
    except OSError as exc:
        sys.stderr.write("count-primes: cannot read %s: %s\n" % (src, exc))
        return 1
    counts = solve(_parse(data))
    text = "".join("%d\n" % c for c in counts)
    with open(dst, "wb") as f:
        f.write(text.encode("ascii"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
