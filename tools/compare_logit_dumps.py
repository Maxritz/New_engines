#!/usr/bin/env python3
"""Compare native-endian float32, token-major forced-logit benchmark dumps."""
import argparse
import array
import math
from pathlib import Path
p = argparse.ArgumentParser()
p.add_argument('native', type=Path)
p.add_argument('reference', type=Path)
p.add_argument('--positions', type=int, required=True)
a = p.parse_args()
if a.positions <= 0: p.error('positions must be positive')
def load(path):
    raw = path.read_bytes()
    if len(raw) % 4: raise ValueError('float dump is not aligned')
    x = array.array('f'); x.frombytes(raw)
    if x.itemsize != 4 or not all(math.isfinite(z) for z in x): raise ValueError('invalid float32 dump')
    return x
x, y = load(a.native), load(a.reference)
if not x or len(x) != len(y) or len(x) % a.positions: raise ValueError('incompatible dump sizes')
vocab = len(x)//a.positions
max_abs = 0.0; error2 = 0.0; ref2 = 0.0; argmax = 0
for position in range(a.positions):
    start = position*vocab; end = start+vocab
    xx, yy = x[start:end], y[start:end]
    argmax += max(range(vocab), key=xx.__getitem__) != max(range(vocab), key=yy.__getitem__)
    for lhs, rhs in zip(xx, yy):
        d = lhs-rhs; max_abs=max(max_abs,abs(d)); error2+=d*d; ref2+=rhs*rhs
print(f'positions={a.positions} values={len(x)} max_abs={max_abs:.9g} relative_rms={math.sqrt(error2/ref2) if ref2 else math.nan:.9g} argmax_mismatches={argmax}')
