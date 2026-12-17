#!/usr/bin/env python3
"""Create a *test-only* GGUF copy with Llama expert_used_count changed.

Usage: python tests/make_topk_fixture.py INPUT OUTPUT USED
The original experts are unchanged. This modifies model semantics and is not a
trained-model quality test. Use the same USED for engine and F32 oracle copies.
"""
import shutil
import struct
import sys

if len(sys.argv) != 4:
    sys.exit(__doc__)
src, dst, wanted = sys.argv[1], sys.argv[2], int(sys.argv[3])
if src == dst or not 1 <= wanted <= 1024:
    sys.exit('distinct paths and a positive used count are required')
shutil.copyfile(src, dst)
with open(dst, 'r+b') as f:
    def take(n):
        data = f.read(n)
        if len(data) != n: raise ValueError('truncated GGUF')
        return data
    def num(n): return int.from_bytes(take(n), 'little')
    def string(): return take(num(8))
    def skip(t):
        if t == 8: string()
        elif t == 9:
            kind = num(4); count = num(8)
            for _ in range(count): skip(kind)
        else: take({0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}[t])
    if take(4) != b'GGUF' or num(4) not in (2, 3): raise ValueError('invalid GGUF')
    _ = num(8); count = num(8)
    used_offset = None; experts = None
    for _ in range(count):
        key = string(); typ = num(4); offset = f.tell()
        if key in (b'llama.expert_count', b'llama.expert_used_count'):
            if typ != 4: raise ValueError('expected uint32 expert metadata')
            value = num(4)
            if key == b'llama.expert_count': experts = value
            else: used_offset = offset
        else: skip(typ)
    if used_offset is None or experts is None or wanted > experts: raise ValueError('invalid expert counts')
    f.seek(used_offset); f.write(struct.pack('<I', wanted))
