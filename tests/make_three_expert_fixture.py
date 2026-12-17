#!/usr/bin/env python3
"""Build a test-only 3-expert, top-2 Llama GGUF from the downloaded Tiny-MoE.

Usage: python tests/make_three_expert_fixture.py INPUT OUTPUT
The third expert duplicates expert 0; its router row is a transformed copy.
This is *not* a trained model. Input tensor types are restricted to F32/Q4_K/Q6_K.
Dequantize the resulting file independently with make_reference_f32.py.
"""
import struct
import sys

if len(sys.argv) != 3:
    sys.exit(__doc__)
src, dst = sys.argv[1:]
if src == dst: sys.exit('input and output must differ')
raw = open(src, 'rb').read()
pos = 0
def take(n):
    global pos
    if n < 0 or pos+n > len(raw): raise ValueError('truncated GGUF')
    b = raw[pos:pos+n]; pos += n; return b
def number(n): return int.from_bytes(take(n), 'little')
def string(): return take(number(8))
def skip(t):
    if t == 8: string()
    elif t == 9:
        typ, n = number(4), number(8)
        for _ in range(n): skip(typ)
    else: take({0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}[t])
if take(4) != b'GGUF' or number(4) not in (2,3): raise ValueError('bad GGUF')
nt, nm = number(8), number(8)
count_at = None; used_at = None; alignment = 32
for _ in range(nm):
    key, typ = string(), number(4); start = pos; skip(typ)
    if key == b'llama.expert_count': count_at = start
    if key == b'llama.expert_used_count': used_at = start
    if key == b'general.alignment': alignment = int.from_bytes(raw[start:pos], 'little')
if count_at is None or used_at is None or raw[count_at:count_at+4] != struct.pack('<I',2): raise ValueError('expected two-expert GGUF')
header = bytearray(raw[:pos]); struct.pack_into('<I',header,count_at,3); struct.pack_into('<I',header,used_at,2)
infos = []
for _ in range(nt):
    name = string(); nd = number(4); dims = [number(8) for _ in range(nd)]
    typ, offset = number(4), number(8); infos.append((name,dims,typ,offset))
data_start = (pos+alignment-1)//alignment*alignment
formats = {0:(1,4),12:(256,144),14:(256,210)}
blobs=[]; desc=[]; offset=0
for name,dims,typ,old in infos:
    block, bs = formats[typ]; size=1
    for d in dims: size *= d
    if size%block: raise ValueError('invalid block')
    size = size//block*bs; data = raw[data_start+old:data_start+old+size]
    if len(data)!=size: raise ValueError('truncated tensor')
    dims=dims.copy()
    if len(dims)==3:
        if dims[2]!=2 or size%2: raise ValueError('unexpected expert shape')
        data += data[:size//2]; dims[2]=3
    elif name.endswith(b'ffn_gate_inp.weight'):
        if typ!=0 or len(dims)!=2 or dims[1]!=2: raise ValueError('unexpected router')
        row=dims[0]; values=struct.unpack('<'+'f'*row,data[:row*4])
        data += struct.pack('<'+'f'*row,*(-0.5*v for v in values)); dims[1]=3
    blobs.append(data);desc.append((name,dims,typ,offset));offset=(offset+len(data)+alignment-1)//alignment*alignment
with open(dst,'wb') as f:
    f.write(header)
    for name,dims,typ,off in desc:
        f.write(struct.pack('<Q',len(name)));f.write(name);f.write(struct.pack('<I',len(dims)))
        for d in dims:f.write(struct.pack('<Q',d))
        f.write(struct.pack('<IQ',typ,off))
    f.write(b'\0'*((-f.tell())%alignment));start=f.tell()
    for (_,_,_,off),data in zip(desc,blobs):
        f.write(b'\0'*(start+off-f.tell()));f.write(data)
