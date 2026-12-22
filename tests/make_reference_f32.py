#!/usr/bin/env python3
"""Create an F32 validation copy of a little-endian GGUF using ggml-base.

Usage: python tests/make_reference_f32.py INPUT OUTPUT /path/to/libggml-base.so
The output is large, generated locally, and must not be committed. Tensor outputs
are streamed one at a time to bound peak memory, but the input is read into memory.
This tool supports selected tensor formats, not arbitrary GGUF.
"""
import ctypes
import struct
import sys

if len(sys.argv) != 4:
    sys.exit(__doc__)
source, dest, libpath = sys.argv[1:]
if source == dest:
    sys.exit('input and output must differ')
lib = ctypes.CDLL(libpath)
with open(source, 'rb') as f:
    raw = f.read()
pos = 0
def take(n):
    global pos
    if n < 0 or pos+n > len(raw):
        raise ValueError('truncated file')
    value = raw[pos:pos+n]; pos += n
    return value
def number(n): return int.from_bytes(take(n), 'little')
def string(): return take(number(8))
def skip_value(t):
    if t == 8: string()
    elif t == 9:
        kind=number(4); count=number(8)
        for _ in range(count): skip_value(kind)
    else:
        widths={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
        take(widths[t])
if take(4)!=b'GGUF' or number(4) not in (2,3): raise ValueError('bad GGUF')
nt=number(8); nm=number(8); alignment=32
for _ in range(nm):
    key=string(); typ=number(4)
    start=pos; skip_value(typ)
    if key==b'general.alignment': alignment=int.from_bytes(raw[start:pos], 'little')
header=raw[:pos]
info=[]
for _ in range(nt):
    name=string(); nd=number(4); dims=[number(8) for _ in range(nd)]
    typ=number(4); offset=number(8); info.append((name,dims,typ,offset))
data_start=(pos+alignment-1)//alignment*alignment
formats={6:('q5_0',32,22),7:('q5_1',32,24),8:('q8_0',32,34),12:('q4_K',256,144),13:('q5_K',256,176),14:('q6_K',256,210),20:('iq4_nl',32,18),23:('iq4_xs',256,136)}
offsets=[]; off=0
for name,dims,typ,old in info:
    count=1
    for d in dims: count*=d
    offsets.append(off); off=(off+count*4+alignment-1)//alignment*alignment

def encstr(b): return struct.pack('<Q',len(b))+b
with open(dest,'wb') as f:
    f.write(header)
    for (name,dims,_,_),off in zip(info,offsets):
        f.write(encstr(name)); f.write(struct.pack('<I',len(dims)))
        for d in dims: f.write(struct.pack('<Q',d))
        f.write(struct.pack('<IQ',0,off))
    f.write(b'\0'*((-f.tell())%alignment)); data_pos=f.tell()
    for (name,dims,typ,old),off in zip(info,offsets):
        count=1
        for d in dims: count*=d
        start=data_start+old
        if typ==0: data=raw[start:start+count*4]
        else:
            fn,block,blockbytes=formats[typ]
            if count%block: raise ValueError('invalid block dimensions')
            inp=raw[start:start+count//block*blockbytes]
            if len(inp)!=count//block*blockbytes: raise ValueError('truncated tensor')
            output=(ctypes.c_float*count)(); src=ctypes.create_string_buffer(inp)
            func=getattr(lib,'dequantize_row_'+fn); func.argtypes=(ctypes.c_void_p,ctypes.POINTER(ctypes.c_float),ctypes.c_int64)
            func(src,output,count); data=memoryview(output).cast('B')
        if len(data)!=count*4: raise ValueError('truncated tensor')
        f.write(b'\0'*(data_pos+off-f.tell())); f.write(data)
        del data
        if typ!=0: del output,src,inp
