#!/usr/bin/env python3
"""Quantize FFN down matrices of a local F32 GGUF fixture using ggml's reference quantizer.
Usage: make_kquant_fixture.py INPUT_F32 OUTPUT /path/to/libggml-base.so 13|14
Diagnostic fixture only; not a general-purpose GGUF converter.
"""
import ctypes, struct, sys
if len(sys.argv)!=5 or sys.argv[4] not in ('13','14'):sys.exit(__doc__)
source,dest,library,kind=sys.argv[1:]; kind=int(kind)
if source==dest:raise ValueError('input and output must differ')
raw=open(source,'rb').read();pos=0
def take(n):
 global pos
 if n<0 or pos+n>len(raw):raise ValueError('truncated GGUF')
 v=raw[pos:pos+n];pos+=n;return v
def num(n):return int.from_bytes(take(n),'little')
def string():return take(num(8))
def skip(t):
 if t==8:string()
 elif t==9:
  typ=num(4);count=num(8)
  for _ in range(count):skip(typ)
 else:take({0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}[t])
if take(4)!=b'GGUF' or num(4) not in (2,3):raise ValueError('unsupported GGUF')
nt=num(8);nm=num(8);alignment=32
for _ in range(nm):
 k=string();t=num(4);start=pos;skip(t)
 if k==b'general.alignment':alignment=int.from_bytes(raw[start:pos],'little')
header=raw[:pos];info=[]
for _ in range(nt):
 name=string();nd=num(4);dims=[num(8) for _ in range(nd)];typ=num(4);off=num(8);info.append((name,dims,typ,off))
data_start=(pos+alignment-1)//alignment*alignment
lib=ctypes.CDLL(library);func=getattr(lib,'quantize_row_q5_K_ref' if kind==13 else 'quantize_row_q6_K_ref');func.argtypes=(ctypes.POINTER(ctypes.c_float),ctypes.c_void_p,ctypes.c_int64)
blobs=[];offsets=[];types=[];off=0;changed=0
for name,dims,typ,old in info:
 if typ!=0:raise ValueError('input must be all F32')
 count=1
 for d in dims:count*=d
 f=raw[data_start+old:data_start+old+count*4]
 if len(f)!=count*4:raise ValueError('truncated tensor')
 if name.endswith(b'.ffn_down.weight'):
  if len(dims)!=2 or dims[0]%256:raise ValueError('unsupported matrix shape')
  arr=(ctypes.c_float*count).from_buffer_copy(f);out=ctypes.create_string_buffer(count//256*(176 if kind==13 else 210));func(arr,out,count);blob=out.raw;typ=kind;changed+=1
 else:blob=f
 offsets.append(off);blobs.append(blob);types.append(typ);off=(off+len(blob)+alignment-1)//alignment*alignment
if not changed:raise ValueError('no target matrices')
def enc(s):return struct.pack('<Q',len(s))+s
with open(dest,'wb') as out:
 out.write(header)
 for (name,dims,_,_),typ,offset in zip(info,types,offsets):
  out.write(enc(name));out.write(struct.pack('<I',len(dims)))
  for dim in dims:out.write(struct.pack('<Q',dim))
  out.write(struct.pack('<IQ',typ,offset))
 out.write(b'\0'*((-out.tell())%alignment));base=out.tell()
 for offset,blob in zip(offsets,blobs):out.write(b'\0'*(base+offset-out.tell()));out.write(blob)
print(f'quantized {changed} matrices to type {kind}')
