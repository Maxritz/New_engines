#!/usr/bin/env python3
"""Diagnostic only: substitute pinned ggml activation quantization/dots in a temporary build.

The production engine never links ggml. This isolates an execution-policy difference,
not a replacement kernel or a claim of independent numerical validation.
"""
import argparse
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser()
p.add_argument('model', type=Path)
p.add_argument('llama_source', type=Path)
p.add_argument('llama_libdir', type=Path)
p.add_argument('--cxx', default='g++')
p.add_argument('--greedy', action='store_true', help='compare four tiny greedy continuations; not a quality evaluation')
a = p.parse_args()
model, source, libdir = (x.resolve() for x in (a.model, a.llama_source, a.llama_libdir))

original = (ROOT / 'src/tensor.cpp').read_text()
needle = '''    const auto* p=data_.bytes.data()+first*row_bytes_;
    switch(data_.descriptor.type)'''
replacement = '''    const auto* p=data_.bytes.data()+first*row_bytes_;
    const auto type=data_.descriptor.type;
    if(type==2 || type==6 || type==7 || type==8 || type==20 || (type>=11 && type<=14)) {
        const auto* traits=ggml_get_type_traits_cpu(static_cast<ggml_type>(type));
        const auto qt=traits->vec_dot_type;
        std::vector<std::uint8_t> quant(ggml_row_size(qt,cols_));
        ggml_get_type_traits_cpu(qt)->from_float(input,quant.data(),cols_);
        for(std::size_t r=0;r<count;++r)
            traits->vec_dot(int(cols_),output+r,0,p+r*row_bytes_,0,quant.data(),0,1);
        return;
    }
    switch(data_.descriptor.type)'''
old_eight = '    if(data_.descriptor.type==20 || data_.descriptor.type==12 || data_.descriptor.type==6 || data_.descriptor.type==7) for(;t+7<count;t+=8) {'
old_four = '    if(data_.descriptor.type==20 || data_.descriptor.type==12 || data_.descriptor.type==6 || data_.descriptor.type==7) for(;t+3<count;t+=4) {'
old_batch = '    if(data_.descriptor.type==20 || data_.descriptor.type==12 || data_.descriptor.type==6 || data_.descriptor.type==7) for(;t+1<count;t+=2) {'
if original.count(needle) != 1 or original.count(old_batch) != 1 or original.count(old_four) != 1 or original.count(old_eight) != 1:
    raise SystemExit('tensor source changed; diagnostic substitution requires review')
diagnostic = '#include "ggml.h"\n#include "ggml-cpu.h"\n' + original.replace(needle, replacement).replace(old_batch, '    if(false) for(;t+1<count;t+=2) {').replace(old_four, '    if(false) for(;t+3<count;t+=4) {').replace(old_eight, '    if(false) for(;t+7<count;t+=8) {')
with tempfile.TemporaryDirectory(prefix='activation-parity-') as tmp:
    tmp = Path(tmp)
    tensor = tmp / 'diagnostic_tensor.cpp'
    tensor.write_text(diagnostic)
    common = [a.cxx, '-std=c++17', '-O3', '-Wno-deprecated-declarations', '-I'+str(ROOT/'include'),
              '-I'+str(source/'include'), '-I'+str(source/'ggml/include'),
              str(ROOT/'tests/llama_logits_compare.cpp'), str(ROOT/'src/llama_model.cpp'),
              str(ROOT/'src/gguf.cpp'), str(ROOT/'src/thread_pool.cpp'), '-pthread', str(ROOT/'src/quant.cpp'), str(tensor), str(ROOT/'src/ops.cpp'),
              '-L'+str(libdir), '-Wl,-rpath,'+str(libdir), '-lllama', '-lggml-cpu', '-lggml-base',
              '-o', str(tmp/'compare')]
    subprocess.run(common, check=True, cwd=ROOT)
    print('Diagnostic ggml dot, reference Flash Attention disabled:', flush=True)
    subprocess.run([str(tmp/'compare'), str(model), '0.0001', '--no-flash'], check=True, cwd=ROOT)
    print('Diagnostic ggml dot, reference Flash Attention auto (1.0 is a loose threshold):', flush=True)
    subprocess.run([str(tmp/'compare'), str(model), '1.0'], check=True, cwd=ROOT)

    if a.greedy:
        # Reference ggml dot path is diagnostic only; compare with the exact-activation production path.
        outputs=[]
        for variant, tensor_path in [('production', ROOT/'src/tensor.cpp'), ('ggml_activation', tensor)]:
            exe=tmp/('greedy_'+variant)
            init=tmp/'init.cpp'
            init.write_text('#include "llama.h"\nstruct Init { Init(){llama_backend_init();} ~Init(){llama_backend_free();} }; static Init init;\n')
            cmd=[a.cxx, '-std=c++17','-O3','-pthread','-I'+str(ROOT/'include'),'-I'+str(source/'ggml/include'),'-I'+str(source/'include'),str(init),
                 str(ROOT/'tests/activation_policy_probe.cpp'),str(ROOT/'src/llama_model.cpp'),str(ROOT/'src/thread_pool.cpp'),
                 str(ROOT/'src/gguf.cpp'),str(ROOT/'src/quant.cpp'),str(tensor_path),str(ROOT/'src/ops.cpp'),
                 '-L'+str(libdir),'-Wl,-rpath,'+str(libdir),'-lllama','-lggml-cpu','-lggml-base','-o',str(exe)]
            subprocess.run(cmd,check=True,cwd=ROOT)
            # Initialize ggml's tables via a tiny linked startup shim, see below.
            result=subprocess.run([str(exe),str(model)],check=True,cwd=ROOT,text=True,stdout=subprocess.PIPE).stdout
            outputs.append(result.strip().splitlines())
        print('Greedy smoke test (independent continuations; not a quality evaluation):',flush=True)
        for left,right in zip(*outputs):
            left_tokens=left.split('tokens=')[1].split(',');right_tokens=right.split('tokens=')[1].split(',')
            match=sum(x==y for x,y in zip(left_tokens,right_tokens))
            print(f'{left.split()[0]} matching_positions={match}/{len(left_tokens)} production={",".join(left_tokens)} quantized={",".join(right_tokens)}')
