#!/usr/bin/env python3
"""Instrument a disposable checkout of pinned llama.cpp. Never run on upstream checkout.

No graph splits or added barriers. Single-submitter diagnostic only: thread zero
records wall interval through the existing post-node barrier. Exported phase API
must be called only outside graph execution. Aggregation and timing perturb work.
"""
import pathlib, subprocess, sys
if len(sys.argv)!=2: raise SystemExit('usage: instrument_llama_cpu.py DISPOSABLE_LLAMA_CHECKOUT')
root=pathlib.Path(sys.argv[1]); expected='b8d32bd4fb5af838843a6616776b9a44dc3ac0b3'
if subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip()!=expected: raise SystemExit('wrong llama.cpp revision')
p=root/'ggml/src/ggml-cpu/ggml-cpu.c'; s=p.read_text()
def replace(old,new):
 global s
 if s.count(old)!=1: raise SystemExit('unexpected source structure: '+old[:90])
 s=s.replace(old,new,1)
code=r'''
// Diagnostic: thread 0 only, single concurrent graph/submitter; not production.
struct sherlock_record { char name[GGML_MAX_NAME], src[GGML_MAX_NAME], op[40], route[80], types[40]; long long m,n,k; int phase; unsigned long calls; int64_t us; };
static struct sherlock_record sherlock_records[4096];
static int sherlock_phase_value;
static unsigned long sherlock_dropped;
static char sherlock_path[80];
__attribute__((visibility("default"))) void sherlock_phase(int phase) { sherlock_phase_value = phase; }
__attribute__((visibility("default"))) void sherlock_repack(int inter, int cols, const char * type) {
    if (sherlock_phase_value) snprintf(sherlock_path,sizeof(sherlock_path),"repack_inter%d_cols%d_%s",inter,cols,type);
}
__attribute__((visibility("default"))) void sherlock_dump(void) {
    fprintf(stderr,"SHERLOCK_DROPPED count=%lu\n",sherlock_dropped);
    for (int i=0;i<4096;i++) { struct sherlock_record *r=&sherlock_records[i]; if (!r->calls) continue;
        fprintf(stderr,"SHERLOCK phase=%d op=%s name=%s src=%s types=%s shape=%lldx%lldx%lld route=%s calls=%lu wall_us=%" PRId64 "\n",r->phase,r->op,r->name,r->src,r->types,r->m,r->n,r->k,r->route,r->calls,r->us); }
}
static void sherlock_save(struct ggml_tensor *t, int64_t elapsed) {
    const struct ggml_tensor *a=t->src[0],*b=t->src[1];
    char ty[40]; snprintf(ty,sizeof(ty),"%s/%s",a?ggml_type_name(a->type):"-",b?ggml_type_name(b->type):"-");
    unsigned long hash=5381; for(const char *q=t->name;*q;q++)hash=(hash*33)^(unsigned char)*q;
    hash=(hash*33)^(unsigned)sherlock_phase_value; hash=(hash*33)^(unsigned)t->op;
    for(int j=0;j<4096;j++){struct sherlock_record *r=&sherlock_records[(hash+j)%4096];
        if(!r->calls){snprintf(r->name,sizeof(r->name),"%s",t->name);snprintf(r->src,sizeof(r->src),"%s",a?a->name:"-");snprintf(r->op,sizeof(r->op),"%s",ggml_op_name(t->op));snprintf(r->route,sizeof(r->route),"%s",sherlock_path);snprintf(r->types,sizeof(r->types),"%s",ty);r->m=a?a->ne[1]:0;r->k=a?a->ne[0]:0;r->n=b?b->ne[1]:0;r->phase=sherlock_phase_value;}
        if(r->phase==sherlock_phase_value && !strcmp(r->name,t->name) && !strcmp(r->op,ggml_op_name(t->op)) && !strcmp(r->route,sherlock_path) && !strcmp(r->types,ty) && r->m==(a?a->ne[1]:0) && r->k==(a?a->ne[0]:0) && r->n==(b?b->ne[1]:0)){r->calls++;r->us+=elapsed;return;}
    }
    sherlock_dropped++;
}
'''
replace('#ifdef GGML_USE_OPENMP\n#include <omp.h>\n#endif', '#ifdef GGML_USE_OPENMP\n#include <omp.h>\n#endif\n'+code)
replace('''    if (ggml_compute_forward_mul_mat_tiled(params, dst)) {
        ggml_compute_forward_mul_mat_scale''','''    if (ggml_compute_forward_mul_mat_tiled(params, dst)) {
        if (params->ith == 0 && sherlock_phase_value) strcpy(sherlock_path,"tiled");
        ggml_compute_forward_mul_mat_scale''')
# Both llamafile success exits correspond to different activation representation.
replace('''        ggml_compute_forward_mul_mat_scale(params, dst);
        return;
    }
UseGgmlGemm1:''','''        if (params->ith == 0 && sherlock_phase_value) strcpy(sherlock_path,"llamafile_direct");
        ggml_compute_forward_mul_mat_scale(params, dst);
        return;
    }
UseGgmlGemm1:''')
replace('''        ggml_compute_forward_mul_mat_scale(params, dst);
        return;
    }
UseGgmlGemm2:''','''        if (params->ith == 0 && sherlock_phase_value) strcpy(sherlock_path,"llamafile_packed");
        ggml_compute_forward_mul_mat_scale(params, dst);
        return;
    }
UseGgmlGemm2:''')
replace('''    // This is the size of the first dimension of the result, so we can iterate that way. (see the ASSERT above, these are the same numbers)''','''    if (params->ith == 0 && sherlock_phase_value) snprintf(sherlock_path,sizeof(sherlock_path),"vec_dot_%s_%s",ggml_type_name(src0->type),ggml_type_name(vec_dot_type));
    // This is the size of the first dimension of the result, so we can iterate that way. (see the ASSERT above, these are the same numbers)''')
replace('''        // TODO: move fused-op detection into ggml_graph_plan''','''        const bool sherlock_on = state->ith == 0 && sherlock_phase_value != 0;
        int64_t sherlock_start = 0;
        if (sherlock_on) { strcpy(sherlock_path,"normal"); sherlock_start = ggml_time_us(); }
        // TODO: move fused-op detection into ggml_graph_plan''')
replace('''        if (n_fused > 0) {
            node_n += n_fused;''','''        if (n_fused > 0) {
            if (sherlock_on) strcpy(sherlock_path,"fused");
            node_n += n_fused;''')
replace('''        if (node_n + 1 < cgraph->n_nodes) {
            ggml_barrier(state->threadpool);
        }
    }

#ifdef GGML_USE_OPENMP''','''        if (node_n + 1 < cgraph->n_nodes) {
            ggml_barrier(state->threadpool);
        }
        if (sherlock_on) sherlock_save(node, ggml_time_us()-sherlock_start);
    }

#ifdef GGML_USE_OPENMP''')
p.write_text(s)
p=root/'ggml/src/ggml-cpu/repack.cpp'; s=p.read_text(); anchor='''        // If there are more than three rows in src1, use gemm; otherwise, use gemv.
        if (nrows > 3) {'''
if s.count(anchor)!=1: raise SystemExit('unexpected repack structure')
s=s.replace(anchor,'''        // Diagnostic records the template selected and actual chunk path on worker 0.
        if (params->ith == 0) sherlock_repack(INTER_SIZE, NB_COLS, nrows > 3 ? (nrows % 4 ? "gemm_and_gemv" : "gemm") : "gemv");
'''+anchor)
s='extern "C" void sherlock_repack(int, int, const char *);\n'+s
p.write_text(s)
print('instrumented',root)
