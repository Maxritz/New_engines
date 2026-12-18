#include "engine/loopres.h"
#include <algorithm>
#include <cmath>
#include <limits>

namespace engine::cpu {
bool loopres_read(const float* sources,const float* static_keys,
                  const float* loop_query,const float* content_query,
                  const float* norm_weight,float* out,double* scratch,
                  std::size_t count,std::size_t width,float epsilon) {
    if(!sources || !static_keys || !loop_query || !content_query || !norm_weight || !out || !scratch ||
       !count || !width || count>std::numeric_limits<std::size_t>::max()/width ||
       count>std::numeric_limits<std::size_t>::max()-width || !(epsilon>0) || !std::isfinite(epsilon))return false;
    for(std::size_t j=0;j<width;++j)
        if(!std::isfinite(loop_query[j]) || !std::isfinite(content_query[j]) || !std::isfinite(norm_weight[j]))return false;
    double peak=-std::numeric_limits<double>::infinity();
    for(std::size_t i=0;i<count;++i){
        const auto* x=sources+i*width;const auto* k=static_keys+i*width;
        double squares=0,content=0,bias=0;
        for(std::size_t j=0;j<width;++j){
            if(!std::isfinite(x[j]) || !std::isfinite(k[j]))return false;
            squares+=double(x[j])*x[j];
            content+=double(x[j])*double(norm_weight[j])*double(content_query[j]);
            bias+=double(k[j])*loop_query[j];
        }
        const double score=bias+content/std::sqrt(squares/double(width)+epsilon);
        if(!std::isfinite(score))return false;
        scratch[i]=score;peak=std::max(peak,score);
    }
    double total=0;for(std::size_t i=0;i<count;++i){scratch[i]=std::exp(scratch[i]-peak);total+=scratch[i];}
    if(!(total>0) || !std::isfinite(total))return false;
    double* accum=scratch+count;std::fill_n(accum,width,0.0);
    for(std::size_t i=0;i<count;++i)for(std::size_t j=0;j<width;++j)accum[j]+=(scratch[i]/total)*sources[i*width+j];
    for(std::size_t j=0;j<width;++j)if(!std::isfinite(accum[j]) || std::abs(accum[j])>std::numeric_limits<float>::max())return false;
    for(std::size_t j=0;j<width;++j)out[j]=float(accum[j]);
    return true;
}
}
