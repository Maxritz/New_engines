#pragma once
#include <cstddef>

namespace engine::cpu {
// Experimental forward-only LoopRes read, not wired into LlamaModel.
// sources and static_keys are [count,width], source-major. loop_query,
// content_query, norm_weight and out each have width elements. scratch has
// count+width doubles. All buffers must be nonoverlapping. The caller selects
// the exact residual window, prelude and current-block sources and supplies
// trained parameters. Returns false without modifying out for invalid or
// non-finite inputs. Uses double intermediates; not bitwise PyTorch/Triton.
bool loopres_read(const float* sources,const float* static_keys,
                  const float* loop_query,const float* content_query,
                  const float* norm_weight,float* out,double* scratch,
                  std::size_t count,std::size_t width,float epsilon);
}
