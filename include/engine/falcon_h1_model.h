#pragma once
#include "engine/llama_model.h"
#include <cstdint>
#include <memory>
#include <string>
#include <vector>
namespace engine::cpu {
// Restricted native CPU Falcon-H1 text decoder, one sequence. Implements
// parallel Mamba2 and GQA in each block; token IDs supplied by caller.
// Optional learned biases/norms and unsupported metadata fail closed.
class FalconH1Model {
public:
    class Snapshot {friend class FalconH1Model;std::shared_ptr<const int> owner_;std::size_t pos_=0;std::vector<std::vector<float>> keys_,values_,conv_,ssm_;};
    // q8_activations: pack activations for 12/14/8-type matrices (default on). False = lossless FP32 path.
    FalconH1Model(const std::string&,std::size_t context,std::uint64_t max_weight_bytes,bool q8_activations=true);
    ~FalconH1Model();FalconH1Model(FalconH1Model&&) noexcept;FalconH1Model& operator=(FalconH1Model&&) noexcept;
    FalconH1Model(const FalconH1Model&)=delete;FalconH1Model& operator=(const FalconH1Model&)=delete;
    std::size_t position() const noexcept;std::size_t vocab_size() const noexcept;
    std::vector<float> decode(std::int32_t token);std::vector<float> prefill(const std::vector<std::int32_t>& tokens);
    Snapshot snapshot() const;void restore(const Snapshot&);void reset() noexcept;
    void set_tensor_observer(TensorObserver,void* user=nullptr) noexcept;
private:struct Impl;std::unique_ptr<Impl> impl_;
};
}
