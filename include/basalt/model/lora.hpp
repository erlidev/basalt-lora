// include/basalt/model/lora.hpp - a PEFT LoRA adapter read at start (--lora DIR: adapter_config.json and
// adapter_model.safetensors), applied at run time beside the pack's own products (basalt/kernels/lora.hpp): the pack is
// not changed. A model names the modules it adapts in PEFT's spelling of its source checkpoint and stacks them per fused
// projection for the kernels; an adapter module no model call takes is an error at start, not a silent no-op.
#pragma once

#include "basalt/kernels/lora.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace basalt::model {

/// One adapted module as stored: A [r][K] and B [N][r], as floats.
struct LoraModule {
    int64_t K = 0, N = 0;
    std::vector<float> a, b;
    bool taken = false;
};

class LoraAdapter {
public:
    /// Reads `dir`. Refuses what it would not apply as PEFT does: a type other than LORA, DoRA, biases, modules_to_save,
    /// per-module ranks or alphas, fan_in_fan_out, or tensors that do not pair up as A [r][K] and B [N][r].
    bool load(const std::string& dir, std::string& err);
    bool empty() const { return modules_.empty(); }
    int rank() const { return r_; }
    /// lora_alpha / r (lora_alpha / sqrt(r) with use_rslora).
    float scale() const { return scale_; }
    const std::string& dir() const { return dir_; }
    size_t size() const { return modules_.size(); }
    /// The module PEFT calls `name` (its path in the model, without "base_model.model."), or null; marks it taken.
    const LoraModule* take(const std::string& name);
    /// The modules no call took.
    std::vector<std::string> untaken() const;
    /// "r 32, alpha 32 (scale 1), 160 modules, DIR".
    std::string summary() const;

private:
    std::string dir_;
    int r_ = 0;
    float alpha_ = 0, scale_ = 0;
    std::map<std::string, LoraModule> modules_;
};

/// A part of a fused projection: the adapter's module and the output columns it adds to.
struct LoraPartSpec {
    std::string name;
    int64_t col0 = 0, cols = 0;
};

/// The parts' matrices as the kernels take them: A stacked and the B one after the other in BF16, the shape in `shape`
/// (its pointers null, for the caller's copies on the card). A part the adapter does not name is left out; none of
/// them named gives shape.parts == 0. False on a module of another shape than the projection's, or a shape the kernels
/// do not take.
struct LoraHost {
    std::vector<uint16_t> a, b;
    kernels::LoraProj shape;
};
bool lora_stack(LoraAdapter& ad, const std::vector<LoraPartSpec>& parts, int64_t K, LoraHost& out, std::string& err);

}  // namespace basalt::model
