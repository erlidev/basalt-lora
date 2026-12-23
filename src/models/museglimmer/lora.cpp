// src/models/museglimmer/lora.cpp - --lora on Muse Glimmer 1.5: a PEFT adapter of the text model's attention projections
// (model.language_model.layers.N.self_attn.q_proj, k_proj, v_proj and o_proj, the Hugging Face checkpoint's names)
// beside the pack's products on one card. q, k and v land on their rows of the fused attn_qgkv (q, then the gate, which
// no adapter module names, then k and v), o_proj beside attn_output. NVFP4 and 8-bit packs; not STQ (whose output
// product reads the attention's own prepared rows), not a split.
#include "basalt/log.hpp"
#include "basalt/model/lora.hpp"
#include "models/museglimmer/model.hpp"
#include "models/museglimmer/prompt.hpp"

#include <cuda_runtime.h>

#include <algorithm>

namespace basalt::models::museglimmer {

bool MuseGlimmerModel::load_lora(const model::LoadRequest& req, std::string& err) {
    if (req.lora.empty()) return true;
    if (cut_.split()) {
        err = "--lora runs on one card, not --gpu-mode split";
        return false;
    }
    if (pack_.has_stq) {
        err = "--lora takes an NVFP4 or 8-bit pack, not an STQ_PAIR1 one";
        return false;
    }
    model::LoraAdapter ad;
    if (!ad.load(req.lora, err)) return false;
    const Geometry& g = pack_.geo;
    const int64_t E = g.n_embd, qd = (int64_t) g.n_head * g.hd, kd = (int64_t) g.n_kv * g.hd;
    uint64_t bytes = 0;
    int adapted = 0;
    int64_t stride_win = 0, stride_wide = 0;   // the floats of t a row takes, as lora_down writes it
    const auto upload = [&](const std::vector<model::LoraPartSpec>& parts, int64_t K, kernels::LoraProj& proj) {
        model::LoraHost h;
        if (!model::lora_stack(ad, parts, K, h, err)) return false;
        if (h.shape.parts == 0) return true;
        auto* a = static_cast<uint16_t*>(device_buf(h.a.size() * 2));
        auto* b = static_cast<uint16_t*>(device_buf(h.b.size() * 2));
        if (!a || !b || cudaMemcpy(a, h.a.data(), h.a.size() * 2, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(b, h.b.data(), h.b.size() * 2, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "--lora: out of device memory";
            return false;
        }
        bytes += (h.a.size() + h.b.size()) * 2;
        proj = h.shape;
        proj.a = a;
        proj.b = b;
        stride_win = std::max(stride_win, kernels::lora_t_stride(proj, false));
        stride_wide = std::max(stride_wide, kernels::lora_t_stride(proj, true));
        return true;
    };
    for (int l = 0; l < g.n_layers; ++l) {
        LayerWeights& w = layers_[(size_t) l];
        const std::string p = "model.language_model.layers." + std::to_string(l) + ".self_attn.";
        if (!upload({{p + "q_proj", 0, qd}, {p + "k_proj", 2 * qd, kd}, {p + "v_proj", 2 * qd + kd, kd}}, E, w.lora_qkv) ||
            !upload({{p + "o_proj", 0, E}}, qd, w.lora_o))
            return false;
        adapted += w.lora_qkv.on() || w.lora_o.on();
    }
    const std::vector<std::string> left = ad.untaken();
    if (!left.empty()) {
        err = "--lora " + req.lora + ": " + std::to_string(left.size()) + " of its modules are not projections Basalt adapts on "
              "Muse Glimmer (the text layers' q_proj, k_proj, v_proj and o_proj), e.g. " + left.front();
        return false;
    }
    const int64_t floats[3] = {window_rows() * stride_win, kRows * stride_win, kChunk * stride_wide};
    for (int i = 0; i < 3; ++i)
        if (!(lora_t_[i] = static_cast<float*>(device_buf((uint64_t) floats[i] * 4)))) {
            err = "--lora: out of device memory for its scratch";
            return false;
        }
    weight_bytes_ += bytes;
    basalt::log::info("basalt museglimmer", "lora: %s; %d layers adapted, %.0f MiB on the card", ad.summary().c_str(), adapted,
                      (double) bytes / (1 << 20));
    return true;
}

}  // namespace basalt::models::museglimmer
