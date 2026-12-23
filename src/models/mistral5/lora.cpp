// src/models/mistral5/lora.cpp - --lora on Mistral 5: a PEFT adapter of the release's attention projections
// (layers.N.attention.wq, wk, wv and wo of the DeltaProduct and sparse attention mixers, the release's own names) beside
// the pack's products, on the main card. q, k and v land on the first rows of the fused input projection (gdp_in: q|k|v,
// then the output gate, which no adapter module names; attn_qkv: q|k|v), wo beside the output projection.
#include "basalt/log.hpp"
#include "basalt/model/lora.hpp"
#include "models/mistral5/model.hpp"

#include <cuda_runtime.h>

#include <algorithm>

namespace basalt::models::mistral5 {

bool Mistral5Model::load_lora(const model::LoadRequest& req, std::string& err) {
    if (req.lora.empty()) return true;
    model::LoraAdapter ad;
    if (!ad.load(req.lora, err)) return false;
    const Geometry& g = pack_.geo;
    const GdpShape& s = g.gdp;
    const int64_t E = g.n_embd, qd = (int64_t) g.n_head * g.head_dim, hd = g.head_dim;
    uint64_t bytes = 0;
    int adapted = 0;
    int64_t stride_win = 0, stride_wide = 0;   // the floats of t a row takes, as lora_down writes it
    // a projection's parts to the card; `proj` keeps its shape, its matrices' addresses filled in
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
    for (BlockWeights& w : blocks_[0]) {
        if (w.b.kind == Kind::Mlp) continue;
        const std::string p = "layers." + std::to_string(w.b.layer) + ".attention.";
        bool ok;
        if (w.b.kind == Kind::Gdp) {
            ok = upload({{p + "wq", 0, s.q_cols()}, {p + "wk", s.q_cols(), s.k_cols()},
                         {p + "wv", (int64_t) s.q_cols() + s.k_cols(), s.v_cols()}}, E, w.gdp.lora_in) &&
                 upload({{p + "wo", 0, E}}, s.out_cols(), w.gdp.lora_out);
            adapted += w.gdp.lora_in.on() || w.gdp.lora_out.on();
        } else {
            ok = upload({{p + "wq", 0, qd}, {p + "wk", qd, hd}, {p + "wv", qd + hd, hd}}, E, w.sdsa.lora_qkv) &&
                 upload({{p + "wo", 0, E}}, qd, w.sdsa.lora_out);
            adapted += w.sdsa.lora_qkv.on() || w.sdsa.lora_out.on();
        }
        if (!ok) return false;
    }
    const std::vector<std::string> left = ad.untaken();
    if (!left.empty()) {
        err = "--lora " + req.lora + ": " + std::to_string(left.size()) + " of its modules are not projections Basalt adapts on "
              "Mistral 5 (the attention's wq, wk, wv and wo), e.g. " + left.front();
        return false;
    }
    // a window's rows (kBatchCap at most, under kLoraSlice) or a prompt chunk's (kLoraRows at most)
    lora_t_ = static_cast<float*>(device_buf((uint64_t) std::max(kLoraSlice * stride_win, kLoraRows * stride_wide) * 4));
    lora_x_ = static_cast<float*>(device_buf((uint64_t) kLoraSlice * std::max<int64_t>(s.out_cols(), qd) * 4));
    if (!lora_t_ || !lora_x_) {
        err = "--lora: out of device memory for its scratch";
        return false;
    }
    weight_bytes_ += bytes;
    basalt::log::info("basalt mistral5", "lora: %s; %d mixers adapted, %.0f MiB on the card", ad.summary().c_str(), adapted,
                      (double) bytes / (1 << 20));
    return true;
}

}  // namespace basalt::models::mistral5
