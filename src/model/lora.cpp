// src/model/lora.cpp - reading a PEFT LoRA adapter (basalt/model/lora.hpp).
#include "basalt/model/lora.hpp"

#include "basalt/core/model_file.hpp"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/f16_bits.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>

namespace basalt::model {
namespace {

using core::Json;

bool read_file(const std::string& path, std::string& out, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = path + ": cannot open";
        return false;
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    out = ss.str();
    return true;
}

bool truthy(const Json* j) { return j && (j->type == Json::Type::Bool ? j->b : j->is_number() && j->num() != 0); }
bool nonempty(const Json* j) {
    if (!j || j->type == Json::Type::Null) return false;
    if (j->is_array()) return j->count > 0;
    if (j->is_object()) return !j->members.empty();
    return true;
}

// "base_model.model.<module>.lora_A.weight" (or .lora_A.default.weight) -> <module>, 'A'.
bool split_name(const std::string& key, std::string& module, char& which) {
    static const char* kPrefix = "base_model.model.";
    if (key.rfind(kPrefix, 0) != 0) return false;
    std::string rest = key.substr(std::strlen(kPrefix));
    for (const char* suf : {".lora_A.weight", ".lora_B.weight", ".lora_A.default.weight", ".lora_B.default.weight"}) {
        const size_t n = std::strlen(suf);
        if (rest.size() > n && rest.compare(rest.size() - n, n, suf) == 0) {
            module = rest.substr(0, rest.size() - n);
            which = suf[6];
            return true;
        }
    }
    return false;
}

}  // namespace

bool LoraAdapter::load(const std::string& dir, std::string& err) {
    dir_ = dir;
    modules_.clear();
    std::string text;
    if (!read_file(dir + "/adapter_config.json", text, err)) return false;
    Json cfg;
    if (!core::parse_json(text.data(), text.size(), cfg, err) || !cfg.is_object()) {
        err = dir + "/adapter_config.json: " + (err.empty() ? "not a JSON object" : err);
        return false;
    }
    const auto str = [&](const char* k) { const Json* j = cfg.get(k); return j && j->is_string() ? j->s : std::string(); };
    const auto refuse = [&](const std::string& why) {
        err = dir + "/adapter_config.json: " + why;
        return false;
    };
    if (str("peft_type") != "LORA") return refuse("peft_type is " + (str("peft_type").empty() ? "missing" : str("peft_type")) + ", not LORA");
    const Json* r = cfg.get("r");
    const Json* alpha = cfg.get("lora_alpha");
    if (!r || !r->is_number() || r->num() < 1 || !alpha || !alpha->is_number()) return refuse("needs a numeric r and lora_alpha");
    if (truthy(cfg.get("use_dora"))) return refuse("DoRA (use_dora) is not taken");
    if (truthy(cfg.get("fan_in_fan_out"))) return refuse("fan_in_fan_out is not taken");
    if (truthy(cfg.get("lora_bias"))) return refuse("lora_bias is not taken");
    if (!str("bias").empty() && str("bias") != "none") return refuse("bias is " + str("bias") + ", only none is taken");
    if (nonempty(cfg.get("modules_to_save"))) return refuse("modules_to_save (whole replaced modules) is not taken");
    if (nonempty(cfg.get("rank_pattern")) || nonempty(cfg.get("alpha_pattern")))
        return refuse("per-module ranks or alphas (rank_pattern, alpha_pattern) are not taken");
    r_ = (int) r->num();
    alpha_ = (float) alpha->num();
    scale_ = truthy(cfg.get("use_rslora")) ? alpha_ / std::sqrt((float) r_) : alpha_ / (float) r_;

    const std::string path = dir + "/adapter_model.safetensors";
    std::string bytes;
    if (!read_file(path, bytes, err)) return false;
    uint64_t hlen = 0;
    if (bytes.size() < 8 || (std::memcpy(&hlen, bytes.data(), 8), hlen > bytes.size() - 8)) {
        err = path + ": not a safetensors file";
        return false;
    }
    Json head;
    if (!core::parse_json(bytes.data() + 8, (size_t) hlen, head, err) || !head.is_object()) {
        err = path + ": header: " + (err.empty() ? "not a JSON object" : err);
        return false;
    }
    const size_t data0 = 8 + (size_t) hlen;
    for (const auto& [key, t] : head.members) {
        if (key == "__metadata__") continue;
        std::string module;
        char which = 0;
        if (!split_name(key, module, which)) {
            err = path + ": " + key + " is not a LoRA A or B weight under base_model.model.";
            return false;
        }
        const Json* dt = t.get("dtype");
        const Json* shape = t.get("shape");
        const Json* off = t.get("data_offsets");
        if (!dt || !dt->is_string() || !shape || !shape->is_array() || shape->count != 2 || !off || !off->is_array() ||
            off->count != 2) {
            err = path + ": " + key + ": needs a dtype, a two-value shape and data_offsets";
            return false;
        }
        const int64_t rows = shape->items[0].i64(), cols = shape->items[1].i64();
        const uint64_t b0 = off->items[0].u64(), b1 = off->items[1].u64();
        const size_t es = dt->s == "F32" ? 4 : (dt->s == "BF16" || dt->s == "F16") ? 2 : 0;
        if (es == 0) {
            err = path + ": " + key + ": dtype " + dt->s + " (F32, BF16 or F16 are taken)";
            return false;
        }
        if (rows <= 0 || cols <= 0 || b1 < b0 || b1 - b0 != (uint64_t) rows * cols * es || data0 + b1 > bytes.size()) {
            err = path + ": " + key + ": its bytes do not match its shape";
            return false;
        }
        LoraModule& m = modules_[module];
        std::vector<float>& v = which == 'A' ? m.a : m.b;
        v.resize((size_t) rows * cols);
        const char* src = bytes.data() + data0 + b0;
        for (size_t i = 0; i < v.size(); ++i) {
            if (es == 4) {
                std::memcpy(&v[i], src + 4 * i, 4);
            } else {
                uint16_t h;
                std::memcpy(&h, src + 2 * i, 2);
                v[i] = dt->s == "BF16" ? kernels::f32_from_bf16(h) : kernels::f32_from_f16(h);
            }
        }
        if (which == 'A') {
            if (rows != r_) {
                err = path + ": " + key + ": " + std::to_string(rows) + " rows, the config's r is " + std::to_string(r_);
                return false;
            }
            m.K = cols;
        } else {
            if (cols != r_) {
                err = path + ": " + key + ": " + std::to_string(cols) + " columns, the config's r is " + std::to_string(r_);
                return false;
            }
            m.N = rows;
        }
    }
    for (const auto& [name, m] : modules_)
        if (m.a.empty() || m.b.empty()) {
            err = path + ": " + name + " has only its lora_" + (m.a.empty() ? "B" : "A") + " weight";
            return false;
        }
    if (modules_.empty()) {
        err = path + ": no LoRA weights";
        return false;
    }
    return true;
}

const LoraModule* LoraAdapter::take(const std::string& name) {
    auto it = modules_.find(name);
    if (it == modules_.end()) return nullptr;
    it->second.taken = true;
    return &it->second;
}

std::vector<std::string> LoraAdapter::untaken() const {
    std::vector<std::string> v;
    for (const auto& [name, m] : modules_)
        if (!m.taken) v.push_back(name);
    return v;
}

std::string LoraAdapter::summary() const {
    char buf[96];
    std::snprintf(buf, sizeof buf, "r %d, alpha %g (scale %g), %zu modules, ", r_, (double) alpha_, (double) scale_,
                  modules_.size());
    return buf + dir_;
}

bool lora_stack(LoraAdapter& ad, const std::vector<LoraPartSpec>& parts, int64_t K, LoraHost& out, std::string& err) {
    out = LoraHost{};
    kernels::LoraProj& s = out.shape;
    s.K = K;
    s.r = ad.rank();
    s.scale = ad.scale();
    for (const LoraPartSpec& p : parts) {
        const LoraModule* m = ad.take(p.name);
        if (!m) continue;
        if (m->K != K || m->N != p.cols) {
            err = "--lora " + ad.dir() + ": " + p.name + " is [" + std::to_string(m->N) + "][" + std::to_string(m->K) +
                  "], the model's projection [" + std::to_string(p.cols) + "][" + std::to_string(K) + "]";
            return false;
        }
        if (s.parts == kernels::kLoraMaxParts) {
            err = "--lora: more than four adapted parts in one projection";
            return false;
        }
        s.col0[s.parts] = p.col0;
        s.cols[s.parts] = p.cols;
        ++s.parts;
        for (float v : m->a) out.a.push_back(kernels::bf16_from_f32(v));
        for (float v : m->b) out.b.push_back(kernels::bf16_from_f32(v));
    }
    if (s.parts == 0) return true;
    const char* why = nullptr;
    if (!kernels::lora_shape_ok(s, why)) {
        err = "--lora " + ad.dir() + ": " + parts.front().name + ": the kernels take " + why;
        return false;
    }
    return true;
}

}  // namespace basalt::model
