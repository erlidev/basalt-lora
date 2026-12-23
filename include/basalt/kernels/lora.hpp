// include/basalt/kernels/lora.hpp - a low-rank adapter's correction beside a projection's own product:
// y[:, col0[p] + i] += scale * (B_p . (A_p . x))[i] for each part p of the projection (a fused matrix such as q|k|v holds
// up to kLoraMaxParts adapters, each over its own output columns), in two launches: lora_down (t = x . A^T, every part's
// A stacked into one matrix over the same input) and lora_up (y += scale * t_p . B_p^T, into the product's output).
//
// The adapter's matrices are BF16, the products on the tensor cores (m16n8k16, FP32 sums; an FP32 or q8_1 input as a
// BF16 high and low half, so it keeps about 16 bits). lora_down cuts K into fixed slices (kLoraWindowSlice values for a
// window, kLoraWideSlice for a prompt chunk), writes each slice's sums, and lora_up adds them in slice order: a value's
// reduction order is fixed by K and the mode alone, so a row's correction does not depend on the rows beside it.
#pragma once

#include <cstdint>

namespace basalt::kernels {

constexpr int kLoraMaxParts = 4;
constexpr int kLoraMaxRanks = 128;   ///< the rank times the parts, at most
constexpr int kLoraWindowSlice = 256;   ///< lora_down's K slice in a window (few rows: many slices keep the card busy)
constexpr int kLoraWideSlice = 2048;    ///< and in a prompt chunk

/// A projection's adapter on the card. a: [parts * r][K], the parts' A one after the other; b: each part's B
/// [cols[p]][r] one after the other. Part p adds to the output columns col0[p] .. col0[p] + cols[p] - 1.
struct LoraProj {
    const uint16_t* a = nullptr;
    const uint16_t* b = nullptr;
    int64_t K = 0;
    int r = 0, parts = 0;
    int64_t col0[kLoraMaxParts] = {}, cols[kLoraMaxParts] = {};
    float scale = 1.0f;
    bool on() const { return a != nullptr; }
    int ranks() const { return r * parts; }
    int64_t b_rows() const {
        int64_t n = 0;
        for (int p = 0; p < parts; ++p) n += cols[p];
        return n;
    }
};

/// The input rows' format: FP32, BF16, or q8_1 blocks (fp16 scale and sum, then 32 codes; 36 bytes per 32 values).
enum class LoraIn { F32, BF16, Q8_1 };

/// Whether lora_down and lora_up take this shape: a rank of 8, 16, 32 or 64, at most kLoraMaxParts parts and
/// kLoraMaxRanks ranks, K a multiple of 32. False with the reason in `why`.
inline bool lora_shape_ok(const LoraProj& l, const char*& why) {
    why = nullptr;
    if (l.r != 8 && l.r != 16 && l.r != 32 && l.r != 64) why = "a rank of 8, 16, 32 or 64";
    else if (l.parts < 1 || l.parts > kLoraMaxParts) why = "one to four parts in a projection";
    else if (l.ranks() > kLoraMaxRanks) why = "at most 128 ranks over a projection's parts";
    else if (l.K <= 0 || l.K % 32 != 0) why = "an input width that is a multiple of 32";
    return why == nullptr;
}

/// The K slices of lora_down in this mode, and the floats of t a row takes: [slices][l.ranks()].
inline int lora_slices(int64_t K, bool wide) {
    const int64_t s = wide ? kLoraWideSlice : kLoraWindowSlice;
    return (int) ((K + s - 1) / s);
}
inline int64_t lora_t_stride(const LoraProj& l, bool wide) { return (int64_t) lora_slices(l.K, wide) * l.ranks(); }

/// t [rows][lora_t_stride(l, wide)] = the slices' sums of x . A^T, x [rows] rows `ld_x` values apart in `fmt` (ld_x even,
/// a multiple of 32 for Q8_1). `wide`: a prompt chunk's rows, else a window's.
void lora_down(const LoraProj& l, const void* x, LoraIn fmt, int64_t ld_x, int rows, float* t, bool wide, void* stream);
/// y [rows] rows `ld_y` floats apart: columns col0[p] + i += scale * (t_p . B_p^T)[i], t as lora_down wrote it with the
/// same `wide`.
void lora_up(const LoraProj& l, const float* t, int rows, float* y, int64_t ld_y, bool wide, void* stream);

}  // namespace basalt::kernels
