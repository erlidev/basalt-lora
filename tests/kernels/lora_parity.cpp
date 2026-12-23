// tests/kernels/lora_parity.cpp - test for the LoRA kernels (basalt/kernels/lora.hpp).
//
// Checked, for Mistral 5's and Muse Glimmer's fused projections (three parts over q, k and v, with columns between
// them that no part names) and a single-part output projection:
//
//   1. y + scale * B (A x) against a host reference in double that reads the same BF16 bits of A and B and the same
//      inputs (FP32 rows, BF16 rows, q8_1 blocks as their codes times their scale), for window and prompt-chunk rows;
//   2. the columns no part names are left bit for bit as they were;
//   3. a row's result does not depend on the rows beside it: row r of a call of many rows is bitwise row r alone.
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/lora.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

namespace bk = basalt::kernels;

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

template <class T>
T* dev(const std::vector<T>& v) {
    T* p = nullptr;
    check(cudaMalloc(&p, std::max<size_t>(v.size() * sizeof(T), 16)), "cudaMalloc");
    check(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "copy in");
    return p;
}

struct Case {
    const char* name;
    int64_t K, ld_y;
    std::vector<int64_t> col0, cols;
};

// x [rows][K] in `fmt` (its host values as the kernels read them in xf), y [rows][ld_y]; true when every check holds
bool run(const Case& c, bk::LoraIn fmt, int rows, bool wide, std::mt19937& rng) {
    const int r = 32, parts = (int) c.cols.size();
    std::normal_distribution<float> nd(0.f, 1.f);
    bk::LoraProj l;
    l.K = c.K, l.r = r, l.parts = parts, l.scale = 1.75f;
    int64_t brows = 0;
    for (int p = 0; p < parts; ++p) l.col0[p] = c.col0[p], l.cols[p] = c.cols[p], brows += c.cols[p];
    const char* why = nullptr;
    if (!bk::lora_shape_ok(l, why)) {
        std::fprintf(stderr, "%s: shape refused: %s\n", c.name, why);
        return false;
    }
    std::vector<uint16_t> a((size_t) l.ranks() * c.K), b((size_t) brows * r);
    for (auto& v : a) v = bk::bf16_from_f32(0.02f * nd(rng));
    for (auto& v : b) v = bk::bf16_from_f32(0.05f * nd(rng));
    // the input as the kernels read it (xf) and as they are given it (raw)
    std::vector<float> xf((size_t) rows * c.K);
    std::vector<uint8_t> raw;
    if (fmt == bk::LoraIn::F32) {
        for (auto& v : xf) v = nd(rng);
        raw.resize(xf.size() * 4);
        std::memcpy(raw.data(), xf.data(), raw.size());
    } else if (fmt == bk::LoraIn::BF16) {
        raw.resize(xf.size() * 2);
        for (size_t i = 0; i < xf.size(); ++i) {
            const uint16_t h = bk::bf16_from_f32(nd(rng));
            xf[i] = bk::f32_from_bf16(h);
            std::memcpy(raw.data() + 2 * i, &h, 2);
        }
    } else {   // q8_1: fp16 scale, fp16 sum, 32 codes
        const size_t blocks = xf.size() / 32;
        raw.assign(blocks * 36, 0);
        for (size_t ib = 0; ib < blocks; ++ib) {
            const __half d = __float2half(0.01f + 0.05f * std::fabs(nd(rng)));
            const float df = __half2float(d);
            std::memcpy(raw.data() + ib * 36, &d, 2);
            for (int i = 0; i < 32; ++i) {
                const int8_t q = (int8_t) std::max(-127, std::min(127, (int) std::lround(40.f * nd(rng))));
                raw[ib * 36 + 4 + i] = (uint8_t) q;
                xf[ib * 32 + i] = df * (float) q;
            }
        }
    }
    std::vector<float> y0((size_t) rows * c.ld_y);
    for (auto& v : y0) v = nd(rng);
    // the reference
    std::vector<double> want(y0.begin(), y0.end());
    double mag = 0;
    for (int row = 0; row < rows; ++row) {
        std::vector<double> t(l.ranks(), 0.0);
        for (int j = 0; j < l.ranks(); ++j)
            for (int64_t k = 0; k < c.K; ++k)
                t[j] += (double) bk::f32_from_bf16(a[(size_t) j * c.K + k]) * xf[(size_t) row * c.K + k];
        int64_t bo = 0;
        for (int p = 0; p < parts; ++p) {
            for (int64_t i = 0; i < c.cols[p]; ++i) {
                double s = 0;
                for (int q = 0; q < r; ++q) s += (double) bk::f32_from_bf16(b[(size_t) (bo + i) * r + q]) * t[p * r + q];
                want[(size_t) row * c.ld_y + c.col0[p] + i] += l.scale * s;
                mag = std::max(mag, std::fabs(l.scale * s));
            }
            bo += c.cols[p];
        }
    }
    uint16_t* da = dev(a);
    uint16_t* db = dev(b);
    l.a = da, l.b = db;
    uint8_t* dx = dev(raw);
    float* dy = dev(y0);
    float* dt = nullptr;
    check(cudaMalloc(&dt, (size_t) rows * bk::lora_t_stride(l, wide) * 4), "cudaMalloc t");
    bk::lora_down(l, dx, fmt, c.K, rows, dt, wide, nullptr);
    bk::lora_up(l, dt, rows, dy, c.ld_y, wide, nullptr);
    check(cudaDeviceSynchronize(), "run");
    std::vector<float> got(y0.size());
    check(cudaMemcpy(got.data(), dy, got.size() * 4, cudaMemcpyDeviceToHost), "copy out");
    // the same rows one at a time: bitwise
    std::vector<float> alone(y0.size());
    for (int row = 0; row < rows; row += std::max(1, rows / 5)) {
        float* dy1 = dev(std::vector<float>(y0.begin() + (size_t) row * c.ld_y, y0.begin() + (size_t) (row + 1) * c.ld_y));
        const uint8_t* x1 = dx + (fmt == bk::LoraIn::F32 ? (size_t) row * c.K * 4 : fmt == bk::LoraIn::BF16 ? (size_t) row * c.K * 2
                                                                                                         : (size_t) row * c.K / 32 * 36);
        bk::lora_down(l, x1, fmt, c.K, 1, dt, wide, nullptr);
        bk::lora_up(l, dt, 1, dy1, c.ld_y, wide, nullptr);
        check(cudaMemcpy(alone.data() + (size_t) row * c.ld_y, dy1, (size_t) c.ld_y * 4, cudaMemcpyDeviceToHost), "copy out 1");
        cudaFree(dy1);
    }
    bool ok = true;
    double worst = 0;
    int64_t untouched_bad = 0, alone_bad = 0;
    std::vector<bool> named(c.ld_y, false);
    for (int p = 0; p < parts; ++p)
        for (int64_t i = 0; i < c.cols[p]; ++i) named[c.col0[p] + i] = true;
    for (int row = 0; row < rows; ++row)
        for (int64_t col = 0; col < c.ld_y; ++col) {
            const size_t i = (size_t) row * c.ld_y + col;
            if (!named[col]) {
                untouched_bad += std::memcmp(&got[i], &y0[i], 4) != 0;
                continue;
            }
            worst = std::max(worst, std::fabs(got[i] - want[i]) / (mag > 0 ? mag : 1));
            if (row % std::max(1, rows / 5) == 0) alone_bad += std::memcmp(&got[i], &alone[i], 4) != 0;
        }
    const char* fmts[] = {"f32", "bf16", "q8_1"};
    if (worst > 2e-5 || untouched_bad || alone_bad) ok = false;
    std::printf("%-8s %-4s %-6s rows %5d: max error %.2e of the largest correction, untouched columns changed %lld, rows "
                "that differ alone %lld  %s\n",
                c.name, fmts[(int) fmt], wide ? "prompt" : "window", rows, worst, (long long) untouched_bad, (long long) alone_bad,
                ok ? "ok" : "FAIL");
    cudaFree(da), cudaFree(db), cudaFree(dx), cudaFree(dy), cudaFree(dt);
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    bool selftest = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--selftest") selftest = true;
        else { std::fprintf(stderr, "usage: lora_parity [--selftest]\n"); return 2; }
    }
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("lora_parity: no GPU, skipped\n");
        return 77;
    }
    std::mt19937 rng(1234);
    const Case cases[] = {
        // Mistral 5's DeltaProduct input: q|k|v then the output gate's 1536 columns
        {"m5.gdp", 3072, 18432, {0, 3072, 12288}, {3072, 9216, 4608}},
        // its sparse attention's q|k|v, and an output projection
        {"m5.sdsa", 3072, 4608, {0, 4096, 4352}, {4096, 256, 256}},
        {"m5.wo", 1536, 3072, {0}, {3072}},
        // Muse Glimmer's q|gate|k|v: the gate's 4096 columns between q and k
        {"mg.qgkv", 6656, 8704, {0, 8192, 8448}, {4096, 256, 256}},
    };
    bool ok = true;
    for (const Case& c : cases) {
        for (int rows : {1, 3, 16, 33}) ok &= run(c, bk::LoraIn::F32, rows, false, rng);
        ok &= run(c, bk::LoraIn::BF16, 7, false, rng);
        ok &= run(c, bk::LoraIn::Q8_1, 9, false, rng);
        for (int rows : {1, 40, 300}) ok &= run(c, bk::LoraIn::F32, rows, true, rng);
        ok &= run(c, bk::LoraIn::BF16, 129, true, rng);
    }
    if (!ok) return 1;
    if (selftest) std::printf("lora_parity OK\n");
    return 0;
}
