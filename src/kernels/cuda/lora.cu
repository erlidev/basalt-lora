// src/kernels/cuda/lora.cu - a low-rank adapter's two products beside a projection (basalt/kernels/lora.hpp).
#include "basalt/kernels/lora.hpp"
#include "basalt/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace basalt::kernels {
namespace {

constexpr int kWindowWarps = 8;    // a window's down product: a warp per (row, rank), eight ranks a block
constexpr int kTileRows = 32;      // a prompt chunk's down product: 32 rows a block, a thread per rank
constexpr int kTileK = 32;
constexpr int kUpRows = 16;        // the up product: 256 output columns and 16 rows a block

// Eight BF16 values (one 16-byte load, the first in the low half of the first word) as floats.
__device__ __forceinline__ void bf16x8(const uint4 v, float* f) {
    f[0] = __uint_as_float(v.x << 16), f[1] = __uint_as_float(v.x & 0xffff0000u);
    f[2] = __uint_as_float(v.y << 16), f[3] = __uint_as_float(v.y & 0xffff0000u);
    f[4] = __uint_as_float(v.z << 16), f[5] = __uint_as_float(v.z & 0xffff0000u);
    f[6] = __uint_as_float(v.w << 16), f[7] = __uint_as_float(v.w & 0xffff0000u);
}

// Input values k .. k + 7 (k a multiple of 8) of the row that starts at value `off` of x.
template <LoraIn F>
__device__ __forceinline__ void load8(const void* __restrict__ x, int64_t off, int64_t k, float* f) {
    if constexpr (F == LoraIn::F32) {
        const float4* p = reinterpret_cast<const float4*>(static_cast<const float*>(x) + off + k);
        const float4 u = p[0], v = p[1];
        f[0] = u.x, f[1] = u.y, f[2] = u.z, f[3] = u.w, f[4] = v.x, f[5] = v.y, f[6] = v.z, f[7] = v.w;
    } else if constexpr (F == LoraIn::BF16) {
        bf16x8(*reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(x) + off + k), f);
    } else {   // q8_1: 36 bytes per 32 values, the fp16 scale first, the codes from byte 4
        const int64_t v = off + k;
        const uint8_t* blk = static_cast<const uint8_t*>(x) + (v >> 5) * 36;
        const float d = __half2float(*reinterpret_cast<const __half*>(blk));
        const int* q = reinterpret_cast<const int*>(blk + 4 + (v & 31));
        const int w0 = q[0], w1 = q[1];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            f[i] = d * (float) (int8_t) (w0 >> (8 * i));
            f[4 + i] = d * (float) (int8_t) (w1 >> (8 * i));
        }
    }
}

// t[row][j] = A[j] . x[row]: lane l sums values 8l .. 8l + 7 of every 256, then the warp's fixed butterfly.
template <LoraIn F>
__global__ void __launch_bounds__(kWindowWarps * 32) down_window(const uint16_t* __restrict__ a, int ranks, int64_t K,
                                                                  const void* __restrict__ x, int64_t ld_x,
                                                                  float* __restrict__ t) {
    pdl_wait();
    const int lane = (int) threadIdx.x & 31;
    const int j = (int) blockIdx.x * kWindowWarps + ((int) threadIdx.x >> 5), row = (int) blockIdx.y;
    if (j >= ranks) return;
    const uint16_t* aj = a + (size_t) j * K;
    const int64_t off = (int64_t) row * ld_x;
    float acc = 0.0f;
    for (int64_t k = (int64_t) lane * 8; k < K; k += 256) {
        float xv[8], av[8];
        load8<F>(x, off, k, xv);
        bf16x8(*reinterpret_cast<const uint4*>(aj + k), av);
#pragma unroll
        for (int i = 0; i < 8; ++i) acc = fmaf(av[i], xv[i], acc);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) t[(size_t) row * ranks + j] = acc;
}

// A prompt chunk's: 32 rows a block in shared memory, 32 values at a time; thread j sums rank j of every row in value order.
template <LoraIn F>
__global__ void __launch_bounds__(kLoraMaxRanks) down_wide(const uint16_t* __restrict__ a, int ranks, int64_t K,
                                                            const void* __restrict__ x, int64_t ld_x, int rows,
                                                            float* __restrict__ t) {
    pdl_wait();
    __shared__ __align__(16) float xs[kTileRows][kTileK];
    const int j = (int) threadIdx.x, r0 = (int) blockIdx.x * kTileRows;
    const int lr = j >> 2, lk = (j & 3) * 8;   // the 8 values this thread stages
    const bool live = r0 + lr < rows;
    const uint16_t* aj = a + (size_t) (j < ranks ? j : 0) * K;
    float acc[kTileRows];
#pragma unroll
    for (int i = 0; i < kTileRows; ++i) acc[i] = 0.0f;
    for (int64_t k0 = 0; k0 < K; k0 += kTileK) {
        float v[8];
        if (live) {
            load8<F>(x, (int64_t) (r0 + lr) * ld_x, k0 + lk, v);
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) v[i] = 0.0f;
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) xs[lr][lk + i] = v[i];
        __syncthreads();
        if (j < ranks) {
            float av[kTileK];
#pragma unroll
            for (int q = 0; q < kTileK / 8; ++q) bf16x8(*reinterpret_cast<const uint4*>(aj + k0 + 8 * q), av + 8 * q);
#pragma unroll
            for (int rr = 0; rr < kTileRows; ++rr) {
                float s = acc[rr];
#pragma unroll
                for (int kk = 0; kk < kTileK; kk += 4) {
                    const float4 xv = *reinterpret_cast<const float4*>(&xs[rr][kk]);
                    s = fmaf(av[kk], xv.x, s);
                    s = fmaf(av[kk + 1], xv.y, s);
                    s = fmaf(av[kk + 2], xv.z, s);
                    s = fmaf(av[kk + 3], xv.w, s);
                }
                acc[rr] = s;
            }
        }
        __syncthreads();
    }
    if (j >= ranks) return;
#pragma unroll
    for (int rr = 0; rr < kTileRows; ++rr)
        if (r0 + rr < rows) t[(size_t) (r0 + rr) * ranks + j] = acc[rr];
}

// y[row][col0[p] + i] += scale * B_p[i] . t[row][p]: a thread per output column, its B row in registers, 16 rows a block.
template <int R>
__global__ void __launch_bounds__(256) up_add(const LoraProj l, const float* __restrict__ t, int rows,
                                               float* __restrict__ y, int64_t ld_y) {
    pdl_wait();
    __shared__ float ts[kUpRows][kLoraMaxRanks];
    const int ranks = l.parts * R;
    const int r0 = (int) blockIdx.y * kUpRows;
    const int nr = rows - r0 < kUpRows ? rows - r0 : kUpRows;
    for (int i = (int) threadIdx.x; i < nr * ranks; i += (int) blockDim.x)
        ts[i / ranks][i % ranks] = t[(size_t) (r0 + i / ranks) * ranks + i % ranks];
    __syncthreads();
    int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x, brow = 0;
    int p = 0;
    while (p < l.parts && i >= l.cols[p]) {
        i -= l.cols[p];
        brow += l.cols[p];
        ++p;
    }
    if (p >= l.parts) return;
    const uint16_t* bi = l.b + (size_t) (brow + i) * R;
    float bv[R];
#pragma unroll
    for (int q = 0; q < R / 8; ++q) bf16x8(*reinterpret_cast<const uint4*>(bi + 8 * q), bv + 8 * q);
    float* yc = y + l.col0[p] + i;
    const float* tp = &ts[0][p * R];
    for (int rr = 0; rr < nr; ++rr) {
        float s = 0.0f;
#pragma unroll
        for (int q = 0; q < R; ++q) s = fmaf(bv[q], tp[rr * kLoraMaxRanks + q], s);
        yc[(size_t) (r0 + rr) * ld_y] += l.scale * s;
    }
}

template <LoraIn F>
void down_of(const LoraProj& l, const void* x, int64_t ld_x, int rows, float* t, bool wide, cudaStream_t st) {
    if (wide && F != LoraIn::Q8_1)
        launch_pdl(down_wide<F>, dim3((unsigned) ((rows + kTileRows - 1) / kTileRows)), dim3(kLoraMaxRanks), 0, st, l.a,
                   l.ranks(), l.K, x, ld_x, rows, t);
    else
        launch_pdl(down_window<F>, dim3((unsigned) ((l.ranks() + kWindowWarps - 1) / kWindowWarps), (unsigned) rows),
                   dim3(kWindowWarps * 32), 0, st, l.a, l.ranks(), l.K, x, ld_x, t);
}

}  // namespace

void lora_down(const LoraProj& l, const void* x, LoraIn fmt, int64_t ld_x, int rows, float* t, bool wide, void* stream) {
    if (rows <= 0) return;
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    switch (fmt) {
    case LoraIn::F32: down_of<LoraIn::F32>(l, x, ld_x, rows, t, wide, st); break;
    case LoraIn::BF16: down_of<LoraIn::BF16>(l, x, ld_x, rows, t, wide, st); break;
    case LoraIn::Q8_1: down_of<LoraIn::Q8_1>(l, x, ld_x, rows, t, wide, st); break;
    }
}

void lora_up(const LoraProj& l, const float* t, int rows, float* y, int64_t ld_y, void* stream) {
    if (rows <= 0) return;
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const dim3 grid((unsigned) ((l.b_rows() + 255) / 256), (unsigned) ((rows + kUpRows - 1) / kUpRows));
    switch (l.r) {
    case 8: launch_pdl(up_add<8>, grid, dim3(256), 0, st, l, t, rows, y, ld_y); break;
    case 16: launch_pdl(up_add<16>, grid, dim3(256), 0, st, l, t, rows, y, ld_y); break;
    case 32: launch_pdl(up_add<32>, grid, dim3(256), 0, st, l, t, rows, y, ld_y); break;
    case 64: launch_pdl(up_add<64>, grid, dim3(256), 0, st, l, t, rows, y, ld_y); break;
    default: throw std::runtime_error("lora_up: rank " + std::to_string(l.r) + " is not 8, 16, 32 or 64");
    }
}

}  // namespace basalt::kernels
