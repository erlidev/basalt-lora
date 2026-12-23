// src/kernels/cuda/lora.cu - a low-rank adapter's two products beside a projection (basalt/kernels/lora.hpp).
#include "basalt/kernels/lora.hpp"
#include "basalt/kernels/pdl.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace basalt::kernels {
namespace {

constexpr int kTileRows = 32;    // lora_down: a block's 32 rows (two m16 tiles) by 32 ranks (four n8 tiles) of one K slice
constexpr int kTileRanks = 32;
constexpr int kWindowWarps = 4;  // the warps that share a block's slice, each every n-th 16 values of it
constexpr int kWideWarps = 8;
constexpr int kUpRows = 16;      // lora_up: 16 rows a block, a thread per output column
constexpr int kUpThreads = 256;

// Eight BF16 values (one 16-byte load, the first in the low half of the first word) as floats.
__device__ __forceinline__ void bf16x8(const uint4 v, float* f) {
    f[0] = __uint_as_float(v.x << 16), f[1] = __uint_as_float(v.x & 0xffff0000u);
    f[2] = __uint_as_float(v.y << 16), f[3] = __uint_as_float(v.y & 0xffff0000u);
    f[4] = __uint_as_float(v.z << 16), f[5] = __uint_as_float(v.z & 0xffff0000u);
    f[6] = __uint_as_float(v.w << 16), f[7] = __uint_as_float(v.w & 0xffff0000u);
}

__device__ __forceinline__ uint32_t pack_bf16(float lo_k, float hi_k) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo_k, hi_k);   // .x (the lower K index) in the low half
    return *reinterpret_cast<const uint32_t*>(&v);
}

// c += a * b: m16n8k16, BF16 operands, FP32 sums.
__device__ __forceinline__ void mma_bf16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Input values v and v + 1 (v even) of x as floats.
template <LoraIn F>
__device__ __forceinline__ float2 load2(const void* __restrict__ x, int64_t v) {
    if constexpr (F == LoraIn::F32) {
        return *reinterpret_cast<const float2*>(static_cast<const float*>(x) + v);
    } else if constexpr (F == LoraIn::BF16) {
        const uint32_t u = *reinterpret_cast<const uint32_t*>(static_cast<const uint16_t*>(x) + v);
        return make_float2(__uint_as_float(u << 16), __uint_as_float(u & 0xffff0000u));
    } else {   // q8_1: 36 bytes per 32 values, the fp16 scale first, the codes from byte 4
        const uint8_t* blk = static_cast<const uint8_t*>(x) + (v >> 5) * 36;
        const float d = __half2float(*reinterpret_cast<const __half*>(blk));
        const uint16_t q = *reinterpret_cast<const uint16_t*>(blk + 4 + (v & 31));
        return make_float2(d * (float) (int8_t) (q & 0xff), d * (float) (int8_t) (q >> 8));
    }
}

// t[row][slice][j] = A[j] . x[row] over the slice's K values. A block: 32 rows, 32 ranks, one slice; its warps take every
// W-th 16 values of the slice on the tensor cores and add their sums in warp order. An FP32 or q8_1 input goes in as its
// BF16 high half and the BF16 rounding of what is left (two products), a BF16 input as it is.
template <LoraIn F, int W>
__global__ void __launch_bounds__(W * 32) down_mma(const uint16_t* __restrict__ a, int ranks, int64_t K, int slice_len,
                                                    const void* __restrict__ x, int64_t ld_x, int rows,
                                                    float* __restrict__ t, int64_t ld_t) {
    pdl_wait();
    __shared__ float red[W][kTileRows][kTileRanks + 1];
    const int lane = (int) threadIdx.x & 31, warp = (int) threadIdx.x >> 5;
    const int g = lane >> 2, q = lane & 3;
    const int n0 = (int) blockIdx.x * kTileRanks, m0 = (int) blockIdx.y * kTileRows;
    const int64_t kb = (int64_t) blockIdx.z * slice_len;
    const int64_t ke = kb + slice_len < K ? kb + slice_len : K;
    // this lane's input rows (two m16 tiles: rows g and g + 8 of each) and A rows (four n8 tiles: rank g of each)
    int64_t xoff[4];
    bool xlive[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = m0 + (i >> 1) * 16 + (i & 1) * 8 + g;
        xlive[i] = r < rows;
        xoff[i] = (int64_t) (xlive[i] ? r : 0) * ld_x;
    }
    const uint16_t* arow[4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int j = n0 + nt * 8 + g;
        arow[nt] = a + (size_t) (j < ranks ? j : 0) * K;
    }
    float acc[2][4][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[mt][nt][i] = 0.0f;
#pragma unroll 2
    for (int64_t k = kb + warp * 16; k < ke; k += W * 16) {
        const int64_t c0 = k + 2 * q, c1 = c0 + 8;
        uint32_t b[4][2];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            b[nt][0] = *reinterpret_cast<const uint32_t*>(arow[nt] + c0);
            b[nt][1] = *reinterpret_cast<const uint32_t*>(arow[nt] + c1);
        }
        // A fragment registers: {row g, k 2q}, {row g + 8, k 2q}, {row g, k 2q + 8}, {row g + 8, k 2q + 8}
        float2 v[2][4];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int ri = mt * 2 + (i & 1);
                v[mt][i] = xlive[ri] ? load2<F>(x, xoff[ri] + ((i >> 1) ? c1 : c0)) : make_float2(0.0f, 0.0f);
            }
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            uint32_t hi[4];
            if constexpr (F == LoraIn::BF16) {
#pragma unroll
                for (int i = 0; i < 4; ++i) hi[i] = pack_bf16(v[mt][i].x, v[mt][i].y);   // exact
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) mma_bf16(acc[mt][nt], hi, b[nt][0], b[nt][1]);
            } else {
                uint32_t lo[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const __nv_bfloat16 hx = __float2bfloat16_rn(v[mt][i].x), hy = __float2bfloat16_rn(v[mt][i].y);
                    const float rx = v[mt][i].x - __bfloat162float(hx), ry = v[mt][i].y - __bfloat162float(hy);
                    hi[i] = (uint32_t) __bfloat16_as_ushort(hx) | ((uint32_t) __bfloat16_as_ushort(hy) << 16);
                    lo[i] = pack_bf16(rx, ry);
                }
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    mma_bf16(acc[mt][nt], hi, b[nt][0], b[nt][1]);
                    mma_bf16(acc[mt][nt], lo, b[nt][0], b[nt][1]);
                }
            }
        }
    }
    // C fragment: {row g, rank 2q}, {row g, rank 2q + 1}, {row g + 8, rank 2q}, {row g + 8, rank 2q + 1}
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int i = 0; i < 4; ++i) red[warp][mt * 16 + g + (i >> 1) * 8][nt * 8 + 2 * q + (i & 1)] = acc[mt][nt][i];
    __syncthreads();
    for (int e = (int) threadIdx.x; e < kTileRows * kTileRanks; e += W * 32) {
        const int rr = e / kTileRanks, jj = e % kTileRanks;
        if (m0 + rr >= rows || n0 + jj >= ranks) continue;
        float s = red[0][rr][jj];
#pragma unroll
        for (int w = 1; w < W; ++w) s += red[w][rr][jj];
        t[(size_t) (m0 + rr) * ld_t + (size_t) blockIdx.z * ranks + n0 + jj] = s;
    }
}

// y[row][col0[p] + i] += scale * B_p[i] . t[row][p], t's slices added in order: a thread per output column, its B row in
// registers, 16 rows a block, the rows' outputs read before the sums so their loads are in flight together.
template <int R, int T>
__global__ void __launch_bounds__(T) up_add(const LoraProj l, const float* __restrict__ t, int slices, int rows,
                                             float* __restrict__ y, int64_t ld_y) {
    pdl_wait();
    __shared__ float ts[kUpRows][kLoraMaxRanks];
    const int ranks = l.parts * R;
    const int64_t ld_t = (int64_t) slices * ranks;
    const int r0 = (int) blockIdx.y * kUpRows;
    const int nr = rows - r0 < kUpRows ? rows - r0 : kUpRows;
    // the parts this block's columns are in: only their ranks are staged
    int64_t i = (int64_t) blockIdx.x * T, brow = 0;
    int pa = 0;
    while (pa < l.parts - 1 && i >= l.cols[pa]) i -= l.cols[pa++];
    int64_t last = (int64_t) blockIdx.x * T + T - 1;
    int pb = 0;
    while (pb < l.parts - 1 && last >= l.cols[pb]) last -= l.cols[pb++];
    const int j0 = pa * R, nj = (pb - pa + 1) * R;
    for (int e = (int) threadIdx.x; e < nr * nj; e += T) {
        const int rr = e / nj, j = j0 + e % nj;
        const float* tr = t + (size_t) (r0 + rr) * ld_t + j;
        float s = tr[0];
        for (int z = 1; z < slices; ++z) s += tr[(size_t) z * ranks];
        ts[rr][j] = s;
    }
    __syncthreads();
    i = (int64_t) blockIdx.x * T + threadIdx.x;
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
    float* yc = y + (size_t) r0 * ld_y + l.col0[p] + i;
    float yv[kUpRows];
#pragma unroll
    for (int rr = 0; rr < kUpRows; ++rr) yv[rr] = rr < nr ? yc[(size_t) rr * ld_y] : 0.0f;
    const float* tp = &ts[0][p * R];
#pragma unroll
    for (int rr = 0; rr < kUpRows; ++rr) {
        if (rr >= nr) break;
        float s = 0.0f;
#pragma unroll
        for (int q = 0; q < R; ++q) s = fmaf(bv[q], tp[rr * kLoraMaxRanks + q], s);
        yc[(size_t) rr * ld_y] = yv[rr] + l.scale * s;
    }
}

template <LoraIn F>
void down_of(const LoraProj& l, const void* x, int64_t ld_x, int rows, float* t, bool wide, cudaStream_t st) {
    const int slices = lora_slices(l.K, wide);
    const dim3 grid((unsigned) ((l.ranks() + kTileRanks - 1) / kTileRanks), (unsigned) ((rows + kTileRows - 1) / kTileRows),
                    (unsigned) slices);
    const int64_t ld_t = lora_t_stride(l, wide);
    if (wide)
        launch_pdl(down_mma<F, kWideWarps>, grid, dim3(kWideWarps * 32), 0, st, l.a, l.ranks(), l.K, kLoraWideSlice, x,
                   ld_x, rows, t, ld_t);
    else
        launch_pdl(down_mma<F, kWindowWarps>, grid, dim3(kWindowWarps * 32), 0, st, l.a, l.ranks(), l.K,
                   kLoraWindowSlice, x, ld_x, rows, t, ld_t);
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

void lora_up(const LoraProj& l, const float* t, int rows, float* y, int64_t ld_y, bool wide, void* stream) {
    if (rows <= 0) return;
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const int slices = lora_slices(l.K, wide);
    const dim3 grid((unsigned) ((l.b_rows() + kUpThreads - 1) / kUpThreads), (unsigned) ((rows + kUpRows - 1) / kUpRows));
    switch (l.r) {
    case 8: launch_pdl(up_add<8, kUpThreads>, grid, dim3(kUpThreads), 0, st, l, t, slices, rows, y, ld_y); break;
    case 16: launch_pdl(up_add<16, kUpThreads>, grid, dim3(kUpThreads), 0, st, l, t, slices, rows, y, ld_y); break;
    case 32: launch_pdl(up_add<32, kUpThreads>, grid, dim3(kUpThreads), 0, st, l, t, slices, rows, y, ld_y); break;
    case 64: launch_pdl(up_add<64, kUpThreads>, grid, dim3(kUpThreads), 0, st, l, t, slices, rows, y, ld_y); break;
    default: throw std::runtime_error("lora_up: rank " + std::to_string(l.r) + " is not 8, 16, 32 or 64");
    }
}

}  // namespace basalt::kernels
