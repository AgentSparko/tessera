// Offline host lifecycle stub test for CUDA upload and teardown.
#include <cassert>
#include <cstdlib>
#include <cstring>

enum cudaError_t { cudaSuccess = 0, cudaErrorMemoryAllocation = 2 };
enum cudaMemcpyKind { cudaMemcpyHostToDevice = 1 };
using cudaStream_t = void*;
static int g_live = 0, g_frees = 0, g_fail_alloc = 0, g_fail_free = 0, g_fail_sync = 0;

template <typename T>
static cudaError_t cudaMalloc(T** p, size_t n) {
    if (g_fail_alloc > 0 && --g_fail_alloc == 0) return (*p = nullptr), cudaErrorMemoryAllocation;
    size_t sz = n ? ((n + 255) / 256) * 256 : 256;
    *p = static_cast<T*>(std::aligned_alloc(256, sz));
    return *p ? (++g_live, cudaSuccess) : cudaErrorMemoryAllocation;
}
static cudaError_t cudaFree(void* p) {
    ++g_frees;
    std::free(p);
    --g_live;
    return (g_fail_free > 0 && --g_fail_free == 0) ? cudaErrorMemoryAllocation : cudaSuccess;
}
static cudaError_t cudaMemcpyAsync(void* d, const void* s, size_t n, cudaMemcpyKind, cudaStream_t) {
    return std::memcpy(d, s, n), cudaSuccess;
}
static cudaError_t cudaStreamSynchronize(cudaStream_t) {
    return (g_fail_sync > 0 && --g_fail_sync == 0) ? cudaErrorMemoryAllocation : cudaSuccess;
}
static cudaError_t cudaGetLastError() { return cudaSuccess; }

#define RANS32_HOST_STUB_TEST
#include "../rans32_mxint8.cu"

int main() {
    using namespace ling32_rans;
    uint32_t ql[Q_PROB_SCALE], sl[S_PROB_SCALE];
    for (uint32_t i = 0; i < Q_PROB_SCALE; ++i) ql[i] = ((Q_PROB_SCALE - 1) << 12) | i;
    for (uint32_t i = 0; i < S_PROB_SCALE; ++i) sl[i] = ((S_PROB_SCALE - 1) << 12) | i;
    RansTileDesc td{};
    td.row_count = 1;
    td.s_init = RANS_L;
    for (uint32_t i = 0; i < WARP_LANES; ++i) td.q_init[i] = RANS_L;
    uint16_t w[1] = {0};
    Rans32DeviceMatrix m{};
    auto up = [&](uint32_t rows) {
        return rans32_upload_checked(ql, sl, &td, 1, w, 1, w, 1, rows, 32, nullptr, &m);
    };
    assert(up(1) == RANS_OK && g_live == 5 && m.d_q_lut != nullptr);
    auto* orig_q = m.d_q_lut;
    assert(up(1) == RANS_ERR_HANDLE_IN_USE && m.d_q_lut == orig_q && g_live == 5);
    assert(up(0) == RANS_ERR_HANDLE_IN_USE && m.d_q_lut == orig_q && g_live == 5);
    assert(rans32_free_device_matrix(&m) == RANS_OK && g_live == 0 && !m.d_q_lut);
    g_fail_alloc = 4;
    assert(up(1) == RANS_ERR_CUDA_MEM && g_live == 0 && !m.d_q_lut);
    g_fail_sync = 1;
    assert(up(1) == RANS_ERR_CUDA_SYNC && g_live == 0 && !m.d_q_lut);
    assert(up(1) == RANS_OK);
    float x[32] = {}, y[1] = {};
    assert(rans32_launch_gemv_checked(&m, x, sizeof(x), x, sizeof(y), 1, nullptr, 0) == RANS_ERR_ALIAS);
    assert(rans32_launch_gemv_checked(&m, x, sizeof(x), y, sizeof(y), 1, nullptr, 0) == RANS_OK);
    g_frees = 0;
    g_fail_free = 2;
    assert(rans32_free_device_matrix(&m) == RANS_ERR_CUDA_MEM);
    assert(g_frees == 5 && g_live == 0 && !m.d_q_lut && !m.d_s_words && m.rows == 0 && m.cols == 0);
    return 0;
}
