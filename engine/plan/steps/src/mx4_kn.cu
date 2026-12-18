// Load-time bit-exact transpose: OCP mxfp4 to mxfp4_kn.

#define MX4_KN_THREADS 128u
#define MX4_KN_BLK 4u

extern "C" __global__ __launch_bounds__(MX4_KN_THREADS, MX4_KN_BLK) void ds41_pmx4_repack_kn(
    const unsigned char* __restrict__ src, unsigned char* __restrict__ dst, unsigned int n,
    unsigned int k) {
    __shared__ unsigned char sm[4][8][17];
    unsigned int warp = threadIdx.x >> 5u;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int n_words = n >> 3u;
    unsigned int nw_grp = (n_words + 3u) >> 2u;
    unsigned int kb = blockIdx.x / nw_grp;
    unsigned int grp = blockIdx.x - kb * nw_grp;
    unsigned int w_idx = (grp << 2u) + warp;
    if (w_idx >= n_words) return;
    unsigned int e = blockIdx.y;
    unsigned int k_blks = k >> 5u;
    unsigned long long row_bytes = static_cast<unsigned long long>(k_blks) * 17ull;
    unsigned long long exp_bytes = static_cast<unsigned long long>(n) * row_bytes;
    const unsigned char* src_e = src + static_cast<unsigned long long>(e) * exp_bytes;
    unsigned int col_n = w_idx << 3u;
    for (unsigned int idx = lane; idx < 136u; idx += 32u) {
        unsigned int j = idx / 17u;
        unsigned int b = idx - j * 17u;
        unsigned long long off =
            (static_cast<unsigned long long>(col_n + j) * k_blks + kb) * 17ull + b;
        sm[warp][j][b] = src_e[off];
    }
    __syncwarp();
    unsigned char* dst_e = dst + static_cast<unsigned long long>(e) * exp_bytes;
    unsigned int* dst_q = reinterpret_cast<unsigned int*>(dst_e);
    unsigned char* dst_s =
        dst_e + static_cast<unsigned long long>(k) * static_cast<unsigned long long>(n >> 1u);
    unsigned int byte_i = 1u + (lane >> 1u);
    unsigned int nib_sh = (lane & 1u) << 2u;
    unsigned int q = 0u;
#pragma unroll
    for (unsigned int j = 0u; j < 8u; j++) {
        unsigned int nib = (static_cast<unsigned int>(sm[warp][j][byte_i]) >> nib_sh) & 0xFu;
        q |= nib << (j << 2u);
    }
    unsigned long long q_row = static_cast<unsigned long long>((kb << 5u) + lane);
    dst_q[q_row * n_words + w_idx] = q;
    if (lane < 8u) {
        dst_s[static_cast<unsigned long long>(kb) * n + col_n + lane] = sm[warp][lane][0];
    }
}
