//! Source text for generated kernels, in each backend's dialect.

use crate::ir::Intrinsic;
use tessera_engine_settings::Backend;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dialect {
    Metal,
    /// Also what hiprtc compiles for ROCm.
    Cuda,
    OpenCl,
}

impl Dialect {
    /// The text `backend` compiles.
    pub fn of(backend: Backend) -> Self {
        match backend {
            Backend::Metal => Dialect::Metal,
            Backend::Cuda | Backend::Rocm => Dialect::Cuda,
            Backend::Intel => Dialect::OpenCl,
        }
    }

    /// The extension of a file in this dialect.
    pub fn extension(self) -> &'static str {
        match self {
            Dialect::Metal => "metal",
            Dialect::Cuda => "cu",
            Dialect::OpenCl => "cl",
        }
    }
}

/// One kernel: buffers, then scalars, then a body over `gid`.
pub struct Text {
    pub entry: String,
    /// Name, element type, and whether the kernel writes it.
    pub buffers: Vec<(String, &'static str, bool)>,
    /// Name and type, bound after the buffers.
    pub scalars: Vec<(String, &'static str)>,
    /// Functions the body calls, each once.
    pub headers: Vec<String>,
    pub body: String,
    /// Lanes per SIMD group, to pick the tile layout.
    pub lanes: usize,
}

/// A pointer to a buffer's bytes.
pub const BYTES: &str = "f_const(u8)";

/// A helper's buffer parameter: a pointer to `ty`.
pub(crate) fn pointer(ty: &str, name: &str) -> String {
    format!("f_const({ty}) {name}")
}

/// A function defined once, called from kernel bodies.
pub fn function(ret: &str, name: &str, params: &[String], lines: &[String]) -> String {
    let (params, lines) = (params.join(", "), lines.join("\n"));
    format!("f_fn {ret} {name}({params}) {{\n{lines}\n}}\n")
}

/// A WGSL function: `fn sig -> ret { lines }`.
pub(crate) fn wgsl_function(sig: &str, ret: &str, lines: &str) -> String {
    format!("fn {sig} -> {ret} {{\n{lines}\n}}\n")
}

/// A WGSL entry: `gid` counts threads over both group axes.
pub(crate) fn wgsl_entry(entry: &str, lines: &str) -> String {
    let groups = "@builtin(workgroup_id) f_group: vec3<u32>,\n    \
                  @builtin(num_workgroups) f_groups: vec3<u32>,\n    \
                  @builtin(local_invocation_index) lid: u32,";
    let gid = "let gid = (f_group.y * f_groups.x + f_group.x) * f_threads + lid;";
    format!(
        "@compute @workgroup_size(f_threads)\nfn {entry}(\n    {groups}\n) {{\n    {gid}\n{lines}\n}}\n"
    )
}

/// The names a body may use, spelled per dialect.
const NAMES: &[(&str, &str, &str)] = &[
    ("u64", "unsigned long", "unsigned long long"),
    ("f_const(ty)", "device const ty *", "const ty *"),
    ("f_fn", "static inline", "static __device__ inline"),
    (
        "f_barrier()",
        "threadgroup_barrier(mem_flags::mem_threadgroup)",
        "__syncthreads()",
    ),
    (
        "f_group(ty, name, n)",
        "threadgroup ty name[n]",
        "__shared__ __align__(16) ty name[n]",
    ),
    (
        "f_atomic_group(name, n)",
        "threadgroup atomic_uint name[n]",
        "__shared__ __align__(16) u32 name[n]",
    ),
    (
        "f_atomic_add(a, i, v)",
        "atomic_fetch_add_explicit(&(a)[i], v, memory_order_relaxed)",
        "atomicAdd(&(a)[i], v)",
    ),
    (
        "f_atomic_load(a, i)",
        "atomic_load_explicit(&(a)[i], memory_order_relaxed)",
        "((a)[i])",
    ),
    (
        "f_atomic_store(a, i, v)",
        "atomic_store_explicit(&(a)[i], v, memory_order_relaxed)",
        "((a)[i] = (v))",
    ),
    (
        "f_u32x2(p)",
        "(*(device const uint2 *)(p))",
        "(*(const uint2 *)(p))",
    ),
    (
        "f_u32(p)",
        "(*(device const u32 *)(p))",
        "(*(const u32 *)(p))",
    ),
];

const OPENCL_NAMES: &str = "
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#define device global
typedef ulong u64;
#define f_const(ty) global const ty *
#define f_fn static inline
#define f_barrier() barrier(CLK_LOCAL_MEM_FENCE)
#define f_group(ty, name, n) local ty name[n]
#define f_atomic_group(name, n) local uint name[n]
#define f_atomic_add(a, i, v) atomic_add(&(a)[i], v)
#define f_atomic_load(a, i) atomic_add(&(a)[i], 0u)
#define f_atomic_store(a, i, v) atomic_xchg(&(a)[i], v)
#define f_u32x2(p) (*(global const uint2 *)(p))
#define f_u32(p) (*(global const u32 *)(p))
";

fn opencl_intrinsic(i: Intrinsic) -> String {
    let text = match i {
        Intrinsic::ShflXor => "#define f_shfl_xor(v, m) intel_sub_group_shuffle_xor(v, m)\n",
        Intrinsic::Log => "#define f_log(x) log(x)\n",
        Intrinsic::Log1p => "#define f_log1p(x) log1p(x)\n",
        Intrinsic::Pow => "#define f_pow(a, b) pow(a, b)\n",
        Intrinsic::Cos => "#define f_cos(x) cos(x)\n",
        Intrinsic::Sin => "#define f_sin(x) sin(x)\n",
        Intrinsic::FromBits => "#define f_bits(x) as_float(x)\n",
        Intrinsic::ToBits => "#define f_asbits(x) as_uint(x)\n",
        Intrinsic::Make4 => "#define f_make4(a, b, c, d) ((float4)(a, b, c, d))\n",
        Intrinsic::Bits => {
            "#define f_field(w, l, n) (((u32)(w) >> (l)) & (0xffffffffu >> (32u - (n))))\n"
        }
        Intrinsic::Signed => {
            "#define f_sfield(w, l, n) ((float)(((int)((u32)(w) << (32u - (l) - (n)))) >> (32u - (n))))\n"
        }
        Intrinsic::F16 => "#define f_f16(w, l) ((float)as_half((u16)f_field(w, l, 16)))\n",
        Intrinsic::E4M3 => OPENCL_E4M3,
        Intrinsic::E2M1 => OPENCL_E2M1,
        Intrinsic::RoundF16 => OPENCL_ROUND_F16,
        Intrinsic::Bf16Pair => {
            return pair_bits("as_uint") + "#define f_bf16_pair(hi, lo) f_pair_bf16(hi, lo)\n";
        }
        Intrinsic::RoundE4M3 => {
            return rounder("f_rounded_e4m3", [4, 3], 448.0, ["as_float", "as_uint"])
                + "#define f_round_e4m3(x) f_rounded_e4m3(x)\n";
        }
        Intrinsic::ToF16 => {
            "#define f_to_f16(x) ((u32)as_ushort(convert_half_rte(clamp(x, -65504.0f, 65504.0f))))\n"
        }
        _ => {
            let [metal, _] = device(i);
            return metal;
        }
    };
    text.into()
}

/// Hopper on: wait for the last kernel, release the next.
const CUDA_PDL: &str = "#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define f_pdl_wait() asm volatile(\"griddepcontrol.wait;\" ::: \"memory\")
#define f_pdl_go() asm volatile(\"griddepcontrol.launch_dependents;\")
#else
#define f_pdl_wait()
#define f_pdl_go()
#endif
";

/// `name` widens a word's low bits, `e` and `m` wide.
fn widen(name: &str, e: u32, m: u32) -> String {
    let bias = (1u32 << (e - 1)) - 1;
    let least = f32::from_bits((127 - bias - m + 1) << 23);
    format!(
        "f_fn float {name}(u32 x) {{\n    u32 ex = (x >> {m}u) & {}u;\n    u32 mn = x & {}u;\n    float v = ex == 0u ? (float)mn * {least:?}f : f_bits(((ex + {}u) << 23) | (mn << {}u));\n    return ((x >> {}u) & 1u) ? -v : v;\n}}\n",
        (1u32 << e) - 1,
        (1u32 << m) - 1,
        127 - bias,
        23 - m,
        e + m,
    )
}

/// `name` rounds to nearest even, `e` and `m` bits.
fn rounder(name: &str, [e, m]: [u32; 2], top: f32, [from, to]: [&str; 2]) -> String {
    let steps = (125 + (1u32 << (e - 1)) + m) << 23;
    let least = (129 - (1u32 << (e - 1))) << 23;
    let (keep, low) = ((1u32 << (22 - m)) - 1, (1u32 << (23 - m)) - 1);
    format!(
        "f_fn float {name}(float x) {{
    float a = x < 0.0f ? -x : x;
    float sign = x < 0.0f ? -1.0f : 1.0f;
    float steps = {from}({steps}u);
    float small = (a * steps + 8388608.0f) - 8388608.0f;
    u32 bits = {to}(a);
    u32 nudge = {keep}u + ((bits >> {}u) & 1u);
    float r = {from}((bits + nudge) & ~{low}u);
    float big = r > {top:?}f ? {top:?}f : r;
    return sign * (a < {from}({least}u) ? small / steps : big);
}}
",
        23 - m
    )
}

/// Metal branchless E4M3 decode via native `half`.
const METAL_E4M3: &str = "f_fn float f_e4m3_bits(u32 x) {
    u32 s = (x & 0x80u) << 8;
    u32 m = x & 0x7fu;
    half norm = as_type<half>((u16)(s | ((m << 7) + 0x2000u)));
    half sub = as_type<half>((u16)(s | 0x1800u)) * (half)m;
    return (float)select(norm, sub, m < 8u);
}
#define f_e4m3(w, l) f_e4m3_bits(f_field(w, l, 8))
";

/// HIP branchless E4M3 decode via native `_Float16`.
const HIP_E4M3: &str = "f_fn float f_e4m3_bits(u32 x) {
    u32 s = (x & 0x80u) << 8;
    u32 m = x & 0x7fu;
    _Float16 norm = __builtin_bit_cast(_Float16, (u16)(s | ((m << 7) + 0x2000u)));
    _Float16 sub = __builtin_bit_cast(_Float16, (u16)(s | 0x1800u)) * (_Float16)m;
    return (float)(m < 8u ? sub : norm);
}
#define f_e4m3(w, l) f_e4m3_bits(f_field(w, l, 8))
";

/// Metal 16-entry constant table for E2M1 nibbles.
const METAL_E2M1: &str = "constant float f_e2m1_lut[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};
#define f_e2m1(w, l) f_e2m1_lut[f_field(w, l, 4)]
";

/// HIP 16-entry constant table for E2M1 nibbles.
const HIP_E2M1: &str = "f_fn float f_e2m1_bits(u32 x) {
    static constexpr float lut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    return lut[x];
}
#define f_e2m1(w, l) f_e2m1_bits(f_field(w, l, 4))
";

/// Metal native `half` cast for `round_f16`.
const METAL_ROUND_F16: &str = "f_fn float f_rounded_f16(float x) {
    return (float)(half)clamp(x, -65504.0f, 65504.0f);
}
#define f_round_f16(x) f_rounded_f16(x)
";

/// HIP native `_Float16` cast for `round_f16`.
const HIP_ROUND_F16: &str = "f_fn float f_rounded_f16(float x) {
    return (float)(_Float16)fminf(fmaxf(x, -65504.0f), 65504.0f);
}
";

/// gfx950 has OCP FP8. gfx94x uses FNUZ instead.
fn hip_round_e4m3(soft: &str) -> String {
    format!(
        "#if defined(__gfx950__)
f_fn float f_rounded_e4m3(float x) {{
    float v = __builtin_fminf(448.0f, __builtin_fmaxf(-448.0f, x));
    v = __builtin_isnan(x) ? x : v;
    // Match software rounding of negative zero.
    u32 p = __builtin_amdgcn_cvt_pk_fp8_f32(v + 0.0f, v + 0.0f, 0u, false);
    return __builtin_amdgcn_cvt_f32_fp8(p, 0);
}}
#else
{soft}#endif
"
    )
}

/// Metal native `half` bits for `to_f16`.
const METAL_TO_F16: &str = "f_fn u32 f_f16_bits(float x) {
    return (u32)as_type<u16>((half)clamp(x, -65504.0f, 65504.0f));
}
#define f_to_f16(x) f_f16_bits(x)
";

/// HIP wave-XOR shuffle using gfx12 DPP/permlane16 and gfx11 ds_swizzle.
const HIP_SHFL_XOR: &str = "f_fn float f_hip_shfl_xor(float v, u32 m) {
#if defined(__GFX12__)
    int x = __builtin_bit_cast(int, v);
    if (m == 1u) return __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(x, 0xb1, 0xf, 0xf, true));
    if (m == 2u) return __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(x, 0x4e, 0xf, 0xf, true));
    if (m == 4u) return __builtin_bit_cast(float, __builtin_amdgcn_permlane16(x, x, 0x32107654u, 0xba98fedcu, false, false));
    if (m == 8u) return __builtin_bit_cast(float, __builtin_amdgcn_permlane16(x, x, 0xfedcba98u, 0x76543210u, false, false));
    if (m == 16u) return __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(x, x, 0x76543210u, 0xfedcba98u, false, false));
#elif defined(__GFX11__)
    int x = __builtin_bit_cast(int, v);
    if (m == 1u) return __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(x, 0x041f));
    if (m == 2u) return __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(x, 0x081f));
    if (m == 4u) return __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(x, 0x101f));
    if (m == 8u) return __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(x, 0x201f));
    if (m == 16u) return __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(x, 0x401f));
#endif
    return __shfl_xor(v, (int)m);
}
#define f_shfl_xor(v, m) f_hip_shfl_xor(v, m)
";

/// HIP native `_Float16` bits for `to_f16`.
const HIP_TO_F16: &str = "f_fn u32 f_f16_bits(float x) {
    return (u32)__builtin_bit_cast(u16, (_Float16)fminf(fmaxf(x, -65504.0f), 65504.0f));
}
#define f_to_f16(x) f_f16_bits(x)
";

/// CUDA `cvt.rn.f16.f32` bits for `to_f16`.
const CUDA_TO_F16: &str = "f_fn u32 f_f16_bits(float x) {
    u16 h;
    float c = fminf(fmaxf(x, -65504.0f), 65504.0f);
    asm(\"cvt.rn.f16.f32 %0, %1;\" : \"=h\"(h) : \"f\"(c));
    return (u32)h;
}
#define f_to_f16(x) f_f16_bits(x)
";

/// Branchless float-to-e2m1 nibble conversion matching OCP e2m1.
const TO_E2M1: &str = "f_fn u32 f_e2m1_nib(float x) {
    u32 bits = f_asbits(x);
    u32 sign = (bits >> 28) & 8u;
    u32 mag = bits & 0x7fffffffu;
    u32 code = (u32)(mag > 0x3e800000u) + (u32)(mag >= 0x3f400000u)
        + (u32)(mag > 0x3fa00000u) + (u32)(mag >= 0x3fe00000u)
        + (u32)(mag > 0x40200000u) + (u32)(mag >= 0x40600000u)
        + (u32)(mag > 0x40a00000u);
    return sign | code;
}
#define f_to_e2m1(x) f_e2m1_nib(x)
";

/// Register-only CUDA trig avoiding libdevice's 32B local-memory reduction frame.
const CUDA_COS: &str = "f_fn float f_trig(float ang, int want_sin) {
    float abs_a = fabsf(ang);
    int k;
    float z;
    if (abs_a < 105615.0f) {
        k = __float2int_rn(ang * __uint_as_float(0x3f22f983u));
        float kf = (float)k;
        z = fmaf(kf, __uint_as_float(0xbfc90fdau), ang);
        z = fmaf(kf, __uint_as_float(0xb3a22168u), z);
        z = fmaf(kf, __uint_as_float(0xa7c234c5u), z);
    } else if (!(abs_a < __uint_as_float(0x7f800000u))) {
        k = 0;
        z = ang * 0.0f;
    } else {
        u32 bits = __float_as_uint(ang);
        u32 m = (bits << 8u) | 0x80000000u;
        u32 exp_bits = (bits >> 23u) & 0xffu;
        u32 sh = exp_bits & 31u;
        u32 q = ((exp_bits & 224u) - 128u) >> 5u;
        u32 need = 6u - ((q > 4u) ? 4u : q);
        u32 w0 = 0u, w1 = 0u, w2 = 0u;
        u64 c = 0ull;
        const u32 tab[6] = {
            0x3c439041u, 0xdb629599u, 0xf534ddc0u,
            0xfc2757d1u, 0x4e441529u, 0xa2f9836eu
        };
#pragma unroll
        for (u32 i = 0u; i < 6u; i++) {
            u64 t = (u64)tab[i] * (u64)m + c;
            c = t >> 32;
            if (i <= need) {
                w2 = w1;
                w1 = w0;
                w0 = (u32)t;
            }
        }
        if (need == 6u) {
            w2 = w1;
            w1 = w0;
            w0 = (u32)c;
        }
        if (sh != 0u) {
            w0 = __funnelshift_l(w1, w0, sh);
            w1 = __funnelshift_l(w2, w1, sh);
        }
        u32 hi = w0 >> 30u;
        u32 f0 = __funnelshift_l(w1, w0, 2u);
        u32 f1 = w1 << 2u;
        int ki = (int)(hi + (f0 >> 31u));
        k = ((int)bits < 0) ? -ki : ki;
        u32 sgn = f0 ^ bits;
        u32 mask = (u32)((int)f0 >> 31);
        u64 mag = ((u64)(f0 ^ mask) << 32) | (u64)(f1 ^ mask);
        float zr = (float)((double)(long long)mag * __longlong_as_double(0x3bf921fb54442d19ll));
        z = ((int)sgn < 0) ? -zr : zr;
    }
    float z2 = z * z;
    int odd = (k & 1) != 0;
    float pc = fmaf(z2, __uint_as_float(0x37cbac00u), __uint_as_float(0xbab607edu));
    pc = fmaf(pc, z2, __uint_as_float(0x3d2aaabbu));
    pc = fmaf(pc, z2, __uint_as_float(0xbeffffffu));
    float cv = fmaf(pc, fmaf(z2, 1.0f, 0.0f), 1.0f);
    float ps = fmaf(__uint_as_float(0xb94d4153u), z2, __uint_as_float(0x3c0885e4u));
    ps = fmaf(ps, z2, __uint_as_float(0xbe2aaaa8u));
    float sv = fmaf(ps, fmaf(z2, z, 0.0f), z);
    float v = (odd ^ want_sin) ? sv : cv;
    int neg = want_sin ? (k & 2) : ((k + 1) & 2);
    return neg ? (0.0f - v) : v;
}
#define f_cos(x) f_trig(x, 0)
";

/// OpenCL branchless E4M3 decode via native `half`.
const OPENCL_E4M3: &str = "f_fn float f_e4m3_bits(u32 x) {
    u32 s = (x & 0x80u) << 8;
    u32 m = x & 0x7fu;
    half norm = as_half((u16)(s | ((m << 7) + 0x2000u)));
    half sub = as_half((u16)(s | 0x1800u)) * (half)m;
    return (float)(m < 8u ? sub : norm);
}
#define f_e4m3(w, l) f_e4m3_bits(f_field(w, l, 8))
";

/// OpenCL 16-entry constant table for E2M1 nibbles.
const OPENCL_E2M1: &str = "__constant float f_e2m1_lut[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};
#define f_e2m1(w, l) f_e2m1_lut[f_field(w, l, 4)]
";

/// OpenCL native `half` cast for `round_f16`.
const OPENCL_ROUND_F16: &str = "f_fn float f_rounded_f16(float x) {
    return (float)convert_half_rte(clamp(x, -65504.0f, 65504.0f));
}
#define f_round_f16(x) f_rounded_f16(x)
";

/// `f_{call}(x)` by soft rounding, or native HIP/CUDA text.
fn rounded_with(
    call: &str,
    eb: [u32; 2],
    top: f32,
    arch: u32,
    hip_text: fn(&str) -> String,
    cuda: &str,
) -> [String; 2] {
    let name = format!("f_rounded_{call}");
    let metal = rounder(&name, eb, top, ["as_type<float>", "as_type<u32>"]);
    let soft = rounder(&name, eb, top, ["__uint_as_float", "__float_as_uint"]);
    let gated = format!(
        "#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= {arch}\n{cuda}#else\n{soft}#endif\n"
    );
    let alias = format!("#define f_round_{call}(x) {name}(x)\n");
    [metal + &alias, hip(&hip_text(&soft), &gated) + &alias]
}

/// `f_pair_bf16` in integer steps, reading float bits with `bits`.
fn pair_bits(bits: &str) -> String {
    format!(
        "f_fn u32 f_pair_bf16(float hi, float lo) {{
    u32 h = {bits}(hi);
    u32 l = {bits}(lo);
    h = (h + 0x7fffu + ((h >> 16) & 1u)) & 0xffff0000u;
    l = (l + 0x7fffu + ((l >> 16) & 1u)) & 0xffff0000u;
    return h | (l >> 16);
}}
"
    )
}

/// `name` spelled one way per dialect: Metal, then CUDA.
fn define(name: &str, metal: &str, cuda: &str) -> [String; 2] {
    [metal, cuda].map(|s| format!("#define {name} {s}\n"))
}

fn spelled(metal: &str, cuda: &str) -> [String; 2] {
    [metal.into(), cuda.into()]
}

fn both(text: &str) -> [String; 2] {
    spelled(text, text)
}

fn none() -> [String; 2] {
    both("")
}

/// CUDA text with its own branch for HIP.
fn hip(hip: &str, cuda: &str) -> String {
    format!("#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)\n{hip}#else\n{cuda}#endif\n")
}

/// Each intrinsic's device text, from the table.
macro_rules! devices {
    ($($(#[$doc:meta])* $var:ident = $kind:ident $($name:ident)::+ ($($arg:tt)*) $(-> $ret:ident)?
        { device: $dev:expr, $($rest:tt)* })*) => {
        fn device(i: Intrinsic) -> [String; 2] {
            match i {
                $(Intrinsic::$var => $dev,)*
            }
        }
    };
}

crate::intrinsic::table!(devices);

/// Portable float-to-bf16 halfword conversion.
const SOFT_TO_BF16: &str = "f_fn u16 f_to_bf16(float x) {
    u32 b = f_asbits(x);
    return (u16)((b + 0x7fffu + ((b >> 16) & 1u)) >> 16);
}
";

/// Branchless float-to-e4m3 byte conversion, matching OCP e4m3.
fn fast_to_e4m3(metal: bool) -> String {
    let fma = if metal { "fma" } else { "fmaf" };
    let pick = |t: &str, f: &str, c: &str| match metal {
        true => format!("select({f}, {t}, {c})"),
        false => format!("({c}) ? {t} : {f}"),
    };
    let code = pick("sub", "norm", "mag < 0x3c800000u");
    let over = pick("0x7fu", "0x7eu", "mag > 0x7f800000u");
    let done = pick("over", "code", "mag >= 0x43e00000u");
    format!(
        "f_fn u8 f_to_e4m3(float x) {{
    u32 bits = f_asbits(x);
    u32 sign = (bits >> 24) & 0x80u;
    u32 mag = bits & 0x7fffffffu;
    u32 norm = (mag + 0xc407ffffu + ((mag >> 20) & 1u)) >> 20;
    u32 sub = f_asbits({fma}(f_bits(mag), 512.0f, 8388608.0f)) - 0x4b000000u;
    u32 code = {code};
    u32 over = {over};
    code = {done};
    return (u8)(sign | code);
}}
"
    )
}

/// Store helpers for bf16 and fp8 buffers.
fn narrow_stores(dialect: Dialect) -> String {
    let (addr, make_u2) = match dialect {
        Dialect::Metal => ("device ", "uint2"),
        Dialect::Cuda => ("", "make_uint2"),
        Dialect::OpenCl => ("global ", "(uint2)"),
    };
    let store4_bf16 = format!(
        "f_fn void f_store4_bf16({addr}u16 *p, float4 v) {{
    *({addr}uint2 *)p = {make_u2}(f_bf16_pair(v.y, v.x), f_bf16_pair(v.w, v.z));
}}
"
    );
    let store4_f16 = format!(
        "f_fn void f_store4_f16({addr}u16 *p, float4 v) {{
    *({addr}uint2 *)p = {make_u2}(f_to_f16(v.x) | (f_to_f16(v.y) << 16), f_to_f16(v.z) | (f_to_f16(v.w) << 16));
}}
"
    );
    let soft_store4_e4m3 = format!(
        "f_fn void f_store4_e4m3({addr}u8 *p, float4 v) {{
    *({addr}u32 *)p = (u32)f_to_e4m3(v.x) | ((u32)f_to_e4m3(v.y) << 8)
        | ((u32)f_to_e4m3(v.z) << 16) | ((u32)f_to_e4m3(v.w) << 24);
}}
"
    );
    let soft_e4m3 = fast_to_e4m3(dialect == Dialect::Metal);
    if dialect == Dialect::Metal {
        let metal_bf16 = format!(
            "#if __METAL_VERSION__ >= 310
f_fn u16 f_to_bf16(float x) {{
    return as_type<u16>((bfloat)x);
}}
f_fn void f_store4_bf16(device u16 *p, float4 v) {{
    *(device bfloat4 *)p = bfloat4(v);
}}
#else
{SOFT_TO_BF16}{store4_bf16}#endif
f_fn void f_store4_f16(device u16 *p, float4 v) {{
    *(device half4 *)p = half4(clamp(v, -65504.0f, 65504.0f));
}}
"
        );
        return format!("{metal_bf16}{soft_e4m3}{soft_store4_e4m3}");
    }
    if dialect == Dialect::OpenCl {
        let encode = fast_to_e4m3(false);
        return format!(
            "#define fmaf fma\n{SOFT_TO_BF16}{encode}{soft_store4_e4m3}{store4_bf16}{store4_f16}"
        );
    }
    let cuda_bf16 = format!(
        "#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
f_fn u16 f_to_bf16(float x) {{
    u32 d;
    asm(\"cvt.rn.bf16x2.f32 %0, %1, %2;\" : \"=r\"(d) : \"f\"(0.0f), \"f\"(x));
    return (u16)d;
}}
#else
{SOFT_TO_BF16}#endif
"
    );
    let cuda_e4m3 = format!(
        "#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
f_fn u8 f_to_e4m3(float x) {{
    unsigned short e;
    asm(\"cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\" : \"=h\"(e) : \"f\"(0.0f), \"f\"(x));
    return (u8)(e & 0xffu);
}}
f_fn void f_store4_e4m3(u8 *p, float4 v) {{
    unsigned short lo, hi;
    asm(\"cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\" : \"=h\"(lo) : \"f\"(v.y), \"f\"(v.x));
    asm(\"cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\" : \"=h\"(hi) : \"f\"(v.w), \"f\"(v.z));
    *(u32 *)p = (u32)lo | ((u32)hi << 16);
}}
#else
{soft_e4m3}{soft_store4_e4m3}#endif
"
    );
    let bf16 = hip(SOFT_TO_BF16, &cuda_bf16);
    let e4m3 = hip(&format!("{soft_e4m3}{soft_store4_e4m3}"), &cuda_e4m3);
    format!("{bf16}{e4m3}{store4_bf16}{store4_f16}")
}

/// The text before every kernel in `dialect`.
fn head(dialect: Dialect) -> String {
    let metal = dialect == Dialect::Metal;
    let mut text = String::new();
    if metal {
        text.push_str("#include <metal_stdlib>\nusing namespace metal;\n");
        // Sums keep the printed order under fast math.
        text.push_str("#pragma clang fp reassociate(off)\n");
    }
    text.push_str(
        "typedef unsigned int u32;\ntypedef unsigned short u16;\ntypedef unsigned char u8;\n",
    );
    if dialect == Dialect::OpenCl {
        text.push_str(OPENCL_NAMES);
        for &intrinsic in Intrinsic::ALL {
            text.push_str(&opencl_intrinsic(intrinsic));
        }
    } else {
        for (name, for_metal, for_cuda) in NAMES {
            let spelling = if metal { for_metal } else { for_cuda };
            match *name {
                "u64" => text.push_str(&format!("typedef {spelling} u64;\n")),
                _ => text.push_str(&format!("#define {name} {spelling}\n")),
            }
        }
        for i in Intrinsic::ALL {
            let [for_metal, for_cuda] = device(*i);
            text.push_str(if metal { &for_metal } else { &for_cuda });
        }
    }
    text.push_str(&narrow_stores(dialect));
    if dialect == Dialect::Cuda {
        text.push_str(CUDA_PDL);
    }
    text.push('\n');
    text
}

impl Text {
    pub fn render(&self, dialect: Dialect) -> String {
        self.bounded(dialect, None)
    }

    /// CUDA and HIP compile for at most `group` threads.
    pub fn bounded(&self, dialect: Dialect, group: Option<usize>) -> String {
        let metal = dialect == Dialect::Metal;
        let mut params = Vec::new();
        for (at, (name, ty, writes)) in self.buffers.iter().enumerate() {
            let fixed = if *writes { "" } else { "const " };
            params.push(match dialect {
                Dialect::Metal => format!("device {fixed}{ty} *{name} [[buffer({at})]]"),
                Dialect::Cuda => format!("{fixed}{ty} *{name}"),
                Dialect::OpenCl => format!("global {fixed}{ty} *{name}"),
            });
        }
        for (at, (name, ty)) in self.scalars.iter().enumerate() {
            let at = self.buffers.len() + at;
            params.push(match metal {
                true => format!("constant {ty} &{name} [[buffer({at})]]"),
                false => format!("{ty} {name}"),
            });
        }
        // Bodies get `gid` and `lid`, the index in the group.
        let (head, kind, index) = match dialect {
            Dialect::Metal => {
                params.push("u32 gid [[thread_position_in_grid]]".into());
                params.push("u32 lid [[thread_index_in_threadgroup]]".into());
                (
                    format!("{}{}", head(dialect), crate::tile::METAL),
                    "kernel void".into(),
                    "",
                )
            }
            Dialect::Cuda => {
                let index = "    f_pdl_wait();\n    f_pdl_go();\n    u32 gid = blockIdx.x * blockDim.x + threadIdx.x;\n    u32 lid = threadIdx.x;\n";
                let head = format!("{}{}", head(dialect), crate::tile::cuda(self.lanes));
                let kind = match group {
                    Some(n) => format!("extern \"C\" __global__ void __launch_bounds__({n})"),
                    None => "extern \"C\" __global__ void".into(),
                };
                (head, kind, index)
            }
            Dialect::OpenCl => (
                format!("{}{}", head(dialect), crate::tile::OPENCL),
                "__attribute__((intel_reqd_sub_group_size(32))) kernel void".into(),
                "    u32 gid = get_global_id(0);\n    u32 lid = get_local_id(0);\n",
            ),
        };
        let (entry, params, body) = (&self.entry, params.join(",\n    "), &self.body);
        let headers = self.headers.concat();
        format!("{head}{headers}{kind} {entry}(\n    {params}\n) {{\n{index}{body}}}\n")
    }
}

/// FNV-1a, so equal bodies can share one entry name.
pub fn hash(text: &str) -> u64 {
    let mix = |h: u64, b: u8| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
    text.bytes().fold(0xcbf2_9ce4_8422_2325, mix)
}
