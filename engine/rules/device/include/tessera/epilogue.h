// Matmul epilogue math for CUDA and HIP kernels.

#ifndef TESSERA_CAP_EPILOGUE
#error "import <tessera/1/epilogue>"
#endif

#ifndef TESSERA_EPILOGUE_H
#define TESSERA_EPILOGUE_H

namespace tessera {
namespace epi {

TESSERA_FN float silu(float v) { return v * ::tessera::prim::fast_sigmoid(v); }

TESSERA_FN float gelu_tanh(float x) {
    return 0.5f * x *
           (1.0f + ::tessera::prim::fast_tanh(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}

TESSERA_FN float gelu(float x) { return 0.5f * x * (1.0f + erff(x * 0.7071067811865475244f)); }

// The epilogue code in the low mode bits.
TESSERA_FN u32 code(u32 mode) { return mode & EPI_CODE_MASK; }

TESSERA_FN bool bias_bf16(u32 mode) { return (mode & EPI_BIAS_BF16) != 0u; }

TESSERA_FN bool rot_out(u32 mode) { return (mode & EPI_ROT_OUT) != 0u; }

TESSERA_FN bool col_scale(u32 mode) { return (mode & EPI_COL_SCALE) != 0u; }

// Whether the operand holds one value per output.
TESSERA_FN bool per_out(u32 code) {
    return code == EPI_ADD || code == EPI_SILU_MUL || code == EPI_MUL || code == EPI_BIAS_ADD ||
           code == EPI_SIGMOID_MUL || code == EPI_TANH_MUL;
}

// Whether the operand holds one value per column.
TESSERA_FN bool per_col(u32 code) {
    return code == EPI_BIAS || code == EPI_GELU_TANH || code == EPI_GELU ||
           code == EPI_BIAS_SILU;
}

// Applies `code` to `v`. EPI_BIAS_ADD callers add the bias.
TESSERA_FN float apply(float v, u32 code, float o) {
    if (code == EPI_ADD || code == EPI_BIAS || code == EPI_BIAS_ADD) return v + o;
    if (code == EPI_SILU_MUL) return silu(v) * o;
    if (code == EPI_MUL) return v * o;
    if (code == EPI_SILU) return silu(v);
    if (code == EPI_GELU_TANH) return gelu_tanh(v + o);
    if (code == EPI_GELU) return gelu(v + o);
    if (code == EPI_BIAS_SILU) return silu(v + o);
    if (code == EPI_SIGMOID_MUL) return ::tessera::prim::fast_sigmoid(v) * o;
    if (code == EPI_SIGMOID) return ::tessera::prim::fast_sigmoid(v);
    if (code == EPI_TANH_MUL) return ::tessera::prim::fast_tanh(v) * o;
    if (code == EPI_TANH) return ::tessera::prim::fast_tanh(v);
    if (code == EPI_RELU2) {
        float r = fmaxf(v, 0.0f);
        return r * r;
    }
    return v;
}

}  // namespace epi
}  // namespace tessera

#endif
