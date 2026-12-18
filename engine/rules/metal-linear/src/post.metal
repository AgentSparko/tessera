#include <metal_stdlib>
using namespace metal;

// Whether post-op `post` reads the `other` operand.
static inline bool ml_has_other(uint post) {
    return post == 3u || post == 4u || post >= 7u;
}

// Applies post-op `post` to one float or a float4.
template <typename T>
static inline T ml_post(T v, uint post, float s0, float s1, T ov) {
    if (post == 1u) return tanh(clamp(v, T(-10.0f), T(10.0f)));
    if (post == 2u) return 1.0f / (1.0f + exp(-v));
    if (post == 3u) return (1.0f / (1.0f + exp(-v))) * ov;
    if (post == 4u) return tanh(clamp(v, T(-10.0f), T(10.0f))) * ov;
    if (post == 5u) {
        T x = v * s0;
        return x / (1.0f + exp(-x));
    }
    if (post == 6u) return (1.0f / (1.0f + exp(-(v * s0)))) * s1;
    if (post == 7u) return (v / (1.0f + exp(-v))) * ov;
    if (post == 8u) return v + ov;
    if (post == 9u) return v * ov;
    return v;
}
