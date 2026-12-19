use crate::guards::{bare_bounds, reads};
use tessera_mem::Backend;

const TEXT: &str = "\
// A_NOTE is in a comment.
#if defined(TESSERA_CUDA) && A_MIN > 0
int bound = A_MIN;
#elif defined(__ARCH__)
int bound = A_ARCH;
#else
int bound = A_REST;
#endif
#ifdef TESSERA_HIP
int wave = A_WAVE;
#else
int wave = A_WARP;
#endif
#if !defined(TESSERA_HIP) || (A_GROUPED && defined(TESSERA_HIP))
int both = A_BOTH;
#endif
int all = A_ALL + A_ALL_MORE;
";

#[test]
fn backend_arms_decide_reads() {
    let cases = [
        ("A_NOTE", false, false),
        ("A_MIN", true, false),
        ("A_ARCH", true, true),
        ("A_REST", true, true),
        ("A_WAVE", false, true),
        ("A_WARP", true, false),
        ("A_GROUPED", false, true),
        ("A_BOTH", true, true),
        ("A_ALL", true, true),
        ("A_AL", false, false),
        ("", false, false),
    ];
    for (name, cuda, rocm) in cases {
        assert_eq!(reads(TEXT, Backend::Cuda, name), cuda, "{name} on CUDA");
        assert_eq!(reads(TEXT, Backend::Rocm, name), rocm, "{name} on ROCm");
    }
}

#[test]
fn bounds_need_a_name() {
    let text = "#if defined(TESSERA_HIP)\n__launch_bounds__(64)\n#endif\n\
                __launch_bounds__(WARPS * 32u, GROUPS)\n__launch_bounds__(WARPS * 32u, 3)\n";
    assert_eq!(bare_bounds(text, Backend::Cuda), 1);
    assert_eq!(bare_bounds(text, Backend::Rocm), 2);
}
