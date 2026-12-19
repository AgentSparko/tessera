//! Unit tests for allocation OOM matching.

use crate::tap_stage::is_alloc_oom;

#[test]
fn alloc_oom_matches() {
    // Level Zero, CUDA, ROCm, Metal and generic allocator text.
    for msg in [
        "ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY",
        "ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY",
        "zeMemAllocDevice returned 0x70000003",
        "zeCommandListCreate returned 0x70000002",
        "cuda: CUDA driver error 2: out of memory",
        "cuda: cuMemAllocAsync returned CU_ERROR_OUT_OF_MEMORY",
        "hip runtime: hipErrorOutOfMemory while binding step 3",
        "metal: kMTLCommandBufferErrorOutOfMemory on commit",
        "gpu error: buffer allocation exceeded the device limit",
        "OUT_OF_MEMORY staging taps for slot 7",
    ] {
        assert!(is_alloc_oom(&msg), "{msg}");
    }
    let driver = tessera_gpukit::Error::Cuda("cuMemAllocAsync: out of memory".into());
    assert!(is_alloc_oom(&driver));
    // DEVICE_LOST and other faults must not retry.
    for msg in [
        "zeCommandListCreate returned 0x70000001",
        "cuda: invalid device function",
        "cuda: an illegal memory access was encountered",
        "gpu error: buffer too small for kernel args",
        "hip runtime: hipErrorInvalidValue",
        "metal: command buffer was cancelled",
        "out of bounds index in slot 4",
        "ZE_RESULT_ERROR_INVALID_NATIVE_BINARY",
    ] {
        assert!(!is_alloc_oom(&msg), "{msg}");
    }
}
