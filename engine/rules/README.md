# engine/rules

<!-- crate table -->
<table>
<tr><th>Folder</th><th>Crate</th><th>Description</th></tr>
<tr><td><a href="attention">attention/</a></td><td>tessera-attention</td><td>Attention kernels for the CPU and the GPU, registered as lowering rules</td></tr>
<tr><td><a href="cases">cases/</a></td><td>tessera-rule-cases</td><td>Runs JSON lowering cases: pick checks and GPU parity</td></tr>
<tr><td><a href="composites">composites/</a></td><td>tessera-composites</td><td>Named composites: the ports and values a rule reads, checked against traces</td></tr>
<tr><td><a href="cpu">cpu/</a></td><td>tessera-cpu</td><td>CPU kernels for matmuls: short bodies over a dot primitive</td></tr>
<tr><td><a href="cuda-attention">cuda-attention/</a></td><td>tessera-cuda-attention</td><td>CUDA MLA, GQA, and indexer kernels, registered as lowering rules</td></tr>
<tr><td><a href="cuda-delta">cuda-delta/</a></td><td>tessera-cuda-delta</td><td>CUDA Gated DeltaNet, Mamba-2 SSM and conv kernels, registered as lowering rules</td></tr>
<tr><td><a href="cuda-dflash">cuda-dflash/</a></td><td>tessera-cuda-dflash</td><td>CUDA fused DFlash bridge, refine, and selector kernels</td></tr>
<tr><td><a href="cuda-ds41">cuda-ds41/</a></td><td>tessera-cuda-ds41</td><td>CUDA Blackwell rules for DeepSeek-V4.1 sparse attention and pooling</td></tr>
<tr><td><a href="cuda-fitq">cuda-fitq/</a></td><td>tessera-cuda-fitq</td><td>CUDA FITQ 1.0 dense and MoE kernels and lowering rules</td></tr>
<tr><td><a href="cuda-gqa256">cuda-gqa256/</a></td><td>tessera-cuda-gqa256</td><td>CUDA GQA-256 and D=512 GQA attention kernels, registered as lowering rules</td></tr>
<tr><td><a href="cuda-head">cuda-head/</a></td><td>tessera-cuda-head</td><td>CUDA screened LM head: INT4 screen, exact BF16 pick</td></tr>
<tr><td><a href="cuda-int8">cuda-int8/</a></td><td>tessera-cuda-int8</td><td>CUDA matmul for int8 and fp8 group weights and grouped MXFP4 MoE</td></tr>
<tr><td><a href="cuda-kernels">cuda-kernels/</a></td><td>tessera-cuda-kernels</td><td>CUDA kernel files and their lowering rules</td></tr>
<tr><td><a href="cuda-linear">cuda-linear/</a></td><td>tessera-cuda-linear</td><td>CUDA MXFP8 and linear lowering rules and kernels</td></tr>
<tr><td><a href="cuda-mhc">cuda-mhc/</a></td><td>tessera-cuda-mhc</td><td>CUDA 4-stream mHC kernels, registered as lowering rules</td></tr>
<tr><td><a href="cuda-relu2">cuda-relu2/</a></td><td>tessera-cuda-relu2</td><td>CUDA MoE kernels: fused ReLU^2 trellis and picked MXFP4</td></tr>
<tr><td><a href="cuda-rocm-attention">cuda-rocm-attention/</a></td><td>tessera-cuda-rocm-attention</td><td>CUDA and ROCm attention kernels, registered as lowering rules</td></tr>
<tr><td><a href="cuda-rocm-bf16">cuda-rocm-bf16/</a></td><td>tessera-cuda-rocm-bf16</td><td>CUDA and ROCm BF16 decode projection kernels</td></tr>
<tr><td><a href="cuda-rocm-qsa">cuda-rocm-qsa/</a></td><td>tessera-cuda-rocm-qsa</td><td>CUDA and ROCm QSA, Lightning Indexer and Gated DeltaNet lowering rules</td></tr>
<tr><td><a href="cuda-rocm-trellis">cuda-rocm-trellis/</a></td><td>tessera-cuda-rocm-trellis</td><td>CUDA and ROCm trellis matmul kernels, registered as lowering rules</td></tr>
<tr><td><a href="cuda-trellis-a8">cuda-trellis-a8/</a></td><td>tessera-cuda-trellis-a8</td><td>CUDA int8 activation path for rotated pmul1x-f16 trellis prefill</td></tr>
<tr><td><a href="cuda-trellis-moe">cuda-trellis-moe/</a></td><td>tessera-cuda-trellis-moe</td><td>CUDA fused trellis MoE decode and prefill kernels, registered as lowering rules</td></tr>
<tr><td><a href="device">device/</a></td><td>tessera-device</td><td>Device headers, import scanner, host proxy and launcher for recipe kernels</td></tr>
<tr><td><a href="device-grid">device-grid/</a></td><td>tessera-device-grid</td><td>Persistent-grid collectives and the resident whole-step decoder</td></tr>
<tr><td><a href="device-linear">device-linear/</a></td><td>tessera-device-linear</td><td>CUDA and ROCm dense, GEMV and stacked matmul rules</td></tr>
<tr><td><a href="fused">fused/</a></td><td>tessera-fused</td><td>DSL fused row kernels</td></tr>
<tr><td><a href="guest">guest/</a></td><td>tessera-guest</td><td>The recipe module ABI: memory hand-off and the table format</td></tr>
<tr><td><a href="hca">hca/</a></td><td>tessera-hca</td><td>Hierarchical compressed attention kernels registered as lowering rules</td></tr>
<tr><td><a href="intel-attention">intel-attention/</a></td><td>tessera-intel-attention</td><td>Intel Xe2 OpenCL C attention lowering rules</td></tr>
<tr><td><a href="intel-linear">intel-linear/</a></td><td>tessera-intel-linear</td><td>Intel Xe2 OpenCL C linear matmul and GEMV lowering rules</td></tr>
<tr><td><a href="intel-trellis">intel-trellis/</a></td><td>tessera-intel-trellis</td><td>Intel Xe2 EXLR8 trellis decode rules</td></tr>
<tr><td><a href="kernels">kernels/</a></td><td>tessera-kernels</td><td>Kernels and the lowering rules for each</td></tr>
<tr><td><a href="linear">linear/</a></td><td>tessera-linear</td><td>Generated matmul kernels, registered as lowering rules</td></tr>
<tr><td><a href="metal-attention">metal-attention/</a></td><td>tessera-metal-attention</td><td>Metal attention and indexer kernels, registered as lowering rules</td></tr>
<tr><td><a href="metal-delta">metal-delta/</a></td><td>tessera-metal-delta</td><td>Metal Gated DeltaNet, KDA and causal conv kernels, registered as lowering rules</td></tr>
<tr><td><a href="metal-kernels">metal-kernels/</a></td><td>tessera-metal-kernels</td><td>Metal argmax, batched matmul, convolution and rope kernels, registered as lowering rules</td></tr>
<tr><td><a href="metal-linear">metal-linear/</a></td><td>tessera-metal-linear</td><td>Metal matmul, stacked and MoE kernels, registered as lowering rules</td></tr>
<tr><td><a href="metal-trellis">metal-trellis/</a></td><td>tessera-metal-trellis</td><td>Metal dense and picked trellis matmuls, registered as lowering rules</td></tr>
<tr><td><a href="metal-trellis-a8">metal-trellis-a8/</a></td><td>tessera-metal-trellis-a8</td><td>Metal int8 activation prefill for rotated pmul1x-f16 trellis on tensor ops</td></tr>
<tr><td><a href="rocm-kernels">rocm-kernels/</a></td><td>tessera-rocm-kernels</td><td>ROCm kernel files and their lowering rules</td></tr>
<tr><td><a href="rocm-linear">rocm-linear/</a></td><td>tessera-rocm-linear</td><td>ROCm linear matmul, trellis MMA, and MoE lowering rules</td></tr>
<tr><td><a href="rules">rules/</a></td><td>tessera-rules</td><td>Links every lowering rule crate</td></tr>
<tr><td><a href="tree-attn">tree-attn/</a></td><td>tessera-tree-attn</td><td>Exact tree-topology MLA/GQA/DSA attention, tree-causal masking, and accepted-path KV compaction rules</td></tr>
<tr><td><a href="tree-kda">tree-kda/</a></td><td>tessera-tree-kda</td><td>CPU and CUDA tree-topology KDA and conv verification kernels</td></tr>
<tr><td><a href="wasm">wasm/</a></td><td>tessera-wasm</td><td>Lowering rules a sandboxed wasm module proposes, over JSON</td></tr>
</table>
