# engine

The engine crates deal with the GPU/CPU, and work entirely in preloaded raw weights
and tokens.

<!-- crate table -->
<table>
<tr><th>Folder</th><th>Crate</th><th>Description</th></tr>
<tr><td><a href="automod">automod/</a></td><td>tessera-automod</td><td>Proc-macro that emits mod declarations for a directory</td></tr>
<tr><td colspan="3"><a href="codecs"><b>codecs/</b></a></td></tr>
<tr><td>&emsp;<a href="codecs/codec">codec/</a></td><td>tessera-codec</td><td>Vision and audio codec traits, their registries and shared code</td></tr>
<tr><td>&emsp;<a href="codecs/ds41">ds41/</a></td><td>tessera-codec-ds41</td><td>The DeepSeek-V4.1 vision codec</td></tr>
<tr><td>&emsp;<a href="codecs/glm53">glm53/</a></td><td>tessera-codec-glm53</td><td>The GLM-5.3 vision codec</td></tr>
<tr><td>&emsp;<a href="codecs/hy4">hy4/</a></td><td>tessera-codec-hy4</td><td>The Hy4 vision codec</td></tr>
<tr><td>&emsp;<a href="codecs/inkling2">inkling2/</a></td><td>tessera-codec-inkling2</td><td>The Inkling-2 vision codec</td></tr>
<tr><td>&emsp;<a href="codecs/nemotron-parse">nemotron-parse/</a></td><td>tessera-codec-nemotron-parse</td><td>The Nemotron-3.5-Parse vision codec</td></tr>
<tr><td>&emsp;<a href="codecs/nemotron-transcribe">nemotron-transcribe/</a></td><td>tessera-codec-nemotron-transcribe</td><td>The Nemotron transcription audio codec and its diarization</td></tr>
<tr><td>&emsp;<a href="codecs/qwen3-asr">qwen3-asr/</a></td><td>tessera-codec-qwen3-asr</td><td>The Qwen3-ASR audio codec</td></tr>
<tr><td>&emsp;<a href="codecs/qwen35">qwen35/</a></td><td>tessera-codec-qwen35</td><td>The Qwen3-VL vision codec and its embedding input packing</td></tr>
<tr><td><a href="engine">engine/</a></td><td>tessera-engine</td><td>Runs graphs: a decode loop over a stepper, or one forward launch</td></tr>
<tr><td colspan="3"><a href="engine"><b>engine/</b></a></td></tr>
<tr><td>&emsp;<a href="engine/forward">forward/</a></td><td>tessera-engine-forward</td><td>Runs forward graphs and individual graph steps</td></tr>
<tr><td colspan="3"><a href="gpu"><b>gpu/</b></a></td></tr>
<tr><td>&emsp;<a href="gpu/dl">dl/</a></td><td>tessera-dl</td><td>dlopen for the runtimes that load at run time</td></tr>
<tr><td>&emsp;<a href="gpu/gpukit">gpukit/</a></td><td>tessera-gpukit</td><td>The GPU runtimes tessera loads at run time: pipelines and buffers</td></tr>
<tr><td>&emsp;<a href="gpu/platform">platform/</a></td><td>tessera-platform</td><td>Plain hardware description: platforms, limits and the per-architecture table</td></tr>
<tr><td>&emsp;<a href="gpu/work">work/</a></td><td>tessera-work</td><td>A launch's work: ops per trip and the load they make</td></tr>
<tr><td><a href="hooks">hooks/</a></td><td>tessera-engine-hooks</td><td>Engine calls and types that speculative decoders share with the engine</td></tr>
<tr><td colspan="3"><a href="ir"><b>ir/</b></a></td></tr>
<tr><td>&emsp;<a href="ir/graph">graph/</a></td><td>tessera-graph</td><td>The model graph: typed nodes, symbolic shapes, a JSON form</td></tr>
<tr><td>&emsp;<a href="ir/graph-passes">graph-passes/</a></td><td>tessera-graph-passes</td><td>Graph passes: tensor and expert parallel splits, owned rows</td></tr>
<tr><td>&emsp;<a href="ir/interp">interp/</a></td><td>tessera-interp</td><td>The CPU reference for every plan: runs a graph op by op</td></tr>
<tr><td>&emsp;<a href="ir/kv">kv/</a></td><td>tessera-kv</td><td>Pages of kept rows, shared between runs by refcount</td></tr>
<tr><td>&emsp;<a href="ir/mem">mem/</a></td><td>tessera-mem</td><td>Buffers in zones, typed views onto them, and storage forms</td></tr>
<tr><td>&emsp;<a href="ir/testkit">testkit/</a></td><td>tessera-testkit</td><td>Helpers that tests share: noise, comparisons and scratch files</td></tr>
<tr><td>&emsp;<a href="ir/trace">trace/</a></td><td>tessera-trace</td><td>Builds graphs by running model descriptions</td></tr>
<tr><td>&emsp;<a href="ir/trace-derive">trace-derive/</a></td><td>tessera-trace-derive</td><td>#[derive(Weights)] for model descriptions</td></tr>
<tr><td>&emsp;<a href="ir/turns">turns/</a></td><td>tessera-turns</td><td>Turns between models on one device, by load cost</td></tr>
<tr><td colspan="3"><a href="models"><b>models/</b></a></td></tr>
<tr><td>&emsp;<a href="models/core">core/</a></td><td>tessera-models-core</td><td>Parts that model descriptions share</td></tr>
<tr><td>&emsp;<a href="models/dense">dense/</a></td><td>tessera-models-dense</td><td>Dense decoder and encoder model descriptions</td></tr>
<tr><td>&emsp;<a href="models/diffusion">diffusion/</a></td><td>tessera-models-diffusion</td><td>Diffusion model descriptions and their text and image coders</td></tr>
<tr><td>&emsp;<a href="models/ds41">ds41/</a></td><td>tessera-models-ds41</td><td>DeepSeek-V4.1-Flash and ERNIE 5.5 Flash models, DSpark drafter, and vision descriptions</td></tr>
<tr><td>&emsp;<a href="models/encoders">encoders/</a></td><td>tessera-models-encoders</td><td>Embedding, document and tagging model descriptions</td></tr>
<tr><td>&emsp;<a href="models/models">models/</a></td><td>tessera-models</td><td>Model descriptions, traced into graphs</td></tr>
<tr><td>&emsp;<a href="models/moe">moe/</a></td><td>tessera-models-moe</td><td>Latent-attention and routed-expert model descriptions</td></tr>
<tr><td colspan="3"><a href="plan"><b>plan/</b></a></td></tr>
<tr><td>&emsp;<a href="plan/codegen">codegen/</a></td><td>tessera-codegen</td><td>Generates kernel text for every dialect, and counts what it costs</td></tr>
<tr><td>&emsp;<a href="plan/comm">comm/</a></td><td>tessera-engine-comm</td><td>Moves bytes between ranks over sockets, shared memory or RDMA</td></tr>
<tr><td>&emsp;<a href="plan/host">host/</a></td><td>tessera-host</td><td>Runs kernel bodies on the host, each group in lockstep</td></tr>
<tr><td>&emsp;<a href="plan/jit">jit/</a></td><td>tessera-jit</td><td>Compiles kernel bodies for the host with Cranelift as plans are made</td></tr>
<tr><td>&emsp;<a href="plan/kernel-macro">kernel-macro/</a></td><td>tessera-kernel-macro</td><td>#[kernel]: a Rust function body as a kernel tree</td></tr>
<tr><td>&emsp;<a href="plan/lower">lower/</a></td><td>tessera-lower</td><td>Lowers a graph to a plan of kernel launches</td></tr>
<tr><td>&emsp;<a href="plan/profile">profile/</a></td><td>tessera-profile</td><td>Kernel timing, ptxas checks, kernel and graph caches, kernel file overrides</td></tr>
<tr><td>&emsp;<a href="plan/registry">registry/</a></td><td>tessera-kernel-registry</td><td>Registered kernel knobs, bases and backend files</td></tr>
<tr><td>&emsp;<a href="plan/run">run/</a></td><td>tessera-run</td><td>Runs lowered plans on the host, Metal, CUDA or ROCm</td></tr>
<tr><td>&emsp;<a href="plan/run-device">run-device/</a></td><td>tessera-run-device</td><td>Runs lowered plans on a live Metal, CUDA or ROCm GPU</td></tr>
<tr><td>&emsp;<a href="plan/sim">sim/</a></td><td>tessera-sim</td><td>Analytic models of GPUs: what a launch should cost</td></tr>
<tr><td>&emsp;<a href="plan/steps">steps/</a></td><td>tessera-steps</td><td>A plan of kernel launches, with its slots and hazards</td></tr>
<tr><td><a href="registry">registry/</a></td><td>tessera-registry</td><td>Link-time registries: declaration, selection and faults</td></tr>
<tr><td colspan="3"><a href="rules"><b>rules/</b></a></td></tr>
<tr><td>&emsp;<a href="rules/attention">attention/</a></td><td>tessera-attention</td><td>Attention kernels for the CPU and the GPU, registered as lowering rules</td></tr>
<tr><td>&emsp;<a href="rules/cases">cases/</a></td><td>tessera-rule-cases</td><td>Runs JSON lowering cases: pick checks and GPU parity</td></tr>
<tr><td>&emsp;<a href="rules/composites">composites/</a></td><td>tessera-composites</td><td>Named composites: the ports and values a rule reads, checked against traces</td></tr>
<tr><td>&emsp;<a href="rules/cpu">cpu/</a></td><td>tessera-cpu</td><td>CPU kernels for matmuls: short bodies over a dot primitive</td></tr>
<tr><td>&emsp;<a href="rules/cuda-attention">cuda-attention/</a></td><td>tessera-cuda-attention</td><td>CUDA MLA, GQA, and indexer kernels, registered as lowering rules</td></tr>
<tr><td>&emsp;<a href="rules/cuda-delta">cuda-delta/</a></td><td>tessera-cuda-delta</td><td>CUDA Gated DeltaNet, Mamba-2 SSM and conv kernels, registered as lowering rules</td></tr>
<tr><td>&emsp;<a href="rules/cuda-dflash">cuda-dflash/</a></td><td>tessera-cuda-dflash</td><td>CUDA fused DFlash bridge, refine, and selector kernels</td></tr>
<tr><td>&emsp;<a href="rules/cuda-ds41">cuda-ds41/</a></td><td>tessera-cuda-ds41</td><td>CUDA Blackwell rules for DeepSeek-V4.1 sparse attention and pooling</td></tr>
<tr><td>&emsp;<a href="rules/cuda-fitq">cuda-fitq/</a></td><td>tessera-cuda-fitq</td><td>CUDA FITQ 1.0 dense and MoE kernels and lowering rules</td></tr>
<tr><td>&emsp;<a href="rules/cuda-gqa256">cuda-gqa256/</a></td><td>tessera-cuda-gqa256</td><td>CUDA GQA-256 and D=512 GQA attention kernels, registered as lowering rules</td></tr>
<tr><td>&emsp;<a href="rules/cuda-head">cuda-head/</a></td><td>tessera-cuda-head</td><td>CUDA screened LM head: INT4 screen, exact BF16 pick</td></tr>
<tr><td>&emsp;<a href="rules/cuda-int8">cuda-int8/</a></td><td>tessera-cuda-int8</td><td>CUDA matmul for int8 and fp8 group weights and grouped MXFP4 MoE</td></tr>
<tr><td>&emsp;<a href="rules/cuda-kernels">cuda-kernels/</a></td><td>tessera-cuda-kernels</td><td>CUDA kernel files and their lowering rules</td></tr>
<tr><td>&emsp;<a href="rules/cuda-linear">cuda-linear/</a></td><td>tessera-cuda-linear</td><td>CUDA MXFP8 and linear lowering rules and kernels</td></tr>
<tr><td>&emsp;<a href="rules/cuda-mhc">cuda-mhc/</a></td><td>tessera-cuda-mhc</td><td>CUDA 4-stream mHC kernels, registered as lowering rules</td></tr>
<tr><td>&emsp;<a href="rules/cuda-relu2">cuda-relu2/</a></td><td>tessera-cuda-relu2</td><td>CUDA MoE kernels: fused ReLU^2 trellis and picked MXFP4</td></tr>
<tr><td>&emsp;<a href="rules/cuda-rocm-attention">cuda-rocm-attention/</a></td><td>tessera-cuda-rocm-attention</td><td>CUDA and ROCm attention kernels, registered as lowering rules</td></tr>
<tr><td>&emsp;<a href="rules/cuda-rocm-bf16">cuda-rocm-bf16/</a></td><td>tessera-cuda-rocm-bf16</td><td>CUDA and ROCm BF16 decode projection kernels</td></tr>
<tr><td>&emsp;<a href="rules/cuda-rocm-qsa">cuda-rocm-qsa/</a></td><td>tessera-cuda-rocm-qsa</td><td>CUDA and ROCm QSA, Lightning Indexer and Gated DeltaNet lowering rules</td></tr>
<tr><td>&emsp;<a href="rules/cuda-rocm-trellis">cuda-rocm-trellis/</a></td><td>tessera-cuda-rocm-trellis</td><td>CUDA and ROCm trellis matmul kernels, registered as lowering rules</td></tr>
<tr><td>&emsp;<a href="rules/cuda-trellis-a8">cuda-trellis-a8/</a></td><td>tessera-cuda-trellis-a8</td><td>CUDA int8 activation path for rotated pmul1x-f16 trellis prefill</td></tr>
<tr><td>&emsp;<a href="rules/cuda-trellis-moe">cuda-trellis-moe/</a></td><td>tessera-cuda-trellis-moe</td><td>CUDA fused trellis MoE decode and prefill kernels, registered as lowering rules</td></tr>
<tr><td>&emsp;<a href="rules/device">device/</a></td><td>tessera-device</td><td>Device headers, import scanner, host proxy and launcher for recipe kernels</td></tr>
<tr><td>&emsp;<a href="rules/device-grid">device-grid/</a></td><td>tessera-device-grid</td><td>Persistent-grid collectives and the resident whole-step decoder</td></tr>
<tr><td>&emsp;<a href="rules/device-linear">device-linear/</a></td><td>tessera-device-linear</td><td>CUDA and ROCm dense, GEMV and stacked matmul rules</td></tr>
<tr><td>&emsp;<a href="rules/fused">fused/</a></td><td>tessera-fused</td><td>DSL fused row kernels</td></tr>
<tr><td>&emsp;<a href="rules/guest">guest/</a></td><td>tessera-guest</td><td>The recipe module ABI: memory hand-off and the table format</td></tr>
<tr><td>&emsp;<a href="rules/hca">hca/</a></td><td>tessera-hca</td><td>Hierarchical compressed attention kernels registered as lowering rules</td></tr>
<tr><td>&emsp;<a href="rules/intel-attention">intel-attention/</a></td><td>tessera-intel-attention</td><td>Intel Xe2 OpenCL C attention lowering rules</td></tr>
<tr><td>&emsp;<a href="rules/intel-linear">intel-linear/</a></td><td>tessera-intel-linear</td><td>Intel Xe2 OpenCL C linear matmul and GEMV lowering rules</td></tr>
<tr><td>&emsp;<a href="rules/intel-trellis">intel-trellis/</a></td><td>tessera-intel-trellis</td><td>Intel Xe2 EXLR8 trellis decode rules</td></tr>
<tr><td>&emsp;<a href="rules/kernels">kernels/</a></td><td>tessera-kernels</td><td>Kernels and the lowering rules for each</td></tr>
<tr><td>&emsp;<a href="rules/linear">linear/</a></td><td>tessera-linear</td><td>Generated matmul kernels, registered as lowering rules</td></tr>
<tr><td>&emsp;<a href="rules/metal-attention">metal-attention/</a></td><td>tessera-metal-attention</td><td>Metal attention and indexer kernels, registered as lowering rules</td></tr>
<tr><td>&emsp;<a href="rules/metal-delta">metal-delta/</a></td><td>tessera-metal-delta</td><td>Metal Gated DeltaNet, KDA and causal conv kernels, registered as lowering rules</td></tr>
<tr><td>&emsp;<a href="rules/metal-kernels">metal-kernels/</a></td><td>tessera-metal-kernels</td><td>Metal argmax, batched matmul, convolution and rope kernels, registered as lowering rules</td></tr>
<tr><td>&emsp;<a href="rules/metal-linear">metal-linear/</a></td><td>tessera-metal-linear</td><td>Metal matmul, stacked and MoE kernels, registered as lowering rules</td></tr>
<tr><td>&emsp;<a href="rules/metal-trellis">metal-trellis/</a></td><td>tessera-metal-trellis</td><td>Metal dense and picked trellis matmuls, registered as lowering rules</td></tr>
<tr><td>&emsp;<a href="rules/metal-trellis-a8">metal-trellis-a8/</a></td><td>tessera-metal-trellis-a8</td><td>Metal int8 activation prefill for rotated pmul1x-f16 trellis on tensor ops</td></tr>
<tr><td>&emsp;<a href="rules/rocm-kernels">rocm-kernels/</a></td><td>tessera-rocm-kernels</td><td>ROCm kernel files and their lowering rules</td></tr>
<tr><td>&emsp;<a href="rules/rocm-linear">rocm-linear/</a></td><td>tessera-rocm-linear</td><td>ROCm linear matmul, trellis MMA, and MoE lowering rules</td></tr>
<tr><td>&emsp;<a href="rules/rules">rules/</a></td><td>tessera-rules</td><td>Links every lowering rule crate</td></tr>
<tr><td>&emsp;<a href="rules/tree-attn">tree-attn/</a></td><td>tessera-tree-attn</td><td>Exact tree-topology MLA/GQA/DSA attention, tree-causal masking, and accepted-path KV compaction rules</td></tr>
<tr><td>&emsp;<a href="rules/tree-kda">tree-kda/</a></td><td>tessera-tree-kda</td><td>CPU and CUDA tree-topology KDA and conv verification kernels</td></tr>
<tr><td>&emsp;<a href="rules/wasm">wasm/</a></td><td>tessera-wasm</td><td>Lowering rules a sandboxed wasm module proposes, over JSON</td></tr>
<tr><td><a href="settings">settings/</a></td><td>tessera-engine-settings</td><td>Knobs the front end sets once and the engine reads</td></tr>
<tr><td><a href="speculate">speculate/</a></td><td>tessera-speculate</td><td>Speculative decoders that draft tokens and verify them on a target</td></tr>
<tr><td colspan="3"><a href="speculate"><b>speculate/</b></a></td></tr>
<tr><td>&emsp;<a href="speculate/cases">cases/</a></td><td>tessera-speculate-cases</td><td>Runs JSON speculative decoding cases against greedy target answers</td></tr>
<tr><td>&emsp;<a href="speculate/core">core/</a></td><td>tessera-speculate-core</td><td>Draft length, guided verify and draft policy state shared by speculative decoders</td></tr>
<tr><td>&emsp;<a href="speculate/draft">draft/</a></td><td>tessera-speculate-draft</td><td>Draft model runners for DFlash, MTP and DFly speculative decoders</td></tr>
<tr><td>&emsp;<a href="speculate/tree">tree/</a></td><td>tessera-speculate-tree</td><td>Best-first Markov speculative trees and exact lossless verification</td></tr>
</table>
