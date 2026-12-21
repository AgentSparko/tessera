# Kindling AI's Tessera

Tessera is an incredibly fast engine that runs every kind of AI model on every kind of hardware.

Generate text, images, embeddings, video (* soon), read documents, transcribe audio, and much more.

Join us on discord to learn more: https://discord.gg/8EAvYPV2rE

## Getting Started

Tessera is easiest to run via npx.

It has a full CLI (run `--help` to see every option) but it also ships with a built-in model that understands
everything it can do:

```
npx @kindlingai/tessera "start a qwen 0.6b model for me"
```

or without node.js:

```
curl -LsSf https://tessera.kindlingai.dev/install | sh
tessera "start a qwen 0.6b model for me"
```

### Multi-node

Multi-node launches are slightly more work: add `rank` and `peers`, and `--moe tp|ep|tp2`. Use
`--sums p2p` for single-node, multi-gpu setups and `--sums arx` with `--verbs <dev>` or
`--ring <prev>,.../<next>,...`.

Example:

```
PEERS="10.0.0.1:29500,10.0.0.2:29500,10.0.0.3:29500,10.0.0.4:29500"
# On each host (set RANK=0, 1, 2, 3 per host; use --moe tp or --moe ep):
tessera --model hf:<owner>/<name> serve \
  --rank "$RANK" --peers "$PEERS" \
  --moe tp \
  --sums arx --verbs mlx5_0
```

## For Developers

Tessera is an engine to build engines.

In Tessera's recipes, you define the shape of your model in code, and the engine makes an optimized engine for your
hardware, automatically.

If the automatic optimizer isn't good enough, you can write GPU-native code that makes use of the platform
services to squeeze all of the performance out the hardware.

PRs are welcome to add new model support, new weight format support, new hardware support, and missing features.

Join us on discord (https://discord.gg/8EAvYPV2rE) to discuss larger features to help us land them more smoothly.

## Supported Hardware

 - CUDA (NVIDIA)
 - ROCm (AMD)
 - Metal (Apple)
 - CPU (any)

## Supported Models

Run recipes with `tessera --recipe <recipe>`. Recipes include a pinned set of huggingface weights that are tested and approved by Kindling.

| Recipe | Weights | About |
| --- | --- | --- |
| `clef-2` | [Cloudflare/clef-2@0fe0dd3](https://huggingface.co/Cloudflare/clef-2/tree/0fe0dd34811ce7402715d7f37ea48ae3147394df) | Clef 2: one joint decision over a state's typed questions |
| `embeddinggemma-2` | [kindlingai/embeddinggemma-2-exlr8-mixed-k@bcc16c7](https://huggingface.co/kindlingai/embeddinggemma-2-exlr8-mixed-k/tree/bcc16c7055a681ffc32a283345932359e11ff06c) | EmbeddingGemma 2: one vector for each text, for search |
| `flux2-klein` | [black-forest-labs/FLUX.2-klein-4B@e7b7dc2](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/tree/e7b7dc27f91deacad38e78976d1f2b499d76a294) | FLUX.2 klein 4B: pictures from a text prompt |
| `flux2-klein-9b` | [black-forest-labs/FLUX.2-klein-9B@1498bcb](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B/tree/1498bcb8aaebb230bae82c34b02ecc4087beebac) | FLUX.2 klein 9B: pictures from a text prompt |
| `flux3-klein` | [black-forest-labs/flux-3-image-klein@3b767ff](https://huggingface.co/black-forest-labs/flux-3-image-klein/tree/3b767ff9b5261d71645e2ec49d87d298d955238d) | FLUX.3 klein: pictures from a text prompt |
| `gemma-4-e4b` | [kindlingai/gemma-4-e4b-exlr8@0f1e200](https://huggingface.co/kindlingai/gemma-4-e4b-exlr8/tree/0f1e200dba737d3f2162950ab04614ebce2ab501) | Google Gemma 4 E4B: chat, questions and short writing tasks |
| `minimax-h3` | [MiniMaxAI/MiniMax-H3@1225329](https://huggingface.co/MiniMaxAI/MiniMax-H3/tree/12253298adb81e36757eabebb81d2ba1c0cc70cc) | MiniMax-H3: video and stereo sound from a text prompt |
| `qwen-image-2.1` | [Qwen/Qwen-Image-2.1@d26bb61](https://huggingface.co/Qwen/Qwen-Image-2.1/tree/d26bb61231c349cf6b7896fa83353113880e1ba3) | Qwen-Image 2.1: pictures from a text prompt |
| `qwen3-0.6b` | [Qwen/Qwen3-0.6B@c1899de](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca) | Qwen3 0.6B: a small, fast chat model |
| `qwen3.8-27b` | [Qwen/Qwen3.8-27B@3756181](https://huggingface.co/Qwen/Qwen3.8-27B/tree/37561816e66b5b9153b1b64c10968c18c1e6f4a0) | Qwen3.8 27B in BF16: a large chat model |
| `examples/recipes/flux2-klein-script` | [black-forest-labs/FLUX.2-klein-4B@e7b7dc2](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/tree/e7b7dc27f91deacad38e78976d1f2b499d76a294) | FLUX.2 klein 4B: pictures from a text prompt, with a step script |
| `examples/recipes/glm53-gb10x4` | [kindlingai/glm-5.3-exlr8-k2-k3-k4@9e25c28](https://huggingface.co/kindlingai/glm-5.3-exlr8-k2-k3-k4/tree/9e25c28a2e8808d8b2599d780521fd6af24e7558) | GLM-5.3 exlr8 (bit280) for four GB10 ranks with fused routed MoE |
| `examples/recipes/glm53f-pro6000` | [kindlingai/glm-5.3-flash-exlr8-k2-k3-k4@ed2df04](https://huggingface.co/kindlingai/glm-5.3-flash-exlr8-k2-k3-k4/tree/ed2df048741ed387a9be5d43723057c843a3bcfd) | GLM-5.3-Flash exlr8 bit201-k4sh with 1M context, 1.31M INT4 KV, MXFP8 head, and DFlash2 for 1x RTX PRO 6000 (96 GB) |
| `examples/recipes/hy4-flash` | [kindlingai/Hy4-flash-exlr8-k2-k3-k4@e423a85](https://huggingface.co/kindlingai/Hy4-flash-exlr8-k2-k3-k4/tree/e423a8517d2ea804d40bece8ec4929e6ff7f73b9) | Hy4-flash exlr8 (MXFP8, BF16 compute, INT4 KV, DFly2) with profiles: gb10x1, gb10x2, pro6000 |
| `examples/recipes/qwen3-graph` | [Qwen/Qwen3-0.6B@c1899de](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca) | Qwen3 0.6B, with its step graph built by a wasm recipe module |
| `examples/recipes/smollm2` | [HuggingFaceTB/SmolLM2-1.7B-Instruct@31b70e2](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct/tree/31b70e2e869a7173562077fd711b654946d38674) | SmolLM2 1.7B Instruct: chat with OpenAI tool calling |
| `examples/recipes/tessera-small` | [thejagstudio/tessera-small@e019edd](https://huggingface.co/thejagstudio/tessera-small/tree/e019edd7b29367821c05e6261bc40294ce6f8d27) | tessera-small: 16x16 palette sprites from a text prompt (CC BY-NC 4.0) |

Other weights can be automatically loaded with `tessera --model hf:<owner>/<name>` based on their `config.json` architecture.

| Architecture | `model_type` | `architectures` or `_class_name` |
| --- | --- | --- |
| `bailing` | `bailing_moe_v3_vl`, `bailing_hybrid` | `BailingMoeV3VLForConditionalGeneration` |
| `clef_head` |  | `ClefJointSchemaHead` |
| `drama3` | `fish_omni`, `fish_omni_text` | `FishOmniModel` |
| `ds41` | `deepseek_v41`, `deepseek_v41_text` | `DeepseekV41ForCausalLM` |
| `eg2` |  | `EmbeddingGemma2Model` |
| `ergo` | `ergo` | `ErgoForCausalLM` |
| `ernie55` | `ernie5_5_moe` | `Ernie5_5_MoeForCausalLM` |
| `flux2` |  | `Flux2Transformer2DModel` |
| `flux3` |  | `Flux3Transformer2DModel` |
| `gemma4` | `gemma4`, `gemma4_unified` |  |
| `glm53f` | `glm5_next_text`, `glm5_next` | `Glm5NextForConditionalGeneration`, `Glm5NextForCausalLM` |
| `granite` | `granite` |  |
| `granitemoe` | `granitemoe` |  |
| `hy4` | `hy_v4`, `hy_v4_vl`, `hy_v4_flash` | `HYV4ForCausalLM`, `HYV4ForConditionalGeneration`, `HYV4VLForConditionalGeneration`, `HYV4FlashForCausalLM`, `HYV4FlashForConditionalGeneration` |
| `inkling2` | `inkling2`, `inkling2_loop` | `Inkling2ForConditionalGeneration`, `Inkling2LoopForConditionalGeneration` |
| `kimi_k31` | `kimi_k31`, `kimi_linear` | `KimiK31ForConditionalGeneration`, `KimiLinearForCausalLM` |
| `llama` | `llama` |  |
| `minimax_h3` |  | `MiniMaxH3Transformer3DModel` |
| `minimax_h3_audio` |  | `AutoencoderKLMiniMaxH3Audio` |
| `minimax_h3_vae` |  | `AutoencoderKLMiniMaxH3` |
| `mistral5` | mistral5 |  |
| `mla` | DeepSeek-V3 config keys |  |
| `muse_glimmer` | `muse_glimmer` | `MuseGlimmerForConditionalGeneration` |
| `nemotron3_diarization` | `nemotron3_diarization` | `Nemotron3DiarizationForAudioFrameClassification` |
| `nemotron_asr_stream` | `nemotron3_5_asr` | `Nemotron3_5AsrForRNNT` |
| `nemotron_h` | `nemotron_h`, `nemo_speechlm` | `NemotronHForCausalLM`, `Nemotron3_5TranscribeForConditionalGeneration` |
| `nemotron_parse` | `nemotron_parse` | `RadioMBartPrefixForCausalLM` |
| `qwen2` | `qwen2` |  |
| `qwen3` | `qwen3` |  |
| `qwen35` | `qwen3_5`, `qwen3_5_text` | `Qwen3_5ForConditionalGeneration` |
| `qwen3_asr` | `qwen3_asr` | `Qwen3ASRForConditionalGeneration` |
| `qwen3_moe` | `qwen3_moe` |  |
| `qwen3_vl` | `qwen3_vl` |  |
| `qwen4_exp` | `qwen4_exp`, `qwen4_exp_text`, `qwen4`, `qwen4_text`, `qwen4_moe`, `qwen4_moe_text` | `Qwen4ExpForConditionalGeneration`, `Qwen4ExpForCausalLM`, `Qwen4ForConditionalGeneration`, `Qwen4ForCausalLM`, `Qwen4MoeForConditionalGeneration`, `Qwen4MoeForCausalLM` |
| `qwen_image` |  | `QwenImage21Transformer2DModel` |
| `qwen_image_vae` |  | `AutoencoderKLQwenImage21` |
| `silero_vad` | `silero_vad` | `SileroVad` |
| `vae` |  | `AutoencoderKLFlux2` |
| `yolo26` | `yolo26` | `Yolo26` |
| `spacy` | a spaCy pipeline folder, for `task tag` | |

## Development

Run the `tessera` binary from this repo to access the CLI. The codebase is 100% Rust and should
compile on any platform.

To profile, you can:

 1. set `TESSERA_PROFILE=1`, or
 2. use `TESSERA_PROFILE=dynamic` and send `X-Tessera-Profile: 1` during requests.

Make use of `--explain-lowering` to understand how things fall of the fast path and
`--layers` to microbenchmark.

`TESSERA_DUMP_SITES` and `TESSERA_KERNEL_CACHE` can be used to dump kernels and plans
for offline analysis.

## Crates

<!-- crate table -->
<table>
<tr><th>Folder</th><th>Crate</th><th>Description</th></tr>
<tr><td colspan="3"><a href="engine"><b>engine/</b></a></td></tr>
<tr><td>&emsp;<a href="engine/automod">automod/</a></td><td>tessera-automod</td><td>Proc-macro that emits mod declarations for a directory</td></tr>
<tr><td colspan="3">&emsp;<a href="engine/codecs"><b>codecs/</b></a></td></tr>
<tr><td>&emsp;&emsp;<a href="engine/codecs/codec">codec/</a></td><td>tessera-codec</td><td>Vision and audio codec traits, their registries and shared code</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/codecs/ds41">ds41/</a></td><td>tessera-codec-ds41</td><td>The DeepSeek-V4.1 vision codec</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/codecs/glm53">glm53/</a></td><td>tessera-codec-glm53</td><td>The GLM-5.3 vision codec</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/codecs/hy4">hy4/</a></td><td>tessera-codec-hy4</td><td>The Hy4 vision codec</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/codecs/inkling2">inkling2/</a></td><td>tessera-codec-inkling2</td><td>The Inkling-2 vision codec</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/codecs/nemotron-parse">nemotron-parse/</a></td><td>tessera-codec-nemotron-parse</td><td>The Nemotron-3.5-Parse vision codec</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/codecs/nemotron-transcribe">nemotron-transcribe/</a></td><td>tessera-codec-nemotron-transcribe</td><td>The Nemotron transcription audio codec and its diarization</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/codecs/qwen3-asr">qwen3-asr/</a></td><td>tessera-codec-qwen3-asr</td><td>The Qwen3-ASR audio codec</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/codecs/qwen35">qwen35/</a></td><td>tessera-codec-qwen35</td><td>The Qwen3-VL vision codec and its embedding input packing</td></tr>
<tr><td>&emsp;<a href="engine/engine">engine/</a></td><td>tessera-engine</td><td>Runs graphs: a decode loop over a stepper, or one forward launch</td></tr>
<tr><td colspan="3">&emsp;<a href="engine/engine"><b>engine/</b></a></td></tr>
<tr><td>&emsp;&emsp;<a href="engine/engine/forward">forward/</a></td><td>tessera-engine-forward</td><td>Runs forward graphs and individual graph steps</td></tr>
<tr><td colspan="3">&emsp;<a href="engine/gpu"><b>gpu/</b></a></td></tr>
<tr><td>&emsp;&emsp;<a href="engine/gpu/dl">dl/</a></td><td>tessera-dl</td><td>dlopen for the runtimes that load at run time</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/gpu/gpukit">gpukit/</a></td><td>tessera-gpukit</td><td>The GPU runtimes tessera loads at run time: pipelines and buffers</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/gpu/platform">platform/</a></td><td>tessera-platform</td><td>Plain hardware description: platforms, limits and the per-architecture table</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/gpu/work">work/</a></td><td>tessera-work</td><td>A launch's work: ops per trip and the load they make</td></tr>
<tr><td>&emsp;<a href="engine/hooks">hooks/</a></td><td>tessera-engine-hooks</td><td>Engine calls and types that speculative decoders share with the engine</td></tr>
<tr><td colspan="3">&emsp;<a href="engine/ir"><b>ir/</b></a></td></tr>
<tr><td>&emsp;&emsp;<a href="engine/ir/graph">graph/</a></td><td>tessera-graph</td><td>The model graph: typed nodes, symbolic shapes, a JSON form</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/ir/graph-passes">graph-passes/</a></td><td>tessera-graph-passes</td><td>Graph passes: tensor and expert parallel splits, owned rows</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/ir/interp">interp/</a></td><td>tessera-interp</td><td>The CPU reference for every plan: runs a graph op by op</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/ir/kv">kv/</a></td><td>tessera-kv</td><td>Pages of kept rows, shared between runs by refcount</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/ir/mem">mem/</a></td><td>tessera-mem</td><td>Buffers in zones, typed views onto them, and storage forms</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/ir/testkit">testkit/</a></td><td>tessera-testkit</td><td>Helpers that tests share: noise, comparisons and scratch files</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/ir/trace">trace/</a></td><td>tessera-trace</td><td>Builds graphs by running model descriptions</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/ir/trace-derive">trace-derive/</a></td><td>tessera-trace-derive</td><td>#[derive(Weights)] for model descriptions</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/ir/turns">turns/</a></td><td>tessera-turns</td><td>Turns between models on one device, by load cost</td></tr>
<tr><td colspan="3">&emsp;<a href="engine/models"><b>models/</b></a></td></tr>
<tr><td>&emsp;&emsp;<a href="engine/models/core">core/</a></td><td>tessera-models-core</td><td>Parts that model descriptions share</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/models/dense">dense/</a></td><td>tessera-models-dense</td><td>Dense decoder and encoder model descriptions</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/models/diffusion">diffusion/</a></td><td>tessera-models-diffusion</td><td>Diffusion model descriptions and their text and image coders</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/models/ds41">ds41/</a></td><td>tessera-models-ds41</td><td>DeepSeek-V4.1-Flash and ERNIE 5.5 Flash models, DSpark drafter, and vision descriptions</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/models/encoders">encoders/</a></td><td>tessera-models-encoders</td><td>Embedding, document and tagging model descriptions</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/models/models">models/</a></td><td>tessera-models</td><td>Model descriptions, traced into graphs</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/models/moe">moe/</a></td><td>tessera-models-moe</td><td>Latent-attention and routed-expert model descriptions</td></tr>
<tr><td colspan="3">&emsp;<a href="engine/plan"><b>plan/</b></a></td></tr>
<tr><td>&emsp;&emsp;<a href="engine/plan/codegen">codegen/</a></td><td>tessera-codegen</td><td>Generates kernel text for every dialect, and counts what it costs</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/plan/comm">comm/</a></td><td>tessera-engine-comm</td><td>Moves bytes between ranks over sockets, shared memory or RDMA</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/plan/host">host/</a></td><td>tessera-host</td><td>Runs kernel bodies on the host, each group in lockstep</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/plan/jit">jit/</a></td><td>tessera-jit</td><td>Compiles kernel bodies for the host with Cranelift as plans are made</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/plan/kernel-macro">kernel-macro/</a></td><td>tessera-kernel-macro</td><td>#[kernel]: a Rust function body as a kernel tree</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/plan/lower">lower/</a></td><td>tessera-lower</td><td>Lowers a graph to a plan of kernel launches</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/plan/profile">profile/</a></td><td>tessera-profile</td><td>Kernel timing, ptxas checks, kernel and graph caches, kernel file overrides</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/plan/registry">registry/</a></td><td>tessera-kernel-registry</td><td>Registered kernel knobs, bases and backend files</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/plan/run">run/</a></td><td>tessera-run</td><td>Runs lowered plans on the host, Metal, CUDA or ROCm</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/plan/run-device">run-device/</a></td><td>tessera-run-device</td><td>Runs lowered plans on a live Metal, CUDA or ROCm GPU</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/plan/sim">sim/</a></td><td>tessera-sim</td><td>Analytic models of GPUs: what a launch should cost</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/plan/steps">steps/</a></td><td>tessera-steps</td><td>A plan of kernel launches, with its slots and hazards</td></tr>
<tr><td>&emsp;<a href="engine/registry">registry/</a></td><td>tessera-registry</td><td>Link-time registries: declaration, selection and faults</td></tr>
<tr><td colspan="3">&emsp;<a href="engine/rules"><b>rules/</b></a></td></tr>
<tr><td>&emsp;&emsp;<a href="engine/rules/attention">attention/</a></td><td>tessera-attention</td><td>Attention kernels for the CPU and the GPU, registered as lowering rules</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/rules/cases">cases/</a></td><td>tessera-rule-cases</td><td>Runs JSON lowering cases: pick checks and GPU parity</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/rules/composites">composites/</a></td><td>tessera-composites</td><td>Named composites: the ports and values a rule reads, checked against traces</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/rules/cpu">cpu/</a></td><td>tessera-cpu</td><td>CPU kernels for matmuls: short bodies over a dot primitive</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/rules/cuda-attention">cuda-attention/</a></td><td>tessera-cuda-attention</td><td>CUDA MLA, GQA, and indexer kernels, registered as lowering rules</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/rules/cuda-delta">cuda-delta/</a></td><td>tessera-cuda-delta</td><td>CUDA Gated DeltaNet, Mamba-2 SSM and conv kernels, registered as lowering rules</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/rules/cuda-dflash">cuda-dflash/</a></td><td>tessera-cuda-dflash</td><td>CUDA fused DFlash bridge, refine, and selector kernels</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/rules/cuda-ds41">cuda-ds41/</a></td><td>tessera-cuda-ds41</td><td>CUDA Blackwell rules for DeepSeek-V4.1 sparse attention and pooling</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/rules/cuda-fitq">cuda-fitq/</a></td><td>tessera-cuda-fitq</td><td>CUDA FITQ 1.0 dense and MoE kernels and lowering rules</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/rules/cuda-gqa256">cuda-gqa256/</a></td><td>tessera-cuda-gqa256</td><td>CUDA GQA-256 and D=512 GQA attention kernels, registered as lowering rules</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/rules/cuda-head">cuda-head/</a></td><td>tessera-cuda-head</td><td>CUDA screened LM head: INT4 screen, exact BF16 pick</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/rules/cuda-int8">cuda-int8/</a></td><td>tessera-cuda-int8</td><td>CUDA matmul for int8 and fp8 group weights and grouped MXFP4 MoE</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/rules/cuda-kernels">cuda-kernels/</a></td><td>tessera-cuda-kernels</td><td>CUDA kernel files and their lowering rules</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/rules/cuda-linear">cuda-linear/</a></td><td>tessera-cuda-linear</td><td>CUDA MXFP8 and linear lowering rules and kernels</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/rules/cuda-mhc">cuda-mhc/</a></td><td>tessera-cuda-mhc</td><td>CUDA 4-stream mHC kernels, registered as lowering rules</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/rules/cuda-relu2">cuda-relu2/</a></td><td>tessera-cuda-relu2</td><td>CUDA MoE kernels: fused ReLU^2 trellis and picked MXFP4</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/rules/cuda-rocm-attention">cuda-rocm-attention/</a></td><td>tessera-cuda-rocm-attention</td><td>CUDA and ROCm attention kernels, registered as lowering rules</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/rules/cuda-rocm-bf16">cuda-rocm-bf16/</a></td><td>tessera-cuda-rocm-bf16</td><td>CUDA and ROCm BF16 decode projection kernels</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/rules/cuda-rocm-qsa">cuda-rocm-qsa/</a></td><td>tessera-cuda-rocm-qsa</td><td>CUDA and ROCm QSA, Lightning Indexer and Gated DeltaNet lowering rules</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/rules/cuda-rocm-trellis">cuda-rocm-trellis/</a></td><td>tessera-cuda-rocm-trellis</td><td>CUDA and ROCm trellis matmul kernels, registered as lowering rules</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/rules/cuda-trellis-a8">cuda-trellis-a8/</a></td><td>tessera-cuda-trellis-a8</td><td>CUDA int8 activation path for rotated pmul1x-f16 trellis prefill</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/rules/cuda-trellis-moe">cuda-trellis-moe/</a></td><td>tessera-cuda-trellis-moe</td><td>CUDA fused trellis MoE decode and prefill kernels, registered as lowering rules</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/rules/device">device/</a></td><td>tessera-device</td><td>Device headers, import scanner, host proxy and launcher for recipe kernels</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/rules/device-grid">device-grid/</a></td><td>tessera-device-grid</td><td>Persistent-grid collectives and the resident whole-step decoder</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/rules/device-linear">device-linear/</a></td><td>tessera-device-linear</td><td>CUDA and ROCm dense, GEMV and stacked matmul rules</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/rules/fused">fused/</a></td><td>tessera-fused</td><td>DSL fused row kernels</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/rules/guest">guest/</a></td><td>tessera-guest</td><td>The recipe module ABI: memory hand-off and the table format</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/rules/hca">hca/</a></td><td>tessera-hca</td><td>Hierarchical compressed attention kernels registered as lowering rules</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/rules/intel-attention">intel-attention/</a></td><td>tessera-intel-attention</td><td>Intel Xe2 OpenCL C attention lowering rules</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/rules/intel-linear">intel-linear/</a></td><td>tessera-intel-linear</td><td>Intel Xe2 OpenCL C linear matmul and GEMV lowering rules</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/rules/intel-trellis">intel-trellis/</a></td><td>tessera-intel-trellis</td><td>Intel Xe2 EXLR8 trellis decode rules</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/rules/kernels">kernels/</a></td><td>tessera-kernels</td><td>Kernels and the lowering rules for each</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/rules/linear">linear/</a></td><td>tessera-linear</td><td>Generated matmul kernels, registered as lowering rules</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/rules/metal-attention">metal-attention/</a></td><td>tessera-metal-attention</td><td>Metal attention and indexer kernels, registered as lowering rules</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/rules/metal-delta">metal-delta/</a></td><td>tessera-metal-delta</td><td>Metal Gated DeltaNet, KDA and causal conv kernels, registered as lowering rules</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/rules/metal-kernels">metal-kernels/</a></td><td>tessera-metal-kernels</td><td>Metal argmax, batched matmul, convolution and rope kernels, registered as lowering rules</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/rules/metal-linear">metal-linear/</a></td><td>tessera-metal-linear</td><td>Metal matmul, stacked and MoE kernels, registered as lowering rules</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/rules/metal-trellis">metal-trellis/</a></td><td>tessera-metal-trellis</td><td>Metal dense and picked trellis matmuls, registered as lowering rules</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/rules/metal-trellis-a8">metal-trellis-a8/</a></td><td>tessera-metal-trellis-a8</td><td>Metal int8 activation prefill for rotated pmul1x-f16 trellis on tensor ops</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/rules/rocm-kernels">rocm-kernels/</a></td><td>tessera-rocm-kernels</td><td>ROCm kernel files and their lowering rules</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/rules/rocm-linear">rocm-linear/</a></td><td>tessera-rocm-linear</td><td>ROCm linear matmul, trellis MMA, and MoE lowering rules</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/rules/rules">rules/</a></td><td>tessera-rules</td><td>Links every lowering rule crate</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/rules/tree-attn">tree-attn/</a></td><td>tessera-tree-attn</td><td>Exact tree-topology MLA/GQA/DSA attention, tree-causal masking, and accepted-path KV compaction rules</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/rules/tree-kda">tree-kda/</a></td><td>tessera-tree-kda</td><td>CPU and CUDA tree-topology KDA and conv verification kernels</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/rules/wasm">wasm/</a></td><td>tessera-wasm</td><td>Lowering rules a sandboxed wasm module proposes, over JSON</td></tr>
<tr><td>&emsp;<a href="engine/settings">settings/</a></td><td>tessera-engine-settings</td><td>Knobs the front end sets once and the engine reads</td></tr>
<tr><td>&emsp;<a href="engine/speculate">speculate/</a></td><td>tessera-speculate</td><td>Speculative decoders that draft tokens and verify them on a target</td></tr>
<tr><td colspan="3">&emsp;<a href="engine/speculate"><b>speculate/</b></a></td></tr>
<tr><td>&emsp;&emsp;<a href="engine/speculate/cases">cases/</a></td><td>tessera-speculate-cases</td><td>Runs JSON speculative decoding cases against greedy target answers</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/speculate/core">core/</a></td><td>tessera-speculate-core</td><td>Draft length, guided verify and draft policy state shared by speculative decoders</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/speculate/draft">draft/</a></td><td>tessera-speculate-draft</td><td>Draft model runners for DFlash, MTP and DFly speculative decoders</td></tr>
<tr><td>&emsp;&emsp;<a href="engine/speculate/tree">tree/</a></td><td>tessera-speculate-tree</td><td>Best-first Markov speculative trees and exact lossless verification</td></tr>
<tr><td colspan="3"><a href="examples"><b>examples/</b></a></td></tr>
<tr><td colspan="3">&emsp;<a href="examples/recipes"><b>recipes/</b></a></td></tr>
<tr><td colspan="3">&emsp;&emsp;<a href="examples/recipes/glm53-moe"><b>glm53-moe/</b></a></td></tr>
<tr><td>&emsp;&emsp;&emsp;<a href="examples/recipes/glm53-moe/model">model/</a></td><td>tessera-glm53-moe-module</td><td>GLM-5.3's routed block as one CUDA kernel, as a recipe module</td></tr>
<tr><td colspan="3">&emsp;&emsp;<a href="examples/recipes/glm53-whole"><b>glm53-whole/</b></a></td></tr>
<tr><td>&emsp;&emsp;&emsp;<a href="examples/recipes/glm53-whole/model">model/</a></td><td>tessera-glm53-whole-module</td><td>GLM-5.3 embedding to logits as one persistent kernel, as a recipe module</td></tr>
<tr><td colspan="3">&emsp;&emsp;<a href="examples/recipes/qwen3-graph"><b>qwen3-graph/</b></a></td></tr>
<tr><td>&emsp;&emsp;&emsp;<a href="examples/recipes/qwen3-graph/model">model/</a></td><td>tessera-qwen3-graph</td><td>A Qwen3 step graph, built as a recipe module</td></tr>
<tr><td colspan="3">&emsp;&emsp;<a href="examples/recipes/resident-decoder"><b>resident-decoder/</b></a></td></tr>
<tr><td>&emsp;&emsp;&emsp;<a href="examples/recipes/resident-decoder/model">model/</a></td><td>tessera-resident-decoder-module</td><td>A small decoder as one persistent kernel, as a recipe module</td></tr>
<tr><td colspan="3">&emsp;&emsp;<a href="examples/recipes/tessera-small"><b>tessera-small/</b></a></td></tr>
<tr><td>&emsp;&emsp;&emsp;<a href="examples/recipes/tessera-small/model">model/</a></td><td>tessera-sprite-module</td><td>tessera-small's graph and tables, as a recipe module</td></tr>
<tr><td colspan="3"><a href="frontend"><b>frontend/</b></a></td></tr>
<tr><td colspan="3">&emsp;<a href="frontend/bundle"><b>bundle/</b></a></td></tr>
<tr><td>&emsp;&emsp;<a href="frontend/bundle/bundle">bundle/</a></td><td>tessera-bundle</td><td>A Hugging Face model directory as graph, weights and tokenizer</td></tr>
<tr><td>&emsp;&emsp;<a href="frontend/bundle/core">core/</a></td><td>tessera-bundle-core</td><td>Bundle, weights and registries that model families share</td></tr>
<tr><td>&emsp;&emsp;<a href="frontend/bundle/dense">dense/</a></td><td>tessera-bundle-dense</td><td>Dense decoder families, GGUF files and step taps</td></tr>
<tr><td>&emsp;&emsp;<a href="frontend/bundle/draft">draft/</a></td><td>tessera-bundle-draft</td><td>Draft models that speculate for a target model</td></tr>
<tr><td>&emsp;&emsp;<a href="frontend/bundle/moe">moe/</a></td><td>tessera-bundle-moe</td><td>Latent-attention and routed-expert families</td></tr>
<tr><td colspan="3">&emsp;<a href="frontend/chat"><b>chat/</b></a></td></tr>
<tr><td>&emsp;&emsp;<a href="frontend/chat/chat">chat/</a></td><td>tessera-chat</td><td>Chat templates and the replies a model writes back</td></tr>
<tr><td>&emsp;&emsp;<a href="frontend/chat/formats">formats/</a></td><td>tessera-chat-formats</td><td>Built-in reply formats for model families</td></tr>
<tr><td>&emsp;&emsp;<a href="frontend/chat/kimi">kimi/</a></td><td>tessera-chat-kimi</td><td>Kimi K3 chat renderer and reply format</td></tr>
<tr><td>&emsp;<a href="frontend/checkpoint">checkpoint/</a></td><td>tessera-checkpoint</td><td>Reads weights from safetensors files</td></tr>
<tr><td>&emsp;<a href="frontend/cli">cli/</a></td><td>tessera-cli</td><td>Installs the tesserax command from the tessera-command release it names</td></tr>
<tr><td>&emsp;<a href="frontend/comm">comm/</a></td><td>tessera-frontend-comm</td><td>Joins ranks over TCP or a shared file for the engine</td></tr>
<tr><td>&emsp;<a href="frontend/command">command/</a></td><td>tessera-command</td><td>The tesserax command: opens a recipe, then serves, fetches or runs tasks</td></tr>
<tr><td>&emsp;<a href="frontend/eval">eval/</a></td><td>tessera-eval</td><td>Measures a recipe's model: batch speed, and parity with a reference</td></tr>
<tr><td>&emsp;<a href="frontend/exlr8">exlr8/</a></td><td>tessera-exlr8</td><td>Reads exlr8 releases: trellis, block and fp8 matrices</td></tr>
<tr><td>&emsp;<a href="frontend/fitq">fitq/</a></td><td>tessera-fitq</td><td>Reads FITQ 1.0 containers: trellis, plain8 and row tables</td></tr>
<tr><td>&emsp;<a href="frontend/grammar">grammar/</a></td><td>tessera-grammar</td><td>Grammars that limit which tokens a decode step may pick</td></tr>
<tr><td>&emsp;<a href="frontend/http">http/</a></td><td>tessera-http</td><td>HTTP/1.1 server with keep-alive and SSE, and HTTPS client agents</td></tr>
<tr><td>&emsp;<a href="frontend/images">images/</a></td><td>tessera-images</td><td>Image generation: FLUX, Qwen-Image and sprite painters</td></tr>
<tr><td>&emsp;<a href="frontend/loopguard">loopguard/</a></td><td>tessera-loopguard</td><td>Loop guard: breaks verbatim loops inside the think block</td></tr>
<tr><td>&emsp;<a href="frontend/overlay">overlay/</a></td><td>tessera-overlay</td><td>Weight overlays for LoRA, spectral edits, deltas and replacements</td></tr>
<tr><td>&emsp;<a href="frontend/pagecache">pagecache/</a></td><td>tessera-pagecache</td><td>Reads and maps files, and evicts their pages from the OS cache</td></tr>
<tr><td>&emsp;<a href="frontend/realtime">realtime/</a></td><td>tessera-realtime</td><td>OpenAI Realtime WebSocket sessions for streaming transcription and speech</td></tr>
<tr><td>&emsp;<a href="frontend/recipe">recipe/</a></td><td>tessera-recipe</td><td>A model, weights, and plan and serve settings, from disk or git</td></tr>
<tr><td>&emsp;<a href="frontend/registry">registry/</a></td><td>tessera-frontend-registry</td><td>Link-time registry macros for frontend crates</td></tr>
<tr><td>&emsp;<a href="frontend/routes">routes/</a></td><td>tessera-routes</td><td>OpenAI and Anthropic shaped HTTP routes over a loaded model</td></tr>
<tr><td>&emsp;<a href="frontend/script">script/</a></td><td>tessera-script</td><td>Operator scripts called with plain data and float arrays</td></tr>
<tr><td>&emsp;<a href="frontend/serve">serve/</a></td><td>tessera-serve</td><td>Loads tasks over ranks, then serves them on HTTP</td></tr>
<tr><td>&emsp;<a href="frontend/settings">settings/</a></td><td>tessera-frontend-settings</td><td>Settings read once from the environment, passed down</td></tr>
<tr><td>&emsp;<a href="frontend/speech">speech/</a></td><td>tessera-speech</td><td>Drama-3 prompt formatting, voices, and speech HTTP routes</td></tr>
<tr><td>&emsp;<a href="frontend/task-derive">task-derive/</a></td><td>tessera-task-derive</td><td>#[derive(Task)] for tesserax task and command arguments</td></tr>
<tr><td>&emsp;<a href="frontend/tasks">tasks/</a></td><td>tessera-tasks</td><td>Text in, answers out: generation and tagging over a loaded model</td></tr>
<tr><td>&emsp;<a href="frontend/tern">tern/</a></td><td>tessera-tern</td><td>Tern views for the tesserax command</td></tr>
<tr><td>&emsp;<a href="frontend/tokenize">tokenize/</a></td><td>tessera-tokenize</td><td>Text to tokens: Hugging Face vocabularies and spaCy's rules</td></tr>
<tr><td>&emsp;<a href="frontend/video">video/</a></td><td>tessera-video</td><td>MiniMax-H3 video and sound from a prompt, and its HTTP route</td></tr>
<tr><td>&emsp;<a href="frontend/ws">ws/</a></td><td>tessera-ws</td><td>Sans-I/O RFC 6455 WebSocket framing, handshake, and TCP transport</td></tr>
<tr><td colspan="3"><a href="tools"><b>tools/</b></a></td></tr>
<tr><td>&emsp;<a href="tools/calibrate">calibrate/</a></td><td>tessera-calibrate</td><td>Times kernels on this machine and stores what they cost</td></tr>
<tr><td>&emsp;<a href="tools/hessians">hessians/</a></td><td>tessera-hessians</td><td>Layer-streaming BF16 Hessian calibration generator for exlr8</td></tr>
<tr><td>&emsp;<a href="tools/inspect">inspect/</a></td><td>tessera-inspect</td><td>Draws a model's graph, its lowering per rank, and tokens between ranks</td></tr>
<tr><td>&emsp;<a href="tools/load">load/</a></td><td>tessera-load</td><td>Drives concurrent requests against tessera-serve and reports throughput</td></tr>
<tr><td>&emsp;<a href="tools/parity">parity/</a></td><td>tessera-parity</td><td>Every model against its reference, the interpreter and the device</td></tr>
<tr><td>&emsp;<a href="tools/publish">publish/</a></td><td>tessera-publish</td><td>Merges the workspace crates into the crates that go to crates.io</td></tr>
<tr><td>&emsp;<a href="tools/ranks">ranks/</a></td><td>tessera-ranks</td><td>Runs one rank of a sharded Qwen3 forward pass, joined over TCP</td></tr>
<tr><td>&emsp;<a href="tools/references">references/</a></td><td>tessera-references</td><td>Fetches the reference files the parity tests read</td></tr>
<tr><td>&emsp;<a href="tools/weightmap">weightmap/</a></td><td>tessera-weightmap</td><td>Measures weight name rules over a header-only checkpoint corpus</td></tr>
</table>
