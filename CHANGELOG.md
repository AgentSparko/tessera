# Changelog

## [0.8.18](https://github.com/kindlingai/tessera/compare/v0.8.17...v0.8.18) (2026-12-21)


### Features

* **registry:** name a registered entry ([#4129](https://github.com/kindlingai/tessera/issues/4129)) ([511c185](https://github.com/kindlingai/tessera/commit/511c185175bd13310d35b1391aab0267007914cc))
* **tasks:** add lark subspan and forced JSON-body tool grammar compiler ([#4131](https://github.com/kindlingai/tessera/issues/4131)) ([c461a98](https://github.com/kindlingai/tessera/commit/c461a9863fa5636bfacf612526ce96a0b9f9a9cb))


### Bug Fixes

* **recipe:** define RENEW via cfg!(test) for merged-lint ([#4139](https://github.com/kindlingai/tessera/issues/4139)) ([9842956](https://github.com/kindlingai/tessera/commit/98429563a9ae18657a38aecf1683656d0dc01d87))
* **run-device:** reclaim held scratch buffers on replan OOM ([#4138](https://github.com/kindlingai/tessera/issues/4138)) ([2155a81](https://github.com/kindlingai/tessera/commit/2155a81dd8bbffad54f176e1a596a9cb238aeede))
* **speculate-draft:** fix shortlist Gumbel numerics and cached feeds ([#4144](https://github.com/kindlingai/tessera/issues/4144)) ([6e04d99](https://github.com/kindlingai/tessera/commit/6e04d9963106b2810abe0e5accec730dee0b72c4))
* **speculate-draft:** pass entry 1 to build_block_feeds in run_cached_batch_coupled ([#4140](https://github.com/kindlingai/tessera/issues/4140)) ([29b4fb2](https://github.com/kindlingai/tessera/commit/29b4fb22e2f18e3a76cb8776226a6b57dbcd3e31))
* **tasks,routes:** log embed OOMs, return 503 on OverBudget, and split batches on OOM ([#4123](https://github.com/kindlingai/tessera/issues/4123)) ([525c815](https://github.com/kindlingai/tessera/commit/525c81505ff0cb37fce16c89ce74e4eb7a9f8888))
* **tasks,serve:** skip max-bound warm on largest-input towers and honor embed length bounds ([#4134](https://github.com/kindlingai/tessera/issues/4134)) ([d04f780](https://github.com/kindlingai/tessera/commit/d04f780f37354af16558d07d33e13fa99230f0d8))


### Performance

* **cuda-attention:** add SM120 64-head INT4 MXFP8 MLA with fused WHT and multi-row on sm_121 ([#4125](https://github.com/kindlingai/tessera/issues/4125)) ([08b7cbb](https://github.com/kindlingai/tessera/commit/08b7cbb5ea75a99e7b77bb31aca1029be8ff5e4c))
* **cuda-delta:** vectorize prep 16B I/O, pre-swizzle scratch, and stream rec state/U on sm_121 ([#4133](https://github.com/kindlingai/tessera/issues/4133)) ([673a473](https://github.com/kindlingai/tessera/commit/673a473910e749d853433abefd792c5718c1c829))
* **cuda-head:** double-buffer wtiles, chunk NT=3/4, and dual-stage X in cuda_trellis_multi on sm_121 ([#4150](https://github.com/kindlingai/tessera/issues/4150)) ([1d56f16](https://github.com/kindlingai/tessera/commit/1d56f16d4bd7d3c6466ffb9036af7f0925b2baa9))
* **cuda-int8:** add CSE-shared W8A8 m16n8k32 int8 Tensor-Core path for cuda_int8_g ([#4143](https://github.com/kindlingai/tessera/issues/4143)) ([112ef00](https://github.com/kindlingai/tessera/commit/112ef00818abeac0e6042360801a77bb96c9ff15))
* **cuda-trellis-moe:** coalesced SMEM wtiles and unfused q7x prefill on sm_121 ([#4137](https://github.com/kindlingai/tessera/issues/4137)) ([d9de95b](https://github.com/kindlingai/tessera/commit/d9de95be9a7ba93942882cab072a58d456a261c9))
* **cuda-trellis-moe:** widen Q7X decode K-tile prefetch and parallelize FC1 loads on sm_121 ([#4148](https://github.com/kindlingai/tessera/issues/4148)) ([d063fd2](https://github.com/kindlingai/tessera/commit/d063fd2a61b918ef4068825d359b818b2ed28bc9))
* **cuda-trellis:** raise sm_120 multi/swiglu occupancy via peak-work-guarded splits ([#4142](https://github.com/kindlingai/tessera/issues/4142)) ([6025e7f](https://github.com/kindlingai/tessera/commit/6025e7f848efafd0a0dfd0bbc2672962646b1194))
* **lower:** keep f32 form on non-bf16 crossing stages ([#4147](https://github.com/kindlingai/tessera/issues/4147)) ([b4fa323](https://github.com/kindlingai/tessera/commit/b4fa323244bd6fe3a2aa15fdc715a9c63b06e82c))
* **moe,graph:** balance GridBal odd-rank sharding, CTA-scaled fc1_split_k, and fix sm_121 pf_cast_finish fence race ([#3323](https://github.com/kindlingai/tessera/issues/3323)) ([6774a1b](https://github.com/kindlingai/tessera/commit/6774a1bfaee6c37ca8e1064279a097c51b59e8cc))
* **speculate:** prevent BatchAdaptive slot starvation and multi-slot SpecLen timing pollution ([#4132](https://github.com/kindlingai/tessera/issues/4132)) ([d47a18a](https://github.com/kindlingai/tessera/commit/d47a18ab8db6711c0ea08bba4a02e111496eeb04))
* **steps,rules:** generalize side-lane MoE router detection via Kernel::side_route ([#4135](https://github.com/kindlingai/tessera/issues/4135)) ([34e187e](https://github.com/kindlingai/tessera/commit/34e187e3d88de33d917d31d32249158832085c48))

## [0.8.17](https://github.com/kindlingai/tessera/compare/v0.8.16...v0.8.17) (2026-12-21)


### Features

* **chat:** expose ToolGrammar metadata on ResponseParser ([#4109](https://github.com/kindlingai/tessera/issues/4109)) ([2ac39aa](https://github.com/kindlingai/tessera/commit/2ac39aa720215e8b97178e97b86a550c970ab1f5))
* **grammar:** add lark, special tokens, and subspan matching ([#4108](https://github.com/kindlingai/tessera/issues/4108)) ([9b2cb47](https://github.com/kindlingai/tessera/commit/9b2cb473ffad463ac0388dbfbe33423b6b17113d))
* **serve,cuda:** add --act-dtype flag with moe/dense overrides and q7x fp4/int8 kernels ([#4039](https://github.com/kindlingai/tessera/issues/4039)) ([01ac6aa](https://github.com/kindlingai/tessera/commit/01ac6aa77ec311ec939e1b1c33b13812163cb12c))
* **tasks,routes:** plumb ToolSpec strict flag and bypass metric ([#4113](https://github.com/kindlingai/tessera/issues/4113)) ([8f62113](https://github.com/kindlingai/tessera/commit/8f621133aeefdfd743a45847d5eb696a1ffda759))


### Bug Fixes

* **cuda-delta:** defer vector-decay tree-WY to fast_delta_rows by default ([#4062](https://github.com/kindlingai/tessera/issues/4062)) ([8e3268c](https://github.com/kindlingai/tessera/commit/8e3268c88f60c245f4542f75b6711f83ff14dde6))
* **cuda-relu2:** expect dmhq64p down_proj in ds41_mxfp4p_parity ([#4086](https://github.com/kindlingai/tessera/issues/4086)) ([4c2138e](https://github.com/kindlingai/tessera/commit/4c2138e29435275b9390f5005004e060383f6576))
* **cuda-relu2:** update ds41_mxfp4p_parity for dmhq64p default ([#4085](https://github.com/kindlingai/tessera/issues/4085)) ([c319c7b](https://github.com/kindlingai/tessera/commit/c319c7bf0533208a3a2757c1d0031a8b671d8fa8))
* **cuda:** eliminate local memory spills in norm_rope_cuda and dtr_pre_m1f ([#4063](https://github.com/kindlingai/tessera/issues/4063)) ([4140aa5](https://github.com/kindlingai/tessera/commit/4140aa571acdb23e877a4df6158d52bc82d81c68))
* **draft:** resolve repo-root target_vocab override in header-only snapshots ([#4059](https://github.com/kindlingai/tessera/issues/4059)) ([f56a58e](https://github.com/kindlingai/tessera/commit/f56a58edda7f59bc310c2003712ae2dde4c065c4))
* **hooks:** allow u32 rows in copy_pad_rows ([#4098](https://github.com/kindlingai/tessera/issues/4098)) ([062f769](https://github.com/kindlingai/tessera/commit/062f769419ab36a1e74d9e8268846b55cdc5714a))


### Performance

* **cuda-attention:** add opt-in query tiling for 4- and 8-head indexers ([#3824](https://github.com/kindlingai/tessera/issues/3824)) ([4c16ada](https://github.com/kindlingai/tessera/commit/4c16ada2a3f01bfef2368bafdf136b2ff604d3f3))
* **cuda-attention:** fast cp.async KV staging and no-rel specialization in sunk_cuda ([#3866](https://github.com/kindlingai/tessera/issues/3866)) ([bf0fb85](https://github.com/kindlingai/tessera/commit/bf0fb85fd6fe2369cd5906dc0a442eed909ca661))
* **cuda-attention:** unlock 32-head INT4 MXFP8 MLA for non-32-multiple heads on sm_121 ([#4083](https://github.com/kindlingai/tessera/issues/4083)) ([501c530](https://github.com/kindlingai/tessera/commit/501c53068088dca96f9198751751021ce4042ab3))
* **cuda-delta:** movmatrix 1-pass rec, prep V-prefetch/swizzle, and sm_121 scalar_wy ([#4084](https://github.com/kindlingai/tessera/issues/4084)) ([b3e31d6](https://github.com/kindlingai/tessera/commit/b3e31d6d3b47f9c353d0f8b2f57c338ceadb7a38))
* **cuda-delta:** split Householder WY prefill into L2-slim scan/prep/rec pipeline ([#4073](https://github.com/kindlingai/tessera/issues/4073)) ([9e318e5](https://github.com/kindlingai/tessera/commit/9e318e55375f004f92ee835a130cd80b073c92fb))
* **cuda-delta:** swizzle WY SMEM and balance 4-warp prep ([#4070](https://github.com/kindlingai/tessera/issues/4070)) ([f3001c8](https://github.com/kindlingai/tessera/commit/f3001c823b90cb05c5744dd7c87243d56772e42d))
* **cuda-dflash:** fuse kimi_attn_res across GatherRows on last branch ([#4064](https://github.com/kindlingai/tessera/issues/4064)) ([6e97692](https://github.com/kindlingai/tessera/commit/6e9769213860f8a9a7c6a0cbf582e675535f5403))
* **cuda-dflash:** overlap X quantization, float4 split-K reduce, one-half splits, and K256 path in mxfp8_verify on sm_121 ([#4114](https://github.com/kindlingai/tessera/issues/4114)) ([250cbb1](https://github.com/kindlingai/tessera/commit/250cbb18b2b6bcc7ecda50045ab6e013b17fd711))
* **cuda-head:** add 64-col wide fp8_g128_mma for M&lt;=16 on sm_120 ([#4102](https://github.com/kindlingai/tessera/issues/4102)) ([2bfe409](https://github.com/kindlingai/tessera/commit/2bfe4092e02c21394daecd3e03cab92613be3313))
* **cuda-head:** add BF16 tensor-core INT4 screening for 8-32 row batches ([#3887](https://github.com/kindlingai/tessera/issues/3887)) ([78f864c](https://github.com/kindlingai/tessera/commit/78f864c5b2e7d2d855c39450fbd5b3b4ec322fce))
* **cuda-head:** clamp cuda_trellis_multi sm_121 default max_rows to 24 ([#4082](https://github.com/kindlingai/tessera/issues/4082)) ([2d7ee93](https://github.com/kindlingai/tessera/commit/2d7ee9377ba916d133f17e61dded6474c2cb5bf4))
* **cuda-head:** extend cuda_trellis_multi to 40 rows with NT=3/4/5 on sm_121 ([#4075](https://github.com/kindlingai/tessera/issues/4075)) ([b2ec4a6](https://github.com/kindlingai/tessera/commit/b2ec4a663b15ade7ee8d6e8eeadc726cd337d6aa))
* **cuda-head:** peel monotone logit scaling and softcap in screened head ([#3789](https://github.com/kindlingai/tessera/issues/3789)) ([006d5af](https://github.com/kindlingai/tessera/commit/006d5af11e6cfd1af7d0ef66c5d2e2ed8a51b715))
* **cuda-int8:** add H_q-resident planar down_proj (dmhq64p) and tune low-rpe gn ([#4074](https://github.com/kindlingai/tessera/issues/4074)) ([be4a0f3](https://github.com/kindlingai/tessera/commit/be4a0f384669becb123ab009b2d00ec585fad285))
* **cuda-int8:** add sm48 tile and wave-aware sm64 half-stage sx on sm_121 ([#4048](https://github.com/kindlingai/tessera/issues/4048)) ([fd4c83a](https://github.com/kindlingai/tessera/commit/fd4c83a46c2d00f78ae4795dc633b2c82a2fb62e))
* **cuda-int8:** stream mv loads, narrow-N 2-warp sm16, and swizzle=4 on sm_121 ([#4097](https://github.com/kindlingai/tessera/issues/4097)) ([a3ddd16](https://github.com/kindlingai/tessera/commit/a3ddd161cbbb86f1449f8ea84894d2c6d9d5b57f))
* **cuda-kernels:** enable native bf16 input in CUDA fast_top_k ([#4090](https://github.com/kindlingai/tessera/issues/4090)) ([fff71e5](https://github.com/kindlingai/tessera/commit/fff71e5936bc195cfb732453890cc40214f48777))
* **cuda-kernels:** fuse NoAux group_mask MoE router cleanly with exact tie-break and BF16 narrowing ([#3387](https://github.com/kindlingai/tessera/issues/3387)) ([3136c9f](https://github.com/kindlingai/tessera/commit/3136c9f63df3f2852f2bd3bdb071b2bef56cf8e4))
* **cuda-linear:** planar-SoA MXINT8 dense GEMV with warp-max cancellation guard ([#3337](https://github.com/kindlingai/tessera/issues/3337)) ([8114ccb](https://github.com/kindlingai/tessera/commit/8114ccb3a2281d5901744c7a5e00f9bb8ff5a439))
* **cuda-relu2:** add BN=128 direct-reduce planar ds41_pmx4_dgrp kernel ([#4067](https://github.com/kindlingai/tessera/issues/4067)) ([bc872f6](https://github.com/kindlingai/tessera/commit/bc872f6d9c3a5a8825d8eb61e8ec96db9a5aaebf))
* **cuda-rocm-attention:** enable CUDA dense_tile and fast_math in conv_fused ([#4076](https://github.com/kindlingai/tessera/issues/4076)) ([87dc162](https://github.com/kindlingai/tessera/commit/87dc16236108864d409c542ccf5901035714ec71))
* **cuda-rocm-bf16:** add BF16 TC kda_decay tiles and fast_exp on sm_121 ([#4072](https://github.com/kindlingai/tessera/issues/4072)) ([15610a4](https://github.com/kindlingai/tessera/commit/15610a45311459e548a4fa2a1acacc84a1351814))
* **cuda-rocm-qsa:** eliminate delta_dec spill and add fast_exp/L2 stream on sm_121 ([#4066](https://github.com/kindlingai/tessera/issues/4066)) ([4638ad5](https://github.com/kindlingai/tessera/commit/4638ad5f8bef3c73ed9979312e3e9843f16b4dd2))
* **cuda-rocm-qsa:** specialize all-BF16 and pipelined LDS.128 in delta_dec on sm_121 ([#4104](https://github.com/kindlingai/tessera/issues/4104)) ([29af109](https://github.com/kindlingai/tessera/commit/29af109cbbfb2736ff1d3bd73f302ec2604964fa))
* **cuda-rocm-trellis:** raise MXFP8 mul1 NT4/8 occupancy to c3, add w_keep_l2, and swizzle=4 on sm_121 ([#4099](https://github.com/kindlingai/tessera/issues/4099)) ([5e860d0](https://github.com/kindlingai/tessera/commit/5e860d0d0c73bc11a6985dd19b95bfeaef6cb115))
* **cuda-trellis-moe:** coalesce q7x decode loads and fuse gate+up on sm_121 ([#4078](https://github.com/kindlingai/tessera/issues/4078)) ([d582a3c](https://github.com/kindlingai/tessera/commit/d582a3c70a8b1599a66d3e42678ce0491f7eb826))
* **cuda-trellis-moe:** extend fused gate+up decode (dec_fc1_gu) to mul1/pmul1x/pmcgx books ([#4089](https://github.com/kindlingai/tessera/issues/4089)) ([3b9b3fc](https://github.com/kindlingai/tessera/commit/3b9b3fc411e84838a1eaa88b08edf6fe68df4902))
* **cuda-trellis-moe:** parallel 8-warp q7x decode loads, 4-CTA fused gate+up, and sm_121 split-K cap ([#4087](https://github.com/kindlingai/tessera/issues/4087)) ([024560b](https://github.com/kindlingai/tessera/commit/024560b359995de419a52eb045c308385ef6620f))
* **cuda-trellis:** direct-load W=2048 MX8 prefill and 4-block K4 T2 on Blackwell ([#3836](https://github.com/kindlingai/tessera/issues/3836)) ([f0135c9](https://github.com/kindlingai/tessera/commit/f0135c93cf2431f50700e3b1092090bbaf301d09))
* **cuda-trellis:** use L2-streamed direct mul1 MXFP8 K-loop in dense prefill ([#4054](https://github.com/kindlingai/tessera/issues/4054)) ([2a537ae](https://github.com/kindlingai/tessera/commit/2a537ae5acdbc982b99956b1f70d2cde9285ef15))
* **device-linear:** 8-warp staged-X int4_g32 r8 and BF16-MMA r16 decode kernels ([#4038](https://github.com/kindlingai/tessera/issues/4038)) ([6d7ee95](https://github.com/kindlingai/tessera/commit/6d7ee956897f66b378725816b530d0a111f9a2d1))
* **device-linear:** add coalesced s512 odd-chunk and SMEM epilogue for r64_mx8 on sm_121 ([#4081](https://github.com/kindlingai/tessera/issues/4081)) ([1ffcd35](https://github.com/kindlingai/tessera/commit/1ffcd3598aa47afa2617ea36c9c1a3c32a37a86e))
* **device-linear:** extend bf16 split-K to 48 rows and narrow bf64 splits on sm_121 ([#4111](https://github.com/kindlingai/tessera/issues/4111)) ([e89b9d6](https://github.com/kindlingai/tessera/commit/e89b9d637f4a8747030c2501aab7fb9135b5fa65))
* **device-linear:** extend fast_mm_bf16 split-K to 32 rows on sm_121 ([#4053](https://github.com/kindlingai/tessera/issues/4053)) ([fc76985](https://github.com/kindlingai/tessera/commit/fc769857720e04c64eb6dfb3022728c126d2ddac))
* **device:** use exact e2m1x4 MMA and PIPE_W overlap in blk_mma_mx8_q7x ([#4028](https://github.com/kindlingai/tessera/issues/4028)) ([3d68167](https://github.com/kindlingai/tessera/commit/3d68167d70fe8ce6f1f0a0d2818edfa575a27d3d))
* **dflash:** fuse shortlist w2 gather + device Gumbel-Max and fix C=4 adaptive ([#3364](https://github.com/kindlingai/tessera/issues/3364)) ([61e9e67](https://github.com/kindlingai/tessera/commit/61e9e67bb695148d429afbaa0e1db03b01cde9fc))
* **exlr8,cuda-moe:** store compact b128_f16/f16 routed expert scales ([#3359](https://github.com/kindlingai/tessera/issues/3359)) ([bb2ccfe](https://github.com/kindlingai/tessera/commit/bb2ccfe8164fd4eae9cfabfef721186c77e527fe))
* **head,comm,engine:** compact 8B argmax AR, TP4 dual-head unblocking & graph replay fixes ([#3330](https://github.com/kindlingai/tessera/issues/3330)) ([515a225](https://github.com/kindlingai/tessera/commit/515a22515a3b5d12d0460d1f4542ca646c59dd94))
* **rope:** fold Stage::Scale into Q RMSNorm kernels ([#4061](https://github.com/kindlingai/tessera/issues/4061)) ([de3cb47](https://github.com/kindlingai/tessera/commit/de3cb476c5fdd7057b56cf4421c0ea39a14f70e2))
* **rules:** unlock CUDA rows==1 BF16 SwiGLU and wide non-256 k dispatch ([#4077](https://github.com/kindlingai/tessera/issues/4077)) ([34097eb](https://github.com/kindlingai/tessera/commit/34097eb24d904d1f552065d89f40d533dad73f3a))
* **run,run-device:** forward write, read, read_many, and kv_bulk on Rank ([#4031](https://github.com/kindlingai/tessera/issues/4031)) ([bf4b5ca](https://github.com/kindlingai/tessera/commit/bf4b5ca1445c1eeba3da168f7f24c3facfd31817))
* **speculate:** overlap multi-slot DFlash ctx_pre and support BF16 taps ([#3358](https://github.com/kindlingai/tessera/issues/3358)) ([81ce342](https://github.com/kindlingai/tessera/commit/81ce342a0ced5c79ff5a78fd2986e37835fcd5af))

## [0.8.16](https://github.com/kindlingai/tessera/compare/v0.8.15...v0.8.16) (2026-12-21)


### Features

* **routes:** advertise transcribe capability on streaming ASR and live model cards ([#4024](https://github.com/kindlingai/tessera/issues/4024)) ([b9bc10e](https://github.com/kindlingai/tessera/commit/b9bc10e5a44b99cf2ee97ac62cbadd33a30c2b80))
* **tree-kda,cuda-delta:** rebase KDA lazy commit and ordered vector-decay tree-WY onto main ([#3385](https://github.com/kindlingai/tessera/issues/3385)) ([9606a79](https://github.com/kindlingai/tessera/commit/9606a79edca5522d9e88cc47cb8f2f626e226abb))


### Bug Fixes

* **cuda-linear:** pin the HyperConn rule in check_hc_bf16_rows ([#4019](https://github.com/kindlingai/tessera/issues/4019)) ([333a5ae](https://github.com/kindlingai/tessera/commit/333a5ae8eab77986692c485567a5920bc7e9d7fc))
* **cuda:** fix mxint8 decode in shared_mlp, unlock down_add M&lt;=8, fix load_key/smem, add K%32 tail ([#3360](https://github.com/kindlingai/tessera/issues/3360)) ([8b7fa49](https://github.com/kindlingai/tessera/commit/8b7fa49e73543574fbcb133253c8bf684a60cb4d))
* **parity:** favor the glm53 rule and check its exact path ([#4022](https://github.com/kindlingai/tessera/issues/4022)) ([92109be](https://github.com/kindlingai/tessera/commit/92109be186a83a2d52956f51b87de7ae6494a0b2))


### Performance

* **cuda-attention,topk,stacked:** lossless DSA streaming/dynamic bounds and MLA 32h/int4/gate ([#3362](https://github.com/kindlingai/tessera/issues/3362)) ([4c3127c](https://github.com/kindlingai/tessera/commit/4c3127c9d8e5fae2ee0b06b67ecd3c4353151b38))
* **cuda-ds41:** fuse DeepSeek-V4.1 Engram gating and injection ([#4027](https://github.com/kindlingai/tessera/issues/4027)) ([272950f](https://github.com/kindlingai/tessera/commit/272950fdf2718837ba722af3c0872223e85f80a8))
* **cuda-trellis:** optimize sm_120+ dense k4 pmcgx decode and MX8 prefill ([#4026](https://github.com/kindlingai/tessera/issues/4026)) ([1840000](https://github.com/kindlingai/tessera/commit/1840000574709b7977bef43a065e39fcdbb8d457))
* **metal-trellis:** enable CSE sharing and applegpu_g17d decode split-K goal ([#4017](https://github.com/kindlingai/tessera/issues/4017)) ([f74ad24](https://github.com/kindlingai/tessera/commit/f74ad2408d7eacd95dcd2e7a8158acd6e982cb99))

## [0.8.15](https://github.com/kindlingai/tessera/compare/v0.8.14...v0.8.15) (2026-12-21)


### Features

* **automod:** add zero-dependency dir! proc-macro crate ([#3952](https://github.com/kindlingai/tessera/issues/3952)) ([171c928](https://github.com/kindlingai/tessera/commit/171c92822bbdf839507e25b109ef856c84a0d9d5))
* **cuda-dflash:** add mxfp8p planar weight and k%256 tail support to mxfp8_verify ([#3958](https://github.com/kindlingai/tessera/issues/3958)) ([7f55fca](https://github.com/kindlingai/tessera/commit/7f55fca38edbf4827addc2646baeebad796f707b))
* **recall:** add Rank-1 boundary continuity lift, slot 7-8 MMR floor, and Unicode cleanup ([#3994](https://github.com/kindlingai/tessera/issues/3994)) ([a5e7eb3](https://github.com/kindlingai/tessera/commit/a5e7eb383b16c2d182a3a3fa653aae20927efcc1))
* **recipe:** honor TESSERA_MEMORY byte budget in v2 machine room_bytes ([#3983](https://github.com/kindlingai/tessera/issues/3983)) ([cda6e49](https://github.com/kindlingai/tessera/commit/cda6e493389c24e21fe9ebe1a2040e2c7487409b))
* **run,serve:** human-readable GPU budget diagnostics and active serve limits ([#3946](https://github.com/kindlingai/tessera/issues/3946)) ([7464680](https://github.com/kindlingai/tessera/commit/74646809cdab4a4dbbc12358df1524ae6b2fc7f7))
* **speculate:** exact sampled speculative decoding behind spec:exact_sampled ([#3944](https://github.com/kindlingai/tessera/issues/3944)) ([735a343](https://github.com/kindlingai/tessera/commit/735a3432f06a5bb85bde384ced172f830daf147b))


### Bug Fixes

* **cuda-linear:** decode mxint8 weights and report non-Blackwell SMEM in mxfp8_k32 ([#3964](https://github.com/kindlingai/tessera/issues/3964)) ([c2a36af](https://github.com/kindlingai/tessera/commit/c2a36afcec4161acf4cf2fb70e2bb8d0b38605ac))
* **cuda-relu2:** dispatch and size mul1-f16 k2 kernels ([#3966](https://github.com/kindlingai/tessera/issues/3966)) ([0ad4d0d](https://github.com/kindlingai/tessera/commit/0ad4d0de2ad7c826621ae0f334ecb3aed967e075))
* **cuda-relu2:** support tile 96 prefill in shared_relu2 ([#3968](https://github.com/kindlingai/tessera/issues/3968)) ([65688aa](https://github.com/kindlingai/tessera/commit/65688aaf839e13cc1a905ac0b242f56e8fabcfcf))
* **cuda:** stop softcap relu2 decode defer and clear sm_120 kernel spills ([#3997](https://github.com/kindlingai/tessera/issues/3997)) ([38e5dca](https://github.com/kindlingai/tessera/commit/38e5dca835f0f07c280321c703d8891d31f9a9e7))
* **device-grid:** remove wall-clock caps from sums_stop_bounded result waits ([#3956](https://github.com/kindlingai/tessera/issues/3956)) ([be46c60](https://github.com/kindlingai/tessera/commit/be46c60099ce5de4508dad4794e5b974c81650ab))
* **engine,run:** make prompt budget admission pager-aware ([#3969](https://github.com/kindlingai/tessera/issues/3969)) ([70fe85d](https://github.com/kindlingai/tessera/commit/70fe85dd246000b41a3e0b68228f90e9bb832421))
* **fitq:** enforce share alignment for FITQ rotation blocks ([#3974](https://github.com/kindlingai/tessera/issues/3974)) ([7a5f1cc](https://github.com/kindlingai/tessera/commit/7a5f1ccf938c062952627854ab25ec5608bd718f))
* **intel-linear:** expose MAP_ANONYMOUS to the macOS CPU-check driver ([#3960](https://github.com/kindlingai/tessera/issues/3960)) ([c41e80a](https://github.com/kindlingai/tessera/commit/c41e80aaea72f0a9dc9d3260499b37ab03884161))
* **intel-linear:** switch CPU-check host fibers with setjmp so mm_smallk_routing stays under the timeout ([#3967](https://github.com/kindlingai/tessera/issues/3967)) ([affd721](https://github.com/kindlingai/tessera/commit/affd7219addabc777d16b37262ffd1b270d069fe))
* **offer:** forward input_scale through Offer wrappers and recipe builders ([#3990](https://github.com/kindlingai/tessera/issues/3990)) ([e985d05](https://github.com/kindlingai/tessera/commit/e985d05613655c1c738a4caed32048dbb50de48d))
* **recipe,command:** restore offline cache, drop v1 index, and fix v2 CLI diagnostics ([#4005](https://github.com/kindlingai/tessera/issues/4005)) ([ddea3e5](https://github.com/kindlingai/tessera/commit/ddea3e50e837a406065646054d10b70f9df7a0b0))
* **recipe:** harden v2 rust bridge, cache VM and kindling fetches, and fix CLI synthesis ([#3993](https://github.com/kindlingai/tessera/issues/3993)) ([0d6401d](https://github.com/kindlingai/tessera/commit/0d6401d5ec4d0749e4cf818ea72de18e065d4d40))
* **recipe:** lock the module build dir across build and read ([#3986](https://github.com/kindlingai/tessera/issues/3986)) ([67159ef](https://github.com/kindlingai/tessera/commit/67159ef1145b6267fb5b0d615eebe081a174753e))
* **recipe:** reserve runtime headroom and fix v2 resolver math ([#3991](https://github.com/kindlingai/tessera/issues/3991)) ([bf6941a](https://github.com/kindlingai/tessera/commit/bf6941aa3eee99cfc18ca1c015fa8fe12cdc118a))
* **run-device:** fix pager maintain order, zero-pool unblock, and lending coherence ([#4002](https://github.com/kindlingai/tessera/issues/4002)) ([1590bc5](https://github.com/kindlingai/tessera/commit/1590bc5977d1af7675396fdaa2a3feabc671e0ca))
* **run:** share live memory budget across runners and auto-warm models ([#3988](https://github.com/kindlingai/tessera/issues/3988)) ([443383d](https://github.com/kindlingai/tessera/commit/443383d31834bb5ef91d443883d1e791d9f4d683))
* **serve:** fail startup load closed on mandatory warm OverBudget ([#3987](https://github.com/kindlingai/tessera/issues/3987)) ([0267891](https://github.com/kindlingai/tessera/commit/026789133d74eca488e20bf711766d1ecfca4811))


### Performance

* **cuda-attention:** add 1-pass 16-head gqa512_dec16 decode/verify kernel ([#3979](https://github.com/kindlingai/tessera/issues/3979)) ([cd6e3d5](https://github.com/kindlingai/tessera/commit/cd6e3d56b7cd2f12d313c386f3dd30ef647e5bad))
* **cuda-conv:** load only final three history rows in multi-row commit ([#3942](https://github.com/kindlingai/tessera/issues/3942)) ([37f6aa9](https://github.com/kindlingai/tessera/commit/37f6aa9c9088382bb1dd31149b7312270fde1c23))
* **cuda-delta:** add 64-thread N16 narrow-tile specialization for DK=128 ([#4008](https://github.com/kindlingai/tessera/issues/4008)) ([7588a2a](https://github.com/kindlingai/tessera/commit/7588a2a0b028a077daa93593a4059f8c6005a6a2))
* **cuda-ds41,bundle-core:** add planar mxfp8p support to stacked_mx8 and repack ([#3963](https://github.com/kindlingai/tessera/issues/3963)) ([c1db181](https://github.com/kindlingai/tessera/commit/c1db181527399c572030a138472b0e4b1da0fabf))
* **cuda-ds41:** add 16-warp BK=64 hg64=2 DualAttend kernel ([#3998](https://github.com/kindlingai/tessera/issues/3998)) ([d8c99e9](https://github.com/kindlingai/tessera/commit/d8c99e9cd4659bcccc0862671e16b54b0849437e))
* **cuda-ds41:** fuse 4-accumulator dsi_nvf4_dot16 in NVFP4 index scorer ([#3984](https://github.com/kindlingai/tessera/issues/3984)) ([a5f8e93](https://github.com/kindlingai/tessera/commit/a5f8e93ed985cf87b5812dec4b9edc41ed12bebd))
* **cuda-ds41:** hand off planar MXFP8 from DualAttend to stacked tc128 ([#4001](https://github.com/kindlingai/tessera/issues/4001)) ([5600f00](https://github.com/kindlingai/tessera/commit/5600f00834ee56cd3db7de6d221f252c0eee09d2))
* **cuda-ds41:** optimize NVFP4 index scorer and warp-striped radix select ([#3972](https://github.com/kindlingai/tessera/issues/3972)) ([ee88247](https://github.com/kindlingai/tessera/commit/ee8824706fd9d8270f30100e6ec72af399dab393))
* **cuda-ds41:** vectorize da_merge with 128t float4 and hg64_split_wave ([#3978](https://github.com/kindlingai/tessera/issues/3978)) ([3a9fc7c](https://github.com/kindlingai/tessera/commit/3a9fc7cca74927125f568aaf7a7f46377ae1f13d))
* **cuda-head:** add fused Blackwell MXFP8 TC kernel for ec_mxfp8 ([#3992](https://github.com/kindlingai/tessera/issues/3992)) ([e6ecd90](https://github.com/kindlingai/tessera/commit/e6ecd90eff94cf2575a7f35ccc5b529e70afa5fd))
* **cuda-int8:** add BM=128/64 BK=64 dmr128/256 with parallel conditional sort_prefix ([#3999](https://github.com/kindlingai/tessera/issues/3999)) ([9abef56](https://github.com/kindlingai/tessera/commit/9abef5682d7109b150bcb331ce35faa8330d5853))
* **cuda-int8:** optimize planar guq with PRMT/bid_b/uint4 epi and adaptive BM=64 ([#4011](https://github.com/kindlingai/tessera/issues/4011)) ([e9571f9](https://github.com/kindlingai/tessera/commit/e9571f9806bcd7f9210fb98f3ea22e7732fd9dcd))
* **cuda-linear,bundle-core:** swizzled mxfp8p prefill, k%256 planar tail, and dual repack ([#3961](https://github.com/kindlingai/tessera/issues/3961)) ([4a6d3fa](https://github.com/kindlingai/tessera/commit/4a6d3fa6fe816d53807b8c92279962f09cdbb0cf))
* **cuda-linear,cuda-ds41:** batch cp.async scale loads in planar mxfp8p prefill ([#3965](https://github.com/kindlingai/tessera/issues/3965)) ([3a2739b](https://github.com/kindlingai/tessera/commit/3a2739b1075e35aa62dfccd9239ec47c6e3079c3))
* **cuda-linear:** fuse SwiGLU MXFP8 prep, K%64 128x128 path, and M&gt;=32 planar verify ([#3970](https://github.com/kindlingai/tessera/issues/3970)) ([944b8ea](https://github.com/kindlingai/tessera/commit/944b8ea4e359f1b7c8001f6c05baede949652fa2))
* **cuda-mhc:** add opt-in rows16=2 256-thread BK=128 path for mhc_post_rms_pre ([#3971](https://github.com/kindlingai/tessera/issues/3971)) ([2dd6e60](https://github.com/kindlingai/tessera/commit/2dd6e604fc2d55e70a9b86449eab8ce528e1acfb))
* **cuda-relu2:** disable default pmx4 down_mix TC path on sm_121 ([#3989](https://github.com/kindlingai/tessera/issues/3989)) ([2252f84](https://github.com/kindlingai/tessera/commit/2252f844b7645616e81b14db1d035fd31def8214))
* **cuda-relu2:** stage activations in shared memory for picked MXFP4 K=768 grp4 ([#4007](https://github.com/kindlingai/tessera/issues/4007)) ([707834a](https://github.com/kindlingai/tessera/commit/707834a473874d97473c132e5d6f6389297d9526))
* **cuda:** support zero-offset axis-0 prefix-sliced weights in fast_mm/fast_gemv ([#4009](https://github.com/kindlingai/tessera/issues/4009)) ([03fa0b0](https://github.com/kindlingai/tessera/commit/03fa0b0965ce35f617ab1e8b18948d15096497f3))
* **cuda:** vectorize planar mxfp8p decode and gemv for sm_120 ([#3996](https://github.com/kindlingai/tessera/issues/3996)) ([2b6b6ba](https://github.com/kindlingai/tessera/commit/2b6b6ba215cfebfee7b2da70b2e1614c4b84edaa))
* **device-grid:** fuse unit-offset norm1 RMSNorms with AR/RS ([#3995](https://github.com/kindlingai/tessera/issues/3995)) ([139bc54](https://github.com/kindlingai/tessera/commit/139bc544b3e53342cb62a3e7d0403147d387bd19))
* **device-linear:** add mxfp8p planar weight support with 16B scale batching to mx8 ([#3959](https://github.com/kindlingai/tessera/issues/3959)) ([35620aa](https://github.com/kindlingai/tessera/commit/35620aa527c5dd65da3641aab14698dd4e37f414))
* **device-linear:** add planar mxfp8p support for mx8 r64 k%256 kernels ([#3980](https://github.com/kindlingai/tessera/issues/3980)) ([ed47fa5](https://github.com/kindlingai/tessera/commit/ed47fa5cf8f49c31a77a220a2467d66b4d919028))
* **engine:** reuse yoco_tail_split in non-speculative schedule ([#3957](https://github.com/kindlingai/tessera/issues/3957)) ([3c4d06d](https://github.com/kindlingai/tessera/commit/3c4d06d7cf4a6d3e2e27cc2ce38a3bf27caa2090))
* **graph:** allow disjoint sub-regions in coalesce_moe_sums and harden guards ([#3981](https://github.com/kindlingai/tessera/issues/3981)) ([2eff425](https://github.com/kindlingai/tessera/commit/2eff42578e203918c8a3c3cebd759bdccdf7b8a4))
* **intel-linear:** route shallow-K wide-N bf16 matmul to Tile::R16 XMX on 0xe223 ([#3947](https://github.com/kindlingai/tessera/issues/3947)) ([10cc0a0](https://github.com/kindlingai/tessera/commit/10cc0a0aa0292d5b87539123c997b63abda80d55))
* **lower:** optimize tessera-lower in dev and test builds ([#4000](https://github.com/kindlingai/tessera/issues/4000)) ([4bca240](https://github.com/kindlingai/tessera/commit/4bca240419d2988ecd8751b39209c60eae1baac3))
* **metal-delta:** stage query in SMEM and vectorize M5 small-row Householder decode ([#3975](https://github.com/kindlingai/tessera/issues/3975)) ([9980ebc](https://github.com/kindlingai/tessera/commit/9980ebcd0e439f791e8f204e5eb52bae17c6f03d))
* **metal-trellis:** fixed-K2 tensor-op entries, K2=12 odd-lane decode, 32-row epilogue ([#3976](https://github.com/kindlingai/tessera/issues/3976)) ([bbb7cd2](https://github.com/kindlingai/tessera/commit/bbb7cd26f2c498cf89829c5cdf3cbb0c9e254ef1))
* **metal-wide-residual:** fuse write and dual read RMSNorm into mwr_wr_norm2 ([#3977](https://github.com/kindlingai/tessera/issues/3977)) ([a9c2023](https://github.com/kindlingai/tessera/commit/a9c2023651e643c85ca43f4f0e25718134a6446a))
* **metal:** optimize block_metal mxfp8 decode on M5 Ultra and add native mxint8 ([#3973](https://github.com/kindlingai/tessera/issues/3973)) ([7bb7684](https://github.com/kindlingai/tessera/commit/7bb76841c84b70d6689eedd9c47f1cbc31d5a7b2))
* **models:** share kda::gates for glm53f KDA composites ([#4006](https://github.com/kindlingai/tessera/issues/4006)) ([5664a3f](https://github.com/kindlingai/tessera/commit/5664a3f27201c2593c382f1f2a8b67bca62e2eb6))
* **recall:** fast ASCII tokenizer, flat BM25 accumulator, and inline clause splitting ([#3945](https://github.com/kindlingai/tessera/issues/3945)) ([ef026f0](https://github.com/kindlingai/tessera/commit/ef026f07b0a111aedb786022c7461c880348afd9))

## [0.8.14](https://github.com/kindlingai/tessera/compare/v0.8.13...v0.8.14) (2026-12-20)


### Features

* **dflash:** support mixed sliding/full layers, no_rope_layers, and params.json targets ([#3923](https://github.com/kindlingai/tessera/issues/3923)) ([22ad440](https://github.com/kindlingai/tessera/commit/22ad440c8675c02f4328571caa76ff49560df83a))
* **metal:** add zero-spill tree-verify delta, conv, and indexer kernels ([#3929](https://github.com/kindlingai/tessera/issues/3929)) ([b9c4cb4](https://github.com/kindlingai/tessera/commit/b9c4cb4f1d61827650e14390f1b0c0dadb08325d))
* **mistral5:** add multi-Householder GDP tree-verify and compact_kv ([#3926](https://github.com/kindlingai/tessera/issues/3926)) ([e1fd8a6](https://github.com/kindlingai/tessera/commit/e1fd8a6e121b91822ee375216fe1289e3a5a969e))
* **recall:** add Unicode/CJK/camelCase tokenization, incremental MMR, and multi-tag tools ([#3930](https://github.com/kindlingai/tessera/issues/3930)) ([ff445b3](https://github.com/kindlingai/tessera/commit/ff445b3c14408d2992c073bf20e76aa6b0bd5a45))
* **tree-attn:** add native Metal GQA tree attention and KV compaction kernels ([#3928](https://github.com/kindlingai/tessera/issues/3928)) ([b4e34c6](https://github.com/kindlingai/tessera/commit/b4e34c6a0e8429162fef5f81056def01b49cf749))


### Bug Fixes

* **device:** unshadow mma::store_y in trellis namespace ([#3927](https://github.com/kindlingai/tessera/issues/3927)) ([90c0652](https://github.com/kindlingai/tessera/commit/90c0652fd42b43fd553dce05c38d3a09fe55a31c))


### Performance

* **cuda-delta:** remove 32-row cap on cuda_delta_dec_fast and tune sm_121 ([#3941](https://github.com/kindlingai/tessera/issues/3941)) ([9705126](https://github.com/kindlingai/tessera/commit/970512655e050551fc70a17d4a6b77151c87f839))
* **cuda-dflash:** allow subnormal res_norm/res_proj weights in kar_w_ok ([#3938](https://github.com/kindlingai/tessera/issues/3938)) ([33405f7](https://github.com/kindlingai/tessera/commit/33405f74aa078b2d89c201ae33dcd09814b9955a))
* **cuda-dflash:** match Min(1.0) pad, idx_ext, and sole-user StepPeaks in markov rules ([#3932](https://github.com/kindlingai/tessera/issues/3932)) ([aa1e0dd](https://github.com/kindlingai/tessera/commit/aa1e0ddc1c7e7d868001c3e3e78d8244acb97e00))
* **cuda-head:** add sm_120 max_splits and M=9..16 target_groups for cuda_trellis_multi ([#3935](https://github.com/kindlingai/tessera/issues/3935)) ([3b5f5ff](https://github.com/kindlingai/tessera/commit/3b5f5ffb291942f857de240441de37ed70e33727))
* **cuda-int8:** stream weights with ld.global.cs on sm_121 small-M ([#3934](https://github.com/kindlingai/tessera/issues/3934)) ([c79cba5](https://github.com/kindlingai/tessera/commit/c79cba528b20156dfc9482219d0272535ac207f9))
* **cuda-kernels:** add warp-bitonic top-16 and tree merge to route_block_topk ([#3936](https://github.com/kindlingai/tessera/issues/3936)) ([4cf24f8](https://github.com/kindlingai/tessera/commit/4cf24f83e7d60508ecef7bc47b190e3ed16937f5))
* **cuda-linear,cuda-int8,lower:** share local MXFP8 flat_prep before GatherRows ([#3937](https://github.com/kindlingai/tessera/issues/3937)) ([03b6ade](https://github.com/kindlingai/tessera/commit/03b6ade9ac6c9eb3a9b4bc8f2c37eabb887a6600))
* **cuda-trellis-moe:** apply split-K CTA cap on single-stream multi-row sm_121 decode ([#3931](https://github.com/kindlingai/tessera/issues/3931)) ([d5ac9c4](https://github.com/kindlingai/tessera/commit/d5ac9c48b4b69a60875a1b7d817689f2227cd5d4))
* **cuda-trellis:** split q7x tile decode across POPC and SWAR pipes on sm_120+ ([#3939](https://github.com/kindlingai/tessera/issues/3939)) ([530dd51](https://github.com/kindlingai/tessera/commit/530dd5125932909bd04eba81d452a22bca6769a7))
* **device-linear:** coalesce int4_r64 loads, skip inactive warps, and tune L2 evict ([#3933](https://github.com/kindlingai/tessera/issues/3933)) ([2b998af](https://github.com/kindlingai/tessera/commit/2b998af87531a161029270aea89c31be81c3bff0))
* **hooks:** keep the top k while scanning a sampled row ([#3912](https://github.com/kindlingai/tessera/issues/3912)) ([efb4d2e](https://github.com/kindlingai/tessera/commit/efb4d2e19603ad27e8a7f874a708810276fd01f2))

## [0.8.13](https://github.com/kindlingai/tessera/compare/v0.8.12...v0.8.13) (2026-12-19)


### Features

* **mistral5:** load pruned routed experts and pair FP8 qscale weights ([#3922](https://github.com/kindlingai/tessera/issues/3922)) ([ff97984](https://github.com/kindlingai/tessera/commit/ff97984123bb9b6cc71b1984cf659d9dee3b7aed))


### Performance

* **cuda-attention:** add sm_120 qt_wave and store_cs tuning for fast_indexer ([#3911](https://github.com/kindlingai/tessera/issues/3911)) ([455589e](https://github.com/kindlingai/tessera/commit/455589e583b47124da88027c45b7b9d3f139167f))
* **cuda-int8:** cache epilogue token and gate in SMEM for dmr128/256 ([#3917](https://github.com/kindlingai/tessera/issues/3917)) ([ba99b5e](https://github.com/kindlingai/tessera/commit/ba99b5e6198e3d7967446158a0349f34cdbbb259))
* **cuda-kernels:** add sm_120 row-mode tuning for fast_top_k ([#3910](https://github.com/kindlingai/tessera/issues/3910)) ([13ee120](https://github.com/kindlingai/tessera/commit/13ee120cd2ae9f14fcce9bc0ddb853b39ed04364))
* **cuda-trellis:** raise sm_120 trellis_pre_sk target to 752 and max_base to 512 ([#3909](https://github.com/kindlingai/tessera/issues/3909)) ([fc03af5](https://github.com/kindlingai/tessera/commit/fc03af580a1a1152b760408cab319c3351530923))
* **rules:** set sm_120 cuda_gdn_ab warps to 16 and min_blocks to 2 ([#3914](https://github.com/kindlingai/tessera/issues/3914)) ([fee4bef](https://github.com/kindlingai/tessera/commit/fee4bef2d3068ec1a2d81e421271524584fc37d2))

## [0.8.12](https://github.com/kindlingai/tessera/compare/v0.8.11...v0.8.12) (2026-12-19)


### Features

* **cuda-fitq:** add ROCm backend support for FITQ 1.0 dense and MoE kernels ([#3784](https://github.com/kindlingai/tessera/issues/3784)) ([4b33b1c](https://github.com/kindlingai/tessera/commit/4b33b1c3dd1e1dde51f70da5545d22174f81492a))
* **cuda-rocm-qsa:** exact Cauchy-Schwarz block certificates for long-context QSA ([#2145](https://github.com/kindlingai/tessera/issues/2145)) ([09519ed](https://github.com/kindlingai/tessera/commit/09519ed64b4d65fc5b5cf5e8c123b1c9909803c0))
* **mem,codegen,bundle:** add planar MXFP8 (mxfp8p) storage form and repack ([#3818](https://github.com/kindlingai/tessera/issues/3818)) ([6b1e293](https://github.com/kindlingai/tessera/commit/6b1e2934937f1a192936349906854ff4be024652))
* **metal-linear:** add native Metal MXFP4 kernels and clamped ReLU^2 fusion ([#3860](https://github.com/kindlingai/tessera/issues/3860)) ([ded62d7](https://github.com/kindlingai/tessera/commit/ded62d7869980d15fdaa50581dfcc2d7b94f996f))
* **models:** run Muse Glimmer text and parse ATEM replies ([#3773](https://github.com/kindlingai/tessera/issues/3773)) ([e549a38](https://github.com/kindlingai/tessera/commit/e549a38688280e59909d5fa1e0a9c4da82b4c1c9))
* **muse_glimmer:** default host-resident embeddings via Role::Ple ([#3897](https://github.com/kindlingai/tessera/issues/3897)) ([8f0cebc](https://github.com/kindlingai/tessera/commit/8f0cebcc8391b6f7b61afbe03997b74a1e6826d6))
* **serve,comm:** set the RoCE traffic class with --tclass ([#3698](https://github.com/kindlingai/tessera/issues/3698)) ([d8c0130](https://github.com/kindlingai/tessera/commit/d8c0130e51fd320ce6d78535e93716a992a986ec))
* **speculate,serve:** enable --prefix-marks with native --mtp ([#3861](https://github.com/kindlingai/tessera/issues/3861)) ([71d7651](https://github.com/kindlingai/tessera/commit/71d76510d5869ab85abd52af5ecc18e2c58c6783))


### Bug Fixes

* **checkpoint:** validate dense ModelOpt NVFP4 scales and read packed rows ([#3775](https://github.com/kindlingai/tessera/issues/3775)) ([60a88e6](https://github.com/kindlingai/tessera/commit/60a88e6bb4a885ffbb691fcc0e02051531791a92))
* **comm:** nap a quiet sum-lane proxy on every turn ([#3727](https://github.com/kindlingai/tessera/issues/3727)) ([451ca35](https://github.com/kindlingai/tessera/commit/451ca35098659aecde6dd0481778aa54e84b7667))
* **cuda-linear:** keep BF16 activations in HyperConn mix up to 32 rows ([#2099](https://github.com/kindlingai/tessera/issues/2099)) ([0b9e8b4](https://github.com/kindlingai/tessera/commit/0b9e8b4001059eb0476ea9d1d5ac39f8a9990c01))
* **cuda:** dispatch packed NVFP4 KV for width-128 GQA ([#3776](https://github.com/kindlingai/tessera/issues/3776)) ([4ab67ad](https://github.com/kindlingai/tessera/commit/4ab67ada410777150cf4e330d1aa2f3179b7166e))
* **engine,routes,serve:** fail only the offending request on OverBudget ([#3847](https://github.com/kindlingai/tessera/issues/3847)) ([f77b917](https://github.com/kindlingai/tessera/commit/f77b9171062a6a3dff9a80774c9e0108e1524da2))
* **engine,run:** expand active prefill chunk contexts and align sizer scratch rounding ([#3846](https://github.com/kindlingai/tessera/issues/3846)) ([82575d5](https://github.com/kindlingai/tessera/commit/82575d565826e278fa7403a9c13c4decd720569f))
* **intel:** keep narrow verify rows and p2p sums on one schedule on 0xe223 ([#3785](https://github.com/kindlingai/tessera/issues/3785)) ([cefe5e9](https://github.com/kindlingai/tessera/commit/cefe5e9341266bf152438e58b8cc2aa420165757))
* **loopguard:** remove arbitrary limits from guard settings ([#3815](https://github.com/kindlingai/tessera/issues/3815)) ([086f977](https://github.com/kindlingai/tessera/commit/086f9777a845488e4f14fa02a4ac782f09e2e665))
* **metal-linear:** reject fewrow knob values the kernel lacks ([#3810](https://github.com/kindlingai/tessera/issues/3810)) ([23c77bc](https://github.com/kindlingai/tessera/commit/23c77bc64d4037f5faffb100686c49054da66584))
* **metal-trellis:** fail loudly on an unknown book in dense_source ([#3821](https://github.com/kindlingai/tessera/issues/3821)) ([f4ad322](https://github.com/kindlingai/tessera/commit/f4ad3223ac45bba966928ad49ed1b319c189cff6))
* **metal-trellis:** group more than 1,024 experts on Metal ([#3805](https://github.com/kindlingai/tessera/issues/3805)) ([76c8948](https://github.com/kindlingai/tessera/commit/76c89482106752fe4a9f71d68d09a3b95928c160))
* **metal,lower,size:** split weights past maxBufferLength and check single-buffer fit ([#3841](https://github.com/kindlingai/tessera/issues/3841)) ([da36719](https://github.com/kindlingai/tessera/commit/da367190cde25196e5f29765d6c9edd882610d7f))
* **sm_70:** fix Volta parity bugs and enable sm_70 MoE prefill threshold ([#3793](https://github.com/kindlingai/tessera/issues/3793)) ([2d2f8d3](https://github.com/kindlingai/tessera/commit/2d2f8d381c1ae9d18e9ce5eafc7d33143338c65d))
* **speculate-cases:** split ranks_replay_snaps so it fits the test timeout ([#3895](https://github.com/kindlingai/tessera/issues/3895)) ([ed56aae](https://github.com/kindlingai/tessera/commit/ed56aae7a6667e883ba808f501a945e7aa0f0233))
* **speculate,run:** guard adaptive timing against cold plan/compile/capture ([#3906](https://github.com/kindlingai/tessera/issues/3906)) ([eaa440f](https://github.com/kindlingai/tessera/commit/eaa440fa02704f9ccef27dccd9bf0ef8723b2017))
* **steps,lower:** refuse kernel counts that do not fit u32 ([#3817](https://github.com/kindlingai/tessera/issues/3817)) ([3fe8b4d](https://github.com/kindlingai/tessera/commit/3fe8b4d3d7009b6137981b92aa8d2f6c0fc76543))
* **tasks,images,video:** fail loudly in place of silent defaults ([#3803](https://github.com/kindlingai/tessera/issues/3803)) ([ff14042](https://github.com/kindlingai/tessera/commit/ff140421ae3c9bae1bcd73f66f92de4d86a449be))
* **tasks,images:** bound detect caches and paint sizes by real limits ([#3820](https://github.com/kindlingai/tessera/issues/3820)) ([8a8ca16](https://github.com/kindlingai/tessera/commit/8a8ca16116c88de0a41ee66c8275f85b634091a3))
* **tasks:** derive the detect limits from ids and free memory ([#3807](https://github.com/kindlingai/tessera/issues/3807)) ([0df4b2d](https://github.com/kindlingai/tessera/commit/0df4b2d13b2413f5e7dbf49942464cb19e8ef2a8))


### Performance

* **bf16-decode:** raise sm_120 narrow_max_n and narrow_warps for BF16 decode ([#3893](https://github.com/kindlingai/tessera/issues/3893)) ([fb22576](https://github.com/kindlingai/tessera/commit/fb2257677b3a2d07aef1ff308e44433f90645179))
* **cuda-attention:** add sm_120 split_wave and split_min_keys for fast_mla_attend ([#3867](https://github.com/kindlingai/tessera/issues/3867)) ([09a322d](https://github.com/kindlingai/tessera/commit/09a322d8b6bac2e2aef2b896e3c737e1f685058d))
* **cuda-attention:** gate flash512 on per-slot rows for MLA decode ([#3890](https://github.com/kindlingai/tessera/issues/3890)) ([cf91729](https://github.com/kindlingai/tessera/commit/cf91729dc3ee0378e95bc2e83a2ff0b0dd000555))
* **cuda-delta:** accelerate fixed-row multi-Householder prefill with chunkwise WY ([#3788](https://github.com/kindlingai/tessera/issues/3788)) ([8d372dc](https://github.com/kindlingai/tessera/commit/8d372dc2d9a6e577c20571a8e9863169b9bcd37d))
* **cuda-delta:** set sm_120 cuda_delta_dec_fast v4_warps to 4 ([#3903](https://github.com/kindlingai/tessera/issues/3903)) ([45311c2](https://github.com/kindlingai/tessera/commit/45311c2daaf5141f9a391bd0cf25ebd8ae7dc9c9))
* **cuda-dflash:** enable kar_mix_v8 for mixed BF16/F32 inputs ([#3827](https://github.com/kindlingai/tessera/issues/3827)) ([0f90ee0](https://github.com/kindlingai/tessera/commit/0f90ee06fd0e292878aac953bf6e2bb454410f9f))
* **cuda-ds41:** add 2-pass NVFP4 index scorer, pipelined select, and L2 scratch ([#3900](https://github.com/kindlingai/tessera/issues/3900)) ([832d8fa](https://github.com/kindlingai/tessera/commit/832d8fa5de6ddbac0024cd7e3ec71096a6450bfb))
* **cuda-ds41:** pack wrc128 and unroll bf16 quant in stacked_mx8_tc128 ([#3840](https://github.com/kindlingai/tessera/issues/3840)) ([0b5b0ea](https://github.com/kindlingai/tessera/commit/0b5b0ea015d14e7c169c7f49b58214aa69a1024d))
* **cuda-fitq:** add split-K MoE decode kernels for under-occupied layers ([#3774](https://github.com/kindlingai/tessera/issues/3774)) ([d33af23](https://github.com/kindlingai/tessera/commit/d33af238e6677ffa195f0b705b6af73a298d04c9))
* **cuda-fitq:** pipeline MMA prefetch, vectorize rot_out stores, and enable small-batch MMA ([#3797](https://github.com/kindlingai/tessera/issues/3797)) ([3c2af06](https://github.com/kindlingai/tessera/commit/3c2af06d89ebcfe68c6055fe1aaaf0d62bb03bb2))
* **cuda-int8:** add 2-CTA/SM BN=128 resident MXFP4 dmix kernel dmr128p_sq ([#3905](https://github.com/kindlingai/tessera/issues/3905)) ([ae7acd6](https://github.com/kindlingai/tessera/commit/ae7acd69f09413dbd110c0e73281b9484d1e905c))
* **cuda-int8:** add opt-in wide W4A8 grouped prefill tiles ([#3880](https://github.com/kindlingai/tessera/issues/3880)) ([4b921cc](https://github.com/kindlingai/tessera/commit/4b921cc3b7bfbabb6c14fd44cc90cd60d40e4857))
* **cuda-int8:** add single-kernel split-K and BF16 weight hoisting to i8g_mv ([#3875](https://github.com/kindlingai/tessera/issues/3875)) ([40629b9](https://github.com/kindlingai/tessera/commit/40629b985d0c2e37bb7bb2a84cbea87f33d98742))
* **cuda-int8:** add split-K small-M Tensor Core kernels ([#3813](https://github.com/kindlingai/tessera/issues/3813)) ([855c0c7](https://github.com/kindlingai/tessera/commit/855c0c722ced1d6e7678705274a5e9306be56a49))
* **cuda-int8:** lower sm_120 min_rows to 2 for Tensor-Core i8g_sm16 ([#3891](https://github.com/kindlingai/tessera/issues/3891)) ([ea9560f](https://github.com/kindlingai/tessera/commit/ea9560f555ebb1c4f2d27b56023d204291b4516a))
* **cuda-int8:** raise sm_120 mv_wave_ctas to 640 ([#3855](https://github.com/kindlingai/tessera/issues/3855)) ([a94830d](https://github.com/kindlingai/tessera/commit/a94830dfaae250a6b91d63ce1c6f5f4a71071569))
* **cuda-int8:** raise sm_120 small_wave_ctas to 564 for M=2..16 i8g_sm16 ([#3902](https://github.com/kindlingai/tessera/issues/3902)) ([848c2cc](https://github.com/kindlingai/tessera/commit/848c2cc7cc6dda34c9d4567e68d319c3b9011e14))
* **cuda-int8:** support K-tails in GEMV and small-N wave occupancy ([#3831](https://github.com/kindlingai/tessera/issues/3831)) ([1d08939](https://github.com/kindlingai/tessera/commit/1d0893979e686b911e510df92260a547d7b1e066))
* **cuda-int8:** support K-tails in prefill i8g_mm and i8g_sm ([#3848](https://github.com/kindlingai/tessera/issues/3848)) ([258a7da](https://github.com/kindlingai/tessera/commit/258a7da4bf3e6ea1b0d56cdfdb91ec6d4331e34d))
* **cuda-int8:** switch sm_120 to i8g_mm when tile grid saturates SMs ([#3907](https://github.com/kindlingai/tessera/issues/3907)) ([ff5e897](https://github.com/kindlingai/tessera/commit/ff5e897e3ab24b00ea1ffbf84962c390ed7553fa))
* **cuda-int8:** swizzle planar guq_bn96p w_q and prefetch scales ([#3877](https://github.com/kindlingai/tessera/issues/3877)) ([0a3da17](https://github.com/kindlingai/tessera/commit/0a3da17c28123d7f55653966a73e57824cb8c869))
* **cuda-int8:** tune sm_120 small-M tile threshold, split-K wave, and swizzle ([#3885](https://github.com/kindlingai/tessera/issues/3885)) ([15d02f3](https://github.com/kindlingai/tessera/commit/15d02f3634244fcb7afc44caa981cb4f67e85a18))
* **cuda-kernels,rules:** read planar MXFP8P weights in shared_mlp and gdn_ab ([#3837](https://github.com/kindlingai/tessera/issues/3837)) ([6924ea9](https://github.com/kindlingai/tessera/commit/6924ea9b2e97f51e7bc4f463b454d72bca352e48))
* **cuda-linear,cuda-int8:** add opt-in shared flat MXFP8 prep and async-buffered flat loop ([#3883](https://github.com/kindlingai/tessera/issues/3883)) ([9edf439](https://github.com/kindlingai/tessera/commit/9edf4392c10d653a7ed58e5ed94f15c8c93b61cd))
* **cuda-linear:** read planar MXFP8P weights in mxfp8_decode ([#3878](https://github.com/kindlingai/tessera/issues/3878)) ([6da6f5b](https://github.com/kindlingai/tessera/commit/6da6f5bf6503b9532ef2179fbcb61a0ea9796b65))
* **cuda-linear:** read planar MXFP8P weights in mxfp8_narrow and mxfp8_prefill ([#3884](https://github.com/kindlingai/tessera/issues/3884)) ([66068a0](https://github.com/kindlingai/tessera/commit/66068a08a1a917a58a1ed65851c83f65b8f1d415))
* **cuda-linear:** skip grid swizzle on narrow nb&lt;=16 multi-output MXFP8 prefill ([#3901](https://github.com/kindlingai/tessera/issues/3901)) ([c7ec1a1](https://github.com/kindlingai/tessera/commit/c7ec1a1d199999c56b0e95c0c6842bb588751d28))
* **cuda-mhc:** keep out_pre warm and reverse norm pass in prms_pre ([#3842](https://github.com/kindlingai/tessera/issues/3842)) ([68596ee](https://github.com/kindlingai/tessera/commit/68596ee7906385607d815d0e4e1a5737aec747ac))
* **cuda-relu2:** swizzle dmr256 w_q, preload a_s, and drop unpack divs ([#3844](https://github.com/kindlingai/tessera/issues/3844)) ([dbe9bb6](https://github.com/kindlingai/tessera/commit/dbe9bb6cef0bd6dbf84b76e48f5911df3ed36af7))
* **cuda-trellis-moe:** cost DecFc1 split-K from EP-local active slots ([#3899](https://github.com/kindlingai/tessera/issues/3899)) ([248bc1e](https://github.com/kindlingai/tessera/commit/248bc1e06af7af4b856b270620db465911c2dacf))
* **cuda-trellis-moe:** lower sm_120 prefill min_rows_per_expert to 1 ([#3850](https://github.com/kindlingai/tessera/issues/3850)) ([bff24de](https://github.com/kindlingai/tessera/commit/bff24def5f9144090dfb68b3e77c48fb97659b91))
* **cuda-trellis-moe:** size batched_sk_cap from EP-local routed rows ([#3857](https://github.com/kindlingai/tessera/issues/3857)) ([73c73ff](https://github.com/kindlingai/tessera/commit/73c73ff9a67ca19dc403056699c5bcae1e7a2733))
* **cuda:** add dense NVFP4 vector and tiled matrix products ([#3783](https://github.com/kindlingai/tessera/issues/3783)) ([38fbd2d](https://github.com/kindlingai/tessera/commit/38fbd2decfbfbbd48e40fa50d842a5381283790c))
* **cuda:** pack calibrated NVFP4 inputs for block-scaled matrix products ([#3829](https://github.com/kindlingai/tessera/issues/3829)) ([074592a](https://github.com/kindlingai/tessera/commit/074592a81507c5b71ce8dc2484601e84cedaef8e))
* **device-linear:** read planar MXFP8P weights in fast_gemv_mxfp8 ([#3838](https://github.com/kindlingai/tessera/issues/3838)) ([dd143b7](https://github.com/kindlingai/tessera/commit/dd143b74787f8d6cf691886dba2f6890a1e1aafb))
* **device-linear:** read planar MXFP8P weights in multi-row matmuls ([#3882](https://github.com/kindlingai/tessera/issues/3882)) ([2c94301](https://github.com/kindlingai/tessera/commit/2c94301e9bdca5a579f4ee0fb1a8a3dd2613c198))
* **engine:** plan one-rank GB10 prompt launches in 128-row steps ([#2747](https://github.com/kindlingai/tessera/issues/2747)) ([5a8b62f](https://github.com/kindlingai/tessera/commit/5a8b62fa77aa956195806bd2c5717653f8aaf469))
* **engine:** warm multi-slot prefill buckets and round picks to pow2 ([#3865](https://github.com/kindlingai/tessera/issues/3865)) ([959ba42](https://github.com/kindlingai/tessera/commit/959ba42fb11d78356ec5aa18b1318301e487e013))
* **graph,cuda-ds41:** route MoE locally on owned rows and gather ids/gates ([#3898](https://github.com/kindlingai/tessera/issues/3898)) ([5e4e699](https://github.com/kindlingai/tessera/commit/5e4e699cafa39dc01ea543e5ae2a66dc01a74947))
* **linear:** parallelize balance_ids expert reduction and overlap update ([#3833](https://github.com/kindlingai/tessera/issues/3833)) ([29d2c9f](https://github.com/kindlingai/tessera/commit/29d2c9fdbb1cc7d4232b21fd78ee3dc44f102239))
* **mem,cuda-int8,cuda-relu2,bundle:** extend planar mxfp4p to TP-split down_proj ([#3886](https://github.com/kindlingai/tessera/issues/3886)) ([027edfd](https://github.com/kindlingai/tessera/commit/027edfd701204bd344b7f8abf859d7a33b179bcb))
* **metal-attention,attention:** support 4/8-head query-tiled Metal indexer and price indexer_warp ([#3851](https://github.com/kindlingai/tessera/issues/3851)) ([05422f6](https://github.com/kindlingai/tessera/commit/05422f64740d0a83afd39ed4ad5b76534770b60b))
* **metal-attention:** add Metal 4 matmul2d listed_metal path and split-K for all out forms ([#3872](https://github.com/kindlingai/tessera/issues/3872)) ([7eb2962](https://github.com/kindlingai/tessera/commit/7eb2962bff62a429a53affc62e9571acaf736b67))
* **metal-delta:** add native Metal multi-Householder GDP kernels ([#3862](https://github.com/kindlingai/tessera/issues/3862)) ([754d684](https://github.com/kindlingai/tessera/commit/754d6848fdd03011179b14990a73810b078b783e))
* **metal-linear:** chip-scope M5 Ultra native bf16 GEMV, w16 m=1 loads, and tiled_metal wide_n_m_min ([#3896](https://github.com/kindlingai/tessera/issues/3896)) ([cb63419](https://github.com/kindlingai/tessera/commit/cb634192ffa3e3720c2e0ccaac1ab4ab1680171f))
* **metal-linear:** native MSL 3.1 BF16 m=1/SmallN GEMV, binary post-ops, and 128-bit fewrow loads ([#3873](https://github.com/kindlingai/tessera/issues/3873)) ([4835dbd](https://github.com/kindlingai/tessera/commit/4835dbdab52a1f637e90d5463345be498c3ba040))
* **metal-linear:** share tmm_cast_bf16, cap cast grid, and add 64x64 BF16 tile ([#3879](https://github.com/kindlingai/tessera/issues/3879)) ([a36fe8f](https://github.com/kindlingai/tessera/commit/a36fe8f54afc78424b1033e1eafa5e16390aaf17))
* **metal-trellis,lower:** add BM=16/32 picked tensor-op tiers and fuse clamped_relu2 ([#3868](https://github.com/kindlingai/tessera/issues/3868)) ([a00b412](https://github.com/kindlingai/tessera/commit/a00b41288448d40c8d81b7200a6c8b26943cd6bc))
* **metal-trellis:** compile tm_pick_group from its own source ([#3892](https://github.com/kindlingai/tessera/issues/3892)) ([2cef98c](https://github.com/kindlingai/tessera/commit/2cef98c9d17f0809796188c78ada923a84253610))
* **metal-trellis:** specialize fixed-width picked decode and grouped swizzled loop ([#3894](https://github.com/kindlingai/tessera/issues/3894)) ([3632e6a](https://github.com/kindlingai/tessera/commit/3632e6abbde5b3a460a631d268b493bc7477d4ea))
* **metal:** fuse multi-stream wide_residual read, write, and RMSNorm ([#3856](https://github.com/kindlingai/tessera/issues/3856)) ([52b9a56](https://github.com/kindlingai/tessera/commit/52b9a5633f5ed98c3148a98eaecdaa6920a13532))
* **mistral5,engine,speculate:** slice DraftVocab unembed, GPU top-k lp, and fix --mtp auto ([#3869](https://github.com/kindlingai/tessera/issues/3869)) ([43c6eff](https://github.com/kindlingai/tessera/commit/43c6eff4b143c5b21a82b6bbb0a0ffb9733557d7))
* **sm_70:** optimize Volta MMA, attention, delta, and trellis kernels ([#3794](https://github.com/kindlingai/tessera/issues/3794)) ([021a647](https://github.com/kindlingai/tessera/commit/021a64794614331e1e94575f15265ebb1446e322))

## [0.8.11](https://github.com/kindlingai/tessera/compare/v0.8.10...v0.8.11) (2026-12-19)


### Features

* **recipe,cli:** support peer-to-peer weights and opt-out/seeding controls ([#3766](https://github.com/kindlingai/tessera/issues/3766)) ([fb69e5b](https://github.com/kindlingai/tessera/commit/fb69e5be398c0a02ae1b99546b61c15e95f0db8c))


### Bug Fixes

* **bundle-draft:** make speculate_ds41_e2e speculate regardless of timing ([#3752](https://github.com/kindlingai/tessera/issues/3752)) ([4215fe2](https://github.com/kindlingai/tessera/commit/4215fe2c06e0fe91e6c5141566457caa7d38c0c4))
* **bundle:** serialize ASR stream tests that read global counters ([#3770](https://github.com/kindlingai/tessera/issues/3770)) ([12600f6](https://github.com/kindlingai/tessera/commit/12600f6825fde165636c9e031377a21b8516c839))
* **comm:** make sockets_zero_threads hold on slow and macOS runners ([#3763](https://github.com/kindlingai/tessera/issues/3763)) ([9515b10](https://github.com/kindlingai/tessera/commit/9515b103eeb9723d1a2c0e1b6b8def5dfcb6079b))
* **draft:** skip target_vocab content hashes in header-only snapshots ([#3754](https://github.com/kindlingai/tessera/issues/3754)) ([4e11417](https://github.com/kindlingai/tessera/commit/4e114178cec471178dda3a258075f6f49d894003))
* **models-dense:** expect fast_mla_attend for MLA INT4 on CUDA ([#3769](https://github.com/kindlingai/tessera/issues/3769)) ([09a05ef](https://github.com/kindlingai/tessera/commit/09a05ef2befc16809ce67006615217ec4490d598))
* **speculate:** end DFlash and DFly exact tails at the last sent token ([#3741](https://github.com/kindlingai/tessera/issues/3741)) ([fc32f2c](https://github.com/kindlingai/tessera/commit/fc32f2cb819468af0de44fc61d45bd502937c1aa))


### Performance

* **cuda-ds41:** switch 64-head DualAttend to 8-warp in-register softmax ([#3743](https://github.com/kindlingai/tessera/issues/3743)) ([eec2793](https://github.com/kindlingai/tessera/commit/eec2793a91c07b8df3fae4a14d01ed4b72c02006))
* **cuda-fitq:** add grouped MoE Tensor-Core u8*s8 m16n8k32 MMA prefill ([#3760](https://github.com/kindlingai/tessera/issues/3760)) ([a3e5f26](https://github.com/kindlingai/tessera/commit/a3e5f269cf523eb5ee51090b106e85c1305a51b3))
* **cuda-fitq:** add shared Tensor-Core u8*s8 m16n8k32 MMA prefill ([#3753](https://github.com/kindlingai/tessera/issues/3753)) ([25bef80](https://github.com/kindlingai/tessera/commit/25bef80aeae1bfea7a8af5b144477476deb7f010))
* **cuda-fitq:** use 1-pass warp-register Hadamard in prep and rot_out ([#3765](https://github.com/kindlingai/tessera/issues/3765)) ([e393275](https://github.com/kindlingai/tessera/commit/e3932752cf4035456754b769c47d424b720540f6))
* **graph:** own token-embedding rows before owned attention ([#3757](https://github.com/kindlingai/tessera/issues/3757)) ([bbc8bf2](https://github.com/kindlingai/tessera/commit/bbc8bf2d854b48f6a3bbe5ad1423d573b0bd6826))
* **run-device:** default cuda_l2_persist:mib to 0 on sm_121 ([#3758](https://github.com/kindlingai/tessera/issues/3758)) ([5c4a697](https://github.com/kindlingai/tessera/commit/5c4a6970b5056fed844b0b70d3575ab14de76ca5))

## [0.8.10](https://github.com/kindlingai/tessera/compare/v0.8.9...v0.8.10) (2026-12-18)


### Features

* **exlr8,serve,recipe:** support standalone dense EXLR8 overlays via --dense-overlay ([#3735](https://github.com/kindlingai/tessera/issues/3735)) ([4e7f0ca](https://github.com/kindlingai/tessera/commit/4e7f0ca2f50bfef4d54748015181daaddb59f8bf))


### Bug Fixes

* **checkpoint:** wrap EXLR8 UE8M0 FP8 and MXFP4 shards through Quant overlay ([#3591](https://github.com/kindlingai/tessera/issues/3591)) ([d87cb10](https://github.com/kindlingai/tessera/commit/d87cb109deff68de8a54b4d66f4892618c569962))
* **ds41:** mask 22 BOS-spine MoE experts on non-BOS tokens for DS4.1-Flash-1214 ([#3614](https://github.com/kindlingai/tessera/issues/3614)) ([9ed6f63](https://github.com/kindlingai/tessera/commit/9ed6f63bf9583e5633c2a7630a0c9f49a9f89a93))
* **graph:** propagate matmul_weights through row-preserving views ([#3581](https://github.com/kindlingai/tessera/issues/3581)) ([7cef1fa](https://github.com/kindlingai/tessera/commit/7cef1faa8f26d861960345d53cfd0925d1aecfb6))
* **speculate:** grow dynamic paged KV pools before solo capacity checks ([#3415](https://github.com/kindlingai/tessera/issues/3415)) ([59a6e13](https://github.com/kindlingai/tessera/commit/59a6e13997aacd71aea1c0ee8bf4927e8fab0eae))


### Performance

* **cuda-dflash:** add single-pass short-K path to mxfp8_verify ([#3728](https://github.com/kindlingai/tessera/issues/3728)) ([2c5b807](https://github.com/kindlingai/tessera/commit/2c5b80700b677dd7fb7a8f1a1a0e713d81b877f8))
* **cuda-dflash:** refine ver_load split-K writes and held registers ([#3733](https://github.com/kindlingai/tessera/issues/3733)) ([5033480](https://github.com/kindlingai/tessera/commit/5033480a39b73f8af68e1f42f0ecac372d284626))
* **cuda-fitq:** 8.8x decode and 2.3x prefill speedup via K-parallel warps, split-K, and Radix-4 WHT ([#3725](https://github.com/kindlingai/tessera/issues/3725)) ([89fb237](https://github.com/kindlingai/tessera/commit/89fb23783633b9a6ec64f082d09e09a6e6585499))
* **cuda-linear:** specialize picked MXFP4 decode for K=768 ([#3736](https://github.com/kindlingai/tessera/issues/3736)) ([2a9ebff](https://github.com/kindlingai/tessera/commit/2a9ebfffba85458037360825d9f5496ba1fcaa8f))
* **cuda-mhc,ds41:** fuse mhc_post_rms with pre-mix RMSNorm ([#3734](https://github.com/kindlingai/tessera/issues/3734)) ([85395a7](https://github.com/kindlingai/tessera/commit/85395a76efbd498b74a25633200a010be5f69967))
* **cuda-relu2:** fuse clamped ReLU squared and MXFP8 quantization in grouped prefill ([#3730](https://github.com/kindlingai/tessera/issues/3730)) ([4e9f1ff](https://github.com/kindlingai/tessera/commit/4e9f1ff949fa34da2794e44223950795f5ed596c))
* **cuda-relu2:** skip zero MXFP4 tiles and cap speculative batch depth ([#3731](https://github.com/kindlingai/tessera/issues/3731)) ([734b1fa](https://github.com/kindlingai/tessera/commit/734b1faf69d146addc589428a1dbfbb9e407b2d8))
* **engine,hooks:** broadcast PLE prefetch hint to follower ranks ([#3720](https://github.com/kindlingai/tessera/issues/3720)) ([5214aa0](https://github.com/kindlingai/tessera/commit/5214aa0f96506d986a535d43edf3945812d687fd))
* **engine:** add two-tier unified-memory cache trim ([#3640](https://github.com/kindlingai/tessera/issues/3640)) ([9efff5c](https://github.com/kindlingai/tessera/commit/9efff5c72f777ccc13879d75b85a06a970e8bf0c))
* **graph,lower,ds41:** enable own_rows_attn for ragged DualAttend ([#3717](https://github.com/kindlingai/tessera/issues/3717)) ([c5e50a2](https://github.com/kindlingai/tessera/commit/c5e50a21ff44e8fa4e03b321ebe963104f1a9012))

## [0.8.9](https://github.com/kindlingai/tessera/compare/v0.8.8...v0.8.9) (2026-12-18)


### Features

* **draft:** add --draft-head-dtype override for headed drafters ([#3446](https://github.com/kindlingai/tessera/issues/3446)) ([bc21a2f](https://github.com/kindlingai/tessera/commit/bc21a2f5fcd6b6cf754e2f76e20c49d60edd66b1))
* **fitq:** add FITQ 1.0 container crate, storage forms, and CUDA kernels ([#3657](https://github.com/kindlingai/tessera/issues/3657)) ([29e1bec](https://github.com/kindlingai/tessera/commit/29e1bec9f14c47f30faf6542c1b19e1e278000e3))
* **mistral5:** add native headless MTP speculative decoding ([#3673](https://github.com/kindlingai/tessera/issues/3673)) ([244d460](https://github.com/kindlingai/tessera/commit/244d460c95b47013e4f57299d758ee0425ba3dbc))


### Bug Fixes

* **cuda:** eliminate sm_121a register spills in flash_sunk fp8 and wide_residual ([#3701](https://github.com/kindlingai/tessera/issues/3701)) ([ba0c0cc](https://github.com/kindlingai/tessera/commit/ba0c0ccca6d51dc7829c962ce4bb9a09cd2eee08))
* **exlr8:** fail loudly on bad release files and wrap mtp on all paths ([#3669](https://github.com/kindlingai/tessera/issues/3669)) ([1f74a13](https://github.com/kindlingai/tessera/commit/1f74a134bd18bb8da44ecec49bddbd060f3f9c37))
* **gpukit:** compile NVRTC programs one at a time ([#3699](https://github.com/kindlingai/tessera/issues/3699)) ([81bf7cc](https://github.com/kindlingai/tessera/commit/81bf7cccc2288d1fb4e22eb284edbeebf3636771))
* **graph,kernels:** keep lm_head column-sharded under Stage::Allow ([#3666](https://github.com/kindlingai/tessera/issues/3666)) ([fa439d7](https://github.com/kindlingai/tessera/commit/fa439d7824dc2215a64243450083a0175a3325de))
* **metal-trellis:** send capped grouped decode to split-K ([#3677](https://github.com/kindlingai/tessera/issues/3677)) ([776efb8](https://github.com/kindlingai/tessera/commit/776efb817535197d00b82e5627c50ac4fee484cc))
* **scripts:** run comment style rules in stickler.sh lint ([#3668](https://github.com/kindlingai/tessera/issues/3668)) ([09f13e8](https://github.com/kindlingai/tessera/commit/09f13e8239b51049e3f8f6bfb531f601044fd049))
* **speculate:** coordinate TP collective KV growth and preflight agreement ([#3335](https://github.com/kindlingai/tessera/issues/3335)) ([e6c55fc](https://github.com/kindlingai/tessera/commit/e6c55fc9deacf14ee20e4c1bd17af31a58f3f21a))
* **speculate:** share the solo round tail to clear a main near-copy ([#3713](https://github.com/kindlingai/tessera/issues/3713)) ([deeb3f1](https://github.com/kindlingai/tessera/commit/deeb3f1baa63ccf998e404b9781530a3d9566d89))


### Performance

* **cuda-attention:** add ROCm DSA lightning indexer kernel ([#3696](https://github.com/kindlingai/tessera/issues/3696)) ([9f09432](https://github.com/kindlingai/tessera/commit/9f09432a2696c169aa3560bac35082c4dc240bf3))
* **cuda-delta:** add ROCm multi-Householder GDP kernel ([#3674](https://github.com/kindlingai/tessera/issues/3674)) ([40a16e3](https://github.com/kindlingai/tessera/commit/40a16e36590c4ddbf7bc2c8deb7e4a5d31f328cd))
* **cuda-dflash:** add early PDL and evict=2..3 on mxfp8_verify ([#3671](https://github.com/kindlingai/tessera/issues/3671)) ([38e4332](https://github.com/kindlingai/tessera/commit/38e433265d63b38c715451295cd0bfefe87d6b85))
* **cuda-ds41:** add opt-in in-place bias reduction for grouped MXFP4 dmix ([#3680](https://github.com/kindlingai/tessera/issues/3680)) ([c614b7c](https://github.com/kindlingai/tessera/commit/c614b7c0dc9e1668612d576fc4aa1d01e80506c4))
* **cuda-ds41:** add stacked_mx8 tc16 split-K entries ([#3708](https://github.com/kindlingai/tessera/issues/3708)) ([0425e8d](https://github.com/kindlingai/tessera/commit/0425e8d0b2b5bc9fd131ed88dd5ad16754f06366))
* **cuda-ds41:** guard stacked_mx8 tc128 row_outer on weight size ([#3709](https://github.com/kindlingai/tessera/issues/3709)) ([a30c4c2](https://github.com/kindlingai/tessera/commit/a30c4c2ea8316bb2e608668963a5bdf838325576))
* **cuda-ds41:** prefetch stacked_mx8 chunk 0 before PDL wait ([#3702](https://github.com/kindlingai/tessera/issues/3702)) ([eb9c419](https://github.com/kindlingai/tessera/commit/eb9c419d4418c15548b7933f038ee8a9e2152819))
* **cuda-ds41:** reuse shared MXFP8 prefill prep in grouped MXFP4 ([#3682](https://github.com/kindlingai/tessera/issues/3682)) ([8455c1d](https://github.com/kindlingai/tessera/commit/8455c1d2b91bd243eac1743e743fe93b54f86d18))
* **cuda-kernels:** add ROCm fast top_k kernel ([#3697](https://github.com/kindlingai/tessera/issues/3697)) ([f93e92f](https://github.com/kindlingai/tessera/commit/f93e92f6e6f7f709e1e7c8de0128150ff0278152))
* **cuda-rocm-attention:** enable BK=32 and warp-per-row D=256 staging in flash_sunk_rocm ([#3684](https://github.com/kindlingai/tessera/issues/3684)) ([dc2cc5c](https://github.com/kindlingai/tessera/commit/dc2cc5c4bef67a9974c70547e5ba03beb3c354f2))
* **cuda-rocm-attention:** tile single-slot ROCm convolution prefill ([#3704](https://github.com/kindlingai/tessera/issues/3704)) ([2b81d02](https://github.com/kindlingai/tessera/commit/2b81d026415824a2d158848c092ee48139571e2d))
* **device-linear:** fuse clamped_relu2 epilogue in ROCm BF16 GEMV ([#3686](https://github.com/kindlingai/tessera/issues/3686)) ([0d4b087](https://github.com/kindlingai/tessera/commit/0d4b087bdd6c908cbe23902adecda6f64891c28a))
* **graph:** generalize coalesce_moe_sums to all multi-rank TP (ranks &gt;= 2) ([#3679](https://github.com/kindlingai/tessera/issues/3679)) ([41fa9c4](https://github.com/kindlingai/tessera/commit/41fa9c4b27f9ac55fd63b3364cd0b0f0d1250434))
* **intel-trellis:** decode each multi-row tile once per row group ([#3605](https://github.com/kindlingai/tessera/issues/3605)) ([5ad4164](https://github.com/kindlingai/tessera/commit/5ad416479ee8cc19eb7cb1b85a97fc4f55503a16))
* **rocm-kernels:** fuse sigmoid router GEMV and top-k ([#3693](https://github.com/kindlingai/tessera/issues/3693)) ([f05fe70](https://github.com/kindlingai/tessera/commit/f05fe702990fec4710011e6fe8618ee53ada27bf))
* **rocm-linear:** add native ROCm picked MXFP4 decode kernel ([#3676](https://github.com/kindlingai/tessera/issues/3676)) ([7170da9](https://github.com/kindlingai/tessera/commit/7170da9f7226a65997825e64b44b42bd15e7b28f))
* **rocm-linear:** load picked MXFP4 decode blocks directly into registers ([#3703](https://github.com/kindlingai/tessera/issues/3703)) ([ec79b6c](https://github.com/kindlingai/tessera/commit/ec79b6cf2b394b58d26d0e5c69abec2c9cdcfdf4))
* **rules:** fuse sibling MXFP8 GEMV projections on ROCm ([#3711](https://github.com/kindlingai/tessera/issues/3711)) ([eea3bad](https://github.com/kindlingai/tessera/commit/eea3bad139ec9fe1e6284064fcef2cdd0edcb0ac))
* **rules:** support asymmetric multi-Householder gdn_ab on ROCm ([#3700](https://github.com/kindlingai/tessera/issues/3700)) ([48b9bf8](https://github.com/kindlingai/tessera/commit/48b9bf86f2aacfefd672bc9f4014644b1a921d0d))

## [0.8.8](https://github.com/kindlingai/tessera/compare/v0.8.7...v0.8.8) (2026-12-18)


### Bug Fixes

* **ple:** gate O_DIRECT on host RAM headroom ([#3663](https://github.com/kindlingai/tessera/issues/3663)) ([5fd8547](https://github.com/kindlingai/tessera/commit/5fd8547f5bbd533f4ed4bd6c22c466e2eef14b9b))


### Performance

* **cuda-ds41:** add BN=96 K=128 MXFP4 gate+up kernel and default on sm_121 ([#3654](https://github.com/kindlingai/tessera/issues/3654)) ([d59c16a](https://github.com/kindlingai/tessera/commit/d59c16ad903bfe95847db9b105211727bea39395))
* **cuda-ds41:** align picked_mx4 nb=32 and curb grouped register pressure ([#3656](https://github.com/kindlingai/tessera/issues/3656)) ([572e4ec](https://github.com/kindlingai/tessera/commit/572e4ecd618981ec315f22265da44e335cf5e2a0))
* **cuda-linear:** widen mk_mm_m1 to two rows per warp with single-pass small-K ([#3659](https://github.com/kindlingai/tessera/issues/3659)) ([942c2d3](https://github.com/kindlingai/tessera/commit/942c2d34d1cb5974fa30cfd076bbfbc8f71e705b))

## [0.8.7](https://github.com/kindlingai/tessera/compare/v0.8.6...v0.8.7) (2026-12-18)


### Features

* **cli:** group serve flags by endpoint, move transcribe to task, add task defaults ([#3619](https://github.com/kindlingai/tessera/issues/3619)) ([bd001f2](https://github.com/kindlingai/tessera/commit/bd001f2977e5033edbe4fe8923dfabe3a91fd2b6))
* **mistral5:** add Mistral 5 (NemoChonk) model, multi-Householder delta, Tekken tokenizer, and loader ([#3628](https://github.com/kindlingai/tessera/issues/3628)) ([732bc87](https://github.com/kindlingai/tessera/commit/732bc8772e7b8d75368d39f6fa869c0c18dd4cab))
* **speculate,serve:** allow batched DFlash with --bounded-kv ([#3652](https://github.com/kindlingai/tessera/issues/3652)) ([ae98352](https://github.com/kindlingai/tessera/commit/ae983523065811118961384354bc1d8e8f507791))


### Bug Fixes

* **bundle:** map DS4.1 rotated and EXLR8 shared MoE weights ([#3400](https://github.com/kindlingai/tessera/issues/3400)) ([e04c9d6](https://github.com/kindlingai/tessera/commit/e04c9d6f7ee0a30fab0cc7051652a10da1760806))
* **chat:** coerce case-insensitive booleans for boolean-typed XML tool args ([#3578](https://github.com/kindlingai/tessera/issues/3578)) ([af6c487](https://github.com/kindlingai/tessera/commit/af6c487d89ea680cff81225763a4cbe6ef698be3))
* **comm:** relay ring round after complete() in verbs::Engine::wait ([#3603](https://github.com/kindlingai/tessera/issues/3603)) ([f4976cb](https://github.com/kindlingai/tessera/commit/f4976cb7248e8a90ddde946506fbae945d1c3345))
* **intel-attention:** define _XOPEN_SOURCE so the qsa parity harness builds on macOS ([#3649](https://github.com/kindlingai/tessera/issues/3649)) ([49a96e3](https://github.com/kindlingai/tessera/commit/49a96e3803f41461404f1a0a62cb9d153f598621))
* **run-device:** scale discrete plan-cache budgets from host headroom ([#3643](https://github.com/kindlingai/tessera/issues/3643)) ([fabd6c0](https://github.com/kindlingai/tessera/commit/fabd6c06a9463b083f999057c7141eba1877f0f2))
* **speculate:** skip DFly prefill feed when taps are absent ([#3607](https://github.com/kindlingai/tessera/issues/3607)) ([12a2871](https://github.com/kindlingai/tessera/commit/12a287183156bf601bc11e8947ab9e71a6815231))


### Performance

* **comm:** defer RDMA control yield past 2ms and inline small raw writes ([#3633](https://github.com/kindlingai/tessera/issues/3633)) ([c5f6856](https://github.com/kindlingai/tessera/commit/c5f68567a4df7ed223a8265c316d0b1a894f333b))
* **cpu:** execute embedding waves concurrently over shared weights ([#3615](https://github.com/kindlingai/tessera/issues/3615)) ([2ad2e12](https://github.com/kindlingai/tessera/commit/2ad2e127de1645da5a0a956d344718ef8ec71362))
* **cpu:** predecode trellis_a8 superblocks and fuse AVX-512 decode/store ([#3608](https://github.com/kindlingai/tessera/issues/3608)) ([ad17030](https://github.com/kindlingai/tessera/commit/ad170300d104f04918886f3b8e90d2c9b92af333))
* **cpu:** vectorize attention, gated_act, elemwise, rope in AVX-512 and cache tiled KV ([#3629](https://github.com/kindlingai/tessera/issues/3629)) ([16a4efa](https://github.com/kindlingai/tessera/commit/16a4efacd34913e385d4d366e6b28d1f04b43d07))
* **cuda:** add Mistral 5 fast-path kernels (clamped ReLU^2, native 4/8-head indexer, fused wide-residual) ([#3641](https://github.com/kindlingai/tessera/issues/3641)) ([9fc1bb5](https://github.com/kindlingai/tessera/commit/9fc1bb5b606b22ef1ff3adf3f4423f5372068d2a))
* **cuda:** eliminate register spills in tessera_wide_write_read_norm ([#3648](https://github.com/kindlingai/tessera/issues/3648)) ([2c82e5c](https://github.com/kindlingai/tessera/commit/2c82e5c59d5a2df74b41c0ccfcadb8bda7474009))
* **cuda:** optimize DS4.1 ec_mxfp8, picked_mx4, and stacked_mx8 decode kernels ([#3646](https://github.com/kindlingai/tessera/issues/3646)) ([ba15af7](https://github.com/kindlingai/tessera/commit/ba15af7e97999e815bce4d5ed6622989bb63a1e1))
* **dflash,dspark:** keep markov w2 in L2, bypass m=1 TC, and use int4_g32 head ([#3631](https://github.com/kindlingai/tessera/issues/3631)) ([bdb84c0](https://github.com/kindlingai/tessera/commit/bdb84c093a93cbf46636616c9859ac12922b0b5e))
* **graph:** add opt-in shard:own_unshard_elems for owned-graph matmuls ([#3634](https://github.com/kindlingai/tessera/issues/3634)) ([e8e344f](https://github.com/kindlingai/tessera/commit/e8e344f4c9d777dc07cdaf3ca2270a2f35aeb620))
* **ple,sizer:** trim host PLE RAM budget and account host PLE in sizer ([#3639](https://github.com/kindlingai/tessera/issues/3639)) ([cc960c2](https://github.com/kindlingai/tessera/commit/cc960c212a92ab2f25e70291ec67a33ca768f196))
* **ple:** use 512B O_DIRECT align, small-batch io_uring padding, and ple-bg spin ([#3632](https://github.com/kindlingai/tessera/issues/3632)) ([fb3791a](https://github.com/kindlingai/tessera/commit/fb3791a3d6afd6fc673669bf462a20a6b42509e6))

## [0.8.6](https://github.com/kindlingai/tessera/compare/v0.8.5...v0.8.6) (2026-12-17)


### Features

* **ds41:** add DeepSeek-V4.1-Flash support and Stage 1 4x DGX Spark TP=4 kernels ([#3498](https://github.com/kindlingai/tessera/issues/3498)) ([05e127a](https://github.com/kindlingai/tessera/commit/05e127a85a2d5fc801bdc1859e299dae8afcfb60))
* **embed:** plumb --manifest and pin embeddinggemma-2 to bit400 ([#3602](https://github.com/kindlingai/tessera/issues/3602)) ([465ff96](https://github.com/kindlingai/tessera/commit/465ff966706d2c1dec95a941683c169e8b06e25e))
* **metal-kernels:** support listed keys in flash_metal ([#3596](https://github.com/kindlingai/tessera/issues/3596)) ([d67784a](https://github.com/kindlingai/tessera/commit/d67784a3ea67978fad3a7d24cfa5e6a4c12db176))


### Bug Fixes

* **cpu:** use stealable rayon scope instead of pinned broadcast in host dispatch ([#3592](https://github.com/kindlingai/tessera/issues/3592)) ([2a55a8c](https://github.com/kindlingai/tessera/commit/2a55a8cb7af459ff526ce1e17b4bcc0bb7c4699f))
* **docker:** pin the ROCm apt repo before the first ROCm install ([#3574](https://github.com/kindlingai/tessera/issues/3574)) ([fec7814](https://github.com/kindlingai/tessera/commit/fec78149136687265875f683e3c039d5bb128552))
* **relu2,lower:** defer R2_SKIP_ZERO until rms_gather_mix is selected ([#3583](https://github.com/kindlingai/tessera/issues/3583)) ([7ecb67d](https://github.com/kindlingai/tessera/commit/7ecb67d67fdba1805f579e6f1f46f1b17b85cd17))


### Performance

* **cpu:** add AVX-512 rms_norm kernels and thread-scaled norm groups ([#3595](https://github.com/kindlingai/tessera/issues/3595)) ([f2fb3b9](https://github.com/kindlingai/tessera/commit/f2fb3b9752fcdd16ad5a847c20a7bc904bf338da))
* **cpu:** add native SIMD vector elemwise rule ([#3564](https://github.com/kindlingai/tessera/issues/3564)) ([928f257](https://github.com/kindlingai/tessera/commit/928f2572837919e6f088f82bfd830fc8f575b940))
* **cpu:** support bf16 and f16 weights in native rms_norm rules ([#3575](https://github.com/kindlingai/tessera/issues/3575)) ([0fe60aa](https://github.com/kindlingai/tessera/commit/0fe60aa73a078f154c527b656327e06de204a827))
* **cpu:** use atomic dynamic work-stealing and stack buffers in host dispatch ([#3576](https://github.com/kindlingai/tessera/issues/3576)) ([cc74703](https://github.com/kindlingai/tessera/commit/cc74703cb3f6a604164c150e454e1dafdc5abcc9))
* **cpu:** vectorize attend_tiled softmax and drop per-tile heap allocations ([#3588](https://github.com/kindlingai/tessera/issues/3588)) ([0439b04](https://github.com/kindlingai/tessera/commit/0439b045b512ebf61413e862c9978a2357118158))
* **cuda-attention:** add listed-key support to flash_mma kernels ([#3598](https://github.com/kindlingai/tessera/issues/3598)) ([465427e](https://github.com/kindlingai/tessera/commit/465427e3fd4b31cdb437f302bb0d3db0c525e5e2))
* **cuda-attention:** add nosplit shared-KV mode for flash_mma256 and vectorize score exchange ([#3587](https://github.com/kindlingai/tessera/issues/3587)) ([cb37830](https://github.com/kindlingai/tessera/commit/cb37830db973e07bada6ede99ac965e78dbd4db8))
* **cuda-trellis-a8:** add fused norm and multi-suh A8 prep and fix slot epilogue check ([#3600](https://github.com/kindlingai/tessera/issues/3600)) ([838952a](https://github.com/kindlingai/tessera/commit/838952a8aa17148d63a2f2269c7f350e76a1fb11))
* **cuda:** add 96-row trellis prefill tile and fast K2=8 A8 decode ([#3580](https://github.com/kindlingai/tessera/issues/3580)) ([f2a94d7](https://github.com/kindlingai/tessera/commit/f2a94d70e5bca64f75c3a745bb6f88981aaf1ec3))
* **metal-kernels:** alias flash_metal ss onto kv and unroll KV staging ([#3589](https://github.com/kindlingai/tessera/issues/3589)) ([499f1c9](https://github.com/kindlingai/tessera/commit/499f1c93e610ac64e67e8232063f93e4983bed0c))
* **metal-linear:** fuse GeGLU chains into trellis_metal ROT_OUT epilogue ([#3599](https://github.com/kindlingai/tessera/issues/3599)) ([4614294](https://github.com/kindlingai/tessera/commit/4614294ba5f6d3dcf1a7785daeea178227ecc891))
* **metal-linear:** specialize plain pf64 epilogue and pipeline MMA loads ([#3584](https://github.com/kindlingai/tessera/issues/3584)) ([e6904c8](https://github.com/kindlingai/tessera/commit/e6904c8247386f20394cf595cddd9d649ae7d61f))
* **rocm-kernels:** add listed-key support to rocm_flash_mma ([#3601](https://github.com/kindlingai/tessera/issues/3601)) ([dbc12ee](https://github.com/kindlingai/tessera/commit/dbc12eee8b6c2cfe83afd5fd7a4346d9382e201d))
* **rocm-kernels:** vectorize mixed-dtype rocm_norm_post_k ([#3577](https://github.com/kindlingai/tessera/issues/3577)) ([ea80e7e](https://github.com/kindlingai/tessera/commit/ea80e7e2c269226c1d82b5c4cad5f56ce1159651))
* **rocm-kernels:** widen BQ=64 and separate K/V LDS in rocm_flash_mma D=256/512 ([#3586](https://github.com/kindlingai/tessera/issues/3586)) ([270136b](https://github.com/kindlingai/tessera/commit/270136b9b526b4baeaf60ce852a6414a38874ed4))
* **rocm-trellis:** fuse pmul1x-f16 GeGLU chains into ROT_OUT epilogue ([#3594](https://github.com/kindlingai/tessera/issues/3594)) ([1737645](https://github.com/kindlingai/tessera/commit/17376459ffeb6e4731609401ef69c951fc2a86bf))
* **tasks:** bin-pack ragged CPU embedding waves in Embedder ([#3593](https://github.com/kindlingai/tessera/issues/3593)) ([5db46c1](https://github.com/kindlingai/tessera/commit/5db46c18bd769eb7d6d02c9efcfdb48ac7115fdd))
* **tasks:** enable sm_121 int8 trellis activations by default for GPU embedders ([#3590](https://github.com/kindlingai/tessera/issues/3590)) ([ee1538d](https://github.com/kindlingai/tessera/commit/ee1538d76b3b0429b2832adb745b86664d1b7d0e))

## [0.8.5](https://github.com/kindlingai/tessera/compare/v0.8.4...v0.8.5) (2026-12-17)


### Bug Fixes

* **intel-attention:** switch qsa parity fibers with setjmp so qsa_intel_cpu_parity stays under the timeout ([#3570](https://github.com/kindlingai/tessera/issues/3570)) ([6e6d2d5](https://github.com/kindlingai/tessera/commit/6e6d2d50b51d6c3f23d85df962a2254d89061b45))


### Performance

* **cpu:** add fused pmul1x-f16 trellis A8 INT8 GEMM rule ([#3544](https://github.com/kindlingai/tessera/issues/3544)) ([9ce624d](https://github.com/kindlingai/tessera/commit/9ce624d1f8c4f334945278c0cabfc009ea4eb727))
* **cpu:** add GEMM-tiled FlashAttention CPU rule ([#3553](https://github.com/kindlingai/tessera/issues/3553)) ([9a726e5](https://github.com/kindlingai/tessera/commit/9a726e51e809936b861f04473db5720e1da01f8f))
* **cpu:** add native SIMD RMSNorm, add+RMSNorm, and RoPE rules ([#3551](https://github.com/kindlingai/tessera/issues/3551)) ([6a78385](https://github.com/kindlingai/tessera/commit/6a783852242a2592a11f89611ffbfcedc1316e56))
* **cpu:** add SIMD CPU Hadamard and scaled Hadamard rules ([#3534](https://github.com/kindlingai/tessera/issues/3534)) ([cba649a](https://github.com/kindlingai/tessera/commit/cba649a31c68d2b568fa7fc789b3d39b020b1ff9))
* **cpu:** vectorize x86_64 attention dot/accum and SIMD softmax ([#3545](https://github.com/kindlingai/tessera/issues/3545)) ([f66e950](https://github.com/kindlingai/tessera/commit/f66e950a6eb64908f2e7a78e2961fd0ceb76b230))
* **cuda-attention:** add block_keys knob to flash_mma512 and default to 32 on sm_120/sm_121 ([#3566](https://github.com/kindlingai/tessera/issues/3566)) ([514d8d4](https://github.com/kindlingai/tessera/commit/514d8d4cf3d2967333b5fa15e6ca52886ea2bf07))
* **cuda-attention:** add split-D tensor-core flash_mma256 for D=256 attention ([#3532](https://github.com/kindlingai/tessera/issues/3532)) ([7d64163](https://github.com/kindlingai/tessera/commit/7d641630c84c7919eb649953456ac1b358d7cef4))
* **cuda-attention:** add vectorized multi-head in-place norm_rope_cuda kernel ([#3563](https://github.com/kindlingai/tessera/issues/3563)) ([3a40b74](https://github.com/kindlingai/tessera/commit/3a40b74696ee8c3abeac994d92400b65a03ecd49))
* **cuda-kernels:** fuse pre-scale, RMSNorm, residual add, and scalar multiply ([#3550](https://github.com/kindlingai/tessera/issues/3550)) ([b6513e6](https://github.com/kindlingai/tessera/commit/b6513e6c85599e0ec2a936a93b33b2c66f06177f))
* **cuda-rocm-trellis:** fuse GeGLU into 64-row ROCm trellis prep ([#3549](https://github.com/kindlingai/tessera/issues/3549)) ([57fe5a1](https://github.com/kindlingai/tessera/commit/57fe5a1aa316528fddabdc0a5d95319397b1a962))
* **cuda-rocm-trellis:** swizzle ROCm prefill w_lds, pipeline x loads, and tune gfx1151 tile ([#3554](https://github.com/kindlingai/tessera/issues/3554)) ([1b6e289](https://github.com/kindlingai/tessera/commit/1b6e28922d1a0b3e9be481a5706a9f00e33420e4))
* **cuda-trellis-a8:** single-pass token-scale prep, 8-row block prep, and full-tile stream ([#3537](https://github.com/kindlingai/tessera/issues/3537)) ([734a1c1](https://github.com/kindlingai/tessera/commit/734a1c1d46450c02bd51526f53487b00f6dab62d))
* **cuda-trellis:** add out_stream_mb knob for dense prefill streaming stores ([#3565](https://github.com/kindlingai/tessera/issues/3565)) ([36cc221](https://github.com/kindlingai/tessera/commit/36cc2212b042d66d697198029515ed570a11a5d3))
* **cuda-trellis:** fold split-K flag into shared union and downshift small-M tile on sm_121 ([#3556](https://github.com/kindlingai/tessera/issues/3556)) ([f4c68fc](https://github.com/kindlingai/tessera/commit/f4c68fc1c0a6ac7e09a9a71326feabe060243f73))
* **linear:** fold the HyperConn norm's MXFP8 prep into the norm at prefill ([#2087](https://github.com/kindlingai/tessera/issues/2087)) ([20c42b3](https://github.com/kindlingai/tessera/commit/20c42b30296918ff2dbb3bd5e6f6a2e246367f66))
* **metal-kernels:** add D=256/512 and exact f32 flash_metal ([#3531](https://github.com/kindlingai/tessera/issues/3531)) ([189c8a4](https://github.com/kindlingai/tessera/commit/189c8a42d8634ddbbcb3c2a2afcd51127e4ab8a7))
* **metal-kernels:** add vectorized width=512 norm_rope_metal ([#3540](https://github.com/kindlingai/tessera/issues/3540)) ([19d0890](https://github.com/kindlingai/tessera/commit/19d0890af675f1637a57933923351b809ba6f046))
* **metal-kernels:** fuse pre-scale, RMSNorm, residual add, and scalar multiply ([#3557](https://github.com/kindlingai/tessera/issues/3557)) ([4944643](https://github.com/kindlingai/tessera/commit/4944643a8f7e9ee2c333cd7163159e7da4bc4841))
* **metal-linear:** fuse GeGLU-tanh into trellis prefill turn-in ([#3548](https://github.com/kindlingai/tessera/issues/3548)) ([9c897d2](https://github.com/kindlingai/tessera/commit/9c897d2c20e3c5ef0c9c451c6e5ee42367ae45da))
* **metal-linear:** generalize trellis prefill split-K, pf16 batching, and pf64 K-chunking ([#3546](https://github.com/kindlingai/tessera/issues/3546)) ([c0db4fc](https://github.com/kindlingai/tessera/commit/c0db4fc2433a66fad89bcfce634bb043da1bf5a6))
* **rocm-kernels:** add split-D D=256 BF16 WMMA attention to rocm_flash_mma ([#3536](https://github.com/kindlingai/tessera/issues/3536)) ([814dd58](https://github.com/kindlingai/tessera/commit/814dd58a21d6353b632147bce080508dc4485331))
* **rocm-kernels:** add vectorized Wave32 fused norm-RoPE kernel ([#3567](https://github.com/kindlingai/tessera/issues/3567)) ([3b2f37b](https://github.com/kindlingai/tessera/commit/3b2f37b6597927ad7067e36109e096c65754638a))
* **rocm-kernels:** fuse pre-scale, RMSNorm, residual add, and scalar multiply ([#3562](https://github.com/kindlingai/tessera/issues/3562)) ([0f72041](https://github.com/kindlingai/tessera/commit/0f7204193af121a09e2fb2cfaf9e2e3a6f7511df))
* **rocm-kernels:** vectorize flash_mma staging, eliminate V bank conflicts, and enable D=512 BK=32 ([#3559](https://github.com/kindlingai/tessera/issues/3559)) ([adb7f95](https://github.com/kindlingai/tessera/commit/adb7f95aec3a0ff58bcd3ee9acbd1f2eed02f6cb))
* **tasks,serve:** default GPU embedder lowering to bf16 and forward Lower ([#3535](https://github.com/kindlingai/tessera/issues/3535)) ([ccac549](https://github.com/kindlingai/tessera/commit/ccac549abef6bc2d97246e552b7b1fbbfe3d9199))

## [0.8.4](https://github.com/kindlingai/tessera/compare/v0.8.3...v0.8.4) (2026-12-17)


### Features

* **bounded-kv,recall:** add QSA dense-frame override and document-centered MMR recall ([#3475](https://github.com/kindlingai/tessera/issues/3475)) ([e541c15](https://github.com/kindlingai/tessera/commit/e541c15aae907a25b1d32c38791fa204435f7dab))
* **bundle-core:** accept q8_0 in --weight-dtype load-time repacking ([#3491](https://github.com/kindlingai/tessera/issues/3491)) ([bd88424](https://github.com/kindlingai/tessera/commit/bd8842495c24f1ade593ef6c50671bf9e8c06fef))
* **cuda-head:** exact-seed floor and certified T&gt;0 screened sampling ([#2112](https://github.com/kindlingai/tessera/issues/2112)) ([8327bd5](https://github.com/kindlingai/tessera/commit/8327bd581ddc238fca19e264e05f5a9b014fe6a3))
* **device-linear:** add CUDA GEMV and GEMM kernels for ROCmFPX ([#3514](https://github.com/kindlingai/tessera/issues/3514)) ([0ef3546](https://github.com/kindlingai/tessera/commit/0ef3546914b66977d9c274579007399f602776aa))
* **docker:** add the Intel Level Zero stack to the amd64 dev image ([#3510](https://github.com/kindlingai/tessera/issues/3510)) ([e453fd2](https://github.com/kindlingai/tessera/commit/e453fd2d8dcd162f58cc57cee9e63ee049cf9662))
* **docker:** add the ROCm SDK and profilers to the amd64 dev image ([#3507](https://github.com/kindlingai/tessera/issues/3507)) ([5b99298](https://github.com/kindlingai/tessera/commit/5b99298ee78e7fcd32b7b28190155f54da80c353))
* **metal-linear:** add Metal block, GEMM, and MoE kernels for ROCmFPX ([#3516](https://github.com/kindlingai/tessera/issues/3516)) ([d07e824](https://github.com/kindlingai/tessera/commit/d07e8245f8e407dcd5d66ee4ab6c261d08a6c92f))
* **recall:** add budget-gated MMR stop and system/tool-schema overflow recall ([#3526](https://github.com/kindlingai/tessera/issues/3526)) ([79211e1](https://github.com/kindlingai/tessera/commit/79211e194e471782e5077667ce461d2ac25709e9))
* **recipe,command:** resolve schema v2 recipes, overlays, and machine classes ([#3476](https://github.com/kindlingai/tessera/issues/3476)) ([332f897](https://github.com/kindlingai/tessera/commit/332f8975d2f3f865ccbafe9cbde578f3164b71b2))
* **rocmfpx:** add rocmfp4, rocmfp4_fast, and rocmfp2 storage, GGUF, and repacking ([#3508](https://github.com/kindlingai/tessera/issues/3508)) ([fc125f6](https://github.com/kindlingai/tessera/commit/fc125f66d71134246a8e343dabc77856a622c44f))


### Bug Fixes

* **chat:** preserve multi-part text messages per template role ([#3455](https://github.com/kindlingai/tessera/issues/3455)) ([370fd92](https://github.com/kindlingai/tessera/commit/370fd921d6e8b8e9f868697eeb4b2944e4f25e1d))
* **ci:** restrict conflict notices to pull request events ([#3460](https://github.com/kindlingai/tessera/issues/3460)) ([fa897eb](https://github.com/kindlingai/tessera/commit/fa897ebb60b59a538403a65b902798580209b2c6))
* **engine:** keep sharded TP host KV pools private per rank ([#3448](https://github.com/kindlingai/tessera/issues/3448)) ([5a3eed9](https://github.com/kindlingai/tessera/commit/5a3eed916a00bcf7f8408400ef98da081dcaa646))
* **graph:** keep post-output sharding collectives outside named composites ([#3104](https://github.com/kindlingai/tessera/issues/3104)) ([6a5d43a](https://github.com/kindlingai/tessera/commit/6a5d43a1e62ce1dc8d6962b1411ded4df64c8d69))
* **http,routes,engine:** cancel prompt processing on client disconnect ([#3459](https://github.com/kindlingai/tessera/issues/3459)) ([7bab54d](https://github.com/kindlingai/tessera/commit/7bab54d45965ca77b364d4943e74c5610ed6acbd))
* **metal-linear:** import names! instead of extern crate for publish rewrite ([#3499](https://github.com/kindlingai/tessera/issues/3499)) ([36622d6](https://github.com/kindlingai/tessera/commit/36622d68221d26174d9531f4bbd5641c3f275f2e))
* **run-device:** evict graphs before in-place kept buffer replacement ([#3451](https://github.com/kindlingai/tessera/issues/3451)) ([d322f3a](https://github.com/kindlingai/tessera/commit/d322f3a06771140a272c95373dbb8a84c7ef6b7c))
* **tasks:** check decode and prefill rows when tune lowers both phases ([#3502](https://github.com/kindlingai/tessera/issues/3502)) ([d3e044d](https://github.com/kindlingai/tessera/commit/d3e044d7c6ddaeb059c9843f793e8d0392bc5231))
* **tasks:** count buffered text steps in the live token count ([#3489](https://github.com/kindlingai/tessera/issues/3489)) ([86e1538](https://github.com/kindlingai/tessera/commit/86e1538a8fac764f85f8bf67bb6be2d816f80b95))
* **tasks:** honour normalize false for text-only embedders ([#3462](https://github.com/kindlingai/tessera/issues/3462)) ([6861e65](https://github.com/kindlingai/tessera/commit/6861e65ba0dae18e9d8ee5847966510757ce9158))
* **tasks:** name the penalty a guided-only refusal points at ([#3474](https://github.com/kindlingai/tessera/issues/3474)) ([f1f52be](https://github.com/kindlingai/tessera/commit/f1f52bed94efe7bc3de9590a371733477e22680e))
* **tasks:** refuse zero steps and text rows in the klein pipeline ([#3454](https://github.com/kindlingai/tessera/issues/3454)) ([9be09d6](https://github.com/kindlingai/tessera/commit/9be09d676ff5deaab5bb2c016dd5ed4107f89913))


### Performance

* **clef:** bucket schema head dimensions with exact prefix attention ([#3505](https://github.com/kindlingai/tessera/issues/3505)) ([36eb0e6](https://github.com/kindlingai/tessera/commit/36eb0e617dcaf906bce0689a08a897e350994109))
* **cuda-kernels:** specialize rocm_hc_post threads, pipelining, and streaming ([#3478](https://github.com/kindlingai/tessera/issues/3478)) ([4a96063](https://github.com/kindlingai/tessera/commit/4a96063a1cbc5137130119efecd4fd597a094c70))
* **cuda-kernels:** stream hn loads and fast sigmoid in rocm_hc_up_mix ([#3471](https://github.com/kindlingai/tessera/issues/3471)) ([5d17bbf](https://github.com/kindlingai/tessera/commit/5d17bbf3a1dedb2e2e2cd903c864f49408f14422))
* **cuda-rocm-attention:** fuse dec_step_global and raise gfx1151 sunk_gc=8 and split cap ([#3456](https://github.com/kindlingai/tessera/issues/3456)) ([8142a53](https://github.com/kindlingai/tessera/commit/8142a53c8bf03a701130c9ec9aae5bb62f665d26))
* **dflash:** allow bf16-to-f32 widening in bridge gather matchers ([#3453](https://github.com/kindlingai/tessera/issues/3453)) ([3cddcfe](https://github.com/kindlingai/tessera/commit/3cddcfe8fd0aba466fcec14d61c72dab16950412))
* **intel-attention:** Intel QSA block score and select for prefill ([#3465](https://github.com/kindlingai/tessera/issues/3465)) ([1db407d](https://github.com/kindlingai/tessera/commit/1db407d6baeb01bd6ca1a65cee706880366c1980))
* **models-core:** replicate small KFly bridge weights across TP ranks ([#3452](https://github.com/kindlingai/tessera/issues/3452)) ([30827db](https://github.com/kindlingai/tessera/commit/30827db135f67c25d218c78cfde2bd25168e22e7))
* **rocm-linear:** add int8 A8 WMMA path for ROCm picked trellis prefill ([#3509](https://github.com/kindlingai/tessera/issues/3509)) ([35a1f0d](https://github.com/kindlingai/tessera/commit/35a1f0d92b0c1a4eb6c92b16d5a7f56ce1b6bdff))
* **rocm-linear:** add native BF16 I/O for Q8_0 WMMA GEMM ([#3500](https://github.com/kindlingai/tessera/issues/3500)) ([b548a62](https://github.com/kindlingai/tessera/commit/b548a62449d06293b5953e70fd57a22167c7bb0a))
* **rocm-linear:** fuse atomic Mix into ROCm picked trellis prefill ([#3494](https://github.com/kindlingai/tessera/issues/3494)) ([4e125ef](https://github.com/kindlingai/tessera/commit/4e125ef00c4ccc1101c58381b53d9eace9534566))
* **rocm-linear:** fuse gate and up activation prep into rocm_pick_prep_pair ([#3469](https://github.com/kindlingai/tessera/issues/3469)) ([31dbd4d](https://github.com/kindlingai/tessera/commit/31dbd4d5cb070c076fc042a6778414c254dcf712))
* **rocm-linear:** fuse norm_gate and ab into rocm_delta_wy128 ([#3504](https://github.com/kindlingai/tessera/issues/3504)) ([b026b76](https://github.com/kindlingai/tessera/commit/b026b76d63d2483b7351c9add35d7893f9736ad4))
* **rocm-linear:** lift gfx1151 A8 picked prefill to 2 WG/CU with paired subtiles ([#3523](https://github.com/kindlingai/tessera/issues/3523)) ([e9daa16](https://github.com/kindlingai/tessera/commit/e9daa16868eeb5a433dd294c4341a7dc995c6e51))
* **rocm-linear:** raise Q8_0 and MXFP8 bm=16 split-K cap for narrow N ([#3447](https://github.com/kindlingai/tessera/issues/3447)) ([f23ccca](https://github.com/kindlingai/tessera/commit/f23cccaea617709552488d370782d22ff33338a9))
* **rocm-linear:** support k4p5 pmul1x-f16 in ROCm picked MoE kernels ([#3479](https://github.com/kindlingai/tessera/issues/3479)) ([5083046](https://github.com/kindlingai/tessera/commit/5083046854363e5373e576a24fa146180dd619fa))
* **rocm-linear:** tune gfx1151 BF16 prefill tile and split-K knobs ([#3472](https://github.com/kindlingai/tessera/issues/3472)) ([5c1a6c8](https://github.com/kindlingai/tessera/commit/5c1a6c8eaa48a78674edfd2feefe810ed114b676))
* **rocm-linear:** unroll rocm_mm_reduce, skip plain modulo, and size small CTAs ([#3492](https://github.com/kindlingai/tessera/issues/3492)) ([f5d777c](https://github.com/kindlingai/tessera/commit/f5d777ca8278305ce627bfaa4f3e88c79169103c))
* **rules:** add BF16 I/O, DPP unpacking, and 2-WG occupancy to ROCm Q8_0 prefill ([#3521](https://github.com/kindlingai/tessera/issues/3521)) ([4f8e8ff](https://github.com/kindlingai/tessera/commit/4f8e8ff32f6da52344c288875f2dc41387f3d50b))
* **rules:** add fused split-K to ROCm narrow BF16 multi-output GEMV ([#3464](https://github.com/kindlingai/tessera/issues/3464)) ([22812c6](https://github.com/kindlingai/tessera/commit/22812c64e73bbd178388ca704501098d08e25153))
* **rules:** add multi-output ROCm BF16 prefill WMMA GEMM ([#3482](https://github.com/kindlingai/tessera/issues/3482)) ([c53bae7](https://github.com/kindlingai/tessera/commit/c53bae745881837514e1957248ec078b447846d8))
* **rules:** coalesce 4-lane aligned Q8_0 weight loads in rocm_q8_pf ([#3501](https://github.com/kindlingai/tessera/issues/3501)) ([7698d6e](https://github.com/kindlingai/tessera/commit/7698d6e62af2a64e7bbfa6d7c6fc60b0eaa4f59c))
* **serve:** default Clef-2 GPU backbone compute to bf16 ([#3473](https://github.com/kindlingai/tessera/issues/3473)) ([647c7cf](https://github.com/kindlingai/tessera/commit/647c7cf7cbb338d12c9751518c2251d7a619f6e9))
* **speculate:** reuse kept prefixes on the single-slot DFlash path ([#2829](https://github.com/kindlingai/tessera/issues/2829)) ([1f810ba](https://github.com/kindlingai/tessera/commit/1f810bab6c66fa7b1a3ee4a703f5e24c75082a75))

## [0.8.3](https://github.com/kindlingai/tessera/compare/v0.8.2...v0.8.3) (2026-12-16)


### Features

* **clef:** add Clef-2 request, queue, and batch metrics ([#3438](https://github.com/kindlingai/tessera/issues/3438)) ([d53d79c](https://github.com/kindlingai/tessera/commit/d53d79ca79e020ea006d72220f4267a7c14b84ff))
* **cuda-attention:** add CUDA Tensor-Core tree-verify group indexer ([#3373](https://github.com/kindlingai/tessera/issues/3373)) ([771c567](https://github.com/kindlingai/tessera/commit/771c56765695733dfc36ea73ca56d4af1d605f9d))
* **cuda-relu2:** add direct-L2 mx8_f16 MXFP8 prefill for pmul1x-f16 and mul1-f16 ([#3123](https://github.com/kindlingai/tessera/issues/3123)) ([64b2328](https://github.com/kindlingai/tessera/commit/64b23287aa4eaf783e5089fc25226338245edc22))
* **engine,hooks:** add scheduler metrics and fix KV and command gauges ([#3437](https://github.com/kindlingai/tessera/issues/3437)) ([210702c](https://github.com/kindlingai/tessera/commit/210702c5f20d2f097028076fe17bf8981ec82104))
* **engine,speculate:** support stateful tree-verify peek, commit_rows, and TreeParents ([#3367](https://github.com/kindlingai/tessera/issues/3367)) ([8a63d15](https://github.com/kindlingai/tessera/commit/8a63d15a14aeff5057d3512abf47df730427aedc))
* **glm53f:** enable stateful KDA+DSA tree-verify wiring and parity tests ([#3376](https://github.com/kindlingai/tessera/issues/3376)) ([b2b12a9](https://github.com/kindlingai/tessera/commit/b2b12a988144fb17c6641aba33415ebb6955dfb7))
* **http,routes:** add HTTP latency, API error, and generation timing metrics ([#3433](https://github.com/kindlingai/tessera/issues/3433)) ([f41cae8](https://github.com/kindlingai/tessera/commit/f41cae8a6d1e219e3a596ca3c9726d9f72bce37c))
* **ir:** add tree-verify mode to Op::GroupIndex and reference interpreter ([#3365](https://github.com/kindlingai/tessera/issues/3365)) ([585b7c0](https://github.com/kindlingai/tessera/commit/585b7c0c1bb626b888db6f2beed9b2c06fbd2d7e))
* **recipe:** add schema v2 JS resolver and QuickJS conformance vectors ([#3435](https://github.com/kindlingai/tessera/issues/3435)) ([3a55902](https://github.com/kindlingai/tessera/commit/3a55902d0a406dc102e027c4ecba7ce09e419d6e))
* **rope:** apply yarn and llama3 rope scaling from host tables ([#3407](https://github.com/kindlingai/tessera/issues/3407)) ([13d7aa8](https://github.com/kindlingai/tessera/commit/13d7aa87d5b8ee6a01e54d18bec22f48397788db))
* **routes,command,release:** export routes, backends, and recipe allowlists in cli.json ([#3443](https://github.com/kindlingai/tessera/issues/3443)) ([576626d](https://github.com/kindlingai/tessera/commit/576626dfd9573b7f2e19b4463229c45766ee3e30))
* **serve,engine:** support /v1/completions echo and prompt_logprobs ([#3279](https://github.com/kindlingai/tessera/issues/3279)) ([6671fd6](https://github.com/kindlingai/tessera/commit/6671fd614ba2cda055e091d5e746c5571f3eef30))
* **tasks,speech,video:** add non-generation task metrics ([#3436](https://github.com/kindlingai/tessera/issues/3436)) ([63b0cc4](https://github.com/kindlingai/tessera/commit/63b0cc412823b58b0b20032c8ccbfa8754a4e198))
* **tree-attn:** add portable CPU/GPU tree-verify group indexer rules ([#3371](https://github.com/kindlingai/tessera/issues/3371)) ([8ea93ae](https://github.com/kindlingai/tessera/commit/8ea93ae05a6eb117cc288c4d8500611407367982))
* **tree-kda:** lift tree width to 64 nodes and add portable GPU rules ([#3357](https://github.com/kindlingai/tessera/issues/3357)) ([b16deab](https://github.com/kindlingai/tessera/commit/b16deab40873c67c7d3456f8401a1b5fccd01329))


### Bug Fixes

* **cuda-attention:** resolve cuda_delta_dec_fast knobs at plan Rows ([#3352](https://github.com/kindlingai/tessera/issues/3352)) ([49e8ac4](https://github.com/kindlingai/tessera/commit/49e8ac43dc28ab7197e018de9d7757563fce9810))
* **cuda-relu2:** add a knob for the ReLU^2 decode handoff bound ([#3355](https://github.com/kindlingai/tessera/issues/3355)) ([243843d](https://github.com/kindlingai/tessera/commit/243843db6b33e770535f08b4715288ee8d97f54c))
* **engine:** replay host-tier KV moves across TP ranks ([#3418](https://github.com/kindlingai/tessera/issues/3418)) ([2bbe6ed](https://github.com/kindlingai/tessera/commit/2bbe6ed99c9dd8e09744a7bbdd867aeb052054b1))
* **metal-linear:** keep NaN in the mm_metal and kv bf16 stores ([#3440](https://github.com/kindlingai/tessera/issues/3440)) ([e4a6e4d](https://github.com/kindlingai/tessera/commit/e4a6e4df6c1c3e6fe2507c84cb762becacee08de))
* **moe:** refuse rope scaling the mla graph cannot apply ([#3403](https://github.com/kindlingai/tessera/issues/3403)) ([7391e9a](https://github.com/kindlingai/tessera/commit/7391e9aab06c2f08d975b682648674638d9ff176))
* **rocm-linear:** pass o_acc by array reference in listed_grp_tile ([#3441](https://github.com/kindlingai/tessera/issues/3441)) ([bd47594](https://github.com/kindlingai/tessera/commit/bd47594142e4673535af22782c827e5f07fd9e93))
* **run,lower,platform,speculate,arx:** bound unified-memory caches and reclaim host/ARX memory ([#3375](https://github.com/kindlingai/tessera/issues/3375)) ([3a37bbb](https://github.com/kindlingai/tessera/commit/3a37bbbda6af5ced1f477f6e8912d35ab00725c7))
* **run:** forward has_state_snap through Rank ([#3416](https://github.com/kindlingai/tessera/issues/3416)) ([db182c6](https://github.com/kindlingai/tessera/commit/db182c65efcda2a380c16a2b78b4cc66115b1ffd))
* **serve:** agree speculative KV store startup across TP ranks ([#3425](https://github.com/kindlingai/tessera/issues/3425)) ([cbaca25](https://github.com/kindlingai/tessera/commit/cbaca2571bd7c33b1619cea902a32988417f3d07))
* **tasks:** fail queued embed jobs when the batch worker panics ([#3439](https://github.com/kindlingai/tessera/issues/3439)) ([980752d](https://github.com/kindlingai/tessera/commit/980752dea854b6dd31b4809463cfec0203697ae4))
* **tern:** sum all API route counters and show histograms ([#3432](https://github.com/kindlingai/tessera/issues/3432)) ([31e9317](https://github.com/kindlingai/tessera/commit/31e931773e194aa68b3786f24d5091ca7ae22e31))


### Performance

* **comm,device-grid:** keep RDMA control under GPU grids, tune arx_sum GB10 defaults, harden stop & Sockets ([#3326](https://github.com/kindlingai/tessera/issues/3326)) ([1e0b532](https://github.com/kindlingai/tessera/commit/1e0b532fbf71384ef0e15fbe01d40fb8896fef69))
* **cuda-kernels:** add native Q8_0 support to rocm_hc_up_mix ([#3399](https://github.com/kindlingai/tessera/issues/3399)) ([4a11e41](https://github.com/kindlingai/tessera/commit/4a11e4192a5cfbfe8f3e488c452dd1088608c47e))
* **cuda-kernels:** optimize gfx12 rocm_hc_up_mix decode and prefill ([#3114](https://github.com/kindlingai/tessera/issues/3114)) ([cd9118e](https://github.com/kindlingai/tessera/commit/cd9118e5f018ec923a340562827eb35aa984cbff))
* **engine,speculate:** warm deep contexts and sampled drafter plans in parallel ([#3368](https://github.com/kindlingai/tessera/issues/3368)) ([716e95f](https://github.com/kindlingai/tessera/commit/716e95ff061d1048967258bc9e7902948313b57d))
* **intel-trellis:** stripe multi-row dense decode like one row ([#3417](https://github.com/kindlingai/tessera/issues/3417)) ([61ae3e5](https://github.com/kindlingai/tessera/commit/61ae3e5f517b1b99189fe05f2bc8204de45feb9a))
* **ple,kv:** add Linux io_uring batched reader for PLE span lookups ([#3431](https://github.com/kindlingai/tessera/issues/3431)) ([f5e8a4f](https://github.com/kindlingai/tessera/commit/f5e8a4fac2d6086ff7080cff4f2dcdbe16a1b72f))
* **rocm-attention:** vectorize and pipeline gfx12 int4_g32 KV block staging in listed and sunk attention ([#3112](https://github.com/kindlingai/tessera/issues/3112)) ([a308cff](https://github.com/kindlingai/tessera/commit/a308cfffad2a8841ef3639ec947f3df3887c79dc))
* **rocm-kernels:** specialize multi-row rocm_route_gemv and run SwiGLU in parallel ([#3408](https://github.com/kindlingai/tessera/issues/3408)) ([5ef9c03](https://github.com/kindlingai/tessera/commit/5ef9c03e21e5697888cc4bc32a414504b337476b))
* **rocm-linear,rules:** optimize gfx12 small-M BF16 matmuls (mv8/mv8_w8 and 2-col narrow multi) ([#3111](https://github.com/kindlingai/tessera/issues/3111)) ([b5939f9](https://github.com/kindlingai/tessera/commit/b5939f9359497a4dfdc7cb44ee020229b1acf4e6))
* **rocm-linear:** add 64-V-col rocm_delta_wy64 on gfx12 to fill all 64 CUs ([#3118](https://github.com/kindlingai/tessera/issues/3118)) ([52797ce](https://github.com/kindlingai/tessera/commit/52797ce2795d6ea55e9958d4c57935985a7c9d4b))
* **rocm-linear:** add dedicated pmul1x-f16 MoE entries and grouped prefill prefetch ([#3396](https://github.com/kindlingai/tessera/issues/3396)) ([663dd79](https://github.com/kindlingai/tessera/commit/663dd79dc2b78e5b32e3a323cff9ae35d11a18bc))
* **rocm-linear:** add native q8_0 GEMV and FP16-WMMA GEMM kernels ([#3394](https://github.com/kindlingai/tessera/issues/3394)) ([f2c067b](https://github.com/kindlingai/tessera/commit/f2c067beafffddf623ef14631b9a1d60312f8b18))
* **rocm-linear:** enable rocm_mm_bf16_mv8 for k&lt;=1024 on gfx11 ([#3427](https://github.com/kindlingai/tessera/issues/3427)) ([a3532a7](https://github.com/kindlingai/tessera/commit/a3532a7b6c01040f5576681cac227f2acbecbad1))
* **rocm-linear:** fuse multi-row decode conv into rocm_delta_conv128 ([#3422](https://github.com/kindlingai/tessera/issues/3422)) ([32f76ce](https://github.com/kindlingai/tessera/commit/32f76ce676b75cae16c000b5ad90fa4cdb0150ca))
* **rocm-linear:** pipeline gfx12 Trellis FP8 prefill, direct-LDS decode, and rocm_pick_prep ([#3110](https://github.com/kindlingai/tessera/issues/3110)) ([a050080](https://github.com/kindlingai/tessera/commit/a0500808beee52d58503b0c4c2d56b240c1f5d0d))
* **rocm-linear:** prefetch row-tile groups in trellis prefill at every tile size ([#3388](https://github.com/kindlingai/tessera/issues/3388)) ([a46db88](https://github.com/kindlingai/tessera/commit/a46db88780278034372ade176bfa7135eca1ea02))
* **rocm:** add r16x16 WMMA Q8_0 decode kernel for rocm_hc_up_mix ([#3434](https://github.com/kindlingai/tessera/issues/3434)) ([cfb9b10](https://github.com/kindlingai/tessera/commit/cfb9b10175eb52460ca5d53804d6a754c6f0d75a))
* **rocm:** add r16x64 and r16x32 multi-output Q8_0 WMMA decode kernels ([#3430](https://github.com/kindlingai/tessera/issues/3430)) ([1bb96dc](https://github.com/kindlingai/tessera/commit/1bb96dc2d98a3abf34cb0e003268fb4faf3a6b70))
* **rocm:** fuse multi-output Q8_0 prefill WMMA GEMMs ([#3421](https://github.com/kindlingai/tessera/issues/3421)) ([eefb160](https://github.com/kindlingai/tessera/commit/eefb1600c853bb2b4385bf9ac3690baa5ac5bb58))
* **rocm:** nontemporal stores and flag specialization in hc_post ([#3410](https://github.com/kindlingai/tessera/issues/3410)) ([0b7554b](https://github.com/kindlingai/tessera/commit/0b7554b7aeac05fc34879609c575a27cccac9d17))
* **rocm:** stage activations in LDS for narrow Q8_0 multi-row decode ([#3414](https://github.com/kindlingai/tessera/issues/3414)) ([409ac2d](https://github.com/kindlingai/tessera/commit/409ac2de70099872bcab282fe98d13e6036a0154))
* **rocm:** stage activations in LDS for wide m=2 Q8_0 multi-output decode ([#3426](https://github.com/kindlingai/tessera/issues/3426)) ([b12ce6a](https://github.com/kindlingai/tessera/commit/b12ce6abed5604960e6d10f872ff0b95bb661b48))
* **rocm:** use packed v_perm magic-bias Q8_0 dequant in rocm_mm ([#3413](https://github.com/kindlingai/tessera/issues/3413)) ([fbd1c20](https://github.com/kindlingai/tessera/commit/fbd1c209bf9470263199e20128e6ab4dc303e785))
* **rules:** add rocm_q8_multi fused Q8_0 decode GEMV ([#3402](https://github.com/kindlingai/tessera/issues/3402)) ([be34ab5](https://github.com/kindlingai/tessera/commit/be34ab5c6d03ec5903e5597b377510e3cf214825))
* **rules:** add rocm_q8_pf BN=256 narrow-N Q8_0 prefill WMMA kernel ([#3409](https://github.com/kindlingai/tessera/issues/3409)) ([3526981](https://github.com/kindlingai/tessera/commit/3526981c0e4838550506965d1beadc2b60728b2d))

## [0.8.2](https://github.com/kindlingai/tessera/compare/v0.8.1...v0.8.2) (2026-12-16)


### Features

* **metal-linear:** add knob-gated int8 activation prefill for pmul1x-f16 on Metal 4 tensor ops ([#3050](https://github.com/kindlingai/tessera/issues/3050)) ([575ddf7](https://github.com/kindlingai/tessera/commit/575ddf73e3a9cddb6d768845785bd87d49a00a92))
* **speculate,serve:** support guided decoding over ranked speculative decoding ([#3348](https://github.com/kindlingai/tessera/issues/3348)) ([57ed181](https://github.com/kindlingai/tessera/commit/57ed181f380e399621175c487de734bb5d033e84))


### Bug Fixes

* **checkpoint:** compose sign-flip vocab overrides with manifest overlays ([#3344](https://github.com/kindlingai/tessera/issues/3344)) ([1aee761](https://github.com/kindlingai/tessera/commit/1aee76118144e95a6905034370dad89b8c112496))
* **cuda-trellis-a8:** report A8 entry names, check dense A8 on sm_86, and keep A8 when MXFP8 can't serve the width ([#3054](https://github.com/kindlingai/tessera/issues/3054)) ([47ba65a](https://github.com/kindlingai/tessera/commit/47ba65a2d260b4c865474b39fd8e2a9ecc965774))
* **host:** gather helpers once per form in helpers_read_exact_bytes ([#3350](https://github.com/kindlingai/tessera/issues/3350)) ([574af00](https://github.com/kindlingai/tessera/commit/574af00185584c0dabceb9e5090e5f3300bf9d32))
* **recipe:** lease, renew, and release model-loader requests ([#3343](https://github.com/kindlingai/tessera/issues/3343)) ([d615350](https://github.com/kindlingai/tessera/commit/d615350e419e9cdae09914bf772b6bd2d22b945c))
* **routes:** accept numeric strings for thinking_budget ([#3347](https://github.com/kindlingai/tessera/issues/3347)) ([8a336a1](https://github.com/kindlingai/tessera/commit/8a336a1d1379d8eb1ebc05d04a526d75d20d56a7))
* **speech:** read the admitted slot from the trace in sched_flow ([#3349](https://github.com/kindlingai/tessera/issues/3349)) ([36eb6ea](https://github.com/kindlingai/tessera/commit/36eb6ea85ed6bc4019a7c059b53dd550a2ef3dc4))


### Performance

* **cuda-trellis-a8:** stream the int8 K loop and stage block-scale weights in registers ([#3058](https://github.com/kindlingai/tessera/issues/3058)) ([949a598](https://github.com/kindlingai/tessera/commit/949a598ac521868e0325d453343ee65d03660f27))

## [0.8.1](https://github.com/kindlingai/tessera/compare/v0.8.0...v0.8.1) (2026-12-15)


### Features

* **serve:** bind /health early to report model-loader download progress ([#3341](https://github.com/kindlingai/tessera/issues/3341)) ([e89a64b](https://github.com/kindlingai/tessera/commit/e89a64b3d51853a5d07d3b5d2097f6dfcd680208))
* **speculate-tree:** add Pando Gumbel mix, cost pruning, logits trees, and spec:tree_* knobs ([#3324](https://github.com/kindlingai/tessera/issues/3324)) ([47deed0](https://github.com/kindlingai/tessera/commit/47deed0954ca803f26c0c293ebcfb2d40337efb1))
* **tune:** add --events-jsonl streaming, cooperative cancel, and hardware/overlay metadata ([#3334](https://github.com/kindlingai/tessera/issues/3334)) ([c4d9417](https://github.com/kindlingai/tessera/commit/c4d94170fea122f35ffcd669730ed0f2e43c5269))


### Bug Fixes

* **ci:** simplify tessera canary release and promote workflows ([#3332](https://github.com/kindlingai/tessera/issues/3332)) ([7cc9418](https://github.com/kindlingai/tessera/commit/7cc9418114c92c55d77c798e5a61e6bfeeade1e3))
* **intel-linear:** store the indexer's cached block keys in the cache's form ([#3313](https://github.com/kindlingai/tessera/issues/3313)) ([46a69ee](https://github.com/kindlingai/tessera/commit/46a69ee2fc98631524cc96ca8cea17b6ef070fb1))
* **intel-trellis:** pass -fexcess-precision=16 to the narrow sweep only on x86 ([#3336](https://github.com/kindlingai/tessera/issues/3336)) ([f1639ac](https://github.com/kindlingai/tessera/commit/f1639acdcd8c5f41d798a7a9bb544d848a081821))
* **intel-trellis:** switch fold host fibers with setjmp so fold_k3_bits stays under the timeout ([#3340](https://github.com/kindlingai/tessera/issues/3340)) ([8905188](https://github.com/kindlingai/tessera/commit/890518803a10399b91539d7b48c14bed1512ea99))


### Performance

* **cuda-picked:** column-pipeline non-fused cuda_picked_mxfp8_grp4 (grp_rn=4 on sm_121) ([#3315](https://github.com/kindlingai/tessera/issues/3315)) ([c31fa01](https://github.com/kindlingai/tessera/commit/c31fa0174395e79934cb8fd120fafb3b4383f5fb))
* **intel-trellis:** fold same-expert rows of a picked three-bit launch ([#3338](https://github.com/kindlingai/tessera/issues/3338)) ([520c7ca](https://github.com/kindlingai/tessera/commit/520c7ca13a4a601298b4cc73c82f93f27e4cc8fd))
* **intel-trellis:** narrow the picked pair on a single path ([#3333](https://github.com/kindlingai/tessera/issues/3333)) ([cc5dc87](https://github.com/kindlingai/tessera/commit/cc5dc87b7ab91a148b4a306b8b8054d10bc43f26))
* **speculate-guided:** align draft cursor across forced spans ([#3325](https://github.com/kindlingai/tessera/issues/3325)) ([4a0eacf](https://github.com/kindlingai/tessera/commit/4a0eacf72e707d45040f7c19f108a38edc4ae200))

## [0.8.0](https://github.com/kindlingai/tessera/compare/v0.7.7...v0.8.0) (2026-12-15)


### Features

* **asr:** batch compatible Nemotron streaming chunks ([#3223](https://github.com/kindlingai/tessera/issues/3223)) ([5f5bb11](https://github.com/kindlingai/tessera/commit/5f5bb113c01f9e476fc477f0b13d28c4a9951720))
* **asr:** count queue time and streaming chunk deadline misses ([#3215](https://github.com/kindlingai/tessera/issues/3215)) ([0079a21](https://github.com/kindlingai/tessera/commit/0079a21bc7cf87516a55fb43fda5077251f83535))
* **attention:** support per-slot KV logit bias ([#3212](https://github.com/kindlingai/tessera/issues/3212)) ([eb36b53](https://github.com/kindlingai/tessera/commit/eb36b5373c3d9f8b2bd3b6eaffe6192d4622ed90))
* **checkpoint:** load diffusion transformer exlr8 releases ([#3200](https://github.com/kindlingai/tessera/issues/3200)) ([4263092](https://github.com/kindlingai/tessera/commit/4263092ed1fa73b83ee62db4f70ecf1fbf0ce5cd))
* **engine:** compact bounded KV frames with reusable prefixes ([#3221](https://github.com/kindlingai/tessera/issues/3221)) ([a6dedd9](https://github.com/kindlingai/tessera/commit/a6dedd91df0b3082c3dbe3ed24419e0fafd35230))
* **engine:** pin live sequences and rewind speculative turns ([#3222](https://github.com/kindlingai/tessera/issues/3222)) ([e833ead](https://github.com/kindlingai/tessera/commit/e833ead1e3c3728bca5539ed5d93fcd8f13f7a55))
* **eval:** compare full and bounded KV on local models ([#3234](https://github.com/kindlingai/tessera/issues/3234)) ([a2935d6](https://github.com/kindlingai/tessera/commit/a2935d69029657014243cd72af5f2bae02ec63e8))
* **flux3:** add Flux3 transformer graph and bundle arch ([#3173](https://github.com/kindlingai/tessera/issues/3173)) ([9c5d4a4](https://github.com/kindlingai/tessera/commit/9c5d4a4b20acd3106d7923e287bdcb03f6a7bf92))
* **image:** support rectangular aspect ratios for FLUX.2 and FLUX.3 ([#3309](https://github.com/kindlingai/tessera/issues/3309)) ([a635397](https://github.com/kindlingai/tessera/commit/a635397a4ee962af9f5caefad86d58ae4520749d))
* **load:** replay paced audio against realtime WebSockets ([#3217](https://github.com/kindlingai/tessera/issues/3217)) ([296e117](https://github.com/kindlingai/tessera/commit/296e1175bd954bff4c8b0c3999220b4f6174779c))
* **load:** time text-only realtime replies from last voiced audio ([#3228](https://github.com/kindlingai/tessera/issues/3228)) ([73a5b02](https://github.com/kindlingai/tessera/commit/73a5b027fe17778e8c0f11622478ad7703481fe2))
* **mcp:** interactive tune tools with paired ABBA and KL gate ([#3246](https://github.com/kindlingai/tessera/issues/3246)) ([905089d](https://github.com/kindlingai/tessera/commit/905089d41c14b85f9683dee05c4eafb0699149ea))
* **metrics:** expose streaming ASR latency buckets ([#3225](https://github.com/kindlingai/tessera/issues/3225)) ([026e8db](https://github.com/kindlingai/tessera/commit/026e8db60ff4d3e339653c344578a891f9866549))
* **minimax-h3:** add BigVGAN audio decoder ([#3187](https://github.com/kindlingai/tessera/issues/3187)) ([9c30e37](https://github.com/kindlingai/tessera/commit/9c30e37623c8a8ae50168fd6acd8bce7fa0a3f57))
* **minimax-h3:** add MiniMax-H3 DiT and token refiner graph ([#3174](https://github.com/kindlingai/tessera/issues/3174)) ([3c001bf](https://github.com/kindlingai/tessera/commit/3c001bf05c581e6a43d4eb1d051d0a641476e587))
* **minimax-h3:** add pure-ViT video VAE decoder ([#3182](https://github.com/kindlingai/tessera/issues/3182)) ([6d04be6](https://github.com/kindlingai/tessera/commit/6d04be6e94709db6ea0f43625ffad24bd06c7112))
* **minimax-h3:** generate video and sound from a prompt ([#3194](https://github.com/kindlingai/tessera/issues/3194)) ([9d7737a](https://github.com/kindlingai/tessera/commit/9d7737a5459ddd1631313769a37db7e154ce335b))
* **models-encoders,bundle:** add clef-2 joint schema head ([#3179](https://github.com/kindlingai/tessera/issues/3179)) ([fd31cbe](https://github.com/kindlingai/tessera/commit/fd31cbe13cb2d6c6d8285f54c647f5691cfdd61f))
* **qwen-image:** add Qwen-Image-2.1 DiT graph and bundle arch ([#3177](https://github.com/kindlingai/tessera/issues/3177)) ([d7b84c5](https://github.com/kindlingai/tessera/commit/d7b84c542e526903e56e4f2fb3ac4dbd7470064e))
* **qwen-image:** add Qwen-Image-2.1 VAE decoder and bundle arch ([#3185](https://github.com/kindlingai/tessera/issues/3185)) ([c50269e](https://github.com/kindlingai/tessera/commit/c50269e4d801a2e658c5afb2f7569acf7d65d904))
* **qwen-image:** support rectangular aspect ratios ([#3310](https://github.com/kindlingai/tessera/issues/3310)) ([aa6700c](https://github.com/kindlingai/tessera/commit/aa6700ccad8f55cf8518579d2a71457fbe4c3f5d))
* **qwen3-vl:** tap text decoder hidden states ([#3176](https://github.com/kindlingai/tessera/issues/3176)) ([26adad6](https://github.com/kindlingai/tessera/commit/26adad673ed4cbeea00e9a45f5812fe2b95b1901))
* **qwen4:** add hidden-state graph for clef-2 checkpoints ([#3171](https://github.com/kindlingai/tessera/issues/3171)) ([eb574f3](https://github.com/kindlingai/tessera/commit/eb574f3d749f8e445dffe597843dc86ca3b3bb2c))
* **realtime:** handle queued text conversations over WebSocket ([#3220](https://github.com/kindlingai/tessera/issues/3220)) ([9ca68c3](https://github.com/kindlingai/tessera/commit/9ca68c383e501d503746198293a860da41a609f0))
* **realtime:** stream speculative voice replies and honor playback truncation ([#3229](https://github.com/kindlingai/tessera/issues/3229)) ([ec6f289](https://github.com/kindlingai/tessera/commit/ec6f289f179d1c061e09a4eec91617de44a3d5ac))
* **recall:** add nvme/sysmem/gpu tiers, BF16 vector persistence, and continuity parity ([#3292](https://github.com/kindlingai/tessera/issues/3292)) ([32d60a8](https://github.com/kindlingai/tessera/commit/32d60a8dfb5378baadd7e7984973e81498603a32))
* **recipe:** allow pinned live companions and select their manifests ([#3241](https://github.com/kindlingai/tessera/issues/3241)) ([40fcb61](https://github.com/kindlingai/tessera/commit/40fcb61ecb8c4964d43652671d93fcfe46c4da95))
* **recipe:** fetch folders a modular_model_index.json names ([#3180](https://github.com/kindlingai/tessera/issues/3180)) ([b4408ab](https://github.com/kindlingai/tessera/commit/b4408ab64198a06acce93625b9295af77fa2d170))
* **rocm-attention:** support per-slot KV logit bias on ROCm decode and flash ([#3290](https://github.com/kindlingai/tessera/issues/3290)) ([3afa03d](https://github.com/kindlingai/tessera/commit/3afa03d0e10534c31e9f35eb9cdf1efc247c8bce))
* **routes:** advertise conversation support on live model cards ([#3240](https://github.com/kindlingai/tessera/issues/3240)) ([8430912](https://github.com/kindlingai/tessera/commit/8430912818157c485a71aa8d0a2521ed97eef8f0))
* **serve:** add opt-in disk recall with code-aware retrieval ([#3214](https://github.com/kindlingai/tessera/issues/3214)) ([05d1053](https://github.com/kindlingai/tessera/commit/05d105361489bc41a5681d2ba40dd903bdab3f0b))
* **serve:** decide jointly with clef-2 ([#3188](https://github.com/kindlingai/tessera/issues/3188)) ([9b76bd4](https://github.com/kindlingai/tessera/commit/9b76bd42e534f8eecdd7ad087e08154ac3984630))
* **serve:** expose bounded KV budgets for generation and tuning ([#3237](https://github.com/kindlingai/tessera/issues/3237)) ([cbcfc04](https://github.com/kindlingai/tessera/commit/cbcfc040bec563b5eb6c9a4f81693a7f8e05a4e8))
* **serve:** prioritize live speech and batch compatible ASR streams ([#3233](https://github.com/kindlingai/tessera/issues/3233)) ([2c2d2af](https://github.com/kindlingai/tessera/commit/2c2d2af52169ff5e59e94ed795a3804b30468c0f))
* **serve:** size and load a resident live model set ([#3218](https://github.com/kindlingai/tessera/issues/3218)) ([0d386c7](https://github.com/kindlingai/tessera/commit/0d386c7b4e307c4aa9046e99885f9297105d7cad))
* **speech:** keep Drama-3 slot and codec state between clauses ([#3219](https://github.com/kindlingai/tessera/issues/3219)) ([9ca5a94](https://github.com/kindlingai/tessera/commit/9ca5a9430439d26c0640187f46277f0bf64bd163))
* **tasks,serve,recipe:** propagate --manifest to image/video forward pipelines and diffusers downloads ([#3284](https://github.com/kindlingai/tessera/issues/3284)) ([3da5bd7](https://github.com/kindlingai/tessera/commit/3da5bd7ffe8f0a95c01feb43da3cc64238108555))
* **tasks,serve:** add FLUX.3 klein text-to-image pipeline and recipe ([#3183](https://github.com/kindlingai/tessera/issues/3183)) ([cc4624b](https://github.com/kindlingai/tessera/commit/cc4624b488e8f8504a998ebf401ac6bfe05e8394))
* **tasks,serve:** add Qwen-Image-2.1 text-to-image pipeline and recipe ([#3190](https://github.com/kindlingai/tessera/issues/3190)) ([4913bd5](https://github.com/kindlingai/tessera/commit/4913bd5e392666a124e07bb12e91c29a1f6a6a2b))
* **tern,tune:** add live Tern dashboard for tesserax tune ([#3198](https://github.com/kindlingai/tessera/issues/3198)) ([d8a2ede](https://github.com/kindlingai/tessera/commit/d8a2ede839810a678b4eb7383d271f995cfe3f93))
* **tokenize:** read tiktoken rank files as tokenizers ([#3181](https://github.com/kindlingai/tessera/issues/3181)) ([b71461d](https://github.com/kindlingai/tessera/commit/b71461d10bae6725fad7b6de470aa2b2d5d8d210))
* **tune:** hardened paired ABBA search, exact reload sync, hard budgets, and crash-safe resume ([#3211](https://github.com/kindlingai/tessera/issues/3211)) ([a6a3a69](https://github.com/kindlingai/tessera/commit/a6a3a6964b378b101ebc72fd1c5bdcf60ca214ba))
* **tune:** smart multi-regime search, parallel sweeps, noise floor, and lossy quarantine ([#3204](https://github.com/kindlingai/tessera/issues/3204)) ([b6bb915](https://github.com/kindlingai/tessera/commit/b6bb915ec3d744d2c65766fea38611109ed1cc9a))


### Bug Fixes

* **asr:** restore streaming caches on error and validate batch lengths ([#3263](https://github.com/kindlingai/tessera/issues/3263)) ([0f509e0](https://github.com/kindlingai/tessera/commit/0f509e0d1aa4768a5bc4261e38ef2721028c891f))
* **attention:** size attend threads for wide heads ([#3230](https://github.com/kindlingai/tessera/issues/3230)) ([3de2fca](https://github.com/kindlingai/tessera/commit/3de2fcafa884bb97602411dda08e18631ef0d70f))
* **bundle:** leave host embeddings out of the hidden graph's store ([#3205](https://github.com/kindlingai/tessera/issues/3205)) ([7286f73](https://github.com/kindlingai/tessera/commit/7286f733ee944ce69c5cbc06657af5a5afcc43c5))
* **bundle:** skip reading weight bytes during sizing probes ([#3275](https://github.com/kindlingai/tessera/issues/3275)) ([32f6812](https://github.com/kindlingai/tessera/commit/32f68124bc7fc526a9bf233446d54cf8a47aab62))
* **checkpoint:** reject expert codes that are not natural width ([#3201](https://github.com/kindlingai/tessera/issues/3201)) ([f1eae60](https://github.com/kindlingai/tessera/commit/f1eae60fa36a01123efdf3dd2c84991faad63ae4))
* **command:** optimize wasmi in dev builds so tune tests stay under the timeout ([#3227](https://github.com/kindlingai/tessera/issues/3227)) ([4a5a09c](https://github.com/kindlingai/tessera/commit/4a5a09c9d3494f56d675a2adb312de2a57d02f0b))
* **cuda:** eliminate register spills in mla64 int4 and narrow f32 matmul on Blackwell ([#3301](https://github.com/kindlingai/tessera/issues/3301)) ([c05304a](https://github.com/kindlingai/tessera/commit/c05304a97f66ad2c9309cef458bf9412b88ee31d))
* **engine:** reject non-float kept cache in bounded kv and preserve layout on reload ([#3273](https://github.com/kindlingai/tessera/issues/3273)) ([b9d04cb](https://github.com/kindlingai/tessera/commit/b9d04cb362fdc81bac7ae1b96623d29a9234d41f))
* **engine:** replay recurrent state and PLE ops on follower ranks ([#3172](https://github.com/kindlingai/tessera/issues/3172)) ([a6f451c](https://github.com/kindlingai/tessera/commit/a6f451cba3ff889f6e79192168a257d46b9e95df))
* **graph:** keep shared rel_proj replicated when TP-sharding attention ([#3308](https://github.com/kindlingai/tessera/issues/3308)) ([48b0308](https://github.com/kindlingai/tessera/commit/48b0308441d5a64d81cc8e775b0c5bceb764d053))
* **intel-linear:** switch CPU kernel fibers with setjmp so parity tests stay under the timeout ([#3293](https://github.com/kindlingai/tessera/issues/3293)) ([bb93096](https://github.com/kindlingai/tessera/commit/bb93096d895866f2d77143a763c438e01845cd15))
* **live:** allow full reset past sliding window in Live::cut ([#3269](https://github.com/kindlingai/tessera/issues/3269)) ([614a866](https://github.com/kindlingai/tessera/commit/614a866c7399fd3f4cd33ed513a5dae720d5b5c7))
* **load:** exclude early and canceled replies from live latency percentiles ([#3231](https://github.com/kindlingai/tessera/issues/3231)) ([88c37f1](https://github.com/kindlingai/tessera/commit/88c37f153d267b7b9bc515e1c8d80f855201a4cc))
* **mcp:** validate tune tool input and restore the whole recipe ([#3250](https://github.com/kindlingai/tessera/issues/3250)) ([9df8440](https://github.com/kindlingai/tessera/commit/9df8440a05779e5d5f1592e567a084812f1f6611))
* **metal-kernels:** register flash_metal.metal via metal_module! ([#3298](https://github.com/kindlingai/tessera/issues/3298)) ([01a4952](https://github.com/kindlingai/tessera/commit/01a4952a8f7bc23155598d30693a97cf81096a64))
* **metal:** query IOKit AGXAccelerator for exact Apple Silicon GPU core count ([#3254](https://github.com/kindlingai/tessera/issues/3254)) ([baefda1](https://github.com/kindlingai/tessera/commit/baefda1dbff9d0c973845af6d6269eee880ac831))
* **minimax-h3:** rotate attention by fractional RoPE tables ([#3189](https://github.com/kindlingai/tessera/issues/3189)) ([1828743](https://github.com/kindlingai/tessera/commit/182874333571026aedcb413f39cc72f3333b0f3d))
* **realtime:** choose low-latency defaults for conversations ([#3216](https://github.com/kindlingai/tessera/issues/3216)) ([503a514](https://github.com/kindlingai/tessera/commit/503a5145ad10cf4c64595b1cf2f137c4c63b2d4b))
* **realtime:** join voice worker on cancel and make resampler continuous ([#3274](https://github.com/kindlingai/tessera/issues/3274)) ([daa5bae](https://github.com/kindlingai/tessera/commit/daa5bae940a08865175a1694e3728cd1de8b83ef))
* **realtime:** keep quiet speech when clients set the silence window ([#3232](https://github.com/kindlingai/tessera/issues/3232)) ([10c4beb](https://github.com/kindlingai/tessera/commit/10c4beb90ee8505f8db9d2060f4ac834c9b21e99))
* **recipe:** degrade gracefully on cache lock errors and enforce remote [serve] allow-list ([#3184](https://github.com/kindlingai/tessera/issues/3184)) ([73dee12](https://github.com/kindlingai/tessera/commit/73dee125b93efa95e58aab5ba42943963d923e96))
* **rocm-kernels:** build flash_mma source through PORT to clear single-crate dead-code warnings ([#3299](https://github.com/kindlingai/tessera/issues/3299)) ([291dbc8](https://github.com/kindlingai/tessera/commit/291dbc8862686d2974e94b2c073a5a7785b3e5ae))
* **routes,command:** polish image refusal, model cards, decide ids, and cli flags ([#3272](https://github.com/kindlingai/tessera/issues/3272)) ([f2eb60c](https://github.com/kindlingai/tessera/commit/f2eb60ce432843241f816c411b134e50bd8325a1))
* **serve:** drain CPU-only live control commands before priority gate yields ([#3294](https://github.com/kindlingai/tessera/issues/3294)) ([30dec4b](https://github.com/kindlingai/tessera/commit/30dec4bdc29eae612e8e6143de8c98e58b697ea8))
* **serve:** reserve answer tokens for oversized Messages thinking budgets ([#3244](https://github.com/kindlingai/tessera/issues/3244)) ([4a10c5c](https://github.com/kindlingai/tessera/commit/4a10c5c79aba717e6f64cc6c0f2b9293909b7f89))
* **serve:** truncate torn recall records and wire recall store across tasks and routes ([#3271](https://github.com/kindlingai/tessera/issues/3271)) ([85af4ac](https://github.com/kindlingai/tessera/commit/85af4ac118414a450526956a7c74ae6be830a327))
* **speculate:** allow in-place BatchDfly prefix reuse with paged target and ring drafter ([#3296](https://github.com/kindlingai/tessera/issues/3296)) ([abe25c9](https://github.com/kindlingai/tessera/commit/abe25c98a32e0602fb1bb03180dfc9b57d71b543))
* **speech:** join scheduler before asserting error trace in sched_flow ([#3283](https://github.com/kindlingai/tessera/issues/3283)) ([6508950](https://github.com/kindlingai/tessera/commit/650895079dc3f02d805deb31e480e4e9dbc7bf2b))
* **tasks,serve:** propagate lowering flags and native activation defaults to forward pipelines ([#3278](https://github.com/kindlingai/tessera/issues/3278)) ([d605e60](https://github.com/kindlingai/tessera/commit/d605e60f908d1090e59032c4c039717578a22f18))
* **tasks:** recursive EXLR8 offload sizing and single-size VAE eviction ([#3251](https://github.com/kindlingai/tessera/issues/3251)) ([a80eb3d](https://github.com/kindlingai/tessera/commit/a80eb3dd6841a0df847148279706e541315d524d))
* **tune:** score drafted decode by verify steps per second ([#3169](https://github.com/kindlingai/tessera/issues/3169)) ([7b7750a](https://github.com/kindlingai/tessera/commit/7b7750a987f000234703bbed49216a68b6a228ac))
* **video:** validate video request params and probe model size ([#3268](https://github.com/kindlingai/tessera/issues/3268)) ([d0dafc9](https://github.com/kindlingai/tessera/commit/d0dafc9745f09a6b2bead44f2e8b37bac021a7ca))
* **ws:** preserve partial frames on timeout and reject non-minimal lengths ([#3253](https://github.com/kindlingai/tessera/issues/3253)) ([6163d3d](https://github.com/kindlingai/tessera/commit/6163d3df93d8c523009659a974cb85c8eb166136))


### Performance

* **bounded-kv:** add SIMD compaction, persisted norms, and NVMe pool tier ([#3291](https://github.com/kindlingai/tessera/issues/3291)) ([8bd7102](https://github.com/kindlingai/tessera/commit/8bd7102eda6e5e8a4a0803823ef338bd3e411ccb))
* **calibrate:** add DiT dense trellis GEMM and bidirectional attention benchmarks ([#3178](https://github.com/kindlingai/tessera/issues/3178)) ([3012f22](https://github.com/kindlingai/tessera/commit/3012f224b2258fa13d176a829f05dd8cd2bc960c))
* **calibrate:** time DiT benches with Bf16 compute ([#3195](https://github.com/kindlingai/tessera/issues/3195)) ([0f10da5](https://github.com/kindlingai/tessera/commit/0f10da5770de38bc7953820e781111d1c7a67dfa))
* **clef:** add ragged multi-slot batching, weight repacking, and serve flags ([#3288](https://github.com/kindlingai/tessera/issues/3288)) ([9c56012](https://github.com/kindlingai/tessera/commit/9c56012a910a3dc16837ddce4889a3627d60e18f))
* **clef:** run Clef-2 backbone via StepRunner hidden_stepper with native BF16 ([#3262](https://github.com/kindlingai/tessera/issues/3262)) ([4ea4847](https://github.com/kindlingai/tessera/commit/4ea484736c76ef554bde2b5241b9c8d3cb2d71f9))
* **clef:** split cross-attn Q/KV, compact span gather, and cache lexicon rows ([#3256](https://github.com/kindlingai/tessera/issues/3256)) ([a9815a1](https://github.com/kindlingai/tessera/commit/a9815a199a3f957ca46284c5b8e8f07593d9d864))
* **cuda-attention:** add split-D tensor-core whole-sequence flash attention for D=512 ([#3261](https://github.com/kindlingai/tessera/issues/3261)) ([ec1f7d4](https://github.com/kindlingai/tessera/commit/ec1f7d433def654b50a1a3241de7c19f72be0402))
* **cuda-attention:** add split-K GQA decode and verify kernels for d=512 ([#3202](https://github.com/kindlingai/tessera/issues/3202)) ([e27a758](https://github.com/kindlingai/tessera/commit/e27a75845abe6136bfa33a81ee2b40d913374b98))
* **cuda-attention:** add tensor-core flash attention for d=64 and d=128 ([#3193](https://github.com/kindlingai/tessera/issues/3193)) ([3b6c1d5](https://github.com/kindlingai/tessera/commit/3b6c1d54b903b162ef1e12b2e4f5c7daf94eef98))
* **cuda-attention:** add tensor-core ragged flash prefill for d=512 ([#3207](https://github.com/kindlingai/tessera/issues/3207)) ([8fa4021](https://github.com/kindlingai/tessera/commit/8fa4021613692e702976cc8e10adfd820460e378))
* **cuda-kernels:** disable mhc_post_rms for rows&lt;=128 on sm_121 ([#3210](https://github.com/kindlingai/tessera/issues/3210)) ([91fd48f](https://github.com/kindlingai/tessera/commit/91fd48f1442f8f2c3a8ee01479932ee44b78936b))
* **cuda-kernels:** fuse iHC pre-mix/head-mix and RMSNorm (cuda_hc_pre_norm) ([#3307](https://github.com/kindlingai/tessera/issues/3307)) ([9020d7e](https://github.com/kindlingai/tessera/commit/9020d7ef45b0dca766e22222bfcdb25d92580a44))
* **cuda:** enable scalar_wy on sm_86 and sm_89 for fast_delta_rows ([#3260](https://github.com/kindlingai/tessera/issues/3260)) ([1c08114](https://github.com/kindlingai/tessera/commit/1c08114bfa4d9d514c3a24d1ec7955b8f7859119))
* **cuda:** tune fast_flash_attend defaults for sm_121 ([#3287](https://github.com/kindlingai/tessera/issues/3287)) ([1b6104e](https://github.com/kindlingai/tessera/commit/1b6104ea3e11048e1f7d309db2871ef6e0825e77))
* **cuda:** tune fast_flash_attend defaults for sm_86, sm_89, and sm_120 ([#3259](https://github.com/kindlingai/tessera/issues/3259)) ([94cc2d2](https://github.com/kindlingai/tessera/commit/94cc2d2b42943e33ea467d59cd9a01766cd3a003))
* **engine:** build MTP warmup kernels in parallel ([#3249](https://github.com/kindlingai/tessera/issues/3249)) ([612fb08](https://github.com/kindlingai/tessera/commit/612fb08143080a31ca7724c61bc21573be133e48))
* **fused:** fuse AdaLN modulation and segmented gated residual ([#3282](https://github.com/kindlingai/tessera/issues/3282)) ([20b0a03](https://github.com/kindlingai/tessera/commit/20b0a030e6f3a9a76e707ac0066b76947ea29a39))
* **fused:** fuse per-head RMSNorm and three-axis adjacent RoPE ([#3266](https://github.com/kindlingai/tessera/issues/3266)) ([2757729](https://github.com/kindlingai/tessera/commit/2757729674088b9985196634f93bdd280a2646ca))
* **fused:** fuse RMSNorm and adjacent-pair table RoPE ([#3252](https://github.com/kindlingai/tessera/issues/3252)) ([9dca081](https://github.com/kindlingai/tessera/commit/9dca0819880ef5d6a8d9d066a5b692b9b2fcf7da))
* **fused:** fuse sliced SwiGLU into one kernel ([#3199](https://github.com/kindlingai/tessera/issues/3199)) ([948b579](https://github.com/kindlingai/tessera/commit/948b5793dcd7f6ac663b1dd99e1b645d6af3e332))
* **fused:** fuse transposed GroupNorm and SiLU into coalesced passes ([#3258](https://github.com/kindlingai/tessera/issues/3258)) ([8e52b45](https://github.com/kindlingai/tessera/commit/8e52b45e3dcee7b8006b27df35f6c63637541d86))
* **intel-linear:** 1.6–2.5x faster MXFP8 GEMV on Xe2 with a coalesced four-block unpack (v2) ([#3226](https://github.com/kindlingai/tessera/issues/3226)) ([4e73334](https://github.com/kindlingai/tessera/commit/4e73334cd01cd9e24a4d47ec73d1b2bb35988646))
* **intel-linear:** picked MXFP8 expert kernel on Xe2, ~20x faster drafter expert launches (+7 % depth-3 speculation) ([#3238](https://github.com/kindlingai/tessera/issues/3238)) ([ea921be](https://github.com/kindlingai/tessera/commit/ea921be34a1dd715cd805c0c4e927e5815634bc1))
* **intel-trellis:** picked decode rule for coded expert sets, 7x plain decode on Xe2 (off by default, on for 0xe223) ([#3297](https://github.com/kindlingai/tessera/issues/3297)) ([f85d197](https://github.com/kindlingai/tessera/commit/f85d19738d67f1246435e4913973447105372218))
* **lower:** peel leading broadcast expands into map operand spans ([#3197](https://github.com/kindlingai/tessera/issues/3197)) ([cbd69a1](https://github.com/kindlingai/tessera/commit/cbd69a1be3b4af0601d946ee8a6926437d30bf72))
* **metal:** add native bf16 input, output, and bias support to trellis_metal ([#3277](https://github.com/kindlingai/tessera/issues/3277)) ([0c95774](https://github.com/kindlingai/tessera/commit/0c95774e9f8e39b3fa7ffe76b5444c6f6afd15e3))
* **metal:** add native half-MMA whole-sequence FlashAttention-2 rule ([#3265](https://github.com/kindlingai/tessera/issues/3265)) ([fb16dd4](https://github.com/kindlingai/tessera/commit/fb16dd416b341f1c521f4099221b0ec85aed83ea))
* **metal:** fuse softcap and clamp SwiGLU post-ops in picked_trellis_metal prefill and split-K ([#3311](https://github.com/kindlingai/tessera/issues/3311)) ([e2862b7](https://github.com/kindlingai/tessera/commit/e2862b7eeb46b084aa205213edd41077ffea5d4b))
* **metal:** use native half MMA for bf16 GEMM on Apple7/8 GPUs ([#3276](https://github.com/kindlingai/tessera/issues/3276)) ([72ccc65](https://github.com/kindlingai/tessera/commit/72ccc65de8107853ae47b5015439d73d33765fb5))
* **ple,engine:** 4-way clock cache, nowait+pool I/O, and multi-stream decode warming ([#3013](https://github.com/kindlingai/tessera/issues/3013)) ([bc2b2cc](https://github.com/kindlingai/tessera/commit/bc2b2ccb58f93789edca624fc45c8ea22c6f7d9a))
* **qwen-image:** BF16 VAE weights/compute and 2D matmul attention ([#3255](https://github.com/kindlingai/tessera/issues/3255)) ([db5d287](https://github.com/kindlingai/tessera/commit/db5d287f7f20a036c29e839825f14495ae20ad70))
* **qwen-image:** cache text KV across denoise steps with multi-entry Model ([#3257](https://github.com/kindlingai/tessera/issues/3257)) ([9f53428](https://github.com/kindlingai/tessera/commit/9f53428e0ebed5e9deb9ae0d10ba3a611047626e))
* **rocm-kernels:** add BF16 WMMA whole-sequence flash attention for D=64, 128, 512 ([#3281](https://github.com/kindlingai/tessera/issues/3281)) ([1369714](https://github.com/kindlingai/tessera/commit/136971445c3372ef34d8894202f637141f6ee5b8))
* **rocm:** support Clef-2 / EXLR8 v4 codebook in ROCm picked MoE kernels ([#3295](https://github.com/kindlingai/tessera/issues/3295)) ([dca1124](https://github.com/kindlingai/tessera/commit/dca11248b968ed714f3d5b5fe971bffcbebf41c1))
* **speculate:** honor batch:prefill_rows when answers are decoding ([#3270](https://github.com/kindlingai/tessera/issues/3270)) ([13762a7](https://github.com/kindlingai/tessera/commit/13762a70637df8c4dc198543f87e0e2f8665fc72))
* **trellis:** fuse column-scaled gated residual add into trellis epilogue ([#3280](https://github.com/kindlingai/tessera/issues/3280)) ([7b72fbd](https://github.com/kindlingai/tessera/commit/7b72fbde458deead4bf026feefcc165e08bf070f))
* **trellis:** support 4-way shared prep and fuse split-SiLU into trellis prep ([#3264](https://github.com/kindlingai/tessera/issues/3264)) ([556a520](https://github.com/kindlingai/tessera/commit/556a520759c4db2b3d556c937e354d11a46af482))
* **tune:** omit explain spots on request, fail fast on non-reloadable servers, and log search progress ([#3209](https://github.com/kindlingai/tessera/issues/3209)) ([84c878a](https://github.com/kindlingai/tessera/commit/84c878aa0512ada29080200f9fe1e9b7922d8926))


### Miscellaneous

* **recipe:** target Tessera 0.8.0 for the next release ([#3235](https://github.com/kindlingai/tessera/issues/3235)) ([171553b](https://github.com/kindlingai/tessera/commit/171553b6ebe11bb27c0bc70d97c88a2968d9498a))

## [0.7.7](https://github.com/kindlingai/tessera/compare/v0.7.6...v0.7.7) (2026-12-13)


### Features

* **command:** tesserax tune searches every knob and writes a finished recipe ([#3136](https://github.com/kindlingai/tessera/issues/3136)) ([0140a0b](https://github.com/kindlingai/tessera/commit/0140a0bbadb9f1c019984e43a14ca7c0f914bbc7))


### Bug Fixes

* **drama3:** size sparse checkpoints without reading expert payloads ([#3167](https://github.com/kindlingai/tessera/issues/3167)) ([0241823](https://github.com/kindlingai/tessera/commit/02418235dd43128b1c07861ae7d2dfa1c641b9e8))
* **engine:** synchronize ranked paged KV pool resize and multislot step pool ([#3165](https://github.com/kindlingai/tessera/issues/3165)) ([2c31507](https://github.com/kindlingai/tessera/commit/2c315072922d4e5c0150986bd18cd847cc50714d))
* **recipe:** accept recipe.toml file paths, lock concurrent cache downloads, and harden remote recipes ([#3164](https://github.com/kindlingai/tessera/issues/3164)) ([90e06f6](https://github.com/kindlingai/tessera/commit/90e06f64e9712ba39224a0380d4ce42bd0236797))
* **recipe:** match host ISA arch for kindling CPU recipes ([#3162](https://github.com/kindlingai/tessera/issues/3162)) ([bf32307](https://github.com/kindlingai/tessera/commit/bf323076ca94aaeac930f424b6a0647f5d6e8195))

## [0.7.6](https://github.com/kindlingai/tessera/compare/v0.7.5...v0.7.6) (2026-12-13)


### Bug Fixes

* **detect:** propagate sizer scopes, wire CLI lowering, and enable ureq json in load ([#3158](https://github.com/kindlingai/tessera/issues/3158)) ([5e385bb](https://github.com/kindlingai/tessera/commit/5e385bb91c1829e480d4eb1709d594a96a9d660d))
* **recipe:** match drafter downloads to the selected runtime settings ([#3160](https://github.com/kindlingai/tessera/issues/3160)) ([c66c88c](https://github.com/kindlingai/tessera/commit/c66c88cdbf523a587cc9872b7d5239362055f1b4))

## [0.7.5](https://github.com/kindlingai/tessera/compare/v0.7.4...v0.7.5) (2026-12-13)


### Features

* add Op::Max, safe .pt/.ts loader, [weights].file, and CPU host defaults ([#3142](https://github.com/kindlingai/tessera/issues/3142)) ([9d220a3](https://github.com/kindlingai/tessera/commit/9d220a3279970362d92e41cec40b2be01e11d5cc))
* **cpu:** add SIMD conv, depthwise, softmax, batched, and view fast-paths ([#3140](https://github.com/kindlingai/tessera/issues/3140)) ([f701551](https://github.com/kindlingai/tessera/commit/f701551a4e4a421b210107ef04aadeff9e4e2d12))
* **cuda-linear:** add mx8_f16 prefill for pmul1x-f16 in trellis_shared_relu2 ([#3126](https://github.com/kindlingai/tessera/issues/3126)) ([4b40ced](https://github.com/kindlingai/tessera/commit/4b40cede129047c407cb1694d464464eda42765e))
* **kernels:** add YOLO26 conv, depthwise, and Bias+SiLU GPU fast-paths ([#3139](https://github.com/kindlingai/tessera/issues/3139)) ([f3758f8](https://github.com/kindlingai/tessera/commit/f3758f8fbc5b2229d961d95f1d2e1f90060cca21))
* **metal:** add fused Metal DFlash bridge kernels and TP=2 rotated bridge test ([#3135](https://github.com/kindlingai/tessera/issues/3135)) ([87455c6](https://github.com/kindlingai/tessera/commit/87455c6c567aeb1ad912b23ca7b305bdb7639b9f))
* **mobileclip2:** add native MobileCLIP2-B text encoder and RepRTA ([#3143](https://github.com/kindlingai/tessera/issues/3143)) ([a73dd08](https://github.com/kindlingai/tessera/commit/a73dd085f119f4ba04008c1c06aed0e1271e25c7))
* **serve,engine:** add drafter /tune inspection and targeted reopen ([#3134](https://github.com/kindlingai/tessera/issues/3134)) ([c8581f2](https://github.com/kindlingai/tessera/commit/c8581f2775026758d9ffd7e8bd6c802a23dd15d7))
* **yolo26:** add native Pose26 keypoints and YOLOE-26L open-vocab support ([#3146](https://github.com/kindlingai/tessera/issues/3146)) ([7f817ee](https://github.com/kindlingai/tessera/commit/7f817ee2b74c3a6b040554981c80a243f5632dec))
* **yolo26:** add YOLO26 object detection, /v1/detect, eval/load, and parity ([#3145](https://github.com/kindlingai/tessera/issues/3145)) ([a201277](https://github.com/kindlingai/tessera/commit/a20127769e6c670f33e5e1a2f678467ac8bd574f))


### Bug Fixes

* **attention:** bind and decode host-tier paged KV in CUDA/ROCm decode and flash kernels ([#3153](https://github.com/kindlingai/tessera/issues/3153)) ([53e0020](https://github.com/kindlingai/tessera/commit/53e00203187694c732339a65f69d4534dfbe50cb))
* **recipe:** fetch the bundled speech codec with exlr8 weights ([#3150](https://github.com/kindlingai/tessera/issues/3150)) ([f607b51](https://github.com/kindlingai/tessera/commit/f607b51f2192aa239afbd2b586bf6814625d4d89))
* **serve,engine:** prevent /tune/measure from hanging or returning early profiles ([#3147](https://github.com/kindlingai/tessera/issues/3147)) ([504f272](https://github.com/kindlingai/tessera/commit/504f2729520221e2bcc65dda6250d8042943078d))
* **serve:** enforce required and named tool_choice in Messages API ([#3137](https://github.com/kindlingai/tessera/issues/3137)) ([2662180](https://github.com/kindlingai/tessera/commit/2662180b64e048269cf3a73848f55150709bf260))
* **serve:** pass finish reason to Responses output parsing and keep streamed reasoning usage ([#3132](https://github.com/kindlingai/tessera/issues/3132)) ([ddd796a](https://github.com/kindlingai/tessera/commit/ddd796a9fa20eb72a27bb64df5e0200214f8bb25))
* **serve:** recover replayed malformed tool_calls JSON object arguments ([#3102](https://github.com/kindlingai/tessera/issues/3102)) ([948b4db](https://github.com/kindlingai/tessera/commit/948b4dbabc439ad0e2270ca821c22c07dd0118cd))
* **speculate:** advance chunked MTP prefill and guard drafter writes when draft_off ([#3129](https://github.com/kindlingai/tessera/issues/3129)) ([663f9bc](https://github.com/kindlingai/tessera/commit/663f9bccddd71aee0a844d2e7cd3c51d98eacb1d))
* **speculate:** sample and emit first-token logprobs in batch DFly prefill ([#3128](https://github.com/kindlingai/tessera/issues/3128)) ([ccfcb09](https://github.com/kindlingai/tessera/commit/ccfcb09d8b75d60ebf3650e2af8f93426ffb773b))


### Performance

* **cuda-delta:** BF16 tensor-core KDA P/A and triangular W/U in fast_delta_prep ([#3130](https://github.com/kindlingai/tessera/issues/3130)) ([008896a](https://github.com/kindlingai/tessera/commit/008896a2d1cdc95130f50f1f72d27afc0e17ac46))
* **cuda-mhc:** 4-warp XOR-swizzled mhc_post_rms with 4-stream sw staging ([#3125](https://github.com/kindlingai/tessera/issues/3125)) ([b8d7650](https://github.com/kindlingai/tessera/commit/b8d765001bd894163bd87fd1d281d857ee1874a4))
* **cuda-mhc:** fix pre_norm cost model at &gt;8K rows and stream hyper loads ([#3124](https://github.com/kindlingai/tessera/issues/3124)) ([9d318bc](https://github.com/kindlingai/tessera/commit/9d318bc581c6259f840b2a7ecc2d2c48b87ca115))
* **cuda-relu2:** double-buffer dual-OB and batch dn1 decode for specialized k2 ([#3127](https://github.com/kindlingai/tessera/issues/3127)) ([c94bab2](https://github.com/kindlingai/tessera/commit/c94bab2718b64b6b17ecac60f5a6936477c02ce6))
* **cuda-trellis:** direct-L2 BOOK_MUL1 k2/k3/k4 weight loads in WG2 MoE prefill ([#3131](https://github.com/kindlingai/tessera/issues/3131)) ([301d071](https://github.com/kindlingai/tessera/commit/301d07163378110eecf1a0ddf6b310203be61b1e))
* **kernels:** native FP16 IO, ROCm batched WMMA, CUDA/ROCm tile fixes, and CPU K-blocking ([#3148](https://github.com/kindlingai/tessera/issues/3148)) ([aa5fd17](https://github.com/kindlingai/tessera/commit/aa5fd17e31bee0590c8d9512293248065afe70e1))
* **rocm-kernels:** pair 2 router rows/CTA with rows==8 fast-path in rocm_route_many ([#3119](https://github.com/kindlingai/tessera/issues/3119)) ([e90a500](https://github.com/kindlingai/tessera/commit/e90a5006df24d6f777686e0539c29107273845e8))

## [0.7.4](https://github.com/kindlingai/tessera/compare/v0.7.3...v0.7.4) (2026-12-13)


### Bug Fixes

* **recipe:** check GPU architecture before ranking catalog recipes ([#3116](https://github.com/kindlingai/tessera/issues/3116)) ([14973e9](https://github.com/kindlingai/tessera/commit/14973e93abe86b86fb923960c39ab91708a730d8))


### Performance

* **intel-linear:** software-pipelined 32 KiB SLM BF16 XMX prefill v2 ([#2948](https://github.com/kindlingai/tessera/issues/2948)) ([4819ff1](https://github.com/kindlingai/tessera/commit/4819ff19c5681b3f8472485b868b43e3f96572da))
* **linear:** convert mxint8 prefill inputs to BF16 once ([#2031](https://github.com/kindlingai/tessera/issues/2031)) ([3465f03](https://github.com/kindlingai/tessera/commit/3465f03a294042795f466c7560c57cc395483c79))
* **metal-linear:** cast F32 activations to BF16 for native Metal 4 matmul2d ([#3120](https://github.com/kindlingai/tessera/issues/3120)) ([f698949](https://github.com/kindlingai/tessera/commit/f6989493c7537e4ad7dee34f7098026778391cbf))
* **metal-linear:** Metal 4 small-M dense trellis tensor-op kernels (BM=16/32) ([#3117](https://github.com/kindlingai/tessera/issues/3117)) ([2c47178](https://github.com/kindlingai/tessera/commit/2c4717802a3597c4436600e0508e3cc4b772e9c3))
* **rocm-linear:** parallelize rocm_delta_ng128 epilogue and cut barriers in rocm_delta_wy128 ([#3113](https://github.com/kindlingai/tessera/issues/3113)) ([338321d](https://github.com/kindlingai/tessera/commit/338321d9c6e4447bf85e37df7509463c112c0cf5))

## [0.7.3](https://github.com/kindlingai/tessera/compare/v0.7.2...v0.7.3) (2026-12-12)


### Features

* **cuda-rocm-trellis:** run mul1_f16 K5 and K6 MoE on CUDA ([#3067](https://github.com/kindlingai/tessera/issues/3067)) ([44b71bd](https://github.com/kindlingai/tessera/commit/44b71bd5f105f6e98b424d4f4a3a2e7de51021d0))
* **models,bundle:** serve Ling-3.2-Flash MTP layer as a headless drafter ([#3100](https://github.com/kindlingai/tessera/issues/3100)) ([2ede287](https://github.com/kindlingai/tessera/commit/2ede287af28afc13bf15277c5ad58c51a56ff639))
* **recipe,serve:** add [draft.lower], --draft-shape, and bundled spec defaults ([#3098](https://github.com/kindlingai/tessera/issues/3098)) ([b3d8ba5](https://github.com/kindlingai/tessera/commit/b3d8ba5ac95f1c07831df0444b915cdbb24dff9c))
* **serve:** allow target retune under --draft on /tune/apply ([#3090](https://github.com/kindlingai/tessera/issues/3090)) ([13398f4](https://github.com/kindlingai/tessera/commit/13398f4c6e104d5bd02b10be10ff9cf086be2bf4))
* **serve:** read API keys from mounted files ([#3095](https://github.com/kindlingai/tessera/issues/3095)) ([c028b76](https://github.com/kindlingai/tessera/commit/c028b76fd4071cdb546b06522f9c17ff23d61138))
* **speculate,serve:** add speculative timing/skip/tree metrics and multi-prompt /tune/measure ([#3093](https://github.com/kindlingai/tessera/issues/3093)) ([b8a7452](https://github.com/kindlingai/tessera/commit/b8a7452f5bf518ac8a976350281ac1e98d3a27f3))


### Bug Fixes

* **serve:** check recipe memory before downloading weights ([#3109](https://github.com/kindlingai/tessera/issues/3109)) ([82bcf62](https://github.com/kindlingai/tessera/commit/82bcf621c76031452823f5c19daa9347bdfb141e))


### Performance

* **cuda-kernels:** disable mhc_post_rms for rows&lt;=1024 on sm_120 ([#3108](https://github.com/kindlingai/tessera/issues/3108)) ([90c5db4](https://github.com/kindlingai/tessera/commit/90c5db4536aa50e7148b9d175279227b2a20fcc2))
* **cuda-kernels:** fuse 4-stream mHC post-mix + RMSNorm + 24-col proj ([#3088](https://github.com/kindlingai/tessera/issues/3088)) ([d9477ed](https://github.com/kindlingai/tessera/commit/d9477eda274d0ff819334c839faf92d34f38acd6))
* **cuda-trellis:** add WG2 BM=128 MXFP8 MoE prefill and BF16 direct atomic down_acc=2 ([#3091](https://github.com/kindlingai/tessera/issues/3091)) ([2f56e4b](https://github.com/kindlingai/tessera/commit/2f56e4bbd0acb4a452af450ae56b212691953215))
* **engine,run-device:** support BF16 logits and no-top-output verify in DeviceSampler ([#3105](https://github.com/kindlingai/tessera/issues/3105)) ([bb8c93e](https://github.com/kindlingai/tessera/commit/bb8c93e10a9e39d02a0c414cc6fc04c774cd2ad4))
* **metal-attention:** KDA chunk-16 recurrence and Metal 4 NoPE-512 BK=32 prefill ([#3106](https://github.com/kindlingai/tessera/issues/3106)) ([be24bce](https://github.com/kindlingai/tessera/commit/be24bce1e5dfa7cf22fada40fea690a548388f14))
* **metal-linear:** 8-sg Metal 4 trellis prefill, TG mul1 LUT, and ALU4/mul1_f16 decode ([#3101](https://github.com/kindlingai/tessera/issues/3101)) ([6910bec](https://github.com/kindlingai/tessera/commit/6910bec029406574e67a21537430b957b8c8481b))
* **metal-linear:** Metal 4 mm_tx16/8-sg/E4M3 LUT/split-K and small-N mxfp8 split-K ([#3103](https://github.com/kindlingai/tessera/issues/3103)) ([e6d3987](https://github.com/kindlingai/tessera/commit/e6d39879f496af5cec079a5f87d047a8c34d4c82))

## [0.7.2](https://github.com/kindlingai/tessera/compare/v0.7.1...v0.7.2) (2026-12-12)


### Features

* **cuda-trellis:** add q7x quad codebook with POPC-free decode ([#3031](https://github.com/kindlingai/tessera/issues/3031)) ([4625127](https://github.com/kindlingai/tessera/commit/4625127bd5e441a7630971a24e00967171bcbaaf))
* **models,bundle:** add Ling-3.2-Flash (bailing_moe_v3_vl) hybrid KDA and gated MLA loader ([#2904](https://github.com/kindlingai/tessera/issues/2904)) ([2e2911f](https://github.com/kindlingai/tessera/commit/2e2911ff532a92487b4d00ed301ba9ac9f54afbd))
* **qwen4:** support interleaved U8 sharded safetensors PLE tables and selective fetch ([#3049](https://github.com/kindlingai/tessera/issues/3049)) ([7bdb906](https://github.com/kindlingai/tessera/commit/7bdb906db05484b77613914b508b25928dff39f4))
* **serve,speculate:** support live spec knob swaps on /tune/apply ([#3069](https://github.com/kindlingai/tessera/issues/3069)) ([8842345](https://github.com/kindlingai/tessera/commit/884234521a3094469687937d24cb6e6520c8aa4e))
* **speculate:** add live SpecLen, draft_mode, and DualSelector knobs ([#3070](https://github.com/kindlingai/tessera/issues/3070)) ([525de7c](https://github.com/kindlingai/tessera/commit/525de7c4c0d51da2859349cfecec8fcc29cb422e))
* **trellis:** support k2p5/k4p5 pmul1x_f16 in Blackwell MXFP8 prefill ([#3066](https://github.com/kindlingai/tessera/issues/3066)) ([eeb4936](https://github.com/kindlingai/tessera/commit/eeb493605ffde1ce3cbc72204f440adfe5162f90))


### Bug Fixes

* **checkpoint:** compare exlr8 matrices width by normalized quarter-bits ([#3047](https://github.com/kindlingai/tessera/issues/3047)) ([01dfaa7](https://github.com/kindlingai/tessera/commit/01dfaa798e395339f12b6efe7d24dbc2d585d35a))
* **checkpoint:** detect language_model. full names in exlr8 vocab shards ([#3045](https://github.com/kindlingai/tessera/issues/3045)) ([b6bae26](https://github.com/kindlingai/tessera/commit/b6bae2652f34e98b76ec0f2649aaaaa69ba5911f))
* **checkpoint:** read uncoded EXLR8 shared experts from dense ([#3081](https://github.com/kindlingai/tessera/issues/3081)) ([692891a](https://github.com/kindlingai/tessera/commit/692891acdc1f601e9b42e1915e4dc929007324c1))
* **cuda-attention:** set pool_min_blocks=10 on sm_120/sm_121 to eliminate spill ([#3068](https://github.com/kindlingai/tessera/issues/3068)) ([e353788](https://github.com/kindlingai/tessera/commit/e35378815979b0ada1eb4e48a94326b7dd2be3b7))
* **cuda-linear:** eliminate register spills in cuda_mxfp8_128_m3_sk ([#3078](https://github.com/kindlingai/tessera/issues/3078)) ([baae372](https://github.com/kindlingai/tessera/commit/baae372833c4308cd746972595f775e068f9d508))
* **fixtures:** repoint inkling2 provenance to rewritten HF revision ([#2990](https://github.com/kindlingai/tessera/issues/2990)) ([80dfea6](https://github.com/kindlingai/tessera/commit/80dfea63d3c5404bc489d1174cdb4e1cabb1cee9))
* **recipe:** show the HTTPS CPU refusal on the Hub path ([#3039](https://github.com/kindlingai/tessera/issues/3039)) ([2d28b89](https://github.com/kindlingai/tessera/commit/2d28b89a6a0b32bba20c6ed176a4975914c01346))
* **recipe:** verify the Windows model-loader process on each connection ([#3056](https://github.com/kindlingai/tessera/issues/3056)) ([a0cd31f](https://github.com/kindlingai/tessera/commit/a0cd31f5197a7dca2823ed0d296f0ef5275d3b9f))


### Performance

* **codegen:** use native OCP FP8 rounding on gfx950 ([#3063](https://github.com/kindlingai/tessera/issues/3063)) ([3137304](https://github.com/kindlingai/tessera/commit/31373045841934848486e895be7b00c42110196a))
* **cuda-attention:** add vector-decay (KDA) support and PDL to cuda_delta_dec_fast ([#3065](https://github.com/kindlingai/tessera/issues/3065)) ([47b719d](https://github.com/kindlingai/tessera/commit/47b719d77b264344cb95cc630fc8aaf3391c437a))
* **cuda-dflash:** fuse M=5..16 MXFP8 SwiGLU in mxfp8_verify ([#3079](https://github.com/kindlingai/tessera/issues/3079)) ([c3949ac](https://github.com/kindlingai/tessera/commit/c3949acf91c9f90c9f72b5db0e96e83218de378e))
* **cuda-dflash:** fuse M=5..16 MXFP8+BF16 hc_down_inject in mxfp8_verify ([#3080](https://github.com/kindlingai/tessera/issues/3080)) ([29968d0](https://github.com/kindlingai/tessera/commit/29968d0a73d00437a36a51e0f79e85588fcdb924))
* **cuda-gqa256:** enable FP8 MMA on sm_120 for prefill rows &gt;= 64 ([#3075](https://github.com/kindlingai/tessera/issues/3075)) ([09ae9dd](https://github.com/kindlingai/tessera/commit/09ae9dd08f5afe2e10d458ce056f10db7f546af8))
* **cuda-kernels:** fuse 4-stream mHC RMSNorm + 24-col proj + scale/bias ([#3086](https://github.com/kindlingai/tessera/issues/3086)) ([bea2543](https://github.com/kindlingai/tessera/commit/bea2543cfabc778cc3b1a3e429221a251840423f))
* **cuda-linear:** fuse M=1 MXFP8+BF16 hc_down_inject in mxfp8_narrow ([#3077](https://github.com/kindlingai/tessera/issues/3077)) ([42b62e5](https://github.com/kindlingai/tessera/commit/42b62e5c279131b5c8a7db226c5dc5117cb9cf7b))
* **cuda-linear:** hand off sm_120 M=1 K&gt;=1024 MXFP8 decode to fast_gemv_mxfp8 ([#3040](https://github.com/kindlingai/tessera/issues/3040)) ([b459518](https://github.com/kindlingai/tessera/commit/b45951892deac530a7ad07a1270a1197bb03a116))
* **cuda-rocm-qsa:** parallelize fast_qsa_keys_inc block dedup scan ([#3073](https://github.com/kindlingai/tessera/issues/3073)) ([ef2867e](https://github.com/kindlingai/tessera/commit/ef2867e921dcc15d7d2038307d1f60b39879b6b2))
* **cuda-rocm-qsa:** set fast_qsa score_batch=512 on sm_120 ([#3074](https://github.com/kindlingai/tessera/issues/3074)) ([055aeb7](https://github.com/kindlingai/tessera/commit/055aeb742dfc468f705b0407aec2d01d887c7ed1))
* **cuda:** native Blackwell mma_mx8 path for picked_bf16 MXFP8 MoE ([#3084](https://github.com/kindlingai/tessera/issues/3084)) ([e6bd493](https://github.com/kindlingai/tessera/commit/e6bd49382486ddb359e0ea13af32335b3ddc4cb7))
* **linear:** share trellis tile lookups in gfx9 picked products ([#3061](https://github.com/kindlingai/tessera/issues/3061)) ([7e1fca1](https://github.com/kindlingai/tessera/commit/7e1fca114fb163b2b98da9a0a9a9adf6c241d6d3))
* **metal-attention:** use BF16 queries, fast INT4 unpack, and skip-rescale in Metal 4 mla_tx ([#3043](https://github.com/kindlingai/tessera/issues/3043)) ([82b81fc](https://github.com/kindlingai/tessera/commit/82b81fc4dd1606559f4d8a98f92795f101beafc6))
* **metal-kernels:** fuse 4-stream mHC RMS-proj, pre-mix, and slice/gate peeling ([#3042](https://github.com/kindlingai/tessera/issues/3042)) ([96cc9d9](https://github.com/kindlingai/tessera/commit/96cc9d9d2751129617433b5a82a0b5a116421c33))
* **metal-linear:** add half-width (k1p5/k2p5/k4p5) and trellis_mix_pmul1x_f16 Metal decoders ([#3044](https://github.com/kindlingai/tessera/issues/3044)) ([ec00ae3](https://github.com/kindlingai/tessera/commit/ec00ae30f1ea1abe9082aa8a6ba954449b6c8681))
* **metal-linear:** add Metal trellis_metal and Metal 4 tensor-op support for mul1_f16 (K2..K6) ([#3057](https://github.com/kindlingai/tessera/issues/3057)) ([b358af0](https://github.com/kindlingai/tessera/commit/b358af047daa7e7e9076a545cb1b2cb65885f087))
* **metal-linear:** compile-time dense entries and cheaper decode for pmul1x-f16 ([#3048](https://github.com/kindlingai/tessera/issues/3048)) ([cb24aad](https://github.com/kindlingai/tessera/commit/cb24aada38c02f7c2a296c57a8ffdaf11432dcd7))
* **metal-linear:** dequant MXFP8/FP8 to BF16 for Metal 4 dynamic-K matmul and optimize bm_mxfp8 decode ([#3062](https://github.com/kindlingai/tessera/issues/3062)) ([8e11263](https://github.com/kindlingai/tessera/commit/8e112635c7e8ddd3a4a1318e6762ba53d60b6190))
* **rocm-linear:** run pmul1x-f16 on rocm_trellis_mma and trim pair decode on gfx1151 ([#3046](https://github.com/kindlingai/tessera/issues/3046)) ([93e052c](https://github.com/kindlingai/tessera/commit/93e052cc9395ba4ca98d8910542df96370c49af1))
* **rules:** extend cuda_gdn_ab max rows from 8 to 16 ([#3071](https://github.com/kindlingai/tessera/issues/3071)) ([72d6a29](https://github.com/kindlingai/tessera/commit/72d6a292befbbd75ae60ee9781939c3b5f11fc2e))
* **rules:** lift cuda_bf16_multi narrow multi-output limit from 8 to 16 rows ([#3072](https://github.com/kindlingai/tessera/issues/3072)) ([82a0fb3](https://github.com/kindlingai/tessera/commit/82a0fb37ca19519b364e6b90104b827df6a1eed4))

## [0.7.1](https://github.com/kindlingai/tessera/compare/v0.7.0...v0.7.1) (2026-12-12)


### Features

* **dflash:** support focused draft_vocab_size with d2t token remapping ([#2877](https://github.com/kindlingai/tessera/issues/2877)) ([eb89f24](https://github.com/kindlingai/tessera/commit/eb89f24e23dcf7cbb9956dc7f4ac44f9969254b4))
* **exlr8:** support dense/&lt;OPTION&gt;/ override subdirectories ([#3006](https://github.com/kindlingai/tessera/issues/3006)) ([52cb1f0](https://github.com/kindlingai/tessera/commit/52cb1f09b06eba7d6ea7e0e94b872f009ceb4450))
* **mla:** wire tree-mask verification and snapshot KV compaction ([#2893](https://github.com/kindlingai/tessera/issues/2893)) ([79676e0](https://github.com/kindlingai/tessera/commit/79676e05a9df32523de577614c1e82df271a066a))
* **speculate,serve:** wire KFly Markov tree-verify speculation loop ([#2906](https://github.com/kindlingai/tessera/issues/2906)) ([3aaf314](https://github.com/kindlingai/tessera/commit/3aaf314e2d92783a340167e7e69ae8099729724a))
* **speculate:** split suffix and drafter Prometheus metrics ([#2888](https://github.com/kindlingai/tessera/issues/2888)) ([ab9d69f](https://github.com/kindlingai/tessera/commit/ab9d69f96748e97057752b16881c75166ed13921))
* **tree-attn:** add INT4 KV tree-verify lowering and fix mla64 split-K load ([#2914](https://github.com/kindlingai/tessera/issues/2914)) ([01936a1](https://github.com/kindlingai/tessera/commit/01936a106092b43c53d261ad17f9fac4f321cc09))
* **windows:** add a positional file I/O shim ([#3025](https://github.com/kindlingai/tessera/issues/3025)) ([cdc8da4](https://github.com/kindlingai/tessera/commit/cdc8da45f136836522252204d74ca8230c773b65))
* **windows:** gate Unix-only code and probe Windows host memory ([#3026](https://github.com/kindlingai/tessera/issues/3026)) ([477ea88](https://github.com/kindlingai/tessera/commit/477ea8802f108ba1bd68d090895f3121b32a9d8b))
* **windows:** load the CUDA driver and NVRTC on Windows ([#3016](https://github.com/kindlingai/tessera/issues/3016)) ([104626d](https://github.com/kindlingai/tessera/commit/104626d61267f5d91c436bcb6cd494d39098f15a))


### Bug Fixes

* **bundle,serve:** preserve native float weights in FP8 checkpoints and add --head-dtype native ([#3014](https://github.com/kindlingai/tessera/issues/3014)) ([0c56b1a](https://github.com/kindlingai/tessera/commit/0c56b1a21c0c859819ec42020eaad253d8e72ab6))
* **checkpoint:** filter q8 and s8 component parts in Release::slices ([#2995](https://github.com/kindlingai/tessera/issues/2995)) ([9a62857](https://github.com/kindlingai/tessera/commit/9a62857a204b383146ce8e2b64437c4790c74fb6))
* **cuda-attention:** route shared-address ldmatrix helpers through mma::ldmatrix_s ([#2920](https://github.com/kindlingai/tessera/issues/2920)) ([6003b05](https://github.com/kindlingai/tessera/commit/6003b050b3ee4ff020d176f0732f301f8eca5673))
* **cuda-attention:** zero the split 0 partial for an empty window with sinks ([#2869](https://github.com/kindlingai/tessera/issues/2869)) ([f71eb6c](https://github.com/kindlingai/tessera/commit/f71eb6cf0d12aab19d0055180b4db5be36944430))
* **cuda-attention:** zero the split 0 partial for an empty window with sinks ([#2901](https://github.com/kindlingai/tessera/issues/2901)) ([219f1cf](https://github.com/kindlingai/tessera/commit/219f1cf34f8735bf1cb2ee4c266ec5d80905f91f))
* **cuda-rocm-trellis:** zero-fill unpredicated lanes in pf_cp16 when PF_BTAB_CA is set ([#2886](https://github.com/kindlingai/tessera/issues/2886)) ([9b259a5](https://github.com/kindlingai/tessera/commit/9b259a53cc16519bef9cacb04a08904a6e792ae1))
* **http:** refuse HTTPS with a clear error on CPUs graviola rejects ([#3035](https://github.com/kindlingai/tessera/issues/3035)) ([d738b67](https://github.com/kindlingai/tessera/commit/d738b67ed744520317e0a761a34eb00b05e1905f))
* **intel-linear:** compile the CPU gemv parity kernels on aarch64 ([#2929](https://github.com/kindlingai/tessera/issues/2929)) ([008f013](https://github.com/kindlingai/tessera/commit/008f0138fe5417a3c6d6347e352407487b8e76b1))
* **jit:** probe the stack so large frames work on Windows ([#3034](https://github.com/kindlingai/tessera/issues/3034)) ([287b75f](https://github.com/kindlingai/tessera/commit/287b75ff361a19654901fa3f186ebc5bef654acf))
* **lower:** keep 1D bias adds feeding Select::TopK in f32 ([#3011](https://github.com/kindlingai/tessera/issues/3011)) ([795694e](https://github.com/kindlingai/tessera/commit/795694e11312c386040843aaa044f5250b1dd194))
* **publish:** compare generated paths with forward slashes in tests ([#3032](https://github.com/kindlingai/tessera/issues/3032)) ([54a63f5](https://github.com/kindlingai/tessera/commit/54a63f5bef1c5c1e520451f36c3f8d36e2748ea1))
* **publish:** emit forward slashes in generated paths on Windows ([#3028](https://github.com/kindlingai/tessera/issues/3028)) ([1e179f0](https://github.com/kindlingai/tessera/commit/1e179f087c29da6c8023e1236cbdc5a19cd19319))
* **serve:** cap unbudgeted /v1/messages thinking budget below max_tokens ([#2913](https://github.com/kindlingai/tessera/issues/2913)) ([816aec4](https://github.com/kindlingai/tessera/commit/816aec468330dfd2c72690b4058191e9a77dafc6))


### Performance

* **attention:** lower conv_span_cuda span_rows to 28 on sm_121 ([#2992](https://github.com/kindlingai/tessera/issues/2992)) ([6ae3b06](https://github.com/kindlingai/tessera/commit/6ae3b063c3f1d130b05fbb63f1ef28f077d8bc73))
* **attention:** use CUDA SFU SiLU in conv_span_cuda ([#2964](https://github.com/kindlingai/tessera/issues/2964)) ([3543dee](https://github.com/kindlingai/tessera/commit/3543dee245ed1b155e6f30830f75bd45ab2b656d))
* **cuda-attention:** add float4 1-barrier gather and 64-elem warp bitonic sort to fast_qsa top-k ([#2944](https://github.com/kindlingai/tessera/issues/2944)) ([45b5e97](https://github.com/kindlingai/tessera/commit/45b5e97142ad4237bbd9daf07cc6832ef5545732))
* **cuda-attention:** add sm_120+ MX8 FP8 path and parallel radix scan to fast_group_index ([#2931](https://github.com/kindlingai/tessera/issues/2931)) ([a9ad9d6](https://github.com/kindlingai/tessera/commit/a9ad9d65ed592ef8333c297ebb5a65c86b3c6e1f))
* **cuda-attention:** add sm_121 wave splits and kv_l1 tuning for fast_gqa_attend and fast_mla_attend_64 ([#2890](https://github.com/kindlingai/tessera/issues/2890)) ([5cc3fc1](https://github.com/kindlingai/tessera/commit/5cc3fc10e29c3dca1445850d3a598a2ff74f3adf))
* **cuda-attention:** add V=16 tile specialization to fast_delta_rec for sm_120 ([#3001](https://github.com/kindlingai/tessera/issues/3001)) ([6ef2fd9](https://github.com/kindlingai/tessera/commit/6ef2fd95e065ff99b8ec40cac08fb194187ea2c6))
* **cuda-attention:** add vectorized scalar-decay WY path to fast_delta_rows ([#2973](https://github.com/kindlingai/tessera/issues/2973)) ([30af7e6](https://github.com/kindlingai/tessera/commit/30af7e604eaddb8be18bd3d16c11c0d7813290d4))
* **cuda-attention:** enable scalar_wy default on sm_120 ([#3003](https://github.com/kindlingai/tessera/issues/3003)) ([0c414d1](https://github.com/kindlingai/tessera/commit/0c414d1428842ec45b04156a73fde916c77ff13d))
* **cuda-attention:** raise delta_dec row cap to 32 and add 2-warp float4 sm_121 tuning ([#2933](https://github.com/kindlingai/tessera/issues/2933)) ([0a5b513](https://github.com/kindlingai/tessera/commit/0a5b513dfc8fc9c820049f5d861ef311168ffca1))
* **cuda-attention:** set sm_120 cuda_delta_dec_fast v4_groups to 2 ([#3019](https://github.com/kindlingai/tessera/issues/3019)) ([f51231d](https://github.com/kindlingai/tessera/commit/f51231d6ae99b2ce4cf1b547404608051776fca9))
* **cuda-attention:** tune fast_gqa256_attend wave splits, bf16 occupancy, and kv_l1 on sm_121 ([#2891](https://github.com/kindlingai/tessera/issues/2891)) ([18c935f](https://github.com/kindlingai/tessera/commit/18c935f0f0855fceb543d13328cae667732a958a))
* **cuda-attention:** tune fast_qsa score_batch and tc_min_blocks on sm_121 ([#2912](https://github.com/kindlingai/tessera/issues/2912)) ([f912d49](https://github.com/kindlingai/tessera/commit/f912d49ff3cced3af46e08880362ae3242e3c30c))
* **cuda-attention:** use BF16 Tensor Cores for scalar-decay prep in fast_delta_rows ([#2985](https://github.com/kindlingai/tessera/issues/2985)) ([28be552](https://github.com/kindlingai/tessera/commit/28be552e6d24c94a71148535e177aeaf6e4ff973))
* **cuda-dflash:** add 4-stage BF16 tensor-core path to dflash_bridge dot kernels ([#2945](https://github.com/kindlingai/tessera/issues/2945)) ([8cd4778](https://github.com/kindlingai/tessera/commit/8cd4778111b75c941ded3f12b34872d9099870a0))
* **cuda-dflash:** add multi-pick BF16 tensor-core path to cuda_dspark_step_peaks ([#2940](https://github.com/kindlingai/tessera/issues/2940)) ([a0f8148](https://github.com/kindlingai/tessera/commit/a0f8148806ed1d793f902936065f3b149624375d))
* **cuda-dflash:** add uint4 vectorized and register-cached path to kimi_attn_res ([#2951](https://github.com/kindlingai/tessera/issues/2951)) ([432a81d](https://github.com/kindlingai/tessera/commit/432a81dab851c46a479d5c3807d5472bdc2766ee))
* **cuda-dflash:** scale cuda_mxfp8_verify split-K thresholds for sm_120 ([#3000](https://github.com/kindlingai/tessera/issues/3000)) ([b0f2755](https://github.com/kindlingai/tessera/commit/b0f27557a1f63cc94ef7b323784349cba279545a))
* **cuda-dflash:** set cuda_dflash_bridge warps to 8 on sm_121 ([#2902](https://github.com/kindlingai/tessera/issues/2902)) ([af07820](https://github.com/kindlingai/tessera/commit/af0782049840d788e9c1397e2829d5a761952762))
* **cuda-dflash:** set cuda_mxfp8_verify m8_min_blocks to 4 on sm_121 ([#2887](https://github.com/kindlingai/tessera/issues/2887)) ([44d6feb](https://github.com/kindlingai/tessera/commit/44d6feb06c44a61bdee296cf659e512d0ecd2b5a))
* **cuda-dflash:** set m16_min_blocks=4 for sm_121 in cuda_mxfp8_verify ([#2966](https://github.com/kindlingai/tessera/issues/2966)) ([252d0e6](https://github.com/kindlingai/tessera/commit/252d0e694105c7c4e137a44bb45f3de2c1829648))
* **cuda-dflash:** set sm_120 cuda_mxfp8_verify min_blocks to 4 ([#3007](https://github.com/kindlingai/tessera/issues/3007)) ([84a3ab6](https://github.com/kindlingai/tessera/commit/84a3ab6c275163d27fb4e8bc07d4ef55cf05b612))
* **cuda-dflash:** tune dspark_markov single_max, parts, and step_fuse on sm_121 ([#2916](https://github.com/kindlingai/tessera/issues/2916)) ([576b371](https://github.com/kindlingai/tessera/commit/576b371be55db0b7ae8c55c3a1588553a329bf19))
* **cuda-dflash:** vectorize shortlist loads and tune sm_121 walk/branch tiling ([#2928](https://github.com/kindlingai/tessera/issues/2928)) ([4e0fae7](https://github.com/kindlingai/tessera/commit/4e0fae7757dc7b76e6726f1cedeb13c9911f43d1))
* **cuda-gqa256:** add nvfp4_min_blocks=2 for rows 1..=8 on sm_121 ([#2968](https://github.com/kindlingai/tessera/issues/2968)) ([8bf6938](https://github.com/kindlingai/tessera/commit/8bf693850c79b10e788b44525163ea75ca572742))
* **cuda-head:** extend cuda_gated_add_norm warps=16 to rows 1..=96 on sm_121 ([#2983](https://github.com/kindlingai/tessera/issues/2983)) ([17fad95](https://github.com/kindlingai/tessera/commit/17fad9525723fb831c57e140eb9e5dfd1a71645b))
* **cuda-head:** raise cuda_trellis_multi min_blocks to 4 for rows 9..=16 on sm_121 ([#2885](https://github.com/kindlingai/tessera/issues/2885)) ([3a9cdd3](https://github.com/kindlingai/tessera/commit/3a9cdd3ea10be5815631fa366734386b2467ff95))
* **cuda-head:** skip unmasked rows in dh_exact and tune sm_121 dualhead ([#2934](https://github.com/kindlingai/tessera/issues/2934)) ([c977ba5](https://github.com/kindlingai/tessera/commit/c977ba513e20b76972e38f5cf3b7c4c293e80686))
* **cuda-head:** tune cuda_ec_mxfp8 wave occupancy and prefill threshold on sm_121 ([#2898](https://github.com/kindlingai/tessera/issues/2898)) ([ef84142](https://github.com/kindlingai/tessera/commit/ef8414210866d542b55abac192ecb49aa81115f3))
* **cuda-head:** tune cuda_fp8_g128_mma min_rows and single-wave mma32 occupancy on sm_121 ([#2910](https://github.com/kindlingai/tessera/issues/2910)) ([0c59fe3](https://github.com/kindlingai/tessera/commit/0c59fe3dd3a3f1a5b139eab3007708cfe10f902e))
* **cuda-head:** use hardware tanh.approx.f32 for BF16 situ_act ([#2949](https://github.com/kindlingai/tessera/issues/2949)) ([df0130f](https://github.com/kindlingai/tessera/commit/df0130ffa282745258e7abb21f898d8edc02b74f))
* **cuda-head:** vectorize gated_add_norm with uint4 loads and full-width register cache ([#2946](https://github.com/kindlingai/tessera/issues/2946)) ([5854192](https://github.com/kindlingai/tessera/commit/585419217cadf94dfbc66b6e0b0d5c6096276fdd))
* **cuda-int8:** add 2-stage weight pipeline with half-sx slicing to i8g_mm ([#2955](https://github.com/kindlingai/tessera/issues/2955)) ([d5f24d3](https://github.com/kindlingai/tessera/commit/d5f24d35f44cd3f9ccea92881a9ca48a3111b2b9))
* **cuda-int8:** fix tall x_bytes load model and set int8_g128 rn=2 at rows 7..=8 on sm_121 ([#2909](https://github.com/kindlingai/tessera/issues/2909)) ([e9fe137](https://github.com/kindlingai/tessera/commit/e9fe137fa4e44273a1c5d0b2a3bbe1ddcccde5a1))
* **cuda-int8:** set warps=8 for M=1 on sm_121 in cuda_int8_g ([#2976](https://github.com/kindlingai/tessera/issues/2976)) ([ae610ad](https://github.com/kindlingai/tessera/commit/ae610ad23a50d249da410022acf3cbd716d3986e))
* **cuda-kernels:** add multi-slot uint4 fast path to hc_post_norm and inject ([#2952](https://github.com/kindlingai/tessera/issues/2952)) ([1667dd4](https://github.com/kindlingai/tessera/commit/1667dd46273449f6c78041838979b5cab11c00c3))
* **cuda-kernels:** add sm_80+ BF16 tensor-core path to cuda_kfly_meld ([#2936](https://github.com/kindlingai/tessera/issues/2936)) ([a9a2910](https://github.com/kindlingai/tessera/commit/a9a2910f7836239f51b29a2ed28c7a541ab86c53))
* **cuda-kernels:** add streaming loads and sm_121 post_min_blocks in cuda_mhc_post_mix ([#2972](https://github.com/kindlingai/tessera/issues/2972)) ([9d052eb](https://github.com/kindlingai/tessera/commit/9d052ebf53e749245f86a187ba93804d28d10581))
* **cuda-kernels:** add uint4 pre_mix and multi-slot cached pre_norm to mhc ([#2950](https://github.com/kindlingai/tessera/issues/2950)) ([47752f9](https://github.com/kindlingai/tessera/commit/47752f9fd6a0033925faee00b35b7939db40a658))
* **cuda-kernels:** add uint4 vectorized register-cached fast path and SFU gate to norm_gate ([#2957](https://github.com/kindlingai/tessera/issues/2957)) ([df3af07](https://github.com/kindlingai/tessera/commit/df3af076b033e58bf710561b8b0b9ef827908c22))
* **cuda-kernels:** raise shared_situ_cuda m1/m2 and bf16 m4 occupancy to 6 blocks/SM on sm_121 ([#2892](https://github.com/kindlingai/tessera/issues/2892)) ([b7d92ff](https://github.com/kindlingai/tessera/commit/b7d92ffc38f2e925484384d34e1738080d84e4c6))
* **cuda-kernels:** set delta cdl_dec_groups=3 and cdl_c64_groups=6 on sm_121 ([#2924](https://github.com/kindlingai/tessera/issues/2924)) ([38876de](https://github.com/kindlingai/tessera/commit/38876de03b9e592e938a16fcf3ba7f171610c53f))
* **cuda-kernels:** set mm_bf16_narrow small_m_max to 72 on sm_121 ([#2915](https://github.com/kindlingai/tessera/issues/2915)) ([c78eea7](https://github.com/kindlingai/tessera/commit/c78eea749a7d4d7434553797be86185e34406425))
* **cuda-kernels:** specialize hc_post norm threads, flags, and syncs ([#3008](https://github.com/kindlingai/tessera/issues/3008)) ([adea879](https://github.com/kindlingai/tessera/commit/adea87924f210d634b3980b75887b203000f2713))
* **cuda-linear:** add 2-stage 48-52 KiB SMEM pipeline to bf16_n256 for sm_121 ([#2959](https://github.com/kindlingai/tessera/issues/2959)) ([3cf5566](https://github.com/kindlingai/tessera/commit/3cf5566754a17221493af1a3733ac61f3a0d7654))
* **cuda-linear:** add evict=2 ld.global.cs and bf16_narrow_n=1024 on sm_121 in cuda_picked_mxfp4 ([#2982](https://github.com/kindlingai/tessera/issues/2982)) ([f6b02aa](https://github.com/kindlingai/tessera/commit/f6b02aa748c7531225d53f5a048e55ec99c6dd43))
* **cuda-linear:** add evict=2 ld.global.cs and M=1 odd-512 K&gt;=1024 handoff on sm_121 ([#2979](https://github.com/kindlingai/tessera/issues/2979)) ([0e8ab18](https://github.com/kindlingai/tessera/commit/0e8ab1834b9158d55588ba98fb9a819e2ad38036))
* **cuda-linear:** cap sm_120 cuda_mxfp8_decode max_rows to 2 ([#3033](https://github.com/kindlingai/tessera/issues/3033)) ([64ebd6d](https://github.com/kindlingai/tessera/commit/64ebd6d2f3df0e325b679c88e47ea7d6af43d4c0))
* **cuda-linear:** default fast_gemv_mxfp8_relu2 load_hint=1 and unroll=1 on sm_121 ([#2984](https://github.com/kindlingai/tessera/issues/2984)) ([6ef1dd5](https://github.com/kindlingai/tessera/commit/6ef1dd559fa8534170eed358897d8c0b4afd6b18))
* **cuda-linear:** default fp8_g128_mv warps=6 for rows 3..=16 on sm_121 ([#2996](https://github.com/kindlingai/tessera/issues/2996)) ([5976774](https://github.com/kindlingai/tessera/commit/5976774601f836db999266992e67109281f1833a))
* **cuda-linear:** disable sm_120 mxfp8_decode narrow path at m=4 ([#3030](https://github.com/kindlingai/tessera/issues/3030)) ([727902d](https://github.com/kindlingai/tessera/commit/727902d9c902fc5110171ea9c20669dadf72f539))
* **cuda-linear:** scale cuda_batched columns to fill sm_121 waves and raise hw16 occupancy ([#2894](https://github.com/kindlingai/tessera/issues/2894)) ([a428cbf](https://github.com/kindlingai/tessera/commit/a428cbf8022b504bb378bf098719fcb229cce72a))
* **cuda-linear:** scale cuda_mm_mxfp8_prefill split-K thresholds for sm_120 ([#2999](https://github.com/kindlingai/tessera/issues/2999)) ([787da7f](https://github.com/kindlingai/tessera/commit/787da7fbbc37cd0e21391a74a7283d3b6f84f072))
* **cuda-linear:** tune cooperative row-per-block MXFP8 decode thresholds on sm_121 ([#2881](https://github.com/kindlingai/tessera/issues/2881)) ([781a774](https://github.com/kindlingai/tessera/commit/781a774aa77a888a294d558919ed7f06d5d8e2e3))
* **cuda-linear:** tune mxfp8_k32 tile and CTA dispatch on sm_121 ([#2905](https://github.com/kindlingai/tessera/issues/2905)) ([13738b2](https://github.com/kindlingai/tessera/commit/13738b293c09ecd01c299d4bcc88fc6544687959))
* **cuda-linear:** tune sm_121 narrow/narrow8 M=3..4 thresholds in cuda_mxfp8_decode ([#2970](https://github.com/kindlingai/tessera/issues/2970)) ([5c3d9e1](https://github.com/kindlingai/tessera/commit/5c3d9e19819c7162c245f708a186255340d2a2cb))
* **cuda-linear:** use streaming load_hint=1 on sm_121 in mxfp8_narrow ([#2974](https://github.com/kindlingai/tessera/issues/2974)) ([f71c697](https://github.com/kindlingai/tessera/commit/f71c697eb9257e0978e662e6f03be39d96ebe12e))
* **cuda-linear:** vectorize BF16 cuda_batched with half-warp and uint4 paths ([#2880](https://github.com/kindlingai/tessera/issues/2880)) ([74108ad](https://github.com/kindlingai/tessera/commit/74108add8e54a979cc865056d1d0ad0212e606b2))
* **cuda-relu2:** tune sm_121 decode evict/min_blocks and prefill mx8_dual_ob ([#2987](https://github.com/kindlingai/tessera/issues/2987)) ([0ea5afd](https://github.com/kindlingai/tessera/commit/0ea5afdbbba715e5d51ac6e7c7ccf018cdee3267))
* **cuda-rocm-attention:** add sm_120+ MX8 FP8 path with BK=64 to qsa_dense ([#2942](https://github.com/kindlingai/tessera/issues/2942)) ([2c55fb2](https://github.com/kindlingai/tessera/commit/2c55fb2d8810a1ec9acfc732ac993e410f9a22ed))
* **cuda-rocm-attention:** add sm_121 wave splits for cuda_decode_sunk and cuda_decode_verify_tc ([#2900](https://github.com/kindlingai/tessera/issues/2900)) ([5e21f2e](https://github.com/kindlingai/tessera/commit/5e21f2e4136b8346dbfb52834e4d6738f0021ada))
* **cuda-rocm-attention:** add tc_kv_l1, fast_exp2, and sm_121 tc_min_blocks=2 in decode ([#2967](https://github.com/kindlingai/tessera/issues/2967)) ([812b32b](https://github.com/kindlingai/tessera/commit/812b32be464f11f0cc1de0cf2088ff7e325d7f77))
* **cuda-rocm-attention:** lower sm_120 fast_delta_rows rec_v_tile=16 threshold to 1024 rows ([#3020](https://github.com/kindlingai/tessera/issues/3020)) ([02ca8ed](https://github.com/kindlingai/tessera/commit/02ca8ede76b73800176b04b82b6d51a724055f9d))
* **cuda-rocm-attention:** set fast_delta_rows small_v_split to 4 on sm_121 ([#2911](https://github.com/kindlingai/tessera/issues/2911)) ([448fefb](https://github.com/kindlingai/tessera/commit/448fefbba10d67aee22a4d08d16f45d1c9cd86b2))
* **cuda-rocm-attention:** tighten MX8 FP8 dynamic shared memory in qsa_dense below 64 KiB ([#2958](https://github.com/kindlingai/tessera/issues/2958)) ([e82f886](https://github.com/kindlingai/tessera/commit/e82f886fecaf88daa8f87ce30602f1cd222e99f0))
* **cuda-rocm-trellis:** cap sm_120 non-MX8 bm=32 at fuse_f16_max_rpe ([#3009](https://github.com/kindlingai/tessera/issues/3009)) ([3ec615f](https://github.com/kindlingai/tessera/commit/3ec615f982c2b4930432ac6660d719385f3f2f06))
* **cuda-rocm-trellis:** lower grouped fc1_load flight to 5.0 ([#3037](https://github.com/kindlingai/tessera/issues/3037)) ([ea7bdd4](https://github.com/kindlingai/tessera/commit/ea7bdd4e7b47078579c6ebf999c775cb772365ab))
* **cuda-rocm-trellis:** raise sm_120 picked_trellis_decode max_rows to 32 and group_min_rows to 2 ([#2991](https://github.com/kindlingai/tessera/issues/2991)) ([c575af2](https://github.com/kindlingai/tessera/commit/c575af26db5ba6029cc8edad4274f68d27025bc5))
* **cuda-rocm-trellis:** use hardware tanh.approx and fast SiLU in moe_prefill ([#2956](https://github.com/kindlingai/tessera/issues/2956)) ([51b1b1b](https://github.com/kindlingai/tessera/commit/51b1b1b398b84941596d55fdb356cd31efb20f79))
* **device-linear:** default fast_gemv_mxfp8 load_hint=1 on sm_121 ([#2977](https://github.com/kindlingai/tessera/issues/2977)) ([d1eb9ea](https://github.com/kindlingai/tessera/commit/d1eb9ea51cda8576386ebdc7ca48d62f3a284c1d))
* **device-linear:** default picked_bf16 bm128_rows_per_expert=49 on sm_121 ([#2993](https://github.com/kindlingai/tessera/issues/2993)) ([563bf51](https://github.com/kindlingai/tessera/commit/563bf5114cbc505049fbc1fd12b6249148161b75))
* **device-linear:** enable stacked_fused_mma16_t at rows=1 and widen mma_t min_blocks=4 on sm_121 ([#2998](https://github.com/kindlingai/tessera/issues/2998)) ([ba970f8](https://github.com/kindlingai/tessera/commit/ba970f8b1fc0d7890056cbb1bec9b1a5f45667e1))
* **device-linear:** lower BF16-input split-K threshold in fast_mm_bf16 on sm_121 ([#2884](https://github.com/kindlingai/tessera/issues/2884)) ([fe441ba](https://github.com/kindlingai/tessera/commit/fe441ba20ef062478f62cf5e6c250b70f26b0a84))
* **device-linear:** set stacked_fused_mma and mma_t min_blocks to 4 on sm_121 ([#2921](https://github.com/kindlingai/tessera/issues/2921)) ([d6ce535](https://github.com/kindlingai/tessera/commit/d6ce5359021c06f0ffb830206ae1147d28e98705))
* **device:** use CUDA SFU sigmoid and tanh.approx.f32 in epilogue and trellis headers ([#2960](https://github.com/kindlingai/tessera/issues/2960)) ([2e18d8d](https://github.com/kindlingai/tessera/commit/2e18d8d56a25dd381c3b08d5d25a64f6d6138a93))
* **intel-linear:** add ROW_CHUNK=4 MXFP8 Split-K and narrow-N BF16 matmul ([#2925](https://github.com/kindlingai/tessera/issues/2925)) ([b7cc98c](https://github.com/kindlingai/tessera/commit/b7cc98c1746a6136c0348fd474a3cd7e718aac29))
* **intel-trellis:** fit ptr_pre in 32 KiB SLM and add prefill-gated tile pairing ([#2922](https://github.com/kindlingai/tessera/issues/2922)) ([21566e9](https://github.com/kindlingai/tessera/commit/21566e9764f153439c91a838a6f36efdb8cce3ea))
* **kernels:** set min_groups_n3=3 for rows 1..=64 on sm_121 in attn_res ([#2981](https://github.com/kindlingai/tessera/issues/2981)) ([1a72ebe](https://github.com/kindlingai/tessera/commit/1a72ebe3a5a19989d930fc915ba824a0e2c28607))
* **kernels:** tune argmax parts, merge_threads, and radix_threads on sm_121 ([#2988](https://github.com/kindlingai/tessera/issues/2988)) ([a213f2c](https://github.com/kindlingai/tessera/commit/a213f2c783bd27950b658d836cf910bfdbda874e))
* **rules:** add 2-trip register cache to wide resid_gate_small and SFU fast math ([#2953](https://github.com/kindlingai/tessera/issues/2953)) ([2faf921](https://github.com/kindlingai/tessera/commit/2faf92100f9d47d234b172ee1674f196a4d6dc58))
* **rules:** add ld.global.cs streaming mode (evict=2) for sm_121 in cuda_picked_mxfp8 ([#2975](https://github.com/kindlingai/tessera/issues/2975)) ([45c7ccf](https://github.com/kindlingai/tessera/commit/45c7ccf25d4c727d13205cf762dee412a7bba438))
* **rules:** add sm_121 mix_min_blocks=2 knob for cuda_picked_mxfp8_mix ([#2971](https://github.com/kindlingai/tessera/issues/2971)) ([6a0f394](https://github.com/kindlingai/tessera/commit/6a0f394aee59a8b7fdab510d06ce978c4f677859))
* **rules:** bound narrow warps and F32 unroll in cuda_bf16_multi on sm_121 ([#2883](https://github.com/kindlingai/tessera/issues/2883)) ([eaa4300](https://github.com/kindlingai/tessera/commit/eaa43002868cd884848fc3328a096c58c1970499))
* **rules:** enable evict and rn=1 for cuda_picked_bf16 on sm_121 ([#2896](https://github.com/kindlingai/tessera/issues/2896)) ([7c479ec](https://github.com/kindlingai/tessera/commit/7c479ecc2f565eb21c7c9b0d41a6e1190a47fe80))
* **rules:** set warps=8 on sm_121 in cuda_gdn_ab ([#2980](https://github.com/kindlingai/tessera/issues/2980)) ([aa6e742](https://github.com/kindlingai/tessera/commit/aa6e7428d2e52d60e960d96ac845c03b8ef043e0))
* **rules:** use streaming loads for read-once activations in resid_gate_norm ([#2965](https://github.com/kindlingai/tessera/issues/2965)) ([a3948d3](https://github.com/kindlingai/tessera/commit/a3948d33cebfe1a3a08a26044a9dd3c96fad5308))
* **tree-attn:** add 16-head and 32-head tensor-core paths to cuda_tree_mla ([#2927](https://github.com/kindlingai/tessera/issues/2927)) ([23a0fb1](https://github.com/kindlingai/tessera/commit/23a0fb1334d36fbb6d90366591e3389550c8f91f))
* **tree-attn:** add BF16 tensor-core path and knobs to cuda_tree_indexer ([#2923](https://github.com/kindlingai/tessera/issues/2923)) ([ebc8702](https://github.com/kindlingai/tessera/commit/ebc87027dd95cd9baa20aac967f2c2e80819902e))
* **tree-attn:** add fast_exp2 and sm_121 mla_bf16_kv_l1 in tree TC attention ([#2969](https://github.com/kindlingai/tessera/issues/2969)) ([0f1b124](https://github.com/kindlingai/tessera/commit/0f1b124e4673c76ce5ff5ad157df0a340b594b19))
* **tree-attn:** add grouped-Q multi-row TC and MX8 FP8 path to cuda_tree_gqa ([#2937](https://github.com/kindlingai/tessera/issues/2937)) ([ec4e2b9](https://github.com/kindlingai/tessera/commit/ec4e2b92ddbeee0963362787efb376f58ea37829))
* **tree-attn:** add Q-tiled multi-row MX8 FP8 path to cuda_tree_indexer ([#2935](https://github.com/kindlingai/tessera/issues/2935)) ([a336008](https://github.com/kindlingai/tessera/commit/a336008f962c9b98fb60fcac56662e8860139d0f))
* **tree-attn:** add sm_120+ MX8 FP8 double-buffered path to cuda_tree_mla ([#2932](https://github.com/kindlingai/tessera/issues/2932)) ([39fe0cf](https://github.com/kindlingai/tessera/commit/39fe0cf085906576552e726a7680161dabbc6b8f))
* **tree-attn:** add sm_120+ MX8 FP8 tensor-core path to cuda_tree_indexer ([#2926](https://github.com/kindlingai/tessera/issues/2926)) ([796da98](https://github.com/kindlingai/tessera/commit/796da988474d1d64f2aa0c8516b50ea8349a4660))
* **tree-attn:** enable qt64_mx8_fp8 for long-context sm_121 trees ([#2989](https://github.com/kindlingai/tessera/issues/2989)) ([b7b125a](https://github.com/kindlingai/tessera/commit/b7b125a7cbc0496c6bb4f62f2d4f0e61005e8fb6))
* **tree-attn:** tune sm_121 split-K waves, occupancy, and cost model ([#2908](https://github.com/kindlingai/tessera/issues/2908)) ([727ed65](https://github.com/kindlingai/tessera/commit/727ed655d734a74cb538d1c055deb034ea1a853b))
* **tree-attn:** vectorize tree_kv_compact with parallel uint4 rows and 2D 2-stage grid ([#2943](https://github.com/kindlingai/tessera/issues/2943)) ([9497741](https://github.com/kindlingai/tessera/commit/949774115b323b563eb1e01cc13fc1895bb7a431))
* **tree-kda:** coalesce state/keep with v_tile=32 and precompute COW schedule ([#2939](https://github.com/kindlingai/tessera/issues/2939)) ([6d495e0](https://github.com/kindlingai/tessera/commit/6d495e081d6b1f72d64c0384fb8a43c57b404a7b))

## [0.7.0](https://github.com/kindlingai/tessera/compare/v0.6.11...v0.7.0) (2026-12-11)


### Features

* **comm:** add mentat rank election, rail, ring, and agreement planners ([#2839](https://github.com/kindlingai/tessera/issues/2839)) ([24c54ce](https://github.com/kindlingai/tessera/commit/24c54ce071b31e34f20dbe2aa68bc4ee5a2c8e45))
* **comm:** add mentat wire client, agent, and RoCE IP lookup ([#2836](https://github.com/kindlingai/tessera/issues/2836)) ([d4dd63d](https://github.com/kindlingai/tessera/commit/d4dd63d17d31c9158abc67c2d748bd9ed8feb75c))
* **serve:** integrate mentat peering, rendezvous, and API announcement ([#2841](https://github.com/kindlingai/tessera/issues/2841)) ([f6e4e40](https://github.com/kindlingai/tessera/commit/f6e4e40c5ad6d4f91339539382f48bd7ce589eaa))
* **settings:** add mentat configuration env vars ([#2834](https://github.com/kindlingai/tessera/issues/2834)) ([48a2fa0](https://github.com/kindlingai/tessera/commit/48a2fa03174a8c63e0978ae308b38d3b1ff59586))
* **speculate:** add opt-in 0-TV draft_temp_cap proposal decoupling ([#2850](https://github.com/kindlingai/tessera/issues/2850)) ([6eb9281](https://github.com/kindlingai/tessera/commit/6eb9281eeacbd7be077f88f1b287a4821f1ecd0c))


### Bug Fixes

* **cuda-attention:** gate i4_v512 MLA dispatch on !kind.is_wide() ([#2847](https://github.com/kindlingai/tessera/issues/2847)) ([e0d5674](https://github.com/kindlingai/tessera/commit/e0d56747febc132fa2c50e721ae237f0eb155ca5))
* **draft:** fall back to drafter root for target_vocab override ([#2846](https://github.com/kindlingai/tessera/issues/2846)) ([24ee977](https://github.com/kindlingai/tessera/commit/24ee9775ac66f6a7637206c18a13a88c0e23500a))
* **engine:** stop padding copies from racing the last row's KV write ([#2843](https://github.com/kindlingai/tessera/issues/2843)) ([3b8b3ae](https://github.com/kindlingai/tessera/commit/3b8b3aeb44e95bd1bd8b19e0b7841c0ecb5c4416))
* **speculate-core:** drop stale verify buckets after a timing regime shift ([#2873](https://github.com/kindlingai/tessera/issues/2873)) ([0992504](https://github.com/kindlingai/tessera/commit/099250425e768e659706f56d9ad4715feeb40b55))


### Performance

* **arx:** overlap direct self-copy with RDMA flight in pipelined gather_rows ([#2851](https://github.com/kindlingai/tessera/issues/2851)) ([10c529e](https://github.com/kindlingai/tessera/commit/10c529ea315456bfdfe008cf783d10fb579e2af9))
* **arx:** overlap ring hop-2 pack and two-shot self unpack with RDMA flight ([#2857](https://github.com/kindlingai/tessera/issues/2857)) ([48efdcb](https://github.com/kindlingai/tessera/commit/48efdcb8224a4c81d5939d65c84dd1a65dbdaaab))
* **cuda-attention:** cache KV cp.async loads in L1 for sm_121 fast_mla_attend ([#2867](https://github.com/kindlingai/tessera/issues/2867)) ([97558d0](https://github.com/kindlingai/tessera/commit/97558d087f02b3ca7182e18a095c27b31378dc4b))
* **cuda-attention:** double-buffer FP8 MLA SMEM and keep Q in regs for low rows ([#2827](https://github.com/kindlingai/tessera/issues/2827)) ([532de22](https://github.com/kindlingai/tessera/commit/532de22baf7724f82a860945bcaad6ec591b661f))
* **cuda-attention:** fuse FP8 MLA KV staging and tune sm_121 DB and reduce ([#2831](https://github.com/kindlingai/tessera/issues/2831)) ([0c9d901](https://github.com/kindlingai/tessera/commit/0c9d9018c5c9d406bef4c9cca0cd9ca45a0ff063))
* **cuda-attention:** pipeline ldmatrix loads in mla_mx8_body ([#2875](https://github.com/kindlingai/tessera/issues/2875)) ([3de9914](https://github.com/kindlingai/tessera/commit/3de9914abe7e9eb36aa8f0abbfd96a58a756314b))
* **cuda-attention:** remove 4096 row cap on fp8_db_max_rows for sm_121 ([#2853](https://github.com/kindlingai/tessera/issues/2853)) ([ad5e896](https://github.com/kindlingai/tessera/commit/ad5e896226feded00a8fc556e873a9a726f95455))
* **cuda-attention:** scale sm_121 fp8 mla64 multi-row key threshold ([#2862](https://github.com/kindlingai/tessera/issues/2862)) ([616de4d](https://github.com/kindlingai/tessera/commit/616de4d9956315235fa6a843f1f8228cccf8525e))
* **cuda-attention:** stream prefill indexer stores and split fp8 accumulators on sm_121 ([#2872](https://github.com/kindlingai/tessera/issues/2872)) ([d0316a4](https://github.com/kindlingai/tessera/commit/d0316a40093ed9471e00d27b17ddc934fba461c6))
* **cuda-attention:** tune fast_indexer sm_121 wave and large-row key tiles ([#2845](https://github.com/kindlingai/tessera/issues/2845)) ([f8d6c03](https://github.com/kindlingai/tessera/commit/f8d6c03c2bde8c04d7398b9ce2fea98643c90807))
* **cuda-kernels:** stream final topk bitonic output directly from registers ([#2833](https://github.com/kindlingai/tessera/issues/2833)) ([81de672](https://github.com/kindlingai/tessera/commit/81de672b30d9146454ce6ca9716bc3eb61b0e972))
* **cuda-kernels:** use 1024-thread 1-CTA/SM row top-k for wide sm_121 contexts ([#2874](https://github.com/kindlingai/tessera/issues/2874)) ([9d9a164](https://github.com/kindlingai/tessera/commit/9d9a164977a8ce278b17626664f13acf432b4cf8))
* **cuda-trellis:** bound mid-row split-K blocks on sm_121 ([#2844](https://github.com/kindlingai/tessera/issues/2844)) ([466d09f](https://github.com/kindlingai/tessera/commit/466d09fb9e6f32b9c0422770017d536387121db5))
* **cuda-trellis:** cache down btab cp.async loads in L1 on sm_121 ([#2868](https://github.com/kindlingai/tessera/issues/2868)) ([44c556a](https://github.com/kindlingai/tessera/commit/44c556a1f82f3fd193108f0775dcbe7eb75fd55c))
* **cuda-trellis:** cap single_ob down_swizzle to L2 budget on sm_121 ([#2849](https://github.com/kindlingai/tessera/issues/2849)) ([a9d4168](https://github.com/kindlingai/tessera/commit/a9d4168bd288980be39d96e7d6a8b0945eab955d))
* **cuda-trellis:** double-buffer smem, alternate pass order, and stream L2-overflow outputs in dtr_prep_fused ([#2830](https://github.com/kindlingai/tessera/issues/2830)) ([2e88b15](https://github.com/kindlingai/tessera/commit/2e88b1549d1c297eaba1a6d7f46dab4c9cbceefb))
* **cuda-trellis:** fix pf_fc1f2 spills, slim fused-cast syncs, and tune sm_121 fuse_max_rpe ([#2840](https://github.com/kindlingai/tessera/issues/2840)) ([b00fc6a](https://github.com/kindlingai/tessera/commit/b00fc6a7ff50daee2c765687693964dd059f2338))
* **cuda-trellis:** lower sm_121 wide MoE decode min_blocks to 2 ([#2866](https://github.com/kindlingai/tessera/issues/2866)) ([1bf6ca8](https://github.com/kindlingai/tessera/commit/1bf6ca8e668e88eeda292d0ea9ef54ba4a3ac7a9))
* **cuda-trellis:** pipeline weight SMEM loads in sm_121 MoE prefill down ([#2865](https://github.com/kindlingai/tessera/issues/2865)) ([52aefa1](https://github.com/kindlingai/tessera/commit/52aefa1b732d2931fb18908abf5a688864eea053))
* **cuda-trellis:** restrict W_DIR on W==2048 MXFP8 prefill to NT&gt;=16 or split-K ([#2761](https://github.com/kindlingai/tessera/issues/2761)) ([0330e17](https://github.com/kindlingai/tessera/commit/0330e17b981eb8c06ade2bb8bfaa9f7685c104c9))
* **cuda-trellis:** spread pf_prep2 gate/up stores across all 256 threads ([#2860](https://github.com/kindlingai/tessera/issues/2860)) ([d2cf8b8](https://github.com/kindlingai/tessera/commit/d2cf8b891982a85d487e9b40b08a8b215a3e6d70))
* **cuda-trellis:** stream large epilogue residual loads and F32 stores in dtr_pre ([#2808](https://github.com/kindlingai/tessera/issues/2808)) ([bf525d0](https://github.com/kindlingai/tessera/commit/bf525d05b95c446fb636024ea393ee58b280e2ac))
* **device-linear:** use BN=64 i8g64 stacked tiles on sm_121 prefill ([#2856](https://github.com/kindlingai/tessera/issues/2856)) ([9d8180b](https://github.com/kindlingai/tessera/commit/9d8180b7d15ec5b178e5222703f0c741ddc7503f))
* **device-linear:** use cooperative row-per-block BF16 GEMV on sm_121 ([#2876](https://github.com/kindlingai/tessera/issues/2876)) ([99f8f87](https://github.com/kindlingai/tessera/commit/99f8f87302ebd5000ff6a7ea80405ca11abe3275))
* **engine-hooks:** add half-power row buckets above FAST_MAX_ROWS ([#2859](https://github.com/kindlingai/tessera/issues/2859)) ([96aa614](https://github.com/kindlingai/tessera/commit/96aa614342ac93d08eeae31d4bf679fbf985d383))
* **gdn:** fit WY kernels in &lt;=32 KiB SMEM and add zero-copy no_spare peeks / Q-less commit ([#2861](https://github.com/kindlingai/tessera/issues/2861)) ([16c01c6](https://github.com/kindlingai/tessera/commit/16c01c6a45e0a7b9827b186132f4d28e65bdf796))
* **kernels:** use wide-row top-k for low-row waves and mid widths on sm_121 ([#2838](https://github.com/kindlingai/tessera/issues/2838)) ([f1b4a6a](https://github.com/kindlingai/tessera/commit/f1b4a6abebc71190c12c0b0d04c3b86d91a5215c))
* **linear:** use 64x128 BF16 prefill matmul for narrow sm_121 shapes ([#2879](https://github.com/kindlingai/tessera/issues/2879)) ([e64320a](https://github.com/kindlingai/tessera/commit/e64320a3db5bf059cd2a6d2cd88a1c7a7ee0a5a6))
* **moe:** key M_TILE and batched split-K by expected tokens per expert and Segments ([#2858](https://github.com/kindlingai/tessera/issues/2858)) ([9532eb5](https://github.com/kindlingai/tessera/commit/9532eb57cf7ad8607d1cfa7bd97cfa0d5c754a02))
* **rules:** use cooperative row-per-block BF16 multi and SwiGLU on sm_121 ([#2878](https://github.com/kindlingai/tessera/issues/2878)) ([784b0ff](https://github.com/kindlingai/tessera/commit/784b0ff35ead7ae9c44c55833b73178936a2f999))
* **speculate:** add 0-TV non-greedy high-M Dirac suffix scaling ([#2848](https://github.com/kindlingai/tessera/issues/2848)) ([e2b7d39](https://github.com/kindlingai/tessera/commit/e2b7d39a7e554cd5087f5c6e186f2f8075e67fa2))


### Miscellaneous

* release 0.7.0 ([9c7ffe2](https://github.com/kindlingai/tessera/commit/9c7ffe2849aa833eb07b40a24afa1350e8f0091c))

## [0.6.11](https://github.com/kindlingai/tessera/compare/v0.6.10...v0.6.11) (2026-12-10)


### Features

* **cuda-dflash:** expose warps and rn_warps tuning knobs ([#2793](https://github.com/kindlingai/tessera/issues/2793)) ([f9caa13](https://github.com/kindlingai/tessera/commit/f9caa134c127859804e09013d7ad35f81c99e415))
* **recipe:** fetch hub weights through a local model-loader ([#2805](https://github.com/kindlingai/tessera/issues/2805)) ([c276295](https://github.com/kindlingai/tessera/commit/c2762957bd496345ed8ec2d2c55b0231f8263def))
* **speculate:** reuse kept prefixes in batch DFly ([#2794](https://github.com/kindlingai/tessera/issues/2794)) ([d527512](https://github.com/kindlingai/tessera/commit/d5275121d9737ee629c664fc693a825b7810d9e7))


### Bug Fixes

* **cuda-dflash:** keep cuda_batched out of the dflash bridge suite ([#2819](https://github.com/kindlingai/tessera/issues/2819)) ([0c3daab](https://github.com/kindlingai/tessera/commit/0c3daab8332096eb2c758c599e955b6f8e66b081))
* **rope:** use high-precision phase reduction at long context ([#1600](https://github.com/kindlingai/tessera/issues/1600)) ([d9abd03](https://github.com/kindlingai/tessera/commit/d9abd0323c05516cd8e8b698ef0adf82617e4697))
* **sizer:** avoid panic in passive runner and skip qwen3-tts projection under sizing ([#2824](https://github.com/kindlingai/tessera/issues/2824)) ([7b6459c](https://github.com/kindlingai/tessera/commit/7b6459c281f79f1e7860badad092a912bba1af91))
* **speculate:** fail followers on a rank message that does not decode ([#2795](https://github.com/kindlingai/tessera/issues/2795)) ([8e6b318](https://github.com/kindlingai/tessera/commit/8e6b3180d7fc0aeb7dca5c30781774daf310a8b6))


### Performance

* **arx:** fuse reduce_scatter with narrow and add_rms_norm ([#2799](https://github.com/kindlingai/tessera/issues/2799)) ([a135e7d](https://github.com/kindlingai/tessera/commit/a135e7d6164a78b83748d31ca2057228ac5c612a))
* **arx:** write local rank output directly in multi-piece two-shot all-reduce ([#2822](https://github.com/kindlingai/tessera/issues/2822)) ([568949f](https://github.com/kindlingai/tessera/commit/568949f569b0ba67b2229d332df3e6bf243b1ed6))
* **cuda-attention:** batch FP8 MLA pointer resolution across warps and optimize MXFP8 softmax ([#2814](https://github.com/kindlingai/tessera/issues/2814)) ([45a1228](https://github.com/kindlingai/tessera/commit/45a1228bcefa57f0b0ac2269bd94afccc50fe58c))
* **cuda-attention:** batch FP8 pointer resolution and optimize MXFP8 softmax in mla64 ([#2821](https://github.com/kindlingai/tessera/issues/2821)) ([d962632](https://github.com/kindlingai/tessera/commit/d962632b76cdf465169014ff66cb5bc10d65d79a))
* **cuda-attention:** optimize mla64 MXFP8 pipeline and gate sm_121 multi-row on context length ([#2809](https://github.com/kindlingai/tessera/issues/2809)) ([046ea79](https://github.com/kindlingai/tessera/commit/046ea79705471e9f337ae2dd762f019c163680ba))
* **cuda-attention:** pre-resolve FP8 KV pointers, overlap rope staging, and pack Q scales ([#2804](https://github.com/kindlingai/tessera/issues/2804)) ([4ccb83a](https://github.com/kindlingai/tessera/commit/4ccb83a9c0c3ccda2713b0b0a44f59b99349b549))
* **cuda-dflash:** fix split-K partial load accounting in cuda_mxfp8_verify ([#2820](https://github.com/kindlingai/tessera/issues/2820)) ([e7bea85](https://github.com/kindlingai/tessera/commit/e7bea85ef3d48a076f8a493546744b9cac61879f))
* **cuda-head:** split tm_swiglu gate and up projections across grid.x when split-K is active ([#2811](https://github.com/kindlingai/tessera/issues/2811)) ([dc963a3](https://github.com/kindlingai/tessera/commit/dc963a3ba7e4e08c23a45045770cda190be03ed1))
* **cuda-kernels:** 12-bit pass-0 radix, warp-shuffle find, and warp-atomic gather in fast_top_k ([#2797](https://github.com/kindlingai/tessera/issues/2797)) ([2863977](https://github.com/kindlingai/tessera/commit/2863977dca6c401bdbee90dacea960022c888813))
* **cuda-kernels:** add 512-thread 2-CTA wide-row top-k path for sm_121 ([#2825](https://github.com/kindlingai/tessera/issues/2825)) ([254589c](https://github.com/kindlingai/tessera/commit/254589c5451df5c7074124478a5d209dec23b035))
* **cuda-linear:** add coalesced warp-dot cuda_batched matmul kernel ([#2815](https://github.com/kindlingai/tessera/issues/2815)) ([eb7edc9](https://github.com/kindlingai/tessera/commit/eb7edc9e6c2fec1da8d6da4e3a2318988bb8a1f1))
* **cuda-linear:** halve barriers and overlap inline X quant in cmx_128_inline_loop ([#2803](https://github.com/kindlingai/tessera/issues/2803)) ([2449726](https://github.com/kindlingai/tessera/commit/2449726dfa9ef4210ef06c4db2d1e193d87201f8))
* **cuda-rocm-trellis:** skip split-K on sm_121 decode when ob &gt;= 48 ([#2813](https://github.com/kindlingai/tessera/issues/2813)) ([a35c263](https://github.com/kindlingai/tessera/commit/a35c26308ee5a805df340dd26e8b85a06667e4be))
* **cuda-trellis:** enable in-L2 fused-cast and swizzle 4 for sm_121 MoE prefill ([#2823](https://github.com/kindlingai/tessera/issues/2823)) ([f127679](https://github.com/kindlingai/tessera/commit/f1276794737130b55bfa357e7195345412aafb09))
* **cuda-trellis:** enable single-OB MoE prefill down when down_pre fits sm_121 L2 ([#2817](https://github.com/kindlingai/tessera/issues/2817)) ([12f185a](https://github.com/kindlingai/tessera/commit/12f185a27bb40bcf2a5bc843699cc909fdb3686d))
* **rules:** unroll multi-row BF16 GEMV weight loads 2x on CUDA ([#2818](https://github.com/kindlingai/tessera/issues/2818)) ([6f0ec7a](https://github.com/kindlingai/tessera/commit/6f0ec7ac0cc18a370fbab5423c94f8adfce7140b))

## [0.6.10](https://github.com/kindlingai/tessera/compare/v0.6.9...v0.6.10) (2026-12-10)


### Features

* **arx,shard:** expose arx_sum rail thresholds and shard:min_gather_elems knobs ([#2774](https://github.com/kindlingai/tessera/issues/2774)) ([445e0d2](https://github.com/kindlingai/tessera/commit/445e0d2160c7529538bb55c5ce302782574efc4e))
* **cuda-head:** expose default-preserving evict knob for cuda_trellis_multi ([#2789](https://github.com/kindlingai/tessera/issues/2789)) ([5df8f61](https://github.com/kindlingai/tessera/commit/5df8f61effea8e358e8fdafc96a288897c4f293b))
* **cuda-rocm-trellis:** expose default-preserving evict knob for trellis MoE decode ([#2770](https://github.com/kindlingai/tessera/issues/2770)) ([1dcaae1](https://github.com/kindlingai/tessera/commit/1dcaae13040a2e13d85abaa78c0a74d741293b29))
* **device-linear:** add evict knob to fast_gemv_bf16 ([#2783](https://github.com/kindlingai/tessera/issues/2783)) ([5a8f8ac](https://github.com/kindlingai/tessera/commit/5a8f8ac20b192064e38752aeb9096b78a6091f04))


### Bug Fixes

* **cuda-dflash:** match refine norm across f32 residual narrowing ([#2787](https://github.com/kindlingai/tessera/issues/2787)) ([83d4470](https://github.com/kindlingai/tessera/commit/83d4470aadd6da5d15efdf7ee9d0246843ee8f54))
* **device-linear:** add bf16 k%128 GEMV tail, fix x_bf16 cost, and guard bf16 intermediates ([#2772](https://github.com/kindlingai/tessera/issues/2772)) ([f65a061](https://github.com/kindlingai/tessera/commit/f65a0618226496bdd5880796a19a0b28814a2c05))
* **engine:** fail DFly follower admit on slot mismatch ([#2771](https://github.com/kindlingai/tessera/issues/2771)) ([ce78c74](https://github.com/kindlingai/tessera/commit/ce78c745b147c1217211a1c41c35f867cd39d268))
* **engine:** fall back to plain own_rows when owned_attn declines ([#2773](https://github.com/kindlingai/tessera/issues/2773)) ([9e83e85](https://github.com/kindlingai/tessera/commit/9e83e854d174069f6a9e26ce9a64c678d528e22f))
* **speculate:** end solo mode when a paused answer resumes ([#2784](https://github.com/kindlingai/tessera/issues/2784)) ([a8283c8](https://github.com/kindlingai/tessera/commit/a8283c82e083ed8e4f9f9795517124bc3efebea3))
* **speculate:** fail DFlash follower admit on slot mismatch ([#2777](https://github.com/kindlingai/tessera/issues/2777)) ([6c8af3a](https://github.com/kindlingai/tessera/commit/6c8af3ab1ec1966c988dfe8a1d076bc7338a0ce7))
* **speculate:** report when a drafter has no prefix reuse ([#2782](https://github.com/kindlingai/tessera/issues/2782)) ([485d9f6](https://github.com/kindlingai/tessera/commit/485d9f6c261fec05a9e4a6fbd34d0ead497e2a73))


### Performance

* **cuda-attention:** pipeline FP8 KV staging in mla64 attend with cp.async ([#2775](https://github.com/kindlingai/tessera/issues/2775)) ([d278d8f](https://github.com/kindlingai/tessera/commit/d278d8f87abbc80bd6940ac6e9435c41ae17e715))
* **intel-linear:** fold MXFP8 scales, double-buffer XMX tiles, and add low-M split-K for intel_mm ([#2767](https://github.com/kindlingai/tessera/issues/2767)) ([7f18a76](https://github.com/kindlingai/tessera/commit/7f18a76742e651d4d7fd7c74cc0030dce7844437))
* **lower:** fold a symmetric clamp into the map's multiply ([#2778](https://github.com/kindlingai/tessera/issues/2778)) ([a7cb401](https://github.com/kindlingai/tessera/commit/a7cb401ae5d72a1cbe245cf14a7ca460596ca493))
* **rope:** read a sliced Q/K source in place in NormRope ([#2779](https://github.com/kindlingai/tessera/issues/2779)) ([72fd0d0](https://github.com/kindlingai/tessera/commit/72fd0d08049c6820c3b3b4fea72578e838e12730))

## [0.6.9](https://github.com/kindlingai/tessera/compare/v0.6.8...v0.6.9) (2026-12-10)


### Features

* **cuda-dflash:** add fused int4_g32 support to GatherDot ([#2728](https://github.com/kindlingai/tessera/issues/2728)) ([dc8cbbe](https://github.com/kindlingai/tessera/commit/dc8cbbed501c951620cb351130f6ee8bf312e0a1))
* **diarize,realtime,trellis:** add Nemotron-3-Diarization, live speaker tags, word timestamps, and 3-platform tuning ([#2726](https://github.com/kindlingai/tessera/issues/2726)) ([46e8bc1](https://github.com/kindlingai/tessera/commit/46e8bc1a9d05ba4d6d453f2488b0a9cb92ef6a75))
* **draft:** auto-overlay drafter target_vocab override ([#2736](https://github.com/kindlingai/tessera/issues/2736)) ([f6b99cb](https://github.com/kindlingai/tessera/commit/f6b99cb69ea9e2ac2bdb27e8b2222eb105e05e4c))
* **engine:** order waiting prompts by virtual finish by default ([#1956](https://github.com/kindlingai/tessera/issues/1956)) ([f41b76c](https://github.com/kindlingai/tessera/commit/f41b76cbd55650661eebdaf76ba0226594b624fe))
* **intel-linear:** add Xe2 SLM-staged QSA block-key pooling rule ([#2648](https://github.com/kindlingai/tessera/issues/2648)) ([1cb6b74](https://github.com/kindlingai/tessera/commit/1cb6b742d83e874b4c3d37e05ed164875d07daa6))


### Bug Fixes

* **cuda-linear:** add missing block_sync before sw[1] compute in cmx_128_inline_loop ([#2731](https://github.com/kindlingai/tessera/issues/2731)) ([c75914b](https://github.com/kindlingai/tessera/commit/c75914bb3e1a71c931fba65f7e03fdd10bc5f1cc))
* **cuda-rocm-trellis:** guard sm_90 acquire fence in dec_fixed_mix_reduce ([#2759](https://github.com/kindlingai/tessera/issues/2759)) ([6c8f51a](https://github.com/kindlingai/tessera/commit/6c8f51aec86c4a362f32d1902a72b46de2a872e4))
* **cuda-rocm-trellis:** wire DEC_PMUL1X_BLK to dec_down_s_mul1_v3 ([#2760](https://github.com/kindlingai/tessera/issues/2760)) ([c1e873a](https://github.com/kindlingai/tessera/commit/c1e873a479a7af65fcf254a160bf314b9748eb6c))
* **cuda-trellis:** fix CTA barrier divergence and fence ordering in fused-cast MoE down ([#2738](https://github.com/kindlingai/tessera/issues/2738)) ([0974cfd](https://github.com/kindlingai/tessera/commit/0974cfdb1a730713a685bd2a8c0040911971a50b))
* **graph:** restore row ownership on tapped models ([#2765](https://github.com/kindlingai/tessera/issues/2765)) ([f2c2357](https://github.com/kindlingai/tessera/commit/f2c2357f8940ad994e874722964425ddc2750a70))
* **platform:** cap host memory at the cgroup v2 limit ([#2746](https://github.com/kindlingai/tessera/issues/2746)) ([8671a46](https://github.com/kindlingai/tessera/commit/8671a46acfebb20d262d27f0d4b5bcfb844cce51))
* **speculate-core:** skip action when a batch round stages nothing ([#2733](https://github.com/kindlingai/tessera/issues/2733)) ([3e7076e](https://github.com/kindlingai/tessera/commit/3e7076ed4d090a1d4b757116ca98f0ef586cf11e))


### Performance

* **arx:** fuse mixed-dtype and two-shot all_reduce with add_rms_norm ([#2745](https://github.com/kindlingai/tessera/issues/2745)) ([5c8a4fe](https://github.com/kindlingai/tessera/commit/5c8a4fef5278eda5a8dc2f73fb96133c92ed2313))
* **attention:** support Keeping::Peeks, no_spare commit, and PDL in ConvTri ([#2704](https://github.com/kindlingai/tessera/issues/2704)) ([688b507](https://github.com/kindlingai/tessera/commit/688b50771f02e7864a688cb1b8a8123b931d0100))
* **bundle:** pack the Qwen4 MTP drafter's experts as MXFP8 ([#2096](https://github.com/kindlingai/tessera/issues/2096)) ([d4a9624](https://github.com/kindlingai/tessera/commit/d4a9624a27cff1890d1dd1c562a3e1e2f6e7bbd7))
* **cuda-attention:** add sm_120 MXFP8 FP8-KV path to fast_mla_attend_64 ([#2729](https://github.com/kindlingai/tessera/issues/2729)) ([9217dd8](https://github.com/kindlingai/tessera/commit/9217dd89896d4401d35136c67697f20726eaad01))
* **cuda-attention:** allow MXFP8 MLA v512 kernels with per-head sinks ([#2753](https://github.com/kindlingai/tessera/issues/2753)) ([1c1d9a4](https://github.com/kindlingai/tessera/commit/1c1d9a4a4bd87e28efd4477c426f3286df428197))
* **cuda-attention:** coalesced 16B partial/output stores in mla_mx8_store_o ([#2756](https://github.com/kindlingai/tessera/issues/2756)) ([d60e4ba](https://github.com/kindlingai/tessera/commit/d60e4ba65c297041f969c2c248642fb9651e729d))
* **cuda-attention:** deduplicate slots per tile in qtile indexer kernels ([#2692](https://github.com/kindlingai/tessera/issues/2692)) ([032eb9c](https://github.com/kindlingai/tessera/commit/032eb9c7cd79e70f6e8e71b769b60522f10ecd25))
* **cuda-attention:** FP16 MMA + packed FP8 V smem in gqa256 for 4 blocks/SM ([#2734](https://github.com/kindlingai/tessera/issues/2734)) ([4ca7e5c](https://github.com/kindlingai/tessera/commit/4ca7e5c70e8d0453b2db565739b3acc1c703ad19))
* **cuda-attention:** optimize sm_120 MXFP8 sparse MLA attend for 3 blocks/SM ([#2754](https://github.com/kindlingai/tessera/issues/2754)) ([34c970e](https://github.com/kindlingai/tessera/commit/34c970e3cae88973fbb2aca44d18cf6c7e3f9ee5))
* **cuda-attention:** warp-shuffle split-K combine in tessera_mla_reduce ([#2755](https://github.com/kindlingai/tessera/issues/2755)) ([7d89afb](https://github.com/kindlingai/tessera/commit/7d89afb4ddda95e94896598143aa7b8c8afb228c))
* **cuda-kernels:** add commit-only WY kernel skipping Q and output ([#2764](https://github.com/kindlingai/tessera/issues/2764)) ([49829c5](https://github.com/kindlingai/tessera/commit/49829c5daa4ec7bfbcbcaae4469025d92f23ac50))
* **cuda-kernels:** clamp hard-forget GDN decay in cuda_delta_tree_wy instead of sequential fallback ([#2740](https://github.com/kindlingai/tessera/issues/2740)) ([95687e0](https://github.com/kindlingai/tessera/commit/95687e06ec4c9a05e958983c027d6e554f10c74b))
* **cuda-kernels:** fuse 4-stream mHC pre-norm and post-mix Sinkhorn ([#2741](https://github.com/kindlingai/tessera/issues/2741)) ([4b0fa6b](https://github.com/kindlingai/tessera/commit/4b0fa6bbe900928cd5297f141f6e39e6c32bbf7f))
* **cuda-kernels:** use wide GDN delta tiles for decode-shaped rows ([#2101](https://github.com/kindlingai/tessera/issues/2101)) ([179d594](https://github.com/kindlingai/tessera/commit/179d5948db26056255cfcf48ccb1a82fae1606f5))
* **cuda-rocm-trellis:** specialize k2/k3/k4_pmul1x_f16 decode MoE kernels ([#2751](https://github.com/kindlingai/tessera/issues/2751)) ([8fd69d7](https://github.com/kindlingai/tessera/commit/8fd69d719b68626de21f70262186849567db072e))
* **cuda-trellis:** direct-load W&gt;=2048 weights for BS=2 MXFP8 prefill and tune sm_121 swizzle ([#2732](https://github.com/kindlingai/tessera/issues/2732)) ([447fd3e](https://github.com/kindlingai/tessera/commit/447fd3e0ba7a380338b7a18b837a24fdb57378aa))
* **cuda-trellis:** extend L2-resident fused-cast MoE down scratch to F32 outputs ([#2743](https://github.com/kindlingai/tessera/issues/2743)) ([945f81e](https://github.com/kindlingai/tessera/commit/945f81e0c1636c80cf191105c36b112217d94fa3))
* **cuda-trellis:** pipeline direct MXFP8 weight loads and pack pair e4m3x4 ([#2735](https://github.com/kindlingai/tessera/issues/2735)) ([b61dd8b](https://github.com/kindlingai/tessera/commit/b61dd8ba57a1e6ea5414a49c685dec834632936a))
* **cuda-trellis:** raise sm_121 decode MoE fc1_split_k_wide to 6 ([#2752](https://github.com/kindlingai/tessera/issues/2752)) ([4dc0d14](https://github.com/kindlingai/tessera/commit/4dc0d147fef8d0108fa5ca0d7c399a00ce57f26e))
* **device-grid:** dispatch Intel P2P one-shot sums and coalesce peer polls ([#2697](https://github.com/kindlingai/tessera/issues/2697)) ([b6b2f27](https://github.com/kindlingai/tessera/commit/b6b2f27e70a744074369b1b82c24886163dd0109))
* **device-linear:** fuse trailing RMS norm into BF16 narrow GEMV and narrow MM ([#2742](https://github.com/kindlingai/tessera/issues/2742)) ([a464139](https://github.com/kindlingai/tessera/commit/a4641397828214654b8400b39741b1f64edf1afc))
* **intel-trellis:** add Xe2 XMX trellis prefill and pointer-routed dispatch ([#2757](https://github.com/kindlingai/tessera/issues/2757)) ([455a703](https://github.com/kindlingai/tessera/commit/455a703865d025c06b6e580af0ff019db92b9a35))
* **intel-trellis:** register WHT and hoisted windows for rows=1 split-K decode ([#2659](https://github.com/kindlingai/tessera/issues/2659)) ([1c91d0d](https://github.com/kindlingai/tessera/commit/1c91d0d9c812317836b55f9f2784edd598f00637))
* **mem:** unpack whole f32 and half-float buffers in one pass ([#2108](https://github.com/kindlingai/tessera/issues/2108)) ([429e7fd](https://github.com/kindlingai/tessera/commit/429e7fdb81138db256d2ccd018a881ce40a8d5a0))
* **metal-attention:** listed GQA attention on simdgroup matrices ([#2054](https://github.com/kindlingai/tessera/issues/2054)) ([3e4efef](https://github.com/kindlingai/tessera/commit/3e4efef6169ddee1498bb13cd3884e80dbfec2d5))
* **vision:** run the GLM-5.3 vision tower with native bf16 activations ([#2758](https://github.com/kindlingai/tessera/issues/2758)) ([5d424ef](https://github.com/kindlingai/tessera/commit/5d424ef877d3e820d576c375c06bdc5604665787))

## [0.6.8](https://github.com/kindlingai/tessera/compare/v0.6.7...v0.6.8) (2026-12-09)


### Bug Fixes

* **ci:** fall back to hosted runners when RUNNERS_* vars are empty on fork PRs ([c504a2b](https://github.com/kindlingai/tessera/commit/c504a2b4b7bdf41626c37bc3a07e97d2ea71b78e))
* **ci:** pin fork fallback for platforms and docker jobs to ubuntu-24.04 ([0fbce26](https://github.com/kindlingai/tessera/commit/0fbce26f2a7b7fdc19692bc21020e4c6c26b0f64))
* **cuda:** guard cp.async wait in mx8_tile for sm_75 ([#2721](https://github.com/kindlingai/tessera/issues/2721)) ([edb435c](https://github.com/kindlingai/tessera/commit/edb435c058435064cd66506a3b6aec4c761d215d))
* **engine,hooks,speculate:** keep host state snapshots above a memory floor ([#2236](https://github.com/kindlingai/tessera/issues/2236)) ([0804ebe](https://github.com/kindlingai/tessera/commit/0804ebeadf397a6d000f640bab65e4680ca953d9))


### Performance

* **cuda-attention,device:** fuse WHT-128 Q/out rotations into MLA int4 attend & reduce ([#2714](https://github.com/kindlingai/tessera/issues/2714)) ([8eab045](https://github.com/kindlingai/tessera/commit/8eab045091c744672d1ead4096f71fff3cae34a8))
* **cuda-rocm-trellis:** extend dense MXFP8 prefill to k1p5, tighten smem, add live parity test ([#2717](https://github.com/kindlingai/tessera/issues/2717)) ([40166e8](https://github.com/kindlingai/tessera/commit/40166e8b89e00df839d53dce1669cd84155c661a))
* **cuda-trellis:** avoid sm_121 prefill wave tails and over-split-K ([#2715](https://github.com/kindlingai/tessera/issues/2715)) ([11204d4](https://github.com/kindlingai/tessera/commit/11204d4957df7aa4daee62d78f565594127a81fb))
* **cuda-trellis:** extend MXFP8 dense prefill to mul1_f16 weights ([#2723](https://github.com/kindlingai/tessera/issues/2723)) ([c99d55a](https://github.com/kindlingai/tessera/commit/c99d55af40b027184306aeddbaf71c58719cd249))
* **cuda-trellis:** extend sm_121 fused MoE decode and low-rpe prefill ([#2722](https://github.com/kindlingai/tessera/issues/2722)) ([ec87fe3](https://github.com/kindlingai/tessera/commit/ec87fe339e4356757731672f5474c6c56916fa50))
* **cuda-trellis:** zero fused-cast MoE down slices in L2 and tune sm_121 narrow FFN ([#2718](https://github.com/kindlingai/tessera/issues/2718)) ([a0d422e](https://github.com/kindlingai/tessera/commit/a0d422ebb9b9b31bb6d08cc90823bff1b29d1f08))
* **device-linear,cuda-linear:** tune sm_121 MXFP8 r64 and mid-batch split-K ([#2712](https://github.com/kindlingai/tessera/issues/2712)) ([51473ee](https://github.com/kindlingai/tessera/commit/51473ee118b94921160b619f925a95cca364446c))
* **speculate:** prefill several prompts in one BatchMtp launch ([#2253](https://github.com/kindlingai/tessera/issues/2253)) ([1a5449d](https://github.com/kindlingai/tessera/commit/1a5449d292c6290431a9336eb731fbebd2d0e798))

## [0.6.7](https://github.com/kindlingai/tessera/compare/v0.6.6...v0.6.7) (2026-12-09)


### Features

* **bundle:** let callers set an embedding model's launch shape ([#2652](https://github.com/kindlingai/tessera/issues/2652)) ([d7dd550](https://github.com/kindlingai/tessera/commit/d7dd55026fbaca7781530f3a4c4dd7847677efa7))
* **codec:** add portable modded_dac streaming audio codec ([#2496](https://github.com/kindlingai/tessera/issues/2496)) ([bb958ca](https://github.com/kindlingai/tessera/commit/bb958ca3320226af516b0e8d4d6711ca168592e5))
* **codec:** add portable Qwen3-TTS 12Hz speech tokenizer and ECAPA speaker encoder ([#2511](https://github.com/kindlingai/tessera/issues/2511)) ([b958f4e](https://github.com/kindlingai/tessera/commit/b958f4e2a39d6b0cc7767ba78547161ac49c2623))
* **command,tasks:** add top-level transcribe CLI command ([#2498](https://github.com/kindlingai/tessera/issues/2498)) ([705c6b0](https://github.com/kindlingai/tessera/commit/705c6b028a112d8218ce4cae326e561083f8a4c5))
* **composites:** let a want name the trace that declares its composite ([#2650](https://github.com/kindlingai/tessera/issues/2650)) ([b58fb0c](https://github.com/kindlingai/tessera/commit/b58fb0c85b621c9c242f7ca9c59ba19dc7c129b9))
* **cuda:** add sm_70 tuning defaults and enable attention and fused kernels ([#2259](https://github.com/kindlingai/tessera/issues/2259)) ([ffc90c7](https://github.com/kindlingai/tessera/commit/ffc90c7dcb1e17e255ce5538e046e6a912a2a751))
* **cuda:** enable fp16_tile for MXFP8 matmul and k32 kernels on sm_70 ([#2380](https://github.com/kindlingai/tessera/issues/2380)) ([7317b38](https://github.com/kindlingai/tessera/commit/7317b389ec4dd3b2179ead996b99d44d9a2acce4))
* **device-grid:** fuse Intel one-shot push all-reduce into norm and hc_post ([#2451](https://github.com/kindlingai/tessera/issues/2451)) ([9dfd082](https://github.com/kindlingai/tessera/commit/9dfd08272b32c977b67b297614b3159f6662ff19))
* **drama3,checkpoint,bundle:** add Drama-3 backbone and fish_omni EXLR8 support ([#2495](https://github.com/kindlingai/tessera/issues/2495)) ([debbcd5](https://github.com/kindlingai/tessera/commit/debbcd53eed7c5fa8f79ccac3887c5d02b230f2f))
* **drama3,engine,bundle:** add StepRunner and Drama-3 Dual-AR tower runner ([#2497](https://github.com/kindlingai/tessera/issues/2497)) ([d9c2254](https://github.com/kindlingai/tessera/commit/d9c22543a3ff1ec8246608bd2d0aecde3ac9bccb))
* **glm53f:** add GLM-5.3-Flash multimodal vision support ([#2561](https://github.com/kindlingai/tessera/issues/2561)) ([485ec4b](https://github.com/kindlingai/tessera/commit/485ec4b0be5ec0396b9e95557e83822f7ad00601))
* **graph,composites:** let a composite name inside nodes as taps ([#2580](https://github.com/kindlingai/tessera/issues/2580)) ([e3d4dd3](https://github.com/kindlingai/tessera/commit/e3d4dd354b0546801ffd2f5699cc56232d65671a))
* **graph,lower:** open composites, proven on hc down+inject ([#2516](https://github.com/kindlingai/tessera/issues/2516)) ([8c0b24f](https://github.com/kindlingai/tessera/commit/8c0b24f266cf0adb2d1875531b1c5ba50722e07f))
* **graph:** support ragged overlapping EP windows and dynamic balance kernels ([#2327](https://github.com/kindlingai/tessera/issues/2327)) ([79c07ce](https://github.com/kindlingai/tessera/commit/79c07ce6dc1f3ef2536b2e35d4096d46ecef8def))
* **hooks,tasks:** support multi-token think markers up to four tokens ([#2675](https://github.com/kindlingai/tessera/issues/2675)) ([bc86b6f](https://github.com/kindlingai/tessera/commit/bc86b6f1e97d1d4c9364b227ac0100ce7106d48a))
* **linear:** add mxint8 block form for dense weights on CUDA ([#2004](https://github.com/kindlingai/tessera/issues/2004)) ([ec10de7](https://github.com/kindlingai/tessera/commit/ec10de708304dd357f7bec00c26c7ad98b795bb9))
* **models-dense,bundle-dense:** add Qwen3-TTS 12Hz Talker, Code Predictor, and Dual-AR runner ([#2537](https://github.com/kindlingai/tessera/issues/2537)) ([ab88d54](https://github.com/kindlingai/tessera/commit/ab88d54076daeac4712679ffc471b2bd52ae803a))
* **models,bundle:** add Nemotron-3.5-ASR-Streaming FastConformer and RNN-T ([#2510](https://github.com/kindlingai/tessera/issues/2510)) ([9036d6c](https://github.com/kindlingai/tessera/commit/9036d6cb86a106b43b47b8fae1b18c9520eb876f))
* **models,bundle:** add portable Silero VAD v5 model and runner ([#2574](https://github.com/kindlingai/tessera/issues/2574)) ([aa279b8](https://github.com/kindlingai/tessera/commit/aa279b89a4d1dae76cbc2336e4f25095b89e7d0c))
* **models,cuda-kernels:** read the HyperConn up-mix as a named composite ([#2569](https://github.com/kindlingai/tessera/issues/2569)) ([47769fc](https://github.com/kindlingai/tessera/commit/47769fc480195590b680d4ac6e4b7c62f05c7ea5))
* **models,rules:** read the Ergo expert mix as a named composite ([#2582](https://github.com/kindlingai/tessera/issues/2582)) ([b9ae36e](https://github.com/kindlingai/tessera/commit/b9ae36ebcd3ae9a739546c8dde26d315e5f30c85))
* **models,rules:** read the gated RMS norm as a named composite ([#2685](https://github.com/kindlingai/tessera/issues/2685)) ([2450043](https://github.com/kindlingai/tessera/commit/24500431ce02cc3c4af85d44c0ded88062cff860))
* **models,rules:** read the KDA gates as named composites ([#2633](https://github.com/kindlingai/tessera/issues/2633)) ([10e23fd](https://github.com/kindlingai/tessera/commit/10e23fdcd1d47f090576137ad1fd65859b3bd24f))
* **models,rules:** read the MXFP8 up-mix from the named composite ([#2699](https://github.com/kindlingai/tessera/issues/2699)) ([5f1f06d](https://github.com/kindlingai/tessera/commit/5f1f06d94bdf9c69ad0c5b5f24e05f876f0d1a3b))
* **models,rules:** read the SiTU gate and up as named composites ([#2688](https://github.com/kindlingai/tessera/issues/2688)) ([a2ceb3f](https://github.com/kindlingai/tessera/commit/a2ceb3f58a0bdfa53698db2e886d5a42edd16e30))
* **realtime,tasks,serve:** wire Silero VAD v5 detector and --vad flag into /v1/realtime ([#2599](https://github.com/kindlingai/tessera/issues/2599)) ([442a3cc](https://github.com/kindlingai/tessera/commit/442a3cc47d86ac1395ed14b29c07a932a58566ca))
* **rules:** read the Metal up-mix from the named composite ([#2702](https://github.com/kindlingai/tessera/issues/2702)) ([ec6a352](https://github.com/kindlingai/tessera/commit/ec6a352d3ef214248cf91850e4660918f5edfb7b))
* **speech,serve,http,tasks:** add Drama-3 TTS prompt formatting and speech HTTP routes ([#2492](https://github.com/kindlingai/tessera/issues/2492)) ([353c153](https://github.com/kindlingai/tessera/commit/353c153007c20ebc327189b462fac585cdb8458b))
* **speech,serve:** wire Drama-3 streaming scheduler and --task speech ([#2545](https://github.com/kindlingai/tessera/issues/2545)) ([77f6f22](https://github.com/kindlingai/tessera/commit/77f6f227c1bbbd17858d0684dc6ea9d460a0175d))
* **speech,tasks,bundle:** wire Qwen3-TTS 12Hz into --task speech and /v1/audio/{speech,voices} ([#2605](https://github.com/kindlingai/tessera/issues/2605)) ([e22584f](https://github.com/kindlingai/tessera/commit/e22584ff1cd348be3145c18d9cd14fe0453d5810))
* **ws,realtime,http,tasks,serve:** add tessera-ws, OpenAI Realtime WS, and streaming ASR serve task ([#2506](https://github.com/kindlingai/tessera/issues/2506)) ([3479eff](https://github.com/kindlingai/tessera/commit/3479effdfde7cdfe637786b7e87df65062da9305))


### Bug Fixes

* **attention,bundle:** align causal_conv_rows tap order and bar rocm_decode_sunk in f16_decoder_recipe ([#2595](https://github.com/kindlingai/tessera/issues/2595)) ([20cce0c](https://github.com/kindlingai/tessera/commit/20cce0c3d385324e5a41bb5219677f5a0e8e31be))
* **attention:** model CUDA delta_rows K&gt;64 register spills in cost model ([#2668](https://github.com/kindlingai/tessera/issues/2668)) ([932a2e5](https://github.com/kindlingai/tessera/commit/932a2e55bba5411d2ef95def88c0aa67ef3f7918))
* **checkpoint,platform:** bound direct-read staging pool and trim glibc arenas ([#2242](https://github.com/kindlingai/tessera/issues/2242)) ([85b17c6](https://github.com/kindlingai/tessera/commit/85b17c6e5266f8aab4055523a5e956ef5220d019))
* **composites:** name the raw wants list so direct reads fail to build ([#2575](https://github.com/kindlingai/tessera/issues/2575)) ([1800ac2](https://github.com/kindlingai/tessera/commit/1800ac22c5cc0edeabd73e398f7739d0a8486fa8))
* **device-linear:** add block_sync before sm.out union reuse in st_stacked_64 ([#2581](https://github.com/kindlingai/tessera/issues/2581)) ([f98d975](https://github.com/kindlingai/tessera/commit/f98d97542321136d76d9a63c91fc37fc2fb85f3f))
* **gpukit:** offer the Intel backend from an Intel-only build ([#2103](https://github.com/kindlingai/tessera/issues/2103)) ([bb4515e](https://github.com/kindlingai/tessera/commit/bb4515ed382e41447a95e536ecfab5214dce8c88))
* **hooks:** prevent cross-slot RING KV forks in admit_exact_drop ([#2536](https://github.com/kindlingai/tessera/issues/2536)) ([720cb7b](https://github.com/kindlingai/tessera/commit/720cb7baf1cf8b5af0bd926298f40882a4d54ff5))
* **lower,composites:** keep the declined-bodies list linkable on Linux ([#2572](https://github.com/kindlingai/tessera/issues/2572)) ([fec9a75](https://github.com/kindlingai/tessera/commit/fec9a7508ac1aa129a982be00b45383b7ea88fff))
* **lower,cuda-head:** stop reader scans at the last reader ([#2684](https://github.com/kindlingai/tessera/issues/2684)) ([671052d](https://github.com/kindlingai/tessera/commit/671052d3ef7a0d4a4ef0eee86eb260b3312f2515))
* **lower:** keep timing misses out of the timed memo ([#2477](https://github.com/kindlingai/tessera/issues/2477)) ([cdcaf4c](https://github.com/kindlingai/tessera/commit/cdcaf4c148f20f91abc0148e9618057df1098aef))
* **lower:** stop PostGateNorm reshape peeling at root nodes ([#2499](https://github.com/kindlingai/tessera/issues/2499)) ([c50bd95](https://github.com/kindlingai/tessera/commit/c50bd95414ff1727103aed242f2f991a7d911e4d))
* **rules:** allow mixed-dtype w_fb and rows&lt;=16 in cuda_kda_ab with calibrated load model ([#2662](https://github.com/kindlingai/tessera/issues/2662)) ([d1e38af](https://github.com/kindlingai/tessera/commit/d1e38af2b25d25bba8377eb149fec4b78ba324ba))
* **rules:** remove arbitrary MAX_ROWS=1024 cap in cuda_resid_gate_norm ([#2503](https://github.com/kindlingai/tessera/issues/2503)) ([d7a6adc](https://github.com/kindlingai/tessera/commit/d7a6adc149a048cc68e7651db52f0aaa5961da1b))
* **speculate:** flush pending MTP rows when a dual batch request finishes ([#2573](https://github.com/kindlingai/tessera/issues/2573)) ([79ef8ae](https://github.com/kindlingai/tessera/commit/79ef8aeeea235d70cb30269e737691c16f7767bf))


### Performance

* **attention,rocm-linear:** fuse 1D bias + SiLU into ROCm conv prefill kernel ([#2507](https://github.com/kindlingai/tessera/issues/2507)) ([95f4807](https://github.com/kindlingai/tessera/commit/95f4807b06d6bc01441f39d3ae596878db5becca))
* **attention:** fuse NoPE MLA KV-prep into mla_kv_scatter ([#2691](https://github.com/kindlingai/tessera/issues/2691)) ([1a41739](https://github.com/kindlingai/tessera/commit/1a4173918a1f7ad890dae85a6b3575ca67888cb6))
* **bundle-dense:** batch and parallelize Qwen3-TTS TextProjector prompt embeddings ([#2612](https://github.com/kindlingai/tessera/issues/2612)) ([cc4bee7](https://github.com/kindlingai/tessera/commit/cc4bee7804c2d5f952f627f6de05a58b83c7934e))
* **codegen,lower,rules,rocm-linear:** gfx12 DPP/permlane shfl_xor, GQA int4 Hadamard KV, and MoE FP8 WMMA prefill ([#2591](https://github.com/kindlingai/tessera/issues/2591)) ([9755858](https://github.com/kindlingai/tessera/commit/9755858e98a3ddf6288af4068cdf46668ff90911))
* **cuda-attention:** add 3-stage KV ring for sparse BF16 mla64 ([#2673](https://github.com/kindlingai/tessera/issues/2673)) ([e39f5b2](https://github.com/kindlingai/tessera/commit/e39f5b2c1ea3fd4c5f9b90c5ed53421b4c4218db))
* **cuda-attention:** add 8-warp float4 TILE_W=32 kernel for multi-row cuda_delta_dec_fast ([#2672](https://github.com/kindlingai/tessera/issues/2672)) ([bbfd7c4](https://github.com/kindlingai/tessera/commit/bbfd7c4d529614b2acd37684fdf201b4f61da905))
* **cuda-attention:** add MlaNoPe (D=512) tensor-core MLA for 16/32-head TP ([#2602](https://github.com/kindlingai/tessera/issues/2602)) ([fb1c74c](https://github.com/kindlingai/tessera/commit/fb1c74c9b550733a8a8a8aaafc7d4617b1acad0f))
* **cuda-attention:** add no_spare peek skip and Q-less commit kernel for fast_delta ([#2693](https://github.com/kindlingai/tessera/issues/2693)) ([fccbe5a](https://github.com/kindlingai/tessera/commit/fccbe5ae26ee2d30babebb017b18c60e267fd1ae))
* **cuda-attention:** add wave-aligned MLA split-K for sm_121 ([#2505](https://github.com/kindlingai/tessera/issues/2505)) ([8362f9f](https://github.com/kindlingai/tessera/commit/8362f9f876fe8a92fc2b4eacbb6035c6c0588158))
* **cuda-attention:** extend wave-aware indexer_qt_tile sizing to prefill rows on sm_121 ([#2687](https://github.com/kindlingai/tessera/issues/2687)) ([3482b5a](https://github.com/kindlingai/tessera/commit/3482b5ac3dadc28c3ff9f009fd7c5976f1a976ba))
* **cuda-attention:** pipeline BF16 indexer with 64-key cp.async and sm_121 wave tiles ([#2523](https://github.com/kindlingai/tessera/issues/2523)) ([bfcdc7f](https://github.com/kindlingai/tessera/commit/bfcdc7feb3402cf448bc3518d3779d1fabe27f5f))
* **cuda-attention:** swap fast_delta_rec grid for L2 scratch reuse and vectorize I/O ([#2708](https://github.com/kindlingai/tessera/issues/2708)) ([7964138](https://github.com/kindlingai/tessera/commit/7964138fe507ee32f27778fbd6c64c5ce08cac7f))
* **cuda-attention:** swizzle MLA shared memory and remove bank conflicts ([#2557](https://github.com/kindlingai/tessera/issues/2557)) ([46d7d7a](https://github.com/kindlingai/tessera/commit/46d7d7a47ba426d51f6437c4d76c9175141dced3))
* **cuda-attention:** swizzle mla64 KV, cache sparse IDs, and pack multi-row TP prefill ([#2608](https://github.com/kindlingai/tessera/issues/2608)) ([eb08232](https://github.com/kindlingai/tessera/commit/eb08232ad6a984e3035f7500999b6286c3155b25))
* **cuda-dflash:** double-buffer SMEM and overlap X/W loads in cuda_mxfp8_verify ([#2606](https://github.com/kindlingai/tessera/issues/2606)) ([2d1deea](https://github.com/kindlingai/tessera/commit/2d1deea47be0342f2d70b3a6ab9dd27a44ed0f21))
* **cuda-dflash:** specialize F32 path, warp-0 softmax, and streaming stores in kar_mix ([#2515](https://github.com/kindlingai/tessera/issues/2515)) ([33afccb](https://github.com/kindlingai/tessera/commit/33afccb452128ec7b570bb812a7f5e28186c8d3d))
* **cuda-head,cuda-linear:** add Tensor Core FP16 MMA kernel for batched fp8_g128 ([#2601](https://github.com/kindlingai/tessera/issues/2601)) ([169d0b3](https://github.com/kindlingai/tessera/commit/169d0b3d85c546f3c82aafb9852e69c8e15ecef2))
* **cuda-head:** add fused cuda_gated_add_norm for MoE shared combine ([#2625](https://github.com/kindlingai/tessera/issues/2625)) ([22fac4e](https://github.com/kindlingai/tessera/commit/22fac4ed83ffb0811e32da042b822e13adb6117b))
* **cuda-head:** add multi-output and SwiGLU K4 trellis decode kernels ([#2578](https://github.com/kindlingai/tessera/issues/2578)) ([da4665b](https://github.com/kindlingai/tessera/commit/da4665b6013fc09fe21c6c13ae3084cb2749d570))
* **cuda-head:** generalize cuda_trellis_multi and SwiGLU to K=1.5..4 trellis forms ([#2609](https://github.com/kindlingai/tessera/issues/2609)) ([a0e49ea](https://github.com/kindlingai/tessera/commit/a0e49ea8de777923b1241ba8cfea6933b89e4591))
* **cuda-head:** stream 8-group L2::256B weight tiles in fp8_g128_mma ([#2655](https://github.com/kindlingai/tessera/issues/2655)) ([6c20eea](https://github.com/kindlingai/tessera/commit/6c20eea873da8f073bb7319b1f2fd4c6b5216db1))
* **cuda-kernels,lower:** add zero-smem CUDA Mamba-2 grouped norm-after-gate kernel ([#2500](https://github.com/kindlingai/tessera/issues/2500)) ([8937f3f](https://github.com/kindlingai/tessera/commit/8937f3f1db934662e1ed8e62c102099f5e209bc7))
* **cuda-kernels:** add 32-col V-tile mode (twy_wide) for cuda_delta_tree_wy on sm_121 ([#2502](https://github.com/kindlingai/tessera/issues/2502)) ([738975f](https://github.com/kindlingai/tessera/commit/738975fabc41842fbee59aa0e98f2541a848f8b0))
* **cuda-kernels:** fuse 128-element warp bitonic sort and tune sm_121 top-k ([#2517](https://github.com/kindlingai/tessera/issues/2517)) ([bfd1a52](https://github.com/kindlingai/tessera/commit/bfd1a522301b63ef3b8e8c6191bcf99299caf515))
* **cuda-kernels:** pack u64 pairs and fuse 256-elem warp bitonic sort in fast_top_k ([#2686](https://github.com/kindlingai/tessera/issues/2686)) ([c4b173e](https://github.com/kindlingai/tessera/commit/c4b173e4cf2343fdabae6c88a3e2380ada55915d))
* **cuda-kernels:** use Tensor Core MMA for L@rhs and CQ@u in delta_tree_wy_128 ([#2529](https://github.com/kindlingai/tessera/issues/2529)) ([922ea4a](https://github.com/kindlingai/tessera/commit/922ea4a2279492ed351a146f28de05c1a1e675e3))
* **cuda-linear:** add inline-prep streaming-X path for narrow-N MXFP8 prefill ([#2700](https://github.com/kindlingai/tessera/issues/2700)) ([e133c19](https://github.com/kindlingai/tessera/commit/e133c198638132d6520ebf1f00d16ceae8173516))
* **cuda-linear:** double-buffer f16 relu2 prefill weights with cp.async.ca ([#2619](https://github.com/kindlingai/tessera/issues/2619)) ([4a742e8](https://github.com/kindlingai/tessera/commit/4a742e8fe298959aed9a348a3d4d1fecdb753b65))
* **cuda-linear:** floor split-K count in pick_split_k to avoid wave tails ([#2694](https://github.com/kindlingai/tessera/issues/2694)) ([89ecb25](https://github.com/kindlingai/tessera/commit/89ecb25d5aacb83cb35a092d4e9eda027666981a))
* **cuda-linear:** L2-cache Split-K partials, swizzle Split-K tiles, and stream reduce loads ([#2514](https://github.com/kindlingai/tessera/issues/2514)) ([8b07d92](https://github.com/kindlingai/tessera/commit/8b07d92f2cf414fa6e7c30dc4b83a0025cd96ede))
* **cuda-linear:** lower mxfp8 prefill min_n from 128 to 16 for narrow projections ([#2616](https://github.com/kindlingai/tessera/issues/2616)) ([0829276](https://github.com/kindlingai/tessera/commit/08292769598a66c5559346fb28ae5e1a4c20afe5))
* **cuda-linear:** raise sm_121 MXFP8 narrow limits and 4-CTA Nar8 occupancy ([#2579](https://github.com/kindlingai/tessera/issues/2579)) ([10a2e6e](https://github.com/kindlingai/tessera/commit/10a2e6e3e033e2c2952ca1804a8ad46d64e9e72a))
* **cuda-linear:** stage 8-group uint4 streaming weight loads in cuda_fp8_g128 ([#2534](https://github.com/kindlingai/tessera/issues/2534)) ([b26991d](https://github.com/kindlingai/tessera/commit/b26991d3cad9a2be219747b466d67f4d8085c9a7))
* **cuda-linear:** use zero-smem hardware e4m3 decode and rn=1 default in cuda_fp8_g128 ([#2521](https://github.com/kindlingai/tessera/issues/2521)) ([0e813d9](https://github.com/kindlingai/tessera/commit/0e813d96ec239d2a7c895512e21a30cfcf766f51))
* **cuda-rocm-attention,engine,tasks:** native bf16 packed FA2 and strided QKV peeling ([#2589](https://github.com/kindlingai/tessera/issues/2589)) ([9fdfb3a](https://github.com/kindlingai/tessera/commit/9fdfb3a0c32ad20cf0e4652a0ab8e9cc03004e30))
* **cuda-rocm-attention:** add sub-warp 128-bit D=64 BF16 decode and single-row routing ([#2613](https://github.com/kindlingai/tessera/issues/2613)) ([cdc528e](https://github.com/kindlingai/tessera/commit/cdc528e188151bba2af537482ece236d86337c55))
* **cuda-rocm-attention:** double-buffer BF16 KV staging and fuse softmax-PV in packed FA2 ([#2643](https://github.com/kindlingai/tessera/issues/2643)) ([919f088](https://github.com/kindlingai/tessera/commit/919f088c651c41c258aa5131bbd5ddb486ae7f48))
* **cuda-rocm-attention:** eliminate D=256 ROCm flash_sunk register spills ([#2528](https://github.com/kindlingai/tessera/issues/2528)) ([3ddbbb6](https://github.com/kindlingai/tessera/commit/3ddbbb6b1b4d14a4136f3f83005eb51ab2565165))
* **cuda-rocm-attention:** enable 1D bias fusion in CUDA single and tri-stream conv ([#2509](https://github.com/kindlingai/tessera/issues/2509)) ([cc1618d](https://github.com/kindlingai/tessera/commit/cc1618d131eebc35bf34597cba6c444553b8c357))
* **cuda-rocm-attention:** fuse 1D bias into ROCm single and tri-stream conv kernels ([#2494](https://github.com/kindlingai/tessera/issues/2494)) ([8a88582](https://github.com/kindlingai/tessera/commit/8a885821b8b6e6c368f9d88c0391700d6774de30))
* **cuda-rocm-trellis:** add adaptive sm_121 fc1_split_k_wide for wide MoE decode ([#2679](https://github.com/kindlingai/tessera/issues/2679)) ([8585eac](https://github.com/kindlingai/tessera/commit/8585eace5e28f6e654c6d8ff74f29d9888d63ac1))
* **cuda-rocm-trellis:** fuse deterministic fixed-order mix into picked_trellis_dec_down ([#2660](https://github.com/kindlingai/tessera/issues/2660)) ([355037f](https://github.com/kindlingai/tessera/commit/355037f7aafbef07e9c8a1ea938dde9f70c503a7))
* **cuda-rocm-trellis:** share multi-suh trellis prep across non-trellis siblings ([#2646](https://github.com/kindlingai/tessera/issues/2646)) ([f27e09a](https://github.com/kindlingai/tessera/commit/f27e09a4946f0a6f19930549e5a39fe4af008ef4))
* **cuda-rocm-trellis:** specialize BOOK_MCG k2/k3/k4 MoE decode and prefill kernels ([#2628](https://github.com/kindlingai/tessera/issues/2628)) ([b561cfc](https://github.com/kindlingai/tessera/commit/b561cfccefe42d5b0cdab23bdff9d4f89d2d9e8c))
* **cuda-rocm-trellis:** specialize BOOK_MCG k2/k3/k4 picked MoE kernels ([#2644](https://github.com/kindlingai/tessera/issues/2644)) ([ca1b9f0](https://github.com/kindlingai/tessera/commit/ca1b9f0e1d80e0f5941e517c5511584a6626afb5))
* **cuda-rocm-trellis:** specialize BOOK_PMCGX K4 and bypass SMEM for single-block K4 ([#2539](https://github.com/kindlingai/tessera/issues/2539)) ([e4bacb5](https://github.com/kindlingai/tessera/commit/e4bacb5a7050df7e96137d43e1680721cc5a317e))
* **cuda-rocm-trellis:** specialize K2=3/4 dense decode and prefill kernels ([#2338](https://github.com/kindlingai/tessera/issues/2338)) ([7651e36](https://github.com/kindlingai/tessera/commit/7651e36dd18aa6bbdd8a2ff0d630e2ddd14f81f4))
* **cuda-rocm-trellis:** specialize mul1-f16 decode and pipeline 2-row staging in dtr_m1f2 ([#2658](https://github.com/kindlingai/tessera/issues/2658)) ([c79ee22](https://github.com/kindlingai/tessera/commit/c79ee2285247f9ea91298ab7a50fd05ccf20297a))
* **cuda-rocm-trellis:** specialize ptr_pf k2_gen with double-buffered staging ([#2707](https://github.com/kindlingai/tessera/issues/2707)) ([7c8196a](https://github.com/kindlingai/tessera/commit/7c8196a2ce682c8bb9a168ebf97e98a40c53d0ea))
* **cuda-trellis:** add Blackwell MXFP8 m16n8k32 prefill path for k1p5 pmul1x_f16 ([#2680](https://github.com/kindlingai/tessera/issues/2680)) ([dbdecd5](https://github.com/kindlingai/tessera/commit/dbdecd54a4d6a7ce310e90dd607b48d5cda95f1e))
* **cuda-trellis:** add mul1 mixed-bit MoE decode and prefill kernels ([#2590](https://github.com/kindlingai/tessera/issues/2590)) ([cb837e0](https://github.com/kindlingai/tessera/commit/cb837e0a616587109cf196c2dddbc14e707a8ed3))
* **cuda-trellis:** add MXFP8 prefill path for even-width pmul1x_f16 dense weights ([#2678](https://github.com/kindlingai/tessera/issues/2678)) ([be0b598](https://github.com/kindlingai/tessera/commit/be0b598576e1498553b3e17d34bd972880b60192))
* **cuda-trellis:** double-buffer wide FP16 prefill with 64-K half-blocks ([#2526](https://github.com/kindlingai/tessera/issues/2526)) ([4fc072b](https://github.com/kindlingai/tessera/commit/4fc072b0bd56613f003e2073b1a17e45d969ac8f))
* **cuda-trellis:** drop redundant split-K threadfences and prune K4 PTX ([#2585](https://github.com/kindlingai/tessera/issues/2585)) ([1a8de46](https://github.com/kindlingai/tessera/commit/1a8de469f23d232358e5f91ecd00d3308612ea17))
* **cuda-trellis:** emit BF16 directly in ordered MoE prefill and enable sm_121 default ([#2513](https://github.com/kindlingai/tessera/issues/2513)) ([ac40429](https://github.com/kindlingai/tessera/commit/ac404292ae3fd8668302066fac76be70af27f9e3))
* **cuda-trellis:** enable half-tile smem double-buffering at W=2048 ([#2611](https://github.com/kindlingai/tessera/issues/2611)) ([40e2371](https://github.com/kindlingai/tessera/commit/40e2371bf4526f864fd6d8331ebabd2fdab2d398))
* **cuda-trellis:** enable L2::256B weight loads and hoist cache policy in MoE prefill ([#2635](https://github.com/kindlingai/tessera/issues/2635)) ([2a3cf7b](https://github.com/kindlingai/tessera/commit/2a3cf7b476720f1ccab533d8721ea0f8cb848a4b))
* **cuda-trellis:** enable MX8 fused prep and L2-aware down swizzle in MoE prefill ([#2568](https://github.com/kindlingai/tessera/issues/2568)) ([626067d](https://github.com/kindlingai/tessera/commit/626067d3122af5b02d660aec28927b545c500dc2))
* **cuda-trellis:** extend specialized double-buffered MMA decode to k=2.5..4 ([#2624](https://github.com/kindlingai/tessera/issues/2624)) ([60496fd](https://github.com/kindlingai/tessera/commit/60496fd13a12cf7dada2260fcec6ab39a89fdbae))
* **cuda-trellis:** fuse BF16 cast with L2 discard and tune sm_121 MoE prefill down ([#2706](https://github.com/kindlingai/tessera/issues/2706)) ([dfccade](https://github.com/kindlingai/tessera/commit/dfccade1147954eeec3444e172bbfab0a4ee7598))
* **cuda-trellis:** fuse epilogues into decode TrellisMma kernels ([#2621](https://github.com/kindlingai/tessera/issues/2621)) ([4c23522](https://github.com/kindlingai/tessera/commit/4c23522a60738c4541279e0b7532c09d25559412))
* **cuda-trellis:** lower non-MX8 MoE prefill threshold and bump down_swizzle to 7 ([#2649](https://github.com/kindlingai/tessera/issues/2649)) ([077e527](https://github.com/kindlingai/tessera/commit/077e5271ed9a982036ec36777f92eca9c1ca6cc1))
* **cuda-trellis:** pipeline wide mul1-f16 prefill decode, unroll full-tile X loads, and pad epilogue ([#2618](https://github.com/kindlingai/tessera/issues/2618)) ([d31cbb3](https://github.com/kindlingai/tessera/commit/d31cbb312d1d553869f7129c39bcc01c74f51157))
* **cuda-trellis:** raise MX8 single-ob MoE prefill down to 3 CTAs/SM ([#2676](https://github.com/kindlingai/tessera/issues/2676)) ([f508d0d](https://github.com/kindlingai/tessera/commit/f508d0da4300d08d61c28ad133fcdfc8813aea77))
* **device-grid:** add general-N P2P reduce-scatter and all-gather ([#2541](https://github.com/kindlingai/tessera/issues/2541)) ([3016a30](https://github.com/kindlingai/tessera/commit/3016a301bbfdc600b89eefd1745e9d7d6561b7be))
* **device-grid:** use collect_grid for large general-N P2P sums ([#2671](https://github.com/kindlingai/tessera/issues/2671)) ([812719d](https://github.com/kindlingai/tessera/commit/812719db87418621399285fb8ffb4dc6bed0e0bc))
* **device-grid:** use one-barrier conflict-free push in P2P all-gather ([#2656](https://github.com/kindlingai/tessera/issues/2656)) ([6367c37](https://github.com/kindlingai/tessera/commit/6367c379e40efa671e66a7691c08f516d660ad59))
* **device-grid:** use one-barrier conflict-free push in P2P rounds sum ([#2661](https://github.com/kindlingai/tessera/issues/2661)) ([869460c](https://github.com/kindlingai/tessera/commit/869460cdb8023af68362848c07993e559ae130dd))
* **device-linear:** add 512-col contiguous uint4 int8_g64 wide decode ([#2698](https://github.com/kindlingai/tessera/issues/2698)) ([3513159](https://github.com/kindlingai/tessera/commit/35131592568d0b7f490b074bc851f9f774baf32e))
* **device-linear:** add BK=64 ldmatrix and BN=128 tiles for int8_g64 stacked matmul ([#2587](https://github.com/kindlingai/tessera/issues/2587)) ([8c2cdc4](https://github.com/kindlingai/tessera/commit/8c2cdc4494d6203196e428c4e13ae952fb359bf1))
* **device-linear:** use tiled-64 int8_g64 stacked matmul earlier on sm_121 ([#2682](https://github.com/kindlingai/tessera/issues/2682)) ([f57699f](https://github.com/kindlingai/tessera/commit/f57699f3e06b277ef9525c7c87da8c6bde05d408))
* **device-linear:** vectorize int8_g64 lanes and double-buffer stacked matmul ([#2532](https://github.com/kindlingai/tessera/issues/2532)) ([888d4a1](https://github.com/kindlingai/tessera/commit/888d4a12da5af71b049cb8afb64fc725b2248f3e))
* **drama3,engine,lower,run:** optimize Drama-3 StepRunner, prefix cache, and async tower ([#2538](https://github.com/kindlingai/tessera/issues/2538)) ([63de2f3](https://github.com/kindlingai/tessera/commit/63de2f3e600090222c4849b06dbc680ca8d4a967))
* **encoders,bundle:** accelerate modded_dac decode with FP16 weights and Near convolutions ([#2547](https://github.com/kindlingai/tessera/issues/2547)) ([3e18986](https://github.com/kindlingai/tessera/commit/3e1898601069d2ff0dbb3a9ef70c0348872779ac))
* **graph:** column-shard large replicated projections with ragged AllGather ([#2328](https://github.com/kindlingai/tessera/issues/2328)) ([20e2197](https://github.com/kindlingai/tessera/commit/20e21970239c746ab5eac5c0f8e8d464d79467f2))
* **graph:** place Select::Balance before first overlap gather ([#2663](https://github.com/kindlingai/tessera/issues/2663)) ([849dd68](https://github.com/kindlingai/tessera/commit/849dd680391a1b7fa80c27e72d36f83336f16dbe))
* **hooks,tokenize:** skip short-turn tail split and add prefix token cache ([#2690](https://github.com/kindlingai/tessera/issues/2690)) ([bfe5c91](https://github.com/kindlingai/tessera/commit/bfe5c9191f4ad4b0038c7fcc99039896b7d14ea3))
* **intel-linear:** add Xe2 split-K, register-direct, and wave-budget GEMV paths ([#2453](https://github.com/kindlingai/tessera/issues/2453)) ([6bde3c5](https://github.com/kindlingai/tessera/commit/6bde3c5812d04fff624a339fddba0b9a7d6af61b))
* **kernels:** route sm_121 narrow and medium fast_top_k widths to single-launch row kernel ([#2689](https://github.com/kindlingai/tessera/issues/2689)) ([e9bc680](https://github.com/kindlingai/tessera/commit/e9bc6809bd21b43090777ce56bef9c8b227f762f))
* **lower,linear,device-linear,rules:** generalize Near conv and add 1-pass F16 CUDA matmul/near kernels ([#2524](https://github.com/kindlingai/tessera/issues/2524)) ([8f7e003](https://github.com/kindlingai/tessera/commit/8f7e00308d7defac1c4114175e088396af5331a7))
* **lower,run-device,engine:** canonicalize unused plan dims and scale graph cache ([#2674](https://github.com/kindlingai/tessera/issues/2674)) ([a49102b](https://github.com/kindlingai/tessera/commit/a49102b97dee6aed2ec6e3843046f21e36ee1a7f))
* **lower,run,engine:** speed up scheduling, cache kernel identities, and parallelize warm lowering ([#2289](https://github.com/kindlingai/tessera/issues/2289)) ([7992184](https://github.com/kindlingai/tessera/commit/7992184f0fb9f94dca2afee3e1c6b1af26c8fc61))
* **lower:** run the one-row MoE router on a side lane ([#2077](https://github.com/kindlingai/tessera/issues/2077)) ([92f60d6](https://github.com/kindlingai/tessera/commit/92f60d61b2d1841a687d23205b361aae8a66e23a))
* **lower:** vectorize narrow and widen casts 4-wide (cast_x4) ([#2617](https://github.com/kindlingai/tessera/issues/2617)) ([fdeee61](https://github.com/kindlingai/tessera/commit/fdeee6113c0d3810fdee8e14d260a076bbd2d456))
* **metal-attention:** add half-MMA FlashAttention-2 for packed sequences ([#2583](https://github.com/kindlingai/tessera/issues/2583)) ([6ae913f](https://github.com/kindlingai/tessera/commit/6ae913fee0fdb2694ab887da3537c990aba09e99))
* **metal-attention:** add Metal 4, MMA, and int4_512 kernels for NoPE 512x512 MLA ([#2565](https://github.com/kindlingai/tessera/issues/2565)) ([32fbdaa](https://github.com/kindlingai/tessera/commit/32fbdaafe7cde96ab752908e7eed6071cb7509e5))
* **metal-attention:** add native Metal vector-decay KDA kernel (kda_metal) ([#2566](https://github.com/kindlingai/tessera/issues/2566)) ([96e2713](https://github.com/kindlingai/tessera/commit/96e2713e1366e87ba963c7213502a7bc4a29aff0))
* **metal-attention:** upgrade D&lt;=128 causal prefill to BQ=64 8-warp FlashAttention-2 ([#2645](https://github.com/kindlingai/tessera/issues/2645)) ([1bff5a4](https://github.com/kindlingai/tessera/commit/1bff5a42c6e8b54493d3b4159ef5581f4b48a3a4))
* **metal-attention:** use coalesced sub-warp decode in attn_metal ([#2607](https://github.com/kindlingai/tessera/issues/2607)) ([c338802](https://github.com/kindlingai/tessera/commit/c338802df0d8b4172b9f6accce140cf3a43baf2a))
* **metal-kernels:** add arbitrary-tap Metal MMA near convolution with prefix-concat and fused epilogue ([#2629](https://github.com/kindlingai/tessera/issues/2629)) ([b04a038](https://github.com/kindlingai/tessera/commit/b04a0382b5abcc7f670887eb29d98b17c532b5f2))
* **metal-kernels:** add fused 4-stream mHC Sinkhorn, post-mix, and scale-bias kernels ([#2567](https://github.com/kindlingai/tessera/issues/2567)) ([e60f107](https://github.com/kindlingai/tessera/commit/e60f107da88d2d6fc32bf35ccd838318dc67bc60))
* **metal-linear:** add dedicated TM_BOOK_MCG fast paths for picked and dense trellis kernels ([#2577](https://github.com/kindlingai/tessera/issues/2577)) ([f9402ea](https://github.com/kindlingai/tessera/commit/f9402ea120a89b148a01764745abbb8c6848a81a))
* **metal-linear:** add M=8 tile and fused post-ops to fewrow_metal ([#2527](https://github.com/kindlingai/tessera/issues/2527)) ([c413154](https://github.com/kindlingai/tessera/commit/c4131545413718fd4baed513cb53addae8d348b8))
* **metal-linear:** add Metal 4 tensor-op (matmul2d) dense trellis prefill ([#2594](https://github.com/kindlingai/tessera/issues/2594)) ([fdddf41](https://github.com/kindlingai/tessera/commit/fdddf41c4276b4070b4483d6b74eff6d3f80d9ed))
* **metal-linear:** add native fp8_g128 Metal decode kernels in block_metal ([#2604](https://github.com/kindlingai/tessera/issues/2604)) ([4bc0058](https://github.com/kindlingai/tessera/commit/4bc00585fd75c9cfeb81bdf38b2ba8e7cd3cc5f8))
* **metal-linear:** cache mul1 LUT in threadgroup memory for M=8 trellis decode ([#2560](https://github.com/kindlingai/tessera/issues/2560)) ([384e7d8](https://github.com/kindlingai/tessera/commit/384e7d88ea356b670f6bbeeac3a91ffe7a75f9ed))
* **metal-linear:** extend native BF16 multi-row GEMV to M=7..9 ([#2518](https://github.com/kindlingai/tessera/issues/2518)) ([37091ba](https://github.com/kindlingai/tessera/commit/37091bae5133716be1ea134eca5c0f76f3438a97))
* **metal-linear:** fuse bias and GELU epilogues into trellis_metal ([#2610](https://github.com/kindlingai/tessera/issues/2610)) ([0e23acd](https://github.com/kindlingai/tessera/commit/0e23acd1548fa568074f373c00bf581566fb3e6b))
* **metal-linear:** fuse bias, add, and activation epilogues into mm_metal ([#2620](https://github.com/kindlingai/tessera/issues/2620)) ([8bb0e3a](https://github.com/kindlingai/tessera/commit/8bb0e3a1f8459107dd7e04e336a8289758bdef1f))
* **metal-linear:** optimize K=4 Metal trellis kernels with single coalesced loads, branchless quad unpack, and half2 FMA ([#2586](https://github.com/kindlingai/tessera/issues/2586)) ([ca78aca](https://github.com/kindlingai/tessera/commit/ca78acafee437ac5d280473ae16ae304df5aac3f))
* **metal-linear:** optimize mm_metal occupancy, cooperative bf16 loads, and interior stores ([#2588](https://github.com/kindlingai/tessera/issues/2588)) ([43b7d7f](https://github.com/kindlingai/tessera/commit/43b7d7f0c6b09240ef8cce265f110ee935cf0352))
* **models-dense:** emit Q/K/V projections contiguously in decoder for multi-matmul fusion ([#2525](https://github.com/kindlingai/tessera/issues/2525)) ([f5e255c](https://github.com/kindlingai/tessera/commit/f5e255c8b90d1dbf4698ec72fa8dde89d4cc99dd))
* **models:** coalesce adjacent Kimi-K3.1 KDA and MLA input projections ([#2627](https://github.com/kindlingai/tessera/issues/2627)) ([750cab9](https://github.com/kindlingai/tessera/commit/750cab90e5ffd63b88b332efbf709dd87362c72e))
* **qwen3-tts:** chain Code Predictor on GPU with pre-projected embeddings ([#2598](https://github.com/kindlingai/tessera/issues/2598)) ([17e57f8](https://github.com/kindlingai/tessera/commit/17e57f8dd273397af73f939929d5596809cb8e9c))
* **rocm-kernels,cuda-linear:** add zero-spill ROCm FP16-WMMA and NT streaming for fp8_g128 ([#2564](https://github.com/kindlingai/tessera/issues/2564)) ([59b7a49](https://github.com/kindlingai/tessera/commit/59b7a49a5f008207b1e88b21dc4e013eb84e58f6))
* **rocm-kernels,lower:** add zero-smem ROCm Mamba-2 grouped norm-after-gate kernel ([#2491](https://github.com/kindlingai/tessera/issues/2491)) ([ecb96ee](https://github.com/kindlingai/tessera/commit/ecb96eea1757d62b7120debefa91ac453114f9bc))
* **rocm-kernels:** add BF16 WMMA chunkwise Mamba-2 SSD prefill kernel ([#2504](https://github.com/kindlingai/tessera/issues/2504)) ([bd3ccbd](https://github.com/kindlingai/tessera/commit/bd3ccbd95c59120558518be2d0ee5e1a513aa169))
* **rocm-kernels:** add RDNA WMMA Near convolution kernel (rocm_mm_f16_near / rocm_mm_bf16_near) ([#2593](https://github.com/kindlingai/tessera/issues/2593)) ([4fe3439](https://github.com/kindlingai/tessera/commit/4fe3439486b60d0ed6810058e6676c377301ba1a))
* **rocm-kernels:** fix M=1 fp8_g128 tiled fallback and pipeline NT row prefetch ([#2600](https://github.com/kindlingai/tessera/issues/2600)) ([fc8e6e1](https://github.com/kindlingai/tessera/commit/fc8e6e1c698f9a12ed0c0b892012f1141e4f4f33))
* **rocm-linear,cuda-rocm-trellis:** add native bf16 activation I/O to ROCm trellis kernels ([#2653](https://github.com/kindlingai/tessera/issues/2653)) ([2ddf954](https://github.com/kindlingai/tessera/commit/2ddf95431f0d9c3391f4c74ff449906edf67b707))
* **rocm-linear,cuda-rocm-trellis:** fuse epilogues into ROCm decode TrellisMma kernels ([#2669](https://github.com/kindlingai/tessera/issues/2669)) ([fb2d75c](https://github.com/kindlingai/tessera/commit/fb2d75cd4f80e4ecc67ef058ec7eb75a035b2e2a))
* **rocm-linear:** add 1-pass FP16 WMMA matmul (rocm_mm_f16) and bias/add epilogue fast path ([#2584](https://github.com/kindlingai/tessera/issues/2584)) ([b31e35a](https://github.com/kindlingai/tessera/commit/b31e35aa68de0ffc1534dd65e29d6e0210ff4d0f))
* **rocm-linear:** add ABBA-verified gfx1201 rocm_mm defaults for splits and wide_n_min ([#2474](https://github.com/kindlingai/tessera/issues/2474)) ([33a6df7](https://github.com/kindlingai/tessera/commit/33a6df7f1c6b690e082e26a0165c0e8c9f0ad8c8))
* **rocm-linear:** parallelize rocm_pick_group prefix scan and use lds_barrier in ROCm MoE ([#2554](https://github.com/kindlingai/tessera/issues/2554)) ([849b9ec](https://github.com/kindlingai/tessera/commit/849b9ec7fd291f8a949bce6cf00d4115cab50723))
* **rocm-linear:** pipeline 8-tile ring prefetch, extend X_DOT to M&lt;=4, and tune split-K in ROCm trellis decode ([#2535](https://github.com/kindlingai/tessera/issues/2535)) ([ff3a073](https://github.com/kindlingai/tessera/commit/ff3a073c8136b6ce07907bcb0780b92dadd8487b))
* **rocm-linear:** specialize BOOK_PMCGX K2-K4 trellis decode and prefill ([#2520](https://github.com/kindlingai/tessera/issues/2520)) ([a0e5094](https://github.com/kindlingai/tessera/commit/a0e50945e59c0bf9fbbd2af55342c3a3e9ed814b))
* **rocm:** add native bf16 activation I/O and adaptive M-banded swizzle to rocm_mm_bf16 ([#2615](https://github.com/kindlingai/tessera/issues/2615)) ([9aab78b](https://github.com/kindlingai/tessera/commit/9aab78bb3913da424f01fb9e28d54fe9bb88c21a))
* **rules:** batch rows in cuda_picked_bf16_dec to share weight loads on uniform IDs ([#2570](https://github.com/kindlingai/tessera/issues/2570)) ([f2bd4ad](https://github.com/kindlingai/tessera/commit/f2bd4add170b97ccd8423f698128efd2c27f1484))
* **rules:** specialize trellis_relu2 decode k2_gen on (k2, book) ([#2631](https://github.com/kindlingai/tessera/issues/2631)) ([be9682e](https://github.com/kindlingai/tessera/commit/be9682ece535c3d7ce325d1140a76671f85686b5))
* **run-device,hooks:** unified async state snaps, bounded bucket landmarks ([#2705](https://github.com/kindlingai/tessera/issues/2705)) ([805bdf2](https://github.com/kindlingai/tessera/commit/805bdf2c13c11277187af817012dc552299b653f))
* **sim:** price streamed weight reads in GB10 chip-model estimates ([#2011](https://github.com/kindlingai/tessera/issues/2011)) ([ef0482b](https://github.com/kindlingai/tessera/commit/ef0482b30e843e0527adf312f57c6bcaf8ae9247))
* **speculate:** enable L3-bounded suffix bypass and tail-stitching for DFlash/DSpark ([#2288](https://github.com/kindlingai/tessera/issues/2288)) ([b2e30b4](https://github.com/kindlingai/tessera/commit/b2e30b4a8434f659e2cc63398b65e51e06e8fcad))
* **speculate:** keep MTP finish rows without exact reuse ([#2576](https://github.com/kindlingai/tessera/issues/2576)) ([2865708](https://github.com/kindlingai/tessera/commit/28657086425e6fbfa75f8bdab2b2dd1925736e30))
* **speculate:** use Entry-2 ctx_pre for intermediate DFlash prefill chunks ([#2548](https://github.com/kindlingai/tessera/issues/2548)) ([2816cd9](https://github.com/kindlingai/tessera/commit/2816cd92aa07b70d5a0e9e0e93d2ec8ff1709216))
* **speech,bundle:** coalesce Qwen3-TTS burst admission, phase-align steady batches, and overlap codec decode ([#2640](https://github.com/kindlingai/tessera/issues/2640)) ([a1ee7a6](https://github.com/kindlingai/tessera/commit/a1ee7a600625322ff078f87d1120ad90519f1c0e))
* **tasks:** compose and parallelize Nemotron-3.5-Parse image preprocessing ([#2592](https://github.com/kindlingai/tessera/issues/2592)) ([723b428](https://github.com/kindlingai/tessera/commit/723b42846c7ca8ed0d8311134aec9eeb5e831fcd))
* **trellis:** fuse prep2 into dual-chunk FP16 MoE prefill FC1 and overlap down2 ([#2519](https://github.com/kindlingai/tessera/issues/2519)) ([29b9d54](https://github.com/kindlingai/tessera/commit/29b9d540ea26eb345c0a398e741338540e348e39))
* **trellis:** set min_rows_per_expert=8 for sm_120 MoE prefill ([#2664](https://github.com/kindlingai/tessera/issues/2664)) ([aa2d8e6](https://github.com/kindlingai/tessera/commit/aa2d8e6e4e77855bd3b6e6e7b30e04413dcc6587))

## [0.6.6](https://github.com/kindlingai/tessera/compare/v0.6.5...v0.6.6) (2026-12-08)


### Features

* **cuda-rocm-trellis:** add compact_chunk knob for picked_trellis_decode ([#2458](https://github.com/kindlingai/tessera/issues/2458)) ([2431b69](https://github.com/kindlingai/tessera/commit/2431b699b8ecdc0917e5e1ea10a513b1c6dacc78))
* **engine,hooks,speculate:** reuse retained prefixes for prompts with images ([#2234](https://github.com/kindlingai/tessera/issues/2234)) ([845ec5c](https://github.com/kindlingai/tessera/commit/845ec5c883429e453d64f54fc54900d32e0d5e91))
* **hca:** hierarchical compressed attention for ERNIE 5.5 Flash ([#2460](https://github.com/kindlingai/tessera/issues/2460)) ([a4e8231](https://github.com/kindlingai/tessera/commit/a4e823176c870cf178be31bb568f76414abe7929))
* **intel-trellis:** add Intel Xe2 OpenCL C dense and picked MoE trellis decode ([#1974](https://github.com/kindlingai/tessera/issues/1974)) ([fcc6b60](https://github.com/kindlingai/tessera/commit/fcc6b6086d7ced40fd26f49d16021c2dd4f08d22))
* **kv:** support NVFP4 KV cache across lowering, scatter, and attention ([#2443](https://github.com/kindlingai/tessera/issues/2443)) ([0a3f938](https://github.com/kindlingai/tessera/commit/0a3f938e8df24569c91ee31eb03d8ab3fd3d30f2))
* **metal-linear:** decode pmul1x-f16 trellis on Metal ([#2454](https://github.com/kindlingai/tessera/issues/2454)) ([b2d620d](https://github.com/kindlingai/tessera/commit/b2d620d8483a07d9215ef90b6c240b467eba4122))
* **ple:** add Nf4RowScale host PLE format and PleMeta dtype dispatch ([#2455](https://github.com/kindlingai/tessera/issues/2455)) ([a23b8f7](https://github.com/kindlingai/tessera/commit/a23b8f7278dfe7bbee46f87f6e0657f8d1e01cc6))
* **shard:** split ERNIE 5.5 HCA attention by heads under tensor parallel ([#2463](https://github.com/kindlingai/tessera/issues/2463)) ([1bd875c](https://github.com/kindlingai/tessera/commit/1bd875c69272dc892b6c3bade624905d2a02d808))
* **tasks:** loop guard for verbatim loops in the think block ([#2414](https://github.com/kindlingai/tessera/issues/2414)) ([72aca03](https://github.com/kindlingai/tessera/commit/72aca031e0d485d14300a511acceb4088c7e96ef))
* **trellis:** support paired 4.5-bit FP16 weights on CUDA ([#2441](https://github.com/kindlingai/tessera/issues/2441)) ([b2763d2](https://github.com/kindlingai/tessera/commit/b2763d2d4c8c4732d448b1ee0029b9df47dca73e))


### Bug Fixes

* **checkpoint:** detect full HF names in per-layer exlr8 dense shards ([#2459](https://github.com/kindlingai/tessera/issues/2459)) ([5dc5ad1](https://github.com/kindlingai/tessera/commit/5dc5ad10ad0fc6e4e52ea820df5a725359d9e009))
* **cuda-linear:** eliminate mxfp8_prefill register spills on sm_120 and sm_121 ([#2462](https://github.com/kindlingai/tessera/issues/2462)) ([968102a](https://github.com/kindlingai/tessera/commit/968102ab9e4e40cbad5aa3c1560977f32f7c8ecd))
* **cuda-rocm-attention:** pass a constant word select to cvt_pk_f32_fp8 on gfx12 ([#2445](https://github.com/kindlingai/tessera/issues/2445)) ([7321c0e](https://github.com/kindlingai/tessera/commit/7321c0e0e80abcd0c580486e8c6c80fa7bafc633))
* **cuda-trellis:** stop dec_fc1_pmul1x_v3 spilling on sm_120 and sm_121 ([#2456](https://github.com/kindlingai/tessera/issues/2456)) ([cc2f1c3](https://github.com/kindlingai/tessera/commit/cc2f1c3fa5bc2c746e8a4ebbdfd584df8508e0cf))
* **ernie55:** read virtual weights whole for rank shares ([#2468](https://github.com/kindlingai/tessera/issues/2468)) ([4706dc9](https://github.com/kindlingai/tessera/commit/4706dc9ddab88b495466350d6736975724ee8dbe))
* **intel-linear:** handle EPI_RELU2 in intel_mm and intel_gemv ([#2436](https://github.com/kindlingai/tessera/issues/2436)) ([ad2de76](https://github.com/kindlingai/tessera/commit/ad2de76fb698e2cfddefda0a982d4e323afc3d84))
* **speculate:** record adaptive timing in BatchDFlash::verify_and_draft_guided ([#2447](https://github.com/kindlingai/tessera/issues/2447)) ([0ac3de5](https://github.com/kindlingai/tessera/commit/0ac3de5aca295564cef63dde5078721a3f27ef57))


### Performance

* **audio,encoders:** accelerate Nemotron log-mel, pre-encode GEMM, and CTC alignment ([#2481](https://github.com/kindlingai/tessera/issues/2481)) ([2ab2ee4](https://github.com/kindlingai/tessera/commit/2ab2ee4b5143f084e3f630c400652694332efb7d))
* **cuda-attention:** add 32-key cp.async pipelined NVFP4 path in gqa256 ([#2452](https://github.com/kindlingai/tessera/issues/2452)) ([bb47113](https://github.com/kindlingai/tessera/commit/bb47113c5dbbb91875b6ef29c30705d274911723))
* **cuda-kernels:** add BF16 Tensor Core chunkwise Mamba-2 SSM prefill and BF16 I/O ([#2478](https://github.com/kindlingai/tessera/issues/2478)) ([61c9513](https://github.com/kindlingai/tessera/commit/61c9513cdeef69ed5102676cd7eccb5fa0d917ff))
* **cuda-rocm-attention:** add BF16 I/O entry points for BF16-KV flash_sunk_cuda ([#2482](https://github.com/kindlingai/tessera/issues/2482)) ([ea2cecb](https://github.com/kindlingai/tessera/commit/ea2cecb20a7d0bb7e9424175a350486daf081d3d))
* **cuda-trellis:** add specialized dtr_k4_pmul1x dense decode entries ([#2450](https://github.com/kindlingai/tessera/issues/2450)) ([fd21d38](https://github.com/kindlingai/tessera/commit/fd21d38b1b718859c85ef5e142ab15655d5dd5de))
* **cuda-trellis:** stage coalesced MX8 stores and tile-inner L2 grid in pf_prep2 ([#2449](https://github.com/kindlingai/tessera/issues/2449)) ([cfc60f4](https://github.com/kindlingai/tessera/commit/cfc60f4c4e3d91f0aae4d1e4a2f213c393bdc6bb))
* **cuda-trellis:** tune sm_121 decode split-K for dense and MoE kernels ([#2485](https://github.com/kindlingai/tessera/issues/2485)) ([8d5aa7e](https://github.com/kindlingai/tessera/commit/8d5aa7e82e6e08b4ce132699baf8cb3707f520f7))
* **cuda-trellis:** tune sm_121 prefill swizzle, MoE threshold, and dense split-K ([#2444](https://github.com/kindlingai/tessera/issues/2444)) ([1bd4ce5](https://github.com/kindlingai/tessera/commit/1bd4ce5cae0d53350cec376eb36e1795479ec304))
* **cuda:** fuse delta_tree_wy MMA pipeline and raise sm_120 occupancy to 3 CTAs/SM ([#2461](https://github.com/kindlingai/tessera/issues/2461)) ([3a94387](https://github.com/kindlingai/tessera/commit/3a9438758670aa1f3c9a4f34d73b2527b4629dce))
* **device-linear,cuda-linear,bundle-core:** extend CUDA fast_gemv_mxfp8 to K%128 and enable --head-dtype mxfp8 ([#2469](https://github.com/kindlingai/tessera/issues/2469)) ([383e347](https://github.com/kindlingai/tessera/commit/383e3471287387d7bcceee418c634407b72a66a9))
* **device-linear:** add int8_g lanes_16 TC kernel, align loads, and optimize large-M grid order in fast_stacked ([#2446](https://github.com/kindlingai/tessera/issues/2446)) ([45fbc64](https://github.com/kindlingai/tessera/commit/45fbc64bcb837b22d9d0a3ca7d25fa2f8c183075))
* **device-linear:** support N%64 tail tiles in CUDA pbf16_gemm ([#2467](https://github.com/kindlingai/tessera/issues/2467)) ([ac89ebd](https://github.com/kindlingai/tessera/commit/ac89ebd22ee62e55d01fdb5fd4ccb8c7b99111d0))
* **device:** accelerate ROCm BOOK_MUL1 and BOOK_PMUL1X decode with v_sad_u8 and fma_f16x2 ([#2473](https://github.com/kindlingai/tessera/issues/2473)) ([2105d90](https://github.com/kindlingai/tessera/commit/2105d906e6b316fb7d3e2d29f49ef7086c46438b))
* **metal-kernels:** add native Metal Mamba-2 SSM decode and scan kernels ([#2470](https://github.com/kindlingai/tessera/issues/2470)) ([03da2c9](https://github.com/kindlingai/tessera/commit/03da2c9124b7fa294e4cb704f25e9adccb9113e3))
* **metal-linear:** add BK=16 simdgroup_float8x8 BF16 prefill kernels to mm_metal ([#2484](https://github.com/kindlingai/tessera/issues/2484)) ([9ad4bd2](https://github.com/kindlingai/tessera/commit/9ad4bd22f75cf0f99b3d59cbaedd0f4ded03291a))
* **metal-linear:** add mul1 LUT, dense specialization, uneven split-K, and ReLU^2 fusion ([#2472](https://github.com/kindlingai/tessera/issues/2472)) ([5bad949](https://github.com/kindlingai/tessera/commit/5bad949ba843e2b23143b0fd5d7aad80f9f59a7e))
* **metal-linear:** hoist picked trellis input rotation and add 256-thread pf64 ([#2480](https://github.com/kindlingai/tessera/issues/2480)) ([36c3176](https://github.com/kindlingai/tessera/commit/36c317643627afedb98ac6cc569e34f7e02a7e28))
* **metal-linear:** route m=3,4 block_metal decode to zero-smem vectorized kernels ([#2483](https://github.com/kindlingai/tessera/issues/2483)) ([b39ca34](https://github.com/kindlingai/tessera/commit/b39ca34f179c356e680ffc96f80f04fe2662ee6c))
* **rocm-kernels:** add native ROCm wave32 Mamba-2 SSM decode and scan kernels ([#2466](https://github.com/kindlingai/tessera/issues/2466)) ([6c7792f](https://github.com/kindlingai/tessera/commit/6c7792fbafd38dccb8494431d3438da79a8b715f))
* **rocm-linear,cuda-rocm-trellis:** specialize ROCm BOOK_MUL1 trellis decode, prefill, and prime-K split-K ([#2471](https://github.com/kindlingai/tessera/issues/2471)) ([5842064](https://github.com/kindlingai/tessera/commit/584206405f6cb497316e350d262d46fa3f1ea49f))
* **rocm-linear,device-linear:** enable vectorized shape-specialized GEMV on RDNA 3/3.5 (gfx11) ([#2479](https://github.com/kindlingai/tessera/issues/2479)) ([2cb9abf](https://github.com/kindlingai/tessera/commit/2cb9abfe1337d2f049275fd1856d82425cc39047))
* **rocm-linear:** cache tile-packed E4M3 prefill weights for BOOK_MUL1 MoE ([#2476](https://github.com/kindlingai/tessera/issues/2476)) ([0b6b381](https://github.com/kindlingai/tessera/commit/0b6b381119a8a1be4a51468f66d22a39418daf01))

## [0.6.5](https://github.com/kindlingai/tessera/compare/v0.6.4...v0.6.5) (2026-12-08)


### Features

* **audio,bundle,tasks:** wire Nemotron-3.5-Transcribe audio, Sortformer diarization, and CTC alignment ([#2435](https://github.com/kindlingai/tessera/issues/2435)) ([b6e0654](https://github.com/kindlingai/tessera/commit/b6e0654b5bef265d9569fe48f5bae428d4e7e1e6))
* **cuda-int8:** add CUDA decode and matmul for int8 group weights ([#2420](https://github.com/kindlingai/tessera/issues/2420)) ([6389daa](https://github.com/kindlingai/tessera/commit/6389daa2efba1cdf8fdddf504630495cc0cfeb81))
* **device-linear:** add int8_g support to fast_stacked CUDA kernels ([#2426](https://github.com/kindlingai/tessera/issues/2426)) ([73fa48e](https://github.com/kindlingai/tessera/commit/73fa48e4e4e4ab021c3c4fea62fd9064c09bde47))
* **encoders:** add Nemotron-3.5-Transcribe audio, Sortformer diarizer, and CTC encoders ([#2430](https://github.com/kindlingai/tessera/issues/2430)) ([25f1a0d](https://github.com/kindlingai/tessera/commit/25f1a0d6aa0cbb3d0bd21e059a3c75a259e0e4bf))
* **graph,interp,attention:** add Op::Ssm Mamba-2 op and portable CPU/GPU rules ([#2429](https://github.com/kindlingai/tessera/issues/2429)) ([99a7d27](https://github.com/kindlingai/tessera/commit/99a7d27fd4c87c104a01f5176e7e7e7387ef6d6b))
* **models,bundle:** add Nemotron-H hybrid Mamba-2, NoPE GQA, and ReLU^2 MoE support ([#2433](https://github.com/kindlingai/tessera/issues/2433)) ([f7e245d](https://github.com/kindlingai/tessera/commit/f7e245d0dd07bc4eed2917bb23b47c38c37e1b0d))
* **serve,tasks:** add diarization support to /v1/audio/transcriptions and /v1/diarize ([#2428](https://github.com/kindlingai/tessera/issues/2428)) ([001ed58](https://github.com/kindlingai/tessera/commit/001ed58184e4cc58df80ff036109f1e0677340e3))


### Bug Fixes

* **checkpoint:** recognize llm.* full tensor names in exlr8 dense/vocab ([#2427](https://github.com/kindlingai/tessera/issues/2427)) ([e1dc3ed](https://github.com/kindlingai/tessera/commit/e1dc3ed722c74778d031c08992d2b9718db522d7))
* **exlr8:** skip alignment padding tensors in safetensors manifests ([#2438](https://github.com/kindlingai/tessera/issues/2438)) ([8ab6320](https://github.com/kindlingai/tessera/commit/8ab632075a9cc2a12731898c471532b0eb12981a))
* **graph:** mark cached Op::Qsa and Op::GroupIndex as appending kept rows ([#2402](https://github.com/kindlingai/tessera/issues/2402)) ([2342773](https://github.com/kindlingai/tessera/commit/2342773bcd0d0efc2f6205bd4b8a91c04f633bd6))
* **run-device:** free cached graphs when an allocation runs out of memory ([#2421](https://github.com/kindlingai/tessera/issues/2421)) ([c8155c3](https://github.com/kindlingai/tessera/commit/c8155c3b1def066064d6697e0136edb37ebc8942))


### Performance

* **cuda-attention:** fold all-blocks QSA expand into fast_qsa_keys_inc ([#2418](https://github.com/kindlingai/tessera/issues/2418)) ([4a3c13a](https://github.com/kindlingai/tessera/commit/4a3c13a6e9a45b053314e34f00e1fa00613b4f59))
* **cuda-attention:** parallelize single-row fast_qsa_batch scoring ([#2424](https://github.com/kindlingai/tessera/issues/2424)) ([07f5e2c](https://github.com/kindlingai/tessera/commit/07f5e2cff716c41ecbedba3fde5867f6bcf2766f))
* **cuda-trellis:** add pmul1x decode kernel and widen split-K on wide GPUs ([#2425](https://github.com/kindlingai/tessera/issues/2425)) ([cecb9d7](https://github.com/kindlingai/tessera/commit/cecb9d708d24e0c0c974041c4eefa0aaf411c28c))
* **cuda-trellis:** enable 128-row prefill tile for K5 and K6 mul1-f16 ([#2422](https://github.com/kindlingai/tessera/issues/2422)) ([3bb5c49](https://github.com/kindlingai/tessera/commit/3bb5c49f8ff681330ce5f137c8579a9e3356fefd))
* **cuda-trellis:** tune dense prefill tile and split-K defaults for sm_120 ([#2437](https://github.com/kindlingai/tessera/issues/2437)) ([d44ec99](https://github.com/kindlingai/tessera/commit/d44ec999c994eba332275cc70762cae7b2e67dcc))
* **metal-linear:** add Metal 4 matmul2d prefill to stacked_metal ([#2419](https://github.com/kindlingai/tessera/issues/2419)) ([5a746cc](https://github.com/kindlingai/tessera/commit/5a746cc0c64b6b656ab338708c47a9f12466141d))
* **rocm-linear:** fuse single-row conv, SiLU, and q/k RMS into rocm_delta_conv ([#2401](https://github.com/kindlingai/tessera/issues/2401)) ([a76727c](https://github.com/kindlingai/tessera/commit/a76727ce8de7b62e21ac398be4df816e4c037961))
* **speculate:** overlap DFlash context KV pass on side CUDA stream ([#2367](https://github.com/kindlingai/tessera/issues/2367)) ([b07a70c](https://github.com/kindlingai/tessera/commit/b07a70c2411a35c30e7ed07cb9bbbe0d34140537))

## [0.6.4](https://github.com/kindlingai/tessera/compare/v0.6.3...v0.6.4) (2026-12-07)


### Features

* **exlr8:** read matrices metadata and serve int8 gG dense matrices ([#2412](https://github.com/kindlingai/tessera/issues/2412)) ([2dbd116](https://github.com/kindlingai/tessera/commit/2dbd116bbba31a405c8d8b0c83df93290cfd674b))
* **intel-linear:** tunable K-cache prefetch in Xe2 attention decode ([#2396](https://github.com/kindlingai/tessera/issues/2396)) ([fa4cafe](https://github.com/kindlingai/tessera/commit/fa4cafe77e442f5c7933a56479288576a3cc1176))


### Bug Fixes

* **intel-linear:** use k/q .z/.w lanes in idl_step4 loop 4 ([#2350](https://github.com/kindlingai/tessera/issues/2350)) ([407c32c](https://github.com/kindlingai/tessera/commit/407c32ceb82cf10f9361dba2049b2a14f971f4c1))
* **serve,speculate:** match paged KV layout between target and MTP drafter ([#2403](https://github.com/kindlingai/tessera/issues/2403)) ([ccf832d](https://github.com/kindlingai/tessera/commit/ccf832d82dc898e91116f8c50e8d9eab7075aa6e))
* **serve:** disable thinking and response parsing for guided formats ([#2404](https://github.com/kindlingai/tessera/issues/2404)) ([ec79664](https://github.com/kindlingai/tessera/commit/ec79664748e58421b04b6724465309e1efba5bcc))
* **speculate:** keep speculating host-sampled penalties without guided masks ([#2405](https://github.com/kindlingai/tessera/issues/2405)) ([850d4a0](https://github.com/kindlingai/tessera/commit/850d4a0b627c02d9fd3fab3f3290a72d5620f606))


### Performance

* **cuda-linear:** coalesced smem streaming for MXFP8 K%32 decode kernels ([#2368](https://github.com/kindlingai/tessera/issues/2368)) ([cf70894](https://github.com/kindlingai/tessera/commit/cf7089436c948c0350f1e0fcb29b9deefaebdfed))
* **cuda-rocm-attention:** fuse output gate into split-K decode merge ([#2398](https://github.com/kindlingai/tessera/issues/2398)) ([ebf48c6](https://github.com/kindlingai/tessera/commit/ebf48c6223e5d51834888f50888daf641cabb535))
* **intel-linear:** cap Xe2 mm staging loop unroll ([#2410](https://github.com/kindlingai/tessera/issues/2410)) ([500ddd1](https://github.com/kindlingai/tessera/commit/500ddd16ca5ff7256f0a33017783515324e46b2e))
* **metal-attention:** add 32-head Metal 4 FlashMLA kernel (mla_tx32_512) ([#2409](https://github.com/kindlingai/tessera/issues/2409)) ([25aad2b](https://github.com/kindlingai/tessera/commit/25aad2b956e76c615d66c785f3f3b421a228df92))
* **metal-attention:** add Metal 4 matmul2d FlashMLA kernel (mla_tx_512) ([#2399](https://github.com/kindlingai/tessera/issues/2399)) ([887f85a](https://github.com/kindlingai/tessera/commit/887f85a24417d2a4d491c7913d46193a16300518))
* **metal-attention:** add native Metal compressed group DSA indexer ([#2383](https://github.com/kindlingai/tessera/issues/2383)) ([4c7bb35](https://github.com/kindlingai/tessera/commit/4c7bb359db5e701f76c4dde58efbd20643f94945))
* **metal-attention:** bound mla_metal seen by SWA window and accept bf16/f16 sinks ([#2395](https://github.com/kindlingai/tessera/issues/2395)) ([6dff91b](https://github.com/kindlingai/tessera/commit/6dff91b334337c5464bc8fec8145b157d73587e0))
* **metal-linear:** allow fewrow_metal under bf16 compute ([#2393](https://github.com/kindlingai/tessera/issues/2393)) ([5fb918b](https://github.com/kindlingai/tessera/commit/5fb918bea8704db2a38e7b3e852b4057410a8370))
* **metal-linear:** extend native BF16 lanes_metal GEMV to m=5..6 ([#2406](https://github.com/kindlingai/tessera/issues/2406)) ([bf365fc](https://github.com/kindlingai/tessera/commit/bf365fcbbbd58bf731ba37cc679bbf35ab5a4e9b))
* **metal-linear:** extend thin_metal to F32 N&lt;=8 and 4-SIMD split-K small-M ([#2397](https://github.com/kindlingai/tessera/issues/2397)) ([fcdab60](https://github.com/kindlingai/tessera/commit/fcdab608dc925e16871090039d062042b3f370fb))
* **metal-linear:** parallelize bucket prefix scan in tm_pick_group ([#2400](https://github.com/kindlingai/tessera/issues/2400)) ([aab0f4e](https://github.com/kindlingai/tessera/commit/aab0f4e46c175e0fe845ba74414eda0119687037))
* **rocm-kernels,models:** fuse shared SwiGLU into rocm_route_gemv ([#2388](https://github.com/kindlingai/tessera/issues/2388)) ([4a33657](https://github.com/kindlingai/tessera/commit/4a33657e5b2644aba03b2adb01a9ea57a0d02600))
* **rocm-kernels:** fuse BF16 decode router GEMV, softmax, top-k, and shared gate ([#2372](https://github.com/kindlingai/tessera/issues/2372)) ([01b3d4c](https://github.com/kindlingai/tessera/commit/01b3d4c9ca5fb5bab90940939c3f6fbd4cf680bc))
* **rocm-linear:** fuse BF16 shared down projection into rocm_picked_mix ([#2391](https://github.com/kindlingai/tessera/issues/2391)) ([7560a97](https://github.com/kindlingai/tessera/commit/7560a974e64183306e947ece8a035b8ad73b3260))

## [0.6.3](https://github.com/kindlingai/tessera/compare/v0.6.2...v0.6.3) (2026-12-07)


### Features

* **calibrate:** add Intel backend support to tessera-calibrate ([#1953](https://github.com/kindlingai/tessera/issues/1953)) ([2c0ed26](https://github.com/kindlingai/tessera/commit/2c0ed26796cb0547d47853f766e831d6c6564e2e))
* **command:** add TESSERA_ROUTER_MODEL env var ([#2349](https://github.com/kindlingai/tessera/issues/2349)) ([b4ece5f](https://github.com/kindlingai/tessera/commit/b4ece5f4ff9a814ce586c370dc9d57a577eefb93))
* **conv:** add BF16 activation I/O for conv_silu_rms and conv_silu_tri ([#2382](https://github.com/kindlingai/tessera/issues/2382)) ([671a2c2](https://github.com/kindlingai/tessera/commit/671a2c2dc110972ca33ebb90c6dd8330f9efea69))
* **dflash,speculate:** add opt-in 2-pass cached-KV causal beam-tree expansion ([#2341](https://github.com/kindlingai/tessera/issues/2341)) ([8aaf412](https://github.com/kindlingai/tessera/commit/8aaf412f7f69c1e039c46ed0a0ae85cd5d07c56a))
* **ec_mxfp8:** wire --weight-dtype/--head-dtype repack, exact allocation, m8 verify, and Blackwell prefill ([#2340](https://github.com/kindlingai/tessera/issues/2340)) ([982d522](https://github.com/kindlingai/tessera/commit/982d522c2a59851db927a7f125f4e860bee19de8))
* **engine,serve:** retune multi-rank shape knobs in place ([#2381](https://github.com/kindlingai/tessera/issues/2381)) ([700e6a2](https://github.com/kindlingai/tessera/commit/700e6a21a8dac408845619bc40c439e62ecc452e))
* **hooks,serve:** add opt-in phase-aware think_temperature ([#2331](https://github.com/kindlingai/tessera/issues/2331)) ([9bc592d](https://github.com/kindlingai/tessera/commit/9bc592dc82c737e3cf934306b22e66eec9a6e404))
* **lower,rocm-attention:** support group-32 INT4 KV caches for GQA models ([#2342](https://github.com/kindlingai/tessera/issues/2342)) ([7642a7a](https://github.com/kindlingai/tessera/commit/7642a7a27431c08940b6c5c46f7c0148aae3e98d))
* **moe:** enable Volta sm_70 and expert-parallel support in grouped MoE GEMM ([#2258](https://github.com/kindlingai/tessera/issues/2258)) ([bb796a8](https://github.com/kindlingai/tessera/commit/bb796a85b2d7bf398f8308742db528a5ff236893))
* **mtp:** shard Qwen4 MTP fc projections across TP ranks ([#2379](https://github.com/kindlingai/tessera/issues/2379)) ([4d12862](https://github.com/kindlingai/tessera/commit/4d128621083fb4cb7e6d7671da9a00250dd2e3f9))
* **qwen4,bundle:** support host_embed for qwen4_exp and --vision-path off|auto ([#2352](https://github.com/kindlingai/tessera/issues/2352)) ([b2567dc](https://github.com/kindlingai/tessera/commit/b2567dca2ba5e1c0c0224463fcb117a1734749e6))
* **qwen4,dflash:** support KFly tap melding on post_next_hc_mix taps ([#2374](https://github.com/kindlingai/tessera/issues/2374)) ([e43ddbf](https://github.com/kindlingai/tessera/commit/e43ddbfe46043691503b98be82a5a88e9c063e11))
* **rules:** expose remaining __launch_bounds__ knobs and gate bare bounds ([#2301](https://github.com/kindlingai/tessera/issues/2301)) ([02e28c7](https://github.com/kindlingai/tessera/commit/02e28c7c47ff55099c4690d9555c4185fced6d58))
* **rules:** gate bf16 linear, verify_tc, and picked_trellis on fp16_tile for sm_70 ([#2256](https://github.com/kindlingai/tessera/issues/2256)) ([72ee739](https://github.com/kindlingai/tessera/commit/72ee7394418756c12cd5a59542db0f76843e32fc))
* **speculate,serve:** support guided decoding and penalties in BatchDFlash ([#2376](https://github.com/kindlingai/tessera/issues/2376)) ([2226eb1](https://github.com/kindlingai/tessera/commit/2226eb12271cda85f513a3d40a33c4bb06c2e38b))
* **speculate:** add best-first Markov SpecTree and lossless tree verifiers ([#2295](https://github.com/kindlingai/tessera/issues/2295)) ([0fc30e2](https://github.com/kindlingai/tessera/commit/0fc30e2a938e1cfa1f677e48a7afb2ec79916200))
* **tree-kda:** add exact tree-topology KDA and causal conv verification ([#2308](https://github.com/kindlingai/tessera/issues/2308)) ([7fd0edb](https://github.com/kindlingai/tessera/commit/7fd0edb1499af410656f2b994279a3f6c5508410))


### Bug Fixes

* **bundle:** default GLM-5.3 sidecar image_token_id to 154854 when absent ([#2304](https://github.com/kindlingai/tessera/issues/2304)) ([42fb644](https://github.com/kindlingai/tessera/commit/42fb644779ceefc43e6876fcd753510d061fc4b2))
* **codegen:** count part assigns when listing assigned names ([#2378](https://github.com/kindlingai/tessera/issues/2378)) ([03b7d42](https://github.com/kindlingai/tessera/commit/03b7d42af61d59f8735e617c45516f483300a824))
* **engine,serve:** gate owned-attention staging and eliminate staging overlap spikes ([#2316](https://github.com/kindlingai/tessera/issues/2316)) ([3a4561a](https://github.com/kindlingai/tessera/commit/3a4561a7cf6ed7704e764a537bfaec31630c341e))
* **engine,speculate:** update request metrics in speculative schedulers ([#2364](https://github.com/kindlingai/tessera/issues/2364)) ([31701b0](https://github.com/kindlingai/tessera/commit/31701b03c0eec7291b3b0601c851144c0133663f))
* **hooks,speculate:** prevent adaptive DFlash timing drift on concave MoE ([#2309](https://github.com/kindlingai/tessera/issues/2309)) ([1aad17e](https://github.com/kindlingai/tessera/commit/1aad17e21b60010c79fb73bf9d0e380505004ddc))
* **hwtest:** resolve testkit scratch at runtime and add 300s hwtest nextest profile ([#2310](https://github.com/kindlingai/tessera/issues/2310)) ([a6ce49e](https://github.com/kindlingai/tessera/commit/a6ce49ea835c141a1d58ed7581b6f1f0f52b3cd6))
* **kernels:** compare argmax keys by bit pattern ([#2345](https://github.com/kindlingai/tessera/issues/2345)) ([749f481](https://github.com/kindlingai/tessera/commit/749f481129ef3e5e442e9ee3fa0f06b79ec9d611))
* **kernels:** read layer_norm knobs and count partial lane_sum trips ([#2343](https://github.com/kindlingai/tessera/issues/2343)) ([e69f8b5](https://github.com/kindlingai/tessera/commit/e69f8b5ec1a6c10893860063468fedaa5f6bbaa9))
* **lower,bundle:** align ec_mxfp8 rows and defer weight unpack scratch ([#2361](https://github.com/kindlingai/tessera/issues/2361)) ([3e6f077](https://github.com/kindlingai/tessera/commit/3e6f077e9841cfbbf7a909ad631f205ddea6e004))
* **lower,run:** unwrap base_val in layer_live tracking and suppress mid-strip slice cuts ([#2369](https://github.com/kindlingai/tessera/issues/2369)) ([d8fccec](https://github.com/kindlingai/tessera/commit/d8fccec4baab8ae55afb9d4c4d808be80e2d0364))
* **models-core:** drop unused TttOrder re-export ([#2302](https://github.com/kindlingai/tessera/issues/2302)) ([04ee6a4](https://github.com/kindlingai/tessera/commit/04ee6a4de86140b2b8df23414748183e4da74199))
* **qsa-dense:** read paged int4 KV through kv_read instead of a widened copy ([#2375](https://github.com/kindlingai/tessera/issues/2375)) ([7d838ae](https://github.com/kindlingai/tessera/commit/7d838ae1b15f898345c85648f02f650c5cda6ae4))
* **run:** bound every upload by its allocation ([#2346](https://github.com/kindlingai/tessera/issues/2346)) ([9c62650](https://github.com/kindlingai/tessera/commit/9c62650cc2d7ff448b0557044d4ec1dc0a623d79))
* **serve:** accept Anthropic adaptive thinking/effort and Responses namespace/hosted tools ([#2370](https://github.com/kindlingai/tessera/issues/2370)) ([9195cdf](https://github.com/kindlingai/tessera/commit/9195cdfc9bef064cc58196d3675ad0226fd665da))
* **serve:** resolve effort deserializer through an imported wire path ([#2373](https://github.com/kindlingai/tessera/issues/2373)) ([069508c](https://github.com/kindlingai/tessera/commit/069508c89bea9bceb72117a0386dd584eb68616b))
* **serve:** use model sampling defaults when available ([#2347](https://github.com/kindlingai/tessera/issues/2347)) ([a286c0f](https://github.com/kindlingai/tessera/commit/a286c0fea8e396c7bf89be6d37081b323d71d7e2))
* **shard,checkpoint:** shard DFlash Markov weights and slice axis-0 reads on disk ([#2305](https://github.com/kindlingai/tessera/issues/2305)) ([0435bed](https://github.com/kindlingai/tessera/commit/0435bed10cd9c27b031d13dcb57ae2485744d528))
* **tree-kda:** name launch-bounds min blocks in CUDA kernels ([#2371](https://github.com/kindlingai/tessera/issues/2371)) ([bc395f0](https://github.com/kindlingai/tessera/commit/bc395f05dae654ee6e59d76e9e3ddb6b742a69b3))


### Performance

* **arx,run-device:** split-phase async one-shot ARX send/wait for lane-0 overlap and fused norm ([#2339](https://github.com/kindlingai/tessera/issues/2339)) ([f04d1fd](https://github.com/kindlingai/tessera/commit/f04d1fdaa043fdfaa0a468cc7b606db637a222d1))
* **arx:** add epilogue-direct RDMA send staging for small AllReduce ([#2297](https://github.com/kindlingai/tessera/issues/2297)) ([018622a](https://github.com/kindlingai/tessera/commit/018622ab3b83268bb8655d4b86c6b05f245355d5))
* **bf16-multi:** dual-step prefetch in ROCm SwiGLU and split accumulators in narrow GEMV ([#2319](https://github.com/kindlingai/tessera/issues/2319)) ([85061e1](https://github.com/kindlingai/tessera/commit/85061e10d8d3339e81e9476ce00b4a9e5139d631))
* **comm:** run one pinned ARX proxy thread per RDMA rail on multi-rail mesh ([#2326](https://github.com/kindlingai/tessera/issues/2326)) ([abeaae5](https://github.com/kindlingai/tessera/commit/abeaae541b6fb1971eee2172fe9ce25d6a8f499c))
* **cuda-linear:** add FP16 MMA path and PDL for ReLU^2 MoE prefill ([#2357](https://github.com/kindlingai/tessera/issues/2357)) ([b486647](https://github.com/kindlingai/tessera/commit/b486647844d02261cd86ae10bfcb921a4f542dfc))
* **cuda-linear:** add lossless ec_mxfp8 form and warp-parallel Huffman decode matmul ([#2294](https://github.com/kindlingai/tessera/issues/2294)) ([cdbfcfd](https://github.com/kindlingai/tessera/commit/cdbfcfdd1524d290cee5d4cc9b7c516b229a8998))
* **device-grid,run,lower:** support uneven-width GPU ARX all-gather ([#2324](https://github.com/kindlingai/tessera/issues/2324)) ([c85f989](https://github.com/kindlingai/tessera/commit/c85f9899127aca9fd404180c6d185639225bb5a4))
* **device-grid:** optimize CUDA P2P collectives and enable PDL ([#2355](https://github.com/kindlingai/tessera/issues/2355)) ([46bf282](https://github.com/kindlingai/tessera/commit/46bf2826442a93472f2ba2c7825c1573c9792cb2))
* **device-grid:** use 16-byte peer wire loads and stores for Intel bf16/fp16 rs_ag_4 ([#2385](https://github.com/kindlingai/tessera/issues/2385)) ([0259804](https://github.com/kindlingai/tessera/commit/02598042e7c4fa15a759d14ea12c0613a18e9619))
* **dflash,cuda-dflash:** add Top-256 shortlist Markov walk and branch scorer ([#2329](https://github.com/kindlingai/tessera/issues/2329)) ([da83944](https://github.com/kindlingai/tessera/commit/da83944d0dcf526ac955d57922795d00cd492fca))
* **engine,trellis:** rank-aligned row buckets and bm=64 weight double-buffering ([#2330](https://github.com/kindlingai/tessera/issues/2330)) ([9497eb4](https://github.com/kindlingai/tessera/commit/9497eb471d623a354ca5ae2d27e6229d35a4c56b))
* **graph,checkpoint,bundle:** speed up sharding, checkpoint I/O, and parallel weight streaming ([#2307](https://github.com/kindlingai/tessera/issues/2307)) ([5b55809](https://github.com/kindlingai/tessera/commit/5b55809d878cd64147e52abbc5364332bcf78c70))
* **hwtest:** optimize test archive builds, speed up sampling_test uploads, and fix jq argv overflow ([#2333](https://github.com/kindlingai/tessera/issues/2333)) ([b215e96](https://github.com/kindlingai/tessera/commit/b215e96648dcb3193dcb3ad20a810493504fe150))
* **intel-linear:** double Xe2 GDN delta value tile width to 64 columns ([#1995](https://github.com/kindlingai/tessera/issues/1995)) ([c6b701f](https://github.com/kindlingai/tessera/commit/c6b701fe4d00ae7bb620cd9a636de68865dcb188))
* **kimi-k31,cuda-dflash:** incremental AttnRes bank and fused weighted-RMS mix kernel ([#2325](https://github.com/kindlingai/tessera/issues/2325)) ([ff35f30](https://github.com/kindlingai/tessera/commit/ff35f30bcf4d7ce5336e9a21c188a161c9c19b4b))
* **metal-linear:** 2-lanes-per-block int4_g32 unpack in block_metal ([#2353](https://github.com/kindlingai/tessera/issues/2353)) ([44bef26](https://github.com/kindlingai/tessera/commit/44bef265982e5c02e6278657eab319b62cf567cd))
* **metal-linear:** fuse swap permute and leading slice into stacked_metal ([#2384](https://github.com/kindlingai/tessera/issues/2384)) ([2176416](https://github.com/kindlingai/tessera/commit/217641618e7bd8a5696303a0414e3e21d722cc2d))
* **qwen4,bf16-multi:** group sibling projections and fuse downstream-epilogue matmuls ([#2335](https://github.com/kindlingai/tessera/issues/2335)) ([7f70aaa](https://github.com/kindlingai/tessera/commit/7f70aaa289a0d395e63ca1c876429c9ba3daef94))
* **rocm-linear:** fuse expert mix into rotated picked trellis decode ([#2348](https://github.com/kindlingai/tessera/issues/2348)) ([63c2938](https://github.com/kindlingai/tessera/commit/63c2938475226179716f90399459be084ae769e5))
* **rocm-linear:** fuse norm+gate into 128-wide decode delta recurrence ([#2360](https://github.com/kindlingai/tessera/issues/2360)) ([231696e](https://github.com/kindlingai/tessera/commit/231696e85b87c5a37a27396cb0bcdc03cfba6cc5))
* **rocm-linear:** fuse signs_in input scaling into picked trellis GLU ([#2354](https://github.com/kindlingai/tessera/issues/2354)) ([44dedff](https://github.com/kindlingai/tessera/commit/44dedffbf044166e5add66dab7c6752e42c64a53))
* **rocm-linear:** fuse split-K reduction in picked trellis GLU and tune gfx1151 split_goal ([#2322](https://github.com/kindlingai/tessera/issues/2322)) ([7fc262e](https://github.com/kindlingai/tessera/commit/7fc262e22a0e2e9375dee7964621c3db2c1a4073))
* **rules,rocm-linear:** fuse gdn_ab into bf16_multi and rocm_delta_ng ([#2366](https://github.com/kindlingai/tessera/issues/2366)) ([f965735](https://github.com/kindlingai/tessera/commit/f965735c858e6801c02a5d03e71147341767b6bc))
* **rules:** enable CUDA PDL on MXFP8 and residual-gate-norm kernels ([#2356](https://github.com/kindlingai/tessera/issues/2356)) ([b2fc2a5](https://github.com/kindlingai/tessera/commit/b2fc2a5d3ef282534f9584e6b2e364197175dee2))
* **rules:** enable PDL and defer small-batch K2 decode in ReLU^2 MoE ([#2358](https://github.com/kindlingai/tessera/issues/2358)) ([f9d5d6d](https://github.com/kindlingai/tessera/commit/f9d5d6d7f1077b4e14499797be14f6529f2e9c0e))
* **rules:** fuse int4_g32 quantization into kv_norm_scatter ([#2362](https://github.com/kindlingai/tessera/issues/2362)) ([7af2535](https://github.com/kindlingai/tessera/commit/7af2535b4ad1116fbdaa8c8de6301e34f010098b))
* **serve,wasm:** reuse pinned host KV pool across tune reloads and cache wasm rule proposals ([#2306](https://github.com/kindlingai/tessera/issues/2306)) ([1f906a7](https://github.com/kindlingai/tessera/commit/1f906a76ca7ff56c32f99b19df3a64a8fdb18944))
* **trellis:** enable CUDA split-K for general and K2 prefill GEMMs ([#2359](https://github.com/kindlingai/tessera/issues/2359)) ([4ae29f5](https://github.com/kindlingai/tessera/commit/4ae29f5463e77131c8199ac3e74c00bf4b4676bb))

## [0.6.2](https://github.com/kindlingai/tessera/compare/v0.6.1...v0.6.2) (2026-12-06)


### Features

* **cuda-kernels:** add norm_gate, shared_mlp, and mhc launch knobs with plan-Rows scoping ([#2240](https://github.com/kindlingai/tessera/issues/2240)) ([97bb44f](https://github.com/kindlingai/tessera/commit/97bb44f324180bd73ffbefc3f33ac3c2d00a9016))
* **cuda-rocm-attention:** add launch-bound and dispatch knobs across conv, decode, fast_delta, and sunk ([#2247](https://github.com/kindlingai/tessera/issues/2247)) ([cba811e](https://github.com/kindlingai/tessera/commit/cba811e7e40d7fc601991ffe5fc94b30ff07897d))
* **dflash:** support host-backed file token embedding (Role::Ple) ([#2251](https://github.com/kindlingai/tessera/issues/2251)) ([50d066d](https://github.com/kindlingai/tessera/commit/50d066d2b7e0a9dbb8d96dca8de16159b96dfa06))
* **dflash:** support int4 and int4_all on-load drafter quantization ([#2285](https://github.com/kindlingai/tessera/issues/2285)) ([bf5737e](https://github.com/kindlingai/tessera/commit/bf5737e7f015f510da792c890d0c17c4e8794405))
* **kimi-k31:** support host-backed file token embedding (Role::Ple) ([#2229](https://github.com/kindlingai/tessera/issues/2229)) ([6acdc9d](https://github.com/kindlingai/tessera/commit/6acdc9d6baa73bb7205f8d2b1a266e9b4619b899))
* **lower:** add cost-selected native KV cache dtype ([#2230](https://github.com/kindlingai/tessera/issues/2230)) ([8e70eca](https://github.com/kindlingai/tessera/commit/8e70ecad6deb6bb89aa6e6df3bfb35a297d19f79))
* **moe:** add overlapping-window balanced EP mode (--moe ep+&lt;extra&gt;) ([#2158](https://github.com/kindlingai/tessera/issues/2158)) ([390075c](https://github.com/kindlingai/tessera/commit/390075c523e4b9c16f48e356cb390546a94da42a))
* **rules:** expose rocm_delta_rows and rocm_conv_rows knobs with plan-Rows scoping ([#2243](https://github.com/kindlingai/tessera/issues/2243)) ([eb291cd](https://github.com/kindlingai/tessera/commit/eb291cdda8c816ec2fa835962a937dc2c5fddae9))
* **rules:** scope fast_gemv_mxfp8_relu2 and cuda_picked_mxfp4 knobs to plan Rows ([#2224](https://github.com/kindlingai/tessera/issues/2224)) ([9a47656](https://github.com/kindlingai/tessera/commit/9a4765604a51fc0bd35ea822b4bf469f33e32764))
* **rules:** scope Metal and Intel knob tables to plan Rows ([#2217](https://github.com/kindlingai/tessera/issues/2217)) ([5e35e8b](https://github.com/kindlingai/tessera/commit/5e35e8b467d703331769d76c51af4f01b720a64d))
* **rules:** scope tessera-rules knob tables to plan Rows ([#2090](https://github.com/kindlingai/tessera/issues/2090)) ([af327f2](https://github.com/kindlingai/tessera/commit/af327f24fcf96b241a3bbc5d62a4ecc738fb9016))
* **trellis:** serve dense mul1-f16 trellis at K2 to K6 ([#2051](https://github.com/kindlingai/tessera/issues/2051)) ([98216b2](https://github.com/kindlingai/tessera/commit/98216b23406b333f7a460b2aab4536052d5b561f))


### Bug Fixes

* **bundle:** release repack_2d queue lock before packing chunks ([#2228](https://github.com/kindlingai/tessera/issues/2228)) ([16d023d](https://github.com/kindlingai/tessera/commit/16d023d145b456b656a6cca598bf35801ee6535f))
* **ci:** drop unused TapAccum re-export and split kimi_k31 release_ep test ([#2267](https://github.com/kindlingai/tessera/issues/2267)) ([ec680d3](https://github.com/kindlingai/tessera/commit/ec680d333b40a8497c5625ac8b67173a2682d29e))
* **device-grid:** count intel p2p waits in spins not ticks ([#1951](https://github.com/kindlingai/tessera/issues/1951)) ([1b381cb](https://github.com/kindlingai/tessera/commit/1b381cbc55e8671696439455e2ef040951f045eb))
* **engine,plan,gpukit:** cut runtime plan and CUDA graph RSS retention ([#2272](https://github.com/kindlingai/tessera/issues/2272)) ([91f8274](https://github.com/kindlingai/tessera/commit/91f8274163e2ac995050fa665b7b68aa62b52b7f))
* **hooks:** remove unused GumbelKey::offset method ([#2284](https://github.com/kindlingai/tessera/issues/2284)) ([ce110c7](https://github.com/kindlingai/tessera/commit/ce110c7303c1664031ca7310f3214519b573b612))
* **hooks:** remove unused mtp_row_bucket re-export in spec_len ([#2215](https://github.com/kindlingai/tessera/issues/2215)) ([70ad3fd](https://github.com/kindlingai/tessera/commit/70ad3fd8b0e17df2cbc1b5493cd6165a609f1c38))
* **intel-linear:** gate intel_mm kernels on Compute::Bf16 ([#2238](https://github.com/kindlingai/tessera/issues/2238)) ([5ea516b](https://github.com/kindlingai/tessera/commit/5ea516beb754c4118d00d6e2c830637c88856dfd))
* **lower:** keep masked top-k scores in f32 ([#2276](https://github.com/kindlingai/tessera/issues/2276)) ([515d39a](https://github.com/kindlingai/tessera/commit/515d39ac4055912c4d3c12c7a99d1bbb8175a7f8))
* **lower:** order Causal before OwnRows in masked_topk_f32 test ([#2293](https://github.com/kindlingai/tessera/issues/2293)) ([ffeaaef](https://github.com/kindlingai/tessera/commit/ffeaaef764c4c933a4b344590fa7908cc9649177))
* **plan:** cost Mix as measured on GB10 large-batch MoE prefill ([#2048](https://github.com/kindlingai/tessera/issues/2048)) ([df787db](https://github.com/kindlingai/tessera/commit/df787db280eb027aebca87b13f8bdfb81334e8dd))
* **qwen4,dflash:** tap the next layer's HC mix for SGLang drafters ([#2133](https://github.com/kindlingai/tessera/issues/2133)) ([09348f0](https://github.com/kindlingai/tessera/commit/09348f0a024ebcb53b1a555ecd72b8dbd3fe5f49))
* **serve:** drain GPU queues cleanly on SIGTERM/SIGINT ([#1952](https://github.com/kindlingai/tessera/issues/1952)) ([5988967](https://github.com/kindlingai/tessera/commit/598896782774f6d744b296f7f24fb0e19ef0a192))
* **speculate:** move Drafter::device out of draft_methods macro ([#2260](https://github.com/kindlingai/tessera/issues/2260)) ([054e8d6](https://github.com/kindlingai/tessera/commit/054e8d6b4cc19bb4090a0a967577f25b220d3adc))
* **testkit:** make max_abs_diff refuse a NaN difference ([#2223](https://github.com/kindlingai/tessera/issues/2223)) ([b8d2c12](https://github.com/kindlingai/tessera/commit/b8d2c12c4452d72f70300615af8f68a4dc23cc1b))
* **tune:** support --help on task commands and fingerprint plans for threshold no-op skipping ([#2074](https://github.com/kindlingai/tessera/issues/2074)) ([a6d6b83](https://github.com/kindlingai/tessera/commit/a6d6b83dc2c53572cfb1c1f95cf2ddaae85fb885))


### Performance

* **arx:** balance dual-rail peer striping and tune multi-rank two-shot thresholds ([#2249](https://github.com/kindlingai/tessera/issues/2249)) ([86773b3](https://github.com/kindlingai/tessera/commit/86773b3e544890926896dd22c5e68dbaeaebc0e5))
* **cuda-dflash:** fuse DFlash bridge micro-kernels ([#2233](https://github.com/kindlingai/tessera/issues/2233)) ([6e2cfe1](https://github.com/kindlingai/tessera/commit/6e2cfe1ba9abb3044d3a40e00a63ffe79a60c01a))
* **cuda-dflash:** fuse DSpark Markov and confidence head micro-kernels ([#2282](https://github.com/kindlingai/tessera/issues/2282)) ([467bacb](https://github.com/kindlingai/tessera/commit/467bacbec526bdc5944bfe6efb0714b1b2acf1a8))
* **cuda-kernels:** add BF16/F16 scalar-decay WY GDN kernel ([#2225](https://github.com/kindlingai/tessera/issues/2225)) ([2856ead](https://github.com/kindlingai/tessera/commit/2856ead0fde8bb62afd436e6f9c95e71998ef67a))
* **cuda-kernels:** add ROCm WMMA prefill for rocm_hc_up_mix ([#2227](https://github.com/kindlingai/tessera/issues/2227)) ([021a1d3](https://github.com/kindlingai/tessera/commit/021a1d30026fca31f4f81e2dc29d1385957746d5))
* **cuda-kernels:** fuse situ_join shared MLP and shared_down for Kimi-K3.1-Pro ([#2221](https://github.com/kindlingai/tessera/issues/2221)) ([a9b707f](https://github.com/kindlingai/tessera/commit/a9b707f73d59d3a8c6834d2b207b20c01ad4e4fa))
* **cuda-linear:** decode fp8_g128 matmuls up to 16 rows ([#2252](https://github.com/kindlingai/tessera/issues/2252)) ([286c9e8](https://github.com/kindlingai/tessera/commit/286c9e8649956bb6e94b4ad8fc8f8c26e624106f))
* **cuda-linear:** support K multiples of 32/64 in MXFP8 prefill for K-sharded projections ([#2226](https://github.com/kindlingai/tessera/issues/2226)) ([392814e](https://github.com/kindlingai/tessera/commit/392814ec97976d7ca39dc905664fc58ae86b2402))
* **cuda-rocm-attention,rocm-linear:** unpack FP8 KV directly to FP16 on GFX11 ([#2239](https://github.com/kindlingai/tessera/issues/2239)) ([4e667ab](https://github.com/kindlingai/tessera/commit/4e667abce45f9d5896c12f79baa56f6285aaed2a))
* **cuda-rocm-attention:** split fast_delta decode/verify over value columns and vectorize state I/O ([#2207](https://github.com/kindlingai/tessera/issues/2207)) ([0fdd405](https://github.com/kindlingai/tessera/commit/0fdd405022c77a0d866f80a48de03278650848f6))
* **cuda-rocm-trellis:** compact single-row k1p5 decode/verify MoE path ([#2273](https://github.com/kindlingai/tessera/issues/2273)) ([7bf76ec](https://github.com/kindlingai/tessera/commit/7bf76ec22503860d5b9c824e6d7d3df811275813))
* **cuda,gpukit:** add GB10 L2 persistence window and L2::evict_first weight hints ([#2278](https://github.com/kindlingai/tessera/issues/2278)) ([34bba93](https://github.com/kindlingai/tessera/commit/34bba93aa0ac3c49997cbaab7f5ced4b02eddd35))
* **cuda:** accelerate KDA fast_delta_prep with parallel block inversion and FP32 register tiling ([#2271](https://github.com/kindlingai/tessera/issues/2271)) ([9390029](https://github.com/kindlingai/tessera/commit/93900292feda6692f4e419082dbdc5ff398170fa))
* **cuda:** enable opt-in PDL on hot fixed decode kernels and arx collectives ([#2291](https://github.com/kindlingai/tessera/issues/2291)) ([045d252](https://github.com/kindlingai/tessera/commit/045d252140feeec7f03802e213ccf3d8924cced0))
* **cuda:** optimize trellis MoE prefill tile sizing, weight double-buffering, and L2 locality ([#2269](https://github.com/kindlingai/tessera/issues/2269)) ([e532a46](https://github.com/kindlingai/tessera/commit/e532a46e791bd0eb33a3f4bd0db3e785b1d03ecd))
* **cuda:** use HOST_NUMA VMM for large pinned buffers on unified-memory GPUs ([#2290](https://github.com/kindlingai/tessera/issues/2290)) ([297bb87](https://github.com/kindlingai/tessera/commit/297bb870e5c8ed00856aca931d955df1019b985d))
* **device:** branchless bit-exact GFX11 E4M3 decode in prim::from_e4m3 ([#2245](https://github.com/kindlingai/tessera/issues/2245)) ([04dcdd1](https://github.com/kindlingai/tessera/commit/04dcdd16ea2788284a026c9c9d8bcd789808fa85))
* **graph:** support ragged outer EP and EP-split scales in 2D MoE grids ([#2281](https://github.com/kindlingai/tessera/issues/2281)) ([721b52f](https://github.com/kindlingai/tessera/commit/721b52f9d02faef167cd739149a01d68289b1e45))
* **hooks:** spare kept tails that short prefix matches would cut ([#2146](https://github.com/kindlingai/tessera/issues/2146)) ([f349b17](https://github.com/kindlingai/tessera/commit/f349b17c65731ea54a1fff42c521cf66fc26ca59))
* **hwtest:** slim per-backend archives, strip runtime sources, and cache base layers ([#2212](https://github.com/kindlingai/tessera/issues/2212)) ([91e102b](https://github.com/kindlingai/tessera/commit/91e102bf03c53b6f28345055a1e46467359832cc))
* **kernels:** widen attn_res register cache to cover hidden width 7168 ([#2277](https://github.com/kindlingai/tessera/issues/2277)) ([6c30f8b](https://github.com/kindlingai/tessera/commit/6c30f8b60b86dbef2bffcba5115b732b7c1880aa))
* **lower:** prioritize directly joined collective producers within baseline scratch ([#2254](https://github.com/kindlingai/tessera/issues/2254)) ([c02dc3d](https://github.com/kindlingai/tessera/commit/c02dc3d6b34ca2eccff6335206f65fb432ddc8a6))
* **metal-attention:** fuse trailing SiLU into conv_metal_rows ([#2266](https://github.com/kindlingai/tessera/issues/2266)) ([9dca595](https://github.com/kindlingai/tessera/commit/9dca59562a4e8782e096bfa1b58507c0b3196128))
* **metal-attention:** parallelize QSA key compression kernel on Metal ([#2257](https://github.com/kindlingai/tessera/issues/2257)) ([54e7276](https://github.com/kindlingai/tessera/commit/54e72760420779f391d0b80ef595788e0fe6923f))
* **metal-kernels:** add fused Metal MoE router kernel (metal_route) ([#2292](https://github.com/kindlingai/tessera/issues/2292)) ([02d8bcd](https://github.com/kindlingai/tessera/commit/02d8bcd5cd29c6a5824c7c45d0344abbae6b7169))
* **metal-kernels:** fuse HyperConn post+grouped RMSNorm (with gating) and RMSNorm+gate on Metal ([#2283](https://github.com/kindlingai/tessera/issues/2283)) ([4957302](https://github.com/kindlingai/tessera/commit/4957302c049399f56889f68aedb4da1b0a330e59))
* **metal-linear:** add grouped Metal 4 matmul2d prefill for BF16 MoE (moe_metal_tx_bf16) ([#2265](https://github.com/kindlingai/tessera/issues/2265)) ([7e545af](https://github.com/kindlingai/tessera/commit/7e545af82105cb8d39070a20b57d88f5397f0928))
* **metal-linear:** add Metal 4 matmul2d dense BF16 prefill kernel (tensor_mm_metal) ([#2261](https://github.com/kindlingai/tessera/issues/2261)) ([9069696](https://github.com/kindlingai/tessera/commit/9069696593937c23d0d3913c7c85494cdcb50cd2))
* **metal-linear:** add wide_single knob and native MSL 3.1 multi-row BF16 GEMV in lanes_metal ([#2275](https://github.com/kindlingai/tessera/issues/2275)) ([1cd25ca](https://github.com/kindlingai/tessera/commit/1cd25ca48e2cf124f2745ee1fc2d831f5d3af81c))
* **metal-linear:** specialize mul1 picked trellis, add split-K decode, and union trellis_tensor SMEM ([#2255](https://github.com/kindlingai/tessera/issues/2255)) ([56e902e](https://github.com/kindlingai/tessera/commit/56e902e71d42d347a8fac4cdb4f053265820dc7c))
* **metal-linear:** zero-SMEM direct Metal 4 matmul2d and fused post-ops in tensor_mm_metal ([#2279](https://github.com/kindlingai/tessera/issues/2279)) ([ecae343](https://github.com/kindlingai/tessera/commit/ecae34306e038150b2c1f3e73af59fab5df5d775))
* **models:** reuse nvcc -ptx across CUDA arches with identical __CUDA_ARCH__ ([#2235](https://github.com/kindlingai/tessera/issues/2235)) ([413a758](https://github.com/kindlingai/tessera/commit/413a75874d92414f6e5fef9d8f24e60f2cbab415))
* **models:** split CUDA kernel check into nvcc -ptx and ptxas -O1 with PTX cache ([#2220](https://github.com/kindlingai/tessera/issues/2220)) ([2bfd726](https://github.com/kindlingai/tessera/commit/2bfd726cb7be87faf13484411094b71f72690e44))
* **rocm-linear:** add FP16 WMMA chunkwise WY prefill for Gated DeltaNet ([#2201](https://github.com/kindlingai/tessera/issues/2201)) ([192be42](https://github.com/kindlingai/tessera/commit/192be428c346947e87d6e9a63b321223b39b04b0))
* **rocm-linear:** group QSA listed attention and cut single-row LDS ([#2208](https://github.com/kindlingai/tessera/issues/2208)) ([c18a16c](https://github.com/kindlingai/tessera/commit/c18a16c8304b8b321c894e11e69215533631aca1))
* **rules:** add Blackwell m16n8k32 MXFP8 verify kernel for M=5..16 ([#2264](https://github.com/kindlingai/tessera/issues/2264)) ([96eb93b](https://github.com/kindlingai/tessera/commit/96eb93b67bab7979667e07742bd3523bd411944a))
* **rules:** fuse CUDA KDA vector-decay and b+f_a decode projections ([#2263](https://github.com/kindlingai/tessera/issues/2263)) ([8a488ba](https://github.com/kindlingai/tessera/commit/8a488baeb30faaaedeca59dbdc65cbff46717d11))
* **rules:** fuse hadamard-scale and axis-0/1 permute-concat joins ([#2232](https://github.com/kindlingai/tessera/issues/2232)) ([ecbb3eb](https://github.com/kindlingai/tessera/commit/ecbb3eb9f89fe555f40e3b6fee9df4ddfb29bf5f))
* **serve:** pick adaptive draft length for single-slot DFlash on sparse MoE ([#2248](https://github.com/kindlingai/tessera/issues/2248)) ([474b5bf](https://github.com/kindlingai/tessera/commit/474b5bfa7af2d54efc7a90a54a23b9cab93f76f5))
* **sim:** add calibrated Intel Arc Pro B70 chip profile ([#1987](https://github.com/kindlingai/tessera/issues/1987)) ([f29ec53](https://github.com/kindlingai/tessera/commit/f29ec5329c2fa4669a7f5bef4449cc1a4efdb83c))
* **speculate,serve:** online self-calibrating verify timing and skip cooldown for DFlash ([#2250](https://github.com/kindlingai/tessera/issues/2250)) ([d5254e6](https://github.com/kindlingai/tessera/commit/d5254e64ab9f2eb310800a68190af1074b1b320b))
* **speculate:** add opt-in online TTT fast-weights for DSpark and DFlash heads ([#2296](https://github.com/kindlingai/tessera/issues/2296)) ([09bdc5d](https://github.com/kindlingai/tessera/commit/09bdc5daadb797c9bf3c6da867252ae6066c451c))
* **speculate:** add permutation-invariant Philox Gumbel-Max coupled sampling ([#2280](https://github.com/kindlingai/tessera/issues/2280)) ([3c2276d](https://github.com/kindlingai/tessera/commit/3c2276dff68304c4797182a5e599cfa241ac9679))
* **speculate:** split the KFly drafter head across ranks ([#2262](https://github.com/kindlingai/tessera/issues/2262)) ([7e624f5](https://github.com/kindlingai/tessera/commit/7e624f541b147e6e86cdc2f9bac3231e8a4d690a))
* **speculate:** stage skipped DFlash taps on device via D2D copy ([#2287](https://github.com/kindlingai/tessera/issues/2287)) ([2f19faa](https://github.com/kindlingai/tessera/commit/2f19faa6595fe0ce3ce42c9e2a597036591a8271))
* **trellis:** opt-in single prep slot for fused MoE prefill ([#1866](https://github.com/kindlingai/tessera/issues/1866)) ([83a4e5d](https://github.com/kindlingai/tessera/commit/83a4e5d1bc621a61b1a99bd030b01f0312b96e26))

## [0.6.1](https://github.com/kindlingai/tessera/compare/v0.6.0...v0.6.1) (2026-12-06)


### Features

* **command,gpukit:** emit device_arch and driver in tesserax machine ([#2189](https://github.com/kindlingai/tessera/issues/2189)) ([14e3d7e](https://github.com/kindlingai/tessera/commit/14e3d7e5c47af2fcb74d092b35692ed845266864))
* **device:** add Volta sm_70 MMA, software ldmatrix, Sm70Acc, and cp16_bf16 ([#2114](https://github.com/kindlingai/tessera/issues/2114)) ([48629aa](https://github.com/kindlingai/tessera/commit/48629aa307e7bd96bf885df853881c35a77b25ab))
* **docker:** add Intel Level Zero and ocloc image variant ([#1955](https://github.com/kindlingai/tessera/issues/1955)) ([9dbabb6](https://github.com/kindlingai/tessera/commit/9dbabb63266bd0f4debb83ce4b3ce5f8ee68c5e8))
* **rule-cases,metal:** Metal mock limits, JSONL report, and 36 Metal JSON rule cases ([#2190](https://github.com/kindlingai/tessera/issues/2190)) ([9be2724](https://github.com/kindlingai/tessera/commit/9be27243beb5b1ca6037c70371c94a37a31a82c6))
* **rules:** exact BF16 head argmax behind an INT4 screen ([#2009](https://github.com/kindlingai/tessera/issues/2009)) ([0eb6a4d](https://github.com/kindlingai/tessera/commit/0eb6a4d32890104126c07df2f70f4407846c0911))
* **speculate:** fast-forward guided spans and support guided BatchMtp ([#2136](https://github.com/kindlingai/tessera/issues/2136)) ([5c4f207](https://github.com/kindlingai/tessera/commit/5c4f207305cf291a2c9d078811eb3cd496575806))


### Bug Fixes

* **deps:** build without a C compiler ([#2183](https://github.com/kindlingai/tessera/issues/2183)) ([574005b](https://github.com/kindlingai/tessera/commit/574005ba81b80544413dddb7009d9a865dd9662d))


### Performance

* **checkpoint,bundle,serve:** add page-aligned mmap, progress readers, parallel streaming, and lazy serving ([#2191](https://github.com/kindlingai/tessera/issues/2191)) ([46b90ad](https://github.com/kindlingai/tessera/commit/46b90adb80ba0f6abcab089d242fb07cedc133a5))
* **cuda-linear:** support non-1024 K in MXFP8 decode and narrow/multi GEMV ([#2185](https://github.com/kindlingai/tessera/issues/2185)) ([8789bea](https://github.com/kindlingai/tessera/commit/8789bea98915d948dc076f88a8b4684e4c2b0d0b))
* **graph:** shard rank-2 per-expert scale tables under EP and 2D grid ([#2152](https://github.com/kindlingai/tessera/issues/2152)) ([568651c](https://github.com/kindlingai/tessera/commit/568651c40ff80ba3b1fc1330355e70e64be944a1))
* **lower:** L2-resident row-strip lowering for CUDA prefill ([#2122](https://github.com/kindlingai/tessera/issues/2122)) ([a8dc158](https://github.com/kindlingai/tessera/commit/a8dc158224fee82b0f4f469818760bbcfe2200db))
* **metal-linear:** add a few-row matmul on F32 simdgroup matrices ([#2154](https://github.com/kindlingai/tessera/issues/2154)) ([c803e6e](https://github.com/kindlingai/tessera/commit/c803e6e888c25c63d123544f75c6fb4c2e96103b))
* **rocm-linear:** add 128x256 BF16 prefill tile and opt-in nontemporal stores ([#2194](https://github.com/kindlingai/tessera/issues/2194)) ([a3b76b7](https://github.com/kindlingai/tessera/commit/a3b76b7218c5c7bee6b80372f642cd1baa9d7203))

## [0.6.0](https://github.com/kindlingai/tessera/compare/v0.5.12...v0.6.0) (2026-12-06)


### Features

* **attention:** scope knob tables by plan Rows and chip ([#2078](https://github.com/kindlingai/tessera/issues/2078)) ([aba35a2](https://github.com/kindlingai/tessera/commit/aba35a2db52a7d539a6d92931629ee7e49668341))
* **chat,serve:** add native Kimi-K3.1-Pro XTML rendering and response parsing ([#2176](https://github.com/kindlingai/tessera/issues/2176)) ([9bc7647](https://github.com/kindlingai/tessera/commit/9bc764743bf3f4cd14e8c875c79b5d598582f17e))
* **command:** add --guard, --probe-rules, dynamic knob re-ranking, and WASM payload stripping to tesserax tune ([#2040](https://github.com/kindlingai/tessera/issues/2040)) ([d47b925](https://github.com/kindlingai/tessera/commit/d47b9259c1ce0d748434b0948b872fed10589e5f))
* **command:** dispatch all CLI commands through Task registry and MCP ([#2056](https://github.com/kindlingai/tessera/issues/2056)) ([d03d3bf](https://github.com/kindlingai/tessera/commit/d03d3bfccf97c3fe219b228bafcc9056eed7aae3))
* **command:** improve tesserax tune profiling, cache busting, parity, and row-scoped sweeping ([#2036](https://github.com/kindlingai/tessera/issues/2036)) ([c209a4f](https://github.com/kindlingai/tessera/commit/c209a4f1d780d999bb9bff012c425543a5e01114))
* **comm:** auto-select physical collective transport and link speeds ([#1977](https://github.com/kindlingai/tessera/issues/1977)) ([da5fe21](https://github.com/kindlingai/tessera/commit/da5fe218a3fd5b9e75f000b7303082c64e597089))
* **cuda-attention:** add launch-bounds knobs and plan-Rows scoping ([#2065](https://github.com/kindlingai/tessera/issues/2065)) ([71047db](https://github.com/kindlingai/tessera/commit/71047db0014689b7ec6d88acaae7ab47e026a9ae))
* **cuda-rocm-trellis:** deterministic L2-ordered prefill MoE down projection ([#2098](https://github.com/kindlingai/tessera/issues/2098)) ([9adc9e7](https://github.com/kindlingai/tessera/commit/9adc9e7a2c08f91f3f9cad838bef87dfa8523348))
* **device-grid,rocm-linear:** scope local collective and picked-trellis knobs ([#2088](https://github.com/kindlingai/tessera/issues/2088)) ([5afa1f3](https://github.com/kindlingai/tessera/commit/5afa1f3f6a1122d579d73aaf0a69e3a65374c4c1))
* **device-grid:** implement native BF16 activation I/O for P2P collectives ([#1973](https://github.com/kindlingai/tessera/issues/1973)) ([3afc68a](https://github.com/kindlingai/tessera/commit/3afc68a171c660d719ee97116cb7ba79f3715526))
* **dflash:** support speculators v0.9 DSpark config and Kimi-K3.1 taps ([#2150](https://github.com/kindlingai/tessera/issues/2150)) ([46c0642](https://github.com/kindlingai/tessera/commit/46c06429dfca7933fa1e288077d8b2732c043269))
* **kernels,lower:** scope kernel knobs by plan Rows and chip ([#2086](https://github.com/kindlingai/tessera/issues/2086)) ([c41f6b8](https://github.com/kindlingai/tessera/commit/c41f6b8b638d560c45e7b945a2eb0c4c9c818077))
* **linear,device-linear:** scope knob tables by plan Rows and chip ([#2085](https://github.com/kindlingai/tessera/issues/2085)) ([2fb4d19](https://github.com/kindlingai/tessera/commit/2fb4d1949d6ca756e446a0c5ebeaac306ea4d59f))
* **lower,serve:** move rank row env vars to knobs and promote staging/reads flags ([#2063](https://github.com/kindlingai/tessera/issues/2063)) ([5c1a687](https://github.com/kindlingai/tessera/commit/5c1a687cf07519ff8dffe764c419cd73729dbfe2))
* **overlay:** add generic weight overlay system for float and quantized models ([#1934](https://github.com/kindlingai/tessera/issues/1934)) ([c19ec93](https://github.com/kindlingai/tessera/commit/c19ec93f1517b65fe0d5b59e16a2f08b719080de))
* **platform:** add Platform::fp16_tile, sim fp8 fallback, and CUDA build args ([#2109](https://github.com/kindlingai/tessera/issues/2109)) ([0481b1a](https://github.com/kindlingai/tessera/commit/0481b1a7d9d875d8ded66f03c8076da6cedaeec9))
* **rules:** expose hc_mix and mm_bf16_narrow knobs and plan-Rows scoping ([#2003](https://github.com/kindlingai/tessera/issues/2003)) ([35abae2](https://github.com/kindlingai/tessera/commit/35abae205a258439df1659959ea75512e188527c))
* **rules:** expose mxfp8_k32 knobs, plan-Rows scoping, and shared test helpers ([#2062](https://github.com/kindlingai/tessera/issues/2062)) ([4de4a57](https://github.com/kindlingai/tessera/commit/4de4a574ed6064f1ead9a77a6d31142b11b753df))
* **serve:** report each step's chip-model estimate in /tune/explain ([#2025](https://github.com/kindlingai/tessera/issues/2025)) ([950e897](https://github.com/kindlingai/tessera/commit/950e8977fd6e5f61bc3acbdea38acda20110b4d6))
* **serve:** report speculative acceptance in usage and metrics ([#2160](https://github.com/kindlingai/tessera/issues/2160)) ([8ea2334](https://github.com/kindlingai/tessera/commit/8ea233430150d2f1ba0d398fd30fad241ae623c8))
* **serve:** return generated token_ids from /tune/measure ([#2035](https://github.com/kindlingai/tessera/issues/2035)) ([a007df7](https://github.com/kindlingai/tessera/commit/a007df790f5397c8986ef90565198df7c5a400fc))
* **trellis:** add the E4M3 pmul1x codebook ([#2037](https://github.com/kindlingai/tessera/issues/2037)) ([57bd702](https://github.com/kindlingai/tessera/commit/57bd7020b3f91a0220ed2c0b79502aa375d9dc02))
* **trellis:** scope trellis and shared_relu2 knobs by plan Rows and chip ([#2067](https://github.com/kindlingai/tessera/issues/2067)) ([272e700](https://github.com/kindlingai/tessera/commit/272e700ca82a5db91ce78251358b89af29447efa))


### Bug Fixes

* **bundle:** apply recipe overrides to generation and tokenizer configs ([#2055](https://github.com/kindlingai/tessera/issues/2055)) ([442c150](https://github.com/kindlingai/tessera/commit/442c150998d36b2268d804c3e1d6b41ca0ee1ce8))
* **bundle:** check repack alignment against each weight's sharded axis ([#2142](https://github.com/kindlingai/tessera/issues/2142)) ([7b84996](https://github.com/kindlingai/tessera/commit/7b84996d48e46797d147ecae0911707627ab864e))
* **bundle:** confirmed bugs from the bundle audit ([#2028](https://github.com/kindlingai/tessera/issues/2028)) ([9307523](https://github.com/kindlingai/tessera/commit/9307523a5796bf67b11fe73e3a962197876fd080))
* **bundle:** detect Hy4 DFly with the same rule the config reader uses ([#2050](https://github.com/kindlingai/tessera/issues/2050)) ([20088c7](https://github.com/kindlingai/tessera/commit/20088c737dadb41d6416781218533fb0f5beecf9))
* **bundle:** read the kfly-meld sidecar header through tessera_checkpoint ([#2053](https://github.com/kindlingai/tessera/issues/2053)) ([e2e7ac1](https://github.com/kindlingai/tessera/commit/e2e7ac1e1912b1daacd8279596dc34b3880ee672))
* **chat:** read tokenizer_config chat settings in one place ([#2052](https://github.com/kindlingai/tessera/issues/2052)) ([01f648b](https://github.com/kindlingai/tessera/commit/01f648b0b979f78c8a4597a2e80a172ef8f91ab6))
* **checkpoint:** route vocab manifest overrides to model-nonexperts in plain layouts ([#2180](https://github.com/kindlingai/tessera/issues/2180)) ([255e869](https://github.com/kindlingai/tessera/commit/255e86993c5971cb629cd85459161b2a5fc572f2))
* **ci:** drop moved mla_int4_test from the engine test filter ([#2159](https://github.com/kindlingai/tessera/issues/2159)) ([04cccf6](https://github.com/kindlingai/tessera/commit/04cccf601c85ccb3d0300c8b307883e6bcde7061))
* **ci:** keep the gate green before CI finishes ([48a03a4](https://github.com/kindlingai/tessera/commit/48a03a4f9fb22a8e329ee01f2083459e7efd836f))
* **ci:** point engine_lowering_report filter at target_test ([#2169](https://github.com/kindlingai/tessera/issues/2169)) ([dc5e284](https://github.com/kindlingai/tessera/commit/dc5e284aa235a3626a0c75e05ab48b738fce7d3d))
* **codegen:** eliminate 32B local-memory spill in CUDA cos/sin ([#2172](https://github.com/kindlingai/tessera/issues/2172)) ([5baf7f4](https://github.com/kindlingai/tessera/commit/5baf7f48f73066523502a8675b22c3fab0255359))
* **codegen:** rename kernel names that C-family dialects reserve ([#2132](https://github.com/kindlingai/tessera/issues/2132)) ([b5437cd](https://github.com/kindlingai/tessera/commit/b5437cd7661725117cf0569f173499e55b285a4b))
* **command:** enable --tune switch for local tesserax tune ([#2029](https://github.com/kindlingai/tessera/issues/2029)) ([6471074](https://github.com/kindlingai/tessera/commit/6471074e3d839749322c2a2d74fee6434fbd0a10))
* **cuda-attention:** keep fast_qsa_tc preferred at &gt;=512K context ([#2113](https://github.com/kindlingai/tessera/issues/2113)) ([47a4742](https://github.com/kindlingai/tessera/commit/47a474260b83d6ab67328b0a9ed46b18f704c352))
* **cuda-linear:** fail GPU tests when the required CUDA is missing ([#2083](https://github.com/kindlingai/tessera/issues/2083)) ([ae6a9c4](https://github.com/kindlingai/tessera/commit/ae6a9c437db045253fde35241a3612b21298bab4))
* **cuda-linear:** make narrow parity plan the narrow kernel on GB10 ([#2121](https://github.com/kindlingai/tessera/issues/2121)) ([c72f64e](https://github.com/kindlingai/tessera/commit/c72f64ea6f88ed51a7e6f8f27f34bbe92c080988))
* **cuda-linear:** restore CMX_RED_THREADS and CMX_RED_MIN_BLK defaults in mxfp8_prefill.cu ([#2140](https://github.com/kindlingai/tessera/issues/2140)) ([5b0718e](https://github.com/kindlingai/tessera/commit/5b0718edcb0fd6221e95032705a4f4ae57e549b0))
* **cuda-rocm-trellis:** drop unused DtrTune::of ([#2082](https://github.com/kindlingai/tessera/issues/2082)) ([52efa73](https://github.com/kindlingai/tessera/commit/52efa73bc966e803c77b09862cf71be282ac2bbd))
* **cuda-rocm-trellis:** keep row order inside MoE pick groups ([#2038](https://github.com/kindlingai/tessera/issues/2038)) ([e12a6b8](https://github.com/kindlingai/tessera/commit/e12a6b8da4538762efac8cdbd2ec69cfe4066963))
* **cuda-rocm-trellis:** sum decode MoE picks in a fixed order ([#2013](https://github.com/kindlingai/tessera/issues/2013)) ([18c5518](https://github.com/kindlingai/tessera/commit/18c5518fbc3dd58b9fb26a3806b8ef05f509e5bc))
* **device-linear:** cost every mx8 epilogue operand, reject bad RMS eps ([#2079](https://github.com/kindlingai/tessera/issues/2079)) ([f6ec90a](https://github.com/kindlingai/tessera/commit/f6ec90a9eb48b9d751e0ddbb51483b0216cc6424))
* **device-linear:** cost grouped picked_bf16 loads and MXFP8 decode work ([#2092](https://github.com/kindlingai/tessera/issues/2092)) ([3e4d470](https://github.com/kindlingai/tessera/commit/3e4d470918e125444be91daf3735cd7619a1d598))
* **device-linear:** fail GPU tests when the required CUDA is missing ([#2118](https://github.com/kindlingai/tessera/issues/2118)) ([8a418b9](https://github.com/kindlingai/tessera/commit/8a418b9add008f21e875cc8f27dfeb37dc766388))
* **device-linear:** use BF16 W8A16 tensor cores for small-batch MXFP8 on GB10 ([#2111](https://github.com/kindlingai/tessera/issues/2111)) ([2c7b423](https://github.com/kindlingai/tessera/commit/2c7b4234923e2e9206cdc81cf9c7d77c6e360f32))
* **engine:** re-admit waiting followers on context-limit retire and speed up inflight coalesce tests ([#2167](https://github.com/kindlingai/tessera/issues/2167)) ([83a95c3](https://github.com/kindlingai/tessera/commit/83a95c3bddb3f0e8ec27d77a0e581a4ddc5e0bf2))
* **gpukit:** gate cuda/rocm-only helpers so intel publish-lint passes ([#1966](https://github.com/kindlingai/tessera/issues/1966)) ([af7ca9d](https://github.com/kindlingai/tessera/commit/af7ca9d19eb68fce7fbfcb18bbe7e3f735e30588))
* **graph:** shard coupled row matmuls that share column-split feeders ([#2161](https://github.com/kindlingai/tessera/issues/2161)) ([159f28c](https://github.com/kindlingai/tessera/commit/159f28c394b25ceb3e87309bfe692d11b545ff3d))
* **hooks:** bound host landmarks of long prompt ends ([#2022](https://github.com/kindlingai/tessera/issues/2022)) ([9ac5ab8](https://github.com/kindlingai/tessera/commit/9ac5ab8196ffc21192ff26dc4d8b7c04a49e365a))
* **hooks:** free host landmarks that no kept tail reads ([#2061](https://github.com/kindlingai/tessera/issues/2061)) ([88d326e](https://github.com/kindlingai/tessera/commit/88d326e7bae8a98f9d1da5c9def477c555fee083))
* **hooks:** remove unused Weights::of ([#2181](https://github.com/kindlingai/tessera/issues/2181)) ([231265d](https://github.com/kindlingai/tessera/commit/231265d9e5ee340628e500ad314ef3ec4aa4b56a))
* **hooks:** skip pre-commit checks on empty commits ([d9a334d](https://github.com/kindlingai/tessera/commit/d9a334dadb2da853050ba953e9ef8977b84aa923))
* **hy4:** read the Engram table keys once through Keys ([#2033](https://github.com/kindlingai/tessera/issues/2033)) ([bfc993a](https://github.com/kindlingai/tessera/commit/bfc993aac63afdf7f4aa02ba74c8c86fc9da8a9f))
* **hy4:** refuse engram_fp8_embedding=false ([#2039](https://github.com/kindlingai/tessera/issues/2039)) ([775722c](https://github.com/kindlingai/tessera/commit/775722cfce18989b0bb13ad6237298efc904b59a))
* **lower:** accept the same sum wire names as --sum-wire ([#2042](https://github.com/kindlingai/tessera/issues/2042)) ([4d094da](https://github.com/kindlingai/tessera/commit/4d094daa00406c393345e6cd8e6226ae394338ce))
* **lower:** size an expert-split mixed set from its own experts ([#2134](https://github.com/kindlingai/tessera/issues/2134)) ([2e1745d](https://github.com/kindlingai/tessera/commit/2e1745db8da3e0bd24cc1566b529ccef5faac948))
* **lower:** size widened mixed-width weight slots by their own form ([#2123](https://github.com/kindlingai/tessera/issues/2123)) ([a3952ef](https://github.com/kindlingai/tessera/commit/a3952eff09a76c34f18d39855a1fba560f8eb0f5))
* **ranks:** read --backend with the TESSERA_BACKEND names ([#2046](https://github.com/kindlingai/tessera/issues/2046)) ([1bf1001](https://github.com/kindlingai/tessera/commit/1bf1001c07bc50d0f7b74d9685aeb5f7e5dd7bb4))
* **recipe:** ask for a newer tesserax instead of picking a smaller recipe ([#2170](https://github.com/kindlingai/tessera/issues/2170)) ([30db171](https://github.com/kindlingai/tessera/commit/30db171c6c1de83bee83b06a9bdcf4761b6344e0))
* **recipe:** check safetensors header lengths in dense shard plans ([#2047](https://github.com/kindlingai/tessera/issues/2047)) ([e1db783](https://github.com/kindlingai/tessera/commit/e1db78322206690d1f620b38632025dc81d8d33e))
* **recipe:** plan exlr8 downloads with the loader's manifest reader ([#2070](https://github.com/kindlingai/tessera/issues/2070)) ([4a285a1](https://github.com/kindlingai/tessera/commit/4a285a1411e2a87c663c394fb1476c2d16467d32))
* **tune:** log throughput on parity rejections and guard non-deterministic baselines ([#2075](https://github.com/kindlingai/tessera/issues/2075)) ([a41095a](https://github.com/kindlingai/tessera/commit/a41095a28dea3fbf38613334ca0337894758ad0e))
* **vision:** read image_token_id once, on each vision config ([#2058](https://github.com/kindlingai/tessera/issues/2058)) ([4a0787d](https://github.com/kindlingai/tessera/commit/4a0787d62da47abf8b6d5482e362569a58a09ec5))


### Performance

* **attention:** optimize gfx12 verify WMMA, FP8 KV, single-pass D=256 decode, and flash staging ([#1914](https://github.com/kindlingai/tessera/issues/1914)) ([bccf572](https://github.com/kindlingai/tessera/commit/bccf5722cd8bdb9ad47a4c09f32a50928ccf8f10))
* **checkpoint,bundle:** evict read byte range and slice/parallelize stacked expert loads ([#1827](https://github.com/kindlingai/tessera/issues/1827)) ([a873ff1](https://github.com/kindlingai/tessera/commit/a873ff13753196e9d02685429738840dcd5cec3a))
* **cuda-attention:** 12-bit shared-histogram radix compaction for QSA top-k ([#2105](https://github.com/kindlingai/tessera/issues/2105)) ([0fa6f99](https://github.com/kindlingai/tessera/commit/0fa6f9916798cba7ff513f5ec341c7b83aea3734))
* **cuda-attention:** compacted float2 decode kernel for ragged delta ([#1667](https://github.com/kindlingai/tessera/issues/1667)) ([743f982](https://github.com/kindlingai/tessera/commit/743f982135b636e14c1f1ed25bad16dc2f985ff1))
* **cuda-kernels:** decode one GDN row without shared staging ([#2064](https://github.com/kindlingai/tessera/issues/2064)) ([0b41ae8](https://github.com/kindlingai/tessera/commit/0b41ae88ecd7188780c774152bdf2f6b1ba011d8))
* **cuda-kernels:** fuse HyperConn inject projection into hc_post_norm ([#1658](https://github.com/kindlingai/tessera/issues/1658)) ([6293dc2](https://github.com/kindlingai/tessera/commit/6293dc2793cd2c5a69ae986e07a6cfa6801ee707))
* **cuda-linear:** fuse sibling MXFP8 prefill projections into cuda_mm_mxfp8_128_multi ([#2060](https://github.com/kindlingai/tessera/issues/2060)) ([e1992a0](https://github.com/kindlingai/tessera/commit/e1992a09c02029a3831fb78cecedeb52a8a0d374))
* **cuda-linear:** fuse SiLU and Sigmoid epilogues into cuda_gemv_mxfp8_narrow ([#2032](https://github.com/kindlingai/tessera/issues/2032)) ([871c01d](https://github.com/kindlingai/tessera/commit/871c01d9f54d9a5ef44950cd8154c86f1b506ab6))
* **cuda-linear:** register-pipelined WW=0 k3_mul1 path for r2_pf16 prefill ([#2144](https://github.com/kindlingai/tessera/issues/2144)) ([d3097bb](https://github.com/kindlingai/tessera/commit/d3097bb73a4870e90af03eb08071f4e071034076))
* **cuda-linear:** route GB10 M=1 wide MXFP8 decode to fast_gemv_mxfp8 ([#2120](https://github.com/kindlingai/tessera/issues/2120)) ([f614cca](https://github.com/kindlingai/tessera/commit/f614ccae6fbf6c02afc5bae9ee4fc5f61792d801))
* **cuda-rocm-attention:** add ROCm WMMA listed GQA and dense QSA prefill attention ([#2177](https://github.com/kindlingai/tessera/issues/2177)) ([a4ce848](https://github.com/kindlingai/tessera/commit/a4ce8485e06a1ee3bfeb3fe455c8dea56bde3df6))
* **cuda-rocm-attention:** fuse multi-row decode conv with SiLU and RMS ([#1993](https://github.com/kindlingai/tessera/issues/1993)) ([d99df69](https://github.com/kindlingai/tessera/commit/d99df696f4c1dc891d1fc05a8e74eea891dfe0e9))
* **cuda-rocm-trellis:** group 2-3 row decode on sm_121 and fast-path small ptr_group ([#2129](https://github.com/kindlingai/tessera/issues/2129)) ([111ad4f](https://github.com/kindlingai/tessera/commit/111ad4f763e54bdf2a359c34ffbed28f116f8e49))
* **cuda-rocm-trellis:** specialize uniform f16 MoE prefill to eliminate 256B lmem spills and split active tiles ([#2171](https://github.com/kindlingai/tessera/issues/2171)) ([c76ee6e](https://github.com/kindlingai/tessera/commit/c76ee6e3f1869de3af94d85b30892c545a524b2e))
* **engine,run-device,serve:** keep warmed plans resident and warm speculative segments ([#2069](https://github.com/kindlingai/tessera/issues/2069)) ([81dbc99](https://github.com/kindlingai/tessera/commit/81dbc998972aa7205818112b65a6b17d1a3a2522))
* **engine:** coalesce identical in-flight prefixes and live-fork state ([#2117](https://github.com/kindlingai/tessera/issues/2117)) ([7594bda](https://github.com/kindlingai/tessera/commit/7594bda2d6d08d0d5767e1229c40d4e06650d59f))
* **engine:** fold small pure-prefill tail chunks into the prior chunk ([#2102](https://github.com/kindlingai/tessera/issues/2102)) ([1a68879](https://github.com/kindlingai/tessera/commit/1a68879d6cf4c29bd1d0f175f4cf82a67a5f9a05))
* **engine:** reuse kept target plan across headless MTP rounds ([#2107](https://github.com/kindlingai/tessera/issues/2107)) ([eb1021e](https://github.com/kindlingai/tessera/commit/eb1021e4d6d966a0df09e6c721cbbbf54c97d9b8))
* **metal-linear:** run lanes_metal up to 16 rows under Exact ([#2106](https://github.com/kindlingai/tessera/issues/2106)) ([edc6695](https://github.com/kindlingai/tessera/commit/edc6695fb547f254a676a23474778c7e9c5f8967))
* **metal:** run picked trellis prefill on M5 tensor ops ([#1823](https://github.com/kindlingai/tessera/issues/1823)) ([3981e28](https://github.com/kindlingai/tessera/commit/3981e28277447040a14f4cef2a2de85c596045ae))
* **rocm-kernels:** add native ROCm QSA keys, exact FP32 scorer, and radix top-k expand ([#2182](https://github.com/kindlingai/tessera/issues/2182)) ([9421376](https://github.com/kindlingai/tessera/commit/9421376255550742dcd5b1aa70f04c7216ab5a97))
* **rocm-linear,device-linear:** cooperative BF16 GEMV/MV, double-buffered WMMA, and narrow-N matmul ([#2165](https://github.com/kindlingai/tessera/issues/2165)) ([c26447f](https://github.com/kindlingai/tessera/commit/c26447feb943fe23d45ecf420dc5074e74c948d0))
* **rocm-linear:** prefetch prefill activations and curb decode over-splitting in K4 trellis MoE ([#2163](https://github.com/kindlingai/tessera/issues/2163)) ([699a152](https://github.com/kindlingai/tessera/commit/699a15254a7987159e3b7a9b10462a5c92c65d1c))
* **rocm:** add gfx12 BK=64 int4/mxfp8 WMMA and folded-scale W4A8 iu8 prefill ([#2178](https://github.com/kindlingai/tessera/issues/2178)) ([ef98f1f](https://github.com/kindlingai/tessera/commit/ef98f1f018f2007d7d9a068b15c5eec0c6f0b03f))
* **rocm:** add vectorized shape-specialized gfx12 int4, q4_0, and mxfp8 GEMV ([#1913](https://github.com/kindlingai/tessera/issues/1913)) ([fd0af9b](https://github.com/kindlingai/tessera/commit/fd0af9b4b8b86103e6b3a848f2ffb404382bf842))
* **rules:** register-pipelined 512-elem MXFP8 picked decode ([#2094](https://github.com/kindlingai/tessera/issues/2094)) ([c084bbb](https://github.com/kindlingai/tessera/commit/c084bbbd3bb1d8cc601e2f6313477cee285a4ffb))
* **shard:** K-shard replicated matmuls added into an existing AllReduce ([#2164](https://github.com/kindlingai/tessera/issues/2164)) ([136f5a7](https://github.com/kindlingai/tessera/commit/136f5a7635b57b35e163046301c26179709fe1d7))
* **speculate:** add adaptive suffix-match hybrid drafting for MTP ([#2110](https://github.com/kindlingai/tessera/issues/2110)) ([e239492](https://github.com/kindlingai/tessera/commit/e2394923b30385272cff8ee472de0a17f415aa24))
* **speculate:** download host logits only for sampled rows in batched verify ([#2015](https://github.com/kindlingai/tessera/issues/2015)) ([f2f7412](https://github.com/kindlingai/tessera/commit/f2f7412302bd22f9d1113ba048b73823df9f346e))
* **speculate:** draw sampled verify rows on the device ([#2021](https://github.com/kindlingai/tessera/issues/2021)) ([9307231](https://github.com/kindlingai/tessera/commit/930723198ae6c7e708ffa32bf4d25dd2b672f551))
* **speculate:** pick batched MTP draft depth per round from measured round times ([#2020](https://github.com/kindlingai/tessera/issues/2020)) ([6602334](https://github.com/kindlingai/tessera/commit/660233425faa7f736663a69eff63dfe30b2d7ebf))
* **trellis:** drop redundant per-thread fence in decode FC1 ([#2100](https://github.com/kindlingai/tessera/issues/2100)) ([507d2b8](https://github.com/kindlingai/tessera/commit/507d2b89559a63c702c99b2ab515022460f74f63))
* **vae,linear:** pack VAE conv weights in BF16 and add BF16 Tensor Core 3x3 conv ([#1939](https://github.com/kindlingai/tessera/issues/1939)) ([3679392](https://github.com/kindlingai/tessera/commit/3679392a54d4b6173974e6144184ff870925e873))


### Miscellaneous

* release 0.6.0 ([b751c8f](https://github.com/kindlingai/tessera/commit/b751c8f0ad77cc4b26e2f1e08fdd466d5ce50964))

## [0.5.12](https://github.com/kindlingai/tessera/compare/v0.5.11...v0.5.12) (2026-12-05)


### Features

* **hy4:** add Tencent Hy4 (hy_v4 / hy_v4_vl) 774B support ([#2017](https://github.com/kindlingai/tessera/issues/2017)) ([c543474](https://github.com/kindlingai/tessera/commit/c5434749c30a1e567d89d9613b23c16664a80831))

## [0.5.11](https://github.com/kindlingai/tessera/compare/v0.5.10...v0.5.11) (2026-12-05)


### Features

* **attention:** add int4_512 NoPE KV format and Mla64NoPe rule ([#1682](https://github.com/kindlingai/tessera/issues/1682)) ([6a831ab](https://github.com/kindlingai/tessera/commit/6a831ab68dc4d168f93ddce309cac7fc6dd9eb8f))
* **models,bundle,recipes,parity:** add GLM-5.3-Flash model family and pro6000 recipe ([#1688](https://github.com/kindlingai/tessera/issues/1688)) ([0fddd78](https://github.com/kindlingai/tessera/commit/0fddd78899fdb6588de0889713d90414d8a8b77a))
* **qwen4,dflash:** add KFly target-tap melding and BF16 KflyTapAdapter ([#2012](https://github.com/kindlingai/tessera/issues/2012)) ([0d047b0](https://github.com/kindlingai/tessera/commit/0d047b0ff94256bce6b233b2f61629f0d43a00a7))


### Bug Fixes

* **speculate:** end BatchMtp exact tails at the last delivered token ([#2006](https://github.com/kindlingai/tessera/issues/2006)) ([751f844](https://github.com/kindlingai/tessera/commit/751f8445670240c1d8fb957fc420e62640d14d8b))


### Performance

* **run-device:** copy landmark state snapshots in one transfer ([#1992](https://github.com/kindlingai/tessera/issues/1992)) ([fd60478](https://github.com/kindlingai/tessera/commit/fd6047846ed72856ba9b8caabc1f7a8852178b01))

## [0.5.10](https://github.com/kindlingai/tessera/compare/v0.5.9...v0.5.10) (2026-12-05)


### Features

* **command:** add scriptable tesserax tune command for knob tuning and profiling ([#1996](https://github.com/kindlingai/tessera/issues/1996)) ([5f8307e](https://github.com/kindlingai/tessera/commit/5f8307e1ced54cd4783b59f6c9d9bb51f27e208b))
* **rules:** expose attention decode/sunk knobs and plan-Rows scoping ([#2000](https://github.com/kindlingai/tessera/issues/2000)) ([b066a04](https://github.com/kindlingai/tessera/commit/b066a04bd3b1ec6e912fb6eed8ad1e6f220ea211))
* **rules:** expose BF16, norm_mxfp8, and relu2 tuning knobs ([#1998](https://github.com/kindlingai/tessera/issues/1998)) ([9c64a40](https://github.com/kindlingai/tessera/commit/9c64a40267def82ee997f2aa7c5eea62fa268158))
* **rules:** expose delta, fast_delta, qsa, and hc_post tuning knobs ([#1985](https://github.com/kindlingai/tessera/issues/1985)) ([a6ac4b7](https://github.com/kindlingai/tessera/commit/a6ac4b76faa3245d5e2f4517a012f597a8a529ea))
* **serve:** add --sampling-defaults to take generation_config.json values ([#1968](https://github.com/kindlingai/tessera/issues/1968)) ([b916cc4](https://github.com/kindlingai/tessera/commit/b916cc41ae91fea722b3d168af652638a69291b6))
* **speculate:** reuse stateful prefixes in BatchMtp ([#1991](https://github.com/kindlingai/tessera/issues/1991)) ([3caffd6](https://github.com/kindlingai/tessera/commit/3caffd616a4ce371c639410c8a46d0ff7e61fc2a))


### Bug Fixes

* **chat:** close gaps in Qwen4 data marks ([#1997](https://github.com/kindlingai/tessera/issues/1997)) ([e8091b0](https://github.com/kindlingai/tessera/commit/e8091b07b8047aac7c19c1bba0b7d5f0c62d63fe))
* **lower:** key chip-model estimates by every field their load reads ([#1933](https://github.com/kindlingai/tessera/issues/1933)) ([997a404](https://github.com/kindlingai/tessera/commit/997a404490bdda9482dd910f361a2cd763f1e124))


### Performance

* **hooks:** plan 65-256 launch rows in steps of 32 ([#1988](https://github.com/kindlingai/tessera/issues/1988)) ([ac19976](https://github.com/kindlingai/tessera/commit/ac19976fef32e82f49774d57b75f371faaedb844))
* **hy4:** restore fused cuda_moe_route and fuse KFly target-tap melding ([#2001](https://github.com/kindlingai/tessera/issues/2001)) ([468f5c0](https://github.com/kindlingai/tessera/commit/468f5c0649162fcef36fabbd91cedcb8a772c863))
* **metal-attention:** fused QSA block scores and top-k selection ([#2002](https://github.com/kindlingai/tessera/issues/2002)) ([29e9e77](https://github.com/kindlingai/tessera/commit/29e9e7727b0e952db4f02075377392b915bab156))

## [0.5.9](https://github.com/kindlingai/tessera/compare/v0.5.8...v0.5.9) (2026-12-04)


### Features

* **command:** run remote commands with teleport --host and path staging ([#1984](https://github.com/kindlingai/tessera/issues/1984)) ([929355d](https://github.com/kindlingai/tessera/commit/929355d881679929d2c97750eb418b4ef45876e0))
* **cuda-linear:** expose decode, prefill, and relu2 tuning knobs ([#1979](https://github.com/kindlingai/tessera/issues/1979)) ([2018962](https://github.com/kindlingai/tessera/commit/2018962d48e0203376859a6c47bd863bad3eff8c))
* **lower:** add cost-selected native activation dtype ([#1965](https://github.com/kindlingai/tessera/issues/1965)) ([9fa0f28](https://github.com/kindlingai/tessera/commit/9fa0f2812c7250d7c166a688cec3d90b336e9dc2))
* **mla,exlr8:** support shared tap gauge in MLA and strip vocab_prefix in dense_place ([#1962](https://github.com/kindlingai/tessera/issues/1962)) ([3c386ad](https://github.com/kindlingai/tessera/commit/3c386ade0d76dac95e90fb5a981be05419955e9f))
* **recipe:** add named profiles, hardware filters, and effective config inspection ([#1961](https://github.com/kindlingai/tessera/issues/1961)) ([7e2e554](https://github.com/kindlingai/tessera/commit/7e2e554d3470ed6f7cedcc1e4b6466f4b13732be))
* **rules:** expose arx_sum threshold and mm mxfp8 evict tuning knobs ([#1941](https://github.com/kindlingai/tessera/issues/1941)) ([577b8bf](https://github.com/kindlingai/tessera/commit/577b8bf69e8f01c316135ff08b2de8560780640e))
* **trellis:** make decode block counts and chunk runtime knobs ([#1938](https://github.com/kindlingai/tessera/issues/1938)) ([1c30dad](https://github.com/kindlingai/tessera/commit/1c30dadffaecae649673fe3dc34387e03dee3698))


### Bug Fixes

* **chat:** read reasoning_effort max as the top level a template has ([#1967](https://github.com/kindlingai/tessera/issues/1967)) ([2d63aa8](https://github.com/kindlingai/tessera/commit/2d63aa8de6ae1567064b661a8cc22234561da514))
* **chat:** tokenize Qwen4 message data without control tokens ([#1971](https://github.com/kindlingai/tessera/issues/1971)) ([42d17c3](https://github.com/kindlingai/tessera/commit/42d17c37c6626170ee6376fae9de3d525ed51feb))
* **hooks:** saturate top_k at u32 in the rank broadcast ([#1978](https://github.com/kindlingai/tessera/issues/1978)) ([27fc413](https://github.com/kindlingai/tessera/commit/27fc4131b8ba93ae8e27eba3f4bb8507b7c3bcc0))
* **hooks:** scale native activation prefill probe by MoE sparsity ([#1976](https://github.com/kindlingai/tessera/issues/1976)) ([2e0a45f](https://github.com/kindlingai/tessera/commit/2e0a45f2af17bc3e497df145c130ca73e64831df))


### Performance

* **bundle:** keep Inkling-2 KV rows in BF16 by default ([#1910](https://github.com/kindlingai/tessera/issues/1910)) ([9f07a86](https://github.com/kindlingai/tessera/commit/9f07a86c94ecb44898439253adf118504f707b68))
* **cuda-linear:** add SM-scaled split-K candidates for narrow-N BF16 prefill ([#1943](https://github.com/kindlingai/tessera/issues/1943)) ([922e05f](https://github.com/kindlingai/tessera/commit/922e05f19982f73172b63bb4931730850012f7e8))
* **cuda-linear:** enable cuda_hc_up_mix_mxfp8 for K % 256 == 0 with 4-lane K&lt;=256 decode ([#1899](https://github.com/kindlingai/tessera/issues/1899)) ([7925799](https://github.com/kindlingai/tessera/commit/792579905095dfae4195e31a252a135a2b4b1069))
* **device-linear:** prefer 64x128 BF16 matmul over 64x64 for F32 activations ([#1942](https://github.com/kindlingai/tessera/issues/1942)) ([2610e98](https://github.com/kindlingai/tessera/commit/2610e9880a851ed7a74ec4a5947d98dc777422db))
* **device-linear:** warp-coalesced 256-K MXFP8 slab loader for grouped BF16 MoE ([#1963](https://github.com/kindlingai/tessera/issues/1963)) ([a12817f](https://github.com/kindlingai/tessera/commit/a12817f45117673e6e4f49ac1d3f737440920497))
* **models-dense:** add digest cache and thread cap to kernels_test ([#1964](https://github.com/kindlingai/tessera/issues/1964)) ([6eb6020](https://github.com/kindlingai/tessera/commit/6eb602033681670bb3b57c54547955ef3845c24b))
* **publish:** parallelize lint emit once per package and preserve mtimes ([#1960](https://github.com/kindlingai/tessera/issues/1960)) ([55d1bf2](https://github.com/kindlingai/tessera/commit/55d1bf28588556f66f1b0bb2452a93217cdb6cb3))
* **qsa:** add incremental block-key cache with 3D M-RoPE and BF16 TC ([#1908](https://github.com/kindlingai/tessera/issues/1908)) ([b00c7b9](https://github.com/kindlingai/tessera/commit/b00c7b9e69cc281e2730270982717501848ced4f))
* **rules:** fuse small-batch CUDA BF16 SwiGLU gate+up projections ([#1918](https://github.com/kindlingai/tessera/issues/1918)) ([af39c75](https://github.com/kindlingai/tessera/commit/af39c756593da190a775a2192838950eb74e90c3))

## [0.5.8](https://github.com/kindlingai/tessera/compare/v0.5.7...v0.5.8) (2026-12-04)


### Features

* **bundle:** load the Inkling-2 vision tower ([#1928](https://github.com/kindlingai/tessera/issues/1928)) ([1bcc24c](https://github.com/kindlingai/tessera/commit/1bcc24c413375b5b1d1ad77f37885db7c5793e47))
* **bundle:** register non-looped Inkling-2 architecture spots ([#1598](https://github.com/kindlingai/tessera/issues/1598)) ([8c85d81](https://github.com/kindlingai/tessera/commit/8c85d8148265f94d05bc8ba3adc932dea81c5b58))
* **command:** drive built-in model routing and chat from embedded route.js ([#1922](https://github.com/kindlingai/tessera/issues/1922)) ([93d8b8d](https://github.com/kindlingai/tessera/commit/93d8b8d462c69a3062850af8d5e7fd04a9ed5cb1))
* **engine:** add batch:decode_steps for answer-only steps after prompt rows ([#1886](https://github.com/kindlingai/tessera/issues/1886)) ([ffed275](https://github.com/kindlingai/tessera/commit/ffed2757dd4d79470fcb5471e1327df43e2a9297))
* **flux2:** add LoRA adapter loading, weight merging, and --lora CLI support ([#1909](https://github.com/kindlingai/tessera/issues/1909)) ([739e267](https://github.com/kindlingai/tessera/commit/739e2670f8c0dfb399b1555ec0fbbaf9d3ec0138))
* **flux2:** support sharded transformers, dynamic offload, and CFG for FLUX.2-klein-9B ([#1904](https://github.com/kindlingai/tessera/issues/1904)) ([b30e106](https://github.com/kindlingai/tessera/commit/b30e106ca54fd62d3e740f5f5a1e340253c33a4c))
* **models:** add Inkling-2 vision tower graph ([#1912](https://github.com/kindlingai/tessera/issues/1912)) ([073d4e2](https://github.com/kindlingai/tessera/commit/073d4e2e67ae8de18a337c7503a56d21b34d53c2))
* **models:** splice visual embeddings into Inkling-2 ([#1915](https://github.com/kindlingai/tessera/issues/1915)) ([7a965c8](https://github.com/kindlingai/tessera/commit/7a965c8f9c5e2d0c2e505860d55f8728479e3d65))
* **recipe:** add flux2-klein-9b built-in recipe and catalog entry ([#1903](https://github.com/kindlingai/tessera/issues/1903)) ([11a3d18](https://github.com/kindlingai/tessera/commit/11a3d18ab5039d11e26e66c71ab58de4acd8a60f))
* **rules:** expose trellis_relu2, resid_gate, and picked_bf16 tuning knobs ([#1935](https://github.com/kindlingai/tessera/issues/1935)) ([6d94b3b](https://github.com/kindlingai/tessera/commit/6d94b3ba5770003e9ccff9c1f0766fb9b2b7ea36))
* **script:** support TypeScript (.ts/.mts) via tessera-quickjs-wasm 0.1.1590002 ([#1930](https://github.com/kindlingai/tessera/issues/1930)) ([7f5ad81](https://github.com/kindlingai/tessera/commit/7f5ad81f49f845cd4c1776a2ef4783b471d3b2ef))
* **tasks:** encode images for the Inkling-2 vision tower ([#1917](https://github.com/kindlingai/tessera/issues/1917)) ([8ca1162](https://github.com/kindlingai/tessera/commit/8ca11623c5a580ce9d27b33e709dda02416a2752))
* **tesserax:** add guarded host memory compaction ([#1750](https://github.com/kindlingai/tessera/issues/1750)) ([3da1693](https://github.com/kindlingai/tessera/commit/3da169398865022f0c9cfd2ec0c3495941f1b313))


### Bug Fixes

* **ci:** show failing job and compiler errors clearly in success check run ([#1709](https://github.com/kindlingai/tessera/issues/1709)) ([59b9f54](https://github.com/kindlingai/tessera/commit/59b9f545520866ff0a2038455d34575570f7c822))
* **codegen:** preserve u64 types in kernel locals and kept-row offsets ([#1902](https://github.com/kindlingai/tessera/issues/1902)) ([8137f61](https://github.com/kindlingai/tessera/commit/8137f61607f349c8d72b0f79f8a79046f1a1f8fb))
* **command:** sync models::table intro with README.md ([#1921](https://github.com/kindlingai/tessera/issues/1921)) ([f1e0ccf](https://github.com/kindlingai/tessera/commit/f1e0ccf3e1811fc429149595d58bc65c9e646b7e))
* **cuda-rocm-trellis:** expose ptr_cast_bf16 on pre-Blackwell CUDA arches ([#1927](https://github.com/kindlingai/tessera/issues/1927)) ([0ed9487](https://github.com/kindlingai/tessera/commit/0ed94870c4099b57b8cc6ea899a55ce7884aef27))
* **hooks:** give a seed the same tokens on host and device ([#1925](https://github.com/kindlingai/tessera/issues/1925)) ([0dcfd32](https://github.com/kindlingai/tessera/commit/0dcfd32f3d857f9f06b8872b921b2fc1bc84de24))


### Performance

* **cuda-attention:** prevent K/V loop unrolling spill in tessera_gqa256_f32_fp8 ([#1923](https://github.com/kindlingai/tessera/issues/1923)) ([5c4fe5c](https://github.com/kindlingai/tessera/commit/5c4fe5c19e6a53de0be675939e74687e1c0c5154))
* **cuda-linear:** scale relu2 prefill bm128 threshold by global experts ([#1897](https://github.com/kindlingai/tessera/issues/1897)) ([d308768](https://github.com/kindlingai/tessera/commit/d30876819c53982af96b83a42da21971182596d4))
* **cuda-linear:** use cp.async zero-fill in r2p_cp_btab ([#1895](https://github.com/kindlingai/tessera/issues/1895)) ([6521191](https://github.com/kindlingai/tessera/commit/6521191cfebe3fe67b2e5998052b3494307987e5))
* **cuda-rocm-trellis:** enable FP16 fused MoE prefill and mul1 kernels on pre-Blackwell GPUs ([#1929](https://github.com/kindlingai/tessera/issues/1929)) ([0aea643](https://github.com/kindlingai/tessera/commit/0aea643ed713f92ded9e5da8cde8a45c7b35636c))
* **cuda-rocm-trellis:** specialize k3_mul1 and k4_mul1 fused MoE decode kernels ([#1932](https://github.com/kindlingai/tessera/issues/1932)) ([aea82d4](https://github.com/kindlingai/tessera/commit/aea82d4c99d03f6fb6b90a9d3dd34aa4c25a9b1f))
* **device:** shift sequentially in decode_k2_mul1_half ([#1896](https://github.com/kindlingai/tessera/issues/1896)) ([14c5f7b](https://github.com/kindlingai/tessera/commit/14c5f7b7a08a54dca147426a3819046233231597))
* **device:** transpose MXFP8 tile scales into sb4 words for Blackwell QMMA.SF ([#1862](https://github.com/kindlingai/tessera/issues/1862)) ([2e70903](https://github.com/kindlingai/tessera/commit/2e7090386662b12dc222016fbf60c4219de33d4f))
* **engine:** use Linux WILLNEED for small PLE batches and skip warm thread on cached decode ([#1920](https://github.com/kindlingai/tessera/issues/1920)) ([f78bdc5](https://github.com/kindlingai/tessera/commit/f78bdc5625886ae16a6bd54f61f5e13b7b3a897e))
* **rules:** add MXFP8 weight support to cuda_gdn_ab ([#1898](https://github.com/kindlingai/tessera/issues/1898)) ([3a98975](https://github.com/kindlingai/tessera/commit/3a9897586d2f32e4797d3cd43910bf67ea415f39))
* **rules:** enable L2 caching and rn=2 in CUDA picked MXFP8 decode ([#1911](https://github.com/kindlingai/tessera/issues/1911)) ([595496e](https://github.com/kindlingai/tessera/commit/595496e7fa38a605f63af911e96df797cd6d4616))

## [0.5.7](https://github.com/kindlingai/tessera/compare/v0.5.6...v0.5.7) (2026-12-04)


### Bug Fixes

* **build:** rebuild crates when include_dir folders gain or lose files ([#1893](https://github.com/kindlingai/tessera/issues/1893)) ([dadece1](https://github.com/kindlingai/tessera/commit/dadece132507afbbf0894c7855b7c4ae0675f6d7))
* **checkpoint:** wrap standalone exlr8-mtp.safetensors through Quant to split fused 3D experts ([#1892](https://github.com/kindlingai/tessera/issues/1892)) ([373ffd5](https://github.com/kindlingai/tessera/commit/373ffd5a5412206ff0a03acb3e247495215f70d6))
* **engine:** pick on device only with one token and logits output ([#1874](https://github.com/kindlingai/tessera/issues/1874)) ([22c1e0a](https://github.com/kindlingai/tessera/commit/22c1e0a3bb4c4172e5cd9702335b134e7c88d3a7))
* **kernels:** keep the argmax peaks_chunk grid within u32 thread ids ([#1877](https://github.com/kindlingai/tessera/issues/1877)) ([4238eff](https://github.com/kindlingai/tessera/commit/4238eff505a0268765be67e1c682d6c741bbf65d))
* **lower:** refuse partial launch masks on entries past 32 outputs ([#1878](https://github.com/kindlingai/tessera/issues/1878)) ([814991a](https://github.com/kindlingai/tessera/commit/814991ab3d10438bb42f0390788bf8ad5864b48c))


### Performance

* **cuda-rocm-attention:** run inner slot passes of flash blocks in parallel ([#1833](https://github.com/kindlingai/tessera/issues/1833)) ([3bd2a9d](https://github.com/kindlingai/tessera/commit/3bd2a9d9069c26b1816e9ff269f2351d13830506))
* **cuda-trellis:** fuse Exact picked MoE prefill with f16 operands ([#1884](https://github.com/kindlingai/tessera/issues/1884)) ([ac9755c](https://github.com/kindlingai/tessera/commit/ac9755cfb9133bb073f26487cab30366eadb5780))
* **device-linear:** double-buffer raw MXFP8 weights and dequant directly into MMA registers ([#1894](https://github.com/kindlingai/tessera/issues/1894)) ([ca4c89f](https://github.com/kindlingai/tessera/commit/ca4c89f6b5d832b7fe7d2f34f96ae62681988aac))
* **rules:** cap cuda_picked_bf16 max_rows to yield batched MoE to grouped TC ([#1885](https://github.com/kindlingai/tessera/issues/1885)) ([bafb561](https://github.com/kindlingai/tessera/commit/bafb561671edec42c42d1e3d418de28769911b50))

## [0.5.6](https://github.com/kindlingai/tessera/compare/v0.5.5...v0.5.6) (2026-12-04)


### Features

* **bundle:** repack 3D MoE expert weights under --weight-dtype mxfp8 ([#1871](https://github.com/kindlingai/tessera/issues/1871)) ([c834e68](https://github.com/kindlingai/tessera/commit/c834e68b89f79d3994cf5d6356d128ab3beb1d4b))
* **bundle:** wire native Qwen4 MTP loader ([#1858](https://github.com/kindlingai/tessera/issues/1858)) ([812e050](https://github.com/kindlingai/tessera/commit/812e050e7c0c3655fc9b1467c544a32ee9368244))
* **models,parity:** add Qwen4-35B-A3B preset, shard and parity tests ([#1844](https://github.com/kindlingai/tessera/issues/1844)) ([dd43e67](https://github.com/kindlingai/tessera/commit/dd43e671f7e8135726cbcc10eca9a3baba2d2465))
* **models,speculate:** add native Qwen4 MTP stepper and dual-width chaining ([#1846](https://github.com/kindlingai/tessera/issues/1846)) ([3892192](https://github.com/kindlingai/tessera/commit/3892192fadc7baf39d4e9abedcb26a538100bd73))
* **serve:** accept chat_template_kwargs.preserve_thinking ([#1843](https://github.com/kindlingai/tessera/issues/1843)) ([2d417cb](https://github.com/kindlingai/tessera/commit/2d417cbeec748b6934222ad0bc872f7ee1683431))
* **serve:** bound Inkling thinking with a budget instead of a ban ([#1825](https://github.com/kindlingai/tessera/issues/1825)) ([d296433](https://github.com/kindlingai/tessera/commit/d2964331941c4266bbd66a3fa2f1bc426133dcd6))


### Bug Fixes

* **cuda-attention:** define missing delta_tile_32x32 helper in fast_delta.cu ([#1826](https://github.com/kindlingai/tessera/issues/1826)) ([47c8bcd](https://github.com/kindlingai/tessera/commit/47c8bcdb51d0630a2c9f8062bd3df639ff811b26))
* **cuda-attention:** support 3D M-RoPE in fast_qsa_keys ([#1842](https://github.com/kindlingai/tessera/issues/1842)) ([6d59fe1](https://github.com/kindlingai/tessera/commit/6d59fe1918843f94adc3cfd4df54cd55cc799a7a))
* **frontend:** support qwen4 exlr8 manifest, 2D quant slicing, and shared experts ([#1845](https://github.com/kindlingai/tessera/issues/1845)) ([de1f5b8](https://github.com/kindlingai/tessera/commit/de1f5b83d204c8188b48bc9a6b6bf58ce2a23ba6))
* **speculate:** disable partial prefix reuse in BatchMtp for stateful targets ([#1852](https://github.com/kindlingai/tessera/issues/1852)) ([f143679](https://github.com/kindlingai/tessera/commit/f14367928cd2725ac7d1cd7809c7055112912b9e))


### Performance

* **arx:** pipeline row-major all_gather across 16 pieces ([#1882](https://github.com/kindlingai/tessera/issues/1882)) ([95242de](https://github.com/kindlingai/tessera/commit/95242de2f63eefe6b441c7541a76cccf0c4bfb10))
* **cuda-attention:** add BF16 Tensor-Core fast_qsa_batch scorer under Compute::Bf16 ([#1853](https://github.com/kindlingai/tessera/issues/1853)) ([9a89eef](https://github.com/kindlingai/tessera/commit/9a89eefe2a85e1a623156ad94e3dced22d9ffc78))
* **cuda-linear:** 1D TMA tiled X/xs loads for Blackwell MXFP8 prefill ([#1848](https://github.com/kindlingai/tessera/issues/1848)) ([67747c7](https://github.com/kindlingai/tessera/commit/67747c76bad4cdf5cca238966f9bdb8f6d0aa918))
* **cuda-linear:** add split-K MXFP8 prefill for trellis_shared_relu2 ([#1850](https://github.com/kindlingai/tessera/issues/1850)) ([973479f](https://github.com/kindlingai/tessera/commit/973479f14aa224bc2ebaccb0dfc22281721bb6ba))
* **cuda-linear:** enable 2-way split-K for small-tile trellis_shared_relu2 down prefill ([#1863](https://github.com/kindlingai/tessera/issues/1863)) ([f1de428](https://github.com/kindlingai/tessera/commit/f1de428c6d0801f6729d5916b15f49110b9fdb5e))
* **cuda-linear:** specialize NT=16 partial-tile MMA for the ReLU^2 prefill down projection ([#1849](https://github.com/kindlingai/tessera/issues/1849)) ([7d315ff](https://github.com/kindlingai/tessera/commit/7d315fffcefbb1cc0ffc6be4141f644688575004))
* **cuda-linear:** specialize shared-memory histogram path in r2_pf_group ([#1859](https://github.com/kindlingai/tessera/issues/1859)) ([1443767](https://github.com/kindlingai/tessera/commit/14437673a8cd8cb7233cada8e4a4b67972c64d6b))
* **cuda-rocm-attention:** fuse three sibling row1 conv+silu+rms ops on CUDA ([#1868](https://github.com/kindlingai/tessera/issues/1868)) ([70667e4](https://github.com/kindlingai/tessera/commit/70667e4f8af3393664bfdefe255e3cf5029bb7a4))
* **cuda-rocm-attention:** support picked QSA key lists in decode_sunk ([#1856](https://github.com/kindlingai/tessera/issues/1856)) ([195338d](https://github.com/kindlingai/tessera/commit/195338d53404a591c5a941c7b709c87fb4d57afa))
* **device-linear:** accept F32 activations in grouped BF16 MoE GEMM ([#1851](https://github.com/kindlingai/tessera/issues/1851)) ([e6ec8da](https://github.com/kindlingai/tessera/commit/e6ec8da254f81f290350e3c5ac30c8167eaeefde))
* **device-linear:** async 128-bit MXFP8 loads in grouped MoE GEMM ([#1881](https://github.com/kindlingai/tessera/issues/1881)) ([5ccf358](https://github.com/kindlingai/tessera/commit/5ccf358ba7c54af152f32c50927079984af411fe))
* **device-linear:** emit native BF16 outputs from multi-output MXFP8 matmuls ([#1883](https://github.com/kindlingai/tessera/issues/1883)) ([c0faeb2](https://github.com/kindlingai/tessera/commit/c0faeb2422aceb1d0854badb84a991f45564af56))
* **device-linear:** support MXFP8 weights in grouped MoE Tensor-Core GEMM ([#1869](https://github.com/kindlingai/tessera/issues/1869)) ([39fa564](https://github.com/kindlingai/tessera/commit/39fa564ecb8dfdece47078d83e164e3f3638ee17))
* **device:** use PRMT byte-extract for k2 mul1 MXFP8 prefill decode ([#1860](https://github.com/kindlingai/tessera/issues/1860)) ([472a8c0](https://github.com/kindlingai/tessera/commit/472a8c0168a4aefaba5a10334169cc0b16bc7cbc))
* **engine:** overlap PLE cache warming with MTP drafting and lowering ([#1864](https://github.com/kindlingai/tessera/issues/1864)) ([770b1f8](https://github.com/kindlingai/tessera/commit/770b1f8ba8932adde74dec8bbcf41cba0a2e7d6f))
* **rules:** add CUDA multi-output BF16 decode GEMV ([#1855](https://github.com/kindlingai/tessera/issues/1855)) ([c334e11](https://github.com/kindlingai/tessera/commit/c334e1127712df6e580dc0c7f473eac86bc41e0d))
* **rules:** add CUDA warp-cooperative BF16 picked MoE decode kernels ([#1854](https://github.com/kindlingai/tessera/issues/1854)) ([6068d7c](https://github.com/kindlingai/tessera/commit/6068d7c6b4a72dde8712a7511f1f92b8e9c5324b))
* **rules:** compact trellis_relu2 decode btab layout by active tile rows ([#1875](https://github.com/kindlingai/tessera/issues/1875)) ([3145b28](https://github.com/kindlingai/tessera/commit/3145b28bba434da0a8fc5773b37b53426fd7a4cb))
* **rules:** double-buffer dual-output k2 mul1 decode in trellis_relu2 ([#1861](https://github.com/kindlingai/tessera/issues/1861)) ([2fcf6b6](https://github.com/kindlingai/tessera/commit/2fcf6b60c3ab876c60d7948e61ec02c004b312f2))
* **rules:** extend CUDA BF16 multi-output GEMV to small batches (rows 2..=8) ([#1876](https://github.com/kindlingai/tessera/issues/1876)) ([4687ab4](https://github.com/kindlingai/tessera/commit/4687ab458a148c373c7a8d9301bb1982aafc1108))
* **rules:** extend CUDA GDN decay/rate GEMV to small batches (rows 2..=8) ([#1879](https://github.com/kindlingai/tessera/issues/1879)) ([3edd91c](https://github.com/kindlingai/tessera/commit/3edd91cd6910fc3776a6939a6e2c50cb31f6db33))
* **rules:** extend grouped 3-way split-K in trellis_relu2 decode to medium batches ([#1880](https://github.com/kindlingai/tessera/issues/1880)) ([d0441db](https://github.com/kindlingai/tessera/commit/d0441dbed5a9495ff51922633eda4e238b977c0f))
* **rules:** fuse BF16 picked down_proj and weighted mix on CUDA ([#1857](https://github.com/kindlingai/tessera/issues/1857)) ([c716776](https://github.com/kindlingai/tessera/commit/c7167769b96650d0bb7a7daf7a04de89d0c82747))
* **rules:** fuse GDN decay and rate BF16 decode GEMVs on CUDA ([#1865](https://github.com/kindlingai/tessera/issues/1865)) ([9bd04a5](https://github.com/kindlingai/tessera/commit/9bd04a568d07d9fa03cb9b547c2aa59a07fd159e))
* **rules:** fuse QSA indexer Q norm+RoPE and K scatter into kv_norm_scatter ([#1873](https://github.com/kindlingai/tessera/issues/1873)) ([fc28e5c](https://github.com/kindlingai/tessera/commit/fc28e5c895936535aadf831294321874a92ba586))
* **rules:** stream 128-bit MXFP8 weight loads in CUDA picked MoE decode ([#1872](https://github.com/kindlingai/tessera/issues/1872)) ([9fe5dc8](https://github.com/kindlingai/tessera/commit/9fe5dc8e836e7da48eb3a6c7339b89fbb5adb35d))
* **rules:** support 256-dim zero-centered partial RoPE/M-RoPE in kv_norm_scatter ([#1867](https://github.com/kindlingai/tessera/issues/1867)) ([155ced3](https://github.com/kindlingai/tessera/commit/155ced3907847344adb59a546304fe592aec966b))
* **rules:** support MXFP8 weights in CUDA picked MoE decode kernels ([#1870](https://github.com/kindlingai/tessera/issues/1870)) ([51f67e1](https://github.com/kindlingai/tessera/commit/51f67e10207e79caa5adae9dd8dd8f619d1a1cf3))
* **run-device:** draw sampled tokens on CUDA devices ([#1811](https://github.com/kindlingai/tessera/issues/1811)) ([4abddd3](https://github.com/kindlingai/tessera/commit/4abddd309964a5f2d3f58303b810dce373e7b3fe))
* **trellis:** fuse clamped SwiGLU post-ops in picked trellis decode and MoE prefill ([#1555](https://github.com/kindlingai/tessera/issues/1555)) ([2673b4b](https://github.com/kindlingai/tessera/commit/2673b4b921e972210eab265c8997984c2455d494))

## [0.5.5](https://github.com/kindlingai/tessera/compare/v0.5.4...v0.5.5) (2026-12-04)


### Features

* **bundle:** load sharded Qwen4 PLE embedding tables ([#1818](https://github.com/kindlingai/tessera/issues/1818)) ([f5f9d81](https://github.com/kindlingai/tessera/commit/f5f9d81ff6c0448882d88cef81a51b7f43b4df51))
* **chat,bundle,recipe:** fall back to tokenizer-compat/chat_template.jinja ([#1835](https://github.com/kindlingai/tessera/issues/1835)) ([6235080](https://github.com/kindlingai/tessera/commit/62350809714ba4b384180dc71b472b61bf04fb0c))
* **chat:** support compact think tags and off/xhigh reasoning effort ([#1812](https://github.com/kindlingai/tessera/issues/1812)) ([e93c57c](https://github.com/kindlingai/tessera/commit/e93c57ced6056f4b93ccc0e9f279bea342069519))
* **engine:** restore shared prompt prefixes of stateful models on any slot ([#1721](https://github.com/kindlingai/tessera/issues/1721)) ([507f177](https://github.com/kindlingai/tessera/commit/507f1774e148a6668ec1803fe9d023347ec4cf8b))
* **models,bundle:** add Qwen4 MoE and multi-layer PLE support ([#1803](https://github.com/kindlingai/tessera/issues/1803)) ([dd5b85f](https://github.com/kindlingai/tessera/commit/dd5b85fde586cc9c6296c8b121b1e36c57197bbf))
* **models,bundle:** add Qwen4 vision and 3D M-RoPE multimodal support ([#1807](https://github.com/kindlingai/tessera/issues/1807)) ([cdb67c3](https://github.com/kindlingai/tessera/commit/cdb67c3a88455654bb31e83ded3c457632d17aee))
* **platform:** add hardware-accurate offline Platform presets ([#1830](https://github.com/kindlingai/tessera/issues/1830)) ([7cbeadd](https://github.com/kindlingai/tessera/commit/7cbeaddeb538c6744d9ae6070a836b401df218df))
* **script:** run QuickJS scripts in wasm via bundled tessera-quickjs-wasm ([#1712](https://github.com/kindlingai/tessera/issues/1712)) ([e37df31](https://github.com/kindlingai/tessera/commit/e37df31b18e5cea71af8793a09454f111fce5ff2))
* **tokenize,recipe:** fall back to tokenizer-compat/tokenizer.json ([#1808](https://github.com/kindlingai/tessera/issues/1808)) ([eabeaa0](https://github.com/kindlingai/tessera/commit/eabeaa0b52cf871897ece5b5ab8830f0ea20620b))


### Bug Fixes

* **chat:** parse an Inkling-2 call that opens inside a text block ([#1821](https://github.com/kindlingai/tessera/issues/1821)) ([1f4f149](https://github.com/kindlingai/tessera/commit/1f4f14926eaf186d4e9636ac3ad4e1cbe9665334))
* **chat:** print tojson floats as Python json.dumps does ([#1779](https://github.com/kindlingai/tessera/issues/1779)) ([a84c514](https://github.com/kindlingai/tessera/commit/a84c5147dce9f8898eeab6d1907426625199b233))
* **gpukit:** read exact gcnArchName on ROCm via hipGetDevicePropertiesR0600 ([#1829](https://github.com/kindlingai/tessera/issues/1829)) ([babe375](https://github.com/kindlingai/tessera/commit/babe37561ca2048520252018e8409509ae166739))
* **platform,kv:** match macOS sysctlbyname extern signature ([#1817](https://github.com/kindlingai/tessera/issues/1817)) ([fc9405c](https://github.com/kindlingai/tessera/commit/fc9405c725bb286a26b5a1dd38fce535b427da58))


### Performance

* **attention:** let listed_split read bf16 keys and values ([#1804](https://github.com/kindlingai/tessera/issues/1804)) ([13321b9](https://github.com/kindlingai/tessera/commit/13321b96ca86ca5c73708f1e8b381cf4e14eb1b2))
* **comm,device-grid:** 2-hop in-network 4-rank ARX ring reduce-scatter ([#1837](https://github.com/kindlingai/tessera/issues/1837)) ([2ab9a22](https://github.com/kindlingai/tessera/commit/2ab9a22d9cc969ff33c7533e9da6c08d54539638))
* **cuda-linear:** add fused prefill ReLU^2 rotated trellis MoE kernels and rule ([#1820](https://github.com/kindlingai/tessera/issues/1820)) ([ff326a9](https://github.com/kindlingai/tessera/commit/ff326a9fad5d166660c556140baf816663228e4d))
* **cuda-linear:** eliminate Blackwell register spills in mxfp8_prefill and shared_relu2 ([#1813](https://github.com/kindlingai/tessera/issues/1813)) ([5fd81d1](https://github.com/kindlingai/tessera/commit/5fd81d16f35c20bb0944c857f7f839c2ac062b9c))
* **cuda-linear:** specialize NT=16 partial-tile MMA for the ReLU^2 prefill up projection ([#1834](https://github.com/kindlingai/tessera/issues/1834)) ([28201f2](https://github.com/kindlingai/tessera/commit/28201f24e656381680008ca347b73727396c5fee))
* **cuda-rocm-attention:** zero-spill FP8 flash_sunk and register-resident Q for D=128 ([#1810](https://github.com/kindlingai/tessera/issues/1810)) ([71ea2cb](https://github.com/kindlingai/tessera/commit/71ea2cb4e0aac84e24953139490cfcccdad298e7))
* **engine:** pick banned greedy rows from device ids without a mask port ([#1822](https://github.com/kindlingai/tessera/issues/1822)) ([2a07818](https://github.com/kindlingai/tessera/commit/2a078188ab688cce22b958a48e74e4158078f774))
* **graph,rules:** shard EP post-down expert norms on axis 0 and skip unowned slots in rms_gather_mix ([#1814](https://github.com/kindlingai/tessera/issues/1814)) ([3891aca](https://github.com/kindlingai/tessera/commit/3891acaa797c520b2aa48d24a6b87ccbc082fed9))
* **metal-attention:** pick Metal decode attention and its splits by cost ([#1787](https://github.com/kindlingai/tessera/issues/1787)) ([25be432](https://github.com/kindlingai/tessera/commit/25be432eaaabf2f1e75c4c693eca08418469d9e1))
* **rules:** add fused CUDA ReLU^2 rotated trellis MoE decode kernels ([#1824](https://github.com/kindlingai/tessera/issues/1824)) ([5350bfa](https://github.com/kindlingai/tessera/commit/5350bfa035bace86a647891f610e85332992729e))
* **rules:** add vectorized CUDA resid_gate_norm prefill kernel ([#1815](https://github.com/kindlingai/tessera/issues/1815)) ([e91f85c](https://github.com/kindlingai/tessera/commit/e91f85ceff6bb70415ee7de259bcb2971856ba36))
* **rules:** fuse gather and skip unowned EP slots in decode rms_scale_mix ([#1816](https://github.com/kindlingai/tessera/issues/1816)) ([4f75aaf](https://github.com/kindlingai/tessera/commit/4f75aaf0d0a7b17691a9e72f1f5e6b2793c0a410))
* **rules:** tune ReLU^2 trellis MoE decode split-K and prefill bm128 launch policy ([#1832](https://github.com/kindlingai/tessera/issues/1832)) ([044cb58](https://github.com/kindlingai/tessera/commit/044cb58509bb939f550231506bc1a5a5102da7fa))

## [0.5.4](https://github.com/kindlingai/tessera/compare/v0.5.3...v0.5.4) (2026-12-03)


### Features

* **ir,attention:** support 3D M-RoPE in QSA block indexer ([#1798](https://github.com/kindlingai/tessera/issues/1798)) ([2e3f6c2](https://github.com/kindlingai/tessera/commit/2e3f6c2d3621ffd7966a000ce6bd28cf9d04ca46))


### Bug Fixes

* **lower:** canonicalize crossing-op schedule order across ranks ([#1799](https://github.com/kindlingai/tessera/issues/1799)) ([f131ce9](https://github.com/kindlingai/tessera/commit/f131ce9349cdf3a9e985627cd2657910fd8a5ce2))
* **recipe:** fetch the vision and audio tower sidecars of exlr8 releases ([#1795](https://github.com/kindlingai/tessera/issues/1795)) ([ff470f9](https://github.com/kindlingai/tessera/commit/ff470f9dc9d078da99f05bcb64019c0df5e8929c))


### Performance

* **cuda-linear:** add warp-cooperative direct and grouped CUDA picked_mxfp4 kernels ([#1791](https://github.com/kindlingai/tessera/issues/1791)) ([cb2df6e](https://github.com/kindlingai/tessera/commit/cb2df6efbfe6ecf5ca5d2336709245ea6b3f34c4))
* **graph:** coalesce paired MoE AllReduce sums into one collective ([#1805](https://github.com/kindlingai/tessera/issues/1805)) ([8031089](https://github.com/kindlingai/tessera/commit/8031089d1b1d56dbd09225a65a0b3348097d8a38))
* **rules:** add single-CTA CUDA resid_gate_small decode kernel ([#1802](https://github.com/kindlingai/tessera/issues/1802)) ([cd2caa7](https://github.com/kindlingai/tessera/commit/cd2caa7a8191c0dc661f66f85e0d108d53fa1845))

## [0.5.3](https://github.com/kindlingai/tessera/compare/v0.5.2...v0.5.3) (2026-12-03)


### Features

* **rocm:** add RDNA4 (gfx1200/gfx1201) platform, WMMA, FP8, and DPP support ([#1724](https://github.com/kindlingai/tessera/issues/1724)) ([610641b](https://github.com/kindlingai/tessera/commit/610641b0213307dd9dfa74531044ed35f6756e81))


### Bug Fixes

* **publish:** leave crates with git dependencies off crates.io ([#1794](https://github.com/kindlingai/tessera/issues/1794)) ([97cfc9a](https://github.com/kindlingai/tessera/commit/97cfc9ade795b48c1ec3f7fcdde882b84c2eccfb))

## [0.5.2](https://github.com/kindlingai/tessera/compare/v0.5.1...v0.5.2) (2026-12-03)


### Features

* **command:** draw results as Tern views ([#1685](https://github.com/kindlingai/tessera/issues/1685)) ([5bda462](https://github.com/kindlingai/tessera/commit/5bda462f525da11378b3dd97c1c7a55f644f9c6a))
* **command:** draw tesserax output as Tern views ([#1680](https://github.com/kindlingai/tessera/issues/1680)) ([dc34de2](https://github.com/kindlingai/tessera/commit/dc34de22c521eca330af75e47cd9e5cabced41dc))
* **command:** log one stderr line for each served request ([#1693](https://github.com/kindlingai/tessera/issues/1693)) ([55127a6](https://github.com/kindlingai/tessera/commit/55127a650b07ae80f32925181b9e2ee16c560d2e))
* **recipe:** run kindlingai/recipes recipes with --recipe kindling:&lt;model&gt; ([#1775](https://github.com/kindlingai/tessera/issues/1775)) ([520253c](https://github.com/kindlingai/tessera/commit/520253c92628dfafadb232af9ed038bd13f52e03))
* **tern:** chat view for tesserax task chat ([#1690](https://github.com/kindlingai/tessera/issues/1690)) ([04718b3](https://github.com/kindlingai/tessera/commit/04718b3ac343909a4785daf65b43b26bc7c0440c))
* **tern:** serve page with a live request feed ([#1692](https://github.com/kindlingai/tessera/issues/1692)) ([a04385f](https://github.com/kindlingai/tessera/commit/a04385f5cccd809b5b068f2a2783d6b4689b08b0))
* **tern:** status reports, chat parts, safe model markdown, warnings in the step card ([#1706](https://github.com/kindlingai/tessera/issues/1706)) ([43f767f](https://github.com/kindlingai/tessera/commit/43f767fa25369725f78573f6af8ea9c1f7d888ba))


### Bug Fixes

* **serve:** keep Inkling thinking off when tools are offered ([#1778](https://github.com/kindlingai/tessera/issues/1778)) ([368cf60](https://github.com/kindlingai/tessera/commit/368cf608d5ca5c9926e25ba607ee06929b1f8091))
* **tasks:** size vision and audio towers in their worker threads ([#1781](https://github.com/kindlingai/tessera/issues/1781)) ([dceb92d](https://github.com/kindlingai/tessera/commit/dceb92d4c66da14e18f076949e4b802ca9b2c585))


### Performance

* **attention:** optimize CUDA conv span and single-row BF16 kernels ([#1674](https://github.com/kindlingai/tessera/issues/1674)) ([b42fd81](https://github.com/kindlingai/tessera/commit/b42fd81ac508e8bb3467edd2024d2bcd0d53b1ac))
* **cuda-kernels:** add BF16-native and mixed-dtype paths to norm_gate_cuda ([#1661](https://github.com/kindlingai/tessera/issues/1661)) ([c1082a1](https://github.com/kindlingai/tessera/commit/c1082a1942409dfaf01e1b0180db8ab73d3aa948))
* **cuda-linear:** add fused shared-expert ReLU^2 K4 trellis kernels ([#1786](https://github.com/kindlingai/tessera/issues/1786)) ([7da17b7](https://github.com/kindlingai/tessera/commit/7da17b78175e93d7cb862ce5108aed19cc38e03e))
* **cuda-rocm-attention:** keep one row per slot on CUDA decode past 4096 keys ([#1719](https://github.com/kindlingai/tessera/issues/1719)) ([56d50ea](https://github.com/kindlingai/tessera/commit/56d50ea01fdc3e198b313beaa136438ce4cfe203))
* **cuda-trellis:** optimize MoE prefill fc1/down MMA, L2 reuse, and swizzle ([#1653](https://github.com/kindlingai/tessera/issues/1653)) ([f1846e7](https://github.com/kindlingai/tessera/commit/f1846e7a942fbbd66aeb67e050be0ba3c2d8e847))
* **device-linear:** use byte-selector MMA and streaming prep for MXFP8 matmul ([#1785](https://github.com/kindlingai/tessera/issues/1785)) ([7e9a421](https://github.com/kindlingai/tessera/commit/7e9a421c887cef07c18598128d0eb4a27765f3f0))
* **device-linear:** use cp.async zero-fill and L2::128B prefetch in MX8 GEMM ([#1654](https://github.com/kindlingai/tessera/issues/1654)) ([49cb4f0](https://github.com/kindlingai/tessera/commit/49cb4f03ed8b45b22c8dd76835d99a9f59e15c7f))
* **intel:** add Xe2 XMX DPAS matmul, SIMD16 GEMV, DeltaNet, Conv1d, and FlashAttention-2 ([#1623](https://github.com/kindlingai/tessera/issues/1623)) ([f24b11f](https://github.com/kindlingai/tessera/commit/f24b11f8ca2b63ba01f5a5c427c95f54f5b5e8bf))
* **lower,engine:** overlap commit lanes and queue safe commit graphs ([#1659](https://github.com/kindlingai/tessera/issues/1659)) ([8a22c48](https://github.com/kindlingai/tessera/commit/8a22c485bac5e782f6acce8c0d941336128b55a1))

## [0.5.1](https://github.com/kindlingai/tessera/compare/v0.5.0...v0.5.1) (2026-12-03)


### Features

* **bundle,serve:** add --no-host-embed to keep token embeddings on device ([#1733](https://github.com/kindlingai/tessera/issues/1733)) ([d9829b9](https://github.com/kindlingai/tessera/commit/d9829b9bf4f67a82ca67a9eb851880411274d549))
* **dflash,bundle:** rename bridge drafter to KFly and auto-discover &lt;model&gt;/drafter ([#1751](https://github.com/kindlingai/tessera/issues/1751)) ([3afd50e](https://github.com/kindlingai/tessera/commit/3afd50e9504629f5d297f8de62fdb7e741450c06))
* **nemotron-parse:** support Nemotron-3.5-Parse vision encoder and NoPE decoder ([#1689](https://github.com/kindlingai/tessera/issues/1689)) ([0e3a999](https://github.com/kindlingai/tessera/commit/0e3a9991c7596f04d33a36630977f66e4ea1a3e7))
* **qwen3-asr:** support Qwen3-ASR audio encoder and /v1/audio/transcriptions ([#1677](https://github.com/kindlingai/tessera/issues/1677)) ([6edc2e8](https://github.com/kindlingai/tessera/commit/6edc2e8d8fa027b346517c437e25ce26e57612fc))
* **speculate:** add continuous-batching BatchDfly with batched DflyDrafter forward ([#1612](https://github.com/kindlingai/tessera/issues/1612)) ([22e8d1c](https://github.com/kindlingai/tessera/commit/22e8d1c9edb0446dfc3432f3dc9a537aa95e934b))


### Bug Fixes

* **chat:** keep built-in thinking_off when the model ships a response_template ([#1773](https://github.com/kindlingai/tessera/issues/1773)) ([952cd2d](https://github.com/kindlingai/tessera/commit/952cd2d68508c80d8d11cb8394fe6628ad59633e))
* **checkpoint:** report missing shared expert codes instead of silent fallback ([#1735](https://github.com/kindlingai/tessera/issues/1735)) ([744230c](https://github.com/kindlingai/tessera/commit/744230c118c8fc735e000488ff39456333d89563))
* **cuda-attention:** use bf16 MMA in tessera_gqa_attend_f32 to avoid fp16 overflow ([#1756](https://github.com/kindlingai/tessera/issues/1756)) ([ad0019b](https://github.com/kindlingai/tessera/commit/ad0019b34e6f58dc14164c18e151d330fc51c1fd))
* **dflash:** default sliding_attention causality and keep bf16 KV for DSpark ([#1755](https://github.com/kindlingai/tessera/issues/1755)) ([7c0379b](https://github.com/kindlingai/tessera/commit/7c0379b15cdef7fb09dc6b09a2615cc74f090284))
* **dspark:** guard BF16 draft KV against [@kept](https://github.com/kept)=fp8|int4 and add TP=4 parity tests ([#1764](https://github.com/kindlingai/tessera/issues/1764)) ([1a20258](https://github.com/kindlingai/tessera/commit/1a20258862ecd717c2b5cea6ec32798d8b6b31d4))
* **serve:** skip host-tier KV split on stateful graphs ([#1742](https://github.com/kindlingai/tessera/issues/1742)) ([09e434c](https://github.com/kindlingai/tessera/commit/09e434ce66b939571cf8facfc3d8c78197529d8b))


### Performance

* **attention:** add BF16 I/O variants for cuda_flash_sunk_128_fp8 ([#1762](https://github.com/kindlingai/tessera/issues/1762)) ([256c10b](https://github.com/kindlingai/tessera/commit/256c10b189c8b3ea1868610df3958b58114a1a94))
* **comm,device-grid:** pipeline 4-rank ring collectives and balance scatter links in arx ([#1739](https://github.com/kindlingai/tessera/issues/1739)) ([cb5db7a](https://github.com/kindlingai/tessera/commit/cb5db7a1d65c37ee725ebff97c5b4f9640b7a9f8))
* **comm,device-grid:** support 4-rank ring ReduceScatter in arx ([#1730](https://github.com/kindlingai/tessera/issues/1730)) ([744d9e9](https://github.com/kindlingai/tessera/commit/744d9e9088f4dc18ef01d1977f97f4d601a6dbf9))
* **cuda-attention:** raise global GQA decode splits up to 64 ([#1757](https://github.com/kindlingai/tessera/issues/1757)) ([d8ffc4f](https://github.com/kindlingai/tessera/commit/d8ffc4f6d0db58fdbe9b158cc33d7c536d4e36f5))
* **cuda-kernels:** vectorize 256-expert route_wave top-k ([#1767](https://github.com/kindlingai/tessera/issues/1767)) ([6096140](https://github.com/kindlingai/tessera/commit/6096140e461b09c4d6ee70a6ebc471895cb9ae02))
* **cuda-linear:** add 512-elem 8el/lane MXFP8 thin-decode and ReLU^2 GEMV kernels ([#1766](https://github.com/kindlingai/tessera/issues/1766)) ([f70689a](https://github.com/kindlingai/tessera/commit/f70689a9548c8182112e49dd3a032c2f03015a3c))
* **cuda-linear:** add Blackwell MXFP8 prefill matmul rules ([#1768](https://github.com/kindlingai/tessera/issues/1768)) ([6b4b00e](https://github.com/kindlingai/tessera/commit/6b4b00e03bd79cbf0081f9ae1df6407be1a3a63c))
* **cuda-linear:** add warp-split-K narrow MXFP8 decode GEMV ([#1737](https://github.com/kindlingai/tessera/issues/1737)) ([0717b01](https://github.com/kindlingai/tessera/commit/0717b0166624aac3236ac3d7c4b2033e9c4f52b4))
* **cuda-linear:** fuse sibling m=1 MXFP8 decode projections into one GEMV ([#1759](https://github.com/kindlingai/tessera/issues/1759)) ([67290db](https://github.com/kindlingai/tessera/commit/67290db5f28e16792b3147ef271dd3451df0d66a))
* **cuda-trellis:** add non-gated ReLU^2 and k2_mul1 decode MoE path ([#1754](https://github.com/kindlingai/tessera/issues/1754)) ([683a761](https://github.com/kindlingai/tessera/commit/683a761f8e513438c2f8fad2bc4add51c601de80))
* **cuda-trellis:** auto-select split-K for decode picked_trellis ([#1734](https://github.com/kindlingai/tessera/issues/1734)) ([d9038ff](https://github.com/kindlingai/tessera/commit/d9038ff778ad6a5282f7e3272475209b2a39c845))
* **cuda-trellis:** model picked_trellis prefetch bytes in flight ([#1744](https://github.com/kindlingai/tessera/issues/1744)) ([4265444](https://github.com/kindlingai/tessera/commit/426544443b23af39a31297704fe6d4cd326ab993))
* **cuda-trellis:** stream k2_mul1 MXFP8 prefill weights from L2 ([#1769](https://github.com/kindlingai/tessera/issues/1769)) ([97f959e](https://github.com/kindlingai/tessera/commit/97f959e3812fad59fa232ad35209f9ac4624484e))
* **device-grid:** compare P2P scatter crossover in wire bytes ([#1740](https://github.com/kindlingai/tessera/issues/1740)) ([94afeac](https://github.com/kindlingai/tessera/commit/94afeace974c4a1b6a3cd8ee14b3592b4466d2f1))
* **device-linear:** cap default fast_gemv_mxfp8 inner unroll at 4 ([#1753](https://github.com/kindlingai/tessera/issues/1753)) ([2209fbe](https://github.com/kindlingai/tessera/commit/2209fbe326903df4780613b5695f648c35283a03))
* **device-linear:** choose narrow BF16 GEMV on wide-SM GPUs ([#1738](https://github.com/kindlingai/tessera/issues/1738)) ([e5fa9be](https://github.com/kindlingai/tessera/commit/e5fa9be7ef89da3a9b1498b915fa26b8b06ca40a))
* **device-linear:** MXFP8 MM occupancy, BF16 max SIMD, and r64 prefill cost ([#1736](https://github.com/kindlingai/tessera/issues/1736)) ([0930c93](https://github.com/kindlingai/tessera/commit/0930c93023cb8706379ce37305ae85d2dde2af20))
* **group-index:** store compressed group cache in FP8/BF16 for compact KV ([#1743](https://github.com/kindlingai/tessera/issues/1743)) ([2e50c10](https://github.com/kindlingai/tessera/commit/2e50c10cc20b341a68447fff4b4da7846ad19dcb))
* **hooks:** keep row_bucket(9) compact for 8-token draft verification ([#1763](https://github.com/kindlingai/tessera/issues/1763)) ([257a4aa](https://github.com/kindlingai/tessera/commit/257a4aab56ba6373a8b734f77206c084255b0b45))
* **hy4-dfly:** bound DFly2 KV cache to a sliding window ring ([#1741](https://github.com/kindlingai/tessera/issues/1741)) ([bc2a6bb](https://github.com/kindlingai/tessera/commit/bc2a6bbc49134fccf212b513140c82c8682d8131))
* **linear,trellis:** fuse relu^2 epilogue into trellis_turned and linear matmuls ([#1749](https://github.com/kindlingai/tessera/issues/1749)) ([940e754](https://github.com/kindlingai/tessera/commit/940e75403865c63c677442c35e0dcb21f9b52fdd))
* **lower:** fuse self-multiply into MapStage::Square for relu^2 chains ([#1731](https://github.com/kindlingai/tessera/issues/1731)) ([d8ed4e5](https://github.com/kindlingai/tessera/commit/d8ed4e593aa1124149ea83eb4614a3fa8fcb6a64))
* **recipes:** enable bf16 compute, mxfp8 weights, and 3M/5M/11M INT4 KV on hy4-flash recipes ([#1694](https://github.com/kindlingai/tessera/issues/1694)) ([a3bbeeb](https://github.com/kindlingai/tessera/commit/a3bbeebd988e7890d106cd37e9a40e9684524509))
* **rules:** fuse Q norm/rope and V scatter into kv_norm_scatter ([#1765](https://github.com/kindlingai/tessera/issues/1765)) ([2bb0a73](https://github.com/kindlingai/tessera/commit/2bb0a734c4130954c59a514e2860aef51155f8b9))
* **rules:** fuse rms norm and add-norm into resid_gate ([#1746](https://github.com/kindlingai/tessera/issues/1746)) ([d680153](https://github.com/kindlingai/tessera/commit/d68015337cbe40ef6a0c57f8980f050abac0e661))
* **rules:** fuse weighted rms_norm and rope into kv_norm_scatter ([#1758](https://github.com/kindlingai/tessera/issues/1758)) ([eb7f599](https://github.com/kindlingai/tessera/commit/eb7f599ac002380e87c9bdb2418742d4f01a04b6))
* **trellis:** fuse relu^2 epilogue into picked_trellis ([#1747](https://github.com/kindlingai/tessera/issues/1747)) ([d3107ae](https://github.com/kindlingai/tessera/commit/d3107ae716cb3d95d004320e5a15ebfcc047200f))

## [0.5.0](https://github.com/kindlingai/tessera/compare/v0.4.21...v0.5.0) (2026-12-03)


### Features

* **graph:** support TP MoE sharding with post-down expert norm ([#1716](https://github.com/kindlingai/tessera/issues/1716)) ([c4ec2af](https://github.com/kindlingai/tessera/commit/c4ec2afcc49f76cb7cfc28d76869d66952f52963))
* **serve:** add --default-reasoning-effort and Inkling thinking off ([#1696](https://github.com/kindlingai/tessera/issues/1696)) ([0daecc3](https://github.com/kindlingai/tessera/commit/0daecc30d4588938f07e7047ed58a9c52add89ba))


### Bug Fixes

* **device-grid:** chunk arx reduce_scatter across send buffer ([#1725](https://github.com/kindlingai/tessera/issues/1725)) ([f0f47ce](https://github.com/kindlingai/tessera/commit/f0f47ce638684d7b8c4ef825f2e0cdd20997cb10))
* **device-linear:** accumulate CUDA fast_gemv_mxfp8 in f32 ([#1714](https://github.com/kindlingai/tessera/issues/1714)) ([e54c4c4](https://github.com/kindlingai/tessera/commit/e54c4c4e04abd3683ecfdb72beae1823fcbac510))
* **serve:** accept reasoning and reasoning_content together ([#1707](https://github.com/kindlingai/tessera/issues/1707)) ([2766e8b](https://github.com/kindlingai/tessera/commit/2766e8b460960afdb9f5855e824edaca070c60c0))


### Performance

* **cuda-trellis:** specialize BOOK_MUL1 decode and grouped kernels ([#1715](https://github.com/kindlingai/tessera/issues/1715)) ([6537e74](https://github.com/kindlingai/tessera/commit/6537e74e649d898c36d2390fbb3b271e4e578d66))
* **cuda-trellis:** specialize BOOK_MUL1 picked prefill kernels ([#1727](https://github.com/kindlingai/tessera/issues/1727)) ([a121d25](https://github.com/kindlingai/tessera/commit/a121d2541035a61d12b64d6c1a89629bb88096cc))
* **device-linear:** fix fast_gemv_mxfp8 shared op cost ([#1717](https://github.com/kindlingai/tessera/issues/1717)) ([e7ad2f6](https://github.com/kindlingai/tessera/commit/e7ad2f6ac284a67532abbce27ad71af5d282fbbc))
* **ergo:** stream untied token embeddings from host PleStore ([#1728](https://github.com/kindlingai/tessera/issues/1728)) ([5bc366c](https://github.com/kindlingai/tessera/commit/5bc366c8991cb2fc83c29ed866f6a706b709cce3))
* **metal-kernels:** add fused norm-rope Metal kernel ([#1672](https://github.com/kindlingai/tessera/issues/1672)) ([9e7b48f](https://github.com/kindlingai/tessera/commit/9e7b48febaceb654209566335f744447a8b0f534))
* **rocm-linear:** decode small-M trellis weights directly via warp shuffle ([#1713](https://github.com/kindlingai/tessera/issues/1713)) ([1e6e34b](https://github.com/kindlingai/tessera/commit/1e6e34bc092fbf1aaa00b665a095e25b6ffbc3c7))
* **rocm-linear:** fuse split-K reduction into small-M trellis MMA ([#1700](https://github.com/kindlingai/tessera/issues/1700)) ([8565f90](https://github.com/kindlingai/tessera/commit/8565f90be4c19323bc710010883ab2c4ed1b2d0e))
* **rules:** fuse Ergo residual gate into one vectorized kernel ([#1723](https://github.com/kindlingai/tessera/issues/1723)) ([89041d7](https://github.com/kindlingai/tessera/commit/89041d7c0d51095fb257563a801df478fbd923cc))
* **rules:** fuse post-down RMS norm, gather multiply, and mix ([#1729](https://github.com/kindlingai/tessera/issues/1729)) ([407904d](https://github.com/kindlingai/tessera/commit/407904d1f33de3df36ae2e05c59fe4eff5a38606))


### Miscellaneous

* release 0.5.0 ([e30a381](https://github.com/kindlingai/tessera/commit/e30a3815ac3a93149a9fe6d1612443283755d8f7))

## [0.4.21](https://github.com/kindlingai/tessera/compare/v0.4.20...v0.4.21) (2026-12-02)


### Features

* **checkpoint:** support qwen3_asr and nemotron_parse exlr8-v2 layouts ([#1655](https://github.com/kindlingai/tessera/issues/1655)) ([2f09d5e](https://github.com/kindlingai/tessera/commit/2f09d5e105117f69c4d1ae246765eb369f74d99a))
* **cuda-kernels:** add fused 4-stream mHC Sinkhorn and mix rules ([#1640](https://github.com/kindlingai/tessera/issues/1640)) ([d2c0496](https://github.com/kindlingai/tessera/commit/d2c04966e4d9deaf4cf64e4d4e303aafaf0115d0))
* **device-linear:** expose stacked_fused knobs and target-aware stacked lookups ([#1505](https://github.com/kindlingai/tessera/issues/1505)) ([b87811a](https://github.com/kindlingai/tessera/commit/b87811af913b1b56c32c5b42c52026d340fba101))
* **ergo:** add EXLR8 2-projection non-gated expert support ([#1660](https://github.com/kindlingai/tessera/issues/1660)) ([54903b1](https://github.com/kindlingai/tessera/commit/54903b1c0eacf36f5fc73eba87c001edfde4eef7))
* **graph:** allow zero-preserving norms on routed rows and post-norm sharding ([#1597](https://github.com/kindlingai/tessera/issues/1597)) ([d934645](https://github.com/kindlingai/tessera/commit/d93464511ba4f264c6a5927af07abf77c6692f6d))
* **intel:** add OpenCL P2P collectives over Level Zero IPC ([#1624](https://github.com/kindlingai/tessera/issues/1624)) ([d81bdb1](https://github.com/kindlingai/tessera/commit/d81bdb1a0d9c820891aff44b3799af2689c30cde))
* **kernels:** tune fused gate row threshold and tile profile ([#1497](https://github.com/kindlingai/tessera/issues/1497)) ([e5a9eb6](https://github.com/kindlingai/tessera/commit/e5a9eb64916f8f7263bfaf1cf873a5ee95f1aa21))
* **kv:** scope disk KV prefix keys by active recipe fingerprint ([#1591](https://github.com/kindlingai/tessera/issues/1591)) ([2f7eedd](https://github.com/kindlingai/tessera/commit/2f7eedd4d0eca973d226d75ac53021161871fa83))
* **metal-attention:** support FP8 and paged KV in flash_sunk_metal and sunk_dec_metal ([#1537](https://github.com/kindlingai/tessera/issues/1537)) ([d59bdd6](https://github.com/kindlingai/tessera/commit/d59bdd64e3ea6acf472860212d8d0bdc68befa49))
* **models,bundle:** add ERNIE 5.5 Flash (ernie5_5_moe) bring-up ([#1616](https://github.com/kindlingai/tessera/issues/1616)) ([3beb96a](https://github.com/kindlingai/tessera/commit/3beb96a6cc91c7afa72e7196df0e7efa780242f2))
* **models:** add Amazon Ergo support ([#1619](https://github.com/kindlingai/tessera/issues/1619)) ([3392a54](https://github.com/kindlingai/tessera/commit/3392a5499c2c6dd26574c61ce59ab34f40eedadc))
* **speculate:** add DSpark Markov and confidence head support for Ergo-dspark ([#1628](https://github.com/kindlingai/tessera/issues/1628)) ([2e25fea](https://github.com/kindlingai/tessera/commit/2e25feacb2a1af09a9ddc57988e627977c89adc3))
* **tune:** relower single-rank recipes in place without reloading weights ([#1590](https://github.com/kindlingai/tessera/issues/1590)) ([5a7fb95](https://github.com/kindlingai/tessera/commit/5a7fb9552c16bc1cdbc7945e270287045c4f3216))


### Bug Fixes

* **attention:** fix gi_norm_rope_group recursion and skip norm when eps &lt; 0 ([#1639](https://github.com/kindlingai/tessera/issues/1639)) ([5908d31](https://github.com/kindlingai/tessera/commit/5908d311edd2877293244badd3b611f689531de0))
* **attention:** yield single-row F32 silu(conv) from conv_rows_cuda to conv_silu_rms_cuda ([#1605](https://github.com/kindlingai/tessera/issues/1605)) ([86cd5e1](https://github.com/kindlingai/tessera/commit/86cd5e18667cbef4c871021d7c335e0e9fa38f12))
* **bundle:** give --head-dtype precedence over --weight-dtype ([#1603](https://github.com/kindlingai/tessera/issues/1603)) ([b253998](https://github.com/kindlingai/tessera/commit/b25399865ed76b621d732277c060180cdfbb0a2b))
* **ci:** resolve open fork PRs by head owner and branch in ci-gate ([#1697](https://github.com/kindlingai/tessera/issues/1697)) ([62be7a0](https://github.com/kindlingai/tessera/commit/62be7a049e8e36fcbf67e1f434a1bacf4ff06cd7))
* **ci:** restore native success job while keeping ci-gate for forks and PR checks ([#1702](https://github.com/kindlingai/tessera/issues/1702)) ([7b3a85b](https://github.com/kindlingai/tessera/commit/7b3a85b29109d951e8d1794d2685316bfc0ed226))
* **command:** keep the progress line on one row ([#1666](https://github.com/kindlingai/tessera/issues/1666)) ([d307614](https://github.com/kindlingai/tessera/commit/d307614fe839807e0f605d4d727608b8210cffa5))
* **comm:** restore isolated CPU affinity when arx proxy drops ([#1557](https://github.com/kindlingai/tessera/issues/1557)) ([9709b0c](https://github.com/kindlingai/tessera/commit/9709b0cafc065558d4c6b41adbda7b495628aedc))
* **cuda-attention:** generalize GroupIndex tensor-core scorer to heads % 16 == 0 ([#1686](https://github.com/kindlingai/tessera/issues/1686)) ([c6c00d0](https://github.com/kindlingai/tessera/commit/c6c00d0fa8c32ba26298dc625a3b754e64d9415f))
* **exlr8:** keep plain .scale tensors in dense shards ([#1708](https://github.com/kindlingai/tessera/issues/1708)) ([2e23ae1](https://github.com/kindlingai/tessera/commit/2e23ae1189e03fb5712fa773ae8ff6cc978a3474))
* **lower:** keep f32 form on integer-cast round-trip chains ([#1637](https://github.com/kindlingai/tessera/issues/1637)) ([0f74737](https://github.com/kindlingai/tessera/commit/0f74737bbe8bceb99573f12f87a4eb44b0c5e9ef))
* **serve:** mount --tune routes when serving with --mtp ([#1513](https://github.com/kindlingai/tessera/issues/1513)) ([189dede](https://github.com/kindlingai/tessera/commit/189dede98857c3377a5e1b5f9e5d02b1f943528f))
* **serve:** preserve recipe.pins.mixed across /tune/apply ([#1634](https://github.com/kindlingai/tessera/issues/1634)) ([071bef6](https://github.com/kindlingai/tessera/commit/071bef6ff41d8a727cc111479d0bc3597d189463))
* **serve:** support hy4 template, effort normalization, and logprobs ([#1613](https://github.com/kindlingai/tessera/issues/1613)) ([c16b093](https://github.com/kindlingai/tessera/commit/c16b09310e135cae92181e5e9c62c1e9eb311518))
* **shard:** handle zero-centered norms and rotated input scales ([#1633](https://github.com/kindlingai/tessera/issues/1633)) ([6cdc1b2](https://github.com/kindlingai/tessera/commit/6cdc1b2f52ea9ec031dab753aa60f0d7641dc560))
* **speculate,hooks,tasks:** emit speculative Event::Logprob and allow unguided logprobs ([#1684](https://github.com/kindlingai/tessera/issues/1684)) ([94e0c67](https://github.com/kindlingai/tessera/commit/94e0c672eb3e919f54cd42b947ea451a613773ce))


### Performance

* **attention:** fuse split Q RoPE directly in MLA kernels (skip join) ([#1607](https://github.com/kindlingai/tessera/issues/1607)) ([f79014a](https://github.com/kindlingai/tessera/commit/f79014aa3655a025efd4bc037364ab6110037ca7))
* **checkpoint,linear:** add fp8_g128 block form and CUDA/ROCm decode kernels ([#1698](https://github.com/kindlingai/tessera/issues/1698)) ([34d2a44](https://github.com/kindlingai/tessera/commit/34d2a44e9eb1ba887af7d0df0e551e748adcbb24))
* **checkpoint:** honor configured reads mode and evict buffered page cache ([#1615](https://github.com/kindlingai/tessera/issues/1615)) ([88e4475](https://github.com/kindlingai/tessera/commit/88e4475d8dd821123f33ebe7d8f57131dc221c56))
* **cuda-attention:** add exact-FP32 GQA-256 listed attention kernel ([#1635](https://github.com/kindlingai/tessera/issues/1635)) ([d92e8c6](https://github.com/kindlingai/tessera/commit/d92e8c6ae0d09750b5af1219d5fe186eb76adc5a))
* **cuda-attention:** add register-tiled fast_delta_rows rule for vector-decay KDA ([#1687](https://github.com/kindlingai/tessera/issues/1687)) ([4954dec](https://github.com/kindlingai/tessera/commit/4954dec3321bb900c0f2c893ba6b584df5cd98e4))
* **cuda-attention:** optimize FP8 GQA-256 with cp.async K, XOR-swizzled SMEM, and BF16 QK/PV MMA ([#1662](https://github.com/kindlingai/tessera/issues/1662)) ([381aea5](https://github.com/kindlingai/tessera/commit/381aea5a02a6909973ce323594bf0ef644b41e19))
* **cuda-attention:** pack multi-row GQA-128 tiles with native BF16 cp.async ([#1602](https://github.com/kindlingai/tessera/issues/1602)) ([058835e](https://github.com/kindlingai/tessera/commit/058835e2e07afb486e7be6c39d02398cb7fd088d))
* **cuda-attn:** add CUDA QSA block-key, score, and top-k kernels ([#1559](https://github.com/kindlingai/tessera/issues/1559)) ([2022f24](https://github.com/kindlingai/tessera/commit/2022f244d29fb8e9805233185aa0220c2fa36a35))
* **cuda-kernels:** add multi-row narrow BF16 matmul rule ([#1599](https://github.com/kindlingai/tessera/issues/1599)) ([c7c6d25](https://github.com/kindlingai/tessera/commit/c7c6d25e4a6dbb62da3dfb06cdc266e49c506f60))
* **cuda-kernels:** add zero-spill CUDA Gated DeltaNet decode and WY prefill ([#1523](https://github.com/kindlingai/tessera/issues/1523)) ([9d5996b](https://github.com/kindlingai/tessera/commit/9d5996b7b8be37c5cc12a6f28a13560ad998eb66))
* **cuda-kernels:** extend cuda_hc_up_mix to decode rows 1..31 ([#1645](https://github.com/kindlingai/tessera/issues/1645)) ([e86b2c9](https://github.com/kindlingai/tessera/commit/e86b2c979ab78c2a249e6dca8cb7cc1082744e83))
* **cuda-kernels:** fuse GDN norm*gate and single-row SharedMlp SwiGLU/down ([#1587](https://github.com/kindlingai/tessera/issues/1587)) ([5695c09](https://github.com/kindlingai/tessera/commit/5695c09dc67433b1d3c01134f3a6f1eef07d815e))
* **cuda-kernels:** fuse HyperConn post-update and grouped RMSNorm ([#1569](https://github.com/kindlingai/tessera/issues/1569)) ([977b151](https://github.com/kindlingai/tessera/commit/977b151fb15916b7e990dae1ac4b80f878502712))
* **cuda-linear,bundle:** add MXFP8 K%32 hc_up_mix and linear rules ([#1648](https://github.com/kindlingai/tessera/issues/1648)) ([a64d7e3](https://github.com/kindlingai/tessera/commit/a64d7e377e38f7fc7d374905291caf8cecc0b51c))
* **cuda-rocm-attention:** add dense causal D=256 FlashAttention for QSA ctx &lt;= picks ([#1643](https://github.com/kindlingai/tessera/issues/1643)) ([023cd22](https://github.com/kindlingai/tessera/commit/023cd22f94ffeb11ba336ed8caff309f1360e10e))
* **cuda-rocm-attention:** fuse single-row CUDA causal conv with SiLU and per-head RMS ([#1582](https://github.com/kindlingai/tessera/issues/1582)) ([1afb263](https://github.com/kindlingai/tessera/commit/1afb263da2b36ff588a4997e77111bff737fd65f))
* **cuda-trellis:** add fused decode rotated trellis MoE rule ([#1631](https://github.com/kindlingai/tessera/issues/1631)) ([e09c3ce](https://github.com/kindlingai/tessera/commit/e09c3ce53c478bac0de90623a604e21d96cc5add))
* **cuda-trellis:** direct-store MX8 prep and ld_nc_v4 prefill K-loop ([#1606](https://github.com/kindlingai/tessera/issues/1606)) ([d1c4ee1](https://github.com/kindlingai/tessera/commit/d1c4ee199dc05161dff5d6a48fd8b823d944dd9f))
* **cuda-trellis:** split-K fc1, hoisted SwiGLU prep, and double-buffered dec_down ([#1679](https://github.com/kindlingai/tessera/issues/1679)) ([f75b452](https://github.com/kindlingai/tessera/commit/f75b452f2f9bcd1bbf25142941cfd7273ae2e014))
* **cuda-trellis:** support BF16 Mix output/weights and optimize prefill tiles ([#1574](https://github.com/kindlingai/tessera/issues/1574)) ([62e9dbe](https://github.com/kindlingai/tessera/commit/62e9dbe94053c64b71e3794bee82e833ba0a7bc5))
* **cuda:** add BF16 I/O and SiLU fusion to conv_span_cuda and wide gather ([#1585](https://github.com/kindlingai/tessera/issues/1585)) ([87a6167](https://github.com/kindlingai/tessera/commit/87a6167f59427987fe2429c4e092ac1f5ff78608))
* **cuda:** add tensor-core listed GQA-256 attention kernel ([#1558](https://github.com/kindlingai/tessera/issues/1558)) ([205090e](https://github.com/kindlingai/tessera/commit/205090e6ff876a4c7e9a1ebbae9e07f12d8cd481))
* **cuda:** enable Turing sm_75 fp16_tile for trellis, int4, and packed attention ([#1669](https://github.com/kindlingai/tessera/issues/1669)) ([930a893](https://github.com/kindlingai/tessera/commit/930a89339ee19559f9c60a78fe0db5044d79ef65))
* **cuda:** optimize 128x128 BF16 matmul swizzle, K-loop, and BF16 store ([#1620](https://github.com/kindlingai/tessera/issues/1620)) ([b6361b4](https://github.com/kindlingai/tessera/commit/b6361b4ab220ec93dc24a674bf8fd5863c6dc806))
* **cuda:** pipeline 32-key FP8 listed GQA-256 attention ([#1642](https://github.com/kindlingai/tessera/issues/1642)) ([bc2137b](https://github.com/kindlingai/tessera/commit/bc2137bf2587204faeae91020ee70b215cc813c9))
* **cuda:** Q-tiled Tensor-Core GroupIndex and parallel GroupPool ([#1551](https://github.com/kindlingai/tessera/issues/1551)) ([7ae76cd](https://github.com/kindlingai/tessera/commit/7ae76cde0acf693b07f2d178fccc4b3db5f04c2d))
* **device-linear:** fuse BF16 row-scaled residual add into matmul epilogue ([#1652](https://github.com/kindlingai/tessera/issues/1652)) ([f84f561](https://github.com/kindlingai/tessera/commit/f84f56151145c4b6a10d86b6d4e171e3e7fea876))
* **device-linear:** vectorize 1D-flat MXFP8 activation prep kernel ([#1644](https://github.com/kindlingai/tessera/issues/1644)) ([266c590](https://github.com/kindlingai/tessera/commit/266c5903885b737a32c0180123b82ef515e6b31e))
* **engine:** reuse persistent worker pool for concurrent ple table reads ([#1610](https://github.com/kindlingai/tessera/issues/1610)) ([f258e80](https://github.com/kindlingai/tessera/commit/f258e80bd781156b51e3ec9608c0d8cc114ed200))
* **engine:** warm deep context buckets during startup ([#1611](https://github.com/kindlingai/tessera/issues/1611)) ([6cce035](https://github.com/kindlingai/tessera/commit/6cce035586c21f98dac9a2a2c5280cb0fd75b6b9))
* **graph:** allow Op::Mix over Owned rows when collapsing non-owned axis ([#1560](https://github.com/kindlingai/tessera/issues/1560)) ([e99fa70](https://github.com/kindlingai/tessera/commit/e99fa7028a73978ceb48bbddb8b06bf1761bd894))
* **grid:** fuse plain add_norm into arx all_reduce ([#1609](https://github.com/kindlingai/tessera/issues/1609)) ([ffe2132](https://github.com/kindlingai/tessera/commit/ffe2132374f3b21862a1ea574bd8a299a547ebd6))
* **hooks:** add host-backed landmark checkpoints and non-destructive fork ([#1683](https://github.com/kindlingai/tessera/issues/1683)) ([fa119f6](https://github.com/kindlingai/tessera/commit/fa119f69f0b6c2dc08032cc63e98ef42b2cc6bf8))
* **hooks:** support multi-depth stateful prefix snapshots ([#1596](https://github.com/kindlingai/tessera/issues/1596)) ([bed9b6f](https://github.com/kindlingai/tessera/commit/bed9b6f450c45d165a0cba426a15e250d7868b6b))
* **intel:** add Level Zero timestamps, graph replay, IPC, and OpenCL codegen fixes ([#1622](https://github.com/kindlingai/tessera/issues/1622)) ([2325f07](https://github.com/kindlingai/tessera/commit/2325f07124173743d8343aed66e337063b007df6))
* **kernels:** fuse hyper-connection pre-mix and post-inject ([#1562](https://github.com/kindlingai/tessera/issues/1562)) ([b3536bd](https://github.com/kindlingai/tessera/commit/b3536bdd9ebcc880849658d4fde9bf909457ac6e))
* **linear:** fuse trailing rms norm into f32 narrow gemv and mm ([#1608](https://github.com/kindlingai/tessera/issues/1608)) ([c06e5c1](https://github.com/kindlingai/tessera/commit/c06e5c1b722df3bb908ca1858b2a4f656c21a0ee))
* **linear:** use 64x64 tiled prefill for wide rows on apple9 ([#1588](https://github.com/kindlingai/tessera/issues/1588)) ([ad4c310](https://github.com/kindlingai/tessera/commit/ad4c3101960ef9ed007fd325daf067d0d9d2035c))
* **metal-linear:** coalesced Q4_0 decode and 64-col M=3..8 FP32 MMA for block_metal ([#1540](https://github.com/kindlingai/tessera/issues/1540)) ([c168fa1](https://github.com/kindlingai/tessera/commit/c168fa10faa10df02a9fa07727b636e8a8d0f592))
* **route:** add 4-warp parallel single-row top-k for width &lt;= 512 ([#1561](https://github.com/kindlingai/tessera/issues/1561)) ([838a804](https://github.com/kindlingai/tessera/commit/838a8043ed6b8c609f12ac63c29e744fd3392a7a))
* **shard:** shard post-norm residual blocks and merge linear AllReduce branches ([#1554](https://github.com/kindlingai/tessera/issues/1554)) ([f8dde50](https://github.com/kindlingai/tessera/commit/f8dde5035a3ab225eb259d9bc1ab00b9d6e95216))

## [0.4.20](https://github.com/kindlingai/tessera/compare/v0.4.19...v0.4.20) (2026-12-02)


### Features

* **bundle:** support DF2P packed DFlash drafters and auto-discovery ([#1255](https://github.com/kindlingai/tessera/issues/1255)) ([7a48a13](https://github.com/kindlingai/tessera/commit/7a48a1394300e5b4623658f5dbb48eda62994b81))
* **glm53-moe:** expose decode/prefill/router knobs and fix FINISH_BOUNDS ([#1518](https://github.com/kindlingai/tessera/issues/1518)) ([6754033](https://github.com/kindlingai/tessera/commit/6754033cf83e574a204bc19e35947082f815c016))
* **shard:** support ragged tensor-parallel splits for non-divisible rank counts ([#1573](https://github.com/kindlingai/tessera/issues/1573)) ([f6dbaf3](https://github.com/kindlingai/tessera/commit/f6dbaf38c7a5c64650735717b4a88f3b93c1e34d))
* **tune:** all-rank prepare/commit/rollback for TP /tune/apply ([#1490](https://github.com/kindlingai/tessera/issues/1490)) ([2f44b60](https://github.com/kindlingai/tessera/commit/2f44b60cfdbb063729c615239b9951feccd5cf1c))


### Bug Fixes

* **recipe:** fetch ple and drafter files for exlr8 hub snapshots ([#1583](https://github.com/kindlingai/tessera/issues/1583)) ([a7ac879](https://github.com/kindlingai/tessera/commit/a7ac879945d730721add5d23f812d797e5df6143))
* **speculate:** consume device taps before headless MTP unembed replans target ([#1577](https://github.com/kindlingai/tessera/issues/1577)) ([70479a5](https://github.com/kindlingai/tessera/commit/70479a57f8f7bf594ede9f4d6fccc77b6cceae80))


### Performance

* **bundle:** forward mixed_widths through Inkling2Offer ([#1536](https://github.com/kindlingai/tessera/issues/1536)) ([dffc23c](https://github.com/kindlingai/tessera/commit/dffc23cecd9e69b53fcb2d75a48015cf3eb3dd41))
* **cuda-rocm-attention:** optimize cuda_flash_sunk_256_fp8 with BK=64, Q-in-regs, and BF16 I/O ([#1451](https://github.com/kindlingai/tessera/issues/1451)) ([7cf76a5](https://github.com/kindlingai/tessera/commit/7cf76a5781eb4fe4f673d8718d8b3b80722ea41a))
* **cuda-rocm-trellis:** add split_k, evict, and pf_min_blocks knobs to picked_trellis ([#1549](https://github.com/kindlingai/tessera/issues/1549)) ([7120f29](https://github.com/kindlingai/tessera/commit/7120f29e5dafe047d732d45ff3a57abd358f4125))
* **device-linear:** support k % 256 in fast_gemv_int4_g32 and Repack::int4_g32 ([#1575](https://github.com/kindlingai/tessera/issues/1575)) ([2036de1](https://github.com/kindlingai/tessera/commit/2036de11c6b05255d3b5555e1a001a2874372517))
* **engine:** reuse persistent PLE reader pool and advise random I/O ([#1578](https://github.com/kindlingai/tessera/issues/1578)) ([2d163a7](https://github.com/kindlingai/tessera/commit/2d163a7cdf51a6087a809bb0e6e8190b856aae18))
* **rocm:** eliminate flash_sunk_rocm VGPR spills and fuse K/V staging ([#1218](https://github.com/kindlingai/tessera/issues/1218)) ([65be0b7](https://github.com/kindlingai/tessera/commit/65be0b72057271f5105275f84159e46c01248df6))

## [0.4.19](https://github.com/kindlingai/tessera/compare/v0.4.18...v0.4.19) (2026-12-01)


### Features

* **attention:** complete MLA, GQA, and indexer tunable knobs ([#1480](https://github.com/kindlingai/tessera/issues/1480)) ([0f8362b](https://github.com/kindlingai/tessera/commit/0f8362b1826185015dec8ae2181a7b71a2f207fc))
* **attention:** run int4 MLA kept KV scatter on 64-lane devices ([#1543](https://github.com/kindlingai/tessera/issues/1543)) ([bcb94a6](https://github.com/kindlingai/tessera/commit/bcb94a605d244c6ec98f506d196c3ff6098d458d))
* **attention:** tune scatter vectors and attention dispatch caps ([#1499](https://github.com/kindlingai/tessera/issues/1499)) ([7e5ceba](https://github.com/kindlingai/tessera/commit/7e5ceba31e9b8d037243b1a2eaefb1ca3d263cf7))
* **bundle,checkpoint:** add Kimi-K3.1-Pro loader and EXLR8 half-width/shared-FFN support ([#1526](https://github.com/kindlingai/tessera/issues/1526)) ([6f8150e](https://github.com/kindlingai/tessera/commit/6f8150e45ee74abf53d3cfbda41feb4d8c6af92a))
* **bundle:** support melded DFlash2 drafter, embed_norm, and q4_0 head repack ([#1538](https://github.com/kindlingai/tessera/issues/1538)) ([9d38b60](https://github.com/kindlingai/tessera/commit/9d38b6001b384ec2875f9c1a2380a1be2d4bc4c1))
* **checkpoint:** read GGUF Q4_0 and Q8_0 blocks split into code and scale tensors ([#1100](https://github.com/kindlingai/tessera/issues/1100)) ([db82879](https://github.com/kindlingai/tessera/commit/db82879bd46aa497730baf7d4b14325ea78c5845))
* **checkpoint:** support exlr8-v4-manifest safetensors tensor overlays ([#1470](https://github.com/kindlingai/tessera/issues/1470)) ([e65e9f7](https://github.com/kindlingai/tessera/commit/e65e9f77bb6ca1b44a0d7763450f0174e8ecfc01))
* **codegen:** 64-lane HIP tile layout for generated kernels ([#1524](https://github.com/kindlingai/tessera/issues/1524)) ([81b03e2](https://github.com/kindlingai/tessera/commit/81b03e27a86a525a9f16030e5821a9f667374464))
* **codegen:** build generated kernels for the device's lane count ([#1466](https://github.com/kindlingai/tessera/issues/1466)) ([7ebd198](https://github.com/kindlingai/tessera/commit/7ebd198ce614b0445e788145195dcf7a7b6f958d))
* **cuda-rocm-trellis:** add half-width K2 and pmul1x-f16 CUDA kernels ([#1465](https://github.com/kindlingai/tessera/issues/1465)) ([3afd612](https://github.com/kindlingai/tessera/commit/3afd612edb9a5caf77ad55071ed1ce3382fdc027))
* **device-linear:** expose grouped MoE expert-density, BM, and occupancy knobs ([#1478](https://github.com/kindlingai/tessera/issues/1478)) ([2c683c5](https://github.com/kindlingai/tessera/commit/2c683c504ad52ab85dc8b286d8dfd32e1bdcc061))
* **device:** add pmul1x-f16 and half-width K2 trellis decode primitives ([#1450](https://github.com/kindlingai/tessera/issues/1450)) ([fa75fe7](https://github.com/kindlingai/tessera/commit/fa75fe7bb65c604670908da58b0cc909a8f6d71a))
* **gpukit:** support Kindling OS dispramd in attic carveout borrow ([#1516](https://github.com/kindlingai/tessera/issues/1516)) ([6f1e28c](https://github.com/kindlingai/tessera/commit/6f1e28c377e239afdd6a3ac7185c448c44e8574a))
* **kernels:** expose gate_down tile, split-K, and occupancy knobs ([#1545](https://github.com/kindlingai/tessera/issues/1545)) ([a4e057c](https://github.com/kindlingai/tessera/commit/a4e057c4dc397f680b149e135a8ab02e9d4b550d))
* **kernels:** expose gather scheduling knobs ([#1506](https://github.com/kindlingai/tessera/issues/1506)) ([9b311fd](https://github.com/kindlingai/tessera/commit/9b311fd123fded55a5fcab738d6b452f020895ba))
* **kernels:** expose view scheduling knobs ([#1507](https://github.com/kindlingai/tessera/issues/1507)) ([51a3481](https://github.com/kindlingai/tessera/commit/51a3481b1f865c0c33d5d0e82529797bd6e66796))
* **kernels:** tune lane clip width threshold ([#1498](https://github.com/kindlingai/tessera/issues/1498)) ([bf9a61c](https://github.com/kindlingai/tessera/commit/bf9a61c9009b5dcf20d89651a0290cfe86814c35))
* **linear:** split rows in lanes and thin so matmul lowers at 64 lanes ([#1473](https://github.com/kindlingai/tessera/issues/1473)) ([5a8e912](https://github.com/kindlingai/tessera/commit/5a8e9123ad371dba2371ad363d090c15666e21ad))
* **lower,serve:** add plain knob defaults, single-source reads, and explain tracing ([#1544](https://github.com/kindlingai/tessera/issues/1544)) ([347da5a](https://github.com/kindlingai/tessera/commit/347da5a02b2572cc2cd1b62e9f1d31984a58c479))
* **lower:** add declarative knob_table! macro and typed kernel_base! Tune getters ([#1550](https://github.com/kindlingai/tessera/issues/1550)) ([d015999](https://github.com/kindlingai/tessera/commit/d0159995bc5af1f082e09ad33684f6227ee5f803))
* **metal-linear:** register tunable knobs for lanes_metal ([#1483](https://github.com/kindlingai/tessera/issues/1483)) ([dfcdcc2](https://github.com/kindlingai/tessera/commit/dfcdcc202f2caf461ce9e4534e640a83835d60f1))
* **mla:** add host-backed embeddings and headless MLA MTP ([#1446](https://github.com/kindlingai/tessera/issues/1446)) ([4aa8cf8](https://github.com/kindlingai/tessera/commit/4aa8cf8f2cec8590ee3cc627ebf130a4fe1ce5ec))
* **models:** add Kimi-K3.1-Pro model recipe and parity suite ([#1475](https://github.com/kindlingai/tessera/issues/1475)) ([f40981a](https://github.com/kindlingai/tessera/commit/f40981a6f71f9887c91a54c8a13c142f7d921e88))
* **serve:** add --tune HTTP routes to explain, apply and measure recipes ([#1457](https://github.com/kindlingai/tessera/issues/1457)) ([3019367](https://github.com/kindlingai/tessera/commit/301936709554f289d3e888e900fbabfcde1e2492))
* **tune:** speculative batch knobs ([#1494](https://github.com/kindlingai/tessera/issues/1494)) ([1bdf2de](https://github.com/kindlingai/tessera/commit/1bdf2de078963dd35782069acaf78fadf38683a3))


### Bug Fixes

* **attention,engine,speculate:** enable Hy4 DFly2 speculation with GroupIndex peek/commit and sliding rings ([#1514](https://github.com/kindlingai/tessera/issues/1514)) ([2238ea5](https://github.com/kindlingai/tessera/commit/2238ea52679b5efab4f4c314c839e2ab1e8a3e50))
* **cuda-attention:** make GroupIndex top-k candidate order deterministic across TP ranks ([#1517](https://github.com/kindlingai/tessera/issues/1517)) ([0542597](https://github.com/kindlingai/tessera/commit/05425973d6386d8afc406307fb392ab1b57dd580))
* **gpukit:** stop the ROCm open when a device probe fails ([#1458](https://github.com/kindlingai/tessera/issues/1458)) ([ccf36ed](https://github.com/kindlingai/tessera/commit/ccf36ed9fad431dcec77b05750bd8803d36b0294))
* **hooks:** treat dense top_k == experts as non-MoE in StepCost ([#1521](https://github.com/kindlingai/tessera/issues/1521)) ([8aa7f65](https://github.com/kindlingai/tessera/commit/8aa7f65254004d34aa20e3fa720eef9452d90e02))
* **lower:** return error for non-2D rotated weights ([#1533](https://github.com/kindlingai/tessera/issues/1533)) ([934d625](https://github.com/kindlingai/tessera/commit/934d6257351b9dbdeacd45ef989ac3a4f0d131b8))
* **metal:** store plain MTLB slices and verify disk cache loadability ([#1546](https://github.com/kindlingai/tessera/issues/1546)) ([62e827b](https://github.com/kindlingai/tessera/commit/62e827bbf265d5cac9af05b060d9d64edece2672))


### Performance

* **attention:** expose tunable knobs for CUDA ragged conv kernels ([#1484](https://github.com/kindlingai/tessera/issues/1484)) ([2f95458](https://github.com/kindlingai/tessera/commit/2f9545893782c962ae79cfd432071e6a4fc76d6d))
* **cuda-kernels:** add register-resident 512-wide MoE route_wave512 kernel and BF16 I/O ([#1471](https://github.com/kindlingai/tessera/issues/1471)) ([f9caed0](https://github.com/kindlingai/tessera/commit/f9caed08b05856e553a6446ad93f982d3d925bdf))
* **cuda-kernels:** fuse dual-RMS concat and MXFP8 Gate::down ([#1463](https://github.com/kindlingai/tessera/issues/1463)) ([5c371b7](https://github.com/kindlingai/tessera/commit/5c371b72bb6389238d067a300e7a0a897bf0c667))
* **cuda:** trellis decode speedups for RTX 3090 ([#1528](https://github.com/kindlingai/tessera/issues/1528)) ([792229c](https://github.com/kindlingai/tessera/commit/792229cd4a9b65a82c482bef8b9628f291866e3b))
* **device-linear:** add k%256 r64_mx8 path, wide sm_120 split-K, and single-use multi fusion ([#1468](https://github.com/kindlingai/tessera/issues/1468)) ([b968ac3](https://github.com/kindlingai/tessera/commit/b968ac3e8f1103092a85a82b88304a453e04e970))
* **device-linear:** expose tunable decode knobs for fast_gemv_mxfp8 and fast_gemv_int4_g32 ([#1496](https://github.com/kindlingai/tessera/issues/1496)) ([2d82188](https://github.com/kindlingai/tessera/commit/2d821888e906d3a7e8f8c9ea6a0d528d0c5fb7c9))
* **engine:** parallelize PleStore 64-thread gather and async next-chunk prefetch ([#1467](https://github.com/kindlingai/tessera/issues/1467)) ([3d0e788](https://github.com/kindlingai/tessera/commit/3d0e78831d9561f18172678c67d09f7551734f90))
* **glm53-moe:** reuse-aware cp.async weights and 4-CTA fc2_pf ([#1452](https://github.com/kindlingai/tessera/issues/1452)) ([857118d](https://github.com/kindlingai/tessera/commit/857118dd47e8c28c8cdcc1dfec55166b58632218))
* **linear:** batch loads and group columns in lanes_split ([#1541](https://github.com/kindlingai/tessera/issues/1541)) ([46d669f](https://github.com/kindlingai/tessera/commit/46d669f268758ae1d4604c6d62b3fd767b8b8912))
* **lower,checkpoint,bundle:** size TrellisMix weight slots from exact manifest bytes ([#1515](https://github.com/kindlingai/tessera/issues/1515)) ([e66db83](https://github.com/kindlingai/tessera/commit/e66db839189597658097997a3e0965abc335d91e))
* **metal-attention:** register attn_metal and mla_metal split knobs ([#1503](https://github.com/kindlingai/tessera/issues/1503)) ([cb0d676](https://github.com/kindlingai/tessera/commit/cb0d676d47088ef4c15a46cb1abac858ec6b6197))
* **metal-attention:** register indexer_metal tile_keys knobs ([#1512](https://github.com/kindlingai/tessera/issues/1512)) ([6e29e5f](https://github.com/kindlingai/tessera/commit/6e29e5f7bd3129cdec0414dd27b76ef727ee5d26))
* **metal-attention:** register sunk_dec_metal schedule knobs ([#1500](https://github.com/kindlingai/tessera/issues/1500)) ([401b427](https://github.com/kindlingai/tessera/commit/401b42756b55e6fc0857c6c72c3568baf789e821))
* **metal-attention:** vectorize bf16 KV staging with 128-bit loads in sunk_dec_metal ([#1462](https://github.com/kindlingai/tessera/issues/1462)) ([c46e93a](https://github.com/kindlingai/tessera/commit/c46e93a48877c47f45baea28301048841e78172d))
* **metal-linear:** add dedicated m=1 entry with 128-bit weight loads in gate2_small ([#1469](https://github.com/kindlingai/tessera/issues/1469)) ([a4e724d](https://github.com/kindlingai/tessera/commit/a4e724dbba17a28baeeb23f86dbba4fb086e0162))
* **metal-linear:** enable fast FP16 MMA trellis kernels for uniform PMCGX experts ([#1539](https://github.com/kindlingai/tessera/issues/1539)) ([d1eb322](https://github.com/kindlingai/tessera/commit/d1eb322b2c1af8bccdd2972311137a79f26907d6))
* **metal-linear:** register block_metal split and small_n knobs ([#1511](https://github.com/kindlingai/tessera/issues/1511)) ([d83d0d2](https://github.com/kindlingai/tessera/commit/d83d0d2457a6f917b2f7dcad7fc571be59d7214d))
* **metal-linear:** register trellis_metal and picked_trellis_metal knobs ([#1501](https://github.com/kindlingai/tessera/issues/1501)) ([0f4a3eb](https://github.com/kindlingai/tessera/commit/0f4a3eb2d582768f16a7cfb6082348902a38eca3))
* **metal:** register per-runner metal_replay chunking knobs ([#1520](https://github.com/kindlingai/tessera/issues/1520)) ([88ff2c6](https://github.com/kindlingai/tessera/commit/88ff2c6ce605b07197fa957d326babd8d86090b7))
* **recipe:** fetch only a manifest's dense tensors ([#1464](https://github.com/kindlingai/tessera/issues/1464)) ([6396216](https://github.com/kindlingai/tessera/commit/6396216db4d68036c1f44b08378fd9a450282411))
* **rocm:** trellis decode speedups for Strix Halo ([#1529](https://github.com/kindlingai/tessera/issues/1529)) ([8022595](https://github.com/kindlingai/tessera/commit/80225954ec061576c37e882f2d07aef90a4a2784))
* **run:** build warm kernels at once and scan kernel files on change ([#1474](https://github.com/kindlingai/tessera/issues/1474)) ([a5e290d](https://github.com/kindlingai/tessera/commit/a5e290df617df9996e82c22414834487dd93bb50))
* **serve:** enable adaptive spec length by default for multi-slot MoE ([#1522](https://github.com/kindlingai/tessera/issues/1522)) ([b0b916f](https://github.com/kindlingai/tessera/commit/b0b916f5a5c9c60def72fb8b26810588ced75acb))
* **trellis:** build each prefill gen kernel on its own ([#1535](https://github.com/kindlingai/tessera/issues/1535)) ([e3b7b7d](https://github.com/kindlingai/tessera/commit/e3b7b7d7bc137d0892fcb1c49f93841815394905))

## [0.4.18](https://github.com/kindlingai/tessera/compare/v0.4.17...v0.4.18) (2026-12-01)


### Features

* add Ampere sm_86 support ([#1416](https://github.com/kindlingai/tessera/issues/1416)) ([935eaee](https://github.com/kindlingai/tessera/commit/935eaee05f28fcf32d8655e869fc01649ebf3878))
* **bundle:** repack model weights as int4_g32 ([#1418](https://github.com/kindlingai/tessera/issues/1418)) ([1d764a0](https://github.com/kindlingai/tessera/commit/1d764a097021259f4059e4a39b4e2f13ef9def0f))
* **gpukit:** add Intel Level Zero runtime ([#1411](https://github.com/kindlingai/tessera/issues/1411)) ([5570e06](https://github.com/kindlingai/tessera/commit/5570e0615ee4c27af2108b0eda8b7f0b293e3729))
* **graph:** add per-channel vector decay to Op::Delta ([#1433](https://github.com/kindlingai/tessera/issues/1433)) ([54f2892](https://github.com/kindlingai/tessera/commit/54f28925b65fe5c89feab3fa9aa5ff17b4ae742d))
* **install:** install the newest release, prerelease included, with TESSERA_VERSION=next ([#1405](https://github.com/kindlingai/tessera/issues/1405)) ([d364f0e](https://github.com/kindlingai/tessera/commit/d364f0ee55e4af85d42ef84a1563ffd89f90f7c9))
* **intel:** lower dense decoder prefill without matrix tiles ([#1412](https://github.com/kindlingai/tessera/issues/1412)) ([6633878](https://github.com/kindlingai/tessera/commit/6633878dd5ed453cfb96920f6e3173a4aa6efd44))
* **mem:** add K1.5 and K2.5 half-integer trellis forms ([#1440](https://github.com/kindlingai/tessera/issues/1440)) ([3a8c00e](https://github.com/kindlingai/tessera/commit/3a8c00e544cc7ae8e9a04c6fd71efbb06b890bbd))
* **mem:** add pmul1x-f16 trellis codebook and forms ([#1426](https://github.com/kindlingai/tessera/issues/1426)) ([1298af2](https://github.com/kindlingai/tessera/commit/1298af219d3baa6e4603192f4d62ddcda23d9a05))
* **models:** add Qwen4 dense and QSA sparse attention support ([#1422](https://github.com/kindlingai/tessera/issues/1422)) ([3466f4d](https://github.com/kindlingai/tessera/commit/3466f4d6212f047654403d1b2d7d4f6e37c921de))
* **rules:** add attn_res knobs for warps, register cache and launch bounds ([#1414](https://github.com/kindlingai/tessera/issues/1414)) ([d445116](https://github.com/kindlingai/tessera/commit/d445116190b271f6d3801feef39f81e721750db4))
* stop when a GPU is present but its backend is not built ([#1444](https://github.com/kindlingai/tessera/issues/1444)) ([7bd2c9e](https://github.com/kindlingai/tessera/commit/7bd2c9efcd04c42c1602cf6f4acb0f8604ae3193))


### Bug Fixes

* **bundle:** name the config file a draft load could not read ([#1445](https://github.com/kindlingai/tessera/issues/1445)) ([aa6a86c](https://github.com/kindlingai/tessera/commit/aa6a86c70bf4453519b17d2241f4a588ff6997d8))
* **device:** fall back to plain cp16 in cp16_evict on sm_90+ ([#1438](https://github.com/kindlingai/tessera/issues/1438)) ([c01055e](https://github.com/kindlingai/tessera/commit/c01055edf2b0a7f8ecd0c0bb7ef3628328b7019a))
* **rocm:** read lanes from HIP and name the refused rule ([#1455](https://github.com/kindlingai/tessera/issues/1455)) ([98b53db](https://github.com/kindlingai/tessera/commit/98b53db2297664df63fad6895e8b599d48131c9c))


### Performance

* **attend:** add SM120 MXFP8 INT4 MLA v512 kernels ([#1441](https://github.com/kindlingai/tessera/issues/1441)) ([a0c9695](https://github.com/kindlingai/tessera/commit/a0c96957287ff989a28cc3e1876dcc2c36c1e845))
* **attention:** add analytical load model for ConvRows so conv_span_cuda wins prefill ([#1439](https://github.com/kindlingai/tessera/issues/1439)) ([7c6f91c](https://github.com/kindlingai/tessera/commit/7c6f91c2339aaa40055ad69080ad7584c111d700))
* **attention:** parallelize conv_rows_cuda scan, 4-row loads, and split cc_commit32 ([#1370](https://github.com/kindlingai/tessera/issues/1370)) ([b2b64d6](https://github.com/kindlingai/tessera/commit/b2b64d6a4908cb7492fe062fb2a8ba5df39aca4a))
* **cuda-rocm-attention:** add D=256 CUDA flash_sunk_cuda prefill kernels ([#1404](https://github.com/kindlingai/tessera/issues/1404)) ([6dce6aa](https://github.com/kindlingai/tessera/commit/6dce6aa5ef6b24cc1e3b1185d2ec2d8321f222ba))
* **cuda-rocm-trellis:** add 32-row pre-staged trellis tile and skip split-K at base&gt;=32 ([#1402](https://github.com/kindlingai/tessera/issues/1402)) ([8564df2](https://github.com/kindlingai/tessera/commit/8564df2f799bd745079cf08ec455bba4d885d999))
* **cuda-rocm-trellis:** parallelize ptr_group for all bucket counts and lower group_min_rows to 32 ([#1388](https://github.com/kindlingai/tessera/issues/1388)) ([0eb8281](https://github.com/kindlingai/tessera/commit/0eb82810c9596af7e8ab80f6d7f5af3562eeae30))
* **device-linear:** double-buffer sw5 and evict streaming MXFP8 weights from L2 ([#1410](https://github.com/kindlingai/tessera/issues/1410)) ([9dcdb0a](https://github.com/kindlingai/tessera/commit/9dcdb0a89b7a548dab0da3543fc0cc2bb247c998))
* **device-linear:** double-buffered 256-col cp.async.ca loop for fg_mxfp8_r64 ([#1442](https://github.com/kindlingai/tessera/issues/1442)) ([f0665af](https://github.com/kindlingai/tessera/commit/f0665af208b2251b597e8a488c5c3935e29ca1d4))
* **device-linear:** use 64-row tiled fast_stacked_wide from M=17 ([#1403](https://github.com/kindlingai/tessera/issues/1403)) ([51ef30d](https://github.com/kindlingai/tessera/commit/51ef30d6f9cdcc54e2186d13ee77d7d59316eb30))
* **glm53-moe:** skip empty rows in fc1_stream and pf_store_bfrag ([#1413](https://github.com/kindlingai/tessera/issues/1413)) ([19eb2a4](https://github.com/kindlingai/tessera/commit/19eb2a409de64dc918309e45878a3634eee98f9b))
* **kernels:** add load_key to remaining chip-modeled kernels ([#1383](https://github.com/kindlingai/tessera/issues/1383)) ([92a4404](https://github.com/kindlingai/tessera/commit/92a44048ce04a7dd2ccc021087429246b0fef00f))
* **metal-attention:** specialize taps=4 dilation=1 path in cm_conv_t4 ([#1449](https://github.com/kindlingai/tessera/issues/1449)) ([b044517](https://github.com/kindlingai/tessera/commit/b0445173ee69ccc9288d184d4f963e386972c845))
* **metal-attention:** vectorize bf16 KV staging with 128-bit loads in flash_sunk_metal ([#1431](https://github.com/kindlingai/tessera/issues/1431)) ([a4b1487](https://github.com/kindlingai/tessera/commit/a4b1487c75d33e38fe0cbe7bf2af5b91c0a4ebd8))
* **metal-kernels:** compute attn_res softmax in-place in threadgroup memory ([#1456](https://github.com/kindlingai/tessera/issues/1456)) ([c1a4d5a](https://github.com/kindlingai/tessera/commit/c1a4d5a43c4590e7446e8fee7c2e8ef2012452ee))
* **sim:** Ampere-aware cost model ([#1421](https://github.com/kindlingai/tessera/issues/1421)) ([74ff99d](https://github.com/kindlingai/tessera/commit/74ff99d54d31a54948b0f2f78b28820993790841))
* **speculate:** keep EKF updates in mixed dual batches and price batch dual-drafter cost ([#1423](https://github.com/kindlingai/tessera/issues/1423)) ([e858fb9](https://github.com/kindlingai/tessera/commit/e858fb9b10b89ac43aba466ec4ddd5c0ca027c64))
* **speculate:** keep solo multi-slot dual mode on adaptive batched path ([#1407](https://github.com/kindlingai/tessera/issues/1407)) ([c3dad93](https://github.com/kindlingai/tessera/commit/c3dad937a24430c43bf9dfa798827be1e5b0121d))
* **speculate:** trim MTP drafter lm_head rows to span endpoints ([#1415](https://github.com/kindlingai/tessera/issues/1415)) ([120bb16](https://github.com/kindlingai/tessera/commit/120bb16b7b1d7c3a1ea633d43fafbaaf7155d061))

## [0.4.17](https://github.com/kindlingai/tessera/compare/v0.4.16...v0.4.17) (2026-11-30)


### Features

* **hy4:** ship HF-pinned v3 best-default recipes with DFly2 mtp=5 ([#1391](https://github.com/kindlingai/tessera/issues/1391)) ([c259489](https://github.com/kindlingai/tessera/commit/c259489888a1a166b437f5f18d943708907e31a6))
* **kv:** support INT4 MLA KV latent (--kv-dtype int4) ([#1381](https://github.com/kindlingai/tessera/issues/1381)) ([cc71c68](https://github.com/kindlingai/tessera/commit/cc71c68cc17555516a57675c0608a2df4f3c19e7))
* **lower:** write the cover search to TESSERA_LOWER_REPORT ([#1400](https://github.com/kindlingai/tessera/issues/1400)) ([539a39a](https://github.com/kindlingai/tessera/commit/539a39a70e8d787c9a010380a8c12a0c08e38013))
* **serve:** add OpenAI /v1/responses endpoint with pluggable store ([#1392](https://github.com/kindlingai/tessera/issues/1392)) ([c5752a3](https://github.com/kindlingai/tessera/commit/c5752a3e5124dd29cd3be1071013ff4e791de824))


### Bug Fixes

* **gpukit:** find HIP in ROCm core folders and name each GPU load error ([#1399](https://github.com/kindlingai/tessera/issues/1399)) ([28c35eb](https://github.com/kindlingai/tessera/commit/28c35eb4e1a079d21b1006eaf5fe7c214f941bdd))
* **npm:** refuse a platform package of another version ([#1385](https://github.com/kindlingai/tessera/issues/1385)) ([a59483b](https://github.com/kindlingai/tessera/commit/a59483b9556b893e5532362241b80cc4cc18e0c7))


### Performance

* **cuda-rocm-kernels:** 8-row double-buffered coalesced cuda_gate_mm_norm ([#1360](https://github.com/kindlingai/tessera/issues/1360)) ([9c86520](https://github.com/kindlingai/tessera/commit/9c86520da0699fb4a99eb37da500e7902385484f))
* **cuda:** evict streaming bf16 and trellis weights and guard NT=8 tiles ([#1390](https://github.com/kindlingai/tessera/issues/1390)) ([55fb938](https://github.com/kindlingai/tessera/commit/55fb938ecd324efe34f4e23c512cd9e87031c920))
* **device-linear:** add pre-quantized 64x64 s512 MXFP8 kernels for M=2..64 ([#1382](https://github.com/kindlingai/tessera/issues/1382)) ([261df09](https://github.com/kindlingai/tessera/commit/261df095140b83f7048ed22184d39e3b2a9c5bab))
* **device-linear:** avoid O(N^2) reader scans in find_multi_group ([#1395](https://github.com/kindlingai/tessera/issues/1395)) ([d20f4df](https://github.com/kindlingai/tessera/commit/d20f4df348bb6e88327acbe61b54f97dfbcea095))
* **device-linear:** evict streaming int4_r64 weights from L2 ([#1398](https://github.com/kindlingai/tessera/issues/1398)) ([b1b1e66](https://github.com/kindlingai/tessera/commit/b1b1e665450e3b6506ab9d61b9b30c6ccc7e43cd))
* **glm53-moe:** use TC router from M=7 and skip empty row tiles ([#1394](https://github.com/kindlingai/tessera/issues/1394)) ([674cb78](https://github.com/kindlingai/tessera/commit/674cb78cbaac7f8b96eaa9e7c90da0d739a47d71))
* **linear:** cache loop-trip ops and speed up propose and load_key ([#1401](https://github.com/kindlingai/tessera/issues/1401)) ([d224f10](https://github.com/kindlingai/tessera/commit/d224f104d1ae478083df7353c9f094823a2ea78d))
* **lower:** cut allocations and redundant lookups in select ([#1384](https://github.com/kindlingai/tessera/issues/1384)) ([802b925](https://github.com/kindlingai/tessera/commit/802b925fa47ee66f3d46fb85481aa09af71e864a))
* **speculate:** maximize harmonic mean throughput in batch adaptive allocator ([#1393](https://github.com/kindlingai/tessera/issues/1393)) ([ed1c043](https://github.com/kindlingai/tessera/commit/ed1c04306812766c3ed62366fc889cf96d1ccfec))

## [0.4.16](https://github.com/kindlingai/tessera/compare/v0.4.15...v0.4.16) (2026-11-30)


### Features

* **models,bundle,tasks:** add native Qwen3.5 vision support ([#1377](https://github.com/kindlingai/tessera/issues/1377)) ([7a989a7](https://github.com/kindlingai/tessera/commit/7a989a7d87b159d9df0066b5136c9011e2e5302e))


### Performance

* **cuda-rocm-attention:** add CUDA tensor-core split-K FP8 verify attention ([#1352](https://github.com/kindlingai/tessera/issues/1352)) ([bd58168](https://github.com/kindlingai/tessera/commit/bd58168b7185bb311940adb6829d3b5a45d04098))
* **device-linear:** vectorize mx8 epilogue and stop unrolling store loop ([#1356](https://github.com/kindlingai/tessera/issues/1356)) ([4c6c4f3](https://github.com/kindlingai/tessera/commit/4c6c4f32d79ccaff75ebc963ca4c2b9213b97bbd))
* **glm53-moe:** parallelize route top-8 pick, tile router to 64x32, and use ks1=2 at M=24..32 ([#1375](https://github.com/kindlingai/tessera/issues/1375)) ([afb6317](https://github.com/kindlingai/tessera/commit/afb63173a84ff48048a3ca4838f3108cb16f6ba7))
* **sim:** scale nvidia compute time by active SM share ([#1357](https://github.com/kindlingai/tessera/issues/1357)) ([34f208b](https://github.com/kindlingai/tessera/commit/34f208b79b62f231ec1d7457f58afa1df908c999))

## [0.4.15](https://github.com/kindlingai/tessera/compare/v0.4.14...v0.4.15) (2026-11-30)


### Performance

* **device-linear:** add multi-output r64 MXFP8 kernels with fused split-K for M=17..64 ([#1365](https://github.com/kindlingai/tessera/issues/1365)) ([e35e8d8](https://github.com/kindlingai/tessera/commit/e35e8d81a4d9b32310f938c1bbb58f42dae7cb9d))
* **glm53-moe:** eliminate 56B register spill in glm53_fc1_pf ([#1363](https://github.com/kindlingai/tessera/issues/1363)) ([4205c72](https://github.com/kindlingai/tessera/commit/4205c723779948c3ec1a9e3ce1f72b2a052620e9))
* **glm53-moe:** use L2 evict-first on weights, overlap fc1_pf loads, and raise prefill crossover to 32 ([#1374](https://github.com/kindlingai/tessera/issues/1374)) ([06fa620](https://github.com/kindlingai/tessera/commit/06fa620cc1b0f8075b04e966a616f4f69b6ca79a))
* **glm53-moe:** use slot_cap=8 at M=32 ([#1372](https://github.com/kindlingai/tessera/issues/1372)) ([8601eba](https://github.com/kindlingai/tessera/commit/8601eba121970d52fc5c2ddd06e9a9d50cc7b37c))
* **speculate:** add per-slot MTP fallback and overlap tap reads in batched dual mode ([#1373](https://github.com/kindlingai/tessera/issues/1373)) ([539c672](https://github.com/kindlingai/tessera/commit/539c6729ae642160a55c16c26ae8ea97313d9e32))

## [0.4.14](https://github.com/kindlingai/tessera/compare/v0.4.13...v0.4.14) (2026-11-30)


### Features

* **bundle,serve:** add --head-dtype flag to repack lm_head on load ([#1310](https://github.com/kindlingai/tessera/issues/1310)) ([a8b54c6](https://github.com/kindlingai/tessera/commit/a8b54c669d30a3192a6346b79f04427d49f149db))
* **engine,models,bundle:** serve untied Qwen3.5 embed_tokens from host PleStore ([#1313](https://github.com/kindlingai/tessera/issues/1313)) ([26b9dad](https://github.com/kindlingai/tessera/commit/26b9dad5aeec48a7c392f33f5fac1607cbe19254))
* **models,engine,speculate,bundle:** add headless Qwen3.5 MTP with adaptive DraftVocab ([#1341](https://github.com/kindlingai/tessera/issues/1341)) ([5b2e5c0](https://github.com/kindlingai/tessera/commit/5b2e5c01c74b7435dc92235c7183688d68fc7a92))
* wire VisionTower and --vision-path into speculative serving ([#1279](https://github.com/kindlingai/tessera/issues/1279)) ([dd2397a](https://github.com/kindlingai/tessera/commit/dd2397a2574f354f6c92c86e81a6a6d7b938cea9))


### Bug Fixes

* **attention:** write keep spare during Peeks in conv_rows_cuda ([#1327](https://github.com/kindlingai/tessera/issues/1327)) ([7bced43](https://github.com/kindlingai/tessera/commit/7bced43ce8732caf92623911cc50a0cd7a4872b0))
* **cli:** print the tessera command in the generated model tables ([64ae235](https://github.com/kindlingai/tessera/commit/64ae235a604d0ae0dc8fdd6014de9164743f8af7))
* **cli:** use Metal working set for macOS available memory sizing ([#1316](https://github.com/kindlingai/tessera/issues/1316)) ([850854b](https://github.com/kindlingai/tessera/commit/850854bd3c333366bb505fcf18f52cf4837b903c))
* **engine,serve:** scale host-tier index cap to RAM budget and sync pool open ([#1312](https://github.com/kindlingai/tessera/issues/1312)) ([c7c3507](https://github.com/kindlingai/tessera/commit/c7c35071f1f9caf0b25c9154de25aa55283439e3))
* **hooks:** keep 2048 as context bucket floor when cap is 2048 ([#1296](https://github.com/kindlingai/tessera/issues/1296)) ([91fe7b5](https://github.com/kindlingai/tessera/commit/91fe7b5cfd426a2b7e4225fdb5455d855e8dc5bc))
* **run-device:** fit expert pager after reuse_weights grows plan buffers ([#1311](https://github.com/kindlingai/tessera/issues/1311)) ([dc06111](https://github.com/kindlingai/tessera/commit/dc061113569fc11f6355b28f98774c2383d86d02))
* **run,run-device:** step-round large scratch and free before OOM retry ([#1319](https://github.com/kindlingai/tessera/issues/1319)) ([5bea450](https://github.com/kindlingai/tessera/commit/5bea45067475d38adb0942c5e2ae3c8eea1a6776))
* **speculate:** commit accepted stateful recurrent rows in BatchMtp ([#1317](https://github.com/kindlingai/tessera/issues/1317)) ([56ab3f6](https://github.com/kindlingai/tessera/commit/56ab3f6c778677aebcb6d36cab14de33abb01dcf))


### Performance

* **arx:** raise TWO_SHOT_BYTES to 512 KiB so M&lt;=48 stays on one_norm ([#1321](https://github.com/kindlingai/tessera/issues/1321)) ([253e611](https://github.com/kindlingai/tessera/commit/253e611b8158ca1c1d1b05b0c4e5fe2f436b0fc1))
* **attention:** fast-path contiguous conv_span_cuda and single-warp conv_rows_cuda ([#1335](https://github.com/kindlingai/tessera/issues/1335)) ([43d8bdf](https://github.com/kindlingai/tessera/commit/43d8bdf63d9cfec350556a7a9555abf43effc7f2))
* **cuda-rocm-kernels:** fuse BF16 gate projections, tanh blend, and RMSNorm on CUDA ([#1334](https://github.com/kindlingai/tessera/issues/1334)) ([0205124](https://github.com/kindlingai/tessera/commit/020512469aae296f96dae1db61b10988c4f24659))
* **cuda-rocm-trellis:** add MXFP8 tensor-core prefill kernels for picked trellis MoE ([#1349](https://github.com/kindlingai/tessera/issues/1349)) ([2bbd2d7](https://github.com/kindlingai/tessera/commit/2bbd2d75a71dc25022a9ab76d52980930aa74457))
* **cuda-rocm-trellis:** parallelize ptr_group prefix scan for buckets &lt;= 256 ([#1323](https://github.com/kindlingai/tessera/issues/1323)) ([f619b1c](https://github.com/kindlingai/tessera/commit/f619b1c09f67fc528ed9c66a0a86432d2ca4c105))
* **cuda-rocm-trellis:** remove small-M split-K bypass and target 192 CTAs ([#1354](https://github.com/kindlingai/tessera/issues/1354)) ([8ae109f](https://github.com/kindlingai/tessera/commit/8ae109f0643d90c3d834420ca07c628d7c75bbc2))
* **cuda:** add N=8 coalesced-16 BF16 GEMM kernel for narrow outputs ([#1302](https://github.com/kindlingai/tessera/issues/1302)) ([ac0d0ce](https://github.com/kindlingai/tessera/commit/ac0d0ce97925670ec31a6aa02d892834963d377c))
* **cuda:** eliminate attn_res local-memory spill and cache small joined pass ([#1299](https://github.com/kindlingai/tessera/issues/1299)) ([40916ef](https://github.com/kindlingai/tessera/commit/40916ef70a35fb09dd18984fd42564e88fe74afb))
* **cuda:** lift FP8 flash_sunk_cuda to 3 CTAs/SM and fuse softmax scale ([#1303](https://github.com/kindlingai/tessera/issues/1303)) ([dbb187e](https://github.com/kindlingai/tessera/commit/dbb187e5ad08084c670b21c6e2a170da3b46017f))
* **cuda:** stage 16 FP8 KV tokens in decode verify attention ([#1301](https://github.com/kindlingai/tessera/issues/1301)) ([d0dc489](https://github.com/kindlingai/tessera/commit/d0dc489954199986e4272a0409f0423eeafb4dc5))
* **device-grid:** use gpu-scope release/acquire for ARX ST_GO ([#1343](https://github.com/kindlingai/tessera/issues/1343)) ([52e766b](https://github.com/kindlingai/tessera/commit/52e766b64e8a508dbb0cd17caeade2135472a190))
* **device-linear:** add competing wide-SM MXFP8 split-K rule ([#1318](https://github.com/kindlingai/tessera/issues/1318)) ([9e0ee6b](https://github.com/kindlingai/tessera/commit/9e0ee6b3696d71fdc40d21aa872281a6bc5a32a1))
* **device-linear:** add K_STEP=512 coalesced MXFP8 matmul path ([#1348](https://github.com/kindlingai/tessera/issues/1348)) ([4e55350](https://github.com/kindlingai/tessera/commit/4e55350bf948e415712d6ad9dd7bc3746ef232dc))
* **device-linear:** add K_STEP=512 coalesced path to mxfp8 r64 matmul ([#1355](https://github.com/kindlingai/tessera/issues/1355)) ([b2e4873](https://github.com/kindlingai/tessera/commit/b2e48738e98672e08698f6e61b424e0815fd48d3))
* **device-linear:** add MXFP8 r32 and multi-output r32 kernels for M=17..32 ([#1331](https://github.com/kindlingai/tessera/issues/1331)) ([ccbd7c5](https://github.com/kindlingai/tessera/commit/ccbd7c56d99dd34276f7745b8138c34405f709b8))
* **device-linear:** align multi split-K threshold and route large-N bf16 to Bf16Tall ([#1298](https://github.com/kindlingai/tessera/issues/1298)) ([e175a04](https://github.com/kindlingai/tessera/commit/e175a0423c12444f841a42afd34aa1a84d750563))
* **device-linear:** double-buffer MXFP8 r8/r16 ld_nc4 loads and use 6 CTAs/SM for r8 ([#1297](https://github.com/kindlingai/tessera/issues/1297)) ([43ac7ce](https://github.com/kindlingai/tessera/commit/43ac7ced0c0b9198fdfdb879e8d81da6fd5991f2))
* **device-linear:** propose r64/r64_sk for M=17..32 and r16_sk for narrow-N M=17..64 ([#1347](https://github.com/kindlingai/tessera/issues/1347)) ([87f3f1d](https://github.com/kindlingai/tessera/commit/87f3f1d3f57c6f54866062bf6e9e17cc2e6c5af4))
* **device-linear:** use BK=64 coalesced loads in bf16 tensor-core matmul ([#1353](https://github.com/kindlingai/tessera/issues/1353)) ([9b6d958](https://github.com/kindlingai/tessera/commit/9b6d958492f967fe2dc1c3edb84a21e0a540113e))
* **engine,serve:** warm Role::Logits decode plans and walk own_rows buckets ([#1300](https://github.com/kindlingai/tessera/issues/1300)) ([2df274b](https://github.com/kindlingai/tessera/commit/2df274b3ac472b5da4a9fe29203c0c8946e70536))
* **engine,speculate,serve:** warm stateful verify, short prefill, and drafter plans ([#1326](https://github.com/kindlingai/tessera/issues/1326)) ([30be480](https://github.com/kindlingai/tessera/commit/30be480afbe0cb9805b7ca47cfb26913c4b46716))
* **glm53-moe:** add 32x32 BF16 TC router and 3-CTA 32-row fc1_pf slots ([#1337](https://github.com/kindlingai/tessera/issues/1337)) ([e722ba8](https://github.com/kindlingai/tessera/commit/e722ba871befad8005c5df71865e51013eb3538f))
* **glm53-moe:** double-buffer weight tiles and use fc2_pf for decode ([#1351](https://github.com/kindlingai/tessera/issues/1351)) ([40c20cd](https://github.com/kindlingai/tessera/commit/40c20cd302685d7e1f273149e87dd67cf56ff753))
* **glm53-moe:** inline MX8 activation turn in fc1_pf and lower prefill threshold to 16 ([#1325](https://github.com/kindlingai/tessera/issues/1325)) ([6b2e995](https://github.com/kindlingai/tessera/commit/6b2e995cb3cd857473350bf7a186fdcf948c0a17))
* **glm53-moe:** use MX8 MMA and lower split factors in fc1/fc2 ([#1344](https://github.com/kindlingai/tessera/issues/1344)) ([778a49d](https://github.com/kindlingai/tessera/commit/778a49dc50dea936be93cd812d71b234be743f51))
* **glm53-moe:** use slot_cap=8 (4 CTAs/SM) for M=33..64 prefill MoE ([#1358](https://github.com/kindlingai/tessera/issues/1358)) ([aa268e4](https://github.com/kindlingai/tessera/commit/aa268e46ac2c66749c9450b42c707560e919b9e1))
* **metal-attention,lower:** skip spare kept-state allocation for no-spare peeking kernels ([#1308](https://github.com/kindlingai/tessera/issues/1308)) ([a02e172](https://github.com/kindlingai/tessera/commit/a02e17251a64d6c3c9463ac9bcf9e468fb3c6af1))
* **metal-linear,gpukit:** use add-sub E4M3 rounding with safe_math in trellis_metal ([#1340](https://github.com/kindlingai/tessera/issues/1340)) ([9b33f03](https://github.com/kindlingai/tessera/commit/9b33f0334f54657bc0383e4a1d879cbb9a6a0e4b))
* **rocm-linear:** BF16 WMMA K=128 tiles and BM=8 fdot2 grouped MoE decode ([#1106](https://github.com/kindlingai/tessera/issues/1106)) ([17d836d](https://github.com/kindlingai/tessera/commit/17d836db5047ee5d21092923afbdaece18a348f5))
* **rocm:** DeltaNet and conv1d kernels, head 256 attention, Q4_0 GEMV/GEMM, E4M3 cache budget and BF16 split-K ([#1254](https://github.com/kindlingai/tessera/issues/1254)) ([8f519bd](https://github.com/kindlingai/tessera/commit/8f519bddfe7d7db511b05d7da3533af01dc20c2f))
* **rocm:** F32 GEMV/GEMM, on-GPU sampling, FP8 flash_sunk, fused lm_head argmax and PLE prefix reuse ([#1247](https://github.com/kindlingai/tessera/issues/1247)) ([a244322](https://github.com/kindlingai/tessera/commit/a244322c53d6c3aa8c19e870a5b5fbc56d5360cb))
* **rocm:** replan dedupe, E4M3 pf64/pf128, rocm argmax, INT4 WMMA and fused MoE gate/up/SwiGLU ([#1217](https://github.com/kindlingai/tessera/issues/1217)) ([eaae355](https://github.com/kindlingai/tessera/commit/eaae3553be8a21eb941d8dca675aa950605ed70e))
* **rocm:** WMMA grouped verify, prompt-boundary snapshot, E4M3 prefill cache and BF16 BK=64 GEMM ([#1330](https://github.com/kindlingai/tessera/issues/1330)) ([c8bfcb0](https://github.com/kindlingai/tessera/commit/c8bfcb0e69f9df466ba6d9131fc64e923a8b7423))
* **speculate,hooks,serve:** batch DFlash in dual mode and coalesce tap reads ([#1324](https://github.com/kindlingai/tessera/issues/1324)) ([37b5930](https://github.com/kindlingai/tessera/commit/37b593083992a0d86ebf4705880cb14dae0161c7))
* **speculate,serve:** warm MTP decode and catchup plans at startup ([#1350](https://github.com/kindlingai/tessera/issues/1350)) ([37e1d0f](https://github.com/kindlingai/tessera/commit/37e1d0fa30da2194d49f6148197753e585821483))
* **speculate:** avoid strided over-reads and overlap DFlash launch with tap reads ([#1362](https://github.com/kindlingai/tessera/issues/1362)) ([0de682a](https://github.com/kindlingai/tessera/commit/0de682a147ffa5bbe34aaf24726cf0630e85b8b5))
* **speculate:** defer unused MTP catchup flushes during batched DFlash ([#1359](https://github.com/kindlingai/tessera/issues/1359)) ([b7bbd99](https://github.com/kindlingai/tessera/commit/b7bbd999fb0c197685f37a7e9a6cdb8ff2d36e2f))
* **speculate:** forward Sum::sum_add_norm in SharedSum ([#1304](https://github.com/kindlingai/tessera/issues/1304)) ([7b06176](https://github.com/kindlingai/tessera/commit/7b061762c2b0db35fd8e2afb60d35c7c8a61c921))
* **speculate:** shorten prose DFlash dwell and extend probe backoff ([#1361](https://github.com/kindlingai/tessera/issues/1361)) ([8704934](https://github.com/kindlingai/tessera/commit/870493445132816ccc2a1d6cdbbcc101f11ee3ad))

## [0.4.13](https://github.com/kindlingai/tessera/compare/v0.4.12...v0.4.13) (2026-11-30)


### Features

* **bundle,serve:** load Hy4 DFly2 sidecar weights and wire --mtp serving with vision ([#1237](https://github.com/kindlingai/tessera/issues/1237)) ([f32cf3e](https://github.com/kindlingai/tessera/commit/f32cf3e185f3342efce3c6cad51802bb6c0d58b4))
* **platform:** warn at load on memory pressure or a shared GPU ([#1278](https://github.com/kindlingai/tessera/issues/1278)) ([541cd82](https://github.com/kindlingai/tessera/commit/541cd825e377b901a48f5559f88e3b0e87fbb18c))


### Bug Fixes

* **release:** check usage through --help ([#1286](https://github.com/kindlingai/tessera/issues/1286)) ([22b2b62](https://github.com/kindlingai/tessera/commit/22b2b62e789372956d1e5b8dabe2db376e784b63))
* **serve:** pass the load to open_target in the DFly2 path ([f312222](https://github.com/kindlingai/tessera/commit/f312222edbfe003c88e1e5114aa7cac052925953))


### Performance

* **attention:** add single-launch vectorized conv_rows_cuda for short and multi-slot verify batches ([#1289](https://github.com/kindlingai/tessera/issues/1289)) ([fdb355d](https://github.com/kindlingai/tessera/commit/fdb355d67e1d043f1c2de50df46f9e5b27659685))
* **device-linear:** native MXFP8 MMA and double-buffered staging in r64 on sm_120+ ([#1282](https://github.com/kindlingai/tessera/issues/1282)) ([cc80aeb](https://github.com/kindlingai/tessera/commit/cc80aeb457cdc66005c1ad9220d13e2ff2572c24))
* **device-rules:** guard CUDA M&lt;=64 decode-verify routing to keys&lt;=4096 ([#1280](https://github.com/kindlingai/tessera/issues/1280)) ([437e1bf](https://github.com/kindlingai/tessera/commit/437e1bf484f4bcbb553a643bcda8fbfb3aae4ff6))
* **lower:** peel shared Expand/Reshape views in Coded picked matmuls ([#1283](https://github.com/kindlingai/tessera/issues/1283)) ([4a442e3](https://github.com/kindlingai/tessera/commit/4a442e3c78fff62465578fc4470a63a35ddd17d3))
* **metal-attention:** support bf16 KV cache in flash_sunk_metal ([#1284](https://github.com/kindlingai/tessera/issues/1284)) ([17991a1](https://github.com/kindlingai/tessera/commit/17991a17f2bb35c7f181bf044a8324948d80e587))

## [0.4.12](https://github.com/kindlingai/tessera/compare/v0.4.11...v0.4.12) (2026-11-30)


### Features

* **cli:** print HELP.md when run with no arguments ([#1266](https://github.com/kindlingai/tessera/issues/1266)) ([6dc29b7](https://github.com/kindlingai/tessera/commit/6dc29b75a42ff9dcb70fbabc71fd3df21d7ddecb))
* **models,hooks,speculate:** add Hy4 DFly2 drafter model, tap hooks, and runtime ([#1236](https://github.com/kindlingai/tessera/issues/1236)) ([2efee25](https://github.com/kindlingai/tessera/commit/2efee253a1952fe2613370f28229b8c30a78943f))
* **models:** wire Inkling-2 virtual taps and DFlash2 after_correction/valid_vocab ([#1099](https://github.com/kindlingai/tessera/issues/1099)) ([6b5f6b7](https://github.com/kindlingai/tessera/commit/6b5f6b77dc6306ecea4cdaf96d98c01d44e90fb8))
* **speculate,engine:** support multi-slot stateful BatchDFlash ([#1265](https://github.com/kindlingai/tessera/issues/1265)) ([b0991f6](https://github.com/kindlingai/tessera/commit/b0991f673f1d1f24a71e10d63c9db068c06ac7ad))


### Bug Fixes

* **chat,serve:** keep GLM-5.3 vision replies out of thinking blocks ([#1275](https://github.com/kindlingai/tessera/issues/1275)) ([745c22f](https://github.com/kindlingai/tessera/commit/745c22f238a4d650bfa918d36348088235602cc5))
* **progress:** show nested compile counter under picking a command... ([#1271](https://github.com/kindlingai/tessera/issues/1271)) ([35c970b](https://github.com/kindlingai/tessera/commit/35c970b172dd36975b72fa11724cee7619af892f))
* **serve:** apply --weight-dtype weight repack on speculative draft/MTP paths ([#1268](https://github.com/kindlingai/tessera/issues/1268)) ([b34062e](https://github.com/kindlingai/tessera/commit/b34062ee3a653a685cb59bdfe0043538f02382fb))


### Performance

* **attention:** parallelize conv_span_cuda state scan and skip output on commit ([#1264](https://github.com/kindlingai/tessera/issues/1264)) ([07196f2](https://github.com/kindlingai/tessera/commit/07196f2da0649c8d271fa7e0ce7d151fd3f05224))
* **device-linear:** add bm=8 grouped decode/verify and shared PickGroup in CUDA picked_trellis ([#1267](https://github.com/kindlingai/tessera/issues/1267)) ([1b6c17b](https://github.com/kindlingai/tessera/commit/1b6c17b98d8581f45b8fe8b78c9b86476af728d3))
* **device-linear:** fuse activation epilogue in MXFP8/INT4 GEMV and skip small F32 matmuls ([#1235](https://github.com/kindlingai/tessera/issues/1235)) ([78f01f8](https://github.com/kindlingai/tessera/commit/78f01f88704eb626b6576019d12ef3161684e961))
* **device-linear:** pipeline CUDA BF16 MMA prefill GEMM with ldmatrix and 64x128 tile ([#1269](https://github.com/kindlingai/tessera/issues/1269)) ([4b4e0dd](https://github.com/kindlingai/tessera/commit/4b4e0dd02244c5ab82741cf6a9f7274b3082ec5a))
* **device-rules:** native FP8 E4M3 MMA and 16B async staging in cuda_sunk ([#1276](https://github.com/kindlingai/tessera/issues/1276)) ([35be3e7](https://github.com/kindlingai/tessera/commit/35be3e78468364866c2238f1e62dffbb8198cc96))
* **device-rules:** optimize CUDA flash_sunk_cuda prefill tiling and async staging ([#1261](https://github.com/kindlingai/tessera/issues/1261)) ([822f345](https://github.com/kindlingai/tessera/commit/822f34532f1acdbab0131b76abb549f8a3d53132))
* **device-rules:** route CUDA multi-slot verify attention (M&lt;=64) to split-K decode kernel ([#1272](https://github.com/kindlingai/tessera/issues/1272)) ([ede2240](https://github.com/kindlingai/tessera/commit/ede224096674ea523006c762e36e3a734e4e881c))
* **engine:** compile a plan's kernels in parallel ([#1238](https://github.com/kindlingai/tessera/issues/1238)) ([049ec78](https://github.com/kindlingai/tessera/commit/049ec781ae8f6310d9ad55dc2aee2b8964ca8feb))
* **metal:** cache compiled kernels on disk ([#1270](https://github.com/kindlingai/tessera/issues/1270)) ([1f8ac95](https://github.com/kindlingai/tessera/commit/1f8ac9595ebf917e64d0a3aefcff29a659a78d40))
* **settings:** raise default own_rows threshold from 16 to 64 ([#1273](https://github.com/kindlingai/tessera/issues/1273)) ([7799edf](https://github.com/kindlingai/tessera/commit/7799edf46e7f7d50945fa1a04ab50025f97c9440))
* **speculate,serve:** warm M=5,7,12 decode plans, grow BatchDFlash KV, and allow k=0 with cond ([#1260](https://github.com/kindlingai/tessera/issues/1260)) ([f24ff73](https://github.com/kindlingai/tessera/commit/f24ff738524d2708d7e495980768f951b0394d4a))

## [0.4.11](https://github.com/kindlingai/tessera/compare/v0.4.10...v0.4.11) (2026-11-30)


### Features

* **bundle,serve:** add --weight-dtype mxfp8 load-time repacking ([#1199](https://github.com/kindlingai/tessera/issues/1199)) ([0826a9c](https://github.com/kindlingai/tessera/commit/0826a9ca9e6350c855d77a15e2872a238a3a17f5))
* **bundle:** discover and load GLM-5.3 vision sidecar checkpoints ([#1242](https://github.com/kindlingai/tessera/issues/1242)) ([c23dab0](https://github.com/kindlingai/tessera/commit/c23dab02e4f92860d118c03ce327256d19a881a1))
* **chat:** add multimodal image sentinel fallback ([#1233](https://github.com/kindlingai/tessera/issues/1233)) ([6c5136e](https://github.com/kindlingai/tessera/commit/6c5136e22807a2146e4ad23e3a64f832ab951088))
* **engine:** broadcast slot visual prompts across TP ranks ([#1226](https://github.com/kindlingai/tessera/issues/1226)) ([ba76e84](https://github.com/kindlingai/tessera/commit/ba76e84851d8ffd0190a9a092de067fabd278a43))
* **engine:** count only compiled kernels in build progress ([#1214](https://github.com/kindlingai/tessera/issues/1214)) ([a5f202d](https://github.com/kindlingai/tessera/commit/a5f202d7d823b239353cdec13a7deec76e7a846c))
* **install:** add a tessera command beside tesserax ([#1210](https://github.com/kindlingai/tessera/issues/1210)) ([0214159](https://github.com/kindlingai/tessera/commit/0214159e415d837d9b902031a107dd6a587b2520))
* **models:** add GLM-5.3 vision tower graph ([#1231](https://github.com/kindlingai/tessera/issues/1231)) ([18754a0](https://github.com/kindlingai/tessera/commit/18754a05b63e3017a26cb1f55314de1b37058f73))
* **models:** add multimodal visual splice ports to MLA ([#1229](https://github.com/kindlingai/tessera/issues/1229)) ([635eadc](https://github.com/kindlingai/tessera/commit/635eadc94f86a48220bf190ba655eb53e19079c7))
* **serve:** support image blocks on Anthropic /v1/messages ([#1243](https://github.com/kindlingai/tessera/issues/1243)) ([53f6f2e](https://github.com/kindlingai/tessera/commit/53f6f2eaa9ee99636c380ef2ac77e0abbb6b65d7))
* **serve:** wire GLM-5.3 VisionTower, sentinel rendering, and /v1/models metadata ([#1256](https://github.com/kindlingai/tessera/issues/1256)) ([5988f1e](https://github.com/kindlingai/tessera/commit/5988f1e01234ba59a05fde0fbdb64d7f6f8a5b85))
* **tasks:** add GLM-5.3 image processor and patch packer ([#1239](https://github.com/kindlingai/tessera/issues/1239)) ([75e0e77](https://github.com/kindlingai/tessera/commit/75e0e772bdf5e3976ddabc3e8f908d37c5b8c1e2))


### Bug Fixes

* **attention,device-rules:** cost portable group index by its traffic ([#1196](https://github.com/kindlingai/tessera/issues/1196)) ([c37e262](https://github.com/kindlingai/tessera/commit/c37e262fff59b4afc94eb2c80c1a64f6565f4935))
* **engine:** isolate KV prefix cache for visual prompts ([#1224](https://github.com/kindlingai/tessera/issues/1224)) ([45ec20b](https://github.com/kindlingai/tessera/commit/45ec20b4fee29828997624576804fab4de168272))
* **lower:** keep ranked plans single-zone and price peer GPU zones consistently ([#1189](https://github.com/kindlingai/tessera/issues/1189)) ([b590692](https://github.com/kindlingai/tessera/commit/b590692c6190ba24fc308e981d41a1a6ec98b557))
* **lower:** solve cover bottom-up to remove stack overflow on deep graphs ([#1088](https://github.com/kindlingai/tessera/issues/1088)) ([1877973](https://github.com/kindlingai/tessera/commit/1877973a9ba3dda5a8e48294588b8793252f4443))


### Performance

* **arx,run:** fuse AllReduce with adjacent AddRmsNorm into one_norm ([#1202](https://github.com/kindlingai/tessera/issues/1202)) ([da3718b](https://github.com/kindlingai/tessera/commit/da3718b579cced934c7c6aa422d9c03e6917bc86))
* **arx:** use single-lane inline tail for small all_gather and gather_rows ([#1225](https://github.com/kindlingai/tessera/issues/1225)) ([1b65845](https://github.com/kindlingai/tessera/commit/1b65845910b02b487958bceeb84992c6fa34ef02))
* **attention:** add vectorized CUDA conv_span_cuda kernel ([#1259](https://github.com/kindlingai/tessera/issues/1259)) ([be5a64a](https://github.com/kindlingai/tessera/commit/be5a64aec3d2dff3f6380b42d01093352e26d54a))
* **bundle:** quantize eligible MTP and DFlash draft lm_head weights to int4_g32 ([#1195](https://github.com/kindlingai/tessera/issues/1195)) ([1ba0bb9](https://github.com/kindlingai/tessera/commit/1ba0bb9d89b9fd648350c0ea8ec127a09d6bd9d9))
* **codegen:** add fast native HIP intrinsics for f16, e4m3, e2m1, and exp ([#1073](https://github.com/kindlingai/tessera/issues/1073)) ([dacdb1d](https://github.com/kindlingai/tessera/commit/dacdb1d8da22ef7cf956d9208425a6bec02f04d4))
* **comm,arx:** isolate proxy core, inline RDMA tail, and skip non-leader flag polls ([#1192](https://github.com/kindlingai/tessera/issues/1192)) ([6f52fd7](https://github.com/kindlingai/tessera/commit/6f52fd7b57daff54c954599372afd171645e0aef))
* **cuda,bundle:** support K%256 MXFP8 GEMV, MM, and MX8 ([#1257](https://github.com/kindlingai/tessera/issues/1257)) ([d0d9da2](https://github.com/kindlingai/tessera/commit/d0d9da27f2a5f39bd3054862b454efe46155c1bc))
* **cuda:** add TrellisMix picked trellis and Inkling-2 fusions ([#1206](https://github.com/kindlingai/tessera/issues/1206)) ([1a490c9](https://github.com/kindlingai/tessera/commit/1a490c961549ecc9e6604463ffd1df101cd39ce3))
* **device-linear:** add CUDA grouped Tensor-Core MoE prefill ([#1193](https://github.com/kindlingai/tessera/issues/1193)) ([664fa72](https://github.com/kindlingai/tessera/commit/664fa727b25ffa5e93e172bd5d9c1baaafb31598))
* **device-linear:** add fused split-K to fast_mm_mxfp8_multi ([#1245](https://github.com/kindlingai/tessera/issues/1245)) ([daa46be](https://github.com/kindlingai/tessera/commit/daa46be2a6ef38d6dcaead152acf72020bc74302))
* **device-linear:** fuse sibling MXFP8 projections sharing one activation ([#1222](https://github.com/kindlingai/tessera/issues/1222)) ([d236c45](https://github.com/kindlingai/tessera/commit/d236c45d7f1f21c3c884c7c225e8eabc76539575))
* **device-linear:** fuse softcap and softcapped SwiGLU in CUDA picked_trellis ([#1253](https://github.com/kindlingai/tessera/issues/1253)) ([f7c485e](https://github.com/kindlingai/tessera/commit/f7c485ec0ee9f6a4357deee0aa5daa7cbec0d3e5))
* **device-linear:** fuse split-K MXFP8 reduction and drop L2 evict on unaligned chunks ([#1186](https://github.com/kindlingai/tessera/issues/1186)) ([cef97dd](https://github.com/kindlingai/tessera/commit/cef97dda8c0d19cda46c90a96a155be231f08ea4))
* **device-linear:** stream int4_g32 GEMM with fg_ld_nc4 512-K chunks and r8 split ([#1200](https://github.com/kindlingai/tessera/issues/1200)) ([2cffbcb](https://github.com/kindlingai/tessera/commit/2cffbcbe888804ebcfebf3d53e85fdfa986cc941))
* **device-linear:** support K multiples of 512 in fast_gemv_mxfp8 ([#1198](https://github.com/kindlingai/tessera/issues/1198)) ([a678ad5](https://github.com/kindlingai/tessera/commit/a678ad50c06784888a4437a231c0b69d0ccb9e7b))
* **device-rules:** add CUDA BF16 MMA flash_sunk_cuda ragged prefill ([#1246](https://github.com/kindlingai/tessera/issues/1246)) ([4484f2c](https://github.com/kindlingai/tessera/commit/4484f2c3c66e533b28ab0ee8ddf2799033d08098))
* **device-rules:** add fp8 kv and shared-kv verify to decode attention ([#1258](https://github.com/kindlingai/tessera/issues/1258)) ([72d3c66](https://github.com/kindlingai/tessera/commit/72d3c66c763a08e6bd72235bbe6ce481da481500))
* **device-rules:** add fused wave32 ROCm dual-RMS concat and cross-pass gate kernels ([#1074](https://github.com/kindlingai/tessera/issues/1074)) ([04ba79d](https://github.com/kindlingai/tessera/commit/04ba79dce92055f92e07bccf4615a7d6539798a0))
* **graph,models:** shard GDN (DeltaNet) across TP ranks ([#1197](https://github.com/kindlingai/tessera/issues/1197)) ([5eb6dca](https://github.com/kindlingai/tessera/commit/5eb6dca8c66556e9b081f1921c1674ca96585d9f))
* **metal-linear:** fuse small-M K-concat RMS-norm matmul in tiled_metal ([#1216](https://github.com/kindlingai/tessera/issues/1216)) ([40724cc](https://github.com/kindlingai/tessera/commit/40724cc2d92d1ee8f7d93f0aad9af6eda800ade1))
* **rocm-linear:** add expert-grouped multi-row picked trellis decode kernel ([#1089](https://github.com/kindlingai/tessera/issues/1089)) ([1d9636b](https://github.com/kindlingai/tessera/commit/1d9636b64a7908eac3f7d3b0dcb8fdc323feed4a))
* **rocm-linear:** fuse softcap and softcapped SwiGLU join into picked trellis MoE ([#1072](https://github.com/kindlingai/tessera/issues/1072)) ([b211662](https://github.com/kindlingai/tessera/commit/b211662fa80d50f42280a57164978d10cc24f750))
* **rocm-linear:** pre-rotate picked trellis prefill inputs and ping-pong wtiles ([#1075](https://github.com/kindlingai/tessera/issues/1075)) ([ec738ea](https://github.com/kindlingai/tessera/commit/ec738ea86dbdc578ebf20418cedcd72cb0e6f7f9))
* **rocm-linear:** split-K decode, BM=128 prefill, GEMV occupancy and sunk spill fixes ([#1240](https://github.com/kindlingai/tessera/issues/1240)) ([7668803](https://github.com/kindlingai/tessera/commit/7668803986a30c9e059035251b39962a22178dc6))
* **speculate:** enable DFlash confidence priors and calibrate dual selector ([#1230](https://github.com/kindlingai/tessera/issues/1230)) ([1d94866](https://github.com/kindlingai/tessera/commit/1d94866ad71bda4ebaf1dd5147a123af65bcf8a2))
* **speculate:** keep live dual taps on GPU for DFlash and MTP chaining ([#1241](https://github.com/kindlingai/tessera/issues/1241)) ([beb847b](https://github.com/kindlingai/tessera/commit/beb847bcc38e1cb4bde25533f40f54afff417ac9))

## [0.4.10](https://github.com/kindlingai/tessera/compare/v0.4.9...v0.4.10) (2026-11-29)


### Features

* **engine:** show kernel compile progress while building plans ([#1176](https://github.com/kindlingai/tessera/issues/1176)) ([26d3865](https://github.com/kindlingai/tessera/commit/26d38653e10a89b4d8c8987aa114378d2b237fb1))
* **models:** shard rotated DFlash/DFlash2 linear weights across TP ranks ([#1180](https://github.com/kindlingai/tessera/issues/1180)) ([bd997e8](https://github.com/kindlingai/tessera/commit/bd997e866f7fcf0ae9bbed975029092b7d9f8f06))
* **qwen4_exp:** shard GatedDeltaNet projections and conv1d across TP ranks ([#1181](https://github.com/kindlingai/tessera/issues/1181)) ([aa9353e](https://github.com/kindlingai/tessera/commit/aa9353e6e3ea590523331b353f692d9198c94900))


### Bug Fixes

* **cli:** keep progress lines separate and show the router step ([#1177](https://github.com/kindlingai/tessera/issues/1177)) ([db80f8a](https://github.com/kindlingai/tessera/commit/db80f8adb1b4e0c711ce93c37644e77e498a42d3))
* **gpukit:** search CUDA_HOME and toolkit target folders for NVRTC ([#1173](https://github.com/kindlingai/tessera/issues/1173)) ([81c906e](https://github.com/kindlingai/tessera/commit/81c906e421fbd73e065f9baf0719b1318ffdc1f5))


### Performance

* **cli:** skip plan warming for one-shot model loads ([#1175](https://github.com/kindlingai/tessera/issues/1175)) ([f0aa145](https://github.com/kindlingai/tessera/commit/f0aa1457a89a7d660dda3dacf4e174d326b8e27c))
* **comm,arx:** keep decode proxy awake and drop unused sys fences ([#1183](https://github.com/kindlingai/tessera/issues/1183)) ([56945a3](https://github.com/kindlingai/tessera/commit/56945a38c66d947d37f4031813f0360c7ca8f2e8))
* **device-linear:** fuse split-K trellis reduction into dtr kernels ([#1184](https://github.com/kindlingai/tessera/issues/1184)) ([8f5876c](https://github.com/kindlingai/tessera/commit/8f5876c17a824ee3a601676d060a8c8617358bde))
* **device-linear:** raise MXFP8 r8 launch bounds from 4 to 5 CTAs/SM ([#1165](https://github.com/kindlingai/tessera/issues/1165)) ([a05b074](https://github.com/kindlingai/tessera/commit/a05b0747e003cbece0dcb7e88ad14f1731291097))
* **glm53-moe:** prefetch router weights with L2 eviction and redux top-k ([#1182](https://github.com/kindlingai/tessera/issues/1182)) ([de01215](https://github.com/kindlingai/tessera/commit/de01215d9201273c463105472f6ca9c0f218c62b))
* **graph:** allow Op::Mean over non-owned axes under own_rows ([#1171](https://github.com/kindlingai/tessera/issues/1171)) ([f14fc39](https://github.com/kindlingai/tessera/commit/f14fc39568ba9863315eddac08c32e1005248e5e))
* **kernels:** tile unaligned contiguous strided views across 4x32 lanes ([#1185](https://github.com/kindlingai/tessera/issues/1185)) ([d06f944](https://github.com/kindlingai/tessera/commit/d06f94474d89fb2457e443268f82a11377ab4c92))
* **metal-linear:** fuse small-M dual-projection residual gate in tiled_metal ([#1179](https://github.com/kindlingai/tessera/issues/1179)) ([6fdbe9f](https://github.com/kindlingai/tessera/commit/6fdbe9f497436a835003b4d0f5aafc1bdd8d70c4))
* **rocm-linear:** fuse sigmoid-mul and sigmoid/tanh epilogues in rocm_gemv and rocm_mm ([#1168](https://github.com/kindlingai/tessera/issues/1168)) ([1b6fdd3](https://github.com/kindlingai/tessera/commit/1b6fdd3021eb8974bc346428bab2d4d9f335f497))
* **rocm-linear:** use native wmma_bf16 and double-buffered swizzled LDS in rocm_mm_bf16 ([#1068](https://github.com/kindlingai/tessera/issues/1068)) ([ac92728](https://github.com/kindlingai/tessera/commit/ac92728023dd2986a62a93ff12c7864cf4555839))
* **sim:** add calibrated Radeon 8060S gfx1151 chip profile and ROCm generic fit ([#1070](https://github.com/kindlingai/tessera/issues/1070)) ([2d7d11f](https://github.com/kindlingai/tessera/commit/2d7d11fa22695af1e7c6ba7190f4e1e0e9480f2a))

## [0.4.9](https://github.com/kindlingai/tessera/compare/v0.4.8...v0.4.9) (2026-11-29)


### Features

* **cli:** route model requests through the model catalog ([#1158](https://github.com/kindlingai/tessera/issues/1158)) ([b8d0133](https://github.com/kindlingai/tessera/commit/b8d013361cf67a3e38fb80e2bcde28e2713db33f))


### Bug Fixes

* **checkpoint:** harden pickle, zip, GGUF layout, and chat template loading ([#1161](https://github.com/kindlingai/tessera/issues/1161)) ([b43d3de](https://github.com/kindlingai/tessera/commit/b43d3dee3365a60241fb56b93e8298d9a79af374))
* **cli:** refuse a picked command without a terminal unless --yes ([#1156](https://github.com/kindlingai/tessera/issues/1156)) ([897d5d3](https://github.com/kindlingai/tessera/commit/897d5d38c7061293a2c9815240e4398dea522687))


### Performance

* **attention:** fuse DFlash2 grouped causal convolution into one kernel ([#1153](https://github.com/kindlingai/tessera/issues/1153)) ([f4f4004](https://github.com/kindlingai/tessera/commit/f4f4004a13517cb7bc5b4b3de892d57cb8001a0d))
* **device-rules:** add ROCm WMMA flash_sunk_rocm prefill attention with fused rel_proj ([#1063](https://github.com/kindlingai/tessera/issues/1063)) ([406c441](https://github.com/kindlingai/tessera/commit/406c441ba22e68940f5686f1dc3d884ed657c459))
* **engine:** adopt exact-tail slots in place for stateful prefix reuse ([#1164](https://github.com/kindlingai/tessera/issues/1164)) ([f2d2137](https://github.com/kindlingai/tessera/commit/f2d2137a84d76d9e297dbf66a9b92101128822aa))
* **metal-linear:** add Split-K to block_metal MMA decode ([#1162](https://github.com/kindlingai/tessera/issues/1162)) ([3d0b5de](https://github.com/kindlingai/tessera/commit/3d0b5deaeeb0d4908864e2ac3a90c66f8c4eba25))
* **rocm-linear:** add grouped-expert ROCm WMMA prefill for picked trellis MoE ([#1062](https://github.com/kindlingai/tessera/issues/1062)) ([39e0689](https://github.com/kindlingai/tessera/commit/39e0689cea2b1b7b8d682fa55fa4f5f44396fa2c))

## [0.4.8](https://github.com/kindlingai/tessera/compare/v0.4.7...v0.4.8) (2026-11-29)


### Features

* **cli:** add a machine command that the default model can call ([#1115](https://github.com/kindlingai/tessera/issues/1115)) ([d273f1d](https://github.com/kindlingai/tessera/commit/d273f1de03f5adda68a85f6e4c7ddc04260ddaf9))
* **cli:** let the default mode set knobs such as TESSERA_PROFILE ([#1112](https://github.com/kindlingai/tessera/issues/1112)) ([5baa312](https://github.com/kindlingai/tessera/commit/5baa312e050b79094c668494cc59ec44060cb7f0))
* **hy4:** native vision tower, 3D adjacent M-RoPE, and OpenAI image_url support ([#1105](https://github.com/kindlingai/tessera/issues/1105)) ([6025af3](https://github.com/kindlingai/tessera/commit/6025af3a07799edbef40f57df02604b69796d247))
* **moe:** support static 2D TP x EP sharding via --moe tp&lt;n&gt; ([#1126](https://github.com/kindlingai/tessera/issues/1126)) ([cdb49cf](https://github.com/kindlingai/tessera/commit/cdb49cf50b358709d0c04ed99969570cc4a6e96c))


### Bug Fixes

* **graph:** shard attention and shared MLP cleanly across TP ranks ([#1125](https://github.com/kindlingai/tessera/issues/1125)) ([295d1c8](https://github.com/kindlingai/tessera/commit/295d1c83c3848e686ba07bd9b18c0b3ac15cd980))
* **metal-attention:** store peeked state in Metal delta and conv kernels ([#1118](https://github.com/kindlingai/tessera/issues/1118)) ([fea85da](https://github.com/kindlingai/tessera/commit/fea85da7bdc834cf2c34fd2ba513743887cd77b9))
* **speculate:** stream dflash and mtp taps per prefill chunk in solo dual mode ([#1135](https://github.com/kindlingai/tessera/issues/1135)) ([554637f](https://github.com/kindlingai/tessera/commit/554637f9829e947e1474ed71ca780050cbe2dac9))


### Performance

* **arx:** single-lane and single-CTA fast path for small decode sums ([#1127](https://github.com/kindlingai/tessera/issues/1127)) ([47e715b](https://github.com/kindlingai/tessera/commit/47e715b83a47e2944152eab95e9335451629493f))
* **device-linear:** add multi-row ROCm BF16 GEMV and narrow-N split-K ([#1054](https://github.com/kindlingai/tessera/issues/1054)) ([37f775e](https://github.com/kindlingai/tessera/commit/37f775e51b6d1811daca076f3c97992aecf9904f))
* **device-linear:** avoid redundant split-K on wide decode mxfp8 matmuls ([#1130](https://github.com/kindlingai/tessera/issues/1130)) ([828c9b5](https://github.com/kindlingai/tessera/commit/828c9b5864c43f6c5ca65b8d06a1ff786875817c))
* **device-linear:** coalesce 512B/row BF16 small-batch matmul with L2 evict_first ([#1137](https://github.com/kindlingai/tessera/issues/1137)) ([0296125](https://github.com/kindlingai/tessera/commit/0296125c1aa631628d545b54430f6d79f3185de8))
* **device-linear:** coalesce BF16 stacked lanes and use evict_first in stacked wide ([#1142](https://github.com/kindlingai/tessera/issues/1142)) ([77dd632](https://github.com/kindlingai/tessera/commit/77dd6325bcc2709a1ff13e4f9a241d2de17e05ae))
* **device-linear:** keep split-K on deep-K decode trellis matmuls ([#1144](https://github.com/kindlingai/tessera/issues/1144)) ([7cf45df](https://github.com/kindlingai/tessera/commit/7cf45dffcf8eb64f7ab48b0fa726012b911f8a7c))
* **device-linear:** skip redundant split-K on wide decode trellis matmuls ([#1141](https://github.com/kindlingai/tessera/issues/1141)) ([cd2b55e](https://github.com/kindlingai/tessera/commit/cd2b55e2556d90230d57e8c5ca37c5f8c6492c73))
* **device-linear:** spread MXFP8 chunk-tail loads across all four warps ([#1139](https://github.com/kindlingai/tessera/issues/1139)) ([4f03d96](https://github.com/kindlingai/tessera/commit/4f03d96b2cac0d20bbf5c9edfc8343c2bd59dac5))
* **device-linear:** unlock fast_mm_bf16 for arbitrary N &gt;= 1 ([#1122](https://github.com/kindlingai/tessera/issues/1122)) ([04f8b29](https://github.com/kindlingai/tessera/commit/04f8b2909337575b1dae2273889b49db6952570a))
* **device-rules:** add fused ROCm attn_res depth-attention kernel ([#1060](https://github.com/kindlingai/tessera/issues/1060)) ([5db28b7](https://github.com/kindlingai/tessera/commit/5db28b7f12a165012201711da9c88b05e79281bd))
* **device-rules:** add split-K GQA-shared ROCm decode attention with fused rel_proj ([#1059](https://github.com/kindlingai/tessera/issues/1059)) ([eea9a4f](https://github.com/kindlingai/tessera/commit/eea9a4f754f73dd425775cc891b5c589c5bffc9c))
* **dflash:** online EKF step-cost and batch adaptive draft allocation ([#1102](https://github.com/kindlingai/tessera/issues/1102)) ([ce12d19](https://github.com/kindlingai/tessera/commit/ce12d1989d1149ba732eb926818f1b159cad6d7b))
* **engine,serve:** raise context_bucket floor to 2048 and warm adaptive decode widths ([#1151](https://github.com/kindlingai/tessera/issues/1151)) ([ecfda97](https://github.com/kindlingai/tessera/commit/ecfda97ae81a34f63776d9d63c9d150e7f07b079))
* **engine:** cache prefill head preference and share tapped plans ([#1109](https://github.com/kindlingai/tessera/issues/1109)) ([616539f](https://github.com/kindlingai/tessera/commit/616539faa4e7d1fa79e803d396571461adce1e5a))
* **engine:** parallelize PleStore miss reads and profile engine: ple ([#1124](https://github.com/kindlingai/tessera/issues/1124)) ([70e73bb](https://github.com/kindlingai/tessera/commit/70e73bb74cbf13bbdff56acde7e0900baa7b8030))
* **glm53-moe:** cap TP ns2 at 16/12 to avoid L2 gpart pressure at M=5..8 ([#1132](https://github.com/kindlingai/tessera/issues/1132)) ([705dc07](https://github.com/kindlingai/tessera/commit/705dc0766fa48082cbbd8f2fd3d22a7e24d31a48))
* **glm53-moe:** eliminate register spill in 8-row decode router ([#1143](https://github.com/kindlingai/tessera/issues/1143)) ([de14209](https://github.com/kindlingai/tessera/commit/de142090dedf7183be52f61f9c9a2e5426bdd596))
* **glm53-moe:** extend route_gemv to 8 rows and scale fc1/fc2 splits for TP ([#1129](https://github.com/kindlingai/tessera/issues/1129)) ([f2fafee](https://github.com/kindlingai/tessera/commit/f2fafeee7be8a0a6ecc30c7785ff8f3097e9ffbe))
* **gpukit,serve:** cache native CUDA CUBINs on disk and add --kernel-cache flag ([#1148](https://github.com/kindlingai/tessera/issues/1148)) ([f05ac5a](https://github.com/kindlingai/tessera/commit/f05ac5a1614be16d5d6b1d8e5fb738c4771f4ad7))
* **kernels:** coalesced warp-per-chunk peaks_chunk for wide argmax and top-k ([#1136](https://github.com/kindlingai/tessera/issues/1136)) ([4e7df28](https://github.com/kindlingai/tessera/commit/4e7df2813add85821fd8e8bdaf4e4fa263ff6362))
* **kernels:** enable lane_softmax and block_softmax on CUDA ([#1121](https://github.com/kindlingai/tessera/issues/1121)) ([b61bf3d](https://github.com/kindlingai/tessera/commit/b61bf3dfb630763e552be0134cfb435d33aafcc6))
* **lower,linear:** fuse EP-sharded rotated trellis MoE ([#1123](https://github.com/kindlingai/tessera/issues/1123)) ([d6222a4](https://github.com/kindlingai/tessera/commit/d6222a40b785496cd805026eb0e0eeff375cbb3b))
* **metal-linear:** add 16x32 small-M MMA tile in mm_metal ([#1149](https://github.com/kindlingai/tessera/issues/1149)) ([edca969](https://github.com/kindlingai/tessera/commit/edca96918251e1d05e6429ed40d58f9faa0e19cd))
* **metal-linear:** add 8x64x64 small-M BF16 MMA tile in tiled_metal ([#1147](https://github.com/kindlingai/tessera/issues/1147)) ([7b7071d](https://github.com/kindlingai/tessera/commit/7b7071d175994ab42d06e1bee3875ebf9a692656))
* **metal-linear:** add expert-grouped multi-row picked trellis decode ([#1138](https://github.com/kindlingai/tessera/issues/1138)) ([8fd4b5d](https://github.com/kindlingai/tessera/commit/8fd4b5d8c65e8465f22655467a22b41ec8cf1c57))
* **metal-linear:** extend lanes_metal to multi-row decode (m=2..8) ([#1145](https://github.com/kindlingai/tessera/issues/1145)) ([5833b51](https://github.com/kindlingai/tessera/commit/5833b5101d84127a9bd00465d6ec652fa5acc27d))
* **metal-linear:** pipeline and transpose picked trellis Metal prefill MMA ([#1108](https://github.com/kindlingai/tessera/issues/1108)) ([59a9f93](https://github.com/kindlingai/tessera/commit/59a9f9344a039f000ec58879fbb362679f2863c8))
* **run-device:** O(1) cached-plan switch when held buffer generation matches ([#1133](https://github.com/kindlingai/tessera/issues/1133)) ([30429b7](https://github.com/kindlingai/tessera/commit/30429b792ad3d74b77b90edfd885fe5b87444c7b))
* **trellis:** use L2::evict_first for streaming decode weight loads ([#1140](https://github.com/kindlingai/tessera/issues/1140)) ([ca0fb06](https://github.com/kindlingai/tessera/commit/ca0fb06841225c89f4226c32f64dc2c366221afa))

## [0.4.7](https://github.com/kindlingai/tessera/compare/v0.4.6...v0.4.7) (2026-11-29)


### Features

* **attention,kv,run:** enable TIER_HOST for non-sparse GQA and codegen attention ([#1079](https://github.com/kindlingai/tessera/issues/1079)) ([acdf19b](https://github.com/kindlingai/tessera/commit/acdf19bf0e1e296566b961ae4e9262488dafe75d))
* **cli,settings:** export env vars in tesserax --cli-json ([#1056](https://github.com/kindlingai/tessera/issues/1056)) ([13b5227](https://github.com/kindlingai/tessera/commit/13b52273fe494eee210ca4a3dc9258f1efd01dd7))
* **cli:** list supported models and tested weights ([#1043](https://github.com/kindlingai/tessera/issues/1043)) ([87423bd](https://github.com/kindlingai/tessera/commit/87423bd36ac2ac9a2f13bebc7b7b5a6d8104865f))
* **engine,bundle,hy4:** multi-table per-row-scaled PLE/Engram store and runnable Hy4-flash ([#1067](https://github.com/kindlingai/tessera/issues/1067)) ([94c3f02](https://github.com/kindlingai/tessera/commit/94c3f02218736eb40ac9228764d0f5e07ce5f072))
* **engine,serve:** add Metal MTP cost model and confidence-seeded adaptive SpecLen ([#992](https://github.com/kindlingai/tessera/issues/992)) ([a672c86](https://github.com/kindlingai/tessera/commit/a672c86158204cd2d5ffd4fe1674e50ca591feb3))
* **hy4:** add 4-token compressed group DSA sparse indexer ([#1094](https://github.com/kindlingai/tessera/issues/1094)) ([f921fe4](https://github.com/kindlingai/tessera/commit/f921fe4862118926ec3dd557ebf34c7e95572b45))


### Bug Fixes

* **bundle:** support inkling2 chat template tojson kwargs and tool-call parsing ([#1047](https://github.com/kindlingai/tessera/issues/1047)) ([d0d30c2](https://github.com/kindlingai/tessera/commit/d0d30c24eb5d2cac7f018122f397cb6373f84547))
* **chat:** close open think block when enable_thinking is false ([#1098](https://github.com/kindlingai/tessera/issues/1098)) ([f776c47](https://github.com/kindlingai/tessera/commit/f776c47a1aab646d3396b764970ab70a8aa7c973))
* **lower:** load heavy weights as bf16 on the host ([#1087](https://github.com/kindlingai/tessera/issues/1087)) ([925903e](https://github.com/kindlingai/tessera/commit/925903ee8fedb37079d82f589a80696df1ababcd))
* **serve:** boot by default when lowering falls off the fast path ([#1103](https://github.com/kindlingai/tessera/issues/1103)) ([9188239](https://github.com/kindlingai/tessera/commit/918823992c62f280d0075334cc0d9b5ec95a0691))
* **serve:** name worker threads and fail fast with 500 on worker panic ([#1039](https://github.com/kindlingai/tessera/issues/1039)) ([1d2e2ee](https://github.com/kindlingai/tessera/commit/1d2e2ee5ccaa6e08a8e4bdcded410ec262f0f42e))
* **serve:** report boot sub-phases and log ready state ([#1038](https://github.com/kindlingai/tessera/issues/1038)) ([6ba03c8](https://github.com/kindlingai/tessera/commit/6ba03c883a961f0d257c326c9972b92c18c9e99d))


### Performance

* **arx:** overlap local-rank copy with RDMA wait in gather and allgather ([#1052](https://github.com/kindlingai/tessera/issues/1052)) ([26fda02](https://github.com/kindlingai/tessera/commit/26fda02cff0faa524fd93fcadae90ec185b912f9))
* **attend:** pipeline MXFP8 Lightning Indexer and remove BF16 spill ([#1097](https://github.com/kindlingai/tessera/issues/1097)) ([9efbbc6](https://github.com/kindlingai/tessera/commit/9efbbc6d9228361fc7ceb3969ae60eafd5ed7480))
* **bundle:** stream Thinc msgpack models zero-copy, eliminate weight clones, and use fastmod in spaCy ([#1020](https://github.com/kindlingai/tessera/issues/1020)) ([ebe747b](https://github.com/kindlingai/tessera/commit/ebe747bdb160060aeed0d67f71f43f440965af4e))
* **device-grid:** pipeline P2P gather_rows and reduce_scatter over shift ring ([#1057](https://github.com/kindlingai/tessera/issues/1057)) ([ff2cc76](https://github.com/kindlingai/tessera/commit/ff2cc7685de8792a4deea0feb2ae4e2d5474005e))
* **device-linear:** add native ROCm picked trellis MoE kernel for uniform and mixed pmcgx ([#1048](https://github.com/kindlingai/tessera/issues/1048)) ([ef4fba0](https://github.com/kindlingai/tessera/commit/ef4fba0ecf8e9b0b33b371b6bccbf55c15e64a17))
* **device-linear:** coalesce small-batch MXFP8 loads with evict-first and SM120 mma_mx8 ([#1045](https://github.com/kindlingai/tessera/issues/1045)) ([a02d426](https://github.com/kindlingai/tessera/commit/a02d426295671f660013d455a4ab3be84f723bc9))
* **dflash:** batch drafter.run_taps across active slots in BatchDFlash ([#1078](https://github.com/kindlingai/tessera/issues/1078)) ([7549d74](https://github.com/kindlingai/tessera/commit/7549d749f7b5712f8805825fcda4854a45942ec3))
* **engine:** skip MTP head and FFN on non-final prefill chunks ([#1071](https://github.com/kindlingai/tessera/issues/1071)) ([81b92d3](https://github.com/kindlingai/tessera/commit/81b92d391405681441de1d8e19a9f586de854cdb))
* **glm53-moe:** add low-smem glm53_route_gemv for 1..4 row decode ([#1050](https://github.com/kindlingai/tessera/issues/1050)) ([9ac767d](https://github.com/kindlingai/tessera/commit/9ac767d84e94bd1ad349e8e2e674052466901863))
* **metal-attention:** add FlashDecoding batched-query GQA=6 MMA decode ([#986](https://github.com/kindlingai/tessera/issues/986)) ([c89fe6a](https://github.com/kindlingai/tessera/commit/c89fe6a95ce7afed7e3608e607ccb13383e9b88b))
* **metal-linear:** fuse dual-projection residual gate in TiledMetalGate2 ([#1051](https://github.com/kindlingai/tessera/issues/1051)) ([965be10](https://github.com/kindlingai/tessera/commit/965be1076b82b7f7874b038f6a1f32025daf92fa))
* **metal-linear:** fuse K-concat and K-concat RMS matmul in TiledMetalCat ([#1065](https://github.com/kindlingai/tessera/issues/1065)) ([e24e3c9](https://github.com/kindlingai/tessera/commit/e24e3c997d5466258d8c1b7acd2ee3f008b6ed30))

## [0.4.6](https://github.com/kindlingai/tessera/compare/v0.4.5...v0.4.6) (2026-11-29)


### Features

* add Qwen3-VL-Embedding models, bundle and embedding requests ([#930](https://github.com/kindlingai/tessera/issues/930)) ([3702156](https://github.com/kindlingai/tessera/commit/3702156da5444b731e8e874ff26cd2fffe5fbf0c))
* **bundle:** register granite dense decoder architecture ([#846](https://github.com/kindlingai/tessera/issues/846)) ([b221b75](https://github.com/kindlingai/tessera/commit/b221b759208a3d10474785cf183dcef6581f869c))
* **checkpoint:** support BF16 tensors in GGUF reader ([#890](https://github.com/kindlingai/tessera/issues/890)) ([3a8d4c6](https://github.com/kindlingai/tessera/commit/3a8d4c61a87a481d23acd3a80fa2eb07684b5d19))
* **checkpoint:** support EXLR8 v4 group-quantized and split-manifest weights ([#878](https://github.com/kindlingai/tessera/issues/878)) ([dd1c920](https://github.com/kindlingai/tessera/commit/dd1c9208525fa1968f443da554ca33e2c0a879fe))
* **checkpoint:** support NVIDIA ModelOpt NVFP4 and mixed-precision weights ([#876](https://github.com/kindlingai/tessera/issues/876)) ([6e33b87](https://github.com/kindlingai/tessera/commit/6e33b8736ffe9e18fbaed5e5bf4e53003529718b))
* **cli:** add offline CUDA kernel verifier and pinpoint WASM offer errors ([#807](https://github.com/kindlingai/tessera/issues/807)) ([d13c1f8](https://github.com/kindlingai/tessera/commit/d13c1f82c3a34d49a737613a0c7b8c4d935fda1d))
* **cli:** export the command tree as cli.json ([#816](https://github.com/kindlingai/tessera/issues/816)) ([cb161c1](https://github.com/kindlingai/tessera/commit/cb161c104baecac6d5059220733e35668224b9f3))
* **device-linear,device,linear:** add native bf16 activation outputs and epilogue inputs ([#845](https://github.com/kindlingai/tessera/issues/845)) ([106141e](https://github.com/kindlingai/tessera/commit/106141e2693f42b1891b3615abdc3ae7cffea478))
* **device-linear:** add CUDA bf64/bf128, trellis prefill split-K, and ViT epilogues ([#971](https://github.com/kindlingai/tessera/issues/971)) ([4b578a4](https://github.com/kindlingai/tessera/commit/4b578a4231dcdc19fe7c473e199d6e401ab9911a))
* **device,kernels,linear:** add native bf16 edges to attention, indexer, and row kernels ([#858](https://github.com/kindlingai/tessera/issues/858)) ([ea1787d](https://github.com/kindlingai/tessera/commit/ea1787d57ce397c29bd2e526d4f1886ac804d4bb))
* **engine:** hand finished profiles to a sink ([#791](https://github.com/kindlingai/tessera/issues/791)) ([53ca014](https://github.com/kindlingai/tessera/commit/53ca014877772b9c7a9b37e80bb373fae32fefad))
* **engine:** lower an engine's graph under another recipe ([#790](https://github.com/kindlingai/tessera/issues/790)) ([afed45d](https://github.com/kindlingai/tessera/commit/afed45dfe0ec7a930c39ea74d721a115b504eebb))
* **gpukit,settings:** enable Metal pins, GPU addresses, and host registration ([#1026](https://github.com/kindlingai/tessera/issues/1026)) ([37249e5](https://github.com/kindlingai/tessera/commit/37249e5ee328f174b1b1701382d9c9bda6ce610a))
* **gpukit:** implement Device::pin, unpin, and unified on Metal ([#884](https://github.com/kindlingai/tessera/issues/884)) ([be864ba](https://github.com/kindlingai/tessera/commit/be864ba2fb1c82c2ed6f9b76631b2d4bb2b6abeb))
* **ir:** add exact GELU, packed attention, M-RoPE and their kernels ([#912](https://github.com/kindlingai/tessera/issues/912)) ([1a43a2a](https://github.com/kindlingai/tessera/commit/1a43a2ab8af6c1a2ec5f7780ac25b32aebbd89d8))
* **kv,lower,run,engine:** dynamically grow and shrink paged KV pools on Metal ([#989](https://github.com/kindlingai/tessera/issues/989)) ([9224656](https://github.com/kindlingai/tessera/commit/9224656bce7662fe2d436e01d5ba5a1f6f662d9e))
* **kv,run,engine:** reuse partial tail KV pages with copy-on-write ([#1013](https://github.com/kindlingai/tessera/issues/1013)) ([f5326e1](https://github.com/kindlingai/tessera/commit/f5326e1708dd508f83c24408d49ef603effcb7d3))
* **kv,run,engine:** share one host KV pool between a box's ranks ([#880](https://github.com/kindlingai/tessera/issues/880)) ([0a5bded](https://github.com/kindlingai/tessera/commit/0a5bded5c683a8f6d073774fabdb299513a13c7d))
* **lower,device-linear,device:** unify scoped dtype pins and add native bf16 activation inputs ([#839](https://github.com/kindlingai/tessera/issues/839)) ([464f401](https://github.com/kindlingai/tessera/commit/464f4010086c3756b05df4b3da7e153bea72d29d))
* **lower,device-linear:** add native mxfp8 activation edges ([#873](https://github.com/kindlingai/tessera/issues/873)) ([a5eb376](https://github.com/kindlingai/tessera/commit/a5eb37670c5b0fabd9441ffcbd771d19c59a2658))
* **lower:** add shape knobs across kernels and recipes ([#824](https://github.com/kindlingai/tessera/issues/824)) ([879662b](https://github.com/kindlingai/tessera/commit/879662b19cb4d0cfec0baab26ebc20ae071708bf))
* **lower:** pin forms and wire dtypes per graph region ([#802](https://github.com/kindlingai/tessera/issues/802)) ([d53d8d1](https://github.com/kindlingai/tessera/commit/d53d8d1007e81c8421c3a5a9c3d78d918d1c3be6))
* **lower:** report the rules and costed ways at each node ([#789](https://github.com/kindlingai/tessera/issues/789)) ([d3b7116](https://github.com/kindlingai/tessera/commit/d3b711680a19de2b3de09f3a740e7f59c402e1c7))
* **lower:** scope kernel choices to graph regions ([#788](https://github.com/kindlingai/tessera/issues/788)) ([c3a8611](https://github.com/kindlingai/tessera/commit/c3a8611c19301ce7602b15474a643c7714ace37d))
* **models,linear:** add Inkling-2-Mini mixed-width exlr8 support and Metal optimizations ([#832](https://github.com/kindlingai/tessera/issues/832)) ([a623572](https://github.com/kindlingai/tessera/commit/a623572a21018cc3cade7cbc1f471f9779262caa))
* **profile:** attribute entries and sites, auto-flush asks, and key memo on source ([#812](https://github.com/kindlingai/tessera/issues/812)) ([be6788c](https://github.com/kindlingai/tessera/commit/be6788c7e5733a3626199dfd8ba1462461df02f4))
* **publish:** add an install script for tesserax ([#1024](https://github.com/kindlingai/tessera/issues/1024)) ([365ab90](https://github.com/kindlingai/tessera/commit/365ab90021626c3c128a9f24d2c443504020c452))
* **publish:** fail CI on pub items that no workspace crate uses ([#823](https://github.com/kindlingai/tessera/issues/823)) ([5118cb5](https://github.com/kindlingai/tessera/commit/5118cb52fc12d5ac8e8e16732a2c8c523d4b0dcd))
* **run:** collect TS_MARK regions from normal kernels in TESSERA_PROFILE ([#1040](https://github.com/kindlingai/tessera/issues/1040)) ([11ad86a](https://github.com/kindlingai/tessera/commit/11ad86a65bb53aeed0ff5d49e67258b02ae0ff4f))
* **run:** let the plan schedule host copies beside compute ([#827](https://github.com/kindlingai/tessera/issues/827)) ([76d5c60](https://github.com/kindlingai/tessera/commit/76d5c6068b2aff4cf00fcb76e4feaeffd0b1a61b))
* **run:** stage cold experts for launches that read every expert ([#835](https://github.com/kindlingai/tessera/issues/835)) ([53c3ccd](https://github.com/kindlingai/tessera/commit/53c3ccde829fe7d062fca71d865146b53d71f835))
* **run:** time pager copy steps in profiles ([#844](https://github.com/kindlingai/tessera/issues/844)) ([b67f7c3](https://github.com/kindlingai/tessera/commit/b67f7c35d7dfd13e31629e029b5fd344ed4cb3ae))
* **serve:** stream tool call arguments incrementally over SSE ([#820](https://github.com/kindlingai/tessera/issues/820)) ([a01fa6e](https://github.com/kindlingai/tessera/commit/a01fa6e021004787a4ee726255a3736496c4884c))


### Bug Fixes

* **bundle,checkpoint:** add context and hints to missing weight diagnostics ([#1037](https://github.com/kindlingai/tessera/issues/1037)) ([35b0e60](https://github.com/kindlingai/tessera/commit/35b0e609f2f0d9663c9ce4df6a5a1d6088c8edca))
* **ci:** ignore skipped Protected files runs in the success gate ([#976](https://github.com/kindlingai/tessera/issues/976)) ([6a76041](https://github.com/kindlingai/tessera/commit/6a76041ea28b5301cb1b081b3c87773acc60fdda))
* **codegen:** decode packed fours before a part changes or the whole is used ([#801](https://github.com/kindlingai/tessera/issues/801)) ([3dd77b1](https://github.com/kindlingai/tessera/commit/3dd77b1ce2a67be1f4c5a556b1b0e0e327e5bf2b))
* **codegen:** zero-initialize F32x4::zero in CUDA and HIP output ([#960](https://github.com/kindlingai/tessera/issues/960)) ([bbeaa03](https://github.com/kindlingai/tessera/commit/bbeaa0302b1dc21af77041fe1fae3039033f50b9))
* **comm:** add rank, peer, and wait details to startup timeouts ([#1036](https://github.com/kindlingai/tessera/issues/1036)) ([4c9f7a0](https://github.com/kindlingai/tessera/commit/4c9f7a0191332984ce445b6859aaf80ce2bcdc95))
* **engine:** count the expert cache before staging whole weights ([#913](https://github.com/kindlingai/tessera/issues/913)) ([07681ff](https://github.com/kindlingai/tessera/commit/07681ff007c6b2acfe48321ea99bf08b91ba326b))
* **gpukit:** build attic with cuda on non-Linux hosts ([#842](https://github.com/kindlingai/tessera/issues/842)) ([29dfc00](https://github.com/kindlingai/tessera/commit/29dfc00d97b8185ff7e52ddc01ffac3cf3ea9363))
* **hooks:** warn and skip slow simcheck after one minute ([#881](https://github.com/kindlingai/tessera/issues/881)) ([15cd473](https://github.com/kindlingai/tessera/commit/15cd4737074f793f08c6a50b24568ea0c84eeb29))
* **kernels:** copy the first row into a float4 before adding rows ([#795](https://github.com/kindlingai/tessera/issues/795)) ([1fdb781](https://github.com/kindlingai/tessera/commit/1fdb78182e5c2547d94972fccd9b2becb407ee95))
* **kernels:** keep batched kernels in their own module folder ([#929](https://github.com/kindlingai/tessera/issues/929)) ([9177949](https://github.com/kindlingai/tessera/commit/9177949c9696d039e5cfd58dc3d7d2116b5e1157))
* **linear:** drop the unused Blocks re-export ([#968](https://github.com/kindlingai/tessera/issues/968)) ([0baa9b0](https://github.com/kindlingai/tessera/commit/0baa9b0d5a85a02bcfbf89f32caca2683e7d488c))
* **lower:** check zone fitness per rule way instead of across all ways ([#926](https://github.com/kindlingai/tessera/issues/926)) ([ed4d60f](https://github.com/kindlingai/tessera/commit/ed4d60f415a524bf1bd27ac64ca841636bd0bea3))
* **lower:** preserve stateful tail ops on partial Wants and skip prefill lm_head ([#813](https://github.com/kindlingai/tessera/issues/813)) ([9e3cf1d](https://github.com/kindlingai/tessera/commit/9e3cf1d3ceda917539925a2bdcdcd754bd523886))
* **run:** bound copy_from, upload_at, and mapped_slot by held span ([#1030](https://github.com/kindlingai/tessera/issues/1030)) ([b8e26fb](https://github.com/kindlingai/tessera/commit/b8e26fb9066aa1e4c2814b22db0896bea95bd415))
* **run:** end a lane-synced range on the compute lane ([#918](https://github.com/kindlingai/tessera/issues/918)) ([7f4d69d](https://github.com/kindlingai/tessera/commit/7f4d69dda6060ec27840d64300ac44f1fb80c05f))
* **run:** fix occupancy, GraphKey scoping, pause, cache and sizer ([#809](https://github.com/kindlingai/tessera/issues/809)) ([6b68208](https://github.com/kindlingai/tessera/commit/6b6820893c720f036096c4395959bdc0398afec2))
* **run:** harden offline kernel verifier stats, sessions, temp dirs, and keys ([#808](https://github.com/kindlingai/tessera/issues/808)) ([9d1b7cd](https://github.com/kindlingai/tessera/commit/9d1b7cd72ab3eb7a3a18ba9345f1d10c3b11d251))
* **run:** shrink the expert cache when a larger plan arrives ([#908](https://github.com/kindlingai/tessera/issues/908)) ([fa28162](https://github.com/kindlingai/tessera/commit/fa2816275b93c1f376cab6ae444ddad65d852178))
* **run:** stage a plan's experts once its launches read them ([#909](https://github.com/kindlingai/tessera/issues/909)) ([aa222a1](https://github.com/kindlingai/tessera/commit/aa222a18c819590a3c8bd76846f9cc4f4320d6d8))
* **serve:** recover truncated tool_calls JSON arguments ([#1005](https://github.com/kindlingai/tessera/issues/1005)) ([22b4888](https://github.com/kindlingai/tessera/commit/22b4888acfb19b73395a3627406c1f7c9d6c1aab))
* **serve:** support xml-inline tool_calls and speculative forced tool_choice ([#894](https://github.com/kindlingai/tessera/issues/894)) ([de8ea56](https://github.com/kindlingai/tessera/commit/de8ea56c74b971fafdf8cd876a0de451a5d1a052))
* **testkit:** normalize workspace root in scratch path ([#910](https://github.com/kindlingai/tessera/issues/910)) ([0e7cca1](https://github.com/kindlingai/tessera/commit/0e7cca140e6f127d476f82c425b933370c54f2cc))
* **tiers:** accept the board's own forms and trust its label setter ([#818](https://github.com/kindlingai/tessera/issues/818)) ([454ed9d](https://github.com/kindlingai/tessera/commit/454ed9d08905821eba242ae7bbd7b65cc7d3c1f7))
* **tiers:** match the app's callback path and serve on its domain ([#815](https://github.com/kindlingai/tessera/issues/815)) ([52756c5](https://github.com/kindlingai/tessera/commit/52756c5b1d951c1a33bb29a8b11dbbb8bdfda069))
* **tiers:** trim pasted secrets and show why GitHub refused a sign-in ([#817](https://github.com/kindlingai/tessera/issues/817)) ([de85067](https://github.com/kindlingai/tessera/commit/de85067b37821184411869632be272edaf3bd63d))


### Performance

* **arx,graph,run,engine:** pipeline arx gather_rows and trim MLA row gathers ([#830](https://github.com/kindlingai/tessera/issues/830)) ([0e41ccb](https://github.com/kindlingai/tessera/commit/0e41ccb3fba092e01769a8b3fd6a8e74a8f7196b))
* **arx:** remove FP8 shared-memory staging and add wired one-shot gather_rows ([#875](https://github.com/kindlingai/tessera/issues/875)) ([a702571](https://github.com/kindlingai/tessera/commit/a70257188323c0475e29d5147791aaff0d25a5e0))
* **attend:** add 64-head KV-sharing MLA kernel and keep 512-dim slice fused ([#1000](https://github.com/kindlingai/tessera/issues/1000)) ([24b32f2](https://github.com/kindlingai/tessera/commit/24b32f244b6c9db5311ebcc62e4380bb81163e26))
* **attend:** add SM120 FP8 MLA v512 and native MXFP8 Lightning Indexer ([#898](https://github.com/kindlingai/tessera/issues/898)) ([fffa821](https://github.com/kindlingai/tessera/commit/fffa82151bd7897426dac8c77cc49439b2966d20))
* **attend:** stage unique host KV rows into VRAM for sparse MLA prefill ([#1041](https://github.com/kindlingai/tessera/issues/1041)) ([c1da083](https://github.com/kindlingai/tessera/commit/c1da0832e319b9fe0dc60d59fdae055663f931a9))
* **attention:** add Metal bf16 flash_sunk, split-K decode, and per-row conv rules ([#887](https://github.com/kindlingai/tessera/issues/887)) ([f97cce5](https://github.com/kindlingai/tessera/commit/f97cce5bfbad535b902621b4aade0638763363bc))
* **attention:** add native Metal Gated DeltaNet and causal conv1d kernels ([#871](https://github.com/kindlingai/tessera/issues/871)) ([9f1bd22](https://github.com/kindlingai/tessera/commit/9f1bd2273bcda613c31338ba6cd2c69318eacd15))
* **attention:** add native Metal GQA split-K decode and FlashAttention-2 prefill ([#868](https://github.com/kindlingai/tessera/issues/868)) ([2f9200c](https://github.com/kindlingai/tessera/commit/2f9200c8f31756c4de0ab37d44da78f612a76714))
* **attention:** add native Metal grouped-Q split-K MLA attention kernels ([#903](https://github.com/kindlingai/tessera/issues/903)) ([5333557](https://github.com/kindlingai/tessera/commit/53335571cc3eb7d58d02fe9ba6cf6a6d58f8b664))
* **attention:** add native Metal simdgroup_matrix Lightning Indexer scoring kernel ([#907](https://github.com/kindlingai/tessera/issues/907)) ([b274bb6](https://github.com/kindlingai/tessera/commit/b274bb66c14ddd648ab554a6f8e30bb5bcbc8550))
* **attention:** register-cache pass-1 latent reads in mla_kv_scatter ([#921](https://github.com/kindlingai/tessera/issues/921)) ([38a1940](https://github.com/kindlingai/tessera/commit/38a19407624e8386b52fc6f9122a1b00c492c8f5))
* **attention:** vectorize rotary path and replace pow with exp in join_rope ([#944](https://github.com/kindlingai/tessera/issues/944)) ([3f65231](https://github.com/kindlingai/tessera/commit/3f65231532eed1d00c217238060c1ad9f2300a3c))
* **bundle:** eliminate per-token heap allocations and use fast hashing in spaCy Features::of ([#964](https://github.com/kindlingai/tessera/issues/964)) ([c952147](https://github.com/kindlingai/tessera/commit/c9521470eee12aa53357bf28dece4704d9f5098d))
* **bundle:** fuse direct MXFP8 block packing and fast F16 widening in repack ([#935](https://github.com/kindlingai/tessera/issues/935)) ([c58b786](https://github.com/kindlingai/tessera/commit/c58b786657e4ce1b7d5c5d6a57939e68245de521))
* **bundle:** index Overlay primary slices in a HashSet and short-circuit fallback checks ([#979](https://github.com/kindlingai/tessera/issues/979)) ([bee4841](https://github.com/kindlingai/tessera/commit/bee48415fde722fc2e8c391cc3aa45abffd496df))
* **bundle:** optimize chat template rendering, tojson ASCII escaping, and generation stripping ([#977](https://github.com/kindlingai/tessera/issues/977)) ([73cd090](https://github.com/kindlingai/tessera/commit/73cd090157027fd9ef44dc0b1bbc157581010911))
* **bundle:** stream safetensors and GGUF weights on load ([#896](https://github.com/kindlingai/tessera/issues/896)) ([f40b006](https://github.com/kindlingai/tessera/commit/f40b006763b1f13e2bd7d2b2e98bae7ef203e94a))
* **checkpoint:** accelerate FP8 weight decoding with LUT, block loops, and direct BF16 output ([#938](https://github.com/kindlingai/tessera/issues/938)) ([bf0b2f6](https://github.com/kindlingai/tessera/commit/bf0b2f672d706184b3e484e0a747594d604fc5e2))
* **checkpoint:** add contiguous direct-read fast paths to Torch loader ([#958](https://github.com/kindlingai/tessera/issues/958)) ([2932fd2](https://github.com/kindlingai/tessera/commit/2932fd24d76b647b8663ddf2b503dadbe3f600d8))
* **checkpoint:** borrow little-endian slices directly when writing safetensors ([#951](https://github.com/kindlingai/tessera/issues/951)) ([4e2b114](https://github.com/kindlingai/tessera/commit/4e2b1145308c5ca796d943af881bdb728e23fcfb))
* **checkpoint:** borrow strings, compact memo, and fuse tuple ops in pickle parser ([#954](https://github.com/kindlingai/tessera/issues/954)) ([848ab78](https://github.com/kindlingai/tessera/commit/848ab785ce2bb5995cf7490003077f0ef4c73415))
* **checkpoint:** cache Release::slices across repeated exlr8 scans ([#892](https://github.com/kindlingai/tessera/issues/892)) ([c2fc31f](https://github.com/kindlingai/tessera/commit/c2fc31f29bc7ce626c575cc33d00dd93d809d080))
* **checkpoint:** keep non-local macOS file reads single-stream sequential ([#869](https://github.com/kindlingai/tessera/issues/869)) ([b9c3a89](https://github.com/kindlingai/tessera/commit/b9c3a895ed6d5b9349060b0eccc37e06a0567325))
* **checkpoint:** parallelize BF16/F16 widening and read F32 directly in File::floats ([#933](https://github.com/kindlingai/tessera/issues/933)) ([98ca6e2](https://github.com/kindlingai/tessera/commit/98ca6e21fed210380b07b63d74b911dd123d0289))
* **checkpoint:** pre-size output buffer and eliminate temporary allocations in write_gguf ([#981](https://github.com/kindlingai/tessera/issues/981)) ([a537aae](https://github.com/kindlingai/tessera/commit/a537aae03daecadd164b09346e617e1a7a70faf3))
* **codegen:** accumulate Metal tile blocks directly in simdgroup_float8x8 ([#879](https://github.com/kindlingai/tessera/issues/879)) ([bd48331](https://github.com/kindlingai/tessera/commit/bd48331dd5546e296b0f931bc5cbf3fd2b04dc28))
* **codegen:** eliminate AST/string clones and per-load mutex locks in Body::trip ([#957](https://github.com/kindlingai/tessera/issues/957)) ([162165e](https://github.com/kindlingai/tessera/commit/162165e88ec3746692f95319bfd81197a798c2f1))
* **codegen:** rewrite AST in place in Inliner and kept::attach ([#956](https://github.com/kindlingai/tessera/issues/956)) ([57644e2](https://github.com/kindlingai/tessera/commit/57644e20dbf8991a765d31e054a25834b74008f2))
* **codegen:** use IEEE-754 bit operations in Precision::split/accumulate and avoid allocations in Terms::matmul ([#980](https://github.com/kindlingai/tessera/issues/980)) ([b830a06](https://github.com/kindlingai/tessera/commit/b830a06cdecabf7c1a4dd27e42d0ff20940df245))
* **codegen:** use native half and LUT intrinsics for narrow floats on Metal ([#853](https://github.com/kindlingai/tessera/issues/853)) ([1e94ab6](https://github.com/kindlingai/tessera/commit/1e94ab61975be60d9f829b4031dc54d6357a2689))
* **comm:** eliminate intermediate allocations and extra copies in Memory link ([#995](https://github.com/kindlingai/tessera/issues/995)) ([87c1e51](https://github.com/kindlingai/tessera/commit/87c1e51f04730cf65e292602c40376eab7f2fc88))
* **comm:** eliminate per-poll recv-buffer zeroing and redundant copies in SocketLink ([#985](https://github.com/kindlingai/tessera/issues/985)) ([4b50454](https://github.com/kindlingai/tessera/commit/4b50454d460ef67f2eeaf7397ebb7490afb2f7a6))
* **comm:** fuse rank-order summation in L1 tiles and eliminate per-rank Vec allocations in summed ([#1015](https://github.com/kindlingai/tessera/issues/1015)) ([29e92f4](https://github.com/kindlingai/tessera/commit/29e92f44b0f4f18bf61e9c92b131998937392320))
* **cpu:** compile dots_f16/dots_fp8 in JIT and enable cpu_tiled for f16/fp8 weights ([#955](https://github.com/kindlingai/tessera/issues/955)) ([43dd8a3](https://github.com/kindlingai/tessera/commit/43dd8a398e77beb4604981e88d77049e8d3e5c3e))
* **cpu:** vectorize cpu_rms_norm with SIMD mix/stage intrinsics and one thread per row ([#952](https://github.com/kindlingai/tessera/issues/952)) ([7db6edd](https://github.com/kindlingai/tessera/commit/7db6eddbb40369c5f79b8677fe84112d8072cefd))
* **device-grid:** support wire compression in P2P gather_rows ([#1008](https://github.com/kindlingai/tessera/issues/1008)) ([7dc2e4a](https://github.com/kindlingai/tessera/commit/7dc2e4a3b781fcdcf30207fa107b25ec6c978bbb))
* **device-linear:** add Tensor-Core int4_g32 matmul, tune mx8, and remove stacked spills ([#822](https://github.com/kindlingai/tessera/issues/822)) ([e1ca520](https://github.com/kindlingai/tessera/commit/e1ca52047e3d2d93764e22d0a77e4dcf4bdc13f3))
* **device-linear:** fuse norm+prep and trellis rot_out chains across CUDA and ROCm ([#990](https://github.com/kindlingai/tessera/issues/990)) ([32a4f95](https://github.com/kindlingai/tessera/commit/32a4f95fbc7fb9618af66c1010b50d2c4b928199))
* **device-linear:** stop fast_stacked from peeling MLA 576-to-512 slice ([#1012](https://github.com/kindlingai/tessera/issues/1012)) ([c179d5a](https://github.com/kindlingai/tessera/commit/c179d5a13b167bb2d16d8a9280fbbe2d0a488a70))
* **device-rules:** add split-width CUDA radix top-k for wide rows ([#1019](https://github.com/kindlingai/tessera/issues/1019)) ([0cf2f62](https://github.com/kindlingai/tessera/commit/0cf2f627441d6df5eb78ed3d9f2ea35443e0c88a))
* **device-rules:** add vectorized prefill top-k row kernel and remove mla64 fp8 spill ([#1035](https://github.com/kindlingai/tessera/issues/1035)) ([f383dd7](https://github.com/kindlingai/tessera/commit/f383dd7cda325b8966f9b00389dc55117f6637be))
* **device:** avoid per-line allocations and bulk-copy source tails in flatten ([#963](https://github.com/kindlingai/tessera/issues/963)) ([61b5012](https://github.com/kindlingai/tessera/commit/61b50127edf081f10e2eefb5d0c78c26213b7653))
* **device:** replace BTreeMap/BTreeSet tracking in Proxy with bitmask VecDeque ([#973](https://github.com/kindlingai/tessera/issues/973)) ([00d128a](https://github.com/kindlingai/tessera/commit/00d128ad892edfc3e7051aa9e9dbd9fd5d8cb947))
* **device:** replace HashMaps and per-step Vec allocations with flat pool arrays in proxy simulator ([#1018](https://github.com/kindlingai/tessera/issues/1018)) ([b687455](https://github.com/kindlingai/tessera/commit/b68745509228e4939c379a5035d84779e3844307))
* **device:** support uneven reduce_scatter in GPU P2P ([#825](https://github.com/kindlingai/tessera/issues/825)) ([8b38789](https://github.com/kindlingai/tessera/commit/8b387896ebd0a038e18ff4a7d93eeaf7203eec3e))
* **engine:** balance causal attention lengths across ranks with block-zigzag rows ([#850](https://github.com/kindlingai/tessera/issues/850)) ([0824981](https://github.com/kindlingai/tessera/commit/0824981a0ff8c649a8e6a5723d971b13a90ffd83))
* **engine:** pack multi-lane BatchDFlash prefill and interleave decode ([#785](https://github.com/kindlingai/tessera/issues/785)) ([d82dc41](https://github.com/kindlingai/tessera/commit/d82dc41b421ce6492b09db80eacbaa477ace1151))
* **eval:** replace full vocab sort in forward with O(V) block-filtered top-k selection ([#1004](https://github.com/kindlingai/tessera/issues/1004)) ([bd3d788](https://github.com/kindlingai/tessera/commit/bd3d78835edc423bb0d905b9744ad8da93a06c6e))
* **glm53-moe:** specialize fc1 and fc2 (K, BOOK) to eliminate decode spills ([#1014](https://github.com/kindlingai/tessera/issues/1014)) ([2a7b87d](https://github.com/kindlingai/tessera/commit/2a7b87d0c5f5f45fe410f7ecb615a4eb23515547))
* **gpukit,kernels:** Metal blit copy_d2d, binary-search Allocs, and fused +1 RMSNorm ([#991](https://github.com/kindlingai/tessera/issues/991)) ([7d510ca](https://github.com/kindlingai/tessera/commit/7d510caab75f35e6bf96d0c12fb224999b07ae81))
* **gpukit:** cache compiled Metal libraries and check pipeline cache first ([#942](https://github.com/kindlingai/tessera/issues/942)) ([03e998a](https://github.com/kindlingai/tessera/commit/03e998a4aa165e7dd4ec8e4e4c39d4dc56024bd7))
* **gpukit:** expand Metal includes in a single buffer using SIMD `#` scanning ([#994](https://github.com/kindlingai/tessera/issues/994)) ([d890ef2](https://github.com/kindlingai/tessera/commit/d890ef2a2e9eb363001b5a1b77be080a07ad7fa7))
* **gpukit:** record and replay Metal dispatch graphs ([#925](https://github.com/kindlingai/tessera/issues/925)) ([a5620c6](https://github.com/kindlingai/tessera/commit/a5620c6901b92b3f3903e290e8be604d57b156e0))
* **graph,lower,run,engine:** run replicated-cache attention on owned rows and compose with split_batch ([#836](https://github.com/kindlingai/tessera/issues/836)) ([b650804](https://github.com/kindlingai/tessera/commit/b650804891ccd1ad25b6eb5db4bc4e66224f11f0))
* **graph:** represent Poly with inline small monomials and sorted Vec instead of BTreeMap ([#961](https://github.com/kindlingai/tessera/issues/961)) ([a07c524](https://github.com/kindlingai/tessera/commit/a07c524b89a46b7ad2db9ffa73f482742494c45d))
* **graph:** slice replicated row input before owned Layer 0 attention ([#897](https://github.com/kindlingai/tessera/issues/897)) ([25be15e](https://github.com/kindlingai/tessera/commit/25be15e9c5e324b6a933f46f6d64e4b03d061896))
* **graph:** use bit-level arithmetic and const tables for narrow float conversions ([#939](https://github.com/kindlingai/tessera/issues/939)) ([f71712b](https://github.com/kindlingai/tessera/commit/f71712b19594f8c909c3a592501bba9229de511b))
* **graph:** verify kept slots in a single O(N + K) pass and fast-path equal shapes ([#970](https://github.com/kindlingai/tessera/issues/970)) ([825325e](https://github.com/kindlingai/tessera/commit/825325e81e4aad0eee1046989a7c25ad5f847fab))
* **graph:** verify region sealing and nesting in O(N + R log R) instead of O(R * N + R^2) ([#988](https://github.com/kindlingai/tessera/issues/988)) ([1aaf0f3](https://github.com/kindlingai/tessera/commit/1aaf0f395638e9238043c79db7885bd07edcfe82))
* **hessians:** borrow tensors zero-copy in driver, index sub_weights, and vectorize BF16 I/O ([#1021](https://github.com/kindlingai/tessera/issues/1021)) ([37beb8c](https://github.com/kindlingai/tessera/commit/37beb8c3536d50b800cb3b781ef8f04bc4522672))
* **hessians:** vectorize dense_err, triu_err, and input cosine with 8-wide f64 accumulators ([#1009](https://github.com/kindlingai/tessera/issues/1009)) ([12a33b9](https://github.com/kindlingai/tessera/commit/12a33b99bcc6f17fcc3634101fc64bb2a69fe81a))
* **host:** add ARM64 NEON packed panel GEMM microkernel ([#937](https://github.com/kindlingai/tessera/issues/937)) ([066335d](https://github.com/kindlingai/tessera/commit/066335d790445e43d205c4680aa68c4a4651b418))
* **host:** pool thread vectors, borrow names, and hoist form dispatch in exec ([#993](https://github.com/kindlingai/tessera/issues/993)) ([71bddea](https://github.com/kindlingai/tessera/commit/71bddea439629d7c90accbe8f6e8fa0d50a1e9d5))
* **host:** reuse scratch buffers and accelerate narrow-float widening in lockstep dots ([#946](https://github.com/kindlingai/tessera/issues/946)) ([ee3f3d2](https://github.com/kindlingai/tessera/commit/ee3f3d26ae731d3e6f8604dc02d462a658e2146a))
* **host:** tile four keys per pass and reuse scratch buffers in attend_f32 ([#934](https://github.com/kindlingai/tessera/issues/934)) ([a2fd916](https://github.com/kindlingai/tessera/commit/a2fd916c1b7ec9b04ff98c554ae935aff0267469))
* **jit:** add independent per-thread SSA lowering and inline narrow/vector I/O ([#945](https://github.com/kindlingai/tessera/issues/945)) ([4ea7049](https://github.com/kindlingai/tessera/commit/4ea704926fd574517074941c3e9ba8ab55ae0680))
* **kernels,device,glm53-moe:** widen wide norm, tile MLA to 32 keys, and pipeline MoE cp.async ([#786](https://github.com/kindlingai/tessera/issues/786)) ([fb022a4](https://github.com/kindlingai/tessera/commit/fb022a4b58071d98c038fecff006415f98d06155))
* **kernels,metal-kernels,lower:** add Metal attn_res fusion, mix_join/mix_expand, vec16 l2_clip, strided norm, and shift scatter ([#998](https://github.com/kindlingai/tessera/issues/998)) ([0c268bb](https://github.com/kindlingai/tessera/commit/0c268bbaf999736ed1435f74b042b2f80cd2d916))
* **kernels:** add native Metal coalesced argmax and small-k top-k kernels ([#914](https://github.com/kindlingai/tessera/issues/914)) ([1ba755a](https://github.com/kindlingai/tessera/commit/1ba755ae6a59acc825b2d224053efa54e93309c1))
* **kernels:** add native Metal decode and simdgroup_matrix prefill for batched matmuls ([#900](https://github.com/kindlingai/tessera/issues/900)) ([34a1048](https://github.com/kindlingai/tessera/commit/34a1048de9d44162dcacbdc19d6f5b9443068001))
* **kernels:** add native Metal simdgroup_matrix 3x3 neighbours convolution kernel ([#924](https://github.com/kindlingai/tessera/issues/924)) ([6131a3a](https://github.com/kindlingai/tessera/commit/6131a3a0a742131d29446e1e1819bb21fd7b89a0))
* **kernels:** add single-launch in-place Metal RoPE kernel ([#915](https://github.com/kindlingai/tessera/issues/915)) ([49f9521](https://github.com/kindlingai/tessera/commit/49f9521c5b643a87779e7f2c1fd6f3ffa2716cdf))
* **kernels:** add warp- and block-parallel softmax rule with register caching and narrow forms ([#941](https://github.com/kindlingai/tessera/issues/941)) ([3a3e48d](https://github.com/kindlingai/tessera/commit/3a3e48d7940e7d7019dd95772e429ef20b01e1f8))
* **kernels:** support narrow float forms directly in hadamard ([#919](https://github.com/kindlingai/tessera/issues/919)) ([a649e07](https://github.com/kindlingai/tessera/commit/a649e07b5bbc4b30bc65078bf81febbb33e5292f))
* **kernels:** support narrow float forms directly in take ([#982](https://github.com/kindlingai/tessera/issues/982)) ([09b632a](https://github.com/kindlingai/tessera/commit/09b632a9e253fe209d28461811a0760040c46eeb))
* **kernels:** vectorize allow mask, skip masked reads, and support narrow floats ([#927](https://github.com/kindlingai/tessera/issues/927)) ([4ab1b04](https://github.com/kindlingai/tessera/commit/4ab1b048958063b39438e11fb3897a67a0a0c504))
* **kernels:** vectorize cast and support narrow float outputs directly in cast_f32 ([#947](https://github.com/kindlingai/tessera/issues/947)) ([27358da](https://github.com/kindlingai/tessera/commit/27358da124954e013fbf8b81395a8d85e5d81e68))
* **kernels:** vectorize gather and kept_gather with load4/store4 ([#916](https://github.com/kindlingai/tessera/issues/916)) ([aad26d8](https://github.com/kindlingai/tessera/commit/aad26d853f391e06fd28d72ec0ba778b583ec768))
* **kernels:** vectorize kept_join with load4/store4 and branch-local kept lookups ([#943](https://github.com/kindlingai/tessera/issues/943)) ([3878a26](https://github.com/kindlingai/tessera/commit/3878a26f38cd7f5237eed9092f252ee5911a9f70))
* **kernels:** vectorize mask and causal, skip masked reads, and support narrow floats ([#1028](https://github.com/kindlingai/tessera/issues/1028)) ([4b43e42](https://github.com/kindlingai/tessera/commit/4b43e42e359ef00cfc2ece9a61c63cb712bb0a10))
* **kernels:** vectorize mean/mix and support narrow float forms directly ([#917](https://github.com/kindlingai/tessera/issues/917)) ([88c3ef2](https://github.com/kindlingai/tessera/commit/88c3ef288002d516e786d6126e26ad698f0206fe))
* **kv,run:** start KV tier demotes beside the step ([#870](https://github.com/kindlingai/tessera/issues/870)) ([14bc7fe](https://github.com/kindlingai/tessera/commit/14bc7fe9e51392ca66ff5ec759c470cb70e7d5a4))
* **kv:** optimize prefix trie with inline small edges, max_idx pruning, whole-edge memcmp, and lazy eviction ([#953](https://github.com/kindlingai/tessera/issues/953)) ([2fc9a8e](https://github.com/kindlingai/tessera/commit/2fc9a8e7ec1bc274189eec5285ae99995ab6cff7))
* **kv:** query available host memory on macOS to enable SpareCache ([#949](https://github.com/kindlingai/tessera/issues/949)) ([75c9b75](https://github.com/kindlingai/tessera/commit/75c9b758f554a7dc00e17877b292619599c631fe))
* **kv:** read pages directly into dst, interleave SipHash page_keys, and compact LruClock ([#950](https://github.com/kindlingai/tessera/issues/950)) ([6ad39b5](https://github.com/kindlingai/tessera/commit/6ad39b59bc734fa348dd67613de3d467d6864ed1))
* **linear:** add CUDA stacked_fused BF16 matmul with view peeling ([#905](https://github.com/kindlingai/tessera/issues/905)) ([98c3ca9](https://github.com/kindlingai/tessera/commit/98c3ca941ee747a9496579aa2f956c4b3abd9dfe))
* **linear:** add Metal GEMV, bf16 MMA prefill, and fused trellis MoE kernels ([#886](https://github.com/kindlingai/tessera/issues/886)) ([770a41b](https://github.com/kindlingai/tessera/commit/770a41bdb7822bd88591ccf5b2c44da962bf6730))
* **linear:** add native Metal block-quantized decode kernel ([#864](https://github.com/kindlingai/tessera/issues/864)) ([18f1505](https://github.com/kindlingai/tessera/commit/18f150513fe02c3866a957e19bd882cced2bd08c))
* **linear:** add native Metal coalesced kernel for picked MoE matmuls ([#883](https://github.com/kindlingai/tessera/issues/883)) ([8581edd](https://github.com/kindlingai/tessera/commit/8581edd0228905557bd5c19eb75e11248f64571b))
* **linear:** add native Metal decode and simdgroup_matrix prefill kernels for stacked matmuls ([#911](https://github.com/kindlingai/tessera/issues/911)) ([21104ab](https://github.com/kindlingai/tessera/commit/21104aba55cf50c9847e3c7caa2558b71d6839af))
* **linear:** add native Metal simdgroup_matrix prefill matmul for narrow and block-quantized weights ([#877](https://github.com/kindlingai/tessera/issues/877)) ([af08dd1](https://github.com/kindlingai/tessera/commit/af08dd140e50e2205ed8d888a354c7cc27c32acb))
* **load:** eliminate per-line and per-chunk allocations in SSE stream parsing and use O(N) percentile selection ([#1016](https://github.com/kindlingai/tessera/issues/1016)) ([20861e6](https://github.com/kindlingai/tessera/commit/20861e67f7291010edff6e1424422dacf47003bb))
* **lower,kernels,models:** vectorize join, add SIMD lane_l2_clip, and CSE Inkling-2 block states ([#888](https://github.com/kindlingai/tessera/issues/888)) ([a9ce6f2](https://github.com/kindlingai/tessera/commit/a9ce6f2454a6b468d24d26a7ffe1ba9a67b983b3))
* **lower:** eliminate per-op source hashing and cache unmeasured cost estimates ([#831](https://github.com/kindlingai/tessera/issues/831)) ([7e8544d](https://github.com/kindlingai/tessera/commit/7e8544dc8dd3456e6aefdd52fc75766172c97ae9))
* **lower:** replace O(N^2) linear scans with dense O(1) index map in cut/cut_region ([#966](https://github.com/kindlingai/tessera/issues/966)) ([ab81b0a](https://github.com/kindlingai/tessera/commit/ab81b0a258238e177eb51a8aea66f20db6f83ae0))
* **lower:** vectorize kept-row scatter with load4/store4 ([#948](https://github.com/kindlingai/tessera/issues/948)) ([ff95f64](https://github.com/kindlingai/tessera/commit/ff95f6423ab3d64110950c9931c2868a9bdea5f0))
* **mem:** eliminate allocations in Layout::is_contiguous, division in offsets, and per-element copies in View::packed ([#975](https://github.com/kindlingai/tessera/issues/975)) ([b007155](https://github.com/kindlingai/tessera/commit/b007155198b5014392a896679a6d50025387176a))
* **mem:** move Vec storage zero-copy in Tensor constructors, skip pre-zeroing in from_bytes, and vectorize cast ([#1022](https://github.com/kindlingai/tessera/issues/1022)) ([a63f699](https://github.com/kindlingai/tessera/commit/a63f6990f4106de79d673ffcaf43d4edb7ccfd69))
* **mem:** specialize full-block pack and dot loops by bit width and layout ([#940](https://github.com/kindlingai/tessera/issues/940)) ([f97fe4d](https://github.com/kindlingai/tessera/commit/f97fe4d9d9ac4c8d8002f89d7bb0e173d9b48ab9))
* **metal-attention,attention:** upgrade flash_sunk_metal to 8sg 2x4 Toeplitz MMA, fuse sconv residual, and add kv_norm_scatter ([#997](https://github.com/kindlingai/tessera/issues/997)) ([e9f93da](https://github.com/kindlingai/tessera/commit/e9f93da0b8548e962787fb932251f61a6bf9f5e4))
* **metal-linear:** add adaptive tile sizes and 128-thread layout to tiled_metal ([#1002](https://github.com/kindlingai/tessera/issues/1002)) ([4277062](https://github.com/kindlingai/tessera/commit/4277062997a802ac41224a8b648e8aaa5010ac7a))
* **metal-linear:** add ThinMetal tall-skinny matmul for small N ([#1034](https://github.com/kindlingai/tessera/issues/1034)) ([11396b8](https://github.com/kindlingai/tessera/commit/11396b8c7aac1e893c354663479fa61ffdd73e6d))
* **metal-linear:** fuse tanh, sigmoid, and gated multiply post-ops into tiled_metal ([#1027](https://github.com/kindlingai/tessera/issues/1027)) ([e3132eb](https://github.com/kindlingai/tessera/commit/e3132eb96f916a69c73be764d682cbfd77366e0c))
* **metal-linear:** optimize block_metal unpack, M=5..8 FP32 MMA, and small-N occupancy ([#984](https://github.com/kindlingai/tessera/issues/984)) ([83292f0](https://github.com/kindlingai/tessera/commit/83292f0bd71bb680673e568db4c0d29ae2f4af3f))
* **metal,lower,run:** enable concurrent Metal compute waves and wave-aware scratch reuse ([#885](https://github.com/kindlingai/tessera/issues/885)) ([6b9bdf1](https://github.com/kindlingai/tessera/commit/6b9bdf18c5af42793ec69d275879ddc69925bf95))
* **recipe:** reuse HTTP agent and stream JSON headers and manifests in hub ([#1023](https://github.com/kindlingai/tessera/issues/1023)) ([bf8906a](https://github.com/kindlingai/tessera/commit/bf8906aba696659df6145af602b393c72df7df17))
* **rules:** complete mm_load/knobs, O(1) Spool, add build hygiene scripts ([#811](https://github.com/kindlingai/tessera/issues/811)) ([7ff1e38](https://github.com/kindlingai/tessera/commit/7ff1e38d4de11acd20e6b9966fa3b250d14b1102))
* **run:** copy promoted experts beside the next step ([#865](https://github.com/kindlingai/tessera/issues/865)) ([e378c37](https://github.com/kindlingai/tessera/commit/e378c37af9435e3f13ecdeb43637b2f797fd2f36))
* **run:** lend idle scratch to the expert cache ([#932](https://github.com/kindlingai/tessera/issues/932)) ([196e288](https://github.com/kindlingai/tessera/commit/196e288e1d5cff25e5b85028f996a75b97c66f45))
* **run:** make staged copies take turns with cross-rank sums ([#920](https://github.com/kindlingai/tessera/issues/920)) ([9a5a30e](https://github.com/kindlingai/tessera/commit/9a5a30e6616a191eeb98f226af7c9cfb64eaedc4))
* **run:** take turns only when sums share the host bus ([#923](https://github.com/kindlingai/tessera/issues/923)) ([996479d](https://github.com/kindlingai/tessera/commit/996479d6337819c79fcc668da9a86ac0eab5a55b))
* **run:** use full unified working set on integrated GPUs ([#904](https://github.com/kindlingai/tessera/issues/904)) ([4723ed9](https://github.com/kindlingai/tessera/commit/4723ed9420c4687fd9b39100dc7b0e5e7c64273f))
* **serve:** accelerate Base64 encoding with ARM64 NEON vld3/vtbl4/vst4 and branchless byte chunks ([#1010](https://github.com/kindlingai/tessera/issues/1010)) ([616c3e8](https://github.com/kindlingai/tessera/commit/616c3e8464496d16cc8cb4641ca80d343162f87a))
* **serve:** size host-tier KV VRAM from actual graph row widths ([#1033](https://github.com/kindlingai/tessera/issues/1033)) ([4190874](https://github.com/kindlingai/tessera/commit/41908749c08fc9d33bb81093ff285b34031d6216))
* **sim:** add Apple M4 chip cost model and Metal generic scaling ([#848](https://github.com/kindlingai/tessera/issues/848)) ([08c6416](https://github.com/kindlingai/tessera/commit/08c6416741532f0e859bf683b5db4f651096bf2b))
* **tasks:** accelerate PNG encoding with single-buffer streaming, slicing-by-8/ARMv8 CRC-32, and deferred-modulo Adler-32 ([#999](https://github.com/kindlingai/tessera/issues/999)) ([9314a1a](https://github.com/kindlingai/tessera/commit/9314a1a524bce3fdb0df728c634281fbafcf6ca6))
* **tasks:** precompute VAE neighbour indices, split branchless interior loop, and pre-size RGBA conversion ([#1001](https://github.com/kindlingai/tessera/issues/1001)) ([a0c827a](https://github.com/kindlingai/tessera/commit/a0c827adaea333822da06f449cbc3705b0f9e0d0))
* **tasks:** replace Vec::drain with power-of-two ring in ToolGuide and eliminate clones in scopes ([#1017](https://github.com/kindlingai/tessera/issues/1017)) ([d0b77f1](https://github.com/kindlingai/tessera/commit/d0b77f18d03536e586acbdb1b96c550992e45a2b))
* **testkit:** vectorize cosine_f32 with 8-wide accumulators and block-filter argmax ([#1003](https://github.com/kindlingai/tessera/issues/1003)) ([555311b](https://github.com/kindlingai/tessera/commit/555311b70aea7538a3ab7486c4a2f730d60e33b5))

## [0.4.5](https://github.com/kindlingai/tessera/compare/v0.4.4...v0.4.5) (2026-11-27)


### Features

* **attend:** add optional per-head attention sinks ([#722](https://github.com/kindlingai/tessera/issues/722)) ([499017e](https://github.com/kindlingai/tessera/commit/499017ecf8bb63fea3331b97897bc85a0030139d))
* **calibrate:** add ragged MLA/GQA and Zipf MoE harnesses ([#778](https://github.com/kindlingai/tessera/issues/778)) ([5726f1d](https://github.com/kindlingai/tessera/commit/5726f1d65b2dbd3129773d753ba5c670e9859d0a))
* **calibrate:** sweep any subject's plan across one dimension ([#672](https://github.com/kindlingai/tessera/issues/672)) ([18bb06f](https://github.com/kindlingai/tessera/commit/18bb06faabfaaeb0b2f43c954e46b038b97f15b4))
* **cli:** add tesserax size ([#643](https://github.com/kindlingai/tessera/issues/643)) ([c3b10c7](https://github.com/kindlingai/tessera/commit/c3b10c7d60b24c846549cbf4728813ffd4b6b3ff))
* **cli:** allow --model to override a recipe's weights path ([#703](https://github.com/kindlingai/tessera/issues/703)) ([1ad8ed3](https://github.com/kindlingai/tessera/commit/1ad8ed35d30587e6aeed321ef170fd3b71af586a))
* **comm:** add dual-root arx RoCE ring all-reduce ([#660](https://github.com/kindlingai/tessera/issues/660)) ([33c17be](https://github.com/kindlingai/tessera/commit/33c17be04da1ac6774fb0dfdf062767edfbbb69e))
* **device:** let fast_mm and fast attention take any row count ([#680](https://github.com/kindlingai/tessera/issues/680)) ([e33fffd](https://github.com/kindlingai/tessera/commit/e33fffd5a9013d07aa6c1bc605676aaa3957c4b5))
* **engine,serve:** add continuous-batching DFlash speculative decoding ([#656](https://github.com/kindlingai/tessera/issues/656)) ([2fa3db0](https://github.com/kindlingai/tessera/commit/2fa3db04d77053796071f987c3234e4b04d1cff6))
* **engine,serve:** wire chunked prefill into speculative decoders ([#618](https://github.com/kindlingai/tessera/issues/618)) ([4fab0cf](https://github.com/kindlingai/tessera/commit/4fab0cf61f80736a07310c05a77022588b8bd0ab))
* **engine:** apply guide logit edits on the device head ([#630](https://github.com/kindlingai/tessera/issues/630)) ([9a90ac3](https://github.com/kindlingai/tessera/commit/9a90ac3539cdfbeb03573702c762a338d339d46e))
* **engine:** apply guides under solo speculative decoding ([#648](https://github.com/kindlingai/tessera/issues/648)) ([e530b97](https://github.com/kindlingai/tessera/commit/e530b97c03573fdd79a6db3cdf77dbc3026e15a9))
* **engine:** clamp default prefill chunks to FAST_MAX_ROWS and time P2P sums ([#655](https://github.com/kindlingai/tessera/issues/655)) ([2704f63](https://github.com/kindlingai/tessera/commit/2704f6332ef26f8e428ee7357df9e7d79b2e261b))
* **engine:** let guides edit logits, stack guides and apply penalties ([#621](https://github.com/kindlingai/tessera/issues/621)) ([8b285d6](https://github.com/kindlingai/tessera/commit/8b285d6af19d48248829bc95a07634a0fd78e4d4))
* **engine:** roll drafter KV window when BatchDFlash target context exceeds drafter ([#715](https://github.com/kindlingai/tessera/issues/715)) ([ea70dd5](https://github.com/kindlingai/tessera/commit/ea70dd5fa139db2ce9ef7fcd31cabcecdda48ca8))
* **engine:** support prefix reuse in BatchDFlash ([#688](https://github.com/kindlingai/tessera/issues/688)) ([0f4a6e6](https://github.com/kindlingai/tessera/commit/0f4a6e6d0c333cc9767ca0bb98fb2fd8cac5dacf))
* **engine:** support prefix reuse in BatchMtp ([#687](https://github.com/kindlingai/tessera/issues/687)) ([0b7f455](https://github.com/kindlingai/tessera/commit/0b7f455bb3cd992ee8e8c2417efce78ddd58d116))
* **engine:** support sampling parameters under speculative decoding ([#689](https://github.com/kindlingai/tessera/issues/689)) ([3e15b6d](https://github.com/kindlingai/tessera/commit/3e15b6d3fc7ea0f7c8ebd286ba085987ca03fcc4))
* **engine:** verify recurrent state from one checkpoint under speculation ([#636](https://github.com/kindlingai/tessera/issues/636)) ([3b41e5c](https://github.com/kindlingai/tessera/commit/3b41e5cea7c5e70a0718e5776c43533bdbf76b12))
* **gpukit,run:** report kernel register, memory, spill, and occupancy attrs ([#768](https://github.com/kindlingai/tessera/issues/768)) ([db95514](https://github.com/kindlingai/tessera/commit/db95514b6b147f5889fdaa122a3f825ae9538f28))
* **gpukit:** borrow GB10 display carveout from spark-attic for KV cache ([#714](https://github.com/kindlingai/tessera/issues/714)) ([4bb3510](https://github.com/kindlingai/tessera/commit/4bb35109ae36508debf546ed41b0e4693be57ebb))
* **graph,lower,engine:** add split_batch two-microbatch comm/compute overlap ([#733](https://github.com/kindlingai/tessera/issues/733)) ([5d9f87a](https://github.com/kindlingai/tessera/commit/5d9f87acf436221dc4d8e713db110ecdc15e9730))
* **graph:** add row ownership to the graph and the CPU oracle ([#668](https://github.com/kindlingai/tessera/issues/668)) ([ee60219](https://github.com/kindlingai/tessera/commit/ee6021919760cf98903c884e755db925a6eca6cf))
* **hy4:** add exlr8 latent-MoE/Engram loading and HY4-flash recipes ([#783](https://github.com/kindlingai/tessera/issues/783)) ([f44d221](https://github.com/kindlingai/tessera/commit/f44d221f0ed783ddc88371ed6e5146c2b6e65b4b))
* **kv,engine,serve:** add gr8-style --kv-store grammar and default host-RAM tier ([#758](https://github.com/kindlingai/tessera/issues/758)) ([ddd90be](https://github.com/kindlingai/tessera/commit/ddd90be7bb80ac585bb265562d514ea4a2e5192c))
* **kv,lower,run,device,engine,serve:** add TIER_HOST pinned host tier for sparse MLA KV ([#769](https://github.com/kindlingai/tessera/issues/769)) ([6abcd44](https://github.com/kindlingai/tessera/commit/6abcd4402baf0a00cd6f7a22e9f0ed63a748a8b6))
* **kv:** add content-addressed SSD KV page cache ([#692](https://github.com/kindlingai/tessera/issues/692)) ([3cc69dd](https://github.com/kindlingai/tessera/commit/3cc69ddb7fd3e073406630cc2192eb57acead6b7))
* **lower,run,device,engine:** add row ownership lowering, GPU collectives, and auto-activation ([#784](https://github.com/kindlingai/tessera/issues/784)) ([be2dad2](https://github.com/kindlingai/tessera/commit/be2dad2b87ac7c35e1f736dacbf169a1f86c5f4b))
* **lower:** add dtype rules by spot for recipes and --dtype ([#634](https://github.com/kindlingai/tessera/issues/634)) ([0b9ddef](https://github.com/kindlingai/tessera/commit/0b9ddef79eefd67a04b373d0ff67f44dc8782789))
* **lower:** add kernel shape rules for recipes and --shape ([#638](https://github.com/kindlingai/tessera/issues/638)) ([04a13e4](https://github.com/kindlingai/tessera/commit/04a13e45b155fbe3c5593aebf8550c03907d1d5a))
* **models,bundle:** add Hy4-flash (hy_v4_flash) model graph and loader ([#724](https://github.com/kindlingai/tessera/issues/724)) ([f3d58f0](https://github.com/kindlingai/tessera/commit/f3d58f091fbaa96dd076c7e8889c76c659fbf070))
* **models:** add qwen2 decoder graph with Q, K, and V projection biases ([#725](https://github.com/kindlingai/tessera/issues/725)) ([d6b711e](https://github.com/kindlingai/tessera/commit/d6b711e58bbe22ce87b6eece75e66df9e9306b8e))
* **models:** add qwen3_moe decoder graph with separate routed experts ([#730](https://github.com/kindlingai/tessera/issues/730)) ([573b726](https://github.com/kindlingai/tessera/commit/573b7265ce5d2b237dae166da641405d1bf1d987))
* **models:** add qwen35 stepper graph for serving hybrid DeltaNet models ([#726](https://github.com/kindlingai/tessera/issues/726)) ([519a2e6](https://github.com/kindlingai/tessera/commit/519a2e6b97fd318934770b2f37a0b5b3856ae04b))
* **models:** support Gemma 4 E2B double-wide MLP, unified 12B, and 31B tied-KV variants ([#700](https://github.com/kindlingai/tessera/issues/700)) ([8d620ff](https://github.com/kindlingai/tessera/commit/8d620ff44a6fffbb776f28cdd0e39152ad32e1b1))
* **p2p:** add block-scaled FP8 wire transport for P2P all-reduce ([#650](https://github.com/kindlingai/tessera/issues/650)) ([7ebbd04](https://github.com/kindlingai/tessera/commit/7ebbd043455769ec861ce76e86aa62dcc60b2f7f))
* **plan,gpukit:** add multi-lane streams and automatic cross-lane event sync ([#721](https://github.com/kindlingai/tessera/issues/721)) ([d8887d1](https://github.com/kindlingai/tessera/commit/d8887d196bdb684020b3b830a63afb44a54430c5))
* **recipes:** add GLM-5.3 exlr8 recipe form for four GB10 ranks ([#706](https://github.com/kindlingai/tessera/issues/706)) ([a75495d](https://github.com/kindlingai/tessera/commit/a75495d19a8159b00572c0a2fc3e997594ccdddd))
* report structured progress from downloads and model loads ([#619](https://github.com/kindlingai/tessera/issues/619)) ([8d8708e](https://github.com/kindlingai/tessera/commit/8d8708eba7d15f8dff24c514ba1c40681009dd58))
* **run,device:** profile inside CUDA graphs and flag-gate collective timing ([#755](https://github.com/kindlingai/tessera/issues/755)) ([7e540a4](https://github.com/kindlingai/tessera/commit/7e540a4483774c4bb8f9715867fa63b10ef84a28))
* **run:** profile rows by kernel sizes, with work and byte rates ([#666](https://github.com/kindlingai/tessera/issues/666)) ([b68e2da](https://github.com/kindlingai/tessera/commit/b68e2daeffefa373c6068e310e1a7b00bb0b36e0))
* **serve:** accept --port 0 and write the bound port to --port-file ([#756](https://github.com/kindlingai/tessera/issues/756)) ([51d83b8](https://github.com/kindlingai/tessera/commit/51d83b8badc99ea771d7f4d9bfc9a1c25985eb5b))
* **serve:** accept formats and penalties under solo speculative decoding ([#652](https://github.com/kindlingai/tessera/issues/652)) ([0e5b5df](https://github.com/kindlingai/tessera/commit/0e5b5dfdfc52e4885499875229ed6de72bb3d34f))
* **serve:** accept neutral OpenAI SDK request fields ([#748](https://github.com/kindlingai/tessera/issues/748)) ([c4e5c6c](https://github.com/kindlingai/tessera/commit/c4e5c6c66fffc257f08fc5fbfa3411865480c1dc))
* **serve:** accept top-level reasoning_effort on chat requests ([#681](https://github.com/kindlingai/tessera/issues/681)) ([3422c92](https://github.com/kindlingai/tessera/commit/3422c92e718ba606dcb629cdbb5275bf32bfdfa7))
* **serve:** add --layers to keep only the first n layers ([#628](https://github.com/kindlingai/tessera/issues/628)) ([3753d52](https://github.com/kindlingai/tessera/commit/3753d52c10d107c9a56ecd381ada10c97aecdce2))
* **serve:** add a sequence penalty against verbatim loops ([#657](https://github.com/kindlingai/tessera/issues/657)) ([d052993](https://github.com/kindlingai/tessera/commit/d052993d48f1d4e90447a5f5167e6ec24c2beb73))
* **serve:** add Anthropic /v1/messages endpoint ([#684](https://github.com/kindlingai/tessera/issues/684)) ([f99f695](https://github.com/kindlingai/tessera/commit/f99f6950054e3bbc11f167167f304662509e0570))
* **serve:** add GET /v1/models/{id} model retrieval route ([#683](https://github.com/kindlingai/tessera/issues/683)) ([e149b8a](https://github.com/kindlingai/tessera/commit/e149b8a90c6b721caf0bbb1b48bdc49e5c170fa2))
* **serve:** add optional --api-key authentication for API routes ([#699](https://github.com/kindlingai/tessera/issues/699)) ([1afcba7](https://github.com/kindlingai/tessera/commit/1afcba7df76f3d90dca665fe6013588e2ae746f8))
* **serve:** add optional --cors-origin headers and OPTIONS preflight ([#711](https://github.com/kindlingai/tessera/issues/711)) ([566f97f](https://github.com/kindlingai/tessera/commit/566f97fa71213a989d68a67f48c74972f34ec00d))
* **serve:** let scope moves match short token sequences ([#654](https://github.com/kindlingai/tessera/issues/654)) ([4cda636](https://github.com/kindlingai/tessera/commit/4cda6368e0239942d55ce260d8871e87d73a58cd))
* **serve:** profile single requests with TESSERA_PROFILE=dynamic ([#627](https://github.com/kindlingai/tessera/issues/627)) ([1d21e9d](https://github.com/kindlingai/tessera/commit/1d21e9df4d1ff4989bb374e3df89e6a91f093a81))
* **serve:** refuse to boot when lowering falls off the fast path ([#728](https://github.com/kindlingai/tessera/issues/728)) ([0cc126e](https://github.com/kindlingai/tessera/commit/0cc126e8be11b39c5f3e969c63a87fe69c28e3e4))
* **serve:** refuse to boot when weights must stream ([#729](https://github.com/kindlingai/tessera/issues/729)) ([7254c84](https://github.com/kindlingai/tessera/commit/7254c84c140dc47cb5752e339017ad0d791cb29b))
* **serve:** report load steps for klein and embed models ([#620](https://github.com/kindlingai/tessera/issues/620)) ([71b94cc](https://github.com/kindlingai/tessera/commit/71b94cc908373e659ca0fc8dd2815340ed1f99fb))
* **serve:** report reasoning_tokens in completion_tokens_details ([#705](https://github.com/kindlingai/tessera/issues/705)) ([200e9fb](https://github.com/kindlingai/tessera/commit/200e9fb05a9ea782487b5634a6395ff9ed7901a9))
* **serve:** scope logit penalties to answer, thinking and tool calls ([#647](https://github.com/kindlingai/tessera/issues/647)) ([9c8b96e](https://github.com/kindlingai/tessera/commit/9c8b96e35506095cabde8318cff146ad031c78a8))
* **serve:** serve several models that take turns on one device ([#642](https://github.com/kindlingai/tessera/issues/642)) ([641b9d7](https://github.com/kindlingai/tessera/commit/641b9d70a319de623dcb9ebc0cd7ef8088de96a1))
* **serve:** support chunked transfer-encoding on HTTP request bodies ([#685](https://github.com/kindlingai/tessera/issues/685)) ([e86ab9a](https://github.com/kindlingai/tessera/commit/e86ab9a60094f56fad609efa3856142c7de3a7b5))
* **serve:** support min_tokens on chat and completion requests ([#682](https://github.com/kindlingai/tessera/issues/682)) ([cdce1ff](https://github.com/kindlingai/tessera/commit/cdce1ff75955f047fb8690fdc19f6388c876c8b3))
* **serve:** support parallel_tool_calls=false on chat completions ([#743](https://github.com/kindlingai/tessera/issues/743)) ([1f69661](https://github.com/kindlingai/tessera/commit/1f6966172031953449c5a99c2d86813b9f1147e9))
* **serve:** support required and named tool_choice on chat completions ([#686](https://github.com/kindlingai/tessera/issues/686)) ([3fe4a2a](https://github.com/kindlingai/tessera/commit/3fe4a2a20d7ab2498cf6ce0ffd3ce35eb73b5f49))
* **serve:** warn at boot when a prefill step leaves the fast path ([#673](https://github.com/kindlingai/tessera/issues/673)) ([a91162b](https://github.com/kindlingai/tessera/commit/a91162b390226c73518435351a5b7b08ada7a8e5))
* **tiers:** add a board that sets PR tiers as a GitHub App ([#738](https://github.com/kindlingai/tessera/issues/738)) ([a6c5687](https://github.com/kindlingai/tessera/commit/a6c5687d1a7baf524500ef472d1ec1674a4001d7))


### Bug Fixes

* **bundle:** bound sliding-window DFlash drafter KV context ([#691](https://github.com/kindlingai/tessera/issues/691)) ([0193c9a](https://github.com/kindlingai/tessera/commit/0193c9afc3f056019dac40885e090fc0a6253fd7))
* **bundle:** forward manifest in load_module ([#694](https://github.com/kindlingai/tessera/issues/694)) ([cdccbac](https://github.com/kindlingai/tessera/commit/cdccbac156bbc2f95034f189adb5796a6b14f366))
* **bundle:** map developer role to system when template lacks developer ([#693](https://github.com/kindlingai/tessera/issues/693)) ([132d980](https://github.com/kindlingai/tessera/commit/132d980249954e70632a795342a91b4f9ea13357))
* **checkpoint:** say what to do when a manifest mixes widths ([#659](https://github.com/kindlingai/tessera/issues/659)) ([29e321d](https://github.com/kindlingai/tessera/commit/29e321d520dfacce3e29cad48e2cdd9117c31b04))
* **ci:** run the build jobs on pushes and pull requests again ([#772](https://github.com/kindlingai/tessera/issues/772)) ([cdeb01c](https://github.com/kindlingai/tessera/commit/cdeb01c79ad0ad215241430e026e332fb6ff6463))
* **comm:** report a peer's reset stream as a link error ([#757](https://github.com/kindlingai/tessera/issues/757)) ([d891228](https://github.com/kindlingai/tessera/commit/d8912288d411d98263204c5378fba0cbe32889b5))
* **device:** honor the mxfp8 splits knob at prefill and explain attention declines ([#667](https://github.com/kindlingai/tessera/issues/667)) ([a031663](https://github.com/kindlingai/tessera/commit/a0316638f4720ffd3c843168b8261369216ecc3b))
* **engine:** cap sliding-window drafter taps to window size ([#690](https://github.com/kindlingai/tessera/issues/690)) ([f265230](https://github.com/kindlingai/tessera/commit/f26523075dbb6703e82e8e61c1d728a604bbdb59))
* **engine:** map slot zero in solo speculative loops under shared paged KV ([#745](https://github.com/kindlingai/tessera/issues/745)) ([241f6bb](https://github.com/kindlingai/tessera/commit/241f6bbc74f7e04250c8cdd73dbc4f0d128833c6))
* **engine:** wire paged KV lanes in BatchMtp and MtpDrafter ([#744](https://github.com/kindlingai/tessera/issues/744)) ([345d42a](https://github.com/kindlingai/tessera/commit/345d42a14859418e677124cf74e1f04b49e20968))
* **glm53-moe:** use z_chunks=0 sentinel for prefill finish ([#782](https://github.com/kindlingai/tessera/issues/782)) ([5016e68](https://github.com/kindlingai/tessera/commit/5016e68a33b06ef98647bdcdaeb734ba76193068))
* **host:** read integer buffers with every bit in the lockstep executor ([#649](https://github.com/kindlingai/tessera/issues/649)) ([bc19bb1](https://github.com/kindlingai/tessera/commit/bc19bb1eec21456559bf0050b1c981975bc37b3b))
* **lower:** decline kernels whose launch grid exceeds device limits ([#676](https://github.com/kindlingai/tessera/issues/676)) ([dde3df7](https://github.com/kindlingai/tessera/commit/dde3df7c070d3e1d85d700293d2faacc0ffe35d2))
* **lower:** keep a swallowed cover as fallback when favoring a rule ([#716](https://github.com/kindlingai/tessera/issues/716)) ([859f11d](https://github.com/kindlingai/tessera/commit/859f11d666be04e1f6840a037f1eebaf0b142758))
* **metal:** drain autorelease pool around Metal command buffers ([#702](https://github.com/kindlingai/tessera/issues/702)) ([4dc397f](https://github.com/kindlingai/tessera/commit/4dc397fd27d7f97ceb2c1130efa3006c4e79659c))
* **models:** apply interleaved RoPE to MLA indexer queries and keys ([#742](https://github.com/kindlingai/tessera/issues/742)) ([65a67ea](https://github.com/kindlingai/tessera/commit/65a67eaaaa8cd9f83fe62925ec6a344cd5fe3256))
* **models:** apply RoPE to MLA Lightning Indexer queries and keys ([#737](https://github.com/kindlingai/tessera/issues/737)) ([ff4350b](https://github.com/kindlingai/tessera/commit/ff4350beead0f6e809f93ca4fce1e19b08cefb65))
* **p2p:** cap block threads at 512 with launch bounds to prevent register overflow ([#633](https://github.com/kindlingai/tessera/issues/633)) ([5fbedf1](https://github.com/kindlingai/tessera/commit/5fbedf160253eaea8f84765f28c03d53718d9992))
* **plan,device:** keep unoverlapped collectives on lane 0 and cap gather grids ([#741](https://github.com/kindlingai/tessera/issues/741)) ([3d1c6cd](https://github.com/kindlingai/tessera/commit/3d1c6cd7e4a538b5e9b1ec899e28926887ad5e25))
* **recipe:** allow PyTorch weight files in HF lookup ([#734](https://github.com/kindlingai/tessera/issues/734)) ([5b19783](https://github.com/kindlingai/tessera/commit/5b19783f0cad001a4d4203172c05e1305cc722f4))
* **recipe:** build modules from the recipe directory ([#658](https://github.com/kindlingai/tessera/issues/658)) ([cf83c1f](https://github.com/kindlingai/tessera/commit/cf83c1f8c65e8fc283900e28d9bf1c5518698c74))
* **run,lower:** reuse loaded weight arenas on subset plans and free unread temp scratch ([#679](https://github.com/kindlingai/tessera/issues/679)) ([c5c8df6](https://github.com/kindlingai/tessera/commit/c5c8df6f7e9f4cd6775fbb0a0181bfb4a4342fdb))
* **serve:** refuse sampling under speculative decoding ([#624](https://github.com/kindlingai/tessera/issues/624)) ([4361586](https://github.com/kindlingai/tessera/commit/43615864d057201ea3a0899aeedef9e3a3bf3f9b))
* **serve:** set min_tokens in the /v1/messages answer params ([ea972a1](https://github.com/kindlingai/tessera/commit/ea972a117af111a983f8ad738959d20fbc8cdfa3))
* **serve:** size ranked layouts offline without opening peer sockets ([#750](https://github.com/kindlingai/tessera/issues/750)) ([ba8924e](https://github.com/kindlingai/tessera/commit/ba8924e8231ec0fd52282a694fa8d452c24e3ef2))
* **serve:** wait for follower ranks to finish loading before serving ([#739](https://github.com/kindlingai/tessera/issues/739)) ([f133d60](https://github.com/kindlingai/tessera/commit/f133d60d1456c7fd9764c386c29632b15e8b06c2))


### Performance

* **arx:** add coalesced FP8 wire format, 48-block grid, and stub support ([#713](https://github.com/kindlingai/tessera/issues/713)) ([d6ee492](https://github.com/kindlingai/tessera/commit/d6ee492576f00e6267f7c6d73e7a6fd1b85c557c))
* **attend:** add 8-row query-tiled fast_indexer with register Q and shared K ([#664](https://github.com/kindlingai/tessera/issues/664)) ([fa4764e](https://github.com/kindlingai/tessera/commit/fa4764e9635f4aeb4064be1296c29ca2583f2c04))
* **attend:** fuse single-split MLA/GQA epilogue, reverse row order, and use native BF16 MMA ([#663](https://github.com/kindlingai/tessera/issues/663)) ([a1094fa](https://github.com/kindlingai/tessera/commit/a1094fae59d37fdf19ec96594fd4e110dbb5d166))
* **attend:** keep at least 4 K-splits for prefill MLA and GQA attention ([#637](https://github.com/kindlingai/tessera/issues/637)) ([56fa148](https://github.com/kindlingai/tessera/commit/56fa1484359ac5832be4636ab08ddd54136614dc))
* **attend:** support paged KV in fast_mla_attend, fast_gqa_attend, and fast_indexer ([#651](https://github.com/kindlingai/tessera/issues/651)) ([aa09da1](https://github.com/kindlingai/tessera/commit/aa09da1ebd49fc64658063cd179ff7f28002f5ea))
* **attend:** widen fast_mla_attend to 8 warps, 32-key tiles, ldmatrix, and FP8 prefetch ([#662](https://github.com/kindlingai/tessera/issues/662)) ([fb30263](https://github.com/kindlingai/tessera/commit/fb30263867233b881e7a01a1748194ffb891a6b4))
* **build:** fix fixture test timeouts for eg2 and klein flow ([#653](https://github.com/kindlingai/tessera/issues/653)) ([9fa34e2](https://github.com/kindlingai/tessera/commit/9fa34e226142758e3cff6eea635f68b9f3d8348a))
* **checkpoint:** read trellis weights directly into header-prefixed buffers ([#696](https://github.com/kindlingai/tessera/issues/696)) ([7581197](https://github.com/kindlingai/tessera/commit/758119798fa81ec46b5e4ef9839443da5aea8fcb))
* **device-linear:** add Blackwell 128x128 native MXFP8 MMA prefill kernel ([#762](https://github.com/kindlingai/tessera/issues/762)) ([413e55a](https://github.com/kindlingai/tessera/commit/413e55ab1e9a62616e46d81c7c861ca3b2d515a8))
* **device-linear:** add pre-rotated Blackwell mma_mx8 dense trellis prefill ([#678](https://github.com/kindlingai/tessera/issues/678)) ([e7960ae](https://github.com/kindlingai/tessera/commit/e7960ae2b9de0adca95d5dc1c68ad7c5943d0a12))
* **device-linear:** add widened 64x64 BF16 MMA stacked matmul prefill kernels ([#774](https://github.com/kindlingai/tessera/issues/774)) ([435da91](https://github.com/kindlingai/tessera/commit/435da917f146008fb1df523792a4281973fe9a50))
* **device:** add 64x64 staged-X prefill kernel for MXFP8 matmul ([#639](https://github.com/kindlingai/tessera/issues/639)) ([cf0f441](https://github.com/kindlingai/tessera/commit/cf0f44129c8adef9da7eb441f56c4af3258b852b))
* **device:** add Tensor-Core BF16 Lightning Indexer rule for CUDA ([#632](https://github.com/kindlingai/tessera/issues/632)) ([a8ad2e6](https://github.com/kindlingai/tessera/commit/a8ad2e69d1364dc2fe2dd6effe85605ac297a032))
* **device:** double P2P slot size to 16 MiB for 1-chunk FP8 all-reduce ([#773](https://github.com/kindlingai/tessera/issues/773)) ([4f43b09](https://github.com/kindlingai/tessera/commit/4f43b0900b9e0abd2a222101029bdaabbeef7e38))
* **device:** double-buffer MLA KV with cp.async and fuse 512-dim slice ([#780](https://github.com/kindlingai/tessera/issues/780)) ([bc08e40](https://github.com/kindlingai/tessera/commit/bc08e40f27b20ac7142ab3f90abfdfc0ceeddfa7))
* **device:** fuse row-batch permute and slice views into stacked matmul ([#764](https://github.com/kindlingai/tessera/issues/764)) ([bd9ec0b](https://github.com/kindlingai/tessera/commit/bd9ec0b4638d7af403f44bef676c7c84b4385320))
* **device:** pipeline and vectorize persistent grid sums over depth 4 ([#695](https://github.com/kindlingai/tessera/issues/695)) ([001333e](https://github.com/kindlingai/tessera/commit/001333e2cf7e281d4a36f8a709d2157665eedad4))
* **device:** support ring-buffer KV caches in CUDA MLA and GQA attention ([#776](https://github.com/kindlingai/tessera/issues/776)) ([ba9fec5](https://github.com/kindlingai/tessera/commit/ba9fec50a6e3259ad0368c5a11df95e089d0aebf))
* **embed:** preserve compact checkpoint pins and fix turned kernel row-count collisions ([#719](https://github.com/kindlingai/tessera/issues/719)) ([31dfa32](https://github.com/kindlingai/tessera/commit/31dfa32a38d31f0cd6977aa09c8ca2e21a5dc03e))
* **engine:** broadcast and upload only dirty page-table ranges ([#708](https://github.com/kindlingai/tessera/issues/708)) ([d7e482e](https://github.com/kindlingai/tessera/commit/d7e482e3cd8e97cb04e8f4c0aaa6e9ef9522b27e))
* **engine:** bucket prefill rows in steps of 64 up to 512 ([#665](https://github.com/kindlingai/tessera/issues/665)) ([2c4a368](https://github.com/kindlingai/tessera/commit/2c4a368497c2bdcafd2ebc79528b960f90e9c1da))
* **engine:** grow paged KV slots once per batch instead of per row ([#697](https://github.com/kindlingai/tessera/issues/697)) ([b345b95](https://github.com/kindlingai/tessera/commit/b345b95459f6cb7b981f081bf385642470d131eb))
* **engine:** skip the output head on prefill chunks whose pick is dropped ([#669](https://github.com/kindlingai/tessera/issues/669)) ([bbe3bb6](https://github.com/kindlingai/tessera/commit/bbe3bb6d6f5cff24b463c1efd5d977dd82781ea9))
* **glm53-moe,gpukit:** use Blackwell mma_mx8 FP8 Tensor Cores for MoE prefill ([#675](https://github.com/kindlingai/tessera/issues/675)) ([5ba9f05](https://github.com/kindlingai/tessera/commit/5ba9f05c64cf6920995033dbc41569568a151066))
* **glm53-moe:** coalesce fc2_pf writes, fuse output turn, and widen route_pf ([#779](https://github.com/kindlingai/tessera/issues/779)) ([c25d411](https://github.com/kindlingai/tessera/commit/c25d411dd92b9a269bd17ded00c1d67cb0ea3ed5))
* **glm53-moe:** coalesce prefill FC2 partial stores through shared memory ([#760](https://github.com/kindlingai/tessera/issues/760)) ([9298388](https://github.com/kindlingai/tessera/commit/929838861f48f08c6f80d79f4915a7b2a8471eae))
* **glm53-moe:** fuse 16x256 BF16 prefill router and k2 hot dispatch ([#674](https://github.com/kindlingai/tessera/issues/674)) ([a99e7f8](https://github.com/kindlingai/tessera/commit/a99e7f84bbf218125a51a4d64c727d29615c1d0d))
* **glm53-moe:** pre-turn MXFP8 activations once per slot for prefill fc1 ([#712](https://github.com/kindlingai/tessera/issues/712)) ([f17ab8d](https://github.com/kindlingai/tessera/commit/f17ab8d87a6c90a996b2bd6119110af377fbe435))
* **glm53-moe:** support 2048-row prefill with 64-token slots and fused fc1_pf ([#661](https://github.com/kindlingai/tessera/issues/661)) ([c337b4b](https://github.com/kindlingai/tessera/commit/c337b4b8bb624777731a88e65f7ba8eac966771a))
* **glm53-moe:** support 512 rows and 32-token NT=4 slots for prefill ([#641](https://github.com/kindlingai/tessera/issues/641)) ([d6ce02e](https://github.com/kindlingai/tessera/commit/d6ce02e71b11d9557b53177bb5f285da266e4407))
* **glm53-moe:** tile fc1 and fc2 over 16-token dual slots for prefill ([#635](https://github.com/kindlingai/tessera/issues/635)) ([4944295](https://github.com/kindlingai/tessera/commit/494429597920f4c5093824be020ac41b8e90dad4))
* **gpukit,run,kv:** batch KV page transfers over pinned async DMA ([#765](https://github.com/kindlingai/tessera/issues/765)) ([60c9d7e](https://github.com/kindlingai/tessera/commit/60c9d7e98d857b880dfed38799a810a8214b8668))
* **kernels:** cache pass-1 loads in registers for lane and block RMS norm ([#751](https://github.com/kindlingai/tessera/issues/751)) ([fed8267](https://github.com/kindlingai/tessera/commit/fed82671a73efe96c588a3385914edaee656f86c))
* **kernels:** enable vectorized x4 strided views for narrow float forms ([#753](https://github.com/kindlingai/tessera/issues/753)) ([e0d64bd](https://github.com/kindlingai/tessera/commit/e0d64bdd20e6ec7ce7a9af5e842c9d967edf0992))
* **kernels:** use 11-bit atomic shared histograms in radix_top_k ([#754](https://github.com/kindlingai/tessera/issues/754)) ([43c2781](https://github.com/kindlingai/tessera/commit/43c27815ae8aa516abee1fce9a08aae55f96508c))
* **kv,engine:** prioritize and promote hot and shared pages in TIER_HOST ([#775](https://github.com/kindlingai/tessera/issues/775)) ([8e8f0d8](https://github.com/kindlingai/tessera/commit/8e8f0d86a1e53b2d37326a78d4c61d4ef61b3fd5))
* **kv:** index retained prefixes in a compressed chunk trie ([#707](https://github.com/kindlingai/tessera/issues/707)) ([518c718](https://github.com/kindlingai/tessera/commit/518c7181b8779c441bf1b7c1d751ceb9aa95100f))
* **kv:** track active and reclaimable page counts in O(1) ([#698](https://github.com/kindlingai/tessera/issues/698)) ([b3b49ad](https://github.com/kindlingai/tessera/commit/b3b49ad0697f5c50f44c2ba79a5cbac450587612))
* **linear:** add Metal tile-streaming trellis decode and MMA prefill kernels ([#704](https://github.com/kindlingai/tessera/issues/704)) ([df0b58a](https://github.com/kindlingai/tessera/commit/df0b58a638d6da1f4896856b29108f79f67089c9))
* **lower:** check the grid only for each node's winning cover ([#677](https://github.com/kindlingai/tessera/issues/677)) ([ad462cc](https://github.com/kindlingai/tessera/commit/ad462ccbd768241050caa5cd6c35ed1e33ce8bd3))
* **lower:** close rotated matmul chains before elementwise fusion ([#763](https://github.com/kindlingai/tessera/issues/763)) ([5b2d1e4](https://github.com/kindlingai/tessera/commit/5b2d1e42ba1394be1af62a3f72416fbd2dee7df2))
* **lower:** use ring-buffer KV caches for sliding-window attention ([#732](https://github.com/kindlingai/tessera/issues/732)) ([f0c5586](https://github.com/kindlingai/tessera/commit/f0c5586f5719a9ab3bba3722f7aa164da3b1843c))
* **p2p:** add 16-byte wire transfers and 4-rank reduce-scatter/all-gather ([#626](https://github.com/kindlingai/tessera/issues/626)) ([4afc868](https://github.com/kindlingai/tessera/commit/4afc868145f1248da4a5226e9e2e3876213cc651))
* **p2p:** pack FP8/BF16 chunks per slot and tune scatter grid ([#671](https://github.com/kindlingai/tessera/issues/671)) ([6c19f09](https://github.com/kindlingai/tessera/commit/6c19f0933f977f49f8eac3cff8e1fd8c20604b4f))
* **prefill:** raise FAST_MAX_ROWS and wide block norm cap to 2048 ([#670](https://github.com/kindlingai/tessera/issues/670)) ([87d29ff](https://github.com/kindlingai/tessera/commit/87d29ff0137530f60bf9a211289c4565df85e55c))
* **rules:** extend fast_mla_attend, block norm, and fast_mm to prefill batches ([#622](https://github.com/kindlingai/tessera/issues/622)) ([75e1e27](https://github.com/kindlingai/tessera/commit/75e1e2729d82a7f1b1f2276a91a23a7ff92c2bf8))
* **serve:** pre-warm prefill and decode plans on all ranks at boot ([#749](https://github.com/kindlingai/tessera/issues/749)) ([08909cb](https://github.com/kindlingai/tessera/commit/08909cbb9f7f9bdaf8396629788175b523848bd2))

## [0.4.4](https://github.com/kindlingai/tessera/compare/v0.4.3...v0.4.4) (2026-11-25)


### Features

* **bundle:** pick built-in response templates by chat template, GGUF included ([#583](https://github.com/kindlingai/tessera/issues/583)) ([ff792a7](https://github.com/kindlingai/tessera/commit/ff792a7dd0f40640e3725a77f13d1fd33fc993eb))
* **checkpoint:** support manifests on remote HTTP exlr8 releases ([#610](https://github.com/kindlingai/tessera/issues/610)) ([18b69a0](https://github.com/kindlingai/tessera/commit/18b69a0e653ce3a20a18167e46efc171142cb81f))
* **cli:** serve the commands and tasks as MCP tools over stdio ([#617](https://github.com/kindlingai/tessera/issues/617)) ([209bc3c](https://github.com/kindlingai/tessera/commit/209bc3c4f049270d35831514471c3e77611716dd))
* **device:** add grouped SYRK and BF16 routed-expert kernels ([#600](https://github.com/kindlingai/tessera/issues/600)) ([6bc90ba](https://github.com/kindlingai/tessera/commit/6bc90ba0b2c60668d68ed57952ac88b5374c91dc))
* **engine:** interleave chunked prefill with active decode in BatchMtp ([#611](https://github.com/kindlingai/tessera/issues/611)) ([08c93bd](https://github.com/kindlingai/tessera/commit/08c93bd661c75de71f73da182218c734190e1329))
* **graph:** add Role::Calib taps to MLA and Qwen4 MoE layers ([#598](https://github.com/kindlingai/tessera/issues/598)) ([2c909be](https://github.com/kindlingai/tessera/commit/2c909be730d513a329687324f8c6a2a9877d9608))
* **hessians:** add Hessian file writers and the host calibration driver ([#601](https://github.com/kindlingai/tessera/issues/601)) ([47dcb31](https://github.com/kindlingai/tessera/commit/47dcb31698ff94b06b2ffd6f4c15a7b148d25d34))
* **hessians:** add the CUDA runner, kernel bench and parity gate ([#590](https://github.com/kindlingai/tessera/issues/590)) ([7b6d470](https://github.com/kindlingai/tessera/commit/7b6d4700c140d1ef92974bfa19d554dad0d339fe))
* **kv:** support shared paged KV pool capacity via --kv-cache-tokens ([#608](https://github.com/kindlingai/tessera/issues/608)) ([6009d0d](https://github.com/kindlingai/tessera/commit/6009d0df3fd89ec99e538465f61c1b110b523141))
* **serve:** forward clear_thinking chat_template_kwargs ([#613](https://github.com/kindlingai/tessera/issues/613)) ([51ac85f](https://github.com/kindlingai/tessera/commit/51ac85f1a4ba867eac2d642af38208b90a8934b6))


### Bug Fixes

* **device:** keep NaN and one overflow rule for FP16 sum wires ([#616](https://github.com/kindlingai/tessera/issues/616)) ([8a69c2c](https://github.com/kindlingai/tessera/commit/8a69c2c2a07c2238960a1fcb88db32595c3e7087))
* **docker:** install libibverbs runtime and providers in GPU images ([#609](https://github.com/kindlingai/tessera/issues/609)) ([4c679f5](https://github.com/kindlingai/tessera/commit/4c679f500e212158f823200acd963087e3bd058b))
* **graph:** shard residual matmuls read through row gather after trim ([#615](https://github.com/kindlingai/tessera/issues/615)) ([ecd205a](https://github.com/kindlingai/tessera/commit/ecd205a2f8c175775548dc952123814359499781))
* **lower:** keep MoE residual stages in the pinned router form ([#599](https://github.com/kindlingai/tessera/issues/599)) ([c3fbbaa](https://github.com/kindlingai/tessera/commit/c3fbbaa9867b79c9c0f15607dee852bee65ed3cc))
* **recipe:** fetch exlr8 expert widths required by manifest ([#612](https://github.com/kindlingai/tessera/issues/612)) ([224b4fa](https://github.com/kindlingai/tessera/commit/224b4fae5271e7f62d5e1526339306b96b5d4995))


### Performance

* **device:** add cross-CTA split-K for narrow BF16 Tensor-Core matmuls ([#602](https://github.com/kindlingai/tessera/issues/602)) ([da9bea6](https://github.com/kindlingai/tessera/commit/da9bea63af09235238bc80a437430e0a0342efcd))
* **device:** add FP16 wire transport for P2P all-reduce ([#595](https://github.com/kindlingai/tessera/issues/595)) ([fb0756c](https://github.com/kindlingai/tessera/commit/fb0756c92a84a9f1c48e1ab1988b1c08aef1c13a))
* **device:** add opt-in BF16 wire transport for P2P all-reduce ([#592](https://github.com/kindlingai/tessera/issues/592)) ([7ef5bff](https://github.com/kindlingai/tessera/commit/7ef5bfff4711987533f16c186a2028e0559f9944))
* **device:** add Tensor-Core grouped-Q split-K GQA attention for head_dim 128 ([#605](https://github.com/kindlingai/tessera/issues/605)) ([79341eb](https://github.com/kindlingai/tessera/commit/79341eb0d6199ed19c785e761a0cb15343bfd96a))
* **device:** add Tensor-Core grouped-Q split-K MLA attention kernel ([#587](https://github.com/kindlingai/tessera/issues/587)) ([a1c59af](https://github.com/kindlingai/tessera/commit/a1c59afbf050e8328b615efa9a95996b8463150e))
* **device:** use 16x16 BF16 Tensor-Core MMA for stacked_lanes ([#603](https://github.com/kindlingai/tessera/issues/603)) ([dc2113e](https://github.com/kindlingai/tessera/commit/dc2113eebf75f6b8684b483f796fabc9f70d7f1f))
* **device:** use 16x32 BF16 Tensor-Core MMA for stacked_wide ([#594](https://github.com/kindlingai/tessera/issues/594)) ([b6ac50c](https://github.com/kindlingai/tessera/commit/b6ac50c858e5f65daa596b88c572cdeebdb4a32f))
* **device:** vectorize MLA FP8 KV loads, use __expf, and cut barriers ([#597](https://github.com/kindlingai/tessera/issues/597)) ([7f68235](https://github.com/kindlingai/tessera/commit/7f68235dab4c68be34488faae2f3dcfacce12b0f))
* **device:** widen MXFP8 split-K to N&lt;4096 and add r16 split-K ([#591](https://github.com/kindlingai/tessera/issues/591)) ([02a4074](https://github.com/kindlingai/tessera/commit/02a407451551ad4eeb9e698ed092ddf63153e0f3))
* **engine:** wire DFlash selector log-probs into SpecLen confidence buckets ([#588](https://github.com/kindlingai/tessera/issues/588)) ([4416f68](https://github.com/kindlingai/tessera/commit/4416f68fecb917dda068d461a9a747cc60346192))
* **glm53-moe:** use Tensor-Core split-K and register top-k in glm53_route ([#607](https://github.com/kindlingai/tessera/issues/607)) ([de386a0](https://github.com/kindlingai/tessera/commit/de386a0053b759c12c0ef0ca0ffad4f248d81e4d))
* **kernels:** cache pass-1 sums in registers for add_rms_norm ([#604](https://github.com/kindlingai/tessera/issues/604)) ([c1e4ef8](https://github.com/kindlingai/tessera/commit/c1e4ef8f2c4be8df6e867653c05678400995c69d))
* **kernels:** parallelize argmax reduction across 256 threads per row ([#589](https://github.com/kindlingai/tessera/issues/589)) ([3f70bb6](https://github.com/kindlingai/tessera/commit/3f70bb6aca3ac6b63213bb85cee46ca9bdd95407))
* **kernels:** parallelize chunk_top across 128 threads and cache merge_top in shared memory ([#606](https://github.com/kindlingai/tessera/issues/606)) ([61c163a](https://github.com/kindlingai/tessera/commit/61c163ac80c15889246c19f8edb3a5ec1e693819))

## [0.4.3](https://github.com/kindlingai/tessera/compare/v0.4.2...v0.4.3) (2026-11-25)


### Features

* **attention:** fuse Lightning Indexer scoring over kept keys ([#553](https://github.com/kindlingai/tessera/issues/553)) ([3e875ea](https://github.com/kindlingai/tessera/commit/3e875ea1c0e6e82b52ba08d77b51bacc8f3e8ed9))
* **attention:** support narrow bf16 and fp8 KV in listed attention ([#557](https://github.com/kindlingai/tessera/issues/557)) ([8aa647e](https://github.com/kindlingai/tessera/commit/8aa647e0ef28a554379d6b3df7a11a25f7168e39))
* **bundle:** add Qwen3 and Qwen3.5 tool calling ([#572](https://github.com/kindlingai/tessera/issues/572)) ([c982121](https://github.com/kindlingai/tessera/commit/c982121380363b289bb2383984c5d623fe24d050))
* **calibrate:** check device kernels against the host and fallbacks ([#556](https://github.com/kindlingai/tessera/issues/556)) ([115be99](https://github.com/kindlingai/tessera/commit/115be99d5991d93b9f2598ba6001f7af3f8fb844))
* **checkpoint:** add quantization_config tensor-pairing adapter ([#544](https://github.com/kindlingai/tessera/issues/544)) ([a06433b](https://github.com/kindlingai/tessera/commit/a06433bc47a4ab0274ec0ba34fa3cb74cd8683af))
* **cli:** route a bare prompt through Gemma to a tesserax command ([#563](https://github.com/kindlingai/tessera/issues/563)) ([7b51496](https://github.com/kindlingai/tessera/commit/7b51496f9f2d20eb9a8ce235e5ee7f9dd97bbf98))
* **cli:** run routed tasks in-process and answer from their results ([#586](https://github.com/kindlingai/tessera/issues/586)) ([71ecb20](https://github.com/kindlingai/tessera/commit/71ecb20d72f0d87ca179441be0c00f1949f8db0e))
* **kernels:** add radix-select large-k TopK kernel ([#559](https://github.com/kindlingai/tessera/issues/559)) ([31e4a6c](https://github.com/kindlingai/tessera/commit/31e4a6ccacc796839c65a9537ad7a8c38f422231))
* **kernels:** fuse residual add and RMSNorm with multi-output lowering ([#569](https://github.com/kindlingai/tessera/issues/569)) ([85bd1f9](https://github.com/kindlingai/tessera/commit/85bd1f9469b3da46b754299305e417e5e28d146d))
* **lint:** let spec files hold near-copies of each other ([#524](https://github.com/kindlingai/tessera/issues/524)) ([1a37c5e](https://github.com/kindlingai/tessera/commit/1a37c5efd2d24597a1c042ba2eef206346090347))
* **serve:** add --kv-dtype flag and merge recipe float pins ([#564](https://github.com/kindlingai/tessera/issues/564)) ([c69f751](https://github.com/kindlingai/tessera/commit/c69f751dbcd209737a39665d428204eb358e97bc))
* **serve:** add DeepSeek V3 tool calling ([#573](https://github.com/kindlingai/tessera/issues/573)) ([a422cea](https://github.com/kindlingai/tessera/commit/a422cea70a5e931bde4705d1e058935d754dafdf))
* **serve:** add generic response-template tool calling ([#561](https://github.com/kindlingai/tessera/issues/561)) ([b0b58be](https://github.com/kindlingai/tessera/commit/b0b58be5f959a9524e47bf24d6f6119883e29264))
* **serve:** add GLM 5.3 tool calling ([#574](https://github.com/kindlingai/tessera/issues/574)) ([180eb95](https://github.com/kindlingai/tessera/commit/180eb95ec143c182e8deb3702cc691e2c3118769))
* **serve:** add SmolLM2 tool calling through a recipe ([#575](https://github.com/kindlingai/tessera/issues/575)) ([5ec1630](https://github.com/kindlingai/tessera/commit/5ec16305ee392cdd3ee89051252efaca71d5b0cc))
* **serve:** add tool calling for Granite ([#576](https://github.com/kindlingai/tessera/issues/576)) ([6229aee](https://github.com/kindlingai/tessera/commit/6229aeeb83fa894d100eea141364b8e6649f3a03))


### Bug Fixes

* **bundle:** strip regex thinking openers from reasoning ([#566](https://github.com/kindlingai/tessera/issues/566)) ([42c4197](https://github.com/kindlingai/tessera/commit/42c41973b446939b86de410976baec8f805ff3a0))
* **device:** leave bf16 GEMV widths off 256 to lanes ([#546](https://github.com/kindlingai/tessera/issues/546)) ([76fab3a](https://github.com/kindlingai/tessera/commit/76fab3a5abbb90dc4c54fe24aeeebe8549218e7f))
* **lower:** plan guessed GPU devices on the runtime's platform ([#554](https://github.com/kindlingai/tessera/issues/554)) ([64f9f5d](https://github.com/kindlingai/tessera/commit/64f9f5d8e7515279a2e3a828877879679bb4d480))
* **plan:** price fast_gemv, fast_stacked and stacked launches ([#571](https://github.com/kindlingai/tessera/issues/571)) ([0dd1409](https://github.com/kindlingai/tessera/commit/0dd1409888d0303374886aab958ee72c5e4b0649))
* **qwen4_exp:** size the PLE hash from the checkpoint and open the release once ([#547](https://github.com/kindlingai/tessera/issues/547)) ([09377df](https://github.com/kindlingai/tessera/commit/09377df86f7ba1c45c0bdce86a4e4b2dca936cc5))


### Performance

* **device:** add recursive-doubling butterfly P2P all-reduce ([#567](https://github.com/kindlingai/tessera/issues/567)) ([2b03ab4](https://github.com/kindlingai/tessera/commit/2b03ab49a0e41f4152a282119dbf5cfe05baf707))
* **device:** add split-K for narrow MXFP8 small-batch matmuls ([#585](https://github.com/kindlingai/tessera/issues/585)) ([2effe5f](https://github.com/kindlingai/tessera/commit/2effe5fccf8e5ed6a6dcf252d3c45a659d3b6205))
* **device:** implement CUDA/HIP graph-capturable P2P all-gather ([#584](https://github.com/kindlingai/tessera/issues/584)) ([224f78a](https://github.com/kindlingai/tessera/commit/224f78aa6265951fc9a238fcc866bde23fbb0e79))
* **device:** make P2P all-reduce CUDA/HIP graph capturable ([#582](https://github.com/kindlingai/tessera/issues/582)) ([b691203](https://github.com/kindlingai/tessera/commit/b691203b19c85e2e36bace5098e6d8213c3f3beb))
* **device:** sum MCG trellis halves on the FMA pipe ([#555](https://github.com/kindlingai/tessera/issues/555)) ([da5bfd3](https://github.com/kindlingai/tessera/commit/da5bfd3e6e751a0904816d55222f052006c89ef2))
* **glm53-moe:** fuse plan into route and finish into fc2 ([#565](https://github.com/kindlingai/tessera/issues/565)) ([b1ac13a](https://github.com/kindlingai/tessera/commit/b1ac13a42b77dedef02e9ca827cc5038997f2897))
* **glm53-moe:** restore parallel finish and cache route scores in registers ([#580](https://github.com/kindlingai/tessera/issues/580)) ([c5e405b](https://github.com/kindlingai/tessera/commit/c5e405bf102adf99babe980d7070a0fecd1d23f6))

## [0.4.2](https://github.com/kindlingai/tessera/compare/v0.4.1...v0.4.2) (2026-11-24)


### Features

* **cli:** add tesserax --version and a teleport verb ([#529](https://github.com/kindlingai/tessera/issues/529)) ([f8446b9](https://github.com/kindlingai/tessera/commit/f8446b978260b5e4ae759c1d4e5b240d21510e0d))
* **deploy:** build the tesserax image for ROCm as well as CUDA ([#530](https://github.com/kindlingai/tessera/issues/530)) ([96e3665](https://github.com/kindlingai/tessera/commit/96e3665e568f5a8de9a9e1fda5e9b6a37ffa1f5b))
* **dflash:** add Qwen 3.8 melded spine and compressed drafter primitives ([#540](https://github.com/kindlingai/tessera/issues/540)) ([de9616c](https://github.com/kindlingai/tessera/commit/de9616c14f94a4e426ae6925d69810886bd4d518))
* **gpukit:** bind GPU threads and pinned allocations to local NUMA node ([#541](https://github.com/kindlingai/tessera/issues/541)) ([417db6f](https://github.com/kindlingai/tessera/commit/417db6fc0ac3f1b8670779aec3cd8b7402501d37))
* **lower:** add fast-path lowering diagnostics, CLI flag, and boot warning ([#523](https://github.com/kindlingai/tessera/issues/523)) ([8cb9c9a](https://github.com/kindlingai/tessera/commit/8cb9c9a598bbc95b6d2b478d8db4fe5a7bf97ed3))
* **maps:** task maps, a checker and a query command ([#520](https://github.com/kindlingai/tessera/issues/520)) ([ad98139](https://github.com/kindlingai/tessera/commit/ad98139d7ec6b4717aa81b14bb4685f3fb34f173))


### Bug Fixes

* **checkpoint:** decode exlr8 FP8_BLOCK and FP8_ROW in Release::packed ([#545](https://github.com/kindlingai/tessera/issues/545)) ([5f34e59](https://github.com/kindlingai/tessera/commit/5f34e59677b0e7ebb97953b823570e73636d89c2))
* **comm:** fast-fail and bound timeouts in TCP tests ([#537](https://github.com/kindlingai/tessera/issues/537)) ([b186ba4](https://github.com/kindlingai/tessera/commit/b186ba4d698ae6718a78042aeeec52ad0a668c9d))
* **engine:** start PLE context fresh when a slot is reused ([#532](https://github.com/kindlingai/tessera/issues/532)) ([9e33ad6](https://github.com/kindlingai/tessera/commit/9e33ad64439240962a95c34215ac50e202c0ef2d))


### Performance

* **calibrate:** skip known steps, cache source hashes, and optimize dev JIT ([#536](https://github.com/kindlingai/tessera/issues/536)) ([ee4352c](https://github.com/kindlingai/tessera/commit/ee4352cf5ed1e7982a6e6a6f3201e371b99fad29))

## [0.4.1](https://github.com/kindlingai/tessera/compare/v0.4.0...v0.4.1) (2026-11-24)


### Features

* **qwen4_exp:** serve Qwen3.8-Flash-Next EXLR8 with PLE store and CUDA MoE trellis ([#508](https://github.com/kindlingai/tessera/issues/508)) ([ce53018](https://github.com/kindlingai/tessera/commit/ce53018b45a5321371213e2352194aaced73d8a4))
