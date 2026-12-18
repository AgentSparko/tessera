# frontend

The frontend is responsible for loading weights, mapping KV caches to real memory or storage,
speaking front-end protocols like HTTP, WebSockets or image formats, and translating inputs
like text and images to tokens for the engine to work with.

<!-- crate table -->
<table>
<tr><th>Folder</th><th>Crate</th><th>Description</th></tr>
<tr><td colspan="3"><a href="bundle"><b>bundle/</b></a></td></tr>
<tr><td>&emsp;<a href="bundle/bundle">bundle/</a></td><td>tessera-bundle</td><td>A Hugging Face model directory as graph, weights and tokenizer</td></tr>
<tr><td>&emsp;<a href="bundle/core">core/</a></td><td>tessera-bundle-core</td><td>Bundle, weights and registries that model families share</td></tr>
<tr><td>&emsp;<a href="bundle/dense">dense/</a></td><td>tessera-bundle-dense</td><td>Dense decoder families, GGUF files and step taps</td></tr>
<tr><td>&emsp;<a href="bundle/draft">draft/</a></td><td>tessera-bundle-draft</td><td>Draft models that speculate for a target model</td></tr>
<tr><td>&emsp;<a href="bundle/moe">moe/</a></td><td>tessera-bundle-moe</td><td>Latent-attention and routed-expert families</td></tr>
<tr><td colspan="3"><a href="chat"><b>chat/</b></a></td></tr>
<tr><td>&emsp;<a href="chat/chat">chat/</a></td><td>tessera-chat</td><td>Chat templates and the replies a model writes back</td></tr>
<tr><td>&emsp;<a href="chat/formats">formats/</a></td><td>tessera-chat-formats</td><td>Built-in reply formats for model families</td></tr>
<tr><td>&emsp;<a href="chat/kimi">kimi/</a></td><td>tessera-chat-kimi</td><td>Kimi K3 chat renderer and reply format</td></tr>
<tr><td><a href="checkpoint">checkpoint/</a></td><td>tessera-checkpoint</td><td>Reads weights from safetensors files</td></tr>
<tr><td><a href="cli">cli/</a></td><td>tessera-cli</td><td>Installs the tesserax command from the tessera-command release it names</td></tr>
<tr><td><a href="comm">comm/</a></td><td>tessera-frontend-comm</td><td>Joins ranks over TCP or a shared file for the engine</td></tr>
<tr><td><a href="command">command/</a></td><td>tessera-command</td><td>The tesserax command: opens a recipe, then serves, fetches or runs tasks</td></tr>
<tr><td><a href="eval">eval/</a></td><td>tessera-eval</td><td>Measures a recipe's model: batch speed, and parity with a reference</td></tr>
<tr><td><a href="exlr8">exlr8/</a></td><td>tessera-exlr8</td><td>Reads exlr8 releases: trellis, block and fp8 matrices</td></tr>
<tr><td><a href="fitq">fitq/</a></td><td>tessera-fitq</td><td>Reads FITQ 1.0 containers: trellis, plain8 and row tables</td></tr>
<tr><td><a href="grammar">grammar/</a></td><td>tessera-grammar</td><td>Grammars that limit which tokens a decode step may pick</td></tr>
<tr><td><a href="http">http/</a></td><td>tessera-http</td><td>HTTP/1.1 server with keep-alive and SSE, and HTTPS client agents</td></tr>
<tr><td><a href="images">images/</a></td><td>tessera-images</td><td>Image generation: FLUX, Qwen-Image and sprite painters</td></tr>
<tr><td><a href="loopguard">loopguard/</a></td><td>tessera-loopguard</td><td>Loop guard: breaks verbatim loops inside the think block</td></tr>
<tr><td><a href="overlay">overlay/</a></td><td>tessera-overlay</td><td>Weight overlays for LoRA, spectral edits, deltas and replacements</td></tr>
<tr><td><a href="pagecache">pagecache/</a></td><td>tessera-pagecache</td><td>Reads and maps files, and evicts their pages from the OS cache</td></tr>
<tr><td><a href="realtime">realtime/</a></td><td>tessera-realtime</td><td>OpenAI Realtime WebSocket sessions for streaming transcription and speech</td></tr>
<tr><td><a href="recipe">recipe/</a></td><td>tessera-recipe</td><td>A model, weights, and plan and serve settings, from disk or git</td></tr>
<tr><td><a href="registry">registry/</a></td><td>tessera-frontend-registry</td><td>Link-time registry macros for frontend crates</td></tr>
<tr><td><a href="routes">routes/</a></td><td>tessera-routes</td><td>OpenAI and Anthropic shaped HTTP routes over a loaded model</td></tr>
<tr><td><a href="script">script/</a></td><td>tessera-script</td><td>Operator scripts called with plain data and float arrays</td></tr>
<tr><td><a href="serve">serve/</a></td><td>tessera-serve</td><td>Loads tasks over ranks, then serves them on HTTP</td></tr>
<tr><td><a href="settings">settings/</a></td><td>tessera-frontend-settings</td><td>Settings read once from the environment, passed down</td></tr>
<tr><td><a href="speech">speech/</a></td><td>tessera-speech</td><td>Drama-3 prompt formatting, voices, and speech HTTP routes</td></tr>
<tr><td><a href="task-derive">task-derive/</a></td><td>tessera-task-derive</td><td>#[derive(Task)] for tesserax task and command arguments</td></tr>
<tr><td><a href="tasks">tasks/</a></td><td>tessera-tasks</td><td>Text in, answers out: generation and tagging over a loaded model</td></tr>
<tr><td><a href="tern">tern/</a></td><td>tessera-tern</td><td>Tern views for the tesserax command</td></tr>
<tr><td><a href="tokenize">tokenize/</a></td><td>tessera-tokenize</td><td>Text to tokens: Hugging Face vocabularies and spaCy's rules</td></tr>
<tr><td><a href="video">video/</a></td><td>tessera-video</td><td>MiniMax-H3 video and sound from a prompt, and its HTTP route</td></tr>
<tr><td><a href="ws">ws/</a></td><td>tessera-ws</td><td>Sans-I/O RFC 6455 WebSocket framing, handshake, and TCP transport</td></tr>
</table>
