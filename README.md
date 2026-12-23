# Inkling 2 Mini on an Intel laptop: Arc iGPU + NPU (Core Ultra 7 155H)

A from-scratch port of the text model of `thinkingmachines/Inkling-2-Mini` (26.4B parameters, 48 layer passes per token). The main model runs on the iGPU, the
draft model that guesses ahead runs on the NPU, and the CPU only samples. `--npu-only` keeps the GPU free and runs everything on the NPU (slower, `src/runtime.py`).

    ./inkling "question"          one answer
    ./inkling                     chat (/reset, /quit); follow-ups only process the new message
    ./inkling --help              --effort, --system, --temp, --max, --ctx (up to 8192), --no-guess, --npu-only
    ./inkling serve               OpenAI-style API on http://127.0.0.1:8411/v1, for pi and OpenCode

## Results
Same prompts, greedy, 80 tokens each, versions alternated on 2026-12-22 with other programs open (`exp/g15_versions.py`). NPU only: mean of 2 runs. GPU + NPU: mean of 3. Each
includes battery and plugged-in runs; for the new version the difference between the two was within the noise.

| | NPU only (previous version) | GPU + NPU | |
|---|---|---|---|
| Code | 10.6 tok/s | 26.8 tok/s | 2.5x |
| Maths, step by step | 10.0 | 23.3 | 2.3x |
| Chat, English | 6.6 | 14.8 | 2.2x |
| Portuguese | 4.6 | 14.2 | 3.1x |

| | GPU + NPU | NPU only |
|---|---|---|
| One token at a time, no guessing | 15-16 tok/s | about 5 |
| Prompt processing | 95-104 tok/s (90-249 tokens), 79 at 3,800 | 54 |
| CPU while generating | 0.1-0.3 cores | 1.1-1.3 |
| RAM | 14.1 GiB at --ctx 4096 | 13.3 |
| Start-up | about 8 s | about 9 s |
| Against the CPU reference on the same INT4/INT8 weights | KL 0.002, NLL 1.248 vs 1.253 (200 tokens) | KL 0.002 |

- **Desktop:** 660 frames of 2560x1600 drawn at 60 per second while generating: none late, worst 5.4 ms (`exp/g14_frames.c`). Games and other heavy GPU programs were not tested.
- **Guessing** at the default temperature 0.7 (3 seeds, 100 tokens): code 23-29 tok/s against 15 without it; Portuguese loses about 6%, because the draft model rarely guesses it right.
- **Exactness:** the logits are identical to the bit however tokens are grouped into batches, also with wrong guesses in between (`src/check_exact.py`, 200 tokens). Guessing cannot change a greedy answer.
- **Against the original weights** (measured on the first NPU version, same weights): 95.2% same top token, KL 0.019, NLL 1.167 vs 1.173 on 250 mixed tokens. No standard benchmark has been run.
- **Recall:** finds a fact at the start of 3,952 tokens of prose. It misses one at 146 tokens when the fact looks out of place in a technical text and thinking is off (`--effort low` finds it).
  That comes from the compressed weights: the original ones favour the right answer 58% to 26%, ours the wrong one 67% to 17%, on GPU and NPU alike (`exp/g20_prompt.py`, `exp/g21_official.py`).

## Inside pi and OpenCode (`src/serve.py`)
    inkling serve
    pi --model inkling-2-mini               provider entry in ~/.pi/agent/models.json
    opencode -m inkling/inkling-2-mini      provider entry in ~/.config/opencode/opencode.jsonc

- The model loads with the first request (about 8 s) and leaves memory after 15 minutes without one (`--idle`). Context 32,768 tokens (`--ctx`, 32 KB of memory per token).
- Agents send long instructions: pi about 7,000 tokens here (most of it the list of skills), OpenCode about 12,000. The first time they take 80 and 150 s to read. After that they
  come from `cache/sessions` (0.3-0.6 GB each, at most 4 files or 3 GB), also after a restart, and a turn only reads what is new. The last 320 tokens of the instructions are always
  read again, because agents put the date and the folder there.
- Thinking: what the client asks for, else `low` with tools and none without. With tools and no thinking the model kept trying things out through tool calls and had not applied its fix after 18 of them, when I stopped it.
- Tried on one small bug in both (find it, fix it, run the test): solved, 4 model turns each, 25-35 tok/s. Harder work has not been tried.
- Only programs on this computer can connect; requests from web pages are refused. Text only.
- `src/check_serve.py`: same answers whether a conversation was in the caches, on disk, changed by the client, interrupted or read from scratch. `src/check_rewind.py`: the same for the
  engine, to the bit. Conversations are rendered exactly like the checkpoint's chat template (6 combinations of tools and thinking compared).

## How the GPU version works (`src/gpu.cl`, `src/gpu.c`, `src/gpu.py`)
- The GPU can address all weights at once, so it also picks the experts itself. A whole batch is queued in one go and nothing returns to the CPU between layers.
- Threads take rows of the chosen experts from a shared counter, so uneven batches balance themselves. Every expert is read from memory once per batch.
- Caches are indexed by position. Dropping wrong guesses only means not advancing the position.
- While the GPU computes the output layer, the NPU already prepares the draft's context.
- The queue has low priority, so the desktop goes first.

Findings:
- A dependent kernel costs 35 us in an in-order queue and about 4 us in an out-of-order queue with explicit barriers. With 700 kernels per token that decides everything.
- GPU-only memory reads about 20% faster than memory shared with the CPU (60-67 against 50-55 GB/s on battery).
- Weights that are needed twice must stay in registers. All threads together overflow the 4 MB cache, so a second pass goes to memory again.
- Small matrices are slow to wait for, not to multiply: spread their rows over many threads.
- FP16 sums made results depend on the batching, enough to tip a near-tie between experts (KL up to 2 on one token). FP32 sums cost 3%.

## How the NPU version works
- **Weights are graph inputs, not constants.** A few small compiled graphs serve all 24 layers and 3,072 experts. The weights exist once in RAM, in NPU-visible memory.
- **Experts:** the router's top 8 of 128 are bound by pointer for each layer pass. Symmetric INT4, one scale per row, converted from the checkpoint's NVFP4/MXFP8 (`src/convert_experts.py`).
- **Attention and output head:** INT8, one scale per row (`src/convert_rest.py`). INT4 attention doubled the divergence for a 4% speedup, so it is not used.
- **Host helper** (`src/host.c`, fp32): residual mixing, loop gates, norms, short convolutions, routing. These take microseconds on one core and up to 0.4 ms per call on the NPU.
- **Caches are ring buffers.** Only the distance-indexed position bias rotates; keys and values never move. Windows grow from 511 to 1,023 tokens, and to the full context for the global layers.
- **Guess and check.** The checkpoint's own draft model (DSpark, INT4, on the NPU) guesses up to 7 tokens per pass from the main model's states. Up to 8 tokens are then checked in one
  batch, which costs 2.5 times one token. How many depends on the draft's confidence; when guessing does not pay it is tried less and less often. Rejection sampling keeps the main model's
  distribution exact (`src/check_sampling.py`). On the NPU greedy text can still differ where two tokens are nearly tied, because batches round differently. `--no-guess` turns it off.
- **Late commit.** A batch only touches the caches once it is known which tokens stay, so wrong guesses leave no trace.
- **Prompts** run in chunks of 128 tokens, with tokens grouped by expert.

## NPU findings worth keeping
- Bandwidth is the limit: about 37-40 GB/s peak for weights, and each call costs about 0.23 ms.
- Repeating a one-token input 4 times makes the compiler tile the experts better (1.5 -> 1.2 ms).
- Fusing the experts' input matrices into one makes them about 30 times slower. Convolutions with weights as inputs hang the compiler.
- This driver cannot import ordinary or memory-mapped pages. They are silently copied on each call, so weights must live in `create_host_tensor` memory.
- OpenVINO's asynchronous calls cost about 0.2 ms more than blocking ones. Overlapping work belongs on a separate thread.
- Binding a tensor costs 5-14 us, so small per-expert data is copied into fixed buffers instead.
- One packed tensor per expert, sliced in the graph, is 60 times slower than separate matrices.
- In the draft graph, joining keys computed from new context with the block's own keys gave wrong states, although both were right. They now go through the cache.
- NumPy's BLAS threads spin and slow everything else down (`OPENBLAS_NUM_THREADS=1`).
- Hidden states reach about 320, so squaring them overflows FP16.

## Not included
Image input. On the NPU alone also contexts above 8,192 tokens. On the GPU they follow the official scaling (compared with its module), and two facts were found again in 11,848 tokens; above that nothing was tested.

## Rebuild
    gcc -O3 -march=native -shared -fPIC -o src/libquant.so src/quant.c -lm
    gcc -O3 -ffast-math -fopenmp -march=native -shared -fPIC -o src/libhost.so src/host.c -lm -lpthread
    .venv/bin/python src/get_driver.py                  # Intel's OpenCL driver into driver/, hashes checked, no root (needs the render group)
    (cd driver/deb && apt-get download opencl-c-headers && dpkg-deb -x opencl-c-headers*.deb ../root)
    gcc -O2 -shared -fPIC -Idriver/root/usr/include -o src/libgpu.so src/gpu.c -l:libOpenCL.so.1
    # Original weights, 19.5 GB, only needed to convert again or for the ref/ checks (deleted here after converting):
    curl -L -C - -o models/src/model-00001-of-00001.safetensors https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/5703cc202c340ac1bfcaa761345d5fd4cfc1d21c/model-00001-of-00001.safetensors
    echo "65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1  models/src/model-00001-of-00001.safetensors" | sha256sum -c
    .venv/bin/python src/convert_experts.py models/i4cw && .venv/bin/python src/convert_rest.py models/i4cw && .venv/bin/python src/convert_draft.py models/i4cw

Checks: `ref/` holds the CPU reference (official transformers code, separate `.venv-ref`); `src/check_e2e.py`, `src/check_prefill.py`, `src/check_long.py` and `src/check_spec.py` compare the engine with it (`NPU_ONLY=1` for the NPU version). `src/check_chat.py` tests conversation state, `src/check_speed.py` guessing against single tokens.
