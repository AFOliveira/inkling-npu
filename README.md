# Inkling 2 Mini on an Intel laptop's Arc iGPU (Core Ultra 7 155H), or on its NPU

A from-scratch port of the text model of `thinkingmachines/Inkling-2-Mini` (26.4B parameters, 48 layer passes per token). The main model and the draft model that guesses
ahead both run on the iGPU through own OpenCL kernels; the CPU only samples. The NPU is not used by default: since 2026-12-24 the draft runs faster on the GPU as well.
`--npu-only` leaves the GPU free and runs everything on the NPU (much slower, `src/runtime.py`).

    ./inkling "question"          one answer
    ./inkling                     chat (/reset, /quit); follow-ups only process the new message
    ./inkling --help              --effort, --system, --temp, --max, --ctx (up to 262144, default 131072), --no-guess, --npu-only
    ./inkling serve               OpenAI-style API on http://127.0.0.1:8411/v1, for pi and OpenCode

## Results
Measured on 2026-12-24 on mains power, greedy. "Before" is the version of the evening before (commit a5cea4e: draft on the NPU, INT8 attention). Both versions in turns, two
runs each, mean (`exp/pmu/e2e.py`, `m33_copy.py`, `m44_read.py`).

| | Now | Before | |
|---|---|---|---|
| Writing code | 54 tok/s | 34 | 1.6x |
| Maths | 46 | 27 | 1.7x |
| Chat | 26 | 16 | 1.6x |
| Portuguese | 24 | 15 | 1.6x |
| Rewriting a 500-token file with a small change | 127 | 42 | 3.0x |
| Editing, adding type hints | 48-49 | 35 | 1.4x |
| Reviewing code | 39 | 24 | 1.6x |
| Reading 1,000 tokens | 285 tok/s | 100 | 2.9x |
| Reading 8,000 tokens | 250 tok/s (32 s) | 87 (92 s) | 2.9x |

| | Now | Before |
|---|---|---|
| One token at a time, no guessing | 23-24 tok/s | 15-16 |
| RAM | 14.0 GiB, and 17 KB per token above 4,096 | 14.1 GiB at --ctx 4096 |
| Start-up | about 6 s | about 8 s |

- **Accuracy against the version before**, 11,120 tokens of unseen text: loss 1.0402 -> 1.0441, a rise of 0.0039 ±0.0016, about 0.4%. Small, but
  measurable, although every single step had been within the noise. The most likely token is the same for 96.8% and right as often as before (75.8% against 75.9%;
  `exp/pmu/m45_loss.py`). For scale: a file in which 3 bytes per million differ already changes 1.9% of them, because experts are often nearly tied.
  What changed: attention matrices and output layer from INT8 to INT4; inputs of experts and attention, queries, keys and values to 8 bits.
- **Against the original weights** (250 mixed tokens): same most likely token 95.2%, KL 0.026, loss 1.160 against 1.173 (`exp/pmu/m46_orig.py`). No standard benchmark has been run.
- **Heat sets the pace:** in long runs the chip is at its long-term power limit almost all the time and the GPU runs at 1.3-1.7 of 2.25 GHz.
- **Desktop:** 2,160 frames of 2560x1600 drawn at 60 per second while the model works: none late. Worst 6.3 ms while writing, 13.2 ms while reading a prompt (`exp/g14_frames.c`).
  Games and other heavy GPU programs were not tested.
- **Guessing** pays on code and maths, less in chat, and hardly in Portuguese, because the draft model rarely guesses it right; there it is tried less and less often.
- **Known fault (2026-12-27, being looked into):** a text of 5,300 tokens read in random batches of 1 to 64 tokens gives other logits than read in batches of 256 (`src/check_rewind.py 6500`). Up to 2,048 tokens no difference was found.
- **Exactness:** the logits are identical to the bit however tokens are grouped into batches, also with wrong guesses in between (`src/check_exact.py`; beyond 8,192 tokens `src/check_far.py`). Guessing cannot change a greedy answer.
- **Finding facts in long texts:** weak without thinking. Of three facts hidden in 2,000 to 16,000 tokens it found 2, 2, 1 and 1; with `--effort low` 3, 2 and 2 (2,000 to 8,000).
  Those last two misses were cut off after 400 tokens, while it was still debating whether the fact it had seen was a distractor. The version before answers all nine questions up to 8,000 tokens the same way (`exp/pmu/m47_recall.py`). In one short case the
  compressed weights were the cause: the original ones favour the right answer 58% to 26%, ours the wrong one 67% to 17% (`exp/g20_prompt.py`, `exp/g21_official.py`).

## Inside pi and OpenCode (`src/serve.py`)
    inkling serve
    pi --model inkling-2-mini               provider entry in ~/.pi/agent/models.json
    opencode -m inkling/inkling-2-mini      provider entry in ~/.config/opencode/opencode.jsonc

- The model loads with the first request (about 8 s) and leaves memory after 15 minutes without one (`--idle`). Context up to 131,072 tokens (`--ctx`, at most 262,144; the model itself goes up to 1,048,576).
- **Memory grows with the conversation**, about 17 KB per token (2.2 GB at 131,072), and 3 GB are always left to other programs. If there is not enough, the client gets the usual "maximum context length" error,
  which makes pi and OpenCode shorten the conversation; what is already there stays usable. While a long text is read, an empty piece of text goes out every 5 s, so that clients do not give up. If one does, what was read is kept.
- Agents send long instructions: pi about 7,000 tokens here (most of it the list of skills), OpenCode about 12,000. The first time they take about 30 and 55 s to read (80 and 150 s before 2026-12-24). After that they
  come from `cache/sessions` (0.15-0.35 GB each, 1.8 GB for 100,000 tokens; at most 8 files, 6 GB and an eighth of the free disk space), also after a restart, and a turn only reads what is new. The last 320 tokens of the instructions are always
  read again, because agents put the date and the folder there.
- Thinking: what the client asks for, else `low` with tools and none without. With tools and no thinking the model once kept trying things out and had not applied its fix after 18 tool calls.
- Tried on small jobs in both (find and fix a bug, add a function): solved in 3-6 model turns at 27-56 tok/s. Once it began by searching the whole disk for the file and ran into the
  time limit of the test. Harder work has not been tried.
- Only programs on this computer can connect; requests from web pages are refused. Text only.
- `src/check_serve.py`: same answers whether a conversation was in the caches, on disk, changed by the client, interrupted or read from scratch. `src/check_rewind.py`: the same for the
  engine, to the bit. Conversations are rendered exactly like the checkpoint's chat template (6 combinations of tools and thinking compared).

## How the GPU version works (`src/gpu.cl`, `src/gpu.c`, `src/gpu.py`)
- The GPU can address all weights at once, so it also picks the experts itself. A whole batch is queued in one go and nothing returns to the CPU between layers.
- **Weights:** experts and attention matrices INT4 with a scale per row (experts) or per 48 columns, the output layer INT4 as well. Inputs are 8 bits, and rows are multiplied with the
  4-way integer dot product. Sums of integers do not depend on their order, which keeps results identical however tokens are batched.
- **The caches of the global layers grow** from 4,096 tokens by at least an eighth at a time, one layer visit after the other: new memory, copy, and the recorded commands get the new address and size (`fit`, `move`, `g_setarg`).
  Results stay the same to the bit. The driver hands freed memory out again as it is, so new caches are zeroed.
- **Two programs from one source:** the normal one (1,024 threads, 128 registers) and one for more than 8 tokens and for attention (`-DBIG`: 512 threads, 256 registers).
- Threads take pieces of the chosen experts from a shared counter, so uneven batches balance themselves. Every expert is read from memory once per batch of up to 8 tokens per expert.
- **Attention:** up to 39 tokens, 16 threads per head each take every 16th block. From 40 on, four threads score four tokens together and share the reads.
- **Guesses** come from the draft model and from repeated text (`Repeats` in `src/chat.py`): if the last tokens occurred before, what followed them is likely to follow again. Costs
  nothing to find, up to 31 tokens at once. How many are checked never depends on the guess itself, so sampling stays exact (`src/check_guess_rule.py`).
- Prompts are read in batches of 256. Caches are indexed by position: dropping wrong guesses only means not advancing the position.
- The queue has low priority, so the desktop goes first.

Findings (tools and all tests: `exp/pmu/`, `log.jsonl`; GPU time stamps, clocks and controlled experiments, not the GPU's hardware counters, which need root):
- **Memory is the limit.** The GPU reads at most about 85 GB/s here. The expert kernels get 71-80 for 1-8 tokens, so for normal writing there is little left to gain without reading less.
- **Threads wait, they do not calculate.** Request everything a thread needs first, then use it. One load at a time was the most common cause of slowness.
- **Test at the length people use.** A bench with short prompts never showed that attention took half the time when reading at 10,000 tokens.
- **Read the caches from memory shared with the CPU.** With 1,500 tokens of context the attention of one step takes 2.7 ms there and 4.7 in GPU-only memory. For the big weights it is the other way round.
- Keep an eye on spills: a kernel that runs out of registers is 2-10 times slower and still correct. `exp/pmu/size.sh VERSION [big]` shows them. The compiler moves loads forward, so
  a loop it cannot unroll is sometimes needed to hold them back. Arrays of 4 KB and more leave the registers.
- With few tokens the weights are read past the GPU cache, in one stretch per thread: read once per batch, they would only push out what is needed next.
- A dependent kernel costs 35 us in an in-order queue and 1-3 us in an out-of-order queue with explicit barriers. With 700 kernels per token that decides everything.
- FP16 sums made results depend on the batching, enough to tip a near-tie between experts (KL up to 2 on one token). Sums that are not integers are FP32 and in a fixed order.
- Did not help: prefetch instructions, other threads reading ahead (weights or caches), merging small kernels, 16 pairs or 8 rows per pass, INT4 loop gates (+0.003 loss for 2%), the
  "performance" power profile, asking the kernel to compact memory first. Leaving out experts with little weight is not worth trying: only 5% of the choices weigh less than 5%.
- Only about 3 of 14 GB end up on 2 MB pages when memory is fragmented. More would probably help a little; a fresh boot should give more (not tested).

## How the NPU version works (`--npu-only`)
- **Weights are graph inputs, not constants.** A few small compiled graphs serve all 24 layers and 3,072 experts. The weights exist once in RAM, in NPU-visible memory.
- **Experts:** the router's top 8 of 128 are bound by pointer for each layer pass. Symmetric INT4, one scale per row, converted from the checkpoint's NVFP4/MXFP8 (`src/convert_experts.py`).
- **Attention and output head:** INT8, one scale per row (`src/convert_rest.py`). Plain INT4 doubled the divergence there; the GPU's INT4 has finer scales and is rounded with GPTQ.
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
Image input. On the NPU alone also contexts above 8,192 tokens. On the GPU they follow the official scaling (compared with its module), and facts were found again in up to 16,000 tokens; above that nothing was tested.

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
    .venv/bin/python src/convert_int4.py                 # INT4 attention and output layer for the GPU, about 15 minutes; needs 12 GB free

Checks: `ref/` holds the CPU reference (official transformers code, separate `.venv-ref`); `src/check_e2e.py`, `src/check_prefill.py`, `src/check_long.py` and `src/check_spec.py` compare the engine with it (`NPU_ONLY=1` for the NPU version). `src/check_chat.py` tests conversation state, `src/check_speed.py` guessing against single tokens.
