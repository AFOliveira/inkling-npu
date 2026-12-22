# Inkling 2 Mini on the Intel NPU (Core Ultra 7 155H, NPU 3720)

A from-scratch port of the text model of `thinkingmachines/Inkling-2-Mini` (26.4B parameters, 48 layer passes per token) to the laptop's NPU.
Every large matrix product runs on the NPU. The CPU does small vector work and picks the experts.

    ./inkling "question"          one answer
    ./inkling                     chat (/reset, /quit); follow-ups only process the new message
    ./inkling --help              --effort, --system, --temp, --max, --ctx (up to 8192), --no-guess

## Results
Generation, first version against the current one. Same prompts, greedy, 60 tokens each, run back to back on 2026-12-22 **on battery** with other programs open (`exp/e33_answers.py`):

| | first version | now | |
|---|---|---|---|
| Code | 4.8 tok/s | 10.1 tok/s | 2.1x |
| Maths, step by step | 5.2 | 9.7 | 1.9x |
| Chat, English | 5.0 | 6.4 | 1.3x |
| Portuguese | 5.0 | 5.3 | 1.05x |

One run each; the NPU's own speed swings by up to 1.5x on battery. Counted in work instead of seconds (`exp/e35_work.py`, 76-110 tokens at the default temperature), guessing alone gives
2.05x on code, 1.84x on maths, 1.25x on chat and 0.99x on Portuguese. The first version made 5.7 tok/s plugged in; the current one has not been measured plugged in.

| | |
|---|---|
| Prompt processing | 54 tok/s on a 249-token prompt (battery), 58 plugged in |
| CPU while generating | 1.1-1.3 cores |
| RAM | 13.3 GiB at --ctx 4096 |
| Start-up | about 9 s |
| Agreement with the original weights | 95.2% same top token, KL 0.019, NLL 1.167 vs 1.173 (250 mixed tokens, measured on the first version; the weights are the same) |
| NPU vs CPU reference on the same INT4 weights | 98-99% same top token, KL 0.002, also for batches with roll-back; every sampled position up to token 1,400 agrees |

The quality figures come from one 250-token text and one 1,400-token text. No standard benchmark has been run.

## How it works
- **Weights are graph inputs, not constants.** A few small compiled graphs serve all 24 layers and 3,072 experts. The weights exist once in RAM, in NPU-visible memory.
- **Experts:** the router's top 8 of 128 are bound by pointer for each layer pass. Symmetric INT4, one scale per row, converted from the checkpoint's NVFP4/MXFP8 (`src/convert_experts.py`).
- **Attention and output head:** INT8, one scale per row (`src/convert_rest.py`). INT4 attention doubled the divergence for a 4% speedup, so it is not used.
- **Host helper** (`src/host.c`, fp32): residual mixing, loop gates, norms, short convolutions, routing. These take microseconds on one core and up to 0.4 ms per call on the NPU.
- **Caches are ring buffers.** Only the distance-indexed position bias rotates; keys and values never move. Windows grow from 511 to 1,023 tokens, and to the full context for the global layers.
- **Guess and check.** The checkpoint's own draft model (DSpark, INT4, on the NPU) guesses up to 7 tokens per pass from the main model's states. Up to 8 tokens are then checked in one
  batch, which costs 2.5 times one token. How many depends on the draft's confidence; when guessing does not pay it is tried less and less often. Rejection sampling keeps the main model's
  distribution exact (`src/check_sampling.py`); greedy text can still differ where two tokens are nearly tied, because batches round differently. `--no-guess` turns it off.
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
Image input, tool calls, contexts above 8,192 tokens.

## Rebuild
    gcc -O3 -march=native -shared -fPIC -o src/libquant.so src/quant.c -lm
    gcc -O3 -ffast-math -fopenmp -march=native -shared -fPIC -o src/libhost.so src/host.c -lm -lpthread
    .venv/bin/python src/convert_experts.py models/i4cw && .venv/bin/python src/convert_rest.py models/i4cw && .venv/bin/python src/convert_draft.py models/i4cw

Checks: `ref/` holds the CPU reference (official transformers code, separate `.venv-ref`); `src/check_e2e.py`, `src/check_prefill.py`, `src/check_long.py` and `src/check_spec.py` compare the NPU with it. `src/check_chat.py` tests conversation state, `src/check_speed.py` guessing against single tokens.
