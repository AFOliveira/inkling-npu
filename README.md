# Inkling 2 Mini on the Intel NPU (Core Ultra 7 155H, NPU 3720)

A from-scratch port of the text model of `thinkingmachines/Inkling-2-Mini` (26.4B parameters, 48 layer passes per token) to the laptop's NPU.
Every large matrix product runs on the NPU. The CPU does small vector work and picks the experts.

    ./inkling "question"          one answer
    ./inkling                     chat (/reset, /quit); follow-ups only process the new message
    ./inkling --help              --effort, --system, --temp, --max, --ctx (up to 8192)

## Results
@@RESULTS@@

## How it works
- **Weights are graph inputs, not constants.** A few small compiled graphs serve all 24 layers and 3,072 experts. The weights exist once in RAM, in NPU-visible memory.
- **Experts:** the router's top 8 of 128 are bound by pointer for each layer pass. Symmetric INT4, one scale per row, converted from the checkpoint's NVFP4/MXFP8 (`src/convert_experts.py`).
- **Attention and output head:** INT8, one scale per row (`src/convert_rest.py`). INT4 attention doubled the divergence for a 4% speedup, so it is not used.
- **Host helper** (`src/host.c`, fp32): residual mixing, loop gates, norms, short convolutions, routing. These take microseconds on one core and up to 0.4 ms per call on the NPU.
- **Caches are ring buffers.** Only the distance-indexed position bias rotates; keys and values never move. The global layers use a 1,023-token window until it fills, then the full one.
- **Prompts** run in chunks of 128 tokens, with tokens grouped by expert.

## NPU findings worth keeping
- Bandwidth is the limit: about 37-40 GB/s peak for weights, and each call costs about 0.23 ms.
- Repeating a one-token input 4 times makes the compiler tile the experts better (1.5 -> 1.2 ms).
- Fusing the experts' input matrices into one makes them about 30 times slower. Convolutions with weights as inputs hang the compiler.
- This driver cannot import ordinary or memory-mapped pages. They are silently copied on each call, so weights must live in `create_host_tensor` memory.
- Hidden states reach about 320, so squaring them overflows FP16.

## Not included
Image input, tool calls, speculative decoding (the checkpoint's draft model), contexts above 8,192 tokens.

## Rebuild
    gcc -O3 -march=native -shared -fPIC -o src/libquant.so src/quant.c -lm
    gcc -O3 -ffast-math -march=native -shared -fPIC -o src/libhost.so src/host.c -lm
    .venv/bin/python src/convert_experts.py models/i4cw && .venv/bin/python src/convert_rest.py models/i4cw

Checks: `ref/` holds the CPU reference (official transformers code, separate `.venv-ref`); `src/check_e2e.py`, `src/check_prefill.py` and `src/check_long.py` compare the NPU with it.
