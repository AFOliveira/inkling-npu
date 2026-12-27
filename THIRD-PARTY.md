# Files from other projects

| Files | From | Licence |
|---|---|---|
| `ref/activations.py`, `ref/configuration_inkling2_loop.py`, `ref/core_model_loading.py`, `ref/modeling_inkling2_loop.py`, `ref/modular_inkling2_loop.py` | Hugging Face transformers, not edited | Apache 2.0, `licenses/Apache-2.0.txt` |
| `ref/inkling2.cpp`, `ref/inkling2-loop.cpp` | llama.cpp, not edited | MIT, `licenses/llama.cpp-MIT.txt` |
| `exp/pmu/igt/` (headers) | Intel, igt-gpu-tools | MIT, in the head of each file |
| `exp/pmu/held_out.json`: "prose" | llama.cpp, its OpenVINO documentation, as token numbers | MIT, `licenses/llama.cpp-MIT.txt` |
| `exp/pmu/held_out.json`: "python" | the standard library of Python, as token numbers | `licenses/Python.txt` |

The model weights are not in this repository. They come from `thinkingmachines/Inkling-2-Mini` on Hugging Face (Apache 2.0); the README says how to download and convert them.
