# ProactiveVideoQA Evaluation

Evaluation and PAUC scoring runner for ALIVE on ProactiveVideoQA (`WEB`, `EGO`, `TV`, and `VAD`).

## Configuration

| Item | Setting |
| --- | --- |
| Annotations | `annotations/{WEB,EGO,TV,VAD}/anno.json` |
| Media layout | Videos placed under `<video-root>/<WEB\|EGO\|TV\|VAD>/videos/` |
| Frame sampling | Continuous streaming: `WEB` at 2 FPS (`at_or_before`), `EGO`/`TV`/`VAD` at 1 FPS (`round_near`) |
| Visual window | Up to 30 frames; retain the latest 10 frames on window rollover while keeping text history |
| Image resize | PIL LANCZOS short-edge 480, `max_pixels=786432` |
| Decoding | `max_tokens=256`, `temperature=0.7`, `top_p=0.8`, `top_k=20`, `repetition_penalty=1`, `presence_penalty=0` |
| Scoring | Official PAUC (`official/judge_llm_scores_openai.py`, primary `omega=0.5`) with user-supplied LLM judge (`--judge-model`, `--api-base`, `--api-key`) |

## Usage

From the repository root:

```bash
bash Eval_Benchmark/ProactiveVideoQA/run.sh --model-path models/ALIVE/ALIVE-8B --video-root data/ProactiveVideoQA --judge-model "" --api-base "" --api-key ""
```

Supply your OpenAI-compatible judge model name, API base URL, and API key via `--judge-model`, `--api-base`, and `--api-key` (add `--api-version` if using an Azure OpenAI endpoint, or `--inference-only` to run inference first and score separately with `score_mixed.py`).

Outputs are written to `outputs/ProactiveVideoQA/mixed/` (override with `--output-root`).
