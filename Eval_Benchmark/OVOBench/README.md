# OVOBench Evaluation

Evaluation and scoring runner for ALIVE on OVO-Bench.

## Configuration

| Item | Setting |
| --- | --- |
| Annotations | `annotations/ovo_bench_new.json` |
| Media layout | Official chunked question clips (`<id>.mp4` and `<id>_<test-index>.mp4`) under `--video-root` |
| Visual input | Final `<= 30` seconds of each question clip at 1 FPS, short edge 480, causal cutoff `ceil(realtime)` |
| Decoding | `max_tokens=128`, `temperature=0.7`, `top_p=0.8`, `top_k=20`, `max_pixels=786432` |
| Scoring | Official OVO-Bench accuracy across backward, realtime, and forward task groups (`score.py`) |

## Usage

From the repository root:

```bash
bash Eval_Benchmark/OVOBench/run.sh --model-path models/ALIVE/ALIVE-8B --video-root data/OVOBench
```

Outputs (`predictions.json`, `metrics.json`, `metrics.csv`) are written to `outputs/OVOBench/` (override with `--output-root`).
