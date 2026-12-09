# StreamingBench Evaluation

Evaluation and scoring runner for ALIVE on StreamingBench.

## Configuration

| Item | Setting |
| --- | --- |
| Annotations | `annotations/questions/questions_{real,omni,sqa,proactive}.json` |
| Media layout | Official StreamingBench `.mp4` videos directly under `--video-root` |
| Visual input | Final `<= 30` seconds of the visible `[0, time_stamp]` prefix at 1 FPS, short edge 448 |
| Decoding | Greedy (`max_tokens=128`, `temperature=0`, `top_p=1`), `max_pixels >= 786432` |
| Scoring | Official `count.py` across all 18 task types (`score.py`) |

## Usage

From the repository root:

```bash
bash Eval_Benchmark/StreamingBench/run.sh --model-path models/ALIVE/ALIVE-8B --video-root data/StreamingBench
```

Outputs (`predictions_*.json`, `official_stats/`, `metrics.json`) are written to `outputs/StreamingBench/` (override with `--output-root`).
