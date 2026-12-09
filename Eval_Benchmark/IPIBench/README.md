# IPIBench Evaluation

Evaluation and scoring runner for ALIVE across all nine official IPIBench tasks.

## Configuration

| Item | Setting |
| --- | --- |
| Annotations | `annotations/` (inference) and `scoring_annotations/` (official evaluation) |
| Media layout | Extracted 1 FPS images under `<image-root>/<task-group>/<task>/<sample-id>/<second>.png` |
| Visual input | 1 FPS causal sliding window of up to 30 frames (current plus previous 29); older queries/replies retained as text |
| Decoding | `max_tokens=128`, `temperature=0.7`, `top_p=0.8`, `top_k=20`, `max_pixels=786432` |
| Scoring | Bundled official IPIBench evaluators across all 9 tasks (`score.py`) |

## Media Preparation

Unpack the three official IPIBench frame archives into a single directory (e.g., `data/IPIBench`):

```bash
mkdir -p data/IPIBench
for group in Interleaved_Reactive_Proactive Proactive_Monitoring Proactive_Task_Management; do
  tar -xf "${group}.tar" -C data/IPIBench
done
```

## Usage

From the repository root:

```bash
bash Eval_Benchmark/IPIBench/run.sh --model-path models/ALIVE/ALIVE-8B --image-root data/IPIBench
```

Outputs (`predictions/`, `official_scores/`, `metrics.json`) are written to `outputs/IPIBench/` (override with `--output-root`).
