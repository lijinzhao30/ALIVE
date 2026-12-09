# ALIVE Benchmark Evaluation

Evaluation and scoring runners for ALIVE on **OVOBench**, **StreamingBench**, **IPIBench**, and **ProactiveVideoQA**. Official benchmark annotations are bundled under each directory; model weights and benchmark media are supplied via relative runtime arguments.

## Dependencies

Install the Python dependencies and (if `conda` is available) the FFmpeg toolchain used for OVOBench and StreamingBench frame extraction:

```bash
pip install -r Eval_Benchmark/requirements.txt
bash Eval_Benchmark/env/install_ffmpeg.sh
```

## Media Layout

Place each downloaded benchmark dataset under its corresponding directory:

- **OVOBench** (`data/OVOBench`): official chunked question clips (`<id>.mp4` and `<id>_<test-index>.mp4`).
- **StreamingBench** (`data/StreamingBench`): official `.mp4` video files directly in the directory.
- **IPIBench** (`data/IPIBench`): unpacked 1 FPS frame archives (`<image-root>/<task-group>/<task>/<sample-id>/<second>.png`).
- **ProactiveVideoQA** (`data/ProactiveVideoQA`): subset videos under `<video-root>/<WEB|EGO|TV|VAD>/videos/`.

## Run Evaluation and Scoring

From the repository root:

```bash
bash Eval_Benchmark/OVOBench/run.sh --model-path models/ALIVE/ALIVE-8B --video-root data/OVOBench
bash Eval_Benchmark/StreamingBench/run.sh --model-path models/ALIVE/ALIVE-8B --video-root data/StreamingBench
bash Eval_Benchmark/IPIBench/run.sh --model-path models/ALIVE/ALIVE-8B --image-root data/IPIBench
bash Eval_Benchmark/ProactiveVideoQA/run.sh --model-path models/ALIVE/ALIVE-8B --video-root data/ProactiveVideoQA --judge-model "" --api-base "" --api-key ""
```

Each runner automatically launches a local loopback `vLLM` server (or reuses an existing one on `127.0.0.1:18080`), runs evaluation, and computes the official benchmark metrics under `outputs/<Benchmark>/`. For `ProactiveVideoQA`, pass your OpenAI-compatible judge model name, API base URL, and API key via `--judge-model`, `--api-base`, and `--api-key`.
