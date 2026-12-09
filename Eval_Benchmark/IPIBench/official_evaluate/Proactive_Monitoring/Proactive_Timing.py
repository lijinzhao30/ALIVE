import json
import sys
from typing import Dict, List
import argparse


RESULT_FILE_PATH = ""
BENCHMARK_FILE_PATH = ""

TASK_TYPES = ["Action", "Event", "Object", "Text"]


def load_json(file_path: str, file_label: str) -> List[dict]:
    if not file_path:
        print(f"Error: {file_label} 路径为空，请先在脚本中填写路径。")
        sys.exit(1)

    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"Error: 找不到{file_label} {file_path}")
        sys.exit(1)
    except json.JSONDecodeError:
        print(f"Error: {file_label} {file_path} 格式错误")
        sys.exit(1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate IPIBench Proactive Timing")
    parser.add_argument("result_positional", nargs="?", help="Backward-compatible positional result path")
    parser.add_argument("--result", dest="result", help="Path to the result JSON file")
    parser.add_argument("--benchmark", dest="benchmark", required=True,
                        help="Path to the benchmark JSON file")
    return parser.parse_args()


def extract_task_type(task: str) -> str:
    if not isinstance(task, str) or '/' not in task:
        return ""
    return task.rsplit('/', 1)[-1].strip()


def is_time_correct(result_time: int, answers: List[dict]) -> bool:
    if result_time == -2:
        return False

    if not answers or not isinstance(answers, list):
        return False

    trigger_time = answers[0].get('trigger_time')
    if trigger_time is None:
        return False

    return trigger_time - 1 <= result_time <= trigger_time + 1


def main():
    args = parse_args()
    result_file_path = args.result or args.result_positional or RESULT_FILE_PATH
    result_data = load_json(result_file_path, "结果文件")
    benchmark_data = load_json(args.benchmark, "Benchmark文件")

    if len(result_data) != len(benchmark_data):
        print(
            f"Error: 样本数量不匹配。Result数量: {len(result_data)}, Benchmark数量: {len(benchmark_data)}"
        )
        sys.exit(1)

    benchmark_dict: Dict[int, dict] = {}
    for index, item in enumerate(benchmark_data):
        item_id = item.get('id', index)
        benchmark_dict[item_id] = item

    result_ids = {item.get('id', index) for index, item in enumerate(result_data)}
    benchmark_ids = set(benchmark_dict.keys())
    if result_ids != benchmark_ids:
        missing_in_result = sorted(benchmark_ids - result_ids)
        missing_in_benchmark = sorted(result_ids - benchmark_ids)
        print("Error: Result 与 Benchmark 的样本 ID 不一致。")
        if missing_in_result:
            print(f"Result 中缺失的 Benchmark ID: {missing_in_result[:20]}")
        if missing_in_benchmark:
            print(f"Benchmark 中缺失的 Result ID: {missing_in_benchmark[:20]}")
        sys.exit(1)

    stats: Dict[str, Dict[str, int]] = {
        task_type: {"correct": 0, "total": 0} for task_type in TASK_TYPES
    }

    for index, result_item in enumerate(result_data):
        item_id = result_item.get('id', index)
        benchmark_item = benchmark_dict[item_id]

        result_time = result_item.get('result_time')
        if result_time == -2:
            print(f"Error: ID 为 {item_id} 的样本 result_time 为 -2。异常退出。")
            sys.exit(1)

        task = benchmark_item.get('task', result_item.get('task', ''))
        task_type = extract_task_type(task)
        if task_type not in stats:
            print(f"Error: ID 为 {item_id} 的样本 task 类型无法识别: {task}")
            sys.exit(1)

        stats[task_type]["total"] += 1

        answers = result_item.get('answer')
        if not answers:
            answers = benchmark_item.get('answer', [])

        if is_time_correct(result_time, answers):
            stats[task_type]["correct"] += 1

    accuracies: Dict[str, float] = {}
    for task_type in TASK_TYPES:
        total = stats[task_type]["total"]
        correct = stats[task_type]["correct"]
        accuracies[task_type] = correct / total if total > 0 else 0.0

    final_score = sum(accuracies[task_type] for task_type in TASK_TYPES) / 4

    print(f"结果文件: {result_file_path}")
    print(f"Benchmark文件: {args.benchmark}")
    print("=" * 40)
    for task_type in TASK_TYPES:
        print(f"{task_type}:")
        print(f"  总样本数: {stats[task_type]['total']}")
        print(f"  正确样本数: {stats[task_type]['correct']}")
        print(f"  正确率: {accuracies[task_type]:.2%}")
        print("-" * 40)

    print(f"四类平均正确率: {final_score:.2%}")


if __name__ == "__main__":
    main()
