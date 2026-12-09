import json
import sys

# =======================
# Hyperparameters / Paths
# =======================
import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--result", type=str, required=True)
parser.add_argument("--benchmark", type=str, required=True)
args, _ = parser.parse_known_args()
RESULT_FILE_PATH = args.result
BENCHMARK_FILE_PATH = args.benchmark

def main():
    # Load result data
    try:
        with open(RESULT_FILE_PATH, 'r', encoding='utf-8') as f:
            result_data = json.load(f)
    except FileNotFoundError:
        print(f"Error: 找不到结果文件 {RESULT_FILE_PATH}")
        sys.exit(1)
    except json.JSONDecodeError:
        print(f"Error: 结果文件 {RESULT_FILE_PATH} 格式错误")
        sys.exit(1)

    # Load benchmark data
    try:
        with open(BENCHMARK_FILE_PATH, 'r', encoding='utf-8') as f:
            benchmark_data = json.load(f)
    except FileNotFoundError:
        print(f"Error: 找不到Benchmark文件 {BENCHMARK_FILE_PATH}")
        sys.exit(1)
    except json.JSONDecodeError:
        print(f"Error: Benchmark文件 {BENCHMARK_FILE_PATH} 格式错误")
        sys.exit(1)

    # Check length
    if len(result_data) != len(benchmark_data):
        print(f"Error: 样本数量不匹配。Result数量: {len(result_data)}, Benchmark数量: {len(benchmark_data)}")
        sys.exit(1)

    correct_samples = 0
    total_samples = len(result_data)

    for idx, item in enumerate(result_data):
        result_time_list = item.get('result_time', [])
        
        # Check if result_time is a list and contains -2
        if not isinstance(result_time_list, list):
            print(f"Error: 索引 {idx} 处的 result_time 并非列表。")
            sys.exit(1)
            
        if -2 in result_time_list:
            print(f"Error: 索引 {idx} 的 result_time 列表中包含 -2。异常退出。")
            sys.exit(1)
            
        answers = item.get('answer', [])
        
        # We need to make sure we have exactly as many result_times as answer elements (trigger_times)
        if len(result_time_list) != len(answers):
            # This sample is considered incorrect because lengths don't match
            continue
            
        is_sample_correct = True
        for i in range(len(result_time_list)):
            r_time = result_time_list[i]
            trigger_time = answers[i].get('trigger_time')
            
            if trigger_time is None:
                is_sample_correct = False
                break
                
            # Check range [trigger_time - 1, trigger_time + 1]
            if not (trigger_time - 1 <= r_time <= trigger_time + 1):
                is_sample_correct = False
                break
                
        if is_sample_correct:
            correct_samples += 1

    accuracy = correct_samples / total_samples if total_samples > 0 else 0
    print(f"总样本数: {total_samples}")
    print(f"正确样本数: {correct_samples}")
    print(f"正确率: {accuracy:.2%}")

if __name__ == "__main__":
    main()
