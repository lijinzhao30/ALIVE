import json
import sys
import os

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--result", type=str, required=True)
    parser.add_argument("--benchmark", type=str, required=True)
    args, _ = parser.parse_known_args()
    RESULT_JSON_PATH = args.result
    BENCHMARK_JSON_PATH = args.benchmark

    # 读取文件
    try:
        with open(RESULT_JSON_PATH, 'r', encoding='utf-8') as f:
            result_data = json.load(f)
    except Exception as e:
        print(f"Error reading result file: {e}")
        sys.exit(1)

    try:
        with open(BENCHMARK_JSON_PATH, 'r', encoding='utf-8') as f:
            bench_data = json.load(f)
    except Exception as e:
        print(f"Error reading benchmark file: {e}")
        sys.exit(1)

    # 1. 检查结果文件中是否存在 result_time 列表包含 -2 的情况
    for item in result_data:
        result_time = item.get('result_time', [])
        if -2 in result_time:
            print(f"Error: Found sample with -2 in result_time (id: {item.get('id', 'unknown')}). Exiting.")
            sys.exit(1)

    # 2. 检查样本数量是否一致
    if len(result_data) != len(bench_data):
        print(f"Error: Sample counts do not match! Result file has {len(result_data)} samples, benchmark file has {len(bench_data)} samples. Exiting.")
        sys.exit(1)

    # 将 benchmark 转换为字典以便快速按 id 查找
    bench_dict = {item['id']: item for item in bench_data if 'id' in item}

    total_samples = len(result_data)
    correct_count = 0

    # 遍历评估正确性
    for res_item in result_data:
        res_id = res_item.get('id')
        if res_id not in bench_dict:
            print(f"Warning: Result id {res_id} not found in benchmark. Skipping.")
            continue
            
        bench_item = bench_dict[res_id]
        
        result_time = res_item.get('result_time', [])
        try:
            answer = bench_item['answer']
            trigger_time_0 = answer[0]['trigger_time']
            trigger_time_1 = answer[1]['trigger_time']
        except (KeyError, IndexError):
            print(f"Warning: Missing answer or trigger_time for id {res_id}. Skipping.")
            continue

        # 确保 result_time 至少有两个元素
        if len(result_time) < 2:
            print(f"Warning: result_time for id {res_id} has less than 2 elements. Skipping.")
            continue

        # 判断正确性：同时满足两个 result_time 分别在对应的 trigger_time ± 1 区间内
        if (trigger_time_0 - 1 <= result_time[0] <= trigger_time_0 + 1) and \
           (trigger_time_1 - 1 <= result_time[1] <= trigger_time_1 + 1):
            correct_count += 1

    # 打印结果
    print("\n" + "="*50)
    print(f"Multi-Task Evaluation Results ({total_samples} samples)")
    print("="*50)
    print(f"Correct Rate: {correct_count}/{total_samples} ({correct_count/total_samples*100:.2f}%)")
    print("="*50 + "\n")

if __name__ == "__main__":
    main()
