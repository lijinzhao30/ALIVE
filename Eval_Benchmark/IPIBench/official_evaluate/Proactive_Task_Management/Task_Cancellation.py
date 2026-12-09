import json
import sys
import os

# ==========================================
# 超参数配置
# ==========================================
import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--result", type=str, required=True)
parser.add_argument("--benchmark", type=str, required=True)
args, _ = parser.parse_known_args()
RESULT_JSON_PATH = args.result
BENCHMARK_JSON_PATH = args.benchmark

def main():
    if not os.path.exists(RESULT_JSON_PATH):
        print(f"Error: Result JSON file not found at {RESULT_JSON_PATH}")
        sys.exit(1)
        
    if not os.path.exists(BENCHMARK_JSON_PATH):
        print(f"Error: Benchmark JSON file not found at {BENCHMARK_JSON_PATH}")
        sys.exit(1)

    # 1. 读取数据
    with open(RESULT_JSON_PATH, 'r', encoding='utf-8') as f:
        result_data = json.load(f)
        
    with open(BENCHMARK_JSON_PATH, 'r', encoding='utf-8') as f:
        benchmark_data = json.load(f)

    # 2. 判断样本数量是否一致
    if len(result_data) != len(benchmark_data):
        print(f"Error: Sample counts mismatch! Result count: {len(result_data)}, Benchmark count: {len(benchmark_data)}")
        sys.exit(1)

    # 3. 检查是否有未完成的样本 (-2)
    for i, item in enumerate(result_data):
        result_time = item.get('result_time')
        if result_time == -2:
            print(f"Error: Found unprocessed sample (result_time = -2) at index {i} (id: {item.get('id', 'Unknown')}). Exiting.")
            sys.exit(1)

    # 4. 计算正确率
    correct_time_only = 0
    correct_strict = 0
    total = len(result_data)
    
    for item in result_data:
        try:
            result_time = float(item.get('result_time', -999))
            trigger_time = float(item['answer'][0]['trigger_time'])
            
            # 条件1：时间范围 ±1
            time_match = abs(result_time - trigger_time) <= 1.0
            
            if time_match:
                correct_time_only += 1
                
                # 条件2：cancel 列表中的所有元素都必须存在 silence 且不存在 attention
                cancel_list = item.get('cancel', [])
                cancel_match = bool(cancel_list) and all(
                    'silence' in str(c).lower() and 'attention' not in str(c).lower() 
                    for c in cancel_list
                )
                
                if cancel_match:
                    correct_strict += 1
        except Exception as e:
            pass

    print(f"--- Evaluation Results ---")
    print(f"Total evaluated samples: {total}")
    print(f"\n[Condition 1] Result time is within trigger_time ± 1:")
    print(f"Correct samples: {correct_time_only}")
    if total > 0:
        accuracy_time = (correct_time_only / total) * 100
        print(f"Accuracy: {accuracy_time:.2f}%")
    else:
        print("Accuracy: N/A")
        
    print(f"\n[Condition 2] Time matches AND 'cancel' list contains only <silence>:")
    print(f"Correct samples: {correct_strict}")
    if total > 0:
        accuracy_strict = (correct_strict / total) * 100
        print(f"Accuracy: {accuracy_strict:.2f}%")
    else:
        print("Accuracy: N/A")

if __name__ == "__main__":
    main()
