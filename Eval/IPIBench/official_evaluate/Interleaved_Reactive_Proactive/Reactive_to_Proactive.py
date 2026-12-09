import json
import os
import argparse

def evaluate():
    parser = argparse.ArgumentParser(description="Evaluate R_to_P task")
    parser.add_argument("--result", type=str, required=True, help="Path to the result JSON file")
    parser.add_argument("--benchmark", type=str, required=True, help="Path to the benchmark JSON file")
    args = parser.parse_args()

    RESULT_JSON_PATH = args.result
    BENCHMARK_JSON_PATH = args.benchmark

    if not os.path.exists(RESULT_JSON_PATH):
        print(f"Error: Result file not found: {RESULT_JSON_PATH}")
        return
        
    if not os.path.exists(BENCHMARK_JSON_PATH):
        print(f"Error: Benchmark file not found: {BENCHMARK_JSON_PATH}")
        return

    with open(RESULT_JSON_PATH, "r", encoding="utf-8") as f:
        res_data = json.load(f)
        
    with open(BENCHMARK_JSON_PATH, "r", encoding="utf-8") as f:
        bench_data = json.load(f)

    # 1. 检查是否存在 result 内部异常 (注意：这里根据要求检查 result[1] 或者 result[0] 的 API 报错)
    # 在这个任务中，模型的正常输出是 result = [attention_time, "text_answer1", "text_answer2"]
    # 如果 API 报错，通常约定是 result[0] = -2。用户要求检查 result[1] == -2，但因为它是字符串列表，
    # 为了严谨，我们直接检查 result[0] == -2 或 result[1] == -2。
    for sample in res_data:
        res = sample.get("result", [])
        if res and len(res) > 1:
            if res[0] == -2 or res[1] == -2 or str(res[1]) == "-2":
                print(f"Error: Found sample with ID {sample.get('id')} having API error (-2) in result. Please re-run the inference script to fix errors.")
                return

    # 2. 检查样本数量是否一致
    if len(res_data) != len(bench_data):
        print(f"Error: Sample count mismatch! Result has {len(res_data)} samples, Benchmark has {len(bench_data)} samples.")
        return

    # 将 Benchmark 数据通过 ID 建立映射字典，方便查找
    bench_map = {item["id"]: item for item in bench_data}

    total_samples = len(res_data)
    reactive_correct_count = 0
    proactive_correct_count = 0
    fully_correct_count = 0

    for res_sample in res_data:
        s_id = res_sample["id"]
        if s_id not in bench_map:
            print(f"Warning: Result ID {s_id} not found in benchmark data.")
            continue
            
        bench_sample = bench_map[s_id]
        
        result_list = res_sample.get("result", [])
        if not result_list or len(result_list) < 2:
            continue
            
        # 根据 R_to_P 任务的设计：
        # result[0] 是 Reactive 对第一个问题的事实性回答
        # result[1] 是 Proactive 预测的触发时间 (<attention> 的时刻)
        predicted_text = str(result_list[0]).strip()
        try:
            predicted_time = float(result_list[1])
        except (ValueError, TypeError, IndexError):
            predicted_time = -999.0
        
        bench_answers = bench_sample.get("answer", [])
        if not bench_answers or len(bench_answers) < 2:
            continue
            
        # 根据 Benchmark 设计：
        # answer[0] 包含 'text_list'，对应 Reactive 任务的标准答案
        # answer[1] 包含 'trigger_time'，对应 Proactive 任务的触发时间
        target_text_list = bench_answers[0].get("text_list", [])
        target_time = bench_answers[1].get("trigger_time", -1)
        
        # ==========================================
        # 1. 验证 Reactive 正确性
        # ==========================================
        is_reactive_correct = False
        pred_lower = predicted_text.lower()
        
        for tgt_text in target_text_list:
            tgt_lower = str(tgt_text).lower()
            # 满足条件 (1) pred 是 tgt 的子串，或 (2) tgt 是 pred 的子串
            if pred_lower in tgt_lower or tgt_lower in pred_lower:
                is_reactive_correct = True
                break
                
        if is_reactive_correct:
            reactive_correct_count += 1
            
        # ==========================================
        # 2. 验证 Proactive 正确性
        # ==========================================
        is_proactive_correct = False
        if target_time != -1 and (target_time - 1 <= predicted_time <= target_time + 1):
            is_proactive_correct = True
            proactive_correct_count += 1
            
        # ==========================================
        # 3. 验证完全正确性
        # ==========================================
        if is_reactive_correct and is_proactive_correct:
            fully_correct_count += 1

    # 计算百分比
    reactive_accuracy = (reactive_correct_count / total_samples) * 100 if total_samples > 0 else 0
    proactive_accuracy = (proactive_correct_count / total_samples) * 100 if total_samples > 0 else 0
    fully_accuracy = (fully_correct_count / total_samples) * 100 if total_samples > 0 else 0

    # 打印最终结果
    print("=" * 50)
    print(f"R_to_P Evaluation Results:")
    print(f"Total Samples: {total_samples}")
    print("-" * 50)
    print(f"Reactive Correctness:  {reactive_accuracy:.2f}% ({reactive_correct_count}/{total_samples})")
    print(f"Full Correctness:      {fully_accuracy:.2f}% ({fully_correct_count}/{total_samples})")
    print("=" * 50)

if __name__ == "__main__":
    evaluate()
