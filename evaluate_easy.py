"""
评测脚本：在 rag_easy.json 上评测 Task1 / Task2 / Task3
生成评估指标和结果文件

评测指标:
  - qa_contains: 答案是否包含在回答中
  - qa_f1: 答案与回答的token级F1
  - qa_em: 精确匹配
  - mcq_accuracy: MCQ准确率

用法:
  python evaluate_easy.py --task 1          # 仅评测Task1
  python evaluate_easy.py --task 2         # 仅评测Task2
  python evaluate_easy.py --task 3         # 仅评测Task3
  python evaluate_easy.py                   # 评测全部3个Task
"""

import argparse
import json
import re
from pathlib import Path
from tqdm import tqdm

ROOT = Path(".")
EASY_DATA = ROOT / "dataset" / "rag_easy.json"
CHALLENGE_DATA = ROOT / "dataset" / "rag_challenge.json"


# ==================== 评估指标 ====================

def normalize_answer(s: str) -> str:
    """文本归一化：去空格、转小写"""
    if not s:
        return ""
    s = s.strip()
    s = re.sub(r'\s+', ' ', s)
    s = s.lower()
    # 移除常见标点
    s = re.sub(r'[^\w\s]', '', s)
    return s


def answer_contains_prediction(answer: str, prediction: str) -> bool:
    """qa_contains: 预测中包含答案"""
    norm_ans = normalize_answer(answer)
    norm_pred = normalize_answer(prediction)
    return norm_ans in norm_pred or norm_pred in norm_ans


def token_f1(answer: str, prediction: str) -> float:
    """qa_f1: token级别F1"""
    ans_tokens = normalize_answer(answer).split()
    pred_tokens = normalize_answer(prediction).split()

    if not ans_tokens or not pred_tokens:
        return 0.0

    common = set(ans_tokens) & set(pred_tokens)
    if not common:
        return 0.0

    precision = len(common) / len(pred_tokens)
    recall = len(common) / len(ans_tokens)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def exact_match(answer: str, prediction: str) -> bool:
    """qa_em: 精确匹配"""
    return normalize_answer(answer) == normalize_answer(prediction)


def extract_option_letter(text: str) -> str:
    """从回答中提取选项字母（用于MCQ）"""
    text = text.strip()
    # 匹配单个字母选项
    match = re.match(r'^([A-Z])\b', text)
    if match:
        return match.group(1).upper()
    return text.upper()


def mcq_correct(answer: str, prediction: str) -> bool:
    """
    MCQ准确率判断
    答案可以是: "B", "Repetitive Training Method", "B. Repetitive Training Method"
    """
    norm_ans = normalize_answer(answer)
    norm_pred = normalize_answer(prediction)

    # 精确匹配
    if norm_ans == norm_pred:
        return True

    # 选项字母匹配
    ans_letter = extract_option_letter(answer)
    pred_letter = extract_option_letter(prediction)
    if ans_letter == pred_letter:
        return True

    # 答案包含预测
    if norm_ans in norm_pred or norm_pred in norm_ans:
        return True

    return False


def evaluate_predictions(data: list[dict], predictions: dict[str, str]) -> dict:
    """
    对预测结果计算指标

    Args:
        data: rag_easy.json 原始数据 [{id, input, output, task_type}, ...]
        predictions: {id: prediction_str}

    Returns:
        评测结果字典
    """
    qa_samples = [d for d in data if d.get("task_type") == "qa"]
    mcq_samples = [d for d in data if d.get("task_type") == "mcq"]

    # QA 指标
    qa_contains, qa_f1, qa_em = [], [], []
    for d in qa_samples:
        pid = d["id"]
        if pid not in predictions:
            continue
        pred = predictions[pid]
        ans = d.get("output", "")
        qa_contains.append(1 if answer_contains_prediction(ans, pred) else 0)
        qa_f1.append(token_f1(ans, pred))
        qa_em.append(1 if exact_match(ans, pred) else 0)

    # MCQ 指标
    mcq_correct_list = []
    for d in mcq_samples:
        pid = d["id"]
        if pid not in predictions:
            continue
        pred = predictions[pid]
        ans = d.get("output", "")
        mcq_correct_list.append(1 if mcq_correct(ans, pred) else 0)

    result = {}
    if qa_samples:
        result["qa_contains"] = round(sum(qa_contains) / len(qa_contains), 4) if qa_contains else 0
        result["qa_f1"] = round(sum(qa_f1) / len(qa_f1), 4) if qa_f1 else 0
        result["qa_em"] = round(sum(qa_em) / len(qa_em), 4) if qa_em else 0
        result["num_qa"] = len(qa_samples)
        result["num_qa_predicted"] = len(qa_contains)

    if mcq_samples:
        result["mcq_accuracy"] = round(sum(mcq_correct_list) / len(mcq_correct_list), 4) if mcq_correct_list else 0
        result["num_mcq"] = len(mcq_samples)
        result["num_mcq_predicted"] = len(mcq_correct_list)

    result["total"] = len(data)
    return result


# ==================== 主评测逻辑 ====================

def run_task1(data: list[dict], device: str = "cuda",
              output_file: str = "results/task1_predictions.json") -> dict:
    """运行 Task1 Native RAG 并评测"""
    import task1_native_rag as task1

    predictions = {}
    print("\n=== Running Task1: Native RAG ===")
    for d in tqdm(data, desc="Task1"):
        try:
            pred = task1.answer_query(d["input"], task_type=d.get("task_type", "qa"),
                                      top_k=5, device=device)
        except Exception as e:
            print(f"Error on {d['id']}: {e}")
            pred = ""
        predictions[d["id"]] = pred

    # 保存预测
    Path("results").mkdir(exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(predictions, f, ensure_ascii=False, indent=2)

    # 评测
    metrics = evaluate_predictions(data, predictions)
    print(f"\nTask1 Results: {metrics}")
    return metrics


def run_task2(data: list[dict], device: str = "cuda",
              output_file: str = "results/task2_predictions.json") -> dict:
    """运行 Task2 Optimized RAG 并评测"""
    import task2_optimized_rag as task2

    predictions = {}
    print("\n=== Running Task2: Optimized RAG ===")
    for d in tqdm(data, desc="Task2"):
        try:
            pred = task2.answer_query(
                d["input"],
                task_type=d.get("task_type", "qa"),
                top_k=10,
                final_top_k=5,
                use_expansion=True,
                use_rerank=True,
                device=device,
            )
        except Exception as e:
            print(f"Error on {d['id']}: {e}")
            pred = ""
        predictions[d["id"]] = pred

    # 保存预测
    Path("results").mkdir(exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(predictions, f, ensure_ascii=False, indent=2)

    metrics = evaluate_predictions(data, predictions)
    print(f"\nTask2 Results: {metrics}")
    return metrics


def run_task3(data: list[dict], device: str = "cuda",
              output_file: str = "results/task3_predictions.json") -> dict:
    """运行 Task3 Agentic RAG 并评测"""
    import task3_agentic_rag as task3

    predictions = {}
    print("\n=== Running Task3: Agentic RAG ===")
    for d in tqdm(data, desc="Task3"):
        try:
            pred = task3.answer_query(
                d["input"],
                task_type=d.get("task_type", "qa"),
                max_iterations=5,
                device=device,
            )
        except Exception as e:
            print(f"Error on {d['id']}: {e}")
            pred = ""
        predictions[d["id"]] = pred

    # 保存预测
    Path("results").mkdir(exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(predictions, f, ensure_ascii=False, indent=2)

    metrics = evaluate_predictions(data, predictions)
    print(f"\nTask3 Results: {metrics}")
    return metrics


# ==================== 生成 challenge JSONL ====================

def save_challenge_jsonl(predictions: dict, output_file: str):
    """保存为 Task4 要求的 JSONL 格式"""
    with open(output_file, "w", encoding="utf-8") as f:
        for pid, pred in predictions.items():
            record = {"id": pid, "prediction": pred}
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"Saved challenge JSONL to {output_file}")


# ==================== 主入口 ====================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, choices=["1", "2", "3", "all"],
                        default="all", help="Which task to evaluate")
    parser.add_argument("--device", type=str, default="cuda",
                        help="Device: cuda or cpu")
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Limit number of samples (for debugging)")
    args = parser.parse_args()

    # 加载数据
    with open(EASY_DATA, "r", encoding="utf-8") as f:
        data = json.load(f)

    if args.max_samples:
        data = data[:args.max_samples]

    print(f"Loaded {len(data)} samples from rag_easy.json")
    print(f"QA: {sum(1 for d in data if d.get('task_type')=='qa')}, "
          f"MCQ: {sum(1 for d in data if d.get('task_type')=='mcq')}")

    all_results = {}

    if args.task in ["1", "all"]:
        m1 = run_task1(data, device=args.device)
        all_results["task1"] = m1

    if args.task in ["2", "all"]:
        m2 = run_task2(data, device=args.device)
        all_results["task2"] = m2

    if args.task in ["3", "all"]:
        m3 = run_task3(data, device=args.device)
        all_results["task3"] = m3

    # 保存汇总
    Path("results").mkdir(exist_ok=True)
    summary_file = "results/eval_summary.json"
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    print(f"\nAll results saved to {summary_file}")


if __name__ == "__main__":
    main()
