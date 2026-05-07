"""
评估 Answer Faithfulness 和 Answer Relevance 指标
- Faithfulness: 最终回答是否严格基于召回的上下文，是否发生"脱离知识库的幻觉"
- Relevance: 最终回答是否直接切中用户提问，有无答非所问

使用本地 Qwen3.5-9B-Instruct 进行评分（0-5分）
"""

import json
import argparse
from pathlib import Path
from tqdm import tqdm

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(".")
LLM_DIR = ROOT / "Qwen3.5-9B-Instruct"

EASY_DATA = ROOT / "dataset" / "rag_easy.json"
RESULTS_DIR = ROOT / "results"

# ==================== 全局单例 ====================
_model = None
_tokenizer = None


def init_model(device: str = "cuda"):
    global _model, _tokenizer
    if _model is None:
        _tokenizer = AutoTokenizer.from_pretrained(str(LLM_DIR), trust_remote_code=True)
        _model = AutoModelForCausalLM.from_pretrained(
            str(LLM_DIR),
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
        _model.eval()
    return _model, _tokenizer


# ==================== 评分 Prompt ====================

SCORING_PROMPT = """You are an expert evaluator assessing the quality of RAG system outputs.

Given a Question, its retrieved Context, and the system's Answer, evaluate TWO metrics:

1. Faithfulness (0-5): Does the answer strictly rely on the provided context?
   - 0: Complete hallucination, answer contradicts context or introduces false information
   - 1: Mostly fabricated, very little support in context
   - 2: Partially grounded, several unsupported claims
   - 3: Moderately faithful, some details unsupported
   - 4: Mostly faithful, minor unsupported details
   - 5: Perfectly faithful, every claim directly supported by context

2. Relevance (0-5): Does the answer directly address what the user asked?
   - 0: Completely off-topic, answering something else entirely
   - 1: Mostly irrelevant to the question
   - 2: Partially relevant, misses key aspects
   - 3: Moderately relevant, addresses main question but with extra noise
   - 4: Mostly relevant, directly answers with minor tangents
   - 5: Perfectly relevant, precise and focused answer

Question: {question}

Retrieved Context:
{context}

Answer: {answer}

Output your evaluation in exactly this format (one line, no extra text):
Faithfulness: <score>
Relevance: <score>"""


def build_context_text(contexts: list[dict]) -> str:
    """将检索到的上下文列表格式化为字符串"""
    if not contexts:
        return "[No context retrieved]"
    lines = []
    for i, ctx in enumerate(contexts):
        title = ctx.get("title", "Context")
        text = ctx.get("text", ctx.get("contents", ""))
        lines.append(f"[{i+1}] {title}: {text[:500]}")
    return "\n\n".join(lines)


def extract_question(input_text: str) -> str:
    """从input中提取纯问题"""
    if "Question:" in input_text:
        return input_text.split("Question:", 1)[1].strip()
    return input_text.strip()


@torch.no_grad()
def score_answer(question: str, contexts: list[dict], answer: str,
                 model, tokenizer,
                 max_new_tokens: int = 128) -> tuple[float, float]:
    """
    调用LLM对单个回答进行双指标评分
    Returns: (faithfulness, relevance)
    """
    context_text = build_context_text(contexts)
    prompt = SCORING_PROMPT.format(
        question=question,
        context=context_text,
        answer=answer
    )

    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)

    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        temperature=0.1,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )
    response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    response = response.strip()

    # 解析评分结果
    faithfulness, relevance = None, None
    for line in response.split("\n"):
        line = line.strip()
        if line.startswith("Faithfulness:"):
            try:
                faithfulness = float(line.split(":", 1)[1].strip().split()[0])
                faithfulness = max(0.0, min(5.0, faithfulness))
            except (ValueError, IndexError):
                pass
        elif line.startswith("Relevance:"):
            try:
                relevance = float(line.split(":", 1)[1].strip().split()[0])
                relevance = max(0.0, min(5.0, relevance))
            except (ValueError, IndexError):
                pass

    # 如果解析失败，尝试从响应中提取数字
    if faithfulness is None or relevance is None:
        import re
        numbers = re.findall(r"\b([0-5](?:\.[0-9])?)\b", response)
        if len(numbers) >= 2:
            faithfulness = float(numbers[0])
            relevance = float(numbers[1])
        elif len(numbers) == 1:
            val = float(numbers[0])
            if faithfulness is None:
                faithfulness = val
            if relevance is None:
                relevance = val

    # 默认值（解析失败时）
    if faithfulness is None:
        faithfulness = 0.0
    if relevance is None:
        relevance = 0.0

    return faithfulness, relevance


def load_predictions(pred_file: Path) -> dict:
    """加载预测结果文件"""
    with open(pred_file, "r", encoding="utf-8") as f:
        return json.load(f)


def load_contexts_for_sample(sample_id: str, data: list[dict]) -> list[dict]:
    """
    尝试从原始数据中获取该样本的检索上下文
    如果数据中没有存储上下文，则返回空列表（依赖评分prompt的few-shot或默认行为）
    """
    for d in data:
        if d.get("id") == sample_id:
            # 原始数据可能不包含contexts字段，此处预留接口
            return d.get("contexts", [])
    return []


def evaluate_task(task_num: int, device: str = "cuda",
                 max_samples: int = None) -> dict:
    """
    对指定Task的预测结果进行双指标评估
    """
    pred_file = RESULTS_DIR / f"task{task_num}_predictions.json"
    if not pred_file.exists():
        print(f"⚠️  预测文件不存在: {pred_file}")
        return {}

    predictions = load_predictions(pred_file)
    print(f"📂 加载 Task{task_num} 预测: {len(predictions)} 条")

    # 加载原始数据（用于获取question和context）
    with open(EASY_DATA, "r", encoding="utf-8") as f:
        raw_data = json.load(f)
    data_map = {d["id"]: d for d in raw_data}

    model, tokenizer = init_model(device=device)

    results = {}
    samples = list(predictions.items())

    if max_samples:
        samples = samples[:max_samples]

    for sample_id, pred in tqdm(samples, desc=f"Task{task_num} scoring"):
        original = data_map.get(sample_id, {})
        question = original.get("input", "")
        answer = pred

        # 尝试获取上下文（如果原始数据中有的话）
        contexts = original.get("contexts", [])
        # 如果没有上下文，则传空列表，让LLM基于"无上下文"情况评分
        # （faithfulness应该很低，如果回答很详细的话）

        faithfulness, relevance = score_answer(
            question=question,
            contexts=contexts,
            answer=answer,
            model=model,
            tokenizer=tokenizer
        )

        results[sample_id] = {
            "faithfulness": faithfulness,
            "relevance": relevance,
            "average": round((faithfulness + relevance) / 2, 4)
        }

    # 汇总统计
    if results:
        all_f = [r["faithfulness"] for r in results.values()]
        all_r = [r["relevance"] for r in results.values()]
        all_a = [r["average"] for r in results.values()]

        summary = {
            "task": f"task{task_num}",
            "num_samples": len(results),
            "faithfulness_mean": round(sum(all_f) / len(all_f), 4),
            "faithfulness_std": round(
                (sum((x - sum(all_f)/len(all_f))**2 for x in all_f) / len(all_f)) ** 0.5, 4
            ),
            "relevance_mean": round(sum(all_r) / len(all_r), 4),
            "relevance_std": round(
                (sum((x - sum(all_r)/len(all_r))**2 for x in all_r) / len(all_r)) ** 0.5, 4
            ),
            "average_mean": round(sum(all_a) / len(all_a), 4),
            "average_std": round(
                (sum((x - sum(all_a)/len(all_a))**2 for x in all_a) / len(all_a)) ** 0.5, 4
            ),
        }
    else:
        summary = {"task": f"task{task_num}", "num_samples": 0}

    return results, summary


def main():
    parser = argparse.ArgumentParser(description="评估 Faithfulness 和 Relevance 指标")
    parser.add_argument("--task", type=str, choices=["1", "2", "3", "all"],
                        default="all", help="评估哪个Task")
    parser.add_argument("--device", type=str, default="cuda", help="设备")
    parser.add_argument("--max_samples", type=int, default=None,
                        help="限制样本数（用于调试）")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(exist_ok=True, parents=True)

    all_summaries = {}

    tasks = ["1", "2", "3"] if args.task == "all" else [args.task]

    for t in tasks:
        print(f"\n{'='*50}")
        print(f"开始评估 Task {t}")
        print(f"{'='*50}")
        results, summary = evaluate_task(t, device=args.device,
                                          max_samples=args.max_samples)
        if results:
            # 保存详细结果
            detail_file = RESULTS_DIR / f"task{t}_faithfulness_relevance.json"
            with open(detail_file, "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            print(f"💾 详细结果已保存: {detail_file}")

            all_summaries[t] = summary
            print(f"\n📊 Task{t} 汇总:")
            print(f"   Faithfulness: {summary['faithfulness_mean']:.4f} ± {summary['faithfulness_std']:.4f}")
            print(f"   Relevance:    {summary['relevance_mean']:.4f} ± {summary['relevance_std']:.4f}")
            print(f"   Average:      {summary['average_mean']:.4f} ± {summary['average_std']:.4f}")

    # 保存总览
    if all_summaries:
        summary_file = RESULTS_DIR / "faithfulness_relevance_summary.json"
        with open(summary_file, "w", encoding="utf-8") as f:
            json.dump(all_summaries, f, ensure_ascii=False, indent=2)
        print(f"\n💾 汇总结果已保存: {summary_file}")


if __name__ == "__main__":
    main()
