"""
Task 1: Native RAG Pipeline
- 检索 -> 生成 的基础架构
- 支持单条query推理，返回答案
- 检索使用外部 Search API
"""

import sys
from pathlib import Path
from typing import Optional

ROOT = Path(".")
LLM_DIR = ROOT / "Qwen2.5-1.5B-Instruct"
API_BASE = "http://47.101.185.34:25020"

import torch
import requests
from transformers import AutoModelForCausalLM, AutoTokenizer


# ==================== 全局单例 ====================
_model = None
_tokenizer = None


def init_models(device: str = "cuda"):
    """初始化LLM（惰性加载，首次调用时初始化）"""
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


def search_chunks(query: str, top_k: int = 5) -> list[dict]:
    """
    调用外部 Search API 进行检索
    """
    url = f"{API_BASE}/search"
    payload = {"queries": [query], "top_k": top_k}

    resp = requests.post(url, json=payload, timeout=600)
    resp.raise_for_status()
    data = resp.json()

    results = []
    for qr in data.get("query_results", []):
        for r in qr.get("results", []):
            doc = r.get("document", {})
            results.append({
                "score": r.get("score", 0.0),
                "title": doc.get("title", ""),
                "text": doc.get("contents", ""),
                "doc_id": doc.get("id", ""),
                "wikipedia_id": doc.get("wikipedia_id", ""),
            })
    return results


def build_prompt(query: str, contexts: list[dict], task_type: str = "qa") -> str:
    """
    构建Prompt模板

    Args:
        query: 用户问题（原始input字段）
        contexts: 检索到的上下文列表
        task_type: "qa" 或 "mcq"
    """
    # 提取Question部分
    if "Question:" in query:
        question = query.split("Question:", 1)[1].strip()
    else:
        question = query.strip()

    # 拼接上下文
    context_text = ""
    for i, ctx in enumerate(contexts):
        context_text += f"[{i+1}] {ctx.get('title', 'Context')}: {ctx['text'][:300]}\n\n"

    if task_type == "mcq":
        prompt = f"""You are a helpful assistant. Answer the multiple choice question based on the given context.

Context:
{context_text}
Question: {question}

Return only the correct option text (the full answer, not just the letter)."""
    else:
        prompt = f"""You are a helpful assistant. Answer the question based on the given context.

Context:
{context_text}
Question: {question}

Return only the final answer."""

    return prompt


@torch.no_grad()
def generate_answer(prompt: str, model, tokenizer,
                   max_new_tokens: int = 64,
                   temperature: float = 0.0,
                   do_sample: bool = False) -> str:
    """调用LLM生成答案"""
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)

    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        temperature=temperature if do_sample else 0.0,
        do_sample=do_sample,
        pad_token_id=tokenizer.eos_token_id,
    )
    response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    return response.strip()


def answer_query(query: str, task_type: str = "qa",
                  top_k: int = 5,
                  device: str = "cuda") -> str:
    """
    对单条query进行RAG推理

    Args:
        query: 用户问题（含"Answer the following..."前缀）
        task_type: "qa" 或 "mcq"
        top_k: 召回chunk数量
        device: cuda 或 cpu

    Returns:
        模型生成的答案字符串
    """
    model, tokenizer = init_models(device=device)

    # 1. 检索 (API调用)
    contexts = search_chunks(query, top_k=top_k)

    # 2. 构建Prompt
    prompt = build_prompt(query, contexts, task_type=task_type)

    # 3. 生成
    answer = generate_answer(prompt, model, tokenizer)

    return answer


if __name__ == "__main__":
    # 快速测试
    test_query = (
        "Answer the following question.\nReturn only the final answer.\n\n"
        "Question: What is the capital of France?"
    )
    result = answer_query(test_query, task_type="qa", device="cuda")
    print("Answer:", result)
