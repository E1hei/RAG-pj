"""
Task 2: Optimized RAG Pipeline
优化方向：
  - Pre-Retrieval: Query Expansion（利用LLM改写/扩展查询）
  - Post-Retrieval: Reranking（使用重排模型对检索结果排序）
  - 检索使用外部 Search API
"""

import sys
from pathlib import Path
from typing import Optional

ROOT = Path(".")
LLM_DIR = ROOT / "Qwen2.5-1.5B-Instruct"
API_BASE = "http://47.101.185.34:25020"

import torch
import numpy as np
import requests
from transformers import AutoModelForCausalLM, AutoTokenizer
import task1_native_rag as native_rag


def search_chunks(query: str, top_k: int = 5) -> list[dict]:
    """调用外部 Search API 进行检索"""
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


# ==================== 全局单例 ====================
_embedder = None
_model = None
_tokenizer = None


def init_models(device: str = "cuda"):
    """初始化各组件"""
    global _embedder, _model, _tokenizer

    # 由于使用 API，不再需要本地 embedder 和 vector store
    # 仅初始化 LLM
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


# ==================== Pre-Retrieval: Query Expansion ====================

def extract_question(query: str) -> str:
    """从input中提取纯问题"""
    if "Question:" in query:
        return query.split("Question:", 1)[1].strip()
    return query.strip()


@torch.no_grad()
def expand_query(query: str, model, tokenizer,
                 max_new_tokens: int = 64) -> str:
    """
    使用LLM对问题进行改写和扩展
    策略：生成多个同义/扩展查询，取最优
    """
    question = extract_question(query)

    expand_prompt = f"""You are a query expansion assistant. Rewrite the following question into 2-3 different search queries that would help retrieve relevant Wikipedia articles.

Original question: {question}

Generate 2-3 alternative queries, one per line. Each query should be concise and keyword-rich for retrieval.
Queries:"""

    messages = [{"role": "user", "content": expand_prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)

    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        temperature=0.3,
        do_sample=True,
        pad_token_id=tokenizer.eos_token_id,
    )
    response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)

    # 解析生成的查询
    expanded_queries = [question]  # 保留原查询
    for line in response.strip().split('\n'):
        line = line.strip().strip('"').strip()
        if line and len(line) > 5:
            expanded_queries.append(line)

    return expanded_queries


# ==================== Post-Retrieval: Reranking ====================

def rerank(query: str, contexts: list[dict],
           top_k: int = 5) -> list[dict]:
    """
    对检索结果进行重排序（使用 API 返回的 score）
    策略：直接使用 API 返回的 score 排序
    """
    if not contexts:
        return contexts

    reranked = []
    for ctx in contexts:
        orig_score = ctx.get('score', 0.0)
        new_ctx = dict(ctx)
        new_ctx['combined_score'] = orig_score
        reranked.append(new_ctx)

    # 按分数排序
    reranked.sort(key=lambda x: x['combined_score'], reverse=True)
    return reranked[:top_k]


# ==================== Optimized RAG Pipeline ====================

def build_prompt(query: str, contexts: list[dict], task_type: str = "qa") -> str:
    """构建Prompt"""
    question = extract_question(query)

    context_text = ""
    for i, ctx in enumerate(contexts):
        context_text += f"[{i+1}] {ctx.get('title', 'Context')}: {ctx['text'][:400]}\n\n"

    if task_type == "mcq":
        prompt = f"""You are a helpful assistant. Answer the multiple choice question based on the given context.

Context:
{context_text}
Question: {question}

Return only the correct option text (the full answer text, not just the letter)."""
    else:
        prompt = f"""You are a helpful assistant. Answer the question based on the given context.

Context:
{context_text}
Question: {question}

Return only the final answer."""

    return prompt


@torch.no_grad()
def generate_answer(prompt: str, model, tokenizer,
                     max_new_tokens: int = 64) -> str:
    """LLM生成"""
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)

    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        temperature=0.0,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )
    response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    return response.strip()


def answer_query(query: str, task_type: str = "qa",
                  top_k: int = 5,          # 检索更多
                  use_expansion: bool = True,
                  use_rerank: bool = True,
                  device: str = "cuda") -> str:
    """
    Optimized RAG推理

    Args:
        query: 用户问题
        task_type: "qa" 或 "mcq"
        top_k: 初始检索数量
        final_top_k: 重排后最终送入LLM的上下文数量
        use_expansion: 是否使用查询扩展
        use_rerank: 是否使用重排序
        device: cuda 或 cpu
    """
    model, tokenizer = init_models(device=device)

    # Step 1: Pre-Retrieval — Query Expansion
    if use_expansion:
        expanded_queries = expand_query(query, model, tokenizer)
    else:
        expanded_queries = [extract_question(query)]

    # Step 2: 向量检索（对每个扩展查询检索，合并去重）
    all_chunks = {}
    for eq in expanded_queries[:3]:  # 最多3个扩展查询
        results = search_chunks(eq, top_k=top_k)
        for r in results:
            key = (r['doc_id'], r.get('chunk_id', r['doc_id']))
            if key not in all_chunks:
                all_chunks[key] = r

    contexts = list(all_chunks.values())

    # Step 3: Post-Retrieval — Reranking
    if use_rerank and contexts:
        contexts = rerank(query, contexts, top_k=top_k)
    else:
        contexts = contexts[:top_k]

    # Step 4: 构建Prompt并生成
    prompt = build_prompt(query, contexts, task_type=task_type)
    answer = generate_answer(prompt, model, tokenizer)

    return answer


if __name__ == "__main__":
    test_query = (
        "Answer the following question.\nReturn only the final answer.\n\n"
        "Question: What is the capital of France?"
    )
    result = answer_query(test_query, task_type="qa", device="cuda")
    print("Answer:", result)
