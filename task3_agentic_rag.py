"""
Task 3: Agentic RAG Pipeline (Optimized for 1.5B Model)
基于 ReAct (Reason + Act) 范式，修复解析失败、截断、小模型格式不稳定等问题。
"""
import sys
import re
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

# ==================== Agent System Prompt (含 Few-Shot) ====================
AGENT_SYSTEM_PROMPT = """You are a research assistant with access to a Wikipedia search tool.
Available Tools:
- wiki_search: Searches Wikipedia for relevant information. Input: a search query string.

Output Format (STRICTLY FOLLOW):
To search Wikipedia:
Thought: [your reasoning]
Action: wiki_search
Action Input: [your search query]

To provide the final answer:
Thought: [final reasoning based on observations]
Final Answer: [your answer]

Example:
User: What is the capital of France?
Assistant:
Thought: I need to verify the capital of France.
Action: wiki_search
Action Input: capital of France
User: Observation: [1] France: Paris is the capital and most populous city...
Assistant:
Thought: The result clearly states Paris is the capital.
Final Answer: Paris

Rules:
1. Always follow the exact format above. Do NOT add extra conversational text.
2. If you already know the answer confidently, output Final Answer directly.
3. If unsure, use wiki_search. You may search up to {max_iter} times.
4. For MCQ: return the option letter AND the full option text. For QA: return only the factual answer.
"""

# ==================== ReAct Agent Components ====================
def extract_question(input_text: str) -> str:
    if "Question:" in input_text:
        return input_text.split("Question:", 1)[1].strip()
    return input_text.strip()

def parse_model_output(output: str) -> dict:
    """修复正则匹配，去除末尾多余空格，提高容错率"""
    output = output.strip()
    
    # 检查 Final Answer
    fa_match = re.search(r"Final Answer:\s*(.+)", output, re.IGNORECASE | re.DOTALL)
    if fa_match:
        return {"type": "final", "answer": fa_match.group(1).strip()}

    # 检查 Action 和 Action Input
    action_match = re.search(r"Action:\s*(\w+)", output, re.IGNORECASE)
    input_match = re.search(r"Action Input:\s*(.+)", output, re.IGNORECASE | re.DOTALL)

    if action_match and input_match:
        query = input_match.group(1).strip().strip('\"\'').strip()
        return {"type": "action", "action": action_match.group(1).strip(), "query": query}

    return {"type": "unknown", "raw": output}

@torch.no_grad()
def llm_chat(messages: list[dict], model, tokenizer,
             max_new_tokens: int = 512,
             temperature: float = 0.1,
             do_sample: bool = True) -> str:
    """调用LLM对话，移除有害的 stop_strings，调低 temperature 提升格式稳定性"""
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        do_sample=do_sample,
        pad_token_id=tokenizer.eos_token_id,
    )
    response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    return response.strip()

def wiki_search(query: str, top_k: int = 10) -> str:
    url = f"{API_BASE}/search"
    payload = {"queries": [query], "top_k": top_k}
    try:
        resp = requests.post(url, json=payload, timeout=30)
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
                })
        if not results:
            return "No relevant Wikipedia articles found."
        formatted = []
        for i, r in enumerate(results):
            excerpt = r['text'][:500]
            formatted.append(f"[{i+1}] {r.get('title', 'Article')}: {excerpt}")
        return "\n\n".join(formatted)
    except Exception as e:
        return f"Search API error: {str(e)}"

# ==================== Agentic RAG 主循环 ====================
def answer_query(query: str, task_type: str = "qa",
                 top_k: int = 10,
                 max_iterations: int = 5,
                 device: str = "cuda") -> str:
    model, tokenizer = init_models(device=device)
    system_prompt = AGENT_SYSTEM_PROMPT.format(max_iter=max_iterations)
    question = extract_question(query)
    
    if task_type == "mcq":
        user_msg = f"Answer the following multiple choice question.\nReturn only the correct option text.\n\nQuestion: {question}"
    else:
        user_msg = f"Answer the following question.\nReturn only the final answer.\n\nQuestion: {question}"

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_msg},
    ]

    iteration = 0
    while iteration < max_iterations:
        iteration += 1
        llm_output = llm_chat(messages, model, tokenizer)
        messages.append({"role": "assistant", "content": llm_output})

        parsed = parse_model_output(llm_output)

        if parsed["type"] == "final":
            return parsed["answer"]

        elif parsed["type"] == "action":
            action = parsed["action"]
            action_input = parsed["query"]
            if action.lower() == "wiki_search":
                observation = wiki_search(action_input, top_k=top_k)
            else:
                observation = f"Unknown tool: {action}. Please use wiki_search."
            messages.append({"role": "user", "content": f"Observation: {observation}"})
        else:
            # 解析失败时给出明确格式提示，防止模型跑偏
            messages.append({"role": "user", "content": "Format error. Please strictly follow:\nThought: ...\nAction: wiki_search\nAction Input: ...\nOR\nThought: ...\nFinal Answer: ..."})

    # 🛡️ 达到最大迭代次数：强制模型基于历史观测输出最终答案
    messages.append({"role": "user", "content": "Maximum search attempts reached. Based on all previous observations, synthesize your answer now. Output strictly: Final Answer: [your answer]"})
    final_output = llm_chat(messages, model, tokenizer, max_new_tokens=256, temperature=0.1)
    parsed_final = parse_model_output(final_output)
    if parsed_final["type"] == "final":
        return parsed_final["answer"]
    
    # 兜底返回
    return final_output.strip()

if __name__ == "__main__":
    test_query = "Question: What is the capital of France?"
    result = answer_query(test_query, task_type="qa", device="cuda")
    print("Answer:", result)