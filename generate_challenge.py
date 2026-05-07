"""
生成 Task4 提交文件: task_4_test.jsonl
在 rag_challenge.json 上推理，输出标准 JSONL 格式

用法:
  python generate_challenge.py --task 1          # Native RAG
  python generate_challenge.py --task 2           # Optimized RAG
  python generate_challenge.py --task 3           # Agentic RAG
"""

import argparse
import json
from pathlib import Path
from tqdm import tqdm

ROOT = Path(".")
CHALLENGE_DATA = ROOT / "dataset" / "rag_challenge.json"
OUTPUT_FILE = "task_4_test.jsonl"


def generate_challenge(task: str = "1", device: str = "cuda",
                      output_file: str = OUTPUT_FILE,
                      max_samples: int = None):
    """在 challenge 数据集上推理并生成提交文件"""

    if task == "1":
        import task1_native_rag as rag_module
        run_fn = lambda q, tt: rag_module.answer_query(q, task_type=tt, top_k=5, device=device)
    elif task == "2":
        import task2_optimized_rag as rag_module
        run_fn = lambda q, tt: rag_module.answer_query(
            q, task_type=tt, top_k=10, final_top_k=5,
            use_expansion=True, use_rerank=True, device=device)
    elif task == "3":
        import task3_agentic_rag as rag_module
        run_fn = lambda q, tt: rag_module.answer_query(
            q, task_type=tt, max_iterations=5, device=device)
    else:
        raise ValueError(f"Unknown task: {task}")

    with open(CHALLENGE_DATA, "r", encoding="utf-8") as f:
        data = json.load(f)

    if max_samples:
        data = data[:max_samples]

    print(f"Loaded {len(data)} challenge samples. Task {task}.")

    results = []
    for d in tqdm(data, desc=f"Task{task} challenge"):
        try:
            pred = run_fn(d["input"], d.get("task_type", "qa"))
        except Exception as e:
            print(f"Error on {d['id']}: {e}")
            pred = ""
        results.append({"id": d["id"], "prediction": pred})

    with open(output_file, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Written {len(results)} predictions to {output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, choices=["1", "2", "3"], default="1")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--output", type=str, default=OUTPUT_FILE)
    parser.add_argument("--max_samples", type=int, default=None)
    args = parser.parse_args()

    generate_challenge(task=args.task, device=args.device,
                       output_file=args.output, max_samples=args.max_samples)
