# RAG 实验脚本说明

## 目录结构

```
.
│
├── README.md                # 本目录说明
├── download.txt             # 下载数据集/模型的来源说明
├── api_README.md            # 向量数据库的 API 说明
│
├── chunking.py              # 基础模块：文本分块 + Embedding + FAISS索引构建
├── task1_native_rag.py      # Task1: Native RAG
├── task2_optimized_rag.py   # Task2: Optimized RAG (Query Expansion + Reranking)
├── task3_agentic_rag.py     # Task3: Agentic RAG (ReAct Loop)
├── evaluate_easy.py         # 评测脚本：在 rag_easy.json 上评测所有 Task
├── generate_challenge.py    # Task4: 生成 challenge 提交文件
├── evaluate_faithfulness_relevance.py      # 评测脚本：评估回答的忠实性和相关性
│
├── wikipedia/               # Wikipedia 语料（parquet 文件）
├── results/                 # 评测结果汇总 
├── Qwen2.5-1.5B-Instruct/   # LLM 模型
├── Qwen3.5-9B-Instruct/     # LLM 教师模型（用于评估结果）
├── bge-large-en-v1.5/       # Embedding 模型
├── index/                   # FAISS 索引（自动生成）
└── dataset/                 # 评测数据集
    ├── rag_easy.json
    └── rag_challenge.json
```

## 环境依赖

```bash
pip install torch transformers sentence-transformers faiss-cpu faiss-gpu pandas pyarrow tqdm
```

## 使用方法

### Step 0: 对语料库切块并构建 FAISS 索引

```bash
python chunking.py
```

这会加载 Wikipedia 语料 → 分块 → 向量化 → 构建 FAISS 索引，保存到 `index/`。
16 bit 精度
在parquet文件层面原子级操作，qarquet文件处理完后删除内存占用，支持断点恢复。
确保写入前磁盘空间足够

### Step 1: 在 rag_easy.json 上评测

```bash
# 评测所有3个Task
python evaluate_easy.py

# 仅评测 Task1
python evaluate_easy.py --task 1

# 仅评测 Task2
python evaluate_easy.py --task 2

# 仅评测 Task3
python evaluate_easy.py --task 3

# 限制样本数量（调试用）
python evaluate_easy.py --task 1 --max_samples 10 --device cuda
```

结果保存到 `results/eval_summary.json` 和 `results/task{1,2,3}_predictions.json`。

### Step 2: 生成 Challenge 提交文件

```bash
# 用 Task1 生成提交文件
python generate_challenge.py --task 1

# 用 Task2 生成提交文件
python generate_challenge.py --task 2

# 用 Task3 生成提交文件
python generate_challenge.py --task 3
```

输出: `task_4_test.jsonl`（符合平台要求的 JSONL 格式）

## 各 Task 核心设计

| Task | 检索 | 优化策略 | 生成 |
|------|------|---------|------|
| Task1 | 向量检索 (Top-K) | 无 | LLM 直接生成 |
| Task2 | Query Expansion + Reranking | Pre/Post-Retrieval 优化 | LLM 直接生成 |
| Task3 | Agent 自主决定关键词 | ReAct Loop（最多5轮） | 工具调用后生成 |

## Task3 Agentic RAG 扩展思路（可替换 `task3_agentic_rag.py` 中的策略）

- **Sub-question Decomposition**: 将复杂多跳问题拆分为多个子问题
- **Self-Reflection**: 模型自我反思检索结果是否充分
- **Hybrid Search**: 混合 BM25 + 向量检索
