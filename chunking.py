"""
RAG Base Module: Text Chunking and Embedding (File-Level Atomicity)
- Stream processing: Read -> Chunk -> Embed -> Clear per file
- Checkpointing support for resuming
- Optimized: Chunks are written to disk ONLY after a full parquet file is processed.
             This ensures data integrity during checkpoint recovery.
"""
# 请确认你的磁盘空间足够！！！
# 不然会出现严重的文件损坏，无法恢复！！！

import json
import pickle
import gc
from pathlib import Path
import numpy as np
import pandas as pd
from tqdm import tqdm
import torch
import faiss

# ===================== 路径配置 =====================
ROOT = Path(".")
WIKIPEDIA_DIR = ROOT / "wikipedia"
# EASY_DATA = ROOT / "dataset" / "rag_easy.json"
# CHALLENGE_DATA = ROOT / "dataset" / "rag_challenge.json"
# LLM_DIR = ROOT / "Qwen2.5-1.5B-Instruct"
EMBEDDER_DIR = ROOT / "bge-large-en-v1.5"
INDEX_DIR = ROOT / "index"
INDEX_DIR.mkdir(exist_ok=True, parents=True)

# 断点续传文件
CHECKPOINT_FILE = INDEX_DIR / "rag_progress.json"

# 默认分块参数
DEFAULT_CHUNK_SIZE = 384
EMBEDDING_BATCH_SIZE = 1024
DEFAULT_OVERLAP = 32


def chunk_text(text: str, chunk_size: int = DEFAULT_CHUNK_SIZE,
               overlap: int = DEFAULT_OVERLAP, is_english: bool = True) -> list[str]:
    """固定长度滑动窗口分块"""
    if not text or not text.strip():
        return []

    if is_english:
        import re
        text = re.sub(r'\s+', ' ', text).strip()
        words = text.split(' ')
    else:
        words = list(text)

    if len(words) <= chunk_size:
        return [text]

    chunks = []
    step = chunk_size - overlap
    for i in range(0, len(words), step):
        chunk_words = words[i:i + chunk_size]
        chunk_text = ' '.join(chunk_words) if is_english else ''.join(chunk_words)
        chunks.append(chunk_text)
        if i + chunk_size >= len(words):
            break
    return chunks


class Embedder:
    def __init__(self, model_dir: Path = EMBEDDER_DIR, device: str = "cuda", use_fp16: bool = True):
        from sentence_transformers import SentenceTransformer

        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        load_kwargs = {"device": device}
        if use_fp16 and device == "cuda":
            load_kwargs["model_kwargs"] = {"torch_dtype": torch.float16}

        try:
            self.model = SentenceTransformer(str(model_dir), **load_kwargs)
        except TypeError:
            self.model = SentenceTransformer(str(model_dir), device=device)
            if use_fp16:
                self.model = self.model.half()
                
        self.model.max_seq_length = 512
        self.embedding_dim = self.model.get_sentence_embedding_dimension()

    def encode(self, texts: list[str], normalize: bool = True) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.embedding_dim), dtype=np.float32)
        return self.model.encode(
            texts,
            batch_size=EMBEDDING_BATCH_SIZE, 
            show_progress_bar=False,
            normalize_embeddings=normalize,
            convert_to_numpy=True,
            device=self.model.device
        )


class VectorStore:
    """FAISS向量索引封装 - 支持增量添加和元数据流式写入"""

    def __init__(self, index_dir: Path = INDEX_DIR):
        self.index_dir = index_dir
        self.index = None
        self.chunks = []  # 仅在需要搜索时加载到内存，构建时保持为空
        self.embedding_dim = 1024

    def init_empty(self, dim: int):
        """初始化空索引"""
        self.embedding_dim = dim
        self.index = faiss.IndexFlatIP(dim)
        self.chunks = []
        # 初始化时清除旧的 chunks 文件
        if (self.index_dir / "chunks.pkl").exists():
            (self.index_dir / "chunks.pkl").unlink()

    def add_batch(self, embeddings: np.ndarray):
        """仅添加向量到 FAISS 索引（内存中）"""
        if self.index is None:
            raise ValueError("Index not initialized. Call init_empty or load first.")
        self.index.add(embeddings.astype(np.float32))

    def append_chunks_to_disk(self, chunk_list: list[dict]):
        """
        将一批次的元数据追加写入到 chunks.pkl (ab模式)。
        在本流程中，这会在处理完整个 parquet 文件后调用一次。
        """
        with open(self.index_dir / "chunks.pkl", "ab") as f:
            pickle.dump(chunk_list, f)

    def load(self, load_chunks: bool = False):
        """
        加载索引。
        Args:
            load_chunks: 是否同时加载 chunks 到内存。
        """
        if not (self.index_dir / "faiss.index").exists():
            raise FileNotFoundError("FAISS index file not found.")
            
        self.index = faiss.read_index(str(self.index_dir / "faiss.index"))
        self.embedding_dim = self.index.d
        print(f"📥 已加载 FAISS 索引，包含 {self.index.ntotal} 个向量")

        self.chunks = []
        if load_chunks:
            chunks_file = self.index_dir / "chunks.pkl"
            if chunks_file.exists():
                print("📥 正在加载元数据 chunks.pkl...")
                with open(chunks_file, "rb") as f:
                    while True:
                        try:
                            batch_chunks = pickle.load(f)
                            self.chunks.extend(batch_chunks)
                        except EOFError:
                            break
                print(f"📥 元数据加载完成，共 {len(self.chunks)} 条记录")
            else:
                print("⚠️  chunks.pkl 不存在")

    def save_index(self):
        """保存 FAISS 索引到磁盘（覆盖模式）"""
        if self.index is None: return
        faiss.write_index(self.index, str(self.index_dir / "faiss.index"))


def build_index(chunk_size: int = DEFAULT_CHUNK_SIZE,
                overlap: int = DEFAULT_OVERLAP,
                device: str = "cuda",
                force_rebuild: bool = False):
    """
    改进后的构建函数：
    1. 断点恢复不加载 chunks 到内存。
    2. 处理完整个 parquet 文件后，一次性将该文件的 chunks 写入磁盘。
    3. 确保文件级原子性：只有文件处理成功，才会持久化元数据和进度。
    """
    
    # ===================== 1. 清理与初始化 =====================
    if force_rebuild:
        if CHECKPOINT_FILE.exists(): CHECKPOINT_FILE.unlink()
        if (INDEX_DIR / "faiss.index").exists(): (INDEX_DIR / "faiss.index").unlink()
        if (INDEX_DIR / "chunks.pkl").exists(): (INDEX_DIR / "chunks.pkl").unlink()
        print("🗑️  检测到 force_rebuild，已清除所有旧数据。")
        progress = {'last_doc_id': 0, 'completed_files': []}
    else:
        if CHECKPOINT_FILE.exists():
            with open(CHECKPOINT_FILE, 'r', encoding='utf-8') as f:
                progress = json.load(f)
            print(f"📍 检测到断点，已处理 {len(progress['completed_files'])} 个文件，当前 doc_id: {progress['last_doc_id']}")
        else:
            progress = {'last_doc_id': 0, 'completed_files': []}

    store = VectorStore()
    embedder = Embedder(device=device)

    # ===================== 2. 加载或初始化索引 =====================
    if (INDEX_DIR / "faiss.index").exists() and not force_rebuild:
        try:
            store.load(load_chunks=False) # 关键：不加载文本，节省内存
        except Exception as e:
            print(f"⚠️  加载旧索引失败 ({e})，将重新构建。")
            store.init_empty(dim=embedder.embedding_dim)
            progress = {'last_doc_id': 0, 'completed_files': []}
    else:
        store.init_empty(dim=embedder.embedding_dim)

    # ===================== 3. 文件遍历与处理 =====================
    all_parquet_files = sorted(WIKIPEDIA_DIR.glob("*.parquet"))
    pending_files = [f for f in all_parquet_files if f.name not in progress['completed_files']]
    
    if not pending_files:
        print("✅ 所有文件已处理完毕。")
        return

    print(f"🚀 开始处理，剩余文件数: {len(pending_files)}")

    outer_pbar = tqdm(pending_files, desc="Files Processed", unit="file", position=0)
    cnt = 0
    for pf in outer_pbar:
        file_name = pf.name
        outer_pbar.set_postfix_str(f"Cur: {file_name}")

        # --- A. 读取与分块 ---
        try:
            df = pd.read_parquet(pf)
        except Exception as e:
            print(f"❌ 读取文件 {file_name} 失败: {e}")
            continue

        current_file_chunks = []
        current_doc_id = progress['last_doc_id']

        # 纯 CPU 操作，生成本文件的所有 chunk 列表
        for row in df.itertuples(index=False):
            text = row.text if not pd.isna(row.text) else ""
            title = row.title if not pd.isna(row.title) else ""
            if not text or len(text.strip()) < 20: 
                current_doc_id += 1
                continue

            sub_chunks = chunk_text(text, chunk_size, overlap)
            for chunk_id, ct in enumerate(sub_chunks):
                if len(ct.strip()) >= 20:
                    current_file_chunks.append({
                        'doc_id': current_doc_id,
                        'chunk_id': chunk_id,
                        'text': ct,
                        'title': title
                    })
            current_doc_id += 1
        
        # 释放 DataFrame 内存
        del df
        gc.collect()

        if not current_file_chunks:
            # 如果该文件无有效内容，直接标记完成
            progress['completed_files'].append(file_name)
            progress['last_doc_id'] = current_doc_id
            _save_checkpoint(progress)
            continue

        # --- B. Embedding 与 索引更新 (内层循环) ---
        inner_pbar = tqdm(range(0, len(current_file_chunks), EMBEDDING_BATCH_SIZE),
                          desc=f"  > Embedding {file_name[:20]}...",
                          unit="batch", position=1, leave=False)

        for i in inner_pbar:
            batch_start = i
            batch_end = i + EMBEDDING_BATCH_SIZE
            
            # 从预先生成的列表中取切片
            batch_chunks = current_file_chunks[batch_start : batch_end]
            batch_texts = [c['text'] for c in batch_chunks]

            # 计算 Embedding
            with torch.no_grad():
                batch_emb = embedder.encode(batch_texts, normalize=True)

            # 1. 向量加入内存中的 FAISS 索引
            store.add_batch(batch_emb)
            
            # 2. 【注意】此处不再写入磁盘！
            #    current_file_chunks 仍保留在内存中，等待本文件全部处理完
            
            # 清理 GPU 临时变量
            del batch_emb, batch_texts
            # batch_chunks 只是引用切片，不需要单独 del，current_file_chunks 还要留着
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        
        # --- C. 文件处理完成后的原子操作 ---
        # 此时，该文件的所有向量已加入 index，所有文本在 current_file_chunks 中
        
        # 1. 将整个文件的元数据一次性追加写入磁盘
        cnt += 1
        if cnt > 1:
            store.append_chunks_to_disk(current_file_chunks)
        
        # 2. 保存 FAISS 索引 (覆盖式)
        store.save_index()
        
        # 3. 更新进度文件
        progress['last_doc_id'] = current_doc_id
        progress['completed_files'].append(file_name)
        _save_checkpoint(progress)
        
        # 4. 清理内存
        # 文本元数据已落盘，可以安全释放
        del current_file_chunks
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"\n🎉 全部完成！总计索引向量数: {store.index.ntotal}")
    print("💡 提示: 当前内存中未加载文本元数据。如需测试检索，请调用 store.load(load_chunks=True)")


def _save_checkpoint(progress: dict):
    with open(CHECKPOINT_FILE, 'w', encoding='utf-8') as f:
        json.dump(progress, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    # 首次运行
    build_index(force_rebuild=False)