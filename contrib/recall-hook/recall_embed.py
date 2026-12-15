#!/usr/bin/env python3
"""recall_embed.py — 语义档索引生产端（contrib）。

从 codemem 库全量生成 hook 语义通道消费的向量库：
  ~/.codemem/rag/vectors.npz（format=2：embeddings float32 + order int64）

与作者本机 codemem_rag.py 的全量重嵌路径同规格：
- 条目集：deleted_at IS NULL，ORDER BY id
- 嵌入文本：title + " " + body（剥离首个取代标记）
- 分块：100 字符、句界优先（单句超长硬切）
- 编码：bge-small-zh-v1.5 ONNX（CLS 池化 + L2），查询端由 codemem_recall.py 用同一模型完成

依赖：numpy、onnxruntime、tokenizers（pip install numpy onnxruntime tokenizers）
模型：~/.codemem/onnx/bge-small-zh-v1.5/{model.onnx,tokenizer.json}
      （Release 附件 codemem-bge-model.zip 解压到该目录，或 --model-dir 指定）

全量重嵌（无 splice 增量）：数百条目约 1-2 分钟；记忆条目变化后重跑即可。
"""
import argparse
import os
import re
import sqlite3
import sys
import tempfile
import time

CHUNK_MAX_CHARS = 100
STORE_FORMAT = 2
SUPERSEDED_RE = re.compile(r"已被\s*#\d+\s*取代|\[已废弃\]|\[已取代\]|已被取代")
DEFAULT_MODEL_DIR = os.path.join(os.path.expanduser("~"), ".codemem", "onnx", "bge-small-zh-v1.5")
DEFAULT_DB = os.environ.get("CODEMEM_DB") or os.path.join(os.path.expanduser("~"), ".codemem", "mem.sqlite")
DEFAULT_STORE = os.path.join(os.path.expanduser("~"), ".codemem", "rag", "vectors.npz")


def split_sentences(text):
    parts = re.split(r"(?<=[。！？；\n])", text)
    return [p for p in parts if p and p.strip()]


def chunk_text(text, max_chars=CHUNK_MAX_CHARS):
    text = (text or "").strip()
    if not text:
        return [""]
    if len(text) <= max_chars:
        return [text]
    chunks, buf = [], ""
    for sent in split_sentences(text):
        while len(sent) > max_chars:
            if buf:
                chunks.append(buf)
                buf = ""
            chunks.append(sent[:max_chars])
            sent = sent[max_chars:]
        if not sent:
            continue
        if len(buf) + len(sent) <= max_chars:
            buf += sent
        else:
            if buf:
                chunks.append(buf)
            buf = sent
    if buf:
        chunks.append(buf)
    return chunks or [text[:max_chars]]


def embed_text(title, body):
    # 取代标记只在嵌入时剥离（与 codemem_rag._embed_text 同规则），正文保持原样。
    body = SUPERSEDED_RE.sub("", body or "", count=1)
    return f"{title} {body}"


class OnnxEncoder:
    """bge 编码器：CLS 池化 + L2，与 codemem_recall.py 查询端逐字对齐。"""

    def __init__(self, model_dir):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self._tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
        self._tok.enable_truncation(max_length=512)
        self._tok.enable_padding()
        so = ort.SessionOptions()
        so.intra_op_num_threads = 4
        so.log_severity_level = 3
        self._sess = ort.InferenceSession(
            os.path.join(model_dir, "model.onnx"), so, providers=["CPUExecutionProvider"])
        self._input_names = {i.name for i in self._sess.get_inputs()}

    def encode(self, texts):
        import numpy as np

        out = []
        for offset in range(0, len(texts), 32):
            batch = texts[offset:offset + 32]
            encs = self._tok.encode_batch(batch)
            ids = np.array([e.ids for e in encs], dtype=np.int64)
            attn = np.array([e.attention_mask for e in encs], dtype=np.int64)
            feeds = {"input_ids": ids, "attention_mask": attn}
            if "token_type_ids" in self._input_names:
                feeds["token_type_ids"] = np.zeros_like(ids)
            h = self._sess.run(None, feeds)[0][:, 0, :]
            norms = np.linalg.norm(h, axis=1, keepdims=True)
            out.append((h / np.maximum(norms, 1e-12)).astype(np.float32))
        return np.vstack(out) if out else np.zeros((0, 512), dtype=np.float32)


def read_entries(db_path):
    conn = sqlite3.connect(db_path)
    try:
        rows = conn.execute(
            "SELECT id, title, COALESCE(body_text,'') AS body FROM memory_items "
            "WHERE deleted_at IS NULL ORDER BY id"
        ).fetchall()
    finally:
        conn.close()
    return rows


def write_store(store_path, emb, order):
    import numpy as np

    parent = os.path.dirname(os.path.abspath(store_path))
    os.makedirs(parent, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".vectors.", suffix=".npz.tmp", dir=parent)
    try:
        with os.fdopen(fd, "wb") as fh:
            np.savez(fh,
                     embeddings=np.asarray(emb, dtype=np.float32),
                     order=np.asarray([int(i) for i in order], dtype=np.int64),
                     format=np.asarray(STORE_FORMAT))
            fh.flush()
            os.fsync(fh.fileno())
        for attempt in range(5):
            try:
                os.replace(tmp, store_path)
                break
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.2)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def main():
    ap = argparse.ArgumentParser(description="Build the recall-hook semantic vector store")
    ap.add_argument("--db", default=DEFAULT_DB, help="codemem sqlite path")
    ap.add_argument("--store", default=DEFAULT_STORE, help="output vectors.npz path")
    ap.add_argument("--model-dir", default=DEFAULT_MODEL_DIR, help="bge ONNX model dir")
    args = ap.parse_args()

    if not (os.path.isfile(os.path.join(args.model_dir, "model.onnx"))
            and os.path.isfile(os.path.join(args.model_dir, "tokenizer.json"))):
        print(f"model not found in {args.model_dir} (need model.onnx + tokenizer.json); "
              "see README semantic tier section", file=sys.stderr)
        return 2

    rows = read_entries(args.db)
    texts, owner = [], []
    for mid, title, body in rows:
        for seg in chunk_text(embed_text(title, body)):
            texts.append(seg)
            owner.append(str(mid))
    if not texts:
        print("empty library: nothing to embed", file=sys.stderr)
        return 2

    encoder = OnnxEncoder(args.model_dir)
    emb = encoder.encode(texts)
    write_store(args.store, emb, owner)
    # 与 codemem_rag.py 的 model.txt 约定对齐（漂移守卫按此比对模型名）。
    model_txt = os.path.join(os.path.dirname(os.path.abspath(args.store)), "model.txt")
    try:
        with open(model_txt, "w", encoding="utf-8") as fh:
            fh.write(args.model_dir)
    except OSError:
        pass
    print(f"embedded {len(rows)} entries -> {len(owner)} vectors "
          f"({len(owner) / max(len(rows), 1):.1f} chunk/entry) at {args.store}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
