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
`--check-parity`：本机存在 codemem_rag.py 时校验取代标记正则与全库分块逐条一致
（缺失脚本自动 SKIP，不报错）。
"""
import argparse
import importlib.util
import os
import re
import sqlite3
import sys
import tempfile
import time

CHUNK_MAX_CHARS = 100
STORE_FORMAT = 2
# 必须与 codemem_rag.py._SUPERSEDED_RE 逐字一致：只剥离开头整行取代标记，
# 不是任意位置的 "已被 #N 取代" 子串（后者会把残留 "[] ..." 算进正文，
# 2026-12-15 实测 17 个条目各多 1 chunk：5034 vs 5017）。改一侧须同步另一侧。
SUPERSEDED_RE = re.compile(r"^\[已被 #\d+ 取代\][^\n]*\n?")
DEFAULT_MODEL_DIR = os.path.join(os.path.expanduser("~"), ".codemem", "onnx", "bge-small-zh-v1.5")
DEFAULT_DB = os.environ.get("CODEMEM_DB") or os.path.join(os.path.expanduser("~"), ".codemem", "mem.sqlite")
DEFAULT_STORE = os.path.join(os.path.expanduser("~"), ".codemem", "rag", "vectors.npz")
DEFAULT_RAG_SCRIPT = os.path.join(os.path.expanduser("~"), ".config", "opencode", "scripts", "codemem_rag.py")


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


def check_parity(db_path, rag_script):
    """与作者侧 codemem_rag.py 的分块/取代标记规则逐条对齐（缺脚本 SKIP）。"""
    if not os.path.isfile(rag_script):
        print(f"SKIP parity: {rag_script} not found")
        return 0
    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(rag_script)))
        spec = importlib.util.spec_from_file_location("codemem_rag", rag_script)
        rag = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(rag)
    except Exception as exc:
        print(f"FAIL parity: cannot import {rag_script}: {exc!r}", file=sys.stderr)
        return 1
    problems = []
    if CHUNK_MAX_CHARS != getattr(rag, "CHUNK_MAX_CHARS", None):
        problems.append("CHUNK_MAX_CHARS %s != %s" % (CHUNK_MAX_CHARS, getattr(rag, "CHUNK_MAX_CHARS", None)))
    if SUPERSEDED_RE.pattern != rag._SUPERSEDED_RE.pattern:
        problems.append("SUPERSEDED_RE pattern differs: %r vs %r" % (
            SUPERSEDED_RE.pattern, rag._SUPERSEDED_RE.pattern))
    rows = read_entries(db_path)
    mismatches = []
    total_a = total_b = 0
    for mid, title, body in rows:
        a = rag._chunk_text(rag._embed_text({"title": title, "body": body}))
        b = chunk_text(embed_text(title, body))
        total_a += len(a)
        total_b += len(b)
        if a != b:
            mismatches.append((mid, len(a), len(b)))
    if mismatches:
        problems.append("chunk mismatch %d/%d entries: %s" % (
            len(mismatches), len(rows), mismatches[:5]))
    if problems:
        print("FAIL parity: " + "; ".join(problems) + " (rag=%d chunks, local=%d)" % (total_a, total_b))
        return 1
    print(f"PASS parity: {len(rows)} entries, {total_a} chunks identical")
    return 0


def main():
    ap = argparse.ArgumentParser(description="Build the recall-hook semantic vector store")
    ap.add_argument("--db", default=DEFAULT_DB, help="codemem sqlite path")
    ap.add_argument("--store", default=DEFAULT_STORE, help="output vectors.npz path")
    ap.add_argument("--model-dir", default=DEFAULT_MODEL_DIR, help="bge ONNX model dir")
    ap.add_argument("--check-parity", action="store_true",
                    help="verify chunking/superseded regex parity with codemem_rag.py, then exit")
    ap.add_argument("--rag-script", default=DEFAULT_RAG_SCRIPT, help="path to codemem_rag.py (for --check-parity)")
    args = ap.parse_args()
    if args.check_parity:
        return check_parity(args.db, args.rag_script)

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
    # 注意耦合：传非默认 --model-dir 会让路径与主库默认 bge 不一致，下次主库
    # --embed 会判 model drift 并强制全量；仅作者默认路径两侧等价。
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
