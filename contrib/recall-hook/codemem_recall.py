#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""codemem recall hook v2 (UserPromptSubmit) — passive recall, quality-gated.

v1 problem (found in production 2026-10-08): it recalled three noisy legacy items
for a prompt about hook configuration. Root cause — every term counted equally, so
generic terms ("codemem", "workbuddy", "project") that appear in a large share of
the library outvoted the rare terms that actually identify the topic.

v2 changes
----------
1. IDF weighting. Terms appearing in >30% of items are dropped as noise; rarer
   terms decide the ranking. The same idea search engines use for relevance.
2. kind prior — decision/bugfix outrank feature/exploration (transient kinds).
3. recency prior — newer memories win ties.
4. Conclusion-first rendering — renders the `## 结论` section instead of the first
   220 bytes, so what gets injected is the action rather than the preamble.
5. Relative threshold — keep only items scoring >= 35% of the top hit.
6. ASCII-only JSON on stdout — immune to whatever encoding the host reads with.
   (v1 used ensure_ascii=False and the injected Chinese arrived mangled.)
7. Trace file — appends {ts, ms, hits, plen} to ~/.codemem/hook-trace.jsonl (capped),
   so "is the hook actually running?" is answerable in 10 seconds instead of by
   grepping host logs. That gap cost a full day once (codemem #303).

v3 (2026-12-14): 语义通道改为只读消费者——共享向量库收敛为
~/.codemem/rag/vectors.npz（ST 全文分块 + 条目 max-pool，与 RAG 深检共享同一库），
本文件删除全部写侧（_sync_store/锁/stamps）；新鲜度由归档流程的
--embed（splice 增量）保证。设计：docs/plans/2026-12-14-codemem-dual-store-unification.md。

Why not use the semantic RAG here: codemem_rag.py loads a sentence-transformers
model (~14s cold). A hook runs in a fresh process each turn, so that would add
~14s to every single prompt. This stays a millisecond coarse filter and tells the
AI to escalate to RAG when it needs depth.

Never blocks the user: any failure => silent continue.

Usage
-----
echo '{"prompt":"..."}' | <py312> codemem_recall.py
"""
import json
import math
import os
import re
import sqlite3
import sys
import time
from datetime import datetime

DB = os.environ.get("CODEMEM_DB") or os.path.join(
    os.path.expanduser("~"), ".codemem", "mem.sqlite"
)
TRACE = os.path.join(os.path.expanduser("~"), ".codemem", "hook-trace.jsonl")
TRACE_MAX = 400

MAX_ITEMS = 2
SECTION_CHARS = 260
MAX_CONTEXT_CHARS = 1000
MIN_TOP_SCORE = 1.6          # below this even the best hit is noise
WEAK_MIN_SCORE = 0.5         # below this, say nothing at all
WEAK_MAX_ITEMS = 3           # weak band reports id+title only, no body
RELATIVE_CUTOFF = 0.35       # keep at most items >= 35% of the top score
                             # tried 0.25 to surface more candidates: selftest dropped
                             # 13/15 -> 11/15 and no target query improved. Reverted.
DF_NOISE_RATIO = 0.30        # term in >30% of items => no discriminative power
MAX_TERMS = 8                # only the top-N most discriminative terms score
SINGLE_TITLE_MIN = 8.0       # a lone term must be rare AND in the title to count
LENGTH_NORM = 0.6            # BM25-style: fraction of length penalty applied
RETRIEVE_CHARS = 800         # match against title + opening of body, not the whole thing
SUPERSEDED_FACTOR = 0.7       # 已取代条目关键词分数乘数（结构化取代镜像，见 _superseded_id_set）
SELFTEST_FILE = os.path.join(os.path.expanduser("~"), ".codemem", "hook_regression.json")

# Task-shaped prompts that recall nothing get a nudge to search before acting.
# The hook must never block the user, so this is a reminder, not a gate.
TASK_VERBS = [
    "修复", "优化", "改进", "改造", "重构", "排查", "调试", "定位", "实现", "部署",
    "删除", "清理", "整理", "新建", "创建", "添加", "接入", "迁移", "升级", "安装",
    "建仓", "修改", "重写", "接管", "补齐", "补全",
    # 2026-12-13 补：实测 337 次无命中的任务型提问里只有 1 次命中旧表，下述是漏网的高频动词
    "设计", "论证", "评估", "分析", "审核", "审计", "检查", "梳理", "对比", "调研",
    "写入", "提交", "推送", "治理", "蒸馏", "归档", "拆分", "合并", "落地", "验证",
    "测试", "索引", "替换", "评审",
]
TASK_WORDS_EN = re.compile(
    r"\b(fix|add|implement|refactor|deploy|migrate|debug|build|create|remove|optimize"
    r"|review|design|plan|audit|analyze|evaluate|compare|investigate|commit|push|verify)\b",
    re.I,
)
_RAG_SCRIPT = os.path.expanduser("~/.config/opencode/scripts/codemem_rag.py")
# 有 RAG 深检脚本时指路过去；没有（他人机器）就指路 MCP 工具，避免死引用。
SEARCH_CMD = ('codemem_rag.py --search "<关键词>"' if os.path.exists(_RAG_SCRIPT)
              else 'codemem memory_search 工具（带 project 参数）')
NUDGE_TEXT = (
    "本次提问未命中 codemem（关键词粗筛无结果）。**动手前先检索一次**："
    "若是平台语义（Windows／编码／文件系统／hooks）、历史决策或踩过的坑，"
    f"先跑 {SEARCH_CMD}，把命中的 #ID 或「检索无结果」"
    "写进本轮回复的第一段，再开始执行。这不是可选项——跳过就说明流程没走完。"
)

KIND_PRIOR = {
    "decision": 1.25, "bugfix": 1.25, "change": 1.10,
    "refactor": 1.10, "discovery": 1.00,
    "feature": 0.70, "exploration": 0.70,
}

STOP = set(
    "的了是我在有和就不人都一个上也很到说要去你会着没有看好自己这那么什么"
    "可以我们你们他们怎么如何为什么请帮我想把这个被给还再又嗯啊吧呢吗"
    "请问一下现在这里那里如果因为所以但是然后而且或者是否确定进行以及"
)

CJK_RE = re.compile(r"[\u4e00-\u9fff]+")
WORD_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_.\-]{2,}")
CONCLUSION_RE = re.compile(r"##\s*(结论|核心结论|症状|问题|决策)[^\n]*\n(.*?)(?=\n##|\Z)", re.S)


def log(msg):
    try:
        sys.stderr.write("[codemem-recall] %s\n" % msg)
    except Exception:
        pass


def trace(hits, elapsed_ms, note="", plen=None):
    """Light audit trail. Failure here must never break recall."""
    try:
        rec = {
            "ts": datetime.now().isoformat(timespec="seconds"),
            "ms": round(elapsed_ms, 1),
            "hits": hits,
            "note": note,
        }
        # plen = 收到的 prompt 字符数。宿主链路是否把 prompt 送进来，看这一列
        # 就能回答，不再需要猜 ms 数值（2026-12-14 编码根因排查的教训）。
        if plen is not None:
            rec["plen"] = plen
        line = json.dumps(rec, ensure_ascii=False)
        lines = []
        if os.path.exists(TRACE):
            with open(TRACE, "r", encoding="utf-8") as f:
                lines = [l for l in f.read().splitlines() if l.strip()]
        lines.append(line)
        if len(lines) > TRACE_MAX:
            lines = lines[-TRACE_MAX:]
        with open(TRACE, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
    except Exception:
        pass


def extract_terms(prompt):
    terms = []
    for w in WORD_RE.findall(prompt or ""):
        lw = w.lower()
        if lw not in {"the", "and", "for", "with", "from", "this", "that", "please"}:
            terms.append(w)
    for chunk in CJK_RE.findall(prompt or ""):
        cleaned = "".join(ch for ch in chunk if ch not in STOP)
        for n in (3, 2):
            for i in range(len(cleaned) - n + 1):
                terms.append(cleaned[i:i + n])
        if len(cleaned) >= 2:
            terms.append(cleaned)
    seen, uniq = set(), []
    for t in terms:
        lt = t.lower()
        if lt not in seen:
            seen.add(lt)
            uniq.append(t)
    return uniq


def is_task_prompt(prompt):
    p = prompt or ""
    return any(v in p for v in TASK_VERBS) or bool(TASK_WORDS_EN.search(p))


# ── 结构化取代（与 codemem 本体 7a407e39 政策对齐：降权不排除）──
# 主信号 metadata_json.superseded_by 非空；兜底正文首行锚定标记。
# 不用 codemem_common 的 loose 全文正则：它会误伤正文「讨论取代机制」的条目
# （如后继 #367 正文提到旧条目被取代）；锚定首行版与 rag 的剥离正则同源。
_SUPERSEDED_IDS = None
_SUPERSEDED_MARKER_RE = re.compile(r"^\[已被 #\d+ 取代\]")


def _superseded_id_set():
    """已取代条目 id 集（进程内备忘；hook 每进程只服务一轮 prompt）。"""
    global _SUPERSEDED_IDS
    if _SUPERSEDED_IDS is not None:
        return _SUPERSEDED_IDS
    ids = set()
    try:
        con = sqlite3.connect("file:%s?mode=ro" % DB.replace("\\", "/"), uri=True)
        try:
            rows = con.execute(
                "SELECT id, body_text, metadata_json FROM memory_items "
                "WHERE deleted_at IS NULL AND active = 1").fetchall()
        finally:
            con.close()
        for rid, body, mj in rows:
            sup = False
            if mj:
                try:
                    meta = json.loads(mj)
                    sup = isinstance(meta, dict) and meta.get("superseded_by") is not None
                except Exception:
                    sup = False
            if not sup and body:
                first_line = body.split("\n", 1)[0]
                sup = bool(_SUPERSEDED_MARKER_RE.search(first_line))
            if sup:
                ids.add(rid)
    except Exception:
        ids = set()
    _SUPERSEDED_IDS = ids
    return ids


def load_items(con):
    con.row_factory = sqlite3.Row
    return con.execute(
        "SELECT id, kind, title, body_text, project, created_at "
        "FROM memory_items WHERE deleted_at IS NULL AND active = 1"
    ).fetchall()


def retrieve_text(row):
    """The searchable surface of a memory: title + the opening of the body.

    NOT the whole body. A 4000-char memory contains almost any phrase ("天气",
    "怎么样" both occur exactly once in the library — inside one long memory), so
    full-body matching turns long memories into universal matches. The template
    puts 结论 first, so the opening is where the topical signal lives.
    """
    return ((row["title"] or "") + " " + (row["body_text"] or "")[:RETRIEVE_CHARS])


def idf_weights(item_blobs, terms):
    """Drop ubiquitous terms, weight the rest by inverse document frequency."""
    n = max(len(item_blobs), 1)
    scored = []
    for t in terms:
        lt = t.lower()
        df = sum(1 for blob in item_blobs if lt in blob)
        # df == 0 means the token exists nowhere in the library, so it can never
        # match anything. Most such tokens are cross-word fragments produced by the
        # sliding n-gram window ("忆库东", "题回滚"). They carry the HIGHEST idf by
        # construction, so keeping them crowds out the words that actually carry
        # the topic — which is why three real prompts recalled nothing.
        if df == 0:
            continue
        if df / float(n) > DF_NOISE_RATIO:
            continue
        scored.append((math.log((n + 1.0) / (df + 1.0)) + 0.2, t))
    # Keep only the most discriminative terms. Chinese n-grams overlap heavily
    # ("今天", "天气", "今天天气"), so scoring all of them triple-counts the same
    # text and inflates incidental matches.
    scored.sort(key=lambda x: -x[0])
    return {t: w for w, t in scored[:MAX_TERMS]}


def recency_factor(created_at):
    if not created_at:
        return 1.0
    try:
        days = (datetime.now() - datetime.fromisoformat(
            str(created_at).replace("Z", ""))).days
    except Exception:
        return 1.0
    if days < 0:
        return 1.0
    if days <= 90:
        return 1.15
    if days <= 365:
        return 1.0
    return 0.9


def _ingest_date(created_at):
    """入库日期（本地时区 YYYY-MM-DD）；解析失败返回 None。

    注意 created_at 是入库时间而非事件时间（批量导入时两者可差数月），
    渲染时必须标 ingested= 而非 date=，避免模型当事件时间误用。
    """
    if not created_at:
        return None
    try:
        dt = datetime.fromisoformat(str(created_at).replace("Z", "+00:00"))
    except Exception:
        return None
    if dt.tzinfo is not None:
        dt = dt.astimezone()
    return dt.date().isoformat()


def _row_ingested(row):
    try:
        return _ingest_date(row["created_at"])
    except Exception:
        return None


def score_items(rows, terms, weights):
    if not terms or not weights:
        return []
    # Length stats first: a 4000-char memory contains almost every common word, so
    # without normalisation it matches any query (memories like #301 hijacked recall
    # for unrelated prompts). This is the length-compensation half of BM25.
    doc_lens = [len(retrieve_text(r)) for r in rows]
    avg_len = (sum(doc_lens) / float(len(doc_lens))) if doc_lens else 1.0

    scored = []
    for r, dl in zip(rows, doc_lens):
        title = (r["title"] or "").lower()
        blob = retrieve_text(r).lower()
        raw = 0.0
        hits, best, best_in_title = set(), 0.0, False
        for t, w in weights.items():
            lt = t.lower()
            if lt not in blob:
                continue
            hits.add(t)
            c = (3.0 if lt in title else 1.0) * w
            raw += c
            if c > best:
                best, best_in_title = c, lt in title
        # A single incidental term match is coincidence, not relevance. Require at
        # least two distinct discriminative terms to co-occur, or one genuinely rare
        # term that hits the title (the title carries the topic; an incidental word
        # somewhere in a 4000-char body does not).
        if len(hits) < 2 and not (best_in_title and best >= SINGLE_TITLE_MIN):
            continue
        norm = 1.0 - LENGTH_NORM + LENGTH_NORM * (dl / avg_len)
        raw = raw / norm if norm > 0 else raw
        raw *= KIND_PRIOR.get(r["kind"] or "", 1.0)
        raw *= recency_factor(r["created_at"])
        # 结构化取代降权（镜像本体政策：降权不排除；乘性对齐本评分尺度与
        # recency_factor 先例）。0.7 的校准与守卫见 hook_regression.json。
        if r["id"] in _superseded_id_set():
            raw *= SUPERSEDED_FACTOR
        scored.append((raw, r))

    if not scored:
        return []
    scored.sort(key=lambda x: -x[0])
    top = scored[0][0]
    if top < WEAK_MIN_SCORE:
        return []
    cutoff = max(MIN_TOP_SCORE * 0.6, top * RELATIVE_CUTOFF)
    return [(s, r) for s, r in scored if s >= cutoff][:MAX_ITEMS]


def best_section(body):
    """Prefer the 结论 section — that is where the actionable part lives."""
    if not body:
        return None
    m = CONCLUSION_RE.search(body)
    text = m.group(2).strip() if m else body.strip()
    text = re.sub(r"[ \t]+", " ", text)
    if len(text) > SECTION_CHARS:
        text = text[:SECTION_CHARS] + "…"
    return text


def render(scored):
    out, total = [], 0
    for score, r in scored:
        section = best_section(r["body_text"]) or ""
        # best_section 可能丢弃正文首行标记（实测 14/74 条），标题后缀是强档
        # 里对模型可靠的取代信号；弱档标题行同理。
        sup_suffix = " (superseded)" if r["id"] in _superseded_id_set() else ""
        block = "#%s [%s] %s%s\n%s" % (r["id"], r["kind"], r["title"], sup_suffix, section)
        if r["project"]:
            block += "\nproject=%s" % r["project"]
        ingested = _row_ingested(r)
        if ingested:
            block += "\ningested=%s" % ingested
        total += len(block)
        if total > MAX_CONTEXT_CHARS:
            break
        out.append(block)
    return out


def recall(prompt):
    con = sqlite3.connect("file:%s?mode=ro" % DB.replace("\\", "/"), uri=True)
    try:
        rows = load_items(con)
        blobs = [retrieve_text(r).lower() for r in rows]
        terms = extract_terms(prompt)
        weights = idf_weights(blobs, terms)
        return score_items(rows, terms, weights)
    finally:
        con.close()


def selftest():
    """Run the labelled set in ~/.codemem/hook_regression.json.

    Same principle as codemem_rag.py --regression (codemem #298): recall quality
    must be a reproducible number you can recompute after every tuning change,
    not a feeling you get from one prompt.
    """
    if not os.path.exists(SELFTEST_FILE):
        print("MISSING %s" % SELFTEST_FILE)
        return 2
    with open(SELFTEST_FILE, encoding="utf-8") as f:
        loaded = json.load(f)
    cases = loaded["cases"] if isinstance(loaded, dict) else loaded

    ok, kfp = 0, 0
    for c in cases:
        got = [r["id"] for _, r in recall(c["prompt"])]
        expect = c.get("expect") or []
        if not expect:
            passed, detail = (not got), "expect silence"
        else:
            passed, detail = any(i in expect for i in got), "expect any of %s" % expect
        # Optional rank guard (default off): the named ids must not be top-1.
        # expect is any-of and cannot express "superseded must yield" — see the
        # not_first cases in hook_regression.json.
        if c.get("not_first") and got and got[0] in c["not_first"]:
            passed, detail = False, "not_first violated by #%s" % got[0]
        # Reviewed verdicts live in the file, not in someone's memory — same idea
        # as dedup_reviewed.json. Reported honestly, but not counted as a failure.
        if not passed and c.get("known_false_positive"):
            detail = "known false positive"
            passed = None
            kfp += 1
        if passed:
            ok += 1
        print("%s %-40s got=%-12s %s" % (
            "OK  " if passed else ("kFP " if passed is None else "FAIL"),
            (c["prompt"] or "")[:38], ",".join(map(str, got)) or "-", detail))
    nudge_cases = loaded.get("nudge_cases", []) if isinstance(loaded, dict) else []
    n_ok, n_kfp = 0, 0
    for c in nudge_cases:
        got_hits = [r["id"] for _, r in recall(c["prompt"])]
        want = bool(c.get("expect_nudge"))
        # Nudge fires only for task-shaped prompts with no confident match —
        # same condition as main()'s no-match branch.
        fires = is_task_prompt(c["prompt"]) and not got_hits
        passed = fires == want
        detail = ""
        if not passed and c.get("known_false_positive"):
            passed = None
            n_kfp += 1
            detail = "  known false positive"
        if passed:
            n_ok += 1
        print("%s %-40s nudge=%-5s expect=%-5s hits=%s%s" % (
            "OK  " if passed else ("kFP " if passed is None else "FAIL"),
            (c["prompt"] or "")[:38], fires, want, ",".join(map(str, got_hits)) or "-", detail))
    # A1 守卫：render 必须带合法 ingested= 日期（入库时间标签，见 _ingest_date）。
    probe_blocks = render(recall("hooks 配置写在哪个 settings.json 才会被加载"))
    render_ok = any("ingested=20" in b for b in probe_blocks)
    print("%s render ingested date %s" % (
        "OK  " if render_ok else "FAIL", "present" if render_ok else "MISSING"))
    blocking = sum(1 for c in cases if not c.get("expect") and not c.get("known_false_positive"))
    print("\nrecall %d/%d, nudge %d/%d  (hard cases: %d, reviewed false positives not counted)" % (
        ok, len(cases), n_ok, len(nudge_cases), blocking))
    # kFP 是已复核的结论性判定，不是未解决失败；退出码必须把它们算作已解决，
    # 否则 selftest 永远 exit 1，无法当门禁用（改动前正是如此）。
    return 0 if (ok + kfp == len(cases) and n_ok + n_kfp == len(nudge_cases) and render_ok) else 1


# ── 语义兜底通道（v3，2026-12-14）：只读消费者 ──────────────────────
# 单库设计（docs/plans/2026-12-14-codemem-dual-store-unification.md）：向量库收敛为
# ~/.codemem/rag/vectors.npz（ST 编码的全文分块 + 条目 max-pool，与 RAG 深检共享），
# hook 只读——写侧收敛到 codemem_rag.py --embed（splice 增量，ST 编码）。
# 查询编码用本 hook 自带的 float ONNX（model.onnx，与 ST 同权重）：实测 12 条真实
# 查询与 RAG 深检 top1 一致 12/12（int8 仅 10/12）；阈值 0.54/0.60 经 float 分带实测
# （HIT min 0.573 / 跨域 NEG max 0.510，回归 11/11）。

SEM_MIN_ABS = 0.54     # float ONNX 查询实测分带：HIT min 0.573、跨域 NEG max 0.510（0.54 两侧各 ~0.03）
SEM_REL = 0.60         # 相对截断：保留 >= 0.6×top 的候选
QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："
SEM_TOP = 5
SEM_MAX_ITEMS = 2
SEM_MIN_PROMPT_CHARS = 8   # 过短提示无语义上下文：review(6) 实测 0.595/0.575 误召回 #17/#447
SEM_SUPERSEDED_PENALTY = 0.08  # 已取代条目语义分加性惩罚（filter-first 后重排；校准见 semantic_regression.json not_first case）
SEM_LAST_STALE = 0     # 最近一次语义调用时 store 落后 DB 的条数（trace 用）

ONNX_DIR = os.path.join(os.path.expanduser("~"), ".codemem", "onnx", "bge-small-zh-v1.5")
# 查询编码用 float ONNX（与 ST 同权重）：与 RAG 查询编码的差距缩到量化级以下，
# 实测 12 条真实查询两通道 top1 一致率 12/12（int8 为 10/12）。
ONNX_PATH = os.path.join(ONNX_DIR, "model.onnx")
TOKENIZER_PATH = os.path.join(ONNX_DIR, "tokenizer.json")
TOKENIZER_MAX_LEN = 256
STORE_PATH = os.path.join(os.path.expanduser("~"), ".codemem", "rag", "vectors.npz")
STORE_FORMAT = 2


def _load_store():
    """读共享向量库 vectors.npz。返回 (emb float32, order [str])；缺失/损坏 (None, [])。

    npz 契约：format=2、order int64（读者边界转 str，sqlite 绑定不接受 np.int64）。
    谓词纪律：调用方的 DB 侧集合必须与写侧同谓词（deleted_at IS NULL），
    否则 stale:N 永久非零（审核 #4）。
    """
    import numpy as np

    if not os.path.isfile(STORE_PATH):
        return None, []
    try:
        with np.load(STORE_PATH) as z:
            if int(z["format"]) != STORE_FORMAT:
                _log_error("store format=%s != %d — 拒绝读取（需 --embed --force）"
                           % (int(z["format"]), STORE_FORMAT))
                return None, []
            emb = z["embeddings"].astype(np.float32)
            order = [str(int(x)) for x in z["order"]]
    except Exception as exc:
        _log_error("store load failed: %r" % (exc,))
        return None, []
    if emb.shape[0] != len(order):
        _log_error("store shape mismatch: rows=%d order=%d（需 --embed --force）"
                   % (emb.shape[0], len(order)))
        return None, []
    return emb, order


def _log_error(msg):
    """hook 失败落文件：stderr 会被宿主吞掉，不算可观测（通律 3）。有界追加。"""
    try:
        p = os.path.join(os.path.expanduser("~"), ".codemem", "hook-errors.log")
        lines = []
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                lines = f.read().splitlines()[-200:]
        lines.append("%s %s" % (datetime.now().isoformat(timespec="seconds"), msg))
        with open(p, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
    except Exception:
        pass


def semantic_recall(prompt):
    """词法未命中时的语义兜底：读共享分块库（ST 编码）+ float ONNX 查询编码。

    只读消费者（v3），失败静默返回 None（keyword 通道照常）。
    分数语义（float ONNX 查询 + ST 行，实测）：HIT min 0.573 / 跨域 NEG max 0.510，
    阈值 0.54 两侧各 ~0.03；12 条真实查询与 RAG 深检 top1 一致率 12/12。
    """
    global SEM_LAST_STALE
    SEM_LAST_STALE = 0
    if os.environ.get("CODEMEM_SEMANTIC", "1") == "0":
        return None
    # 短提示没有足够语义上下文：与其注入无关正文（review 实测 #17/#447），不如
    # 交回主流程走 no-match/nudge。关键词通道不设门槛，精确词仍可命中。
    if len((prompt or "").strip()) < SEM_MIN_PROMPT_CHARS:
        return None
    try:
        import numpy as np
        import onnxruntime as ort
        from tokenizers import Tokenizer

        emb, order = _load_store()
        if emb is None or emb.shape[0] == 0:
            return None

        tok = Tokenizer.from_file(TOKENIZER_PATH)
        tok.enable_truncation(max_length=TOKENIZER_MAX_LEN)
        tok.enable_padding()
        so = ort.SessionOptions()
        so.intra_op_num_threads = 4
        so.log_severity_level = 3
        sess = ort.InferenceSession(ONNX_PATH, so, providers=["CPUExecutionProvider"])
        names = {i.name for i in sess.get_inputs()}

        # 官方建议：短查询检索长文档时给 query 加指令，passages 不加（v1.5 可省但略有损失）
        enc = tok.encode_batch([QUERY_INSTRUCTION + prompt])[0]
        sid = np.array([enc.ids], dtype=np.int64)
        sm = np.array([enc.attention_mask], dtype=np.int64)
        feeds = {"input_ids": sid, "attention_mask": sm}
        if "token_type_ids" in names:
            feeds["token_type_ids"] = np.zeros_like(sid)
        h = sess.run(None, feeds)[0]
        q = h[0, 0, :]  # bge 官方用 CLS 池化（见 1_Pooling/config.json），非 mean
        q = q / max(float(np.linalg.norm(q)), 1e-9)

        scores = emb @ q.astype(np.float32)
        pooled = {}
        for r, eid in enumerate(order):
            s = float(scores[r])
            if eid not in pooled or s > pooled[eid]:
                pooled[eid] = s
        # 条目级 max-pool：同一条目的多个段取最高分，
        # 长条目尾部的「验证方式 / 坑点 / 何时会用」也能被语义命中
        ranked = sorted(pooled.items(), key=lambda x: -x[1])
        top = ranked[0][1] if ranked else 0.0
        if top < SEM_MIN_ABS:
            return None
        # 取代降权为加性且在原始分过滤之后（filter-first）重排：乘性会把下限
        # 命中（实测 0.573）压穿 SEM_MIN_ABS 变成事实排除；filter-first 保证
        # 「无竞争时仍注入」。0.08 校准于 not_first 守卫 case 的实测分差。
        _sup = _superseded_id_set()
        _pool = [eid for eid, s in ranked[:SEM_TOP]
                 if s >= max(SEM_MIN_ABS, top * SEM_REL)]
        if not _pool:
            return None
        keep = sorted(
            _pool,
            key=lambda e: -(pooled[e] - (SEM_SUPERSEDED_PENALTY if int(e) in _sup else 0.0)),
        )[:SEM_MAX_ITEMS]
        pooled = {e: pooled[e] - (SEM_SUPERSEDED_PENALTY if int(e) in _sup else 0.0)
                  for e in keep}

        con = sqlite3.connect("file:%s?mode=ro" % DB.replace("\\", "/"), uri=True)
        con.row_factory = sqlite3.Row
        chosen = [int(eid) for eid in keep]
        marks = ",".join("?" * len(chosen))
        rows = con.execute(
            "SELECT id, kind, title, body_text, project, created_at FROM memory_items "
            "WHERE id IN (%s)" % marks, chosen).fetchall()
        # stale:N：写侧同谓词（deleted_at IS NULL）的 DB 条目集 vs store 覆盖集
        db_ids = {str(r["id"]) for r in con.execute(
            "SELECT id FROM memory_items WHERE deleted_at IS NULL")}
        con.close()
        SEM_LAST_STALE = len(db_ids - set(order))

        by_id = {int(r["id"]): r for r in rows}
        return [(pooled[eid], by_id[int(eid)]) for eid in keep if int(eid) in by_id]
    except Exception as exc:  # 语义通道是增强，任何失败都不许影响主流程
        log("semantic failed: %r" % (exc,))
        _log_error("semantic failed: %r" % (exc,))
        return None


SEM_CASES_FILE = os.path.join(os.path.expanduser("~"), ".codemem", "semantic_regression.json")


def selftest_semantic():
    """语义通道回归：expect_hit 违背即失败。阈值调参后必跑。"""
    if not os.path.exists(SEM_CASES_FILE):
        print("MISSING %s" % SEM_CASES_FILE)
        return 2
    cases = json.load(open(SEM_CASES_FILE, encoding="utf-8"))["cases"]
    ok = 0
    for c in cases:
        got = semantic_recall(c["prompt"]) or []
        hit = bool(got)
        passed = hit == bool(c.get("expect_hit"))
        # Optional rank guard (default off): superseded ids must not be top-1,
        # but expect_hit must stay true — demotion must never become exclusion.
        if c.get("not_first") and got and got[0][1]["id"] in c["not_first"]:
            passed = False
        ok += 1 if passed else 0
        print("%-4s %-30s hit=%-5s ids=%s"
              % ("OK" if passed else "FAIL", c["prompt"][:28], hit,
                 [r["id"] for _, r in got]))
    print("semantic %d/%d" % (ok, len(cases)))
    return 0 if ok == len(cases) else 1


def main():
    if "--selftest-semantic" in sys.argv[1:]:
        sys.exit(selftest_semantic())
    if "--selftest" in sys.argv[1:]:
        sys.exit(selftest())
    started = time.time()
    data = {}
    try:
        buf = sys.stdin.buffer.read()
        # 宿主（Node/Electron）按 UTF-8 写 stdin。中文 Windows 上 Python 对管道
        # 默认按 cp936 解码，daemon 拉起 hook 的环境里没有 PYTHONUTF8／
        # PYTHONIOENCODING —— 每条中文 prompt 到手都是乱码：任务动词匹配不上、
        # 关键词全是 df=0 的乱码碎片、语义查询是乱码向量，三条通道同时静默失效
        # （2026-12-14 根因：trace 80+ 条普通 no-match、0 条 -task、语义命中归零）。
        # 显式按字节读入再解码；utf-8-sig 同时兼容带 BOM 的写法。
        text = ""
        if buf:
            try:
                text = buf.decode("utf-8-sig")
            except UnicodeDecodeError:
                text = buf.decode("cp936", errors="replace")
        data = json.loads(text) if text.strip() else {}
    except Exception:
        data = {}
    prompt = data.get("prompt") or data.get("user_prompt") or data.get("message") or ""
    plen = len(prompt or "")

    # --host=<workbuddy|codex|plain>：workbuddy=双形状（默认，现有注册不变）；
    # codex/claude 系=只发 hookSpecificOutput；plain=顶层 additionalContext 字符串（插件/新宿主）。
    host = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--host=")), "workbuddy")

    def emit(obj):
        hso = obj.get("hookSpecificOutput") or {}
        ctx = hso.get("additionalContext")
        if host == "plain":
            sys.stdout.write(json.dumps({"additionalContext": ctx}, ensure_ascii=True))
            return
        if host == "workbuddy" and ctx and "additionalContext" not in obj:
            obj["additionalContext"] = [ctx]
        # ASCII-only on stdout: immune to host-side encoding assumptions.
        sys.stdout.write(json.dumps(obj, ensure_ascii=True))

    try:
        scored = recall(prompt)
        hit_ids = [r["id"] for _, r in scored]
        elapsed = (time.time() - started) * 1000.0

        if not hit_ids:
            sem = semantic_recall(prompt)
            if sem:
                blocks = render(sem)
                if blocks:
                    trace([r["id"] for _, r in sem], (time.time() - started) * 1000.0,
                      "semantic" + (" stale:%d" % SEM_LAST_STALE if SEM_LAST_STALE else ""),
                      plen)
                    log("semantic hit %s" % [r["id"] for _, r in sem])
                    emit({
                        "continue": True,
                        "suppressOutput": True,
                        "hookSpecificOutput": {
                            "hookEventName": "UserPromptSubmit",
                            "additionalContext": (
                                "codemem 语义召回（bge-small-zh 向量，非词法匹配）。"
                                "以下条目与本次请求语义相近：若结论适用，按其行动并注明依据 #ID；"
                                "不适用则忽略，不要为了用而用。\n\n"
                                + "\n\n---\n\n".join(blocks)
                            ),
                        },
                    })
                    return
            trace([], elapsed, "no-match" + ("-task" if is_task_prompt(prompt) else ""), plen)
            log("no confident match")
            ctx = NUDGE_TEXT if is_task_prompt(prompt) else None
            if ctx:
                emit({
                    "continue": True,
                    "suppressOutput": True,
                    "hookSpecificOutput": {
                        "hookEventName": "UserPromptSubmit",
                        "additionalContext": ctx,
                    },
                })
                return
            emit({"continue": True, "suppressOutput": True})
            return

        top_score = scored[0][0] if scored else 0.0

        if top_score < MIN_TOP_SCORE:
            # Weak band. Something scored, but not enough to hand over body text.
            # Report titles only and let the AI decide — this is the case where the
            # user paraphrased instead of using the library's own wording.
            _sup_ids = _superseded_id_set()
            weak = []
            for _, r in scored[:WEAK_MAX_ITEMS]:
                line = "#%s [%s] %s%s" % (
                    r["id"], r["kind"], r["title"],
                    " (superseded)" if r["id"] in _sup_ids else "")
                _d = _row_ingested(r)
                if _d:
                    line += " ingested=%s" % _d
                weak.append(line)
            trace(hit_ids, elapsed, "weak", plen)
            ctx = (
                "codemem 关键词粗筛未达高置信门槛。以下仅为弱信号候选（只有标题，未校验内容）：\n"
                + "\n".join(weak)
                + f"\n\n若某个标题看起来正是你要找的，用 {SEARCH_CMD} 深查确认；"
                "否则忽略。标题相似不等于结论适用。"
            )
        else:
            blocks = render(scored)
            trace(hit_ids, elapsed, "", plen)
            if not blocks:
                emit({"continue": True, "suppressOutput": True})
                return
            ctx = (
                "codemem 自动召回（IDF 加权粗筛，非语义判定）。"
                "以下条目可能与本次请求相关：若某条的结论适用于当前任务，直接按其建议行动，"
                "并在结果里说明依据了 #ID；不适用则忽略，不要为了用而用。"
                f"需要深入检索时再用 {SEARCH_CMD}。\n\n"
                + "\n\n---\n\n".join(blocks)
            )
        emit({
            "continue": True,
            "suppressOutput": True,
            "hookSpecificOutput": {
                "hookEventName": "UserPromptSubmit",
                "additionalContext": ctx,
            },
        })
    except Exception as exc:
        log("recall failed: %r" % (exc,))
        try:
            trace([], (time.time() - started) * 1000.0, "error:%s" % type(exc).__name__, plen)
        except Exception:
            pass
        try:
            emit({"continue": True, "suppressOutput": True})
        except Exception:
            pass


if __name__ == "__main__":
    main()
