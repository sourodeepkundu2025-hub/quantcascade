#!/usr/bin/env python3
"""Reproducible ONNX cross-encoder teacher scorer & 1-thread latency benchmarker for quantcascade.

Supports two sub-modes:
  1. `bench-1t`: Measures apples-to-apples single-threaded (`intra_op=1, inter_op=1`)
     per-query `p50`, `p95`, `p99`, and `mean` latency (ms) of `Xenova/ms-marco-MiniLM-L-6-v2`
     (`onnx/model_quantized.onnx`) over 100-candidate test pools on BEIR `scifact` and `nfcorpus`,
     writing `results/onnx_teacher_1t_latency.json`.
  2. `score`: Builds BM25 + BGE-small RRF(k=60) top-100 pools and scores all train/test pairs
     with `Xenova/ms-marco-MiniLM-L-6-v2` ONNX to emit `minilm_ce_<dataset>_top100.jsonl`.

Zero external tokenizer dependencies beyond Python stdlib, numpy, and onnxruntime.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import re
import time
import unicodedata
from collections import Counter
from typing import Any, Iterable

import numpy as np
import onnxruntime as ort

TOKEN_RE = re.compile(r"[a-z0-9]+")
SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def tokenize_bm25(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def _is_whitespace(ch: str) -> bool:
    return ch in (" ", "\t", "\n", "\r") or unicodedata.category(ch) == "Zs"


def _is_control(ch: str) -> bool:
    if ch in ("\t", "\n", "\r"):
        return False
    return unicodedata.category(ch).startswith("C")


def _is_punctuation(ch: str) -> bool:
    cp = ord(ch)
    if (33 <= cp <= 47) or (58 <= cp <= 64) or (91 <= cp <= 96) or (123 <= cp <= 126):
        return True
    return unicodedata.category(ch).startswith("P")


class BertWordPieceTokenizer:
    """Exact HuggingFace uncased BertTokenizer using vocab.txt (zero third-party deps)."""

    def __init__(self, vocab_path: pathlib.Path, do_lower_case: bool = True) -> None:
        self.vocab: dict[str, int] = {}
        with vocab_path.open("r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                self.vocab[line.rstrip("\r\n")] = idx
        self.do_lower_case = do_lower_case
        self.pad_id = self.vocab["[PAD]"]
        self.unk_id = self.vocab["[UNK]"]
        self.cls_id = self.vocab["[CLS]"]
        self.sep_id = self.vocab["[SEP]"]
        self.max_input_chars_per_word = 100

    def _clean_text(self, text: str) -> str:
        out: list[str] = []
        for ch in text:
            cp = ord(ch)
            if cp == 0 or cp == 0xFFFD or _is_control(ch):
                continue
            out.append(" " if _is_whitespace(ch) else ch)
        return "".join(out)

    @staticmethod
    def _strip_accents(token: str) -> str:
        nfd = unicodedata.normalize("NFD", token)
        return "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")

    @staticmethod
    def _split_on_punc(token: str) -> list[str]:
        out: list[str] = []
        buf: list[str] = []
        for ch in token:
            if _is_punctuation(ch):
                if buf:
                    out.append("".join(buf))
                    buf = []
                out.append(ch)
            else:
                buf.append(ch)
        if buf:
            out.append("".join(buf))
        return out

    def _wordpiece(self, token: str) -> list[int]:
        if len(token) > self.max_input_chars_per_word:
            return [self.unk_id]
        sub_ids: list[int] = []
        start = 0
        n = len(token)
        while start < n:
            end = n
            cur_id: int | None = None
            while start < end:
                substr = token[start:end]
                if start > 0:
                    substr = "##" + substr
                tid = self.vocab.get(substr)
                if tid is not None:
                    cur_id = tid
                    break
                end -= 1
            if cur_id is None:
                return [self.unk_id]
            sub_ids.append(cur_id)
            start = end
        return sub_ids

    def encode_tokens(self, text: str) -> list[int]:
        cleaned = self._clean_text(text)
        ids: list[int] = []
        for word in cleaned.split():
            if self.do_lower_case:
                word = self._strip_accents(word.lower())
            for piece in self._split_on_punc(word):
                if piece:
                    ids.extend(self._wordpiece(piece))
        return ids

    def encode_pair(
        self, text_a: str, text_b: str, max_length: int = 160
    ) -> tuple[list[int], list[int], list[int]]:
        toks_a = self.encode_tokens(text_a)
        toks_b = self.encode_tokens(text_b)
        budget = max_length - 3
        while len(toks_a) + len(toks_b) > budget:
            if len(toks_a) > len(toks_b):
                toks_a.pop()
            else:
                toks_b.pop()
        input_ids = [self.cls_id] + toks_a + [self.sep_id] + toks_b + [self.sep_id]
        attention_mask = [1] * len(input_ids)
        token_type_ids = [0] * (len(toks_a) + 2) + [1] * (len(toks_b) + 1)
        return input_ids, attention_mask, token_type_ids


def pad_batch_3(
    encoded: Iterable[tuple[list[int], list[int], list[int]]], pad_id: int
) -> tuple[list[list[int]], list[list[int]], list[list[int]]]:
    items = list(encoded)
    max_len = max((len(x[0]) for x in items), default=1)
    ids, masks, ttypes = [], [], []
    for a, b, c in items:
        pad = max_len - len(a)
        ids.append(a + [pad_id] * pad)
        masks.append(b + [0] * pad)
        ttypes.append(c + [0] * pad)
    return ids, masks, ttypes


def select_focused_passage(
    query_toks: set[str], title: str, sents: list[str], full: str, max_words: int = 125
) -> str:
    if len(full.split()) <= max_words or len(sents) <= 2:
        return full
    scored: list[tuple[float, int]] = []
    for idx, sent in enumerate(sents):
        ov = len(query_toks & set(tokenize_bm25(sent)))
        scored.append((ov + (0.15 if idx == 0 else 0.0), idx))
    scored.sort(key=lambda x: (-x[0], x[1]))

    chosen: list[int] = []
    words = len(title.split()) if title else 0
    for _, idx in scored:
        sw = len(sents[idx].split())
        if chosen and words + sw > max_words:
            continue
        chosen.append(idx)
        words += sw
        if words >= max_words:
            break
    chosen.sort()
    body_sel = " ".join(sents[i] for i in chosen)
    return f"{title} {body_sel}".strip() if title else body_sel


def load_beir_corpus(path: pathlib.Path) -> tuple[list[str], list[str], dict[str, tuple[str, list[str], str]]]:
    ids: list[str] = []
    texts: list[str] = []
    doc_info: dict[str, tuple[str, list[str], str]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            obj = json.loads(s)
            did = str(obj["_id"])
            title = (obj.get("title") or "").strip()
            body = (obj.get("text") or "").strip()
            full = f"{title} {body}".strip() if title else body
            sents = [seg.strip() for seg in SENT_SPLIT_RE.split(body) if seg.strip()] if body else []
            ids.append(did)
            texts.append(full)
            doc_info[did] = (title, sents, full)
    return ids, texts, doc_info


def load_beir_queries(path: pathlib.Path) -> dict[str, str]:
    qmap: dict[str, str] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            obj = json.loads(s)
            qmap[str(obj["_id"])] = (obj.get("text") or "").strip()
    return qmap


def load_qrels(path: pathlib.Path) -> dict[str, dict[str, float]]:
    qrels: dict[str, dict[str, float]] = {}
    with path.open("r", encoding="utf-8") as f:
        _header = f.readline()
        for line in f:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < 3:
                continue
            qid, did, sc = parts[0], parts[1], float(parts[2])
            if sc > 0:
                qrels.setdefault(qid, {})[did] = sc
    return qrels


class FastBM25:
    def __init__(self, doc_ids: list[str], doc_texts: list[str], k1: float = 1.2, b: float = 0.75) -> None:
        self.doc_ids = doc_ids
        self.n_docs = len(doc_ids)
        self.k1 = k1
        self.b = b
        self.doc_lens = np.zeros(self.n_docs, dtype=np.float32)
        self.postings: dict[str, list[tuple[int, int]]] = {}
        for idx, text in enumerate(doc_texts):
            toks = tokenize_bm25(text)
            self.doc_lens[idx] = len(toks)
            for term, cnt in Counter(toks).items():
                self.postings.setdefault(term, []).append((idx, cnt))
        self.avgdl = float(np.mean(self.doc_lens)) if self.n_docs > 0 else 1.0
        self.idf = {
            term: math.log(1.0 + (self.n_docs - len(pl) + 0.5) / (len(pl) + 0.5))
            for term, pl in self.postings.items()
        }

    def top_k_indices(self, query: str, k: int = 150) -> list[tuple[int, float]]:
        scores: dict[int, float] = {}
        for term in set(tokenize_bm25(query)):
            plist = self.postings.get(term)
            if not plist:
                continue
            idf = self.idf[term]
            for doc_idx, tf in plist:
                denom = tf + self.k1 * (1.0 - self.b + self.b * float(self.doc_lens[doc_idx]) / self.avgdl)
                scores[doc_idx] = scores.get(doc_idx, 0.0) + idf * (tf * (self.k1 + 1.0)) / denom
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
        return [(idx, float(sc)) for idx, sc in ranked]


def percentile_sorted(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = max(0.0, min(1.0, p)) * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def bench_single_thread_dataset(
    name: str,
    beir_dir: pathlib.Path,
    teacher_jsonl: pathlib.Path,
    sess: ort.InferenceSession,
    tok: BertWordPieceTokenizer,
    num_queries: int = 30,
    warmup_queries: int = 2,
    max_length: int = 160,
    batch_size: int = 32,
) -> dict[str, Any]:
    _, _, doc_info = load_beir_corpus(beir_dir / "corpus.jsonl")
    qmap = load_beir_queries(beir_dir / "queries.jsonl")

    test_rows: list[dict[str, Any]] = []
    with teacher_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            row = json.loads(s)
            if row.get("split") == "test" and row.get("query_id") in qmap:
                test_rows.append(row)

    # Deterministic strided sample spanning the entire official test split
    stride = max(1, len(test_rows) // max(1, num_queries))
    sample = test_rows[::stride][:num_queries]
    warmup_rows = test_rows[:warmup_queries]

    def run_one_query(row: dict[str, Any]) -> float:
        qtext = qmap[row["query_id"]]
        qtoks = set(tokenize_bm25(qtext))
        cands = row["candidates"]
        t0 = time.perf_counter()
        encoded = []
        for c in cands:
            title, sents, full = doc_info[c["doc_id"]]
            passage = select_focused_passage(qtoks, title, sents, full, max_words=125)
            encoded.append(tok.encode_pair(qtext, passage, max_length=max_length))
        encoded.sort(key=lambda item: len(item[0]))
        for start in range(0, len(encoded), batch_size):
            batch = encoded[start : start + batch_size]
            ids, mask, ttype = pad_batch_3(batch, pad_id=tok.pad_id)
            feeds = {
                "input_ids": np.asarray(ids, dtype=np.int64),
                "attention_mask": np.asarray(mask, dtype=np.int64),
                "token_type_ids": np.asarray(ttype, dtype=np.int64),
            }
            sess.run(["logits"], feeds)
        return (time.perf_counter() - t0) * 1000.0

    for wrow in warmup_rows:
        run_one_query(wrow)

    lat_ms: list[float] = []
    for idx, row in enumerate(sample, start=1):
        ms = run_one_query(row)
        lat_ms.append(ms)
        if idx % 10 == 0 or idx == len(sample):
            print(f"  [1t-bench {name}] {idx}/{len(sample)} queries done (last={ms:.1f}ms)", flush=True)

    lat_sorted = sorted(lat_ms)
    mean_ms = sum(lat_sorted) / max(1, len(lat_sorted))
    p50 = percentile_sorted(lat_sorted, 0.50)
    p95 = percentile_sorted(lat_sorted, 0.95)
    p99 = percentile_sorted(lat_sorted, 0.99)
    q1 = percentile_sorted(lat_sorted, 0.25)
    q3 = percentile_sorted(lat_sorted, 0.75)
    return {
        "dataset": f"beir/{name}",
        "threads": 1,
        "warmup_queries": warmup_queries,
        "num_queries": len(sample),
        "candidates_per_query": len(sample[0]["candidates"]) if sample else 0,
        "max_length": max_length,
        "batch_size": batch_size,
        "p50_ms": round(p50, 3),
        "p50_iqr_ms": round(q3 - q1, 3),
        "p95_ms": round(p95, 3),
        "p99_ms": round(p99, 3),
        "mean_ms": round(mean_ms, 3),
        "qps": round(1000.0 / max(mean_ms, 1e-6), 4),
    }


def score_full_dataset(
    name: str,
    beir_dir: pathlib.Path,
    bge_dir: pathlib.Path,
    out_jsonl: pathlib.Path,
    sess: ort.InferenceSession,
    tok: BertWordPieceTokenizer,
    n_train: int = 240,
    top_k_pool: int = 100,
    max_length: int = 160,
    batch_size: int = 32,
) -> None:
    doc_ids, doc_texts, doc_info = load_beir_corpus(beir_dir / "corpus.jsonl")
    qmap = load_beir_queries(beir_dir / "queries.jsonl")
    qrels_train = load_qrels(beir_dir / "qrels" / "train.tsv")
    qrels_test = load_qrels(beir_dir / "qrels" / "test.tsv")

    bge_meta = json.loads((bge_dir / f"bge_small_{name}_ids.json").read_text(encoding="utf-8"))
    qid_to_bge_row = {qid: idx for idx, qid in enumerate(bge_meta["query_ids"])}
    doc_vecs = np.fromfile(bge_dir / f"bge_small_{name}_corpus.f32.bin", dtype="<f4").reshape(len(doc_ids), 384)
    q_vecs = np.fromfile(bge_dir / f"bge_small_{name}_queries.f32.bin", dtype="<f4").reshape(len(bge_meta["query_ids"]), 384)
    bm25 = FastBM25(doc_ids, doc_texts)

    train_qids = [qid for qid in sorted(qrels_train.keys()) if qid in qmap and qid in qid_to_bge_row][:n_train]
    test_qids = [qid for qid in sorted(qrels_test.keys()) if qid in qmap and qid in qid_to_bge_row]
    selected = [(qid, "train", qrels_train[qid]) for qid in train_qids] + [
        (qid, "test", qrels_test[qid]) for qid in test_qids
    ]

    q_mat = q_vecs[[qid_to_bge_row[qid] for qid, _, _ in selected]]
    dense_all = q_mat @ doc_vecs.T

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as out_f:
        for row_i, (qid, split, rel_map) in enumerate(selected):
            qtext = qmap[qid]
            qtoks = set(tokenize_bm25(qtext))
            bm_hits = bm25.top_k_indices(qtext, k=150)
            bm_score_map = {doc_idx: sc for doc_idx, sc in bm_hits}
            bm_rank_map = {doc_idx: r for r, (doc_idx, _) in enumerate(bm_hits, start=1)}

            drow = dense_all[row_i]
            d_top = np.argpartition(-drow, min(150, len(drow) - 1))[:150]
            d_top = d_top[np.argsort(-drow[d_top])]
            d_rank_map = {int(doc_idx): r for r, doc_idx in enumerate(d_top, start=1)}

            rrf_scored = []
            for didx in set(bm_rank_map.keys()) | set(d_rank_map.keys()):
                s_rrf = (1.0 / (60.0 + bm_rank_map[didx]) if didx in bm_rank_map else 0.0) + (
                    1.0 / (60.0 + d_rank_map[didx]) if didx in d_rank_map else 0.0
                )
                rrf_scored.append((s_rrf, didx))
            rrf_scored.sort(key=lambda x: (-x[0], x[1]))
            top_cands = rrf_scored[:top_k_pool]

            encoded = []
            for _, didx in top_cands:
                title, sents, full = doc_info[doc_ids[didx]]
                passage = select_focused_passage(qtoks, title, sents, full, max_words=125)
                encoded.append(tok.encode_pair(qtext, passage, max_length=max_length))

            logits: list[float] = []
            for start in range(0, len(encoded), batch_size):
                ids, mask, ttype = pad_batch_3(encoded[start : start + batch_size], pad_id=tok.pad_id)
                (out_logits,) = sess.run(
                    ["logits"],
                    {
                        "input_ids": np.asarray(ids, dtype=np.int64),
                        "attention_mask": np.asarray(mask, dtype=np.int64),
                        "token_type_ids": np.asarray(ttype, dtype=np.int64),
                    },
                )
                logits.extend(float(v) for v in out_logits.reshape(-1))

            cands_out = [
                {
                    "doc_id": doc_ids[didx],
                    "teacher_logit": round(logits[k], 6),
                    "rel": float(rel_map.get(doc_ids[didx], 0.0)),
                    "bm25_score": round(float(bm_score_map.get(didx, 0.0)), 6),
                    "bge_score": round(float(drow[didx]), 6),
                    "rrf_score": round(float(s_rrf), 6),
                }
                for k, (s_rrf, didx) in enumerate(top_cands)
            ]
            out_f.write(json.dumps({"query_id": qid, "split": split, "candidates": cands_out}) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="ONNX MiniLM-L-6-v2 teacher scorer & 1-thread latency benchmarker")
    sub = parser.add_subparsers(dest="cmd", required=True)

    b1 = sub.add_parser("bench-1t", help="Measure matched 1-thread ONNX teacher p50/p95/p99 on BEIR SciFact & NFCorpus")
    b1.add_argument("--model-dir", type=pathlib.Path, required=True)
    b1.add_argument("--scifact-dir", type=pathlib.Path, required=True)
    b1.add_argument("--scifact-jsonl", type=pathlib.Path, required=True)
    b1.add_argument("--nfcorpus-dir", type=pathlib.Path, required=True)
    b1.add_argument("--nfcorpus-jsonl", type=pathlib.Path, required=True)
    b1.add_argument("--num-queries", type=int, default=30)
    b1.add_argument("--warmup-queries", type=int, default=2)
    b1.add_argument("--max-length", type=int, default=160)
    b1.add_argument("--batch-size", type=int, default=32)
    b1.add_argument("--output", type=pathlib.Path, required=True)

    sc = sub.add_parser("score", help="Generate top-100 BGE+BM25 RRF pools and score with MiniLM ONNX")
    sc.add_argument("--name", type=str, required=True)
    sc.add_argument("--beir-dir", type=pathlib.Path, required=True)
    sc.add_argument("--bge-dir", type=pathlib.Path, required=True)
    sc.add_argument("--model-dir", type=pathlib.Path, required=True)
    sc.add_argument("--output", type=pathlib.Path, required=True)
    sc.add_argument("--threads", type=int, default=4)
    sc.add_argument("--n-train", type=int, default=240)
    sc.add_argument("--max-length", type=int, default=160)
    sc.add_argument("--batch-size", type=int, default=32)

    args = parser.parse_args()
    onnx_path = args.model_dir / "onnx" / "model_quantized.onnx"
    vocab_path = args.model_dir / "vocab.txt"
    tok = BertWordPieceTokenizer(vocab_path, do_lower_case=True)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1 if args.cmd == "bench-1t" else args.threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])

    if args.cmd == "bench-1t":
        model_bytes = onnx_path.stat().st_size
        model_sha256 = hashlib.sha256(onnx_path.read_bytes()).hexdigest()
        scifact_stats = bench_single_thread_dataset(
            "scifact",
            args.scifact_dir,
            args.scifact_jsonl,
            sess,
            tok,
            num_queries=args.num_queries,
            warmup_queries=args.warmup_queries,
            max_length=args.max_length,
            batch_size=args.batch_size,
        )
        nfcorpus_stats = bench_single_thread_dataset(
            "nfcorpus",
            args.nfcorpus_dir,
            args.nfcorpus_jsonl,
            sess,
            tok,
            num_queries=args.num_queries,
            warmup_queries=args.warmup_queries,
            max_length=args.max_length,
            batch_size=args.batch_size,
        )
        payload = {
            "schema_version": "1.0",
            "model": "Xenova/ms-marco-MiniLM-L-6-v2 (onnx/model_quantized.onnx)",
            "model_size_mib": round(model_bytes / (1024.0 * 1024.0), 4),
            "model_sha256": model_sha256,
            "onnxruntime_version": ort.__version__,
            "execution_provider": "CPUExecutionProvider",
            "threads": 1,
            "datasets": {
                "scifact": scifact_stats,
                "nfcorpus": nfcorpus_stats,
            },
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(payload, indent=2))
        return 0

    score_full_dataset(
        args.name,
        args.beir_dir,
        args.bge_dir,
        args.output,
        sess,
        tok,
        n_train=args.n_train,
        max_length=args.max_length,
        batch_size=args.batch_size,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
