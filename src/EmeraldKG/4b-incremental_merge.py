#!/usr/bin/env python3
"""
4b-incremental_merge.py
-----------------------
Incremental population of EmeraldGraphX (Section IV of the paper, "EmeraldGraphX
population"). Merges a batch of schema-validated triples (one parsed report, the
output of steps 1-3) into an existing graph without reprocessing the corpus.

Phase 1 - resolution within the batch G':
    nominal entities of the batch are blocked against each other, scored by
    embedding cosine similarity, and only pairs between the two thresholds are
    sent to the LLM verifier.
Phase 2 - merge into the existing graph G:
    each nominal node of G' is blocked against a trigram index over the nodes of
    G of the same type and resolved with the same pipeline. On a match the
    existing node is kept and the incident edges of G' are rewritten onto it.

Both phases:
    blocking   same entity type, character-trigram cosine of the identity keys
               >= --block-threshold (0.5)
    scoring    cosine of the node embeddings: merge >= --auto-merge-threshold
               (0.93), distinct < --embed-threshold (0.86), LLM in between
Observation types (SKIP_ER_CLASSES, T_obs in the paper) bypass resolution and
are always inserted as new nodes.

The graph is stored as nodes.json / edges.json (load it with 5b-load_graph.py).

Usage
-----
    # start from the EmeraldMind graph
    python 4b-incremental_merge.py -s schemas/schema.json \
        --input graph_latest.json --graph-dir graph --output graph
    # add one report (the validated triples of steps 1-3)
    python 4b-incremental_merge.py -s schemas/schema.json \
        --input repaired_triples/<report>.json --graph-dir graph --output graph
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import itertools
import json
import re
import sys
from collections import defaultdict
from logging import basicConfig, getLogger, INFO
from pathlib import Path
from typing import Any

import numpy as np
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

basicConfig(level=INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = getLogger(__name__)
load_dotenv()

MODEL_ID = "Qwen/Qwen2.5-32B-Instruct"

# ---------------------------------------------------------------------------
# Classes to SKIP during entity resolution.
# These have unique ID-based identity keys — merging them would lose data.
# ---------------------------------------------------------------------------

SKIP_ER_CLASSES: set[str] = {
    "KPIObservation",
    "SustainabilityClaim",
    "ThirdPartyVerification",
    "CarbonOffsetProject",
    "ScienceBasedTarget",
    "Controversy",
    "Penalty",
    "MediaReport",
    "Incident",
    "Audit",
}

# ---------------------------------------------------------------------------
# vLLM engine (module-level singleton)
# ---------------------------------------------------------------------------
_llm = None  # vllm.LLM, created by init_engine()
_tokenizer = None
_sampling_params = None

FENCE_RE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.I | re.M)


def init_engine() -> None:
    global _llm, _tokenizer, _sampling_params
    from vllm import LLM, SamplingParams  # imported here so --dry-run needs no GPU

    logger.info("Loading vLLM engine: %s", MODEL_ID)
    _llm = LLM(
        model=MODEL_ID,
        tensor_parallel_size=1,
        max_model_len=16384,
        gpu_memory_utilization=0.85,
        trust_remote_code=True,
    )
    _tokenizer = _llm.get_tokenizer()
    _sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=64,
        stop=["<|im_end|>", "<|endoftext|>"],
    )
    logger.info("vLLM engine ready.")


def _generate(system: str, user: str) -> str:
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    try:
        prompt = _tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    except Exception:
        prompt = f"[SYSTEM]\n{system}\n[/SYSTEM]\n[USER]\n{user}\n[/USER]\n[ASSISTANT]\n"
    outputs = _llm.generate([prompt], _sampling_params)
    return outputs[0].outputs[0].text.strip()


def _clean_json(raw: str) -> Any:
    raw = FENCE_RE.sub("", raw).strip()
    start_positions = [pos for pos in (raw.find("["), raw.find("{")) if pos != -1]
    if start_positions:
        raw = raw[min(start_positions):]
    raw = re.sub(r",(\s*[}\]])", r"\1", raw)
    return json.loads(raw)


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

def load_schema(schema_path: str) -> dict:
    with open(schema_path, encoding="utf-8") as f:
        raw = json.load(f)
    schema: dict[str, Any] = {"raw": raw}
    schema["identity_keys"] = {
        n["class"]: n.get("identity_keys", [])
        for n in raw.get("nodes", [])
    }
    schema["properties"] = {
        n["class"]: n.get("properties", [])
        for n in raw.get("nodes", [])
    }
    schema["entity_classes"] = {n["class"] for n in raw.get("nodes", [])}
    return schema


# ---------------------------------------------------------------------------
# Node representation
# ---------------------------------------------------------------------------

def node_text(node_class: str, props: dict, identity_keys: list[str]) -> str:
    parts = [node_class]
    for k in identity_keys:
        v = props.get(k)
        if v is not None:
            parts.append(str(v))
    for k, v in props.items():
        if k not in identity_keys and v is not None:
            parts.append(f"{k}={v}")
    return " | ".join(parts)


def node_fingerprint(node_class: str, props: dict) -> str:
    payload = json.dumps({"class": node_class, "props": props}, sort_keys=True)
    return hashlib.sha1(payload.encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Temporal stripping
# ---------------------------------------------------------------------------

TEMPORAL_NODE_KEYS = {"valid_from", "valid_to", "is_current"}


def strip_temporal_fields(triples: list[dict]) -> list[dict]:
    stripped = []
    for triple in triples:
        t = copy.deepcopy(triple)
        t.pop("temporal_metadata", None)
        for role in ("subject", "object"):
            node = t.get(role, {})
            props = node.get("properties")
            if isinstance(props, dict):
                for key in TEMPORAL_NODE_KEYS:
                    props.pop(key, None)
        stripped.append(t)
    logger.info("Stripped temporal fields from %d triple(s).", len(stripped))
    return stripped


# ---------------------------------------------------------------------------
# 1. LOAD  (accepts files AND directories — same behavior as script 4)
# ---------------------------------------------------------------------------

def _load_json_file(fp: Path, triples: list[dict]) -> None:
    """Parse a single JSON file and append its triples to the list."""
    try:
        with open(fp, encoding="utf-8") as f:
            data = json.load(f)

        if isinstance(data, list):
            triples.extend(data)
        elif isinstance(data, dict) and "pages" in data:
            for page in data.get("pages", []):
                kg = page.get("kg_triples", [])
                if isinstance(kg, list):
                    triples.extend(kg)
        else:
            logger.warning("Unrecognised format in %s, skipping.", fp.name)
    except Exception as exc:
        logger.warning("Could not read %s: %s", fp, exc)


def load_all_triples(inputs: list[str]) -> list[dict]:
    """
    Accept a mix of file paths and directory paths.

    Formats supported:
      - Flat list of triples (single graph file, repaired_triples output)
      - Document dict with pages[].kg_triples (graph_data output)
    """
    triples: list[dict] = []

    for entry in inputs:
        p = Path(entry)
        if p.is_file():
            if not p.name.startswith("_"):
                logger.info("Reading single file: %s", p)
                _load_json_file(p, triples)
        elif p.is_dir():
            json_files = sorted(fp for fp in p.glob("*.json")
                                if not fp.name.startswith("_"))
            for fp in json_files:
                _load_json_file(fp, triples)
            logger.info("Read %d file(s) from directory: %s", len(json_files), p)
        else:
            logger.warning("Input path not found, skipping: %s", entry)

    logger.info("Loaded %d triple(s) from %d input(s).", len(triples), len(inputs))
    return triples


def extract_nodes_from_triples(
    triples: list[dict], schema: dict
) -> tuple[dict[str, dict], list[dict]]:
    node_registry: dict[str, dict] = {}
    enriched: list[dict] = []
    for triple in triples:
        subj = triple.get("subject", {})
        obj = triple.get("object", {})
        if not isinstance(subj, dict) or not isinstance(obj, dict):
            continue
        subj_fp = _register_node(subj, node_registry)
        obj_fp = _register_node(obj, node_registry)
        t = copy.deepcopy(triple)
        t["_subj_fp"] = subj_fp
        t["_obj_fp"] = obj_fp
        enriched.append(t)
    logger.info("Unique raw nodes: %d", len(node_registry))
    return node_registry, enriched


def _register_node(node: dict, registry: dict) -> str:
    cls = node.get("class", "Unknown")
    props = node.get("properties") or {}
    fp = node_fingerprint(cls, props)
    if fp not in registry:
        registry[fp] = {
            "class": cls,
            "properties": copy.deepcopy(props),
            "fp": fp,
        }
    return fp


# ---------------------------------------------------------------------------
# 2. BLOCKING — skips SKIP_ER_CLASSES
# ---------------------------------------------------------------------------

def _trigrams(text: str) -> set[str]:
    s = re.sub(r"\s+", " ", text.lower().strip())
    return {s[i:i+3] for i in range(len(s) - 2)} if len(s) >= 3 else {s}


def _trigram_cosine(overlap: int, a: set[str], b: set[str]) -> float:
    """Cosine similarity of two trigram sets, given the size of their intersection."""
    if not a or not b:
        return 0.0
    return overlap / (len(a) * len(b)) ** 0.5


def build_candidate_pairs(
    node_registry: dict[str, dict],
    schema: dict,
    block_threshold: float = 0.5,
) -> set[tuple[str, str]]:
    by_class: dict[str, list[str]] = defaultdict(list)
    for fp, node in node_registry.items():
        by_class[node["class"]].append(fp)

    candidates: set[tuple[str, str]] = set()
    skipped_classes: list[str] = []

    for cls, fps in by_class.items():
        if cls in SKIP_ER_CLASSES:
            skipped_classes.append(f"{cls}({len(fps)})")
            continue
        if len(fps) < 2:
            continue

        id_keys = schema["identity_keys"].get(cls, [])

        trigram_map: dict[str, set[str]] = {}
        for fp in fps:
            props = node_registry[fp]["properties"]
            id_val = " ".join(
                str(props[k]) for k in id_keys if props.get(k) is not None
            )
            trigram_map[fp] = _trigrams(id_val) if id_val.strip() else set()

        inv: dict[str, list[str]] = defaultdict(list)
        for fp, tgrams in trigram_map.items():
            for tg in tgrams:
                inv[tg].append(fp)

        pair_overlap: dict[tuple[str, str], int] = defaultdict(int)
        for fps_sharing in inv.values():
            for a, b in itertools.combinations(fps_sharing, 2):
                key = (min(a, b), max(a, b))
                pair_overlap[key] += 1

        for (a, b), overlap in pair_overlap.items():
            if _trigram_cosine(overlap, trigram_map[a], trigram_map[b]) >= block_threshold:
                candidates.add((a, b))

    if skipped_classes:
        logger.info("Skipped ER for classes: %s", ", ".join(sorted(skipped_classes)))
    logger.info("Candidate pairs after blocking: %d", len(candidates))
    return candidates


# ---------------------------------------------------------------------------
# 3. EMBEDDINGS
# ---------------------------------------------------------------------------

def embed_nodes(
    node_registry: dict[str, dict],
    schema: dict,
    model_name: str,
) -> dict[str, np.ndarray]:
    logger.info("Loading embedding model: %s", model_name)
    model = SentenceTransformer(model_name)
    fps = list(node_registry.keys())
    texts = [
        node_text(
            node_registry[fp]["class"],
            node_registry[fp]["properties"],
            schema["identity_keys"].get(node_registry[fp]["class"], []),
        )
        for fp in fps
    ]
    logger.info("Encoding %d node(s)...", len(fps))
    vecs = model.encode(
        texts, batch_size=64, show_progress_bar=True, normalize_embeddings=True
    )
    return dict(zip(fps, vecs))


def filter_by_embedding(
    candidates: set[tuple[str, str]],
    embeddings: dict[str, np.ndarray],
    threshold: float,
    auto_merge_threshold: float = 1.01,
) -> tuple[list[tuple[str, str]], list[tuple[str, str, float]]]:
    auto_confirmed: list[tuple[str, str]] = []
    needs_llm: list[tuple[str, str, float]] = []

    pairs = list(candidates)
    if not pairs:
        return auto_confirmed, needs_llm

    a_vecs = np.stack([embeddings[a] for a, _ in pairs])
    b_vecs = np.stack([embeddings[b] for _, b in pairs])
    scores = (a_vecs * b_vecs).sum(axis=1)

    for (a, b), score in zip(pairs, scores):
        s = float(score)
        if s >= auto_merge_threshold:
            auto_confirmed.append((a, b))
        elif s >= threshold:
            needs_llm.append((a, b, s))

    needs_llm.sort(key=lambda x: -x[2])
    logger.info(
        "Embedding split  (auto>=%.2f / llm>=%.2f / dropped):  %d / %d / %d  of %d pairs",
        auto_merge_threshold, threshold,
        len(auto_confirmed), len(needs_llm),
        len(pairs) - len(auto_confirmed) - len(needs_llm),
        len(pairs),
    )
    return auto_confirmed, needs_llm


# ---------------------------------------------------------------------------
# 4. LLM CONFIRMATION
# ---------------------------------------------------------------------------

_LLM_SYSTEM = (
    "You are an entity-resolution expert for ESG Knowledge Graphs. "
    'Answer ONLY with a JSON object: {"match": true} or {"match": false}. '
    "No prose, no markdown, no extra keys."
)

_LLM_USER = """\
Decide whether Node A and Node B refer to the SAME real-world entity.

Rules:
- Two nodes match if they represent the same entity even if phrased differently
  (e.g. "Arab Bank" vs "Arab Bank PLC" -> same; "HSBC" vs "HSBC UK" -> different).

Node A (class: {cls_a}):
{props_a}

Node B (class: {cls_b}):
{props_b}

Cosine similarity score: {score:.3f}
"""


def llm_confirm_pairs(
    pairs: list[tuple[str, str, float]],
    node_registry: dict[str, dict],
    batch_size: int = 20,
) -> list[tuple[str, str]]:
    confirmed: list[tuple[str, str]] = []
    for i, (fp_a, fp_b, score) in enumerate(pairs):
        node_a = node_registry[fp_a]
        node_b = node_registry[fp_b]
        user = _LLM_USER.format(
            cls_a=node_a["class"],
            props_a=json.dumps(node_a["properties"], indent=2),
            cls_b=node_b["class"],
            props_b=json.dumps(node_b["properties"], indent=2),
            score=score,
        )
        try:
            raw = _generate(_LLM_SYSTEM, user)
            result = _clean_json(raw)
            is_match = bool(result.get("match", False))
        except Exception as exc:
            logger.warning("LLM error for pair (%s, %s): %s", fp_a, fp_b, exc)
            is_match = False

        if is_match:
            confirmed.append((fp_a, fp_b))
        if (i + 1) % batch_size == 0:
            logger.info("  LLM progress: %d / %d, %d confirmed.", i + 1, len(pairs), len(confirmed))

    logger.info("LLM confirmed matches: %d / %d", len(confirmed), len(pairs))
    return confirmed


# ---------------------------------------------------------------------------
# 5. UNION-FIND
# ---------------------------------------------------------------------------

class UnionFind:
    def __init__(self, elements: list[str]) -> None:
        self.parent = {e: e for e in elements}
        self.rank = {e: 0 for e in elements}

    def find(self, x: str) -> str:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1

    def clusters(self) -> dict[str, list[str]]:
        groups: dict[str, list[str]] = defaultdict(list)
        for e in self.parent:
            groups[self.find(e)].append(e)
        return dict(groups)


def build_canonical_map(
    node_registry: dict[str, dict],
    confirmed_pairs: list[tuple[str, str]],
) -> dict[str, str]:
    uf = UnionFind(list(node_registry.keys()))
    for a, b in confirmed_pairs:
        uf.union(a, b)

    fp_to_canonical: dict[str, str] = {}
    for root, members in uf.clusters().items():
        canonical_id = hashlib.sha1(
            "|".join(sorted(members)).encode()
        ).hexdigest()[:16]
        for fp in members:
            fp_to_canonical[fp] = canonical_id

    n_clusters = len(set(fp_to_canonical.values()))
    n_merged = sum(1 for fp, cid in fp_to_canonical.items() if cid != fp)
    logger.info(
        "Entity resolution: %d raw -> %d canonical (%d merged).",
        len(node_registry), n_clusters, n_merged,
    )
    return fp_to_canonical


# ---------------------------------------------------------------------------
# 6. COMPILE
# ---------------------------------------------------------------------------

def merge_node_properties(props_list: list[dict]) -> dict:
    merged: dict = {}
    for props in props_list:
        for k, v in props.items():
            if merged.get(k) is None and v is not None:
                merged[k] = v
    return merged


def build_graph(
    node_registry: dict[str, dict],
    fp_to_canonical: dict[str, str],
    enriched_triples: list[dict],
) -> tuple[list[dict], list[dict]]:
    canonical_nodes: dict[str, dict] = {}
    for fp, node in node_registry.items():
        cid = fp_to_canonical[fp]
        if cid not in canonical_nodes:
            canonical_nodes[cid] = {"_id": cid, "_class": node["class"], "_props_list": []}
        canonical_nodes[cid]["_props_list"].append(copy.deepcopy(node["properties"]))

    node_list: list[dict] = []
    for cid, info in canonical_nodes.items():
        merged = merge_node_properties(info.pop("_props_list"))
        node_list.append({"_id": cid, "_class": info["_class"], **merged})

    seen_edges: set[tuple] = set()
    edge_list: list[dict] = []
    for triple in enriched_triples:
        subj_fp = triple.get("_subj_fp")
        obj_fp = triple.get("_obj_fp")
        predicate = triple.get("predicate")
        if not (subj_fp and obj_fp and predicate):
            continue
        src = fp_to_canonical.get(subj_fp, subj_fp)
        dst = fp_to_canonical.get(obj_fp, obj_fp)
        dedup_key = (src, predicate, dst)
        if dedup_key in seen_edges:
            continue
        seen_edges.add(dedup_key)
        edge_list.append({"_src": src, "_dst": dst, "_label": predicate})

    logger.info("Graph compiled: %d canonical nodes, %d unique edges.", len(node_list), len(edge_list))
    return node_list, edge_list


# ---------------------------------------------------------------------------
# 7. EXPORT
# ---------------------------------------------------------------------------

def export_neo4j(node_list: list[dict], edge_list: list[dict], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    nodes_path = output_dir / "nodes.json"
    edges_path = output_dir / "edges.json"

    with open(nodes_path, "w", encoding="utf-8") as f:
        json.dump(node_list, f, ensure_ascii=False, indent=2)
    with open(edges_path, "w", encoding="utf-8") as f:
        json.dump(edge_list, f, ensure_ascii=False, indent=2)

    logger.info("Exported -> %s  (%d nodes)", nodes_path, len(node_list))
    logger.info("Exported -> %s  (%d edges)", edges_path, len(edge_list))

    stats = {
        "total_nodes": len(node_list),
        "total_edges": len(edge_list),
        "nodes_by_class": _count_by(node_list, "_class"),
        "edges_by_label": _count_by(edge_list, "_label"),
    }
    stats_path = output_dir / "_graph_stats.json"
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    logger.info("Stats -> %s", stats_path)


def _count_by(items: list[dict], key: str) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for item in items:
        counts[item.get(key, "unknown")] += 1
    return dict(sorted(counts.items()))


# ---------------------------------------------------------------------------
# Cross-graph merge — also skips SKIP_ER_CLASSES
# ---------------------------------------------------------------------------

def load_existing_graph(graph_dir: Path) -> tuple[list[dict], list[dict]]:
    nodes_path = graph_dir / "nodes.json"
    edges_path = graph_dir / "edges.json"
    if not nodes_path.exists() or not edges_path.exists():
        logger.warning("Existing graph not found in %s, starting fresh.", graph_dir)
        return [], []
    with open(nodes_path, encoding="utf-8") as f:
        nodes = json.load(f)
    with open(edges_path, encoding="utf-8") as f:
        edges = json.load(f)
    logger.info("Loaded existing graph: %d nodes, %d edges from %s", len(nodes), len(edges), graph_dir)
    return nodes, edges


def existing_nodes_to_registry(nodes: list[dict], schema: dict) -> dict[str, dict]:
    registry: dict[str, dict] = {}
    for node in nodes:
        nid = node["_id"]
        cls = node["_class"]
        props = {k: v for k, v in node.items() if k not in ("_id", "_class")}
        registry[nid] = {"class": cls, "properties": props, "fp": nid}
    return registry


def build_cross_graph_candidates(
    new_registry: dict[str, dict],
    existing_registry: dict[str, dict],
    schema: dict,
    block_threshold: float = 0.5,
) -> set[tuple[str, str]]:
    """Trigram blocking for (new, existing) pairs — skips SKIP_ER_CLASSES."""
    new_by_class: dict[str, list[str]] = defaultdict(list)
    for fp, node in new_registry.items():
        new_by_class[node["class"]].append(fp)

    existing_by_class: dict[str, list[str]] = defaultdict(list)
    for fp, node in existing_registry.items():
        existing_by_class[node["class"]].append(fp)

    candidates: set[tuple[str, str]] = set()
    skipped_classes: list[str] = []

    for cls in new_by_class:
        if cls in SKIP_ER_CLASSES:
            skipped_classes.append(f"{cls}({len(new_by_class[cls])})")
            continue
        if cls not in existing_by_class:
            continue

        new_fps = new_by_class[cls]
        existing_fps = existing_by_class[cls]
        id_keys = schema["identity_keys"].get(cls, [])

        combined = {}
        for fp in new_fps + existing_fps:
            reg = new_registry if fp in new_registry else existing_registry
            props = reg[fp]["properties"]
            id_val = " ".join(str(props[k]) for k in id_keys if props.get(k) is not None)
            combined[fp] = _trigrams(id_val) if id_val.strip() else set()

        new_set = set(new_fps)
        existing_set = set(existing_fps)

        inv: dict[str, list[str]] = defaultdict(list)
        for fp, tgrams in combined.items():
            for tg in tgrams:
                inv[tg].append(fp)

        pair_overlap: dict[tuple[str, str], int] = defaultdict(int)
        for fps_sharing in inv.values():
            new_in = [fp for fp in fps_sharing if fp in new_set]
            existing_in = [fp for fp in fps_sharing if fp in existing_set]
            for a in new_in:
                for b in existing_in:
                    key = (min(a, b), max(a, b))
                    pair_overlap[key] += 1

        for (a, b), overlap in pair_overlap.items():
            if _trigram_cosine(overlap, combined[a], combined[b]) >= block_threshold:
                candidates.add((a, b))

    if skipped_classes:
        logger.info("Cross-graph: skipped ER for classes: %s", ", ".join(sorted(skipped_classes)))
    logger.info("Cross-graph candidate pairs after blocking: %d", len(candidates))
    return candidates


def merge_graphs(
    new_nodes: list[dict], new_edges: list[dict],
    existing_nodes: list[dict], existing_edges: list[dict],
    remap: dict[str, str],
) -> tuple[list[dict], list[dict]]:
    existing_by_id: dict[str, dict] = {n["_id"]: n for n in existing_nodes}
    new_by_id: dict[str, dict] = {n["_id"]: n for n in new_nodes}

    for new_id, existing_id in remap.items():
        if new_id in new_by_id and existing_id in existing_by_id:
            new_props = new_by_id[new_id]
            existing_node = existing_by_id[existing_id]
            for k, v in new_props.items():
                if k in ("_id", "_class"):
                    continue
                if existing_node.get(k) is None and v is not None:
                    existing_node[k] = v

    matched_new_ids = set(remap.keys())
    for node in new_nodes:
        if node["_id"] not in matched_new_ids:
            if node["_id"] in existing_by_id:
                logger.warning("ID collision: %s (class=%s). Merging props.", node["_id"], node["_class"])
                for k, v in node.items():
                    if k in ("_id", "_class"):
                        continue
                    if existing_by_id[node["_id"]].get(k) is None and v is not None:
                        existing_by_id[node["_id"]][k] = v
            else:
                existing_by_id[node["_id"]] = node

    merged_nodes = list(existing_by_id.values())

    seen_edges: set[tuple[str, str, str]] = set()
    merged_edges: list[dict] = []
    for edge in existing_edges:
        key = (edge["_src"], edge["_label"], edge["_dst"])
        if key not in seen_edges:
            seen_edges.add(key)
            merged_edges.append(edge)

    for edge in new_edges:
        src = remap.get(edge["_src"], edge["_src"])
        dst = remap.get(edge["_dst"], edge["_dst"])
        key = (src, edge["_label"], dst)
        if key not in seen_edges:
            seen_edges.add(key)
            merged_edges.append({"_src": src, "_dst": dst, "_label": edge["_label"]})

    logger.info("Merged graph: %d nodes, %d edges.", len(merged_nodes), len(merged_edges))
    return merged_nodes, merged_edges


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Incremental merge of a batch of triples into EmeraldGraphX (two-phase entity resolution).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--input", "-i", nargs="+", required=True,
        help=(
            "One or more file paths or directories containing triple JSON files. "
            "Files: flat list of triples. "
            "Directories: scanned for *.json, supporting both flat lists and "
            "document dicts with pages[].kg_triples."
        ),
    )
    p.add_argument("--graph-dir", "-g", required=True,
                   help="Existing graph (nodes.json, edges.json). Empty or missing: start a new graph.")
    p.add_argument("--schema", "-s", required=True, help="Path to schema.json.")
    p.add_argument("--output", "-o", required=True, help="Output directory (may equal --graph-dir).")
    p.add_argument("--embed-model", default="sentence-transformers/all-MiniLM-L6-v2")
    p.add_argument("--embed-threshold", type=float, default=0.86,
                   help="Pairs below this cosine are kept distinct; pairs in between go to the LLM.")
    p.add_argument("--auto-merge-threshold", type=float, default=0.93,
                   help="Pairs at or above this cosine are merged without the LLM.")
    p.add_argument("--block-threshold", type=float, default=0.5,
                   help="Minimum character-trigram cosine of the identity keys for a candidate pair.")
    p.add_argument("--skip-cross-llm", action="store_true",
                   help="Skip LLM for cross-graph phase (auto-merge only).")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    schema = load_schema(args.schema)
    logger.info("Schema loaded: %d classes.", len(schema["entity_classes"]))
    logger.info("SKIP_ER_CLASSES: %s", ", ".join(sorted(SKIP_ER_CLASSES)))

    # ===================================================================
    # PHASE 1: Selective ER on new triplets
    # ===================================================================
    logger.info("=" * 60)
    logger.info("PHASE 1: Selective entity resolution on new triplets")
    logger.info("=" * 60)

    raw_triples = load_all_triples(args.input)
    if not raw_triples:
        logger.error("No triples found. Check --input paths.")
        sys.exit(1)

    triples = strip_temporal_fields(raw_triples)
    node_registry, enriched_triples = extract_nodes_from_triples(triples, schema)

    if len(node_registry) < 2:
        fp_to_canonical = {fp: fp for fp in node_registry}
    else:
        candidates = build_candidate_pairs(
            node_registry, schema, block_threshold=args.block_threshold,
        )

        if not candidates:
            fp_to_canonical = {fp: fp for fp in node_registry}
        else:
            embeddings = embed_nodes(node_registry, schema, args.embed_model)
            auto_confirmed, needs_llm = filter_by_embedding(
                candidates, embeddings,
                threshold=args.embed_threshold,
                auto_merge_threshold=args.auto_merge_threshold,
            )

            confirmed_pairs: list[tuple[str, str]] = list(auto_confirmed)
            if auto_confirmed:
                logger.info("Auto-merged %d pair(s).", len(auto_confirmed))

            if needs_llm and not args.dry_run:
                init_engine()
                confirmed_pairs += llm_confirm_pairs(needs_llm, node_registry)
            elif args.dry_run:
                logger.info("[dry-run] Skipping LLM (%d pairs).", len(needs_llm))

            fp_to_canonical = build_canonical_map(node_registry, confirmed_pairs)

    new_nodes, new_edges = build_graph(node_registry, fp_to_canonical, enriched_triples)
    logger.info("Phase 1 complete: %d nodes, %d edges.", len(new_nodes), len(new_edges))

    # ===================================================================
    # PHASE 2: Cross-graph merge
    # ===================================================================
    logger.info("=" * 60)
    logger.info("PHASE 2: Cross-graph merge (selective)")
    logger.info("=" * 60)

    existing_nodes, existing_edges = load_existing_graph(Path(args.graph_dir))

    if not existing_nodes:
        logger.info("No existing graph. Writing new graph directly.")
        if not args.dry_run:
            export_neo4j(new_nodes, new_edges, Path(args.output))
        else:
            logger.info("[dry-run] Would export %d nodes, %d edges.", len(new_nodes), len(new_edges))
        return

    existing_registry = existing_nodes_to_registry(existing_nodes, schema)
    new_registry = {n["_id"]: {
        "class": n["_class"],
        "properties": {k: v for k, v in n.items() if k not in ("_id", "_class")},
        "fp": n["_id"],
    } for n in new_nodes}

    logger.info("Cross-graph ER: %d new vs %d existing nodes.", len(new_registry), len(existing_registry))

    cross_candidates = build_cross_graph_candidates(
        new_registry, existing_registry, schema,
        block_threshold=args.block_threshold,
    )

    remap: dict[str, str] = {}

    if cross_candidates:
        combined_registry = {**new_registry, **existing_registry}
        cross_embeddings = embed_nodes(combined_registry, schema, args.embed_model)

        cross_auto, cross_llm = filter_by_embedding(
            cross_candidates, cross_embeddings,
            threshold=args.embed_threshold,
            auto_merge_threshold=args.auto_merge_threshold,
        )

        cross_confirmed: list[tuple[str, str]] = list(cross_auto)
        if cross_auto:
            logger.info("Cross-graph auto-merged %d pair(s).", len(cross_auto))

        if cross_llm and not args.skip_cross_llm and not args.dry_run:
            if _llm is None:
                init_engine()
            cross_confirmed += llm_confirm_pairs(cross_llm, combined_registry)
        elif cross_llm:
            logger.info("Skipping cross-graph LLM (%d pairs).", len(cross_llm))

        new_ids = set(new_registry.keys())
        existing_ids = set(existing_registry.keys())
        for a, b in cross_confirmed:
            if a in new_ids and b in existing_ids:
                remap[a] = b
            elif b in new_ids and a in existing_ids:
                remap[b] = a

        logger.info("Cross-graph remap: %d new -> existing.", len(remap))
    else:
        logger.info("No cross-graph candidates. Concatenating graphs.")

    merged_nodes, merged_edges = merge_graphs(
        new_nodes, new_edges, existing_nodes, existing_edges, remap,
    )

    if not args.dry_run:
        export_neo4j(merged_nodes, merged_edges, Path(args.output))
    else:
        logger.info("[dry-run] Would export %d nodes, %d edges.", len(merged_nodes), len(merged_edges))


if __name__ == "__main__":
    main()
