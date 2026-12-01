#!/usr/bin/env python3
"""
8-create_anchor_nodes.py
------------------------
Materialize the Anchor nodes of EmeraldGraphX (Section IV of the paper). One
Anchor is created per unique normalized company name of the claim collection
(the `company` column of the dataset CSVs; no claim text, label or justification
is read), and linked via REPRESENTS to every Organization node of the graph that
denotes the same company.

Matching uses character-trigram cosine similarity between the normalized names
(all Organization nodes above --threshold are linked). Anchors without a match
fall back to the four-tier CompanyMatcher of src/utils/emx_classification_utils.py
(exact, containment, fuzzy, embedding), which needs the graph loaded in Neo4j.

Outputs:
    anchor_nodes.json          – Anchor node definitions
    anchor_edges.json          – (Anchor)-[:REPRESENTS]->(Organization) edges
    schema_with_anchors.json   – Extended schema including Anchor class

Usage
-----
    python 8-create_anchor_nodes.py --graph-dir graph --schema schemas/schema.json
    python 8-create_anchor_nodes.py --graph-dir graph --schema schemas/schema.json --no-fallback
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from collections import defaultdict
from logging import basicConfig, getLogger, INFO
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity as sklearn_cosine

basicConfig(level=INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = getLogger(__name__)


# ---------------------------------------------------------------------------
# Name cleaning (same logic as classification_utils._clean_name)
# ---------------------------------------------------------------------------

_RX_PUNCT = re.compile(r"[^\w\s]")


def _clean_name(n: Any) -> str:
    if not isinstance(n, str) or not n.strip():
        return ""
    n = unicodedata.normalize("NFKD", n).encode("ascii", "ignore").decode()
    n = _RX_PUNCT.sub(" ", n.lower()).strip()
    return " ".join(n.split())


# ---------------------------------------------------------------------------
# CSV loading
# ---------------------------------------------------------------------------

def load_companies_from_csvs(csv_paths: list[str]) -> list[dict]:
    """
    Extract unique company names from multiple CSVs. 
    Deduplicates across CSVs and aggregates the sources.
    All CSVs are expected to have a 'company' column.
    Returns list of {name: str, clean_name: str, sources: list[str]}.
    """
    seen: dict[str, dict] = {}

    for csv_path in csv_paths:
        p = Path(csv_path)
        if not p.exists():
            logger.warning("CSV not found, skipping: %s", p)
            continue

        df = pd.read_csv(p)
        if "company" not in df.columns:
            logger.warning("No 'company' column in %s, skipping.", p)
            continue

        source = p.name
        raw_names = df["company"].dropna().unique()

        for raw in raw_names:
            raw_str = str(raw).strip()
            if not raw_str:
                continue
            clean = _clean_name(raw_str)
            if not clean:
                continue

            # Deduplicate by clean_name, aggregating sources
            if clean in seen:
                if source not in seen[clean]["sources"]:
                    seen[clean]["sources"].append(source)
            else:
                seen[clean] = {
                    "name": raw_str,
                    "clean_name": clean,
                    "sources": [source],
                }

        logger.info("Processed companies from %s.", p.name)

    companies = list(seen.values())
    logger.info("Total unique companies across all CSVs: %d", len(companies))
    return companies


# ---------------------------------------------------------------------------
# Anchor node creation
# ---------------------------------------------------------------------------

def create_anchor_nodes(companies: list[dict]) -> list[dict]:
    """
    Create Anchor nodes in nodes.json format.
    _id = SHA1(clean_name)[:16]
    """
    nodes = []
    for comp in companies:
        raw_id = comp['clean_name']
        nid = hashlib.sha1(raw_id.encode()).hexdigest()[:16]
        nodes.append({
            "_id": nid,
            "_class": "Anchor",
            "name": comp["name"],
            "clean_name": comp["clean_name"],
            "sources": comp["sources"],
        })
    logger.info("Created %d Anchor nodes.", len(nodes))
    return nodes


# ---------------------------------------------------------------------------
# Trigram matching
# ---------------------------------------------------------------------------

def match_anchors_to_orgs(
    anchor_nodes: list[dict],
    org_nodes: list[dict],
    threshold: float = 0.7,
) -> tuple[list[dict], list[dict]]:
    """
    Match Anchor nodes to Organization nodes using character trigram cosine
    similarity. Finds ALL matches above the threshold (1-to-many).
    Returns (edges, unmatched_anchors).
    """
    if not anchor_nodes or not org_nodes:
        return [], anchor_nodes

    # Collect names
    anchor_names = [n["clean_name"] for n in anchor_nodes]
    org_names = [_clean_name(n.get("name", "")) for n in org_nodes]
    org_ids = [n["_id"] for n in org_nodes]

    # Filter out orgs with empty names
    valid_orgs = [(name, oid) for name, oid in zip(org_names, org_ids) if name]
    if not valid_orgs:
        return [], anchor_nodes

    valid_org_names, valid_org_ids = zip(*valid_orgs)
    valid_org_names = list(valid_org_names)
    valid_org_ids = list(valid_org_ids)

    # Vectorize with character trigrams
    all_names = anchor_names + valid_org_names
    vectorizer = CountVectorizer(analyzer="char_wb", ngram_range=(3, 3))
    try:
        vectors = vectorizer.fit_transform(all_names)
    except ValueError:
        logger.warning("Vectorizer failed (possibly empty vocabulary). No matches.")
        return [], anchor_nodes

    anchor_vectors = vectors[: len(anchor_names)]
    org_vectors = vectors[len(anchor_names):]

    # Compute cosine similarity (anchor x org matrix)
    sim_matrix = sklearn_cosine(anchor_vectors, org_vectors)

    edges: list[dict] = []
    unmatched: list[dict] = []

    for i, anchor in enumerate(anchor_nodes):
        # Find all indices where the similarity score is >= threshold
        match_indices = np.where(sim_matrix[i] >= threshold)[0]
        
        if len(match_indices) > 0:
            for match_idx in match_indices:
                score = float(sim_matrix[i, match_idx])
                edges.append({
                    "_src": anchor["_id"],
                    "_dst": valid_org_ids[match_idx],
                    "_label": "REPRESENTS",
                })
                logger.debug(
                    "  Matched: %s -> %s (score=%.3f)",
                    anchor["clean_name"], valid_org_names[match_idx], score,
                )
        else:
            unmatched.append(anchor)
            best_idx = int(np.argmax(sim_matrix[i]))
            best_score = float(sim_matrix[i, best_idx])
            logger.debug(
                "  No match for: %s (best=%.3f < %.2f)",
                anchor["clean_name"], best_score, threshold,
            )

    logger.info(
        "Trigram matching generated %d edges. %d anchors remained unmatched out of %d.",
        len(edges), len(unmatched), len(anchor_nodes),
    )
    return edges, unmatched


# ---------------------------------------------------------------------------
# CompanyMatcher fallback
# ---------------------------------------------------------------------------

def fallback_matcher_pass(
    unmatched_anchors: list[dict],
    org_nodes: list[dict],
    neo4j_uri: str,
    neo4j_user: str,
    neo4j_pwd: str,
) -> list[dict]:
    """
    Use CompanyMatcher's 4-tier logic for anchors that trigram matching missed.
    Requires Neo4j to be running with the graph loaded.
    Returns additional REPRESENTS edges.
    """
    if not unmatched_anchors:
        return []

    try:
        from neo4j import GraphDatabase
        from sentence_transformers import SentenceTransformer

        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "utils"))
        from emx_classification_utils import CompanyMatcher
    except ImportError as e:
        logger.warning("Cannot import CompanyMatcher dependencies: %s. Skipping fallback.", e)
        return []

    try:
        driver = GraphDatabase.driver(neo4j_uri, auth=(neo4j_user, neo4j_pwd))
        driver.verify_connectivity()
        encoder = SentenceTransformer("multi-qa-MiniLM-L6-cos-v1")
        matcher = CompanyMatcher(driver, encoder)
    except Exception as e:
        logger.warning("Cannot connect to Neo4j for fallback: %s. Skipping.", e)
        return []

    # Build a map from Neo4j internal ID -> _id in nodes.json
    neo4j_id_to_graph_id: dict[int, str] = {}
    try:
        with driver.session() as sess:
            rows = sess.run(
                "MATCH (o:Organization) RETURN id(o) AS id, o.name AS name, o._node_key AS nk"
            ).data()
        
        org_by_name: dict[str, str] = {}
        for n in org_nodes:
            name = _clean_name(n.get("name", ""))
            if name:
                org_by_name[name] = n["_id"]

        for row in rows:
            nk = row.get("nk")
            if nk and any(n["_id"] == nk for n in org_nodes):
                neo4j_id_to_graph_id[row["id"]] = nk
            elif row["name"]:
                clean = _clean_name(row["name"])
                if clean in org_by_name:
                    neo4j_id_to_graph_id[row["id"]] = org_by_name[clean]
    except Exception as e:
        logger.warning("Error building Neo4j-to-graph ID map: %s", e)
        driver.close()
        return []

    edges: list[dict] = []
    for anchor in unmatched_anchors:
        neo4j_id = matcher.get_company_id(anchor["name"])
        if neo4j_id is not None and neo4j_id in neo4j_id_to_graph_id:
            graph_id = neo4j_id_to_graph_id[neo4j_id]
            edges.append({
                "_src": anchor["_id"],
                "_dst": graph_id,
                "_label": "REPRESENTS",
            })
            logger.debug("  Fallback matched: %s -> %s", anchor["clean_name"], graph_id)

    driver.close()
    logger.info("Fallback matching: %d additional matches.", len(edges))
    return edges


# ---------------------------------------------------------------------------
# Schema extension
# ---------------------------------------------------------------------------

def extend_schema(schema_path: str, output_path: str) -> None:
    """Add Anchor class and REPRESENTS edge to schema, write to new file."""
    with open(schema_path, encoding="utf-8") as f:
        schema = json.load(f)

    # Add Anchor node class if not present
    existing_classes = {n["class"] for n in schema.get("nodes", [])}
    if "Anchor" not in existing_classes:
        schema["nodes"].append({
            "class": "Anchor",
            "properties": ["name", "clean_name", "sources"],
            "identity_keys": ["clean_name"],
        })

    # Add REPRESENTS edge if not present
    existing_edges = {
        (e["label"], e["source_class"], e["target_class"])
        for e in schema.get("edges", [])
    }
    if ("REPRESENTS", "Anchor", "Organization") not in existing_edges:
        schema["edges"].append({
            "label": "REPRESENTS",
            "source_class": "Anchor",
            "target_class": "Organization",
        })

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(schema, f, ensure_ascii=False, indent=2)

    logger.info("Extended schema written to %s.", output_path)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Create Anchor nodes and link to Organization nodes.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--csvs", nargs="+",
        default=[
            "datasets/emerald_data.csv",
            "datasets/green_claims.csv",
            "datasets/emerald_promise.csv",
        ],
        help="Paths to CSV files containing company names.",
    )
    p.add_argument(
        "--graph-dir", required=True,
        help="Directory containing the graph's nodes.json (output of 4b-incremental_merge.py).",
    )
    p.add_argument(
        "--schema", default="schemas/schema.json",
        help="Path to schema.json.",
    )
    p.add_argument(
        "--output-dir", default=None,
        help="Output directory for the anchor files (default: --graph-dir).",
    )
    p.add_argument(
        "--threshold", type=float, default=0.7,
        help="Trigram cosine similarity threshold for matching.",
    )
    p.add_argument(
        "--no-fallback", action="store_true",
        help="Disable CompanyMatcher fallback (skip Neo4j dependency).",
    )
    p.add_argument(
        "--neo4j-uri", default="bolt://localhost:7687",
        help="Neo4j URI for fallback matcher.",
    )
    p.add_argument("--neo4j-user", default="neo4j", help="Neo4j user.")
    p.add_argument("--neo4j-pwd", default="emeraldmind", help="Neo4j password.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir or args.graph_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load company names from CSVs
    companies = load_companies_from_csvs(args.csvs)
    if not companies:
        logger.error("No companies extracted from CSVs.")
        sys.exit(1)

    # 2. Create Anchor nodes
    anchor_nodes = create_anchor_nodes(companies)

    # 3. Load existing Organization nodes
    nodes_path = Path(args.graph_dir) / "nodes.json"
    if not nodes_path.exists():
        logger.error("nodes.json not found in %s.", args.graph_dir)
        sys.exit(1)

    with open(nodes_path, encoding="utf-8") as f:
        all_nodes = json.load(f)

    org_nodes = [n for n in all_nodes if n.get("_class") == "Organization"]
    logger.info("Loaded %d Organization nodes from graph.", len(org_nodes))

    # 4. Trigram matching
    edges, unmatched = match_anchors_to_orgs(
        anchor_nodes, org_nodes, threshold=args.threshold,
    )

    # 5. Fallback matching (optional)
    if unmatched and not args.no_fallback:
        logger.info("Running CompanyMatcher fallback for %d unmatched anchors...", len(unmatched))
        fallback_edges = fallback_matcher_pass(
            unmatched, org_nodes,
            neo4j_uri=args.neo4j_uri,
            neo4j_user=args.neo4j_user,
            neo4j_pwd=args.neo4j_pwd,
        )
        edges.extend(fallback_edges)
    elif unmatched:
        logger.info(
            "%d anchors unmatched (fallback disabled).", len(unmatched),
        )

    # 6. Report
    # Note: Using len(set()) for matched anchors to avoid inflating percentage if 1 anchor matched 5 orgs
    matched_anchor_ids = {e["_src"] for e in edges}
    matched_count = len(matched_anchor_ids)
    total_count = len(anchor_nodes)
    logger.info(
        "Final: %d/%d anchors matched to Organizations (%.1f%%). Generated %d total edges.",
        matched_count, total_count,
        100 * matched_count / total_count if total_count else 0, len(edges)
    )

    # Log unmatched for manual review
    still_unmatched = [n for n in anchor_nodes if n["_id"] not in matched_anchor_ids]
    if still_unmatched:
        logger.info("Unmatched anchors (%d):", len(still_unmatched))
        for n in still_unmatched[:20]:
            logger.info("  - %s (from %s)", n["name"], ", ".join(n["sources"]))
        if len(still_unmatched) > 20:
            logger.info("  ... and %d more.", len(still_unmatched) - 20)

    # 7. Write outputs
    anchor_nodes_path = output_dir / "anchor_nodes.json"
    anchor_edges_path = output_dir / "anchor_edges.json"

    with open(anchor_nodes_path, "w", encoding="utf-8") as f:
        json.dump(anchor_nodes, f, ensure_ascii=False, indent=2)
    logger.info("Wrote %d anchor nodes to %s.", len(anchor_nodes), anchor_nodes_path)

    with open(anchor_edges_path, "w", encoding="utf-8") as f:
        json.dump(edges, f, ensure_ascii=False, indent=2)
    logger.info("Wrote %d REPRESENTS edges to %s.", len(edges), anchor_edges_path)

    # 8. Extend schema
    schema_out = output_dir / "schema_with_anchors.json"
    extend_schema(args.schema, str(schema_out))

    logger.info("Done. Load into Neo4j with:")
    logger.info(
        "  python 5b-load_graph.py --graph-dir %s --schema %s --anchors --clear",
        output_dir, schema_out,
    )


if __name__ == "__main__":
    main()