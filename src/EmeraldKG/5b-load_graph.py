#!/usr/bin/env python3
"""
5b-load_graph.py
----------------
Load EmeraldGraphX (nodes.json / edges.json written by 4b-incremental_merge.py)
into Neo4j, validating every node and edge against the schema. With --anchors,
the Anchor nodes and represents edges written by 8-create_anchor_nodes.py
(anchor_nodes.json / anchor_edges.json in the same directory) are loaded too;
use the extended schema schema_with_anchors.json in that case.

Usage
-----
    python 5b-load_graph.py --graph-dir graph --schema schemas/schema.json --clear
    python 5b-load_graph.py --graph-dir graph --schema graph/schema_with_anchors.json --anchors --clear
"""

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple
from itertools import islice
from collections import defaultdict

from neo4j import GraphDatabase, Driver

_RE_NON_WORD = re.compile(r"[^\w]")

def _cypher_safe(s: str) -> str:
    return _RE_NON_WORD.sub("_", s)

def _sanitize_props(d: dict) -> dict:
    return {_cypher_safe(k): v for k, v in d.items()}

def _normalize_props(props: dict) -> dict:
    normalized = {}
    for k, v in props.items():
        if v is None:
            normalized[k] = ""
        elif isinstance(v, dict):
            normalized[k] = json.dumps(v)
        elif isinstance(v, list):
            if v and isinstance(v[0], dict):
                normalized[k] = json.dumps(v)
            else:
                normalized[k] = v
        else:
            normalized[k] = v
    return normalized

def batched(iterable, n):
    it = iter(iterable)
    while True:
        batch = list(islice(it, n))
        if not batch:
            return
        yield batch

def load_schema(schema_path: Path) -> dict:
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    node_index = {}
    for node_def in schema["nodes"]:
        node_index[node_def["class"]] = {
            "properties": set(node_def.get("properties", [])),
            "identity_keys": node_def.get("identity_keys", [])
        }
    edge_index = {}
    for edge_def in schema["edges"]:
        label = edge_def["label"]
        if label not in edge_index:
            edge_index[label] = []
        edge_index[label].append({
            "source_class": edge_def["source_class"],
            "target_class": edge_def["target_class"]
        })
    
    return {
        "nodes": node_index,
        "edges": edge_index,
        "raw": schema
    }

def ingest_nodes_batch_unwind(nodes: Dict[str, dict], driver: Driver, batch_size: int = 5000):
    by_label = defaultdict(list)
    for node in nodes.values():
        label = node["class"]
        props = _normalize_props(node["properties"])
        props = _sanitize_props(props)
        props["_node_key"] = node["key"]
        by_label[label].append(props)

    total = sum(len(v) for v in by_label.values())
    processed = 0
    print(f"Ingesting {total} nodes grouped by label...")

    with driver.session() as session:
        for label, rows in by_label.items():
            for i in range(0, len(rows), batch_size):
                batch_rows = rows[i : i + batch_size]
                cypher = (
                    f"UNWIND $rows AS r\n"
                    f"MERGE (n:`{label}` {{_node_key: r._node_key}})\n"
                    f"SET n += r"
                )
                def _tx_work(tx):
                    tx.run(cypher, rows=batch_rows)
                session.execute_write(_tx_work)

                processed += len(batch_rows)
                print(f"  Progress: {processed}/{total} nodes", end="\r")

    print(f"\nCreated/merged {processed} nodes")
    return processed

def ingest_edges_batch_unwind(edges: List[dict], driver: Driver, batch_size: int = 5000):
    by_pred = defaultdict(list)
    for e in edges:
        pred = _cypher_safe(e["predicate"])
        by_pred[pred].append({"sub": e["subject_key"], "obj": e["object_key"]})

    total = len(edges)
    processed = 0

    with driver.session() as session:
        for pred, rows in by_pred.items():
            for i in range(0, len(rows), batch_size):
                batch_rows = rows[i : i + batch_size]
                cypher = (
                    "UNWIND $rows AS r\n"
                    "MATCH (a {_node_key: r.sub}), (b {_node_key: r.obj})\n"
                    f"MERGE (a)-[rel:`{pred}`]->(b)\n"
                    "RETURN count(rel) as created"
                )
                def _tx_work(tx):
                    res = tx.run(cypher, rows=batch_rows)
                    return res.single().get("created", 0)
                created = session.execute_write(_tx_work)
                processed += len(batch_rows)
                print(f"  Progress: {processed}/{total} edges", end="\r")

    print(f"\nEdges processed (input count): {total}")
    return total

def validate_node(node: dict, schema: dict) -> Tuple[bool, str]:
    node_class = node.get("_class")
    if not node_class:
        return False, "Missing '_class' field"
    if node_class not in schema["nodes"]:
        return False, f"Unknown node class '{node_class}'"
    return True, ""

def validate_edge(edge: dict, node_classes_map: dict, schema: dict) -> Tuple[bool, str]:
    predicate = edge.get("_label")
    if not predicate:
        return False, "Missing '_label' field"
    
    src_id = edge.get("_src")
    dst_id = edge.get("_dst")
    
    subj_class = node_classes_map.get(src_id)
    obj_class = node_classes_map.get(dst_id)
    
    if not subj_class or not obj_class:
        return False, f"Subject ({src_id}) or object ({dst_id}) not found in valid nodes"
    
    if predicate not in schema["edges"]:
        return False, f"Unknown edge predicate '{predicate}'"
    
    valid_combinations = schema["edges"][predicate]
    is_valid = any(
        combo["source_class"] == subj_class and combo["target_class"] == obj_class
        for combo in valid_combinations
    )
    
    if not is_valid:
        return False, f"Schema mismatch: {subj_class} -[{predicate}]-> {obj_class}"
    
    return True, ""

def process_graph_data(raw_nodes, raw_edges, schema): # Added function definition for context
    nodes = {}
    edges = []
    errors = []
    
    node_classes_map = {} # Needed to validate edge schema (source_class -> target_class)

    # Process nodes first
    for i, node in enumerate(raw_nodes):
        is_valid, error = validate_node(node, schema)
        if not is_valid:
            # You are already doing this perfectly for nodes!
            errors.append(f"Node at index {i} (ID: {node.get('_id', 'unknown')}): {error}")
            continue
        
        node_id = node["_id"]
        node_class = node["_class"]
        
        # Extract properties (everything except _id and _class)
        properties = {k: v for k, v in node.items() if k not in ("_id", "_class")}
        
        nodes[node_id] = {
            "id": node_id,
            "class": node_class,
            "properties": properties,
            "key": node_id
        }
        node_classes_map[node_id] = node_class

    # Process edges
    for i, edge in enumerate(raw_edges):
        is_valid, error = validate_edge(edge, node_classes_map, schema)
        if not is_valid:
            # Update this line to safely grab the edge's defining characteristics
            src = edge.get('_src', 'unknown_src')
            dst = edge.get('_dst', 'unknown_dst')
            label = edge.get('_label', 'unknown_label')
            
            # Or, if your edges actually DO have an '_id' field, just use: edge.get('_id', 'unknown')
            errors.append(f"Edge at index {i} ({src} -[{label}]-> {dst}): {error}")
            continue
        
        edges.append({
            "subject_key": edge["_src"],
            "predicate": edge["_label"],
            "object_key": edge["_dst"]
        })

    return nodes, edges, errors

def clear_database(driver: Driver):
    print("Clearing database...")
    with driver.session() as session:
        session.run("MATCH (n) DETACH DELETE n")
    print("Database cleared")

def setup_indexes(driver: Driver, schema: dict):
    print("\nCreating indexes...")
    with driver.session() as session:
        # Standardize the unique constraint based on _node_key
        try:
            session.run("CREATE INDEX IF NOT EXISTS FOR (n) ON (n._node_key)")
        except Exception:
            pass
    print("Indexes created")

def print_graph_stats(driver: Driver):
    print("\n" + "="*60)
    print("GRAPH STATISTICS")
    print("="*60)
    
    with driver.session() as session:
        result = session.run("MATCH (n) RETURN labels(n)[0] as label, count(n) as count ORDER BY count DESC")
        print("\nNodes by type:")
        for record in result:
            print(f"  {record['label']}: {record['count']}")
        
        result = session.run("MATCH ()-[r]->() RETURN type(r) as rel_type, count(r) as count ORDER BY count DESC")
        print("\nRelationships by type:")
        for record in result:
            print(f"  {record['rel_type']}: {record['count']}")
        
        result = session.run("MATCH (n) RETURN count(n) as node_count")
        node_count = result.single()["node_count"]
        
        result = session.run("MATCH ()-[r]->() RETURN count(r) as edge_count")
        edge_count = result.single()["edge_count"]
        
        print(f"\nTotal: {node_count} nodes, {edge_count} relationships")
    print("="*60)

def main():
    parser = argparse.ArgumentParser(description="Load separate nodes and edges JSON into Neo4j with schema validation")
    parser.add_argument("--graph-dir", type=Path, required=True, help="Directory containing nodes.json and edges.json")
    parser.add_argument("--schema", type=Path, required=True, help="Schema JSON")
    parser.add_argument("--uri", default="bolt://localhost:7687")
    parser.add_argument("--user", default="neo4j")
    parser.add_argument("--pwd", default="emeraldmind")
    parser.add_argument("--clear", action="store_true", help="Clear database before loading")
    parser.add_argument("--batch-size", type=int, default=5000, help="Batch size for node/edge creation (default: 5000)")
    parser.add_argument("--skip-invalid", action="store_true", help="Skip invalid items and continue loading")
    parser.add_argument("--anchors", action="store_true",
                        help="Also load anchor_nodes.json and anchor_edges.json from --graph-dir")
    args = parser.parse_args()

    print(f"Loading graph from directory: {args.graph_dir}")
    print(f"Using schema: {args.schema}")
    print(f"Batch size: {args.batch_size}")
    
    try:
        schema = load_schema(args.schema)
        print(f"Loaded schema with {len(schema['nodes'])} node types and {len(schema['edges'])} edge types")
    except Exception as e:
        print(f"Failed to load schema: {e}")
        return
    
    nodes_file = args.graph_dir / "nodes.json"
    edges_file = args.graph_dir / "edges.json"
    
    print("\nLoading graph files...")
    try:
        # Load Nodes
        nodes_text = nodes_file.read_text(encoding="utf-8")
        try:
            raw_nodes = json.loads(nodes_text)
        except json.JSONDecodeError as e:
            if "Extra data" in str(e):
                raw_nodes = [json.loads(line) for line in nodes_text.strip().split('\n') if line.strip()]
            else:
                raise e
        print(f"Loaded {len(raw_nodes)} nodes from file")

        # Load Edges
        edges_text = edges_file.read_text(encoding="utf-8")
        try:
            raw_edges = json.loads(edges_text)
        except json.JSONDecodeError as e:
            if "Extra data" in str(e):
                raw_edges = [json.loads(line) for line in edges_text.strip().split('\n') if line.strip()]
            else:
                raise e
        print(f"Loaded {len(raw_edges)} edges from file")

        if args.anchors:
            raw_nodes += json.loads((args.graph_dir / "anchor_nodes.json").read_text(encoding="utf-8"))
            raw_edges += json.loads((args.graph_dir / "anchor_edges.json").read_text(encoding="utf-8"))
            print(f"Added Anchor nodes and edges: {len(raw_nodes)} nodes, {len(raw_edges)} edges in total")

    except Exception as e:
        print(f"Failed to load graph data files. Make sure nodes.json and edges.json exist and are valid: {e}")
        return
    
    print("\nValidating and processing data...")
    nodes, edges, errors = process_graph_data(raw_nodes, raw_edges, schema)
    
    print(f"\nValidation results:")
    print(f"  Valid nodes: {len(nodes)}")
    print(f"  Valid edges: {len(edges)}")
    print(f"  Total errors caught: {len(errors)}")
    
    if errors:
        print(f"\nValidation errors ({len(errors)}):")
        for error in errors:
            print(f"  • {error}")
        if len(errors) > 10:
            print(f"  ... and {len(errors) - 10} more")
        
        if not args.skip_invalid:
            print("\nValidation failed. Use --skip-invalid to load valid items only.")
            return
    
    if not nodes:
        print("\nNo valid nodes to ingest.")
        return
    
    print(f"\nConnecting to Neo4j at {args.uri}...")
    try:
        driver = GraphDatabase.driver(args.uri, auth=(args.user, args.pwd))
        driver.verify_connectivity()
        print("Connected to Neo4j")
    except Exception as e:
        print(f"Failed to connect to Neo4j: {e}")
        return
    
    try:
        if args.clear:
            clear_database(driver)
        
        setup_indexes(driver, schema)
        print(f"\nIngesting {len(nodes)} nodes...")
        ingest_nodes_batch_unwind(nodes, driver, args.batch_size)
        print(f"\nIngesting {len(edges)} edges...")
        ingest_edges_batch_unwind(edges, driver, args.batch_size)
        print_graph_stats(driver)
        print("\nGraph successfully loaded into Neo4j")
        
    except Exception as e:
        print(f"\nError during ingestion: {e}")
        import traceback
        traceback.print_exc()
    finally:
        driver.close()

if __name__ == "__main__":
    main()