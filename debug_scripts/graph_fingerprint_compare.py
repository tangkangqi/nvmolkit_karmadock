#!/usr/bin/env python
"""Generate and compare deterministic fingerprints for serialized graph files.

Usage:
  1) In host env:
     python graph_fingerprint_compare.py dump --graph-dir ./pdbbind_graph --out host_fp.json

  2) In container env:
     python graph_fingerprint_compare.py dump --graph-dir ./docker_pdbbind_graph --out container_fp.json

  3) In any env:
     python graph_fingerprint_compare.py compare --left host_fp.json --right container_fp.json
"""

import argparse
import hashlib
import json
import os
from typing import Dict, List

import torch
from joblib import load


def _tensor_sha256(tensor: torch.Tensor) -> str:
    # Hash tensor metadata + bytes to avoid accidental collisions across dtype/shape.
    cpu = tensor.detach().cpu().contiguous()
    h = hashlib.sha256()
    h.update(str(cpu.dtype).encode("utf-8"))
    h.update(str(tuple(cpu.shape)).encode("utf-8"))
    h.update(cpu.numpy().tobytes())
    return h.hexdigest()


def _tensor_stats(tensor: torch.Tensor) -> Dict[str, float]:
    cpu = tensor.detach().cpu().contiguous()
    if cpu.numel() == 0:
        return {"numel": 0, "mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
    if not torch.is_floating_point(cpu):
        c = cpu.to(torch.float64)
    else:
        c = cpu.to(torch.float64)
    return {
        "numel": int(c.numel()),
        "mean": float(c.mean().item()),
        "std": float(c.std(unbiased=False).item()),
        "min": float(c.min().item()),
        "max": float(c.max().item()),
    }


def _graph_fingerprint(obj) -> Dict[str, Dict[str, object]]:
    fp: Dict[str, Dict[str, object]] = {}

    def _iter_keys(maybe_store):
        keys_attr = getattr(maybe_store, "keys")
        return list(keys_attr() if callable(keys_attr) else keys_attr)

    # Global keys in HeteroData (e.g., pocket_center, sym_index, pdb_id)
    for key in sorted(_iter_keys(obj)):
        value = obj[key]
        name = f"global::{key}"
        if torch.is_tensor(value):
            item: Dict[str, object] = {
                "kind": "tensor",
                "dtype": str(value.dtype),
                "shape": list(value.shape),
                "sha256": _tensor_sha256(value),
            }
            if torch.is_floating_point(value):
                item["stats"] = _tensor_stats(value)
            fp[name] = item
        else:
            fp[name] = {
                "kind": "object",
                "repr": str(type(value)),
                "sha256": hashlib.sha256(str(value).encode("utf-8")).hexdigest(),
            }

    # Node stores
    for ntype in sorted(obj.node_types):
        store = obj[ntype]
        for key in sorted(_iter_keys(store)):
            value = store[key]
            name = f"node::{ntype}::{key}"
            if torch.is_tensor(value):
                item = {
                    "kind": "tensor",
                    "dtype": str(value.dtype),
                    "shape": list(value.shape),
                    "sha256": _tensor_sha256(value),
                }
                if torch.is_floating_point(value):
                    item["stats"] = _tensor_stats(value)
                fp[name] = item
            else:
                fp[name] = {
                    "kind": "object",
                    "repr": str(type(value)),
                    "sha256": hashlib.sha256(str(value).encode("utf-8")).hexdigest(),
                }

    # Edge stores
    for etype in sorted(obj.edge_types):
        store = obj[etype]
        for key in sorted(_iter_keys(store)):
            value = store[key]
            name = f"edge::{etype}::{key}"
            if torch.is_tensor(value):
                item = {
                    "kind": "tensor",
                    "dtype": str(value.dtype),
                    "shape": list(value.shape),
                    "sha256": _tensor_sha256(value),
                }
                if torch.is_floating_point(value):
                    item["stats"] = _tensor_stats(value)
                fp[name] = item
            else:
                fp[name] = {
                    "kind": "object",
                    "repr": str(type(value)),
                    "sha256": hashlib.sha256(str(value).encode("utf-8")).hexdigest(),
                }

    return fp


def dump_fingerprints(graph_dir: str, out_file: str) -> None:
    files = sorted(
        f for f in os.listdir(graph_dir) if f.endswith(".dgl") and os.path.isfile(os.path.join(graph_dir, f))
    )

    result = {
        "graph_dir": graph_dir,
        "count": len(files),
        "items": {},
        "errors": {},
    }

    for name in files:
        path = os.path.join(graph_dir, name)
        try:
            obj = load(path)
            result["items"][name] = _graph_fingerprint(obj)
        except Exception as exc:
            result["errors"][name] = repr(exc)

    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, sort_keys=True)

    print(f"Wrote: {out_file}")
    print(f"Total files: {result['count']}")
    print(f"Loaded: {len(result['items'])}")
    print(f"Errors: {len(result['errors'])}")


def compare_fingerprints(
    left_file: str,
    right_file: str,
    ignore_keys: List[str],
    float_stat_atol: float,
) -> None:
    def normalize_entry(v):
        if isinstance(v, dict):
            return v
        # Backward compatibility with old dump format: key -> sha256 string.
        return {"kind": "legacy-hash", "sha256": str(v)}

    with open(left_file, "r", encoding="utf-8") as f:
        left = json.load(f)
    with open(right_file, "r", encoding="utf-8") as f:
        right = json.load(f)

    left_names = set(left.get("items", {}).keys())
    right_names = set(right.get("items", {}).keys())
    common = sorted(left_names & right_names)
    left_only = sorted(left_names - right_names)
    right_only = sorted(right_names - left_names)

    print(f"Left loaded: {len(left_names)}")
    print(f"Right loaded: {len(right_names)}")
    print(f"Common: {len(common)}")
    print(f"Left only: {len(left_only)}")
    print(f"Right only: {len(right_only)}")

    mismatch_files: List[str] = []
    mismatch_details: Dict[str, List[str]] = {}
    total_key_mismatch = 0
    total_shape_or_dtype_mismatch = 0
    total_float_stat_mismatch = 0
    total_value_hash_mismatch = 0

    for name in common:
        lfp = left["items"][name]
        rfp = right["items"][name]
        lkeys = set(k for k in lfp.keys() if k not in ignore_keys)
        rkeys = set(k for k in rfp.keys() if k not in ignore_keys)
        bad = []

        if lkeys != rkeys:
            if lkeys - rkeys:
                bad.append(f"missing in right keys: {sorted(lkeys - rkeys)}")
            if rkeys - lkeys:
                bad.append(f"missing in left keys: {sorted(rkeys - lkeys)}")
            total_key_mismatch += 1

        for k in sorted(lkeys & rkeys):
            lv = normalize_entry(lfp[k])
            rv = normalize_entry(rfp[k])

            if lv.get("kind") != rv.get("kind"):
                bad.append(f"{k} [kind mismatch: {lv.get('kind')} vs {rv.get('kind')}]")
                total_shape_or_dtype_mismatch += 1
                continue

            if lv.get("kind") == "tensor":
                if lv.get("dtype") != rv.get("dtype") or lv.get("shape") != rv.get("shape"):
                    bad.append(
                        f"{k} [dtype/shape mismatch: {lv.get('dtype')},{lv.get('shape')} vs {rv.get('dtype')},{rv.get('shape')}]"
                    )
                    total_shape_or_dtype_mismatch += 1
                    continue

                lstats = lv.get("stats")
                rstats = rv.get("stats")
                if lstats is not None and rstats is not None:
                    stat_bad = False
                    for stat_name in ["mean", "std", "min", "max"]:
                        if abs(float(lstats[stat_name]) - float(rstats[stat_name])) > float_stat_atol:
                            stat_bad = True
                            break
                    if stat_bad:
                        bad.append(k)
                        total_float_stat_mismatch += 1
                else:
                    if lv.get("sha256") != rv.get("sha256"):
                        bad.append(k)
                        total_value_hash_mismatch += 1
            else:
                if lv.get("sha256") != rv.get("sha256"):
                    bad.append(k)
                    total_value_hash_mismatch += 1

        if bad:
            mismatch_files.append(name)
            mismatch_details[name] = bad

    print(f"Matched files: {len(common) - len(mismatch_files)}")
    print(f"Mismatched files: {len(mismatch_files)}")
    print(f"Ignored keys: {ignore_keys}")
    print(f"Float stat atol: {float_stat_atol}")
    print("Breakdown:")
    print(f"  key set mismatches: {total_key_mismatch}")
    print(f"  shape/dtype mismatches: {total_shape_or_dtype_mismatch}")
    print(f"  float-stat mismatches: {total_float_stat_mismatch}")
    print(f"  hash mismatches: {total_value_hash_mismatch}")

    if mismatch_files:
        print("\nFirst 10 mismatches:")
        for name in mismatch_files[:10]:
            print(f"- {name}")
            for item in mismatch_details[name][:5]:
                print(f"  * {item}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fingerprint and compare .dgl graph files")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_dump = sub.add_parser("dump", help="Dump fingerprints for a graph directory")
    p_dump.add_argument("--graph-dir", required=True, help="Directory containing .dgl files")
    p_dump.add_argument("--out", required=True, help="Output JSON file")

    p_cmp = sub.add_parser("compare", help="Compare two fingerprint JSON files")
    p_cmp.add_argument("--left", required=True, help="Left JSON")
    p_cmp.add_argument("--right", required=True, help="Right JSON")
    p_cmp.add_argument(
        "--ignore-key",
        action="append",
        default=["node::ligand::mol"],
        help="Key to ignore in comparison. Can be specified multiple times.",
    )
    p_cmp.add_argument(
        "--float-stat-atol",
        type=float,
        default=1e-5,
        help="Absolute tolerance for float tensor summary stats.",
    )

    args = parser.parse_args()

    if args.cmd == "dump":
        dump_fingerprints(args.graph_dir, args.out)
    elif args.cmd == "compare":
        compare_fingerprints(args.left, args.right, args.ignore_key, args.float_stat_atol)


if __name__ == "__main__":
    main()
