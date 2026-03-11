#!/usr/bin/env python
"""
对比两个 pdbbind_graph 目录中的图数据是否一致
"""

import os
import random
import glob

import torch
from joblib import load

def load_graph_file(filepath):
    """加载图数据文件（.dgl 扩展名，实际为 joblib 序列化）"""
    try:
        return load(filepath)
    except Exception as e:
        print(f"Error loading {filepath}: {e}")
        return None

def compare_tensors(tensor1, tensor2, name, tolerance=1e-6):
    """比较两个张量是否相等"""
    if tensor1 is None or tensor2 is None:
        return f"{name}: One is None"
    
    if tensor1.shape != tensor2.shape:
        return f"{name}: Shape mismatch - {tensor1.shape} vs {tensor2.shape}"
    
    if tensor1.dtype != tensor2.dtype:
        return f"{name}: Dtype mismatch - {tensor1.dtype} vs {tensor2.dtype}"
    
    # 对于浮点数，使用容差比较
    if tensor1.dtype in [torch.float32, torch.float64]:
        if torch.allclose(tensor1, tensor2, atol=tolerance):
            return f"{name}: ✓ Match (shape={tensor1.shape})"
        else:
            diff = torch.abs(tensor1 - tensor2)
            max_diff = diff.max().item()
            mean_diff = diff.mean().item()
            return f"{name}: ✗ Values differ (max_diff={max_diff:.6f}, mean_diff={mean_diff:.6f})"
    else:
        if torch.equal(tensor1, tensor2):
            return f"{name}: ✓ Match (shape={tensor1.shape})"
        else:
            return f"{name}: ✗ Values differ"

def compare_graph_data(data1, data2, pdb_id):
    """比较两个 PyG HeteroData 对象"""
    print(f"\n{'='*70}")
    print(f"Comparing: {pdb_id}")
    print('='*70)

    results = []

    print(f"Host: {type(data1).__name__}")
    print(f"Container: {type(data2).__name__}")

    # 比较顶层属性（例如 pocket_center, sym_index, pdb_id 等）
    global_ok = True
    keys1 = set(data1.keys())
    keys2 = set(data2.keys())
    if keys1 != keys2:
        missing_in_container = sorted(keys1 - keys2)
        missing_in_host = sorted(keys2 - keys1)
        if missing_in_container:
            results.append(f"Global keys: ✗ Missing in container: {missing_in_container}")
        if missing_in_host:
            results.append(f"Global keys: ✗ Missing in host: {missing_in_host}")
        global_ok = False

    for key in sorted(keys1 & keys2):
        value1 = data1[key]
        value2 = data2[key]
        if torch.is_tensor(value1) and torch.is_tensor(value2):
            msg = compare_tensors(value1, value2, f"Global '{key}'")
            results.append(msg)
            if "✗" in msg:
                global_ok = False
        else:
            same = value1 == value2
            if same:
                results.append(f"Global '{key}': ✓ Match")
            else:
                results.append(f"Global '{key}': ✗ Values differ ({value1} vs {value2})")
                global_ok = False

    node_ok = True
    node_types1 = set(data1.node_types)
    node_types2 = set(data2.node_types)
    if node_types1 != node_types2:
        results.append(f"Node types: ✗ Differ ({sorted(node_types1)} vs {sorted(node_types2)})")
        node_ok = False
    else:
        results.append(f"Node types: ✓ Match ({sorted(node_types1)})")
        for ntype in sorted(node_types1):
            store1 = data1[ntype]
            store2 = data2[ntype]
            store_keys1 = set(store1.keys())
            store_keys2 = set(store2.keys())
            if store_keys1 != store_keys2:
                results.append(
                    f"Node store '{ntype}' keys: ✗ Differ ({sorted(store_keys1)} vs {sorted(store_keys2)})"
                )
                node_ok = False
                continue
            for key in sorted(store_keys1):
                tensor1 = store1[key]
                tensor2 = store2[key]
                msg = compare_tensors(tensor1, tensor2, f"Node '{ntype}' feature '{key}'")
                results.append(msg)
                if "✗" in msg:
                    node_ok = False

    edge_ok = True
    edge_types1 = set(data1.edge_types)
    edge_types2 = set(data2.edge_types)
    if edge_types1 != edge_types2:
        results.append(f"Edge types: ✗ Differ ({sorted(edge_types1)} vs {sorted(edge_types2)})")
        edge_ok = False
    else:
        results.append(f"Edge types: ✓ Match ({sorted(edge_types1)})")
        for etype in sorted(edge_types1):
            store1 = data1[etype]
            store2 = data2[etype]
            store_keys1 = set(store1.keys())
            store_keys2 = set(store2.keys())
            if store_keys1 != store_keys2:
                results.append(
                    f"Edge store '{etype}' keys: ✗ Differ ({sorted(store_keys1)} vs {sorted(store_keys2)})"
                )
                edge_ok = False
                continue
            for key in sorted(store_keys1):
                tensor1 = store1[key]
                tensor2 = store2[key]
                msg = compare_tensors(tensor1, tensor2, f"Edge '{etype}' feature '{key}'")
                results.append(msg)
                if "✗" in msg:
                    edge_ok = False

    for result in results:
        print(result)

    return global_ok and node_ok and edge_ok

def main():
    # 检查两个目录是否存在
    dir1 = "./pdbbind_graph"
    dir2 = "./docker_pdbbind_graph"
    
    print(f"Looking for directories:")
    print(f"  Host:      {dir1}")
    print(f"  Container: {dir2}")
    
    if not os.path.exists(dir1):
        print(f"✗ {dir1} does not exist")
        dir1_exists = False
    else:
        print(f"✓ {dir1} exists")
        dir1_exists = True
    
    if not os.path.exists(dir2):
        print(f"✗ {dir2} does not exist")
        dir2_exists = False
    else:
        print(f"✓ {dir2} exists")
        dir2_exists = True
    
    if not (dir1_exists and dir2_exists):
        print("\n❌ Both directories must exist for comparison!")
        return
    
    # 获取两个目录中的所有 .dgl 文件
    files1 = set(os.path.basename(f) for f in glob.glob(f"{dir1}/**/*.dgl", recursive=True))
    files2 = set(os.path.basename(f) for f in glob.glob(f"{dir2}/**/*.dgl", recursive=True))
    
    print(f"\n📊 File Statistics:")
    print(f"  Host graphs:      {len(files1)}")
    print(f"  Container graphs: {len(files2)}")
    
    # 找到共同的文件
    common_files = sorted(files1 & files2)
    only_in_host = sorted(files1 - files2)
    only_in_container = sorted(files2 - files1)
    
    if only_in_host:
        print(f"\n⚠️  Only in host ({len(only_in_host)}): {only_in_host[:5]}...")
    if only_in_container:
        print(f"⚠️  Only in container ({len(only_in_container)}): {only_in_container[:5]}...")
    
    if not common_files:
        print("❌ No common files found!")
        return
    
    print(f"\n✓ Common files to compare: {len(common_files)}")
    
    # 采样对比（前5个 + 随机5个）
    sample_indices = [0, 1, 2, 3, 4] if len(common_files) >= 5 else list(range(len(common_files)))
    
    if len(common_files) > 5:
        sample_indices += random.sample(range(5, len(common_files)), min(5, len(common_files) - 5))
    
    sample_files = [common_files[i] for i in sorted(set(sample_indices)) if i < len(common_files)]
    
    print(f"\n🔍 Sampling {len(sample_files)} files for detailed comparison...")
    
    match_count = 0
    mismatch_count = 0
    compared_count = 0
    skipped_count = 0
    
    for filename in sample_files:
        # 提取 PDB ID
        pdb_id = filename.replace('.dgl', '').replace('_graph_data', '')
        
        # 查找完整路径
        path1 = None
        path2 = None
        
        for root, dirs, files in os.walk(dir1):
            if filename in files:
                path1 = os.path.join(root, filename)
                break
        
        for root, dirs, files in os.walk(dir2):
            if filename in files:
                path2 = os.path.join(root, filename)
                break
        
        if not path1 or not path2:
            print(f"Skip {filename}: missing path in one directory")
            skipped_count += 1
            continue

        data1 = load_graph_file(path1)
        data2 = load_graph_file(path2)

        if data1 is None or data2 is None:
            print(f"Skip {filename}: load failed")
            skipped_count += 1
            continue

        compared_count += 1
        is_match = compare_graph_data(data1, data2, pdb_id)
        if is_match:
            match_count += 1
        else:
            mismatch_count += 1
    
    # 总结
    print(f"\n{'='*70}")
    print("SUMMARY")
    print('='*70)
    print(f"Sampled: {len(sample_files)}")
    print(f"Compared: {compared_count}")
    print(f"Skipped: {skipped_count}")
    print(f"Matches:  {match_count} ✓")
    print(f"Mismatches: {mismatch_count} ✗")
    
    if compared_count == 0:
        print("\n❌ No valid sample was successfully compared.")
    elif mismatch_count == 0:
        print("\n✅ All sampled graphs are IDENTICAL!")
    else:
        print(f"\n⚠️  {mismatch_count} graphs have differences")

if __name__ == "__main__":
    main()
