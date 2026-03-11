# RDKit 版本特征维度适配规范

## 现象
- **旧环境**（RDKit 2022.03.5）生成的图：`node_s=88`, `edge_s=20`
- **新环境**（RDKit 2024.09.6）生成的图：`node_s=89`, `edge_s=22`
- **旧模型**（用旧环境训练）期望输入：`node_s=88`, `edge_s=20`

## 原因分析

### Edge Feature 维度变化（20 → 22）

**旧版本（RDKit 2022.03.5）bond_default() 组成：**
```
bond_type:    5D  (SINGLE, DOUBLE, TRIPLE, AROMATIC + unknown)
bond_dir:     7D  (len(BondDir.values) = 7)
bond_stereo:  7D  (len(BondStereo.values) = 6，+ 1 unknown = 7，因为 allow_unknown=True)
is_conjugated: 1D
─────────────────
Total:       20D
```

**新版本（RDKit 2024.09.6）bond_default() 组成：**
```
bond_type:    5D  (same)
bond_dir:     7D  (same，BondDir.values 未变)
bond_stereo:  9D  (len(BondStereo.values) = 8，+ 1 unknown = 9，添加了 STEREOATROPCW & STEREOATROPCCW)
is_conjugated: 1D
─────────────────
Total:       22D
```

**压缩策略（22 → 20）：**
- 保留 bond_type: indices [0:5]
- 保留 bond_dir: indices [5:12]
- bond_stereo 从 9D 压到 7D：
  - 保留 [12:19] 前 7 个维度
  - 丢弃 [19:21] 最后 2 个新维度（STEREOATROPCW, STEREOATROPCCW）
- 保留 is_conjugated: index [21]

映射公式：
```python
edge_s_compressed = edge_s.clone()
# 丢弃新增的两个 stereo 通道
edge_s_compressed = torch.cat([
    edge_s[:5],      # bond_type [0:5]
    edge_s[5:12],    # bond_dir [5:12]
    edge_s[12:19],   # bond_stereo [12:19]，保留前 7 维，丢弃新增 2 维
    edge_s[21:22]    # is_conjugated [21]
], dim=-1)
# 结果：5 + 7 + 7 + 1 = 20D
```

---

### Node Feature 维度变化（88 → 89）

**旧版本（RDKit 2022.03.5）atom_default() 组成：**
```
atom_symbol:        18D  (atom_vocab + unknown)
chiral_tag:          5D  (4 values + unknown)
degree:              8D  (7 values + unknown)
formal_charge:      12D  (-5 to +5, 11 values + unknown)
total_num_hs:        8D  (7 values + unknown)
num_radical:         9D  (8 values + unknown)
hybridization:       7D  (len(HybridizationType.values) = 6，+ unknown = 7)
total_valence:       9D  (8 values + unknown)
aromatic:            1D  (bool)
in_ring:             1D  (bool)
in_ring_size_*:      4D  (rings 3-6: [3], [4], [5], [6])
─────────────────────────────
Total:              88D
```

**新版本（RDKit 2024.09.6）atom_default() 组成：**
```
atom_symbol:        18D  (same)
chiral_tag:          5D  (same)
degree:              8D  (same)
formal_charge:      12D  (same)
total_num_hs:        8D  (same)
num_radical:         9D  (same)
hybridization:       8D  (len(HybridizationType.values) = 7，+ unknown = 8)  ← +1
total_valence:       9D  (same)
aromatic:            1D  (same)
in_ring:             1D  (same)
in_ring_size_*:      4D  (same)
─────────────────────────────
Total:              89D
```

**压缩策略（89 → 88）：**
- 保留 atom_symbol: indices [0:18]
- 保留 chiral_tag: indices [18:23]
- 保留 degree: indices [23:31]
- 保留 formal_charge: indices [31:43]
- 保留 total_num_hs: indices [43:51]
- 保留 num_radical: indices [51:60]
- hybridization 从 8D 压到 7D：indices [60:67]，丢弃最后一个新增维度
- 保留 total_valence: indices [68:77]
- 保留后续所有字段：indices [77:89]

映射公式：
```python
node_s_compressed = node_s.clone()
node_s_compressed = torch.cat([
    node_s[:60],     # atom_symbol + chiral_tag + degree + formal_charge + total_num_hs + num_radical [0:60]
    node_s[60:67],   # hybridization [60:67]，从 [60:68] 保留前 7 维
    node_s[68:]      # total_valence + aromatic + in_ring + in_ring_size_* [68:]
], dim=-1)
# 结果：60 + 7 + 22 = 89 - 1 = 88D
```

---

## 使用方式（不改原代码）

在 **dataset/__init__.py** 或 dataloader 的 collate_fn 中，import 并调用适配函数：

```python
from dataset.feature_adapter import adapt_ligand_features_for_old_model

# 在 collate_fn 或 __getitem__ 返回前调用：
data = adapt_ligand_features_for_old_model(data)
```

详见 `dataset/feature_adapter.py`
