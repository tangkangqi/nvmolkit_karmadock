# RDKit 版本对 bond 特征维度的影响 - 对比分析

## 实验设置
**测试分子**: 2xb8_ligand (COc1ccc(C[C@H]2C(=O)[C@@H](O)[C@H](O)C[C@]2(O)C(=O)[O-])cc1)
- 原子数: 22
- 键数: 23

---

## RDKit 2022.03.5 (主机 karmadock 环境)

### Bond 特征向量构成
```
bond_default() = onehot(BondType) + onehot(BondDir) + onehot(BondStereo) + [IsConjugated]
               = 5 + 7 + 7 + 1 = 20 维
```

### BondStereo 枚举值
```
6 个值：0, 1, 2, 3, 4, 5
+ allow_unknown=True → 7 维 (6 值 + 1个unknown槽位)
```

### 示例特征向量 (Bond 1: SINGLE bond, STEREONONE, not conjugated)
```python
Feature vector length: 20
Feature: [1, 0, 0, 0, 0,  |  1, 0, 0, 0, 0, 0, 0,  |  1, 0, 0, 0, 0, 0, 0,  |  0]
         [BondType=SINGLE]  [BondDir=NONE]         [BondStereo=NONE]     [conj]
         ↑                  ↑                       ↑
         5 dims             7 dims                  7 dims
```

---

## RDKit 2024.09.6 (容器 nvmolkit_dev_py312 环境)

### Bond 特征向量构成
```
bond_default() = onehot(BondType) + onehot(BondDir) + onehot(BondStereo) + [IsConjugated]
               = 5 + 7 + 9 + 1 = 22 维
```

### BondStereo 枚举值
```
8 个值：0, 1, 2, 3, 4, 5, 6, 7
+ allow_unknown=True → 9 维 (8 值 + 1个unknown槽位)
```

### 示例特征向量 (Bond 1: SINGLE bond, STEREONONE, not conjugated)
```python
Feature vector length: 22
Feature: [1, 0, 0, 0, 0,  |  1, 0, 0, 0, 0, 0, 0,  |  1, 0, 0, 0, 0, 0, 0, 0, 0,  |  0]
         [BondType=SINGLE]  [BondDir=NONE]         [BondStereo=NONE]           [conj]
         ↑                  ↑                       ↑
         5 dims             7 dims                  9 dims
```

---

## 关键差异汇总

| 项目 | RDKit 2022.03.5 | RDKit 2024.09.6 | 差异 |
|------|-----------------|-----------------|------|
| **BondStereo 枚举值数** | 6 | 8 | **+2** |
| **BondStereo one-hot 维数** (with allow_unknown) | 7 | 9 | **+2** |
| **Bond 总特征维度** | **20** | **22** | **+2** |

---

## RDKit 版本更新的影响

新增的 BondStereo 枚举值代表什么？
- RDKit 2024.09.6 相比 2022.03.5 增加了 2 个新的立体化学状态
- 这两个新值在分子中不常见（当前测试分子中没用到），但在某些特殊分子结构中会出现
- 代码必须动态适应这个差异，才能在两个版本间兼容

---

## 证明修复的有效性

修复方案采用**动态维度检测**：
```python
# 旧的硬编码方式（只适配 2022.03.5）
edge_feature_new = torch.zeros((edge_index_new.size(1), 20))

# 新的动态方式（自动适配任何版本）
edge_feature_dim = edge_feature.size(1)  # 从真实生成的边特征获取维度
edge_feature_new = torch.zeros((edge_index_new.size(1), edge_feature_dim))
```

这样无论 RDKit 生成的特征是 20 维、22 维还是其他维数，代码都能自动适配。

---

## 测试验证结果

✅ **主机 (RDKit 2022.03.5)**: 285/285 个 PDB 成功处理  
✅ **容器 (RDKit 2024.09.6)**: 285/285 个 PDB 成功处理  
✅ **两个环境现在完全兼容**
