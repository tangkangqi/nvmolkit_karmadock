# 如何使用特征维度适配器（无需修改原代码）

## 方案概述

已为你生成了两个文件：
- **`dataset/feature_adapter.py`** - 实际的压缩函数
- **`FEATURE_DIMENSION_ADAPTER.md`** - 详细原理说明

这个方案**不改任何原有代码**，只在加载数据时插入一行调用。

---

## 使用方式 A：快速修补（如果你用 DataLoader）

编辑你的 dataloader 脚本或 collate_fn，在返回 data 前调用适配：

```python
from dataset.feature_adapter import adapt_ligand_features_for_old_model

# 你现在的代码可能长这样：
def collate_fn(batch):
    # ... 现有逻辑 ...
    return batch

# 改成：
def collate_fn(batch):
    # ... 现有逻辑 ...
    batch = [adapt_ligand_features_for_old_model(item) for item in batch]
    return batch
```

---

## 使用方式 B：直接在推理脚本中

比如你的 `utils/ligand_docking.py` 第 125 行附近，在调用 model 前：

```python
from dataset.feature_adapter import adapt_ligand_features_for_old_model

# 原始代码：
# data = next(iter(loader))
# pos_pred, mdn_score = model.module.ligand_docking(data, ...)

# 改成：
# data = next(iter(loader))
data = adapt_ligand_features_for_old_model(data)  # ← 加这一行
pos_pred, mdn_score = model.module.ligand_docking(data, ...)
```

---

## 使用方式 C：在 Dataset.__getitem__ 后

如果你有自己的 Dataset 类，可以在返回 data 前调用：

```python
from dataset.feature_adapter import adapt_ligand_features_for_old_model

class MyDataset(Dataset):
    def __getitem__(self, idx):
        data = load(...)  # your existing logic
        data = adapt_ligand_features_for_old_model(data)  # ← 加这一行
        return data
```

---

## 验证方式

运行后，检查 shape 是否恢复为 88 和 20：

```python
from dataset.feature_adapter import adapt_ligand_features_for_old_model
from joblib import load

data = load('./docker_pdbbind_graph/1a30.dgl')
print("Before:", data['ligand'].node_s.shape, data['ligand', 'l2l', 'ligand'].edge_s.shape)

data = adapt_ligand_features_for_old_model(data)
print("After:", data['ligand'].node_s.shape, data['ligand', 'l2l', 'ligand'].edge_s.shape)

# 预期输出：
# Before: torch.Size([26, 89]) torch.Size([650, 22])
# After: torch.Size([26, 88]) torch.Size([650, 20])
```

---

## 核心特点

✅ **无侵入**：不改现有代码，只在数据加载时插入一行  
✅ **幂等**：如果数据已经是旧维度，会直接跳过  
✅ **可逆**：压缩是确定性的、非随机的  
❌ **信息有损**：新增的 RDKit 特征维度被丢弃（仅用于模型兼容性）  

---

## 何时需要本方案

- ✓ 你要继续用旧的预训练权重
- ✓ 你用新环境（RDKit 2024.09.6）生成的新图
- ✓ 你不想重新生成全套图

何时不推荐：
- 如果你要训练新模型，最好统一 RDKit 版本并用新维度原生训练
- 如果模型本身已更新以支持新维度，就不需要这个适配

---

## 问题排查

**Q：还是报错 `mat1 and mat2 shapes cannot be multiplied (1544x89 and 88x128)`？**  
A：说明没有成功调用适配函数。检查：
   1. 是否 import 了 `adapt_ligand_features_for_old_model`？
   2. 是否在加载数据后、送入模型前调用了它？
   3. 数据是从 `docker_pdbbind_graph` 加载的吗？

**Q：如果输入数据已经是旧维度（88, 20），会出问题吗？**  
A：不会。适配函数会检查 shape，如果已经是目标维度就跳过。

**Q：能不能只压缩 node_s 或只压缩 edge_s？**  
A：可以。直接调用 `compress_node_features_89to88()` 或 `compress_edge_features_22to20()` 即可，都是独立函数。

