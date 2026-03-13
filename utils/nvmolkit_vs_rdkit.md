# nvMolKit vs RDKit Pose Correction in KarmaDock

## Scope
This note compares two post-processing paths in `utils/ligand_docking.py`:
- `--use_nvmolkit True`: nvMolKit-accelerated correction (`nv_correct_pos`)
- `--use_nvmolkit False`: original RDKit-based correction (`correct_pos`)

The comparison focuses on end-to-end docking throughput under the same model/data settings.

## Environment
- Base container: nvMolKit dev Dockerfile reference: `https://github.com/NVIDIA-Digital-Bio/nvMolKit/blob/v0.1.0/admin/Dockerfile.dev`
- nvMolKit version: `v4.0.0`
- Conda environment: `nvmolkit_dev_py312`
- Project: KarmaDock installed inside the container environment

## Benchmark Protocol
Keep all arguments fixed except `--use_nvmolkit`.

- Dataset: `/root/KarmaDock/pdbbind_graph`
- Model: `/root/KarmaDock/trained_models/karmadock_screening.pkl`
- Batch size: `256`
- Seed: `2023`
- Docking/scoring/correction: all enabled

## Commands
### 1. nvMolKit path
```bash
python -u ligand_docking.py \
	--graph_file_dir /root/KarmaDock/pdbbind_graph \
	--model_file /root/KarmaDock/trained_models/karmadock_screening.pkl \
	--out_dir /root/KarmaDock/pdbbind_result \
	--docking True \
	--scoring True \
	--correct True \
	--batch_size 256 \
	--random_seed 2023 \
	--use_nvmolkit True
```

Result snapshot:
![nvMolKit result](image.png)

### 2. RDKit path (baseline)
```bash
python -u ligand_docking.py \
	--graph_file_dir /root/KarmaDock/pdbbind_graph \
	--model_file /root/KarmaDock/trained_models/karmadock_screening.pkl \
	--out_dir /root/KarmaDock/pdbbind_result \
	--docking True \
	--scoring True \
	--correct True \
	--batch_size 256 \
	--random_seed 2023 \
	--use_nvmolkit False
```

Result snapshot:
![RDKit result](image-1.png)

## Result Summary
At `batch_size=256`, replacing RDKit correction with nvMolKit MMFF correction yields about **10% higher inference throughput** in this setup.

## Interpretation
- Speedup comes from the correction stage, not model forward itself.
- Gains are workload- and hardware-dependent; absolute numbers may vary.

## Reproducibility Notes
- Use the same container image, GPU type, and conda env.
- Keep input graph set and model checkpoint identical.
- Run multiple trials and report mean throughput for stable comparison.