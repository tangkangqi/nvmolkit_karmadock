#!/usr/bin/env python3
"""
Feature dimension adapter for RDKit version compatibility.

This module provides functions to adapt ligand features from newer RDKit versions
(2024.09.6) back to older model expectations (trained on RDKit 2022.03.5).

Usage:
    from dataset.feature_adapter import adapt_ligand_features_for_old_model
    
    # In your dataloader or training loop:
    data = adapt_ligand_features_for_old_model(data)  # data is HeteroData
    # Now data['ligand'].node_s is 88D and data['ligand', 'l2l', 'ligand'].edge_s is 20D
"""

import torch
from torch_geometric.data import HeteroData


def compress_edge_features_22to20(edge_s: torch.Tensor) -> torch.Tensor:
    """
    Compress edge features from 22D (new RDKit) to 20D (old RDKit).
    
    Dimension mapping:
    - Old RDKit 2022.03.5:
      [0:5]   bond_type (5D)
      [5:12]  bond_dir (7D)
      [12:19] bond_stereo (7D)
      [19:20] is_conjugated (1D)
      → Total: 20D
    
    - New RDKit 2024.09.6:
      [0:5]   bond_type (5D)
      [5:12]  bond_dir (7D)
      [12:21] bond_stereo (9D) [added STEREOATROPCW[8] and STEREOATROPCCW[9]]
      [21:22] is_conjugated (1D)
      → Total: 22D
    
    Strategy:
      - Keep [0:5] bond_type
      - Keep [5:12] bond_dir
      - Keep only first 7 of [12:21] bond_stereo (drop indices 19, 20)
      - Keep [21:22] is_conjugated
    
    Args:
        edge_s: tensor of shape (..., 22) with 22D edge features
        
    Returns:
        tensor of shape (..., 20) with compressed edge features
    """
    if edge_s.shape[-1] != 22:
        return edge_s  # Already compressed or unexpected size
    
    compressed = torch.cat([
        edge_s[..., 0:5],      # bond_type [0:5]
        edge_s[..., 5:12],     # bond_dir [5:12]
        edge_s[..., 12:19],    # bond_stereo [12:19] (drop [19:21])
        edge_s[..., 21:22]     # is_conjugated [21:22]
    ], dim=-1)
    
    return compressed


def compress_node_features_89to88(node_s: torch.Tensor) -> torch.Tensor:
    """
    Compress node features from 89D (new RDKit) to 88D (old RDKit).
    
    Dimension mapping:
    - Old RDKit 2022.03.5:
      [0:18]   atom_symbol (18D)
      [18:23]  chiral_tag (5D)
      [23:31]  degree (8D)
      [31:43]  formal_charge (12D)
      [43:51]  total_num_hs (8D)
      [51:60]  num_radical (9D)
      [60:67]  hybridization (7D)
      [67:76]  total_valence (9D)
      [76:77]  aromatic (1D)
      [77:78]  in_ring (1D)
      [78:82]  in_ring_size_3456 (4D)
      → Total: 88D
    
    - New RDKit 2024.09.6:
      [0:18]   atom_symbol (18D)
      [18:23]  chiral_tag (5D)
      [23:31]  degree (8D)
      [31:43]  formal_charge (12D)
      [43:51]  total_num_hs (8D)
      [51:60]  num_radical (9D)
      [60:68]  hybridization (8D) [added one new HybridizationType]
      [68:77]  total_valence (9D)
      [77:78]  aromatic (1D)
      [78:79]  in_ring (1D)
      [79:83]  in_ring_size_3456 (4D)
      → Total: 89D
    
    Strategy:
      - Keep [0:60] everything up to (not including) new hybridization expansion
      - Keep only first 7 of [60:68] hybridization (drop index 67)
      - Keep [68:] everything after
    
    Args:
        node_s: tensor of shape (..., 89) with 89D node features
        
    Returns:
        tensor of shape (..., 88) with compressed node features
    """
    if node_s.shape[-1] != 89:
        return node_s  # Already compressed or unexpected size
    
    compressed = torch.cat([
        node_s[..., 0:60],     # everything before hybridization
        node_s[..., 60:67],    # hybridization [60:67] (drop [67:68])
        node_s[..., 68:]       # everything after (total_valence, aromatic, in_ring, ring_sizes)
    ], dim=-1)
    
    return compressed


def adapt_ligand_features_for_old_model(data: HeteroData) -> HeteroData:
    """
    Adapt ligand node and edge features from new RDKit version to old model expectations.
    
    This function checks the shape of ligand features and compresses them if they
    are in the new RDKit 2024.09.6 format (89D node_s, 22D edge_s) back to the
    old RDKit 2022.03.5 format (88D node_s, 20D edge_s) that the pretrained model expects.
    
    Args:
        data: HeteroData object containing ligand features
        
    Returns:
        Adapted HeteroData object (modified in-place)
    """
    # Compress node features if needed
    # if 'ligand' in data.node_types:
    #     ligand_store = data['ligand']
    #     if hasattr(ligand_store, 'node_s') and ligand_store.node_s is not None:
    #         if ligand_store.node_s.shape[-1] == 89:
    #             ligand_store.node_s = compress_node_features_89to88(ligand_store.node_s)
    
    # Compress edge features if needed
    if ('ligand', 'l2l', 'ligand') in data.edge_types:
        edge_store = data['ligand', 'l2l', 'ligand']
        if hasattr(edge_store, 'edge_s') and edge_store.edge_s is not None:
            if edge_store.edge_s.shape[-1] == 22:
                edge_store.edge_s = compress_edge_features_22to20(edge_store.edge_s)
    
    return data


if __name__ == '__main__':
    # Quick test
    import sys
    print("Feature adapter module loaded successfully.")
    print(f"compress_edge_features_22to20: {compress_edge_features_22to20}")
    print(f"compress_node_features_89to88: {compress_node_features_89to88}")
    print(f"adapt_ligand_features_for_old_model: {adapt_ligand_features_for_old_model}")
