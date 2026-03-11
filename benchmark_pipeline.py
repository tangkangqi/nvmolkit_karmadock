#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
KarmaDock Pipeline Benchmark with GPU Acceleration Support
测试整个pipeline的时间分布并支持GPU加速
"""

import time
import os
import sys
import argparse
import subprocess
from pathlib import Path
import json

class PipelineBenchmark:
    def __init__(self, base_dir):
        self.base_dir = Path(base_dir)
        self.results = {}
        
    def run_command(self, cmd, name, use_gpu=False):
        """运行命令并记录时间"""
        print(f"\n{'='*80}")
        print(f"开始: {name}")
        print(f"命令: {cmd}")
        print(f"{'='*80}\n")
        
        start_time = time.time()
        try:
            result = subprocess.run(
                cmd,
                shell=True,
                check=True,
                capture_output=True,
                text=True,
                cwd=str(self.base_dir)
            )
            elapsed = time.time() - start_time
            
            self.results[name] = {
                'status': 'success',
                'time': elapsed,
                'time_str': f"{elapsed:.2f}秒",
                'use_gpu': use_gpu
            }
            
            print(f"\n✓ 完成: {name}")
            print(f"耗时: {elapsed:.2f}秒 ({elapsed/60:.2f}分钟)")
            
            return True, result.stdout
            
        except subprocess.CalledProcessError as e:
            elapsed = time.time() - start_time
            self.results[name] = {
                'status': 'failed',
                'time': elapsed,
                'error': str(e),
                'use_gpu': use_gpu
            }
            print(f"\n✗ 失败: {name}")
            print(f"错误: {e}")
            print(f"输出: {e.stdout}")
            print(f"错误输出: {e.stderr}")
            return False, None
    
    def benchmark_pdbbind(self):
        """基准测试 PDBBind core set"""
        print("\n" + "="*80)
        print("开始 PDBBind Core Set 基准测试")
        print("="*80)
        
        # 1. 生成图数据
        success, _ = self.run_command(
            "python -u utils/generate_graph.py "
            "--complex_file_dir ./pdbbind2020_core_set "
            "--graph_file_dir ./pdbbind_graph",
            "PDBBind-生成图数据"
        )
        if not success:
            return False
        
        # 2. 配体对接
        success, _ = self.run_command(
            "python -u utils/ligand_docking.py "
            "--graph_file_dir ./pdbbind_graph "
            "--model_file ./trained_models/karmadock_screening.pkl "
            "--out_dir ./pdbbind_result "
            "--docking True --scoring True --correct True "
            "--batch_size 64 --random_seed 2023",
            "PDBBind-配体对接"
        )
        
        return success
    
    def benchmark_virtual_screening(self):
        """基准测试虚拟筛选"""
        print("\n" + "="*80)
        print("开始虚拟筛选基准测试")
        print("="*80)
        
        # 1. 生成图数据
        success, _ = self.run_command(
            "python -u utils/virtual_screening_pipeline.py "
            "--mode generate_graph "
            "--ligand_smi ./DEKOIS2/pdk1/active_decoys.smi "
            "--protein_file ./DEKOIS2/pdk1/protein/pdk1_protein.pdb "
            "--crystal_ligand_file ./DEKOIS2/pdk1/protein/pdk1_ligand.mol2 "
            "--graph_dir ./DEKOIS2/pdk1/karmadock_liggraph "
            "--random_seed 2023",
            "虚拟筛选-生成图数据"
        )
        if not success:
            return False
        
        # 2. 执行虚拟筛选
        success, _ = self.run_command(
            "python -u utils/virtual_screening_pipeline.py "
            "--mode vs "
            "--protein_file ./DEKOIS2/pdk1/protein/pdk1_protein.pdb "
            "--crystal_ligand_file ./DEKOIS2/pdk1/protein/pdk1_ligand.mol2 "
            "--graph_dir ./DEKOIS2/pdk1/karmadock_liggraph "
            "--out_dir ./DEKOIS2/pdk1/karmadocked "
            "--score_threshold 50 --batch_size 64 --random_seed 2023 "
            "--out_uncoorected --out_corrected",
            "虚拟筛选-预测与评分"
        )
        
        return success
    
    def print_summary(self):
        """打印时间分布总结"""
        print("\n" + "="*80)
        print("时间分布总结")
        print("="*80)
        
        total_time = 0
        for name, result in self.results.items():
            status_icon = "✓" if result['status'] == 'success' else "✗"
            gpu_tag = " [GPU]" if result.get('use_gpu') else ""
            time_val = result['time']
            total_time += time_val
            
            print(f"{status_icon} {name:40s}{gpu_tag:8s} {time_val:8.2f}秒 ({time_val/60:6.2f}分钟)")
        
        print("-" * 80)
        print(f"{'总耗时':40s}          {total_time:8.2f}秒 ({total_time/60:6.2f}分钟)")
        print("="*80)
        
        # 保存结果到JSON
        result_file = self.base_dir / "benchmark_results.json"
        with open(result_file, 'w', encoding='utf-8') as f:
            json.dump({
                'results': self.results,
                'total_time': total_time,
                'total_time_minutes': total_time / 60
            }, f, indent=2, ensure_ascii=False)
        
        print(f"\n结果已保存到: {result_file}")


def main():
    parser = argparse.ArgumentParser(description='KarmaDock Pipeline Benchmark')
    parser.add_argument('--base-dir', type=str, 
                       default='/home/tkq/Desktop/work/5-healthcare/KarmaDock',
                       help='KarmaDock项目根目录')
    parser.add_argument('--pdbbind', action='store_true',
                       help='运行PDBBind基准测试')
    parser.add_argument('--virtual-screening', action='store_true',
                       help='运行虚拟筛选基准测试')
    parser.add_argument('--all', action='store_true',
                       help='运行所有基准测试')
    
    args = parser.parse_args()
    
    # 如果没有指定任何测试，默认运行所有
    if not (args.pdbbind or args.virtual_screening or args.all):
        args.all = True
    
    benchmark = PipelineBenchmark(args.base_dir)
    
    overall_start = time.time()
    
    if args.all or args.pdbbind:
        benchmark.benchmark_pdbbind()
    
    if args.all or args.virtual_screening:
        benchmark.benchmark_virtual_screening()
    
    overall_time = time.time() - overall_start
    
    print(f"\n总体运行时间: {overall_time:.2f}秒 ({overall_time/60:.2f}分钟)")
    
    benchmark.print_summary()


if __name__ == '__main__':
    main()
