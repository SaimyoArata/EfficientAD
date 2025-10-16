#!/usr/bin/env python
# coding: utf-8

"""
EfficientAD異常検知システム（ディレクトリ構造ベース分類版）
- ディレクトリ名による健康/病気の分類
- healthyディレクトリ → 正常データセット
- diseaseディレクトリ → 異常データセット
"""

import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
import numpy as np
import cv2
from PIL import Image
import os
import glob
import random
from sklearn.metrics import roc_auc_score, precision_recall_curve, roc_curve, auc
from scipy import stats
import matplotlib.pyplot as plt
from tqdm import tqdm
import warnings
import gc
import json
from datetime import datetime
import sys
import csv # CSV出力のために追加
from typing import Dict, Optional, List, Union

warnings.filterwarnings('ignore')

# ===============================
# デフォルト設定
# ===============================
DEFAULT_CONFIG = {
    # 基本設定
    'data_dir': '/workspace/data/chardoney',
    'image_extensions': ['jpg', 'jpeg', 'png', 'JPG', 'JPEG', 'PNG', 'bmp', 'BMP'],
    
    # ディレクトリ分類設定
    'directory_config': {
        'healthy_dirs': ['healthy', 'normal', 'good', 'control', 'negative'],
        'disease_dirs': ['disease', 'diseased', 'abnormal', 'sick', 'infected', 'positive', 'anomaly'],
        'case_sensitive': False,
        'strict_mode': True # Trueの場合、明確に分類できないものは除外
    },
    
    # GPU設定
    'gpu_config': {
        'use_gpus': 'auto',
        'max_gpus': 8,
        'primary_gpu': 0,
        'use_dataparallel': True,
        'max_memory_fraction': 0.9,
        'memory_threshold_gb': 10
    },
    
    # 学習設定
    'training_config': {
        'epochs': 70,
        'base_batch_size': 1,
        'validation_split': 0.2,
        'patch_size': 256,
        'out_channels': 384,
        'learning_rate': 1e-4,
        'weight_decay': 1e-5,
        'patience': 15,
        'auto_batch_size': False
    },
    
    # 保存設定
    'save_config': {
        'model_dir': '/workspace/models',
        'results_dir': '/workspace/results',
        'checkpoint_interval': 5,
        'save_training_plots': True,
        'save_evaluation_plots': True
    },
    
    # 評価設定
    'eval_config': {
        'enable_statistical_tests': True,
        'confidence_level': 0.05,
        'anomaly_threshold_method': 'statistical'
    },
    
    # 予測設定
    'predict_config': {
        'stride_ratio': 0.5,
        'anomaly_threshold': 2.0,
        'visualization': True,
        'save_results': True
    }
}

# ===============================
# GPUマネージャークラス（変更なし）
# ===============================
class GPUManager:
    def __init__(self, config=None):
        self.config = config or DEFAULT_CONFIG['gpu_config']
        self.available_gpus = []
        self.primary_device = None
        self.total_system_gpus = 0
        self.setup_gpus()
    
    def setup_gpus(self):
        """GPU設定の初期化"""
        print("=== GPU設定初期化 ===")
        
        if not torch.cuda.is_available():
            print("CUDA利用不可 - CPUモードで実行")
            self.primary_device = torch.device('cpu')
            return
        
        self.total_system_gpus = torch.cuda.device_count()
        print(f"システム内GPU総数: {self.total_system_gpus}")
        
        self._display_gpu_info()
        self.available_gpus = self._select_gpus()
        
        if not self.available_gpus:
            print("使用可能なGPUがありません - CPU モードで実行")
            self.primary_device = torch.device('cpu')
            return
        
        primary_id = self.config['primary_gpu']
        if primary_id not in self.available_gpus:
            primary_id = self.available_gpus[0]
        
        self.primary_device = torch.device(f'cuda:{primary_id}')
        self._print_configuration_summary()
        self.set_memory_fraction()
        self.clear_memory()
    
    def _display_gpu_info(self):
        """全GPU情報の表示"""
        print(f"\n{'ID':<3} {'名前':<30} {'メモリ':<10} {'利用可否':<8}")
        print("-" * 60)
        
        for i in range(self.total_system_gpus):
            try:
                gpu_name = torch.cuda.get_device_name(i)
                gpu_memory = torch.cuda.get_device_properties(i).total_memory / 1e9
                min_memory = self.config.get('memory_threshold_gb', 8)
                available = "✓" if gpu_memory >= min_memory else "✗(少)"
                print(f"{i:<3} {gpu_name:<30} {gpu_memory:>7.1f}GB {available:<8}")
            except Exception:
                print(f"{i:<3} {'ERROR':<30} {'N/A':<10} {'✗':<8}")
    
    def _select_gpus(self):
        """使用GPUの選択"""
        use_gpus = self.config['use_gpus']
        max_gpus = self.config.get('max_gpus', 16)
        min_memory = self.config.get('memory_threshold_gb', 8)
        
        qualified_gpus = []
        for i in range(self.total_system_gpus):
            try:
                gpu_memory = torch.cuda.get_device_properties(i).total_memory / 1e9
                if gpu_memory >= min_memory:
                    qualified_gpus.append(i)
            except:
                continue
        
        if use_gpus == 'all':
            selected_gpus = qualified_gpus[:max_gpus]
        elif use_gpus == 'auto':
            auto_count = min(4, len(qualified_gpus), max_gpus)
            selected_gpus = qualified_gpus[:auto_count]
        elif isinstance(use_gpus, (list, tuple, range)):
            specified_gpus = list(use_gpus)
            selected_gpus = [gpu for gpu in specified_gpus 
                             if gpu < self.total_system_gpus and gpu in qualified_gpus]
            selected_gpus = selected_gpus[:max_gpus]
        else:
            selected_gpus = [0] if 0 in qualified_gpus else qualified_gpus[:1]
        
        return selected_gpus
    
    def _print_configuration_summary(self):
        """設定サマリー表示"""
        print(f"\n=== GPU設定サマリー ===")
        print(f"使用GPU: {self.available_gpus} ({len(self.available_gpus)}個)")
        print(f"メインGPU: {self.primary_device}")
        
        dataparallel_enabled = (len(self.available_gpus) > 1 and 
                                self.config.get('use_dataparallel', True))
        print(f"DataParallel: {'有効' if dataparallel_enabled else '無効'}")
    
    def set_memory_fraction(self):
        """GPUメモリ制限設定"""
        max_fraction = self.config['max_memory_fraction']
        for gpu_id in self.available_gpus:
            try:
                torch.cuda.set_per_process_memory_fraction(max_fraction, gpu_id)
            except Exception as e:
                print(f"GPU {gpu_id}: 制限設定エラー - {e}")
    
    def clear_memory(self):
        """GPUメモリクリア"""
        if torch.cuda.is_available():
            for gpu_id in self.available_gpus:
                if torch.cuda.memory_allocated(gpu_id) > 0:
                    with torch.cuda.device(gpu_id):
                        torch.cuda.empty_cache()
            gc.collect()
    
    def get_memory_info(self):
        """GPUメモリ情報取得"""
        if not torch.cuda.is_available():
            return "CUDA利用不可"
        
        info = []
        for gpu_id in self.available_gpus:
            try:
                allocated = torch.cuda.memory_allocated(gpu_id) / 1e9
                total = torch.cuda.get_device_properties(gpu_id).total_memory / 1e9
                usage_percent = allocated / total * 100
                info.append(f"GPU {gpu_id}: {allocated:.1f}GB/{total:.1f}GB ({usage_percent:.1f}%)")
            except Exception:
                info.append(f"GPU {gpu_id}: エラー")
        
        return '\n'.join(info)
    
    def wrap_model_for_multi_gpu(self, model):
        """マルチGPU対応モデルラッピング"""
        if len(self.available_gpus) > 1 and self.config.get('use_dataparallel', True):
            if not isinstance(model, nn.DataParallel):
                model = nn.DataParallel(model, device_ids=self.available_gpus)
                print(f"DataParallel適用: {len(self.available_gpus)}個のGPU使用")
        return model

# ===============================
# ディレクトリベース分類機能
# ===============================
def classify_by_directory_structure(image_path, config=None):
    """
    ディレクトリ構造に基づいて画像を分類
    
    Args:
        image_path (str): 画像ファイルのパス
        config (dict): 分類設定
    
    Returns:
        str: 'healthy', 'disease', 'unknown'
    """
    if config is None:
        config = DEFAULT_CONFIG['directory_config']
    
    # パスを正規化
    normalized_path = os.path.normpath(image_path)
    path_parts = normalized_path.split(os.sep)
    
    # 大文字小文字の処理
    if not config['case_sensitive']:
        path_parts = [part.lower() for part in path_parts]
        healthy_dirs = [d.lower() for d in config['healthy_dirs']]
        disease_dirs = [d.lower() for d in config['disease_dirs']]
    else:
        healthy_dirs = config['healthy_dirs']
        disease_dirs = config['disease_dirs']
    
    # ディレクトリ名をチェック
    for part in path_parts:
        # 病気キーワードを優先チェック（より具体的な分類）
        for disease_dir in disease_dirs:
            if disease_dir in part:
                return 'disease'
        
        # 健康キーワードをチェック
        for healthy_dir in healthy_dirs:
            if healthy_dir in part:
                return 'healthy'
    
    return 'unknown'

def categorize_images_by_directory(image_paths, config=None):
    """
    ディレクトリ構造に基づいて画像リストを分類
    
    Args:
        image_paths (list): 画像パスのリスト
        config (dict): 分類設定
    
    Returns:
        tuple: (healthy_paths, disease_paths, unknown_paths, classification_stats)
    """
    if config is None:
        config = DEFAULT_CONFIG['directory_config']
    
    healthy_paths = []
    disease_paths = []
    unknown_paths = []
    
    print("=== ディレクトリ構造による画像分類 ===")
    print(f"健康ディレクトリキーワード: {config['healthy_dirs']}")
    print(f"病気ディレクトリキーワード: {config['disease_dirs']}")
    print(f"大文字小文字区別: {'する' if config['case_sensitive'] else 'しない'}")
    print(f"厳密モード: {'有効' if config['strict_mode'] else '無効'}")
    
    classification_examples = {'healthy': [], 'disease': [], 'unknown': []}
    
    for img_path in tqdm(image_paths, desc="画像分類中"):
        classification = classify_by_directory_structure(img_path, config)
        
        if classification == 'healthy':
            healthy_paths.append(img_path)
        elif classification == 'disease':
            disease_paths.append(img_path)
        else:
            unknown_paths.append(img_path)
        
        # 例示用に最初の数個を保存
        if len(classification_examples[classification]) < 3:
            classification_examples[classification].append(img_path)
    
    # 分類結果の表示
    print(f"\n=== 分類結果 ===")
    print(f"健康画像: {len(healthy_paths)} 枚")
    print(f"病気画像: {len(disease_paths)} 枚")
    print(f"不明画像: {len(unknown_paths)} 枚")
    print(f"総画像数: {len(image_paths)} 枚")
    
    # 分類例の表示
    print(f"\n=== 分類例 ===")
    for category, examples in classification_examples.items():
        if examples:
            print(f"\n{category.upper()}:")
            for example in examples:
                # ディレクトリ構造を見やすく表示
                rel_path = os.path.relpath(example)
                print(f"  {rel_path}")
    
    # 不明画像への対処
    if unknown_paths and config['strict_mode']:
        print(f"\n警告: {len(unknown_paths)} 枚の画像が分類できませんでした")
        print("厳密モードが有効なため、これらの画像は除外されます")
        
        # 不明画像の一部を表示
        print("\n不明画像の例:")
        for i, path in enumerate(unknown_paths[:5]):
            print(f"  {os.path.relpath(path)}")
        if len(unknown_paths) > 5:
            print(f"  ... 他 {len(unknown_paths) - 5} 枚")
    
    # 統計情報
    total_classified = len(healthy_paths) + len(disease_paths)
    classification_stats = {
        'total_images': len(image_paths),
        'healthy_count': len(healthy_paths),
        'disease_count': len(disease_paths),
        'unknown_count': len(unknown_paths),
        'classification_rate': total_classified / len(image_paths) if image_paths else 0,
        'healthy_ratio': len(healthy_paths) / total_classified if total_classified > 0 else 0,
        'disease_ratio': len(disease_paths) / total_classified if total_classified > 0 else 0
    }
    
    print(f"\n=== 分類統計 ===")
    print(f"分類成功率: {classification_stats['classification_rate']:.1%}")
    if total_classified > 0:
        print(f"健康画像比率: {classification_stats['healthy_ratio']:.1%}")
        print(f"病気画像比率: {classification_stats['disease_ratio']:.1%}")
    
    return healthy_paths, disease_paths, unknown_paths, classification_stats

# ===============================
# データセットクラス（修正版）
# ===============================
class SimpleGrapeDataset(Dataset):
    def __init__(self, image_paths, patch_size=256, stride=128, transform=None, 
                 is_healthy_only=True, enable_basic_filtering=False, directory_config=None):
        self.image_paths = image_paths
        self.patch_size = patch_size
        self.stride = stride
        self.transform = transform
        self.is_healthy_only = is_healthy_only
        self.enable_basic_filtering = enable_basic_filtering
        self.directory_config = directory_config or DEFAULT_CONFIG['directory_config']
        
        self.patches_info = []
        self._extract_patch_info()
    
    def _classify_image(self, img_path):
        """ディレクトリ構造による画像分類"""
        classification = classify_by_directory_structure(img_path, self.directory_config)
        return classification == 'healthy'
    
    def _basic_patch_check(self, image, x, y):
        """基本的なパッチ品質チェック"""
        patch = image[y:y+self.patch_size, x:x+self.patch_size]
        
        mean_brightness = np.mean(patch)
        if mean_brightness < 30:
            return False, "too_dark"
        if mean_brightness > 220:
            return False, "too_bright"
        
        std_dev = np.std(patch)
        if std_dev < 10:
            return False, "too_uniform"
        
        return True, "valid"
    
    def _extract_patch_info(self):
        """パッチ情報を事前計算し、品質チェックの結果を出力する"""
        self.patches_info = []
        classification_counts = {'healthy': 0, 'disease': 0, 'unknown': 0}
        
        # --- ここから追加 ---
        # 品質チェックでスキップされたパッチをカウントするための辞書
        skipped_patch_counts = {
            "too_dark": 0,
            "too_bright": 0,
            "too_uniform": 0
        }
        total_patches_processed = 0
        # --- ここまで追加 ---

        for img_path in tqdm(self.image_paths, desc="パッチ抽出"):
            if not os.path.exists(img_path):
                continue
            
            classification = classify_by_directory_structure(img_path, self.directory_config)
            classification_counts[classification] += 1
            is_healthy = (classification == 'healthy')
            
            if self.is_healthy_only and not is_healthy:
                continue
            
            image = cv2.imread(img_path)
            if image is None:
                continue
                
            h, w = image.shape[:2]
            
            for y in range(0, h - self.patch_size + 1, self.stride):
                for x in range(0, w - self.patch_size + 1, self.stride):
                    # --- ここから変更 ---
                    total_patches_processed += 1 # 処理した全パッチ候補をカウント
                    
                    patch_info = {
                        'img_path': img_path,
                        'x': x, 'y': y,
                        'label': 0 if is_healthy else 1,
                        'classification': classification
                    }
                    
                    if self.enable_basic_filtering:
                        is_valid, reason = self._basic_patch_check(image, x, y)
                        if is_valid:
                            self.patches_info.append(patch_info)
                        else:
                            # スキップ理由をカウント
                            if reason in skipped_patch_counts:
                                skipped_patch_counts[reason] += 1
                    else:
                        # 品質チェックが無効な場合は全て追加
                        self.patches_info.append(patch_info)
                    # --- ここまで変更 ---
            
            del image

        # --- ここから追加 ---
        # 品質チェックの結果サマリーを出力
        print(f"\n=== パッチ品質チェック結果 ===")
        if self.enable_basic_filtering:
            total_skipped = sum(skipped_patch_counts.values())
            print(f"処理した全パッチ候補: {total_patches_processed}枚")
            print(f"有効だったパッチ数: {len(self.patches_info)}枚")
            print(f"スキップされたパッチ数: {total_skipped}枚")
            if total_skipped > 0:
                print("スキップ理由の内訳:")
                for reason, count in skipped_patch_counts.items():
                    print(f"  - {reason} (基準外): {count}枚")
        else:
            print("品質チェックは無効です。全てのパッチが使用されました。")
        # --- ここまで追加 ---

        print(f"\n=== パッチ抽出結果 ===")
        print(f"最終的なデータセットのパッチ数: {len(self.patches_info)}")
        print(f"画像分類結果:")
        for cls, count in classification_counts.items():
            if count > 0:
                print(f"  {cls}: {count} 枚")
    
    def __len__(self):
        return len(self.patches_info)
    
    def __getitem__(self, idx):
        patch_info = self.patches_info[idx]
        
        image = cv2.imread(patch_info['img_path'])
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        x, y = patch_info['x'], patch_info['y']
        patch = image[y:y+self.patch_size, x:x+self.patch_size]
        label = patch_info['label']
        
        if self.transform:
            patch = Image.fromarray(patch)
            patch = self.transform(patch)
        else:
            patch = torch.from_numpy(patch).permute(2, 0, 1).float() / 255.0
        
        return patch, label

# ===============================
# ネットワークモデル（変更なし）
# ===============================
def pdn_small(out_channels=384, padding=False):
    """PDN-Small: 軽量特徴抽出ネットワーク"""
    pad_mult = 1 if padding else 0
    return nn.Sequential(
        nn.Conv2d(in_channels=3, out_channels=128, kernel_size=4, padding=3 * pad_mult),
        nn.ReLU(inplace=True),
        nn.AvgPool2d(kernel_size=2, stride=2, padding=1 * pad_mult),
        
        nn.Conv2d(in_channels=128, out_channels=256, kernel_size=4, padding=3 * pad_mult),
        nn.ReLU(inplace=True),
        nn.AvgPool2d(kernel_size=2, stride=2, padding=1 * pad_mult),
        
        nn.Conv2d(in_channels=256, out_channels=256, kernel_size=3, padding=1 * pad_mult),
        nn.ReLU(inplace=True),
        
        nn.Conv2d(in_channels=256, out_channels=out_channels, kernel_size=4)
    )

class AutoEncoder(nn.Module):
    """EfficientAD用AutoEncoder"""
    def __init__(self, out_channels=384):
        super(AutoEncoder, self).__init__()
        
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 4, stride=2, padding=1),
            nn.ReLU(inplace=True)
        )
        
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(64, 64, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 64, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 64, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 32, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 3, 4, stride=2, padding=1)
        )
    
    def forward(self, x):
        x_resized = F.interpolate(x, size=(256, 256), mode='bilinear', align_corners=False)
        encoded = self.encoder(x_resized)
        decoded = self.decoder(encoded)
        decoded = F.interpolate(decoded, size=(x.shape[2], x.shape[3]), mode='bilinear', align_corners=False)
        return decoded

# ===============================
# EfficientADメインクラス（修正版）
# ===============================
class EfficientAD:
    def __init__(self, model_size='small', out_channels=384, patch_size=256, device='cuda', 
                 gpu_manager=None, directory_config=None):
        self.patch_size = patch_size
        self.device = device
        self.out_channels = out_channels
        self.gpu_manager = gpu_manager
        self.directory_config = directory_config or DEFAULT_CONFIG['directory_config']
        
        # モデル初期化
        self.teacher = pdn_small(out_channels).to(device)
        self.student = pdn_small(out_channels).to(device)
        self.autoencoder = AutoEncoder(out_channels).to(device)
        
        # マルチGPU対応
        if self.gpu_manager:
            self.teacher = self.gpu_manager.wrap_model_for_multi_gpu(self.teacher)
            self.student = self.gpu_manager.wrap_model_for_multi_gpu(self.student)
            self.autoencoder = self.gpu_manager.wrap_model_for_multi_gpu(self.autoencoder)
        
        # Teacherは固定
        self.teacher.eval()
        for param in self.teacher.parameters():
            param.requires_grad = False
        
        # 最適化器
        self.optimizer_st = torch.optim.Adam(self.student.parameters(), lr=1e-4, weight_decay=1e-5)
        self.optimizer_ae = torch.optim.Adam(self.autoencoder.parameters(), lr=1e-4, weight_decay=1e-5)
        
        # データ前処理
        self.transform_train = transforms.Compose([
            transforms.Resize((patch_size, patch_size)),
            transforms.RandomHorizontalFlip(0.5),
            transforms.RandomVerticalFlip(0.5),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
            transforms.ToTensor(),
        ])
        
        self.transform_test = transforms.Compose([
            transforms.Resize((patch_size, patch_size)),
            transforms.ToTensor(),
        ])
        
        self.normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        
        # 学習履歴
        self.history = {'st_losses': [], 'ae_losses': [], 'epochs': []}
    
    def random_augmentation(self, image):
        """EfficientAD用ランダム拡張"""
        choice = torch.randint(0, 3, (1,)).item()
        if choice == 0:
            factor = torch.rand(1).item() * 0.4 + 0.8
            image = torch.clamp(image * factor, 0, 1)
        elif choice == 1:
            factor = torch.rand(1).item() * 0.4 + 0.8
            mean = image.mean()
            image = torch.clamp((image - mean) * factor + mean, 0, 1)
        else:
            factor = torch.rand(1).item() * 0.4 + 0.8
            gray = image.mean(dim=0, keepdim=True)
            image = torch.clamp((image - gray) * factor + gray, 0, 1)
        
        return image
    
    def train(self, healthy_image_paths, epochs=70, batch_size=1, validation_split=0.2, 
              save_dir='/workspace/models', visualize=True):
        """学習実行"""
        print(f"=== 学習開始 ===")
        print(f"エポック数: {epochs}")
        print(f"バッチサイズ: {batch_size}")
        
        # データセット準備（ディレクトリ構造ベース）
        all_dataset = SimpleGrapeDataset(
            healthy_image_paths,
            patch_size=self.patch_size,
            transform=self.transform_train,
            is_healthy_only=True,
            directory_config=self.directory_config
        )
        
        dataset_size = len(all_dataset)
        val_size = int(validation_split * dataset_size)
        train_size = dataset_size - val_size
        
        train_dataset, val_dataset = torch.utils.data.random_split(
            all_dataset, [train_size, val_size],
            generator=torch.Generator().manual_seed(42)
        )
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
        
        print(f"学習データ: 訓練 {len(train_dataset)}, 検証 {len(val_dataset)} パッチ")
        
        best_val_loss = float('inf')
        patience = 15
        patience_counter = 0
        
        self.student.train()
        self.autoencoder.train()
        
        os.makedirs(save_dir, exist_ok=True)
        
        for epoch in range(epochs):
            print(f"\n=== エポック {epoch+1}/{epochs} ===")
            
            # 学習・検証
            train_st_loss, train_ae_loss = self._train_epoch(train_loader, epoch)
            val_st_loss, val_ae_loss = self._validate_epoch(val_loader, epoch)
            
            # 履歴更新
            self.history['st_losses'].append(train_st_loss)
            self.history['ae_losses'].append(train_ae_loss)
            self.history['epochs'].append(epoch)
            
            print(f'Train - ST: {train_st_loss:.4f}, AE: {train_ae_loss:.4f}')
            print(f'Val   - ST: {val_st_loss:.4f}, AE: {val_ae_loss:.4f}')
            
            # Early stopping判定
            current_val_loss = val_st_loss + val_ae_loss
            if current_val_loss < best_val_loss:
                best_val_loss = current_val_loss
                patience_counter = 0
                self.save_model(os.path.join(save_dir, 'best_model.pth'))
                print("  Best model saved")
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f'Early stopping at epoch {epoch+1}')
                    break
        
        # 学習完了処理
        if os.path.exists(os.path.join(save_dir, 'best_model.pth')):
            self.load_model(os.path.join(save_dir, 'best_model.pth'))
        
        print("学習完了!")
        
        # 学習履歴可視化
        if visualize and self.history['epochs']:
            self.plot_training_history(save_dir)
    
    def _train_epoch(self, train_loader, epoch):
        """1エポックの学習"""
        self.student.train()
        self.autoencoder.train()
        
        total_loss_st = 0
        total_loss_ae = 0
        num_batches = 0
        
        progress_bar = tqdm(train_loader, desc=f'Epoch {epoch+1} [Train]')
        
        for batch_idx, (images, _) in enumerate(progress_bar):
            images = images.to(self.device)
            images_norm = self.normalize(images)
            
            # Teacher予測
            with torch.no_grad():
                teacher_output = self.teacher(images_norm)
            
            # Student-Teacher Learning
            student_output = self.student(images_norm)
            
            # Hard loss
            distance_st = (teacher_output - student_output) ** 2
            distance_flat = distance_st.view(-1)
            
            if distance_flat.numel() > 0:
                d_hard = torch.quantile(distance_flat, q=0.999)
                hard_mask = distance_st >= d_hard
                if hard_mask.sum() > 0:
                    loss_hard = torch.mean(distance_st[hard_mask])
                else:
                    loss_hard = torch.mean(distance_st)
            else:
                loss_hard = torch.mean(distance_st)
            
            # Penalty loss
            aug_images = torch.stack([self.random_augmentation(img) for img in images])
            aug_images_norm = self.normalize(aug_images.to(self.device))
            student_output_penalty = self.student(aug_images_norm)
            loss_penalty = torch.mean(student_output_penalty ** 2)
            
            # Student-Teacher total loss
            loss_st = loss_hard + loss_penalty
            
            # AutoEncoder Learning
            ae_output = self.autoencoder(images)
            loss_ae = F.mse_loss(ae_output, images)
            
            # 逆伝播
            self.optimizer_st.zero_grad()
            loss_st.backward()
            torch.nn.utils.clip_grad_norm_(self.student.parameters(), max_norm=1.0)
            self.optimizer_st.step()
            
            self.optimizer_ae.zero_grad()
            loss_ae.backward()
            torch.nn.utils.clip_grad_norm_(self.autoencoder.parameters(), max_norm=1.0)
            self.optimizer_ae.step()
            
            total_loss_st += loss_st.item()
            total_loss_ae += loss_ae.item()
            num_batches += 1
            
            progress_bar.set_postfix({
                'ST_Loss': f'{loss_st.item():.4f}',
                'AE_Loss': f'{loss_ae.item():.4f}'
            })
        
        return total_loss_st / max(num_batches, 1), total_loss_ae / max(num_batches, 1)
    
    def _validate_epoch(self, val_loader, epoch):
        """1エポックの検証"""
        self.student.eval()
        self.autoencoder.eval()
        
        total_loss_st = 0
        total_loss_ae = 0
        num_batches = 0
        
        with torch.no_grad():
            for images, _ in val_loader:
                images = images.to(self.device)
                images_norm = self.normalize(images)
                
                teacher_output = self.teacher(images_norm)
                student_output = self.student(images_norm)
                ae_output = self.autoencoder(images)
                
                distance_st = (teacher_output - student_output) ** 2
                loss_st = torch.mean(distance_st)
                loss_ae = F.mse_loss(ae_output, images)
                
                total_loss_st += loss_st.item()
                total_loss_ae += loss_ae.item()
                num_batches += 1
        
        return total_loss_st / max(num_batches, 1), total_loss_ae / max(num_batches, 1)
    
    def plot_training_history(self, save_dir):
        """学習履歴のプロット"""
        if not self.history['epochs']:
            return
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        
        epochs = self.history['epochs']
        ax1.plot(epochs, self.history['st_losses'], label='ST Loss')
        ax1.set_title('Student-Teacher Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.grid(True)
        ax1.legend()
        
        ax2.plot(epochs, self.history['ae_losses'], label='AE Loss', color='orange')
        ax2.set_title('AutoEncoder Loss')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.grid(True)
        ax2.legend()
        
        plt.tight_layout()
        save_path = os.path.join(save_dir, 'training_history.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.show()
        
        print(f"学習履歴グラフ保存: {save_path}")
    
    def save_model(self, path):
        """モデル保存"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        if hasattr(self.teacher, 'module'):
            teacher_state = self.teacher.module.state_dict()
            student_state = self.student.module.state_dict()
            autoencoder_state = self.autoencoder.module.state_dict()
        else:
            teacher_state = self.teacher.state_dict()
            student_state = self.student.state_dict()
            autoencoder_state = self.autoencoder.state_dict()
        
        torch.save({
            'teacher_state_dict': teacher_state,
            'student_state_dict': student_state,
            'autoencoder_state_dict': autoencoder_state,
            'patch_size': self.patch_size,
            'out_channels': self.out_channels,
            'history': self.history,
            'directory_config': self.directory_config
        }, path)
    
    def load_model(self, path):
        """モデル読み込み"""
        checkpoint = torch.load(path, map_location=self.device)
        
        if hasattr(self.teacher, 'module'):
            self.teacher.module.load_state_dict(checkpoint['teacher_state_dict'])
            self.student.module.load_state_dict(checkpoint['student_state_dict'])
            self.autoencoder.module.load_state_dict(checkpoint['autoencoder_state_dict'])
        else:
            self.teacher.load_state_dict(checkpoint['teacher_state_dict'])
            self.student.load_state_dict(checkpoint['student_state_dict'])
            self.autoencoder.load_state_dict(checkpoint['autoencoder_state_dict'])
        
        if 'history' in checkpoint:
            self.history = checkpoint['history']
        
        if 'directory_config' in checkpoint:
            self.directory_config = checkpoint['directory_config']

# ===============================
# データ探索機能（修正版）
# ===============================
def find_images_in_directory(root_dir, extensions=None):
    """ディレクトリから画像ファイルを再帰的に検索"""
    if extensions is None:
        extensions = DEFAULT_CONFIG['image_extensions']
    
    image_paths = []
    for ext in extensions:
        pattern = os.path.join(root_dir, '**', f'*.{ext}')
        image_paths.extend(glob.glob(pattern, recursive=True))
    
    return sorted(list(set(image_paths)))

def analyze_directory_structure(root_dir, config=None):
    """
    ディレクトリ構造を分析して分類状況を表示
    
    Args:
        root_dir (str): 分析対象のルートディレクトリ
        config (dict): ディレクトリ分類設定
    
    Returns:
        dict: 分析結果
    """
    if config is None:
        config = DEFAULT_CONFIG['directory_config']
    
    print(f"=== ディレクトリ構造分析: {root_dir} ===")
    
    if not os.path.exists(root_dir):
        print(f"エラー: ディレクトリが存在しません - {root_dir}")
        return None
    
    # 全ディレクトリを取得
    all_dirs = set()
    for root, dirs, files in os.walk(root_dir):
        for dir_name in dirs:
            all_dirs.add(dir_name.lower() if not config['case_sensitive'] else dir_name)
    
    # キーワードマッチング分析
    healthy_matches = []
    disease_matches = []
    
    healthy_keywords = [k.lower() if not config['case_sensitive'] else k for k in config['healthy_dirs']]
    disease_keywords = [k.lower() if not config['case_sensitive'] else k for k in config['disease_dirs']]
    
    for dir_name in all_dirs:
        for keyword in healthy_keywords:
            if keyword in dir_name:
                healthy_matches.append((dir_name, keyword))
        for keyword in disease_keywords:
            if keyword in dir_name:
                disease_matches.append((dir_name, keyword))
    
    # 結果表示
    print(f"\n発見されたディレクトリ: {len(all_dirs)} 個")
    print(f"健康キーワードマッチ: {len(healthy_matches)} 個")
    print(f"病気キーワードマッチ: {len(disease_matches)} 個")
    
    if healthy_matches:
        print(f"\n健康ディレクトリ:")
        for dir_name, keyword in healthy_matches:
            print(f"  {dir_name} (キーワード: {keyword})")
    
    if disease_matches:
        print(f"\n病気ディレクトリ:")
        for dir_name, keyword in disease_matches:
            print(f"  {dir_name} (キーワード: {keyword})")
    
    # 未分類ディレクトリ
    classified_dirs = set([match[0] for match in healthy_matches + disease_matches])
    unclassified_dirs = all_dirs - classified_dirs
    
    if unclassified_dirs:
        print(f"\n未分類ディレクトリ: {len(unclassified_dirs)} 個")
        for dir_name in sorted(unclassified_dirs):
            print(f"  {dir_name}")
    
    return {
        'total_dirs': len(all_dirs),
        'healthy_matches': healthy_matches,
        'disease_matches': disease_matches,
        'unclassified_dirs': list(unclassified_dirs),
        'classification_rate': len(classified_dirs) / len(all_dirs) if all_dirs else 0
    }

# ===============================
# 評価機能（修正版）
# ===============================
def evaluate_model(model, healthy_paths, disease_paths, save_dir='/workspace/results'):
    """モデルの定量評価（ディレクトリベース分類対応）"""
    print("=== モデル評価開始 ===")
    
    model.student.eval()
    model.teacher.eval()
    model.autoencoder.eval()
    
    os.makedirs(save_dir, exist_ok=True)
    
    # 健康画像のスコア取得
    healthy_scores = []
    if healthy_paths:
        print("健康画像データセット準備...")
        healthy_dataset = SimpleGrapeDataset(
            healthy_paths, 
            patch_size=model.patch_size,
            transform=model.transform_test, 
            is_healthy_only=False, # 評価時は全て処理
            directory_config=model.directory_config
        )
        healthy_loader = DataLoader(healthy_dataset, batch_size=1, shuffle=False)
        
        with torch.no_grad():
            for images, labels in tqdm(healthy_loader, desc="健康画像処理"):
                # ラベルが0（健康）のもののみを使用
                if labels.item() == 0:
                    images = images.to(model.device)
                    images_norm = model.normalize(images)
                    
                    teacher_output = model.teacher(images_norm)
                    student_output = model.student(images_norm)
                    ae_output = model.autoencoder(images)
                    
                    st_score = F.mse_loss(student_output, teacher_output, reduction='mean')
                    ae_score = F.mse_loss(ae_output, images, reduction='mean')
                    total_score = st_score + ae_score
                    
                    healthy_scores.append(total_score.cpu().item())
    
    # 病気画像のスコア取得
    disease_scores = []
    if disease_paths:
        print("病気画像データセット準備...")
        disease_dataset = SimpleGrapeDataset(
            disease_paths, 
            patch_size=model.patch_size,
            transform=model.transform_test, 
            is_healthy_only=False, # 評価時は全て処理
            directory_config=model.directory_config
        )
        disease_loader = DataLoader(disease_dataset, batch_size=1, shuffle=False)
        
        with torch.no_grad():
            for images, labels in tqdm(disease_loader, desc="病気画像処理"):
                # ラベルが1（病気）のもののみを使用
                if labels.item() == 1:
                    images = images.to(model.device)
                    images_norm = model.normalize(images)
                    
                    teacher_output = model.teacher(images_norm)
                    student_output = model.student(images_norm)
                    ae_output = model.autoencoder(images)
                    
                    st_score = F.mse_loss(student_output, teacher_output, reduction='mean')
                    ae_score = F.mse_loss(ae_output, images, reduction='mean')
                    total_score = st_score + ae_score
                    
                    disease_scores.append(total_score.cpu().item())
    
    healthy_scores = np.array(healthy_scores)
    disease_scores = np.array(disease_scores)
    
    # 統計分析
    print(f"\n=== スコア分布統計 ===")
    print(f"健康パッチ: {len(healthy_scores)}個")
    if len(healthy_scores) > 0:
        print(f"    平均: {np.mean(healthy_scores):.4f}")
        print(f"    標準偏差: {np.std(healthy_scores):.4f}")
        print(f"    中央値: {np.median(healthy_scores):.4f}")
    
    print(f"\n病気パッチ: {len(disease_scores)}個")
    if len(disease_scores) > 0:
        print(f"    平均: {np.mean(disease_scores):.4f}")
        print(f"    標準偏差: {np.std(disease_scores):.4f}")
        print(f"    中央値: {np.median(disease_scores):.4f}")
    
    # 分離性能指標
    if len(healthy_scores) > 0 and len(disease_scores) > 0:
        # Cohen's d (効果サイズ)
        mean_diff = np.mean(disease_scores) - np.mean(healthy_scores)
        pooled_std = np.sqrt(((len(healthy_scores)-1)*np.var(healthy_scores) + 
                              (len(disease_scores)-1)*np.var(disease_scores)) / 
                             (len(healthy_scores) + len(disease_scores) - 2))
        cohens_d = mean_diff / pooled_std if pooled_std > 0 else 0
        
        # 統計的検定
        t_stat, p_value = stats.ttest_ind(disease_scores, healthy_scores, equal_var=False)
        
        # ROC-AUC
        all_scores = np.concatenate([healthy_scores, disease_scores])
        all_labels = np.concatenate([np.zeros(len(healthy_scores)), np.ones(len(disease_scores))])
        fpr, tpr, thresholds = roc_curve(all_labels, all_scores)
        auc_score = auc(fpr, tpr)
        
        print(f"\n=== 分離性能指標 ===")
        print(f"平均分離度: {mean_diff:.4f}")
        print(f"Cohen's d: {cohens_d:.4f}")
        if cohens_d > 0.8:
            print("  → 優秀な分離性能")
        elif cohens_d > 0.5:
            print("  → 実用的な分離性能")
        elif cohens_d > 0.2:
            print("  → 改善の余地あり")
        else:
            print("  → 大幅な改善が必要")
        
        print(f"統計的有意性: p = {p_value:.6f}")
        if p_value < 0.001:
            print("  → 高度に有意")
        elif p_value < 0.01:
            print("  → 有意")
        elif p_value < 0.05:
            print("  → 有意（境界）")
        else:
            print("  → 有意差なし")
        
        print(f"AUC: {auc_score:.4f}")
        
        # 可視化
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # ヒストグラム比較
        axes[0,0].hist(healthy_scores, bins=30, alpha=0.7, label='Healthy', color='green', density=True)
        axes[0,0].hist(disease_scores, bins=30, alpha=0.7, label='Disease', color='red', density=True)
        axes[0,0].axvline(np.mean(healthy_scores), color='green', linestyle='--')
        axes[0,0].axvline(np.mean(disease_scores), color='red', linestyle='--')
        axes[0,0].set_xlabel('Anomaly Score')
        axes[0,0].set_ylabel('Density')
        axes[0,0].set_title('Score Distribution Comparison')
        axes[0,0].legend()
        axes[0,0].grid(True, alpha=0.3)
        
        # ボックスプロット
        box_data = [healthy_scores, disease_scores]
        box_plot = axes[0,1].boxplot(box_data, labels=['Healthy', 'Disease'], patch_artist=True)
        box_plot['boxes'][0].set_facecolor('lightgreen')
        box_plot['boxes'][1].set_facecolor('lightcoral')
        axes[0,1].set_ylabel('Anomaly Score')
        axes[0,1].set_title('Score Distribution Box Plot')
        axes[0,1].grid(True, alpha=0.3)
        
        # ROC曲線
        axes[1,0].plot(fpr, tpr, linewidth=2, label=f'ROC Curve (AUC = {auc_score:.3f})')
        axes[1,0].plot([0, 1], [0, 1], 'k--', alpha=0.5)
        axes[1,0].set_xlabel('False Positive Rate')
        axes[1,0].set_ylabel('True Positive Rate')
        axes[1,0].set_title('ROC Curve')
        axes[1,0].legend()
        axes[1,0].grid(True, alpha=0.3)
        
        # 累積分布
        axes[1,1].hist(healthy_scores, bins=50, cumulative=True, alpha=0.7, 
                         label='Healthy', color='green', density=True)
        axes[1,1].hist(disease_scores, bins=50, cumulative=True, alpha=0.7, 
                         label='Disease', color='red', density=True)
        axes[1,1].set_xlabel('Anomaly Score')
        axes[1,1].set_ylabel('Cumulative Probability')
        axes[1,1].set_title('Cumulative Distribution')
        axes[1,1].legend()
        axes[1,1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        save_path = os.path.join(save_dir, 'evaluation_results.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.show()
        
        print(f"評価結果グラフ保存: {save_path}")
        
        return {
            'healthy_scores': healthy_scores,
            'disease_scores': disease_scores,
            'cohens_d': cohens_d,
            'p_value': p_value,
            'auc_score': auc_score
        }
    
    return {'healthy_scores': healthy_scores, 'disease_scores': disease_scores}

def predict_single_image(model, image_path, save_dir='/workspace/results', visualize=True, 
                         save_scores_csv=True, visualize_top_patches=5):
    """単一画像の詳細予測とマップ生成（ディレクトリベース分類対応）"""
    
    if not os.path.exists(image_path):
        print(f"画像が見つかりません: {image_path}")
        return None
    
    print(f"単一画像予測: {os.path.basename(image_path)}")
    
    # ディレクトリベースでの分類確認
    classification = classify_by_directory_structure(image_path, model.directory_config)
    print(f"ディレクトリベース分類: {classification}")
    
    # 画像読み込み
    image = cv2.imread(image_path)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    h, w = image_rgb.shape[:2]
    
    # パッチごとの予測
    patch_scores = []
    patch_coords = []
    
    model.student.eval()
    model.teacher.eval()
    model.autoencoder.eval()
    
    patch_size = model.patch_size
    stride = patch_size // 2
    
    with torch.no_grad():
        for y in range(0, h - patch_size + 1, stride):
            for x in range(0, w - patch_size + 1, stride):
                patch = image_rgb[y:y+patch_size, x:x+patch_size]
                patch_pil = Image.fromarray(patch)
                patch_tensor = model.transform_test(patch_pil).unsqueeze(0).to(model.device)
                patch_norm = model.normalize(patch_tensor)
                
                teacher_output = model.teacher(patch_norm)
                student_output = model.student(patch_norm)
                ae_output = model.autoencoder(patch_tensor)
                
                st_score = F.mse_loss(student_output, teacher_output, reduction='mean')
                ae_score = F.mse_loss(ae_output, patch_tensor, reduction='mean')
                combined_score = st_score + ae_score
                
                patch_scores.append(combined_score.cpu().item())
                patch_coords.append((x, y))
    
    patch_scores = np.array(patch_scores)
    base_filename = os.path.splitext(os.path.basename(image_path))[0]

    # === ここからが追加機能 ===

    # 1. 各パッチのスコアをCSVに出力
    csv_path = None
    if save_scores_csv and len(patch_scores) > 0:
        os.makedirs(save_dir, exist_ok=True)
        csv_path = os.path.join(save_dir, f'{base_filename}_scores.csv')
        with open(csv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['x', 'y', 'anomaly_score'])
            for (x, y), score in zip(patch_coords, patch_scores):
                writer.writerow([x, y, score])
        print(f"パッチごとのスコアを保存: {csv_path}")

    # 2. 異常スコアが高いパッチを可視化
    top_patches_path = None
    if visualize_top_patches > 0 and len(patch_scores) > 0:
        top_k = min(visualize_top_patches, len(patch_scores))
        # スコアでソート
        sorted_indices = np.argsort(patch_scores)[::-1][:top_k]
        
        fig_top, axes_top = plt.subplots(1, top_k, figsize=(top_k * 3, 3))
        if top_k == 1: axes_top = [axes_top] # 1つの場合もリストとして扱う
        fig_top.suptitle(f'Top {top_k} Anomaly Patches', fontsize=16)
        
        for i, idx in enumerate(sorted_indices):
            x, y = patch_coords[idx]
            score = patch_scores[idx]
            patch_img = image_rgb[y:y+patch_size, x:x+patch_size]
            
            axes_top[i].imshow(patch_img)
            axes_top[i].set_title(f"Score: {score:.4f}\n(x:{x}, y:{y})")
            axes_top[i].axis('off')
        
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        os.makedirs(save_dir, exist_ok=True)
        top_patches_path = os.path.join(save_dir, f'{base_filename}_top_patches.png')
        plt.savefig(top_patches_path, dpi=100)
        plt.show()
        print(f"高スコアパッチを保存: {top_patches_path}")

    # === 追加機能ここまで ===
    
    # 統計情報
    print(f"パッチ数: {len(patch_scores)}")
    if len(patch_scores) > 0:
        print(f"平均異常スコア: {np.mean(patch_scores):.4f}")
        print(f"最大異常スコア: {np.max(patch_scores):.4f}")
        print(f"標準偏差: {np.std(patch_scores):.4f}")
        
        # 異常度判定
        threshold = np.mean(patch_scores) + 2 * np.std(patch_scores)
        high_anomaly_patches = np.sum(patch_scores > threshold)
        anomaly_ratio = high_anomaly_patches / len(patch_scores)
        
        print(f"高異常度パッチ: {high_anomaly_patches} / {len(patch_scores)} ({anomaly_ratio:.1%})")
        
        # 総合判定
        if anomaly_ratio > 0.3:
            judgment = "病気の可能性が高い"
            confidence = "高"
        elif anomaly_ratio > 0.1:
            judgment = "部分的な異常の可能性"
            confidence = "中"
        else:
            judgment = "健康の可能性が高い"
            confidence = "高"
    else:
        judgment = "判定不能"
        confidence = "低"
        anomaly_ratio = 0
    
    print(f"判定結果: {judgment} (信頼度: {confidence})")
    print(f"ディレクトリベース期待結果: {'健康' if classification == 'healthy' else '病気' if classification == 'disease' else '不明'}")
    
    if visualize:
        # 異常マップ生成
        anomaly_map = np.zeros((h, w))
        count_map = np.zeros((h, w))
        
        if len(patch_scores) > 0:
            for score, (x, y) in zip(patch_scores, patch_coords):
                anomaly_map[y:y+patch_size, x:x+patch_size] += score
                count_map[y:y+patch_size, x:x+patch_size] += 1
        
        score_map = anomaly_map / (count_map + 1e-8)
        
        # 3. 可視化パネルの1つをスコア分布のヒストグラムに変更
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        axes[0,0].imshow(image_rgb)
        axes[0,0].set_title('Original Image')
        axes[0,0].axis('off')
        
        im = axes[0,1].imshow(score_map, cmap='jet')
        axes[0,1].set_title('Anomaly Heatmap')
        axes[0,1].axis('off')
        plt.colorbar(im, ax=axes[0,1])
        
        axes[1,0].imshow(image_rgb, alpha=0.7)
        axes[1,0].imshow(score_map, cmap='jet', alpha=0.5)
        axes[1,0].set_title('Overlay')
        axes[1,0].axis('off')
        
        # 元のテキストパネルをヒストグラムに置き換え
        if len(patch_scores) > 0:
            axes[1,1].hist(patch_scores, bins=50, color='skyblue', edgecolor='black')
            mean_score = np.mean(patch_scores)
            axes[1,1].axvline(mean_score, color='red', linestyle='--', label=f'Mean: {mean_score:.4f}')
            axes[1,1].legend()
        axes[1,1].set_title('Anomaly Score Distribution')
        axes[1,1].set_xlabel('Anomaly Score')
        axes[1,1].set_ylabel('Patch Count')
        axes[1,1].grid(True, alpha=0.5)
        
        plt.tight_layout()
        os.makedirs(save_dir, exist_ok=True)
        output_path = os.path.join(save_dir, f'{base_filename}_prediction.png')
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.show()
        
        print(f"予測結果保存: {output_path}")
    
    # 戻り値にファイルパスを追加
    return {
        'scores': patch_scores,
        'judgment': judgment,
        'confidence': confidence,
        'anomaly_ratio': anomaly_ratio,
        'directory_classification': classification,
        'csv_path': csv_path,
        'top_patches_path': top_patches_path
    }

# ===============================
# 統合実験ランナークラス（修正版）
# ===============================
class ExperimentRunner:
    """統合実験ランナークラス（ディレクトリベース分類対応）"""
    
    def __init__(self, config=None):
        self.config = self._merge_config(config)
        self.model = None
        self.healthy_paths = None
        self.disease_paths = None
        self.unknown_paths = None
        self.classification_stats = None
        self.gpu_manager = None
        self.is_setup = False
    
    def _merge_config(self, user_config):
        """設定をマージ"""
        config = DEFAULT_CONFIG.copy()
        if user_config:
            self._update_config_recursive(config, user_config)
        return config
    
    def _update_config_recursive(self, base_config, update_config):
        """設定を再帰的に更新"""
        for key, value in update_config.items():
            if isinstance(value, dict) and key in base_config:
                self._update_config_recursive(base_config[key], value)
            else:
                base_config[key] = value
    
    def setup(self):
        """実験環境のセットアップ"""
        try:
            print("=== 実験環境セットアップ（ディレクトリベース分類版） ===")
            
            # シード設定
            torch.manual_seed(42)
            np.random.seed(42)
            random.seed(42)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(42)
            
            # GPU設定
            self.gpu_manager = GPUManager(self.config['gpu_config'])
            device = self.gpu_manager.primary_device
            
            # データ検索
            data_dir = self.config['data_dir']
            print(f"データ検索: {data_dir}")
            
            if not os.path.exists(data_dir):
                raise FileNotFoundError(f"データディレクトリが見つかりません: {data_dir}")
            
            # ディレクトリ構造分析
            analyze_directory_structure(data_dir, self.config['directory_config'])
            
            # 画像ファイル検索と分類
            all_image_paths = find_images_in_directory(
                data_dir, 
                self.config['image_extensions']
            )
            
            self.healthy_paths, self.disease_paths, self.unknown_paths, self.classification_stats = \
                categorize_images_by_directory(all_image_paths, self.config['directory_config'])
            
            print(f"\n=== データ検索結果 ===")
            print(f"全体画像: {len(all_image_paths)} 枚")
            print(f"健康画像: {len(self.healthy_paths)} 枚")
            print(f"病気画像: {len(self.disease_paths)} 枚")
            print(f"未分類画像: {len(self.unknown_paths)} 枚")
            
            # モデル初期化
            training_config = self.config['training_config']
            self.model = EfficientAD(
                patch_size=training_config['patch_size'],
                out_channels=training_config['out_channels'],
                device=device,
                gpu_manager=self.gpu_manager,
                directory_config=self.config['directory_config']
            )
            
            print(f"モデル初期化完了")
            print(f"Device: {device}")
            print(f"Patch size: {self.model.patch_size}")
            print(self.gpu_manager.get_memory_info())
            
            self.is_setup = True
            return True
            
        except Exception as e:
            print(f"セットアップエラー: {e}")
            return False
    
    def train(self):
        """学習実行"""
        if not self.is_setup:
            print("エラー: 先にsetup()を実行してください")
            return False
        
        if not self.healthy_paths:
            print("エラー: 健康画像が見つかりません")
            return False
        
        try:
            print(f"\n=== 学習開始（ディレクトリベース分類版） ===")
            print(f"健康画像数: {len(self.healthy_paths)}")
            
            training_config = self.config['training_config']
            save_config = self.config['save_config']
            
            self.model.train(
                self.healthy_paths,
                epochs=training_config['epochs'],
                batch_size=training_config['base_batch_size'],
                validation_split=training_config['validation_split'],
                save_dir=save_config['model_dir'],
                visualize=save_config['save_training_plots']
            )
            
            print("学習完了!")
            return True
            
        except Exception as e:
            print(f"学習エラー: {e}")
            return False
    
    def evaluate(self, model_path=None):
        """評価実行"""
        if not self.is_setup:
            print("エラー: 先にsetup()を実行してください")
            return None
        
        try:
            # モデル読み込み（必要時）
            if model_path and os.path.exists(model_path):
                print(f"モデル読み込み: {model_path}")
                self.model.load_model(model_path)
            
            if not self.healthy_paths or not self.disease_paths:
                print("警告: 健康画像または病気画像が不足")
                if not self.healthy_paths:
                    print("  健康画像がありません")
                if not self.disease_paths:
                    print("  病気画像がありません")
                return None
            
            print(f"\n=== 評価開始（ディレクトリベース分類版） ===")
            print(f"健康画像: {len(self.healthy_paths)} 枚")
            print(f"病気画像: {len(self.disease_paths)} 枚")
            
            save_config = self.config['save_config']
            results = evaluate_model(
                self.model, 
                self.healthy_paths, 
                self.disease_paths, 
                save_config['results_dir']
            )
            
            return results
            
        except Exception as e:
            print(f"評価エラー: {e}")
            return None
    
    def predict(self, image_path, model_path=None):
        """単一画像予測"""
        if not self.is_setup:
            print("エラー: 先にsetup()を実行してください")
            return None
        
        if not os.path.exists(image_path):
            print(f"エラー: 画像ファイルが見つかりません: {image_path}")
            return None
        
        try:
            # モデル読み込み（必要時）
            if model_path and os.path.exists(model_path):
                print(f"モデル読み込み: {model_path}")
                self.model.load_model(model_path)
            
            print(f"\n=== 単一画像予測（ディレクトリベース分類版） ===")
            print(f"対象画像: {os.path.basename(image_path)}")
            
            save_config = self.config['save_config']
            predict_config = self.config['predict_config']
            
            result = predict_single_image(
                self.model, 
                image_path, 
                save_config['results_dir'],
                visualize=predict_config['visualization']
            )
            
            if result:
                print(f"\n予測完了:")
                print(f"  判定: {result['judgment']}")
                print(f"  信頼度: {result['confidence']}")
                print(f"  異常領域: {result['anomaly_ratio']:.1%}")
                print(f"  ディレクトリベース分類: {result['directory_classification']}")
            
            return result
            
        except Exception as e:
            print(f"予測エラー: {e}")
            return None
    
    def run_all(self):
        """全実行（セットアップ → 学習 → 評価）"""
        results = {
            'setup': False,
            'training': False,
            'evaluation': None,
            'classification_stats': None,
            'errors': []
        }
        
        # セットアップ
        if not self.setup():
            results['errors'].append("セットアップ失敗")
            return results
        results['setup'] = True
        results['classification_stats'] = self.classification_stats
        
        # 学習
        if not self.train():
            results['errors'].append("学習失敗")
            return results
        results['training'] = True
        
        # 評価
        eval_results = self.evaluate()
        results['evaluation'] = eval_results
        if eval_results is None:
            results['errors'].append("評価失敗")
        
        return results

# ===============================
# 便利関数群（修正版）
# ===============================
def create_experiment_config(
    data_dir='/workspace/data/chardoney',
    epochs=70,
    batch_size=1,
    patch_size=256,
    gpu_ids='auto',
    model_dir='/workspace/models',
    results_dir='/workspace/results',
    healthy_dirs=None,
    disease_dirs=None,
    strict_mode=True
):
    """実験設定辞書を簡単に作成（ディレクトリ設定含む）"""
    directory_config = DEFAULT_CONFIG['directory_config'].copy()
    
    if healthy_dirs is not None:
        directory_config['healthy_dirs'] = healthy_dirs
    if disease_dirs is not None:
        directory_config['disease_dirs'] = disease_dirs
    directory_config['strict_mode'] = strict_mode
    
    return {
        'data_dir': data_dir,
        'directory_config': directory_config,
        'gpu_config': {
            'use_gpus': gpu_ids
        },
        'training_config': {
            'epochs': epochs,
            'base_batch_size': batch_size,
            'patch_size': patch_size
        },
        'save_config': {
            'model_dir': model_dir,
            'results_dir': results_dir
        }
    }

def quick_experiment(mode, **kwargs):
    """クイック実験実行（ディレクトリベース分類版）"""
    # 設定作成
    config = create_experiment_config(**kwargs)
    
    # 実験実行
    runner = ExperimentRunner(config)
    
    if mode == 'all':
        return runner.run_all()
    elif mode == 'train':
        if runner.setup():
            return runner.train()
    elif mode == 'eval':
        if runner.setup():
            model_path = kwargs.get('model_path')
            return runner.evaluate(model_path)
    elif mode == 'predict':
        if runner.setup():
            image_path = kwargs.get('image_path')
            model_path = kwargs.get('model_path')
            if image_path:
                return runner.predict(image_path, model_path)
            else:
                print("エラー: image_pathが必要です")
    elif mode == 'analyze':
        # ディレクトリ構造分析のみ
        data_dir = kwargs.get('data_dir', '/workspace/data/chardoney')
        directory_config = DEFAULT_CONFIG['directory_config'].copy()
        if kwargs.get('healthy_dirs'):
            directory_config['healthy_dirs'] = kwargs['healthy_dirs']
        if kwargs.get('disease_dirs'):
            directory_config['disease_dirs'] = kwargs['disease_dirs']
        return analyze_directory_structure(data_dir, directory_config)
    else:
        print(f"エラー: 不明なモード '{mode}'")
        print("使用可能モード: 'all', 'train', 'eval', 'predict', 'analyze'")

# ===============================
# 使用例とメイン関数
# ===============================
def example_usage():
    """使用例の表示（ディレクトリベース分類版）"""
    print("""
=== EfficientAD異常検知システム使用例（ディレクトリベース分類版） ===

# 1. 基本的な使用方法
from efficientad_directory_based import ExperimentRunner, create_experiment_config

# 設定作成（カスタムディレクトリ名指定）
config = create_experiment_config(
    data_dir='/workspace/data/grapes',
    epochs=50,
    batch_size=2,
    patch_size=256,
    healthy_dirs=['healthy', 'normal', 'control'],
    disease_dirs=['disease', 'infected', 'abnormal'],
    strict_mode=True  # 分類できない画像を除外
)

# 実験実行
runner = ExperimentRunner(config)
results = runner.run_all()

# 2. ディレクトリ構造分析のみ
quick_experiment('analyze', 
                 data_dir='/workspace/data/grapes',
                 healthy_dirs=['healthy', 'good'],
                 disease_dirs=['sick', 'bad'])

# 3. 段階的実行
runner = ExperimentRunner(config)
runner.setup()  # データ分析と分類
runner.train()  # 健康画像のみで学習
eval_results = runner.evaluate()  # 健康・病気画像で評価

# 4. 想定されるディレクトリ構造
/workspace/data/grapes/
├── healthy/
│   ├── img001.jpg
│   ├── img002.jpg
│   └── ...
├── disease/
│   ├── infected001.jpg
│   ├── infected002.jpg
│   └── ...
└── test/
    ├── normal/
    │   └── test001.jpg
    └── abnormal/
        └── test002.jpg

# 5. カスタム分類キーワード設定例
# PlantVillageデータセット用
config = create_experiment_config(
    healthy_dirs=['healthy', 'good'],
    disease_dirs=['black_rot', 'esca', 'leaf_blight', 'diseased']
)

# 医療画像用
config = create_experiment_config(
    healthy_dirs=['negative', 'control', 'benign'],
    disease_dirs=['positive', 'malignant', 'pathological']
)

# 6. 予測時のディレクトリ分類確認
result = runner.predict('/path/to/test_image.jpg')
print(f"モデル判定: {result['judgment']}")
print(f"ディレクトリ分類: {result['directory_classification']}")
""")

def main():
    """メイン関数 - コマンドライン実行用（ディレクトリベース分類版）"""
    parser = argparse.ArgumentParser(description='EfficientAD異常検知システム（ディレクトリベース分類版）')
    parser.add_argument('--mode', type=str, 
                        choices=['train', 'eval', 'predict', 'all', 'analyze'], 
                        default='all', help='実行モード')
    parser.add_argument('--data_dir', type=str, default='/workspace/data/chardoney',
                        help='データディレクトリパス')
    parser.add_argument('--model_path', type=str, help='モデルファイルパス')
    parser.add_argument('--image_path', type=str, help='予測対象画像パス (predict mode)')
    parser.add_argument('--epochs', type=int, default=70, help='学習エポック数')
    parser.add_argument('--batch_size', type=int, default=1, help='バッチサイズ')
    parser.add_argument('--patch_size', type=int, default=256, help='パッチサイズ')
    parser.add_argument('--gpu_ids', type=int, nargs='*', help='使用GPU ID')
    parser.add_argument('--model_dir', type=str, default='/workspace/models', help='モデル保存ディレクトリ')
    parser.add_argument('--results_dir', type=str, default='/workspace/results', help='結果保存ディレクトリ')
    
    # ディレクトリ分類設定
    parser.add_argument('--healthy_dirs', type=str, nargs='*', 
                        default=['healthy', 'normal', 'good', 'control', 'negative'],
                        help='健康ディレクトリキーワード')
    parser.add_argument('--disease_dirs', type=str, nargs='*',
                        default=['disease', 'diseased', 'abnormal', 'sick', 'infected', 'positive'],
                        help='病気ディレクトリキーワード')
    parser.add_argument('--case_sensitive', action='store_true', help='大文字小文字を区別')
    parser.add_argument('--loose_mode', action='store_true', help='厳密モードを無効化')
    
    parser.add_argument('--example', action='store_true', help='使用例を表示')
    
    args = parser.parse_args()
    
    if args.example:
        example_usage()
        return 0
    
    # GPU設定
    gpu_config = {'use_gpus': 'auto'}
    if args.gpu_ids:
        gpu_config['use_gpus'] = args.gpu_ids
    
    # ディレクトリ分類設定
    directory_config = {
        'healthy_dirs': args.healthy_dirs,
        'disease_dirs': args.disease_dirs,
        'case_sensitive': args.case_sensitive,
        'strict_mode': not args.loose_mode
    }
    
    # 設定作成
    config = {
        'data_dir': args.data_dir,
        'directory_config': directory_config,
        'gpu_config': gpu_config,
        'training_config': {
            'epochs': args.epochs,
            'base_batch_size': args.batch_size,
            'patch_size': args.patch_size
        },
        'save_config': {
            'model_dir': args.model_dir,
            'results_dir': args.results_dir
        }
    }
    
    try:
        if args.mode == 'analyze':
            # ディレクトリ構造分析のみ
            analyze_directory_structure(args.data_dir, directory_config)
            return 0
        
        runner = ExperimentRunner(config)
        
        if args.mode == 'all':
            # 全実行
            results = runner.run_all()
            print(f"\n=== 最終結果 ===")
            print(f"セットアップ: {results['setup']}")
            print(f"学習: {results['training']}")
            
            if results['classification_stats']:
                stats = results['classification_stats']
                print(f"分類成功率: {stats['classification_rate']:.1%}")
                print(f"健康画像: {stats['healthy_count']} 枚")
                print(f"病気画像: {stats['disease_count']} 枚")
            
            if results['evaluation']:
                eval_data = results['evaluation']
                print(f"Cohen's d: {eval_data.get('cohens_d', 'N/A'):.4f}")
                print(f"AUC: {eval_data.get('auc_score', 'N/A'):.4f}")
            if results['errors']:
                print(f"エラー: {results['errors']}")
                
        elif args.mode == 'train':
            # 学習のみ
            if runner.setup():
                success = runner.train()
                print(f"学習結果: {'成功' if success else '失敗'}")
                
        elif args.mode == 'eval':
            # 評価のみ
            if not args.model_path:
                print("エラー: 評価モードには--model_pathが必要です")
                return 1
            if runner.setup():
                eval_results = runner.evaluate(args.model_path)
                if eval_results:
                    print(f"Cohen's d: {eval_results.get('cohens_d', 'N/A'):.4f}")
                    print(f"AUC: {eval_results.get('auc_score', 'N/A'):.4f}")
                    
        elif args.mode == 'predict':
            # 予測のみ
            if not args.image_path or not args.model_path:
                print("エラー: 予測モードには--image_pathと--model_pathが必要です")
                return 1
            if runner.setup():
                result = runner.predict(args.image_path, args.model_path)
                if result:
                    print(f"モデル判定: {result['judgment']} (信頼度: {result['confidence']})")
                    print(f"異常領域: {result['anomaly_ratio']:.1%}")
                    print(f"ディレクトリ分類: {result['directory_classification']}")
        
        return 0
        
    except KeyboardInterrupt:
        print("\n実行が中断されました")
        return 1
    except Exception as e:
        print(f"エラーが発生しました: {e}")
        import traceback
        traceback.print_exc()
        return 1

if __name__ == "__main__":
    sys.exit(main())