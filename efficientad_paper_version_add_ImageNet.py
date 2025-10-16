#!/usr/bin/env python
# coding: utf-8

"""
EfficientAD異常検知システム（論文準拠・リファクタリング完了版）
- 論文のアルゴリズム（特徴正規化、2ヘッドStudent、特徴空間AE）を忠実に実装。
- 論文準拠のPDNモデルと、iNaturalist等の外部バックボーンをTeacherとして利用可能。
- ★ 公式実装準拠: Teacherも学習される（freeze_backbone=False時）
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
from sklearn.metrics import roc_auc_score, auc, roc_curve
from scipy import stats
import matplotlib.pyplot as plt
from tqdm import tqdm
import warnings
import gc
from collections import OrderedDict
import sys
import copy

# バックボーン用ライブラリ
import timm

warnings.filterwarnings('ignore')

# ===============================
# デフォルト設定（一元化・バックボーン対応）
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
    
    # 学習設定（patch_size等を一元管理）
    'training_config': {
        'epochs': 70,
        'base_batch_size': 1,
        'validation_split': 0.2,
        'patch_size': 256,
        'stride_ratio': 0.5,  # patch_sizeに対するstrideの比率
        'out_channels': 384,
        'learning_rate': 1e-4,
        'weight_decay': 1e-5,
        'patience': 15,
        'auto_batch_size': False
    },
    
    # バックボーン設定（新規追加）
    'backbone_config': {
        'type': 'pdn_small',  # 'pdn_small', 'imagenet', 'inatural', 'plantclef_dinov2'
        'model_name': 'resnet50',  # ImageNet/iNaturalist用（'resnet50', 'efficientnet_b0', 'convnext_base'等）
        'checkpoint_path': None,  # PlantCLEF DINOv2用
        'pretrained': True,
        'out_channels': 384,
        'padding': True,
        'freeze_backbone': False  # バックボーンを凍結するかどうか（事前学習済みの場合はTrue推奨）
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
# 設定検証関数
# ===============================
def validate_config(config):
    """設定値の妥当性をチェック"""
    patch_size = config['training_config']['patch_size']
    if patch_size <= 0 or patch_size % 2 != 0:
        raise ValueError(f"patch_sizeは正の偶数である必要があります: {patch_size}")
    
    stride_ratio = config['training_config']['stride_ratio']
    if stride_ratio <= 0 or stride_ratio > 1:
        raise ValueError(f"stride_ratioは0より大き1以下である必要があります: {stride_ratio}")
    
    out_channels = config['training_config']['out_channels']
    if out_channels <= 0:
        raise ValueError(f"out_channelsは正の値である必要があります: {out_channels}")
    
    # バックボーン設定の検証
    backbone_type = config['backbone_config']['type']
    if backbone_type not in ['pdn_small', 'imagenet', 'inatural', 'plantclef_dinov2']:
        raise ValueError(f"未対応のbackbone_type: {backbone_type}")
    
    if backbone_type == 'plantclef_dinov2' and not config['backbone_config']['checkpoint_path']:
        print("警告: PlantCLEF DINOv2にはcheckpoint_pathが必要です")

def get_stride_from_config(config):
    """設定からstrideを計算"""
    patch_size = config['training_config']['patch_size']
    stride_ratio = config['training_config']['stride_ratio']
    return int(patch_size * stride_ratio)

# ===============================
# バックボーン作成関数
# ===============================

def create_imagenet_backbone(model_name='resnet50', pretrained=True):
    """
    ImageNet事前学習済みバックボーンを作成
    
    Args:
        model_name (str): timmモデル名
            例: 'resnet50', 'efficientnet_b0', 'convnext_base'
        pretrained (bool): ImageNet事前学習重みを使用するか
    
    Returns:
        feature_extractor: 特徴抽出器
        feature_dim: 特徴次元数
    """
    try:
        # timmからImageNet事前学習済みモデルを作成
        feature_extractor = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0,  # 分類ヘッドを削除
            global_pool=''  # プーリング層を削除（特徴マップを保持）
        )
        
        # 特徴次元数を取得
        feature_dim = feature_extractor.num_features
        
        print(f"ImageNet事前学習済みモデル読み込み完了: {model_name}")
        print(f"特徴抽出器の出力次元数: {feature_dim}")
        print(f"事前学習: {'使用' if pretrained else '未使用'}")
        
        return feature_extractor, feature_dim
        
    except Exception as e:
        print(f"ImageNet事前学習済みモデル読み込みエラー: {e}")
        import traceback
        traceback.print_exc()
        print("デフォルトのpdn_smallにフォールバック")
        return None, None


def create_inatural_backbone(model_name='convnext_large_mlp', 
                            checkpoint_path=None,
                            num_classes=0):
    """iNaturalist学習済みモデルの特徴抽出器を作成"""
    try:
        if checkpoint_path is None:
            # チェックポイントパスがない場合はプリトレインモデルを使用
            feature_extractor = timm.create_model(
                model_name,
                pretrained=True,
                num_classes=num_classes
            )
        else:
            # チェックポイントパスがある場合
            # .safetensors形式のファイルはtimmが自動的に処理できる
            if not os.path.exists(checkpoint_path):
                raise FileNotFoundError(f"重みファイルが見つかりません: {checkpoint_path}")
            
            # timmのcreate_modelにcheckpoint_pathを直接渡す
            # num_classesを10000に設定してモデルを作成
            feature_extractor = timm.create_model(
                model_name,
                pretrained=False,
                num_classes=10000,  # iNaturalist 2021のクラス数
                checkpoint_path=checkpoint_path  # timmが.safetensorsを自動処理
            )
            
            # 分類ヘッドを削除して特徴抽出器として使用
            if num_classes == 0:
                # 分類ヘッドを恒等写像に置き換え
                feature_extractor.head.fc = nn.Identity()
        
        # 特徴次元数を取得
        feature_dim = feature_extractor.num_features
        print(f"iNaturalistモデル読み込み完了: {model_name}")
        print(f"特徴抽出器の出力次元数: {feature_dim}")
        if checkpoint_path:
            print(f"使用した重みファイル: {checkpoint_path}")
        
        return feature_extractor, feature_dim
        
    except Exception as e:
        print(f"iNaturalistモデル読み込みエラー: {e}")
        import traceback
        traceback.print_exc()
        print("デフォルトのpdn_smallにフォールバック")
        return None, None


def create_plantclef_dinov2_backbone(checkpoint_path, 
                                   model_name='vit_base_patch14_reg4_dinov2.lvd142m'):
    """PlantCLEF 2024 DINOv2モデルの特徴抽出器を作成"""
    try:
        # DINOv2のアーキテクチャをtimmで定義
        feature_extractor = timm.create_model(model_name, pretrained=False, num_classes=0)
        
        # ダウンロードした重みファイルを読み込む
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"重みファイルが見つかりません: {checkpoint_path}")
            
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        
        # 重みファイルからstate_dictを抽出
        if 'model' in checkpoint:
            state_dict = checkpoint['model']
        elif 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        else:
            state_dict = checkpoint
        
        # キーの調整（必要に応じて）
        new_state_dict = OrderedDict()
        for k, v in state_dict.items():
            if k.startswith('module.'):
                name = k[7:]  # 'module.' を削除
            else:
                name = k
            new_state_dict[name] = v
        
        # 不要な分類ヘッドの重みを除外し、モデルサイズが一致する重みのみをロード
        model_dict = feature_extractor.state_dict()
        pretrained_dict = {k: v for k, v in new_state_dict.items() 
                          if k in model_dict and model_dict[k].size() == v.size()}
        model_dict.update(pretrained_dict)
        
        # モデルに重みをロード
        feature_extractor.load_state_dict(model_dict, strict=False)
        
        feature_dim = feature_extractor.num_features
        print(f"PlantCLEF DINOv2モデル読み込み完了: {model_name}")
        print(f"特徴抽出器の出力次元数: {feature_dim}")
        print(f"ロードした重みファイル: {checkpoint_path}")
        
        return feature_extractor, feature_dim
        
    except Exception as e:
        print(f"PlantCLEF DINOv2モデル読み込みエラー: {e}")
        print("デフォルトのpdn_smallにフォールバック")
        return None, None


def create_backbone_with_config(backbone_config):
    """設定に基づいて特徴抽出器(Teacher)を作成"""
    backbone_type = backbone_config.get('type', 'pdn_small')
    
    if backbone_type == 'imagenet':
        # ImageNet事前学習済みバックボーン
        model_name = backbone_config.get('model_name', 'resnet50')
        pretrained = backbone_config.get('pretrained', True)
        return create_imagenet_backbone(model_name, pretrained)
    
    elif backbone_type == 'inatural':
        model_name = backbone_config.get('model_name', 'convnext_large_mlp')
        checkpoint_path = backbone_config.get('checkpoint_path')
        return create_inatural_backbone(
            model_name, 
            checkpoint_path=checkpoint_path,
            num_classes=0
        )
        
    elif backbone_type == 'plantclef_dinov2':
        checkpoint_path = backbone_config.get('checkpoint_path')
        model_name = backbone_config.get('model_name', 'vit_base_patch14_reg4_dinov2.lvd142m')
        if checkpoint_path:
            return create_plantclef_dinov2_backbone(checkpoint_path, model_name)
        else:
            print("エラー: PlantCLEF DINOv2にはcheckpoint_pathが必要です")
            return None, None

    else:  # 'pdn_small' or default
        out_channels = backbone_config.get('out_channels', 384)
        padding = backbone_config.get('padding', False)
        # ★ Teacher用のpdn_smallを呼び出すように修正
        return pdn_small_teacher(out_channels, padding), out_channels

# ===============================
# GPUマネージャークラス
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
# データセットクラス
# ===============================
class SimpleGrapeDataset(Dataset):
    def __init__(self, image_paths, config=None, transform=None, 
                 is_healthy_only=True, enable_basic_filtering=False):
        """
        Args:
            image_paths: 画像パスのリスト
            config: 設定辞書（patch_size等を含む）
            transform: 画像変換
            is_healthy_only: 健康画像のみを使用するか
            enable_basic_filtering: 基本的なパッチ品質フィルタリングを有効にするか
        """
        self.image_paths = image_paths
        self.config = config or DEFAULT_CONFIG
        self.transform = transform
        self.is_healthy_only = is_healthy_only
        self.enable_basic_filtering = enable_basic_filtering
        
        # 設定から値を取得
        self.patch_size = self.config['training_config']['patch_size']
        self.stride = get_stride_from_config(self.config)
        self.directory_config = self.config['directory_config']
        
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
        
        # 品質チェックでスキップされたパッチをカウントするための辞書
        skipped_patch_counts = {
            "too_dark": 0,
            "too_bright": 0,
            "too_uniform": 0
        }
        total_patches_processed = 0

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
                    total_patches_processed += 1
                    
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
                            if reason in skipped_patch_counts:
                                skipped_patch_counts[reason] += 1
                    else:
                        self.patches_info.append(patch_info)
            
            del image

        # 品質チェックの結果サマリーを出力
        print(f"\n=== パッチ品質チェック結果 ===")
        print(f"パッチサイズ: {self.patch_size}x{self.patch_size}")
        print(f"ストライド: {self.stride}")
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
# ネットワークモデル
# ===============================
def pdn_small_teacher(out_channels=384, padding=False):
    """PDN-Small: 軽量特徴抽出ネットワーク (Teacher用)"""
    pad_mult = 1 if padding else 0
    return nn.Sequential(
        nn.Conv2d(3, 128, 4, padding=3 * pad_mult), nn.ReLU(True),
        nn.AvgPool2d(2, 2, padding=1 * pad_mult),
        nn.Conv2d(128, 256, 4, padding=3 * pad_mult), nn.ReLU(True),
        nn.AvgPool2d(2, 2, padding=1 * pad_mult),
        nn.Conv2d(256, 256, 3, padding=1 * pad_mult), nn.ReLU(True),
        nn.Conv2d(256, out_channels, 4)
    )


def pdn_small_student(out_channels=384, padding=False):
    """PDN-Small: 軽量特徴抽出ネットワーク (Student用 - 2ヘッド出力)"""
    pad_mult = 1 if padding else 0
    return nn.Sequential(
        nn.Conv2d(3, 128, 4, padding=3 * pad_mult), nn.ReLU(True),
        nn.AvgPool2d(2, 2, padding=1 * pad_mult),
        nn.Conv2d(128, 256, 4, padding=3 * pad_mult), nn.ReLU(True),
        nn.AvgPool2d(2, 2, padding=1 * pad_mult),
        nn.Conv2d(256, 256, 3, padding=1 * pad_mult), nn.ReLU(True),
        # ★ 出力チャネルを2倍に (Teacher模倣用 + AE模倣用)
        nn.Conv2d(256, out_channels * 2, 4)
    )

class AutoEncoder(nn.Module):
    """EfficientAD用AutoEncoder (特徴空間での復元) - 公式実装準拠"""
    def __init__(self, out_channels=384, padding=False):
        super(AutoEncoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 4, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 4, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 4, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 4, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 4, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 8)
        )
        
        # ★ decoderは常にpadding=1（公式実装準拠）
        # paddingパラメータに関わらず、decoderは常にpadding=1を使用
        self.decoder = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(64, out_channels, 3, padding=1)
        )
    
    def forward(self, x):
        """
        Args:
            x: 入力画像（正規化されていない） [B, 3, H, W]
        Returns:
            features: 特徴空間での再構成 [B, 384, h, w]
        """
        return self.decoder(self.encoder(x))

# ===============================
# EfficientADメインクラス
# ===============================
class EfficientAD:
    def __init__(self, config=None, device='cuda', gpu_manager=None):
        """
        EfficientADモデルの初期化
        
        Args:
            config (dict): 設定辞書
            device (str): 計算デバイス ('cuda' or 'cpu')
            gpu_manager (GPUManager): GPUマネージャーインスタンス
        """
        # ==========================================
        # 1. 設定の読み込みと検証
        # ==========================================
        self.config = config or DEFAULT_CONFIG
        validate_config(self.config)
        
        # 基本設定の取得
        self.patch_size = self.config['training_config']['patch_size']
        self.learning_rate = self.config['training_config']['learning_rate']
        self.weight_decay = self.config['training_config']['weight_decay']
        self.backbone_config = self.config.get('backbone_config', DEFAULT_CONFIG['backbone_config'])
        self.directory_config = self.config['directory_config']
        
        self.device = device
        self.gpu_manager = gpu_manager
        
        # ==========================================
        # 2. Teacherバックボーンの作成
        # ==========================================
        print("=== モデル初期化 (論文準拠版・公式実装対応) ===")
        print(f"Teacherバックボーン: {self.backbone_config['type']}")
        
        teacher_backbone, feature_dim = create_backbone_with_config(self.backbone_config)
        if teacher_backbone is None:
            raise ValueError("Teacherバックボーンの作成に失敗しました")
        
        self.feature_dim = feature_dim
        self.out_channels = feature_dim
        
        # ==========================================
        # 3. Teacher, Student, AutoEncoderの初期化
        # ==========================================
        # Teacher (特徴抽出器)
        self.teacher = teacher_backbone.to(device)
        
        # Student (2ヘッド出力: Teacher予測用 + AE予測用)
        if self.backbone_config['type'] == 'pdn_small':
            self.student = pdn_small_student(
                out_channels=feature_dim,
                padding=self.backbone_config.get('padding', False)
            ).to(device)
        elif self.backbone_config['type'] in ['inatural', 'imagenet']:
            # iNaturalist/ImageNetバックボーンの場合
            
            if self.backbone_config['type'] == 'inatural':
                model_name = self.backbone_config.get('model_name', 'convnext_large_mlp')
                checkpoint_path = self.backbone_config.get('checkpoint_path')
                student_base, _ = create_inatural_backbone(
                    model_name,
                    checkpoint_path=checkpoint_path,
                    num_classes=0
                )
            else:  # imagenet
                model_name = self.backbone_config.get('model_name', 'resnet50')
                pretrained = False  # Studentはランダム初期化
                student_base, _ = create_imagenet_backbone(model_name, pretrained)
            
            if student_base is None:
                raise ValueError("Studentバックボーンの作成に失敗しました")
            
            # ★ 2ヘッド化アダプタを追加
            class TwoHeadAdapter(nn.Module):
                """CNN/ViTバックボーンを2ヘッド出力に変換するアダプタ"""
                def __init__(self, backbone, feature_dim, out_channels):
                    super().__init__()
                    self.backbone = backbone
                    self.feature_dim = feature_dim
                    self.out_channels = out_channels
                    
                    # 2ヘッド用の投影層（Teacher予測用 + AE予測用）
                    self.projection = nn.Conv2d(feature_dim, out_channels * 2, kernel_size=1)
                
                def forward(self, x):
                    # バックボーンで特徴抽出
                    features = self.backbone(x)
                    
                    # 特徴マップの形状を確認・調整
                    if len(features.shape) == 3:
                        # ViT等のトークン形式 [B, N, C] → [B, C, H, W]に変換
                        B, N, C = features.shape
                        H = W = int(N ** 0.5)
                        features = features.transpose(1, 2).reshape(B, C, H, W)
                    
                    # 2ヘッド出力に投影
                    output = self.projection(features)  # [B, out_channels*2, H, W]
                    return output
            
            self.student = TwoHeadAdapter(student_base, feature_dim, feature_dim).to(device)
            print(f"✅ {self.backbone_config['type']}バックボーンに2ヘッドアダプタを追加しました")
            
        elif self.backbone_config['type'] == 'plantclef_dinov2':
            # PlantCLEF DINOv2の場合も同様
            checkpoint_path = self.backbone_config.get('checkpoint_path')
            model_name = self.backbone_config.get('model_name', 'vit_base_patch14_reg4_dinov2.lvd142m')
            
            student_base, _ = create_plantclef_dinov2_backbone(checkpoint_path, model_name)
            if student_base is None:
                raise ValueError("Studentバックボーンの作成に失敗しました")
            
            # 2ヘッドアダプタ追加（同じクラスを使用）
            class TwoHeadAdapter(nn.Module):
                def __init__(self, backbone, feature_dim, out_channels):
                    super().__init__()
                    self.backbone = backbone
                    self.projection = nn.Conv2d(feature_dim, out_channels * 2, kernel_size=1)
                
                def forward(self, x):
                    features = self.backbone(x)
                    if len(features.shape) == 3:
                        B, N, C = features.shape
                        H = W = int(N ** 0.5)
                        features = features.transpose(1, 2).reshape(B, C, H, W)
                    return self.projection(features)
            
            self.student = TwoHeadAdapter(student_base, feature_dim, feature_dim).to(device)
            print("✅ PlantCLEFバックボーンに2ヘッドアダプタを追加しました")
        else:
            raise ValueError(f"未対応のbackbone_type: {self.backbone_config['type']}")
        
        # AutoEncoder (特徴空間での復元) - 公式実装準拠
        self.autoencoder = AutoEncoder(
            out_channels=feature_dim,
            padding=True
        ).to(device)
        
        # ==========================================
        # 4. Teacher正規化パラメータの初期化
        # ==========================================
        self.teacher_mean = None
        self.teacher_std = None
        
        # ==========================================
        # 5. マルチGPU対応
        # ==========================================
        if self.gpu_manager:
            self.teacher = self.gpu_manager.wrap_model_for_multi_gpu(self.teacher)
            self.student = self.gpu_manager.wrap_model_for_multi_gpu(self.student)
            self.autoencoder = self.gpu_manager.wrap_model_for_multi_gpu(self.autoencoder)
            print(f"マルチGPU対応: {len(self.gpu_manager.available_gpus)}個のGPU使用")
        
        # ==========================================
        # 6. Teacherの設定（学習モード、凍結オプション）
        # ==========================================
        # ★ 公式実装準拠: デフォルトは学習モード
        freeze_backbone = self.backbone_config.get('freeze_backbone', False)
        
        if freeze_backbone:
            # 事前学習済みバックボーン使用時: 完全凍結
            self.teacher.eval()
            for param in self.teacher.parameters():
                param.requires_grad = False
            print("⚠️ Teacherバックボーンを凍結（事前学習済みモデル専用）")
        else:
            # PDN-Small等のランダム初期化時: 学習する（論文・公式実装準拠）
            self.teacher.train()
            print("✅ Teacherも学習します（論文・公式実装準拠）")
        
        # ==========================================
        # 7. 最適化器の設定
        # ==========================================
        # ★ freeze_backboneの設定に応じてOptimizerを変更
        if not freeze_backbone:
            # 公式実装準拠: Teacher + Student を両方最適化
            # PDN-Small等のランダム初期化時はこちら
            self.optimizer_st = torch.optim.Adam(
                list(self.teacher.parameters()) + list(self.student.parameters()),
                lr=self.learning_rate,
                weight_decay=self.weight_decay
            )
            print("✅ Optimizer: Teacher + Student（論文・公式実装準拠）")
        else:
            # 事前学習済みバックボーン使用時: Studentのみ最適化
            self.optimizer_st = torch.optim.Adam(
                self.student.parameters(),
                lr=self.learning_rate,
                weight_decay=self.weight_decay
            )
            print("⚠️ Optimizer: Student only（事前学習済みモデル専用）")
        
        # AutoEncoder最適化器（変更なし）
        self.optimizer_ae = torch.optim.Adam(
            self.autoencoder.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay
        )
        
        # ==========================================
        # 8. データ前処理の設定
        # ==========================================
        self._setup_transforms()
        
        # ==========================================
        # 9. 学習履歴の初期化
        # ==========================================
        self.history = {
            'st_losses': [],
            'ae_losses': [],
            'val_losses': [],
            'epochs': []
        }
        
        # ==========================================
        # 10. 初期化完了の表示
        # ==========================================
        print(f"\n=== 初期化完了 ===")
        print(f"Device: {self.device}")
        print(f"Patch size: {self.patch_size}")
        print(f"Feature dim: {self.feature_dim}")
        print(f"Backbone type: {self.backbone_config['type']}")
        print(f"Learning rate: {self.learning_rate}")
        print(f"Weight decay: {self.weight_decay}")
        
        # GPU情報の表示
        if self.gpu_manager and torch.cuda.is_available():
            print(f"\n{self.gpu_manager.get_memory_info()}")

    def _setup_transforms(self):
        """データ前処理の設定（バックボーンに応じて調整）"""
        backbone_type = self.backbone_config['type']
        
        if backbone_type in ['inatural', 'plantclef_dinov2']:
            try:
                if backbone_type == 'inatural':
                    model_name = self.backbone_config.get('model_name', 'eva02_large_patch14_clip_336.merged2b_ft_inat21')
                    data_config = timm.data.resolve_model_data_config(
                        timm.create_model(model_name, pretrained=True)
                    )
                    print(f"推奨画像サイズ: {data_config['input_size']}")
                    print(f"推奨正規化 - 平均: {data_config['mean']}, 標準偏差: {data_config['std']}")
                    
                    self.transform_train = timm.data.create_transform(**data_config, is_training=True)
                    self.transform_test = timm.data.create_transform(**data_config, is_training=False)
                    self.normalize = transforms.Normalize(
                        mean=data_config['mean'], 
                        std=data_config['std']
                    )
                else:
                    self.transform_train = transforms.Compose([
                        transforms.Resize((self.patch_size, self.patch_size)),
                        transforms.RandomHorizontalFlip(0.5),
                        transforms.RandomVerticalFlip(0.5),
                        transforms.RandomRotation(10),
                        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
                        transforms.ToTensor(),
                    ])
                    
                    self.transform_test = transforms.Compose([
                        transforms.Resize((self.patch_size, self.patch_size)),
                        transforms.ToTensor(),
                    ])
                    
                    self.normalize = transforms.Normalize(
                        mean=[0.485, 0.456, 0.406], 
                        std=[0.229, 0.224, 0.225]
                    )
                    
            except Exception as e:
                print(f"Transform設定エラー、デフォルトを使用: {e}")
                self._setup_default_transforms()
        else:
            self._setup_default_transforms()
    
    def _setup_default_transforms(self):
        """デフォルトのデータ前処理設定"""
        self.transform_train = transforms.Compose([
            transforms.Resize((self.patch_size, self.patch_size)),
            transforms.RandomHorizontalFlip(0.5),
            transforms.RandomVerticalFlip(0.5),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
            transforms.ToTensor(),
        ])
        
        self.transform_test = transforms.Compose([
            transforms.Resize((self.patch_size, self.patch_size)),
            transforms.ToTensor(),
        ])
        
        self.normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    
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
    
    def _compute_teacher_normalization_params(self, train_loader):
        """学習データ全体を使い、Teacherの出力特徴マップの正規化パラメータを計算"""
        print("Teacher正規化パラメータを計算中...")
        teacher_model = self.teacher.module if isinstance(self.teacher, nn.DataParallel) else self.teacher
        teacher_model.eval()
        
        all_features = []
        with torch.no_grad():
            for images, _ in tqdm(train_loader, desc="正規化パラメータ計算"):
                images = images.to(self.device)
                images_norm = self.normalize(images)
                features = teacher_model(images_norm)
                all_features.append(features.cpu())

        all_features = torch.cat(all_features, dim=0)
        
        self.teacher_mean = all_features.mean(dim=(0, 2, 3), keepdim=True).to(self.device)
        self.teacher_std = all_features.std(dim=(0, 2, 3), keepdim=True).to(self.device)
        print("Teacher正規化パラメータ計算完了。")

    def train(self, healthy_image_paths, save_dir=None, visualize=None):
        """モデルの学習を実行するメイン関数"""
        training_config = self.config['training_config']
        save_config = self.config['save_config']
        
        epochs = training_config['epochs']
        batch_size = training_config['base_batch_size']
        validation_split = training_config['validation_split']
        patience = training_config['patience']
        
        if save_dir is None:
            save_dir = save_config['model_dir']
        if visualize is None:
            visualize = save_config['save_training_plots']
        
        print(f"=== 学習開始 ===")
        print(f"エポック数: {epochs}, バッチサイズ: {batch_size}, パッチサイズ: {self.patch_size}")
        
        print("データセットを準備中...")
        all_dataset = SimpleGrapeDataset(
            healthy_image_paths,
            config=self.config,
            transform=self.transform_train,
            is_healthy_only=True
        )
        
        if len(all_dataset) == 0:
            print("エラー: 学習に使用できるパッチが見つかりませんでした。")
            return

        dataset_size = len(all_dataset)
        val_size = int(validation_split * dataset_size)
        train_size = dataset_size - val_size
        
        train_dataset, val_dataset = torch.utils.data.random_split(
            all_dataset, [train_size, val_size],
            generator=torch.Generator().manual_seed(42)
        )
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
        
        print(f"学習データ: 訓練 {len(train_dataset)}パッチ, 検証 {len(val_dataset)}パッチ")
        
        self._compute_teacher_normalization_params(train_loader)
        
        best_val_loss = float('inf')
        patience_counter = 0
        
        os.makedirs(save_dir, exist_ok=True)
        
        for epoch in range(epochs):
            print(f"\n--- エポック {epoch+1}/{epochs} ---")
            
            train_st_loss, train_ae_loss = self._train_epoch(train_loader, epoch)
            val_st_loss, val_ae_loss = self._validate_epoch(val_loader, epoch)
            
            self.history['st_losses'].append(train_st_loss)
            self.history['ae_losses'].append(train_ae_loss)
            self.history['val_losses'].append(val_st_loss + val_ae_loss)
            self.history['epochs'].append(epoch)
            
            print(f'Train Loss - Student: {train_st_loss:.4f}, AE: {train_ae_loss:.4f}')
            print(f'Valid Loss - Student: {val_st_loss:.4f}, AE: {val_ae_loss:.4f}')
            
            current_val_loss = val_st_loss + val_ae_loss
            if current_val_loss < best_val_loss:
                best_val_loss = current_val_loss
                patience_counter = 0
                self.save_model(os.path.join(save_dir, 'best_model.pth'))
                print(f"  -> 検証ロスが改善しました。ベストモデルを保存。({best_val_loss:.4f})")
            else:
                patience_counter += 1
                print(f"  -> 検証ロスが改善しませんでした。(patience: {patience_counter}/{patience})")
                if patience_counter >= patience:
                    print(f'Early stopping at epoch {epoch+1}')
                    break
        
        print("\n学習完了！")
        
        best_model_path = os.path.join(save_dir, 'best_model.pth')
        if os.path.exists(best_model_path):
            print(f"最終的なモデルとして'{best_model_path}'を読み込みます。")
            self.load_model(best_model_path)
        
        if visualize and self.history['epochs']:
            self.plot_training_history(save_dir)

    def _train_epoch(self, train_loader, epoch):
        """1エポックの学習 (公式実装準拠 - 修正版)"""
        # Teacherのモード設定
        if not self.backbone_config.get('freeze_backbone', False):
            self.teacher.train()
        else:
            self.teacher.eval()
        
        self.student.train()
        self.autoencoder.train()
        total_st_loss, total_ae_loss = 0, 0
        
        progress_bar = tqdm(train_loader, desc=f'Epoch {epoch+1} [Train]')
        for images, _ in progress_bar:
            images = images.to(self.device)
            images_norm = self.normalize(images)
            
            # ========================================
            # Teacher出力（全フェーズで共通使用）
            # ========================================
            with torch.no_grad():
                teacher_output = self.teacher(images_norm)
                teacher_output_norm = (teacher_output - self.teacher_mean) / (self.teacher_std + 1e-8)
            
            # ========================================
            # Phase 1: AutoEncoder最適化 (L_AE)
            # ========================================
            ae_output_for_ae = self.autoencoder(images)
            loss_ae = F.mse_loss(ae_output_for_ae, teacher_output_norm)
            
            self.optimizer_ae.zero_grad()
            loss_ae.backward()
            torch.nn.utils.clip_grad_norm_(self.autoencoder.parameters(), max_norm=1.0)
            self.optimizer_ae.step()
            
            # ========================================
            # Phase 2: Student最適化 (L_ST + L_STAE)
            # ========================================
            
            # AutoEncoder出力を再計算（勾配なし）
            with torch.no_grad():
                ae_output_for_student = self.autoencoder(images)
            
            # Student出力（2ヘッド）
            student_output_full = self.student(images_norm)
            student_teacher_part = student_output_full[:, :self.out_channels]
            student_ae_part = student_output_full[:, self.out_channels:]
            
            # L_ST = L_hard + L_penalty
            distance_st = (teacher_output_norm - student_teacher_part) ** 2
            d_hard = torch.quantile(distance_st.view(-1), 0.999)
            loss_hard = torch.mean(distance_st[distance_st >= d_hard])
            
            aug_images = torch.stack([self.random_augmentation(img) for img in images])
            aug_images_norm = self.normalize(aug_images)
            student_aug = self.student(aug_images_norm)[:, :self.out_channels]
            loss_penalty = torch.mean(student_aug ** 2)
            
            loss_st = loss_hard + loss_penalty
            
            # L_STAE
            loss_stae = F.mse_loss(student_ae_part, ae_output_for_student)
            
            # Student最適化
            self.optimizer_st.zero_grad()
            (loss_st + loss_stae).backward()
            torch.nn.utils.clip_grad_norm_(self.student.parameters(), max_norm=1.0)
            if not self.backbone_config.get('freeze_backbone', False):
                torch.nn.utils.clip_grad_norm_(self.teacher.parameters(), max_norm=1.0)
            self.optimizer_st.step()
            
            # ========================================
            # 損失の記録
            # ========================================
            total_st_loss += (loss_st + loss_stae).item()
            total_ae_loss += loss_ae.item()
            progress_bar.set_postfix({
                'ST+STAE': f'{(loss_st + loss_stae).item():.4f}',
                'AE': f'{loss_ae.item():.4f}'
            })
        
        return total_st_loss / len(train_loader), total_ae_loss / len(train_loader)
    
    def _validate_epoch(self, val_loader, epoch):
        """1エポックの検証 (公式実装準拠)"""
        # ★ 検証時は全てのモデルを評価モードに
        self.teacher.eval()
        self.student.eval()
        self.autoencoder.eval()
        total_st_loss, total_ae_loss = 0, 0
        
        with torch.no_grad():
            for images, _ in val_loader:
                images = images.to(self.device)
                images_norm = self.normalize(images)
                
                teacher_output = self.teacher(images_norm)
                teacher_output_norm = (teacher_output - self.teacher_mean) / (self.teacher_std + 1e-8)
                
                student_output_full = self.student(images_norm)
                student_teacher_part = student_output_full[:, :self.out_channels]
                student_ae_part = student_output_full[:, self.out_channels:]
                
                ae_output = self.autoencoder(images)
                
                distance_st = (teacher_output_norm - student_teacher_part) ** 2
                loss_st = torch.mean(distance_st)
                loss_stae = F.mse_loss(student_ae_part, ae_output)
                loss_ae = F.mse_loss(ae_output, teacher_output_norm)
                
                total_st_loss += (loss_st + loss_stae).item()
                total_ae_loss += loss_ae.item()
        
        return total_st_loss / len(val_loader), total_ae_loss / len(val_loader)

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
            'teacher_mean': self.teacher_mean,
            'teacher_std': self.teacher_std,
            'config': self.config,
            'history': self.history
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
        
        if 'teacher_mean' in checkpoint:
            self.teacher_mean = checkpoint['teacher_mean']
        if 'teacher_std' in checkpoint:
            self.teacher_std = checkpoint['teacher_std']
        if 'history' in checkpoint:
            self.history = checkpoint['history']
        
        if 'config' in checkpoint:
            saved_config = checkpoint['config']
            print(f"保存された設定を読み込み: backbone_type={saved_config['backbone_config']['type']}")


# ===============================
# データ探索機能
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
    """ディレクトリ構造を分析して分類状況を表示"""
    if config is None:
        config = DEFAULT_CONFIG['directory_config']
    
    print(f"=== ディレクトリ構造分析: {root_dir} ===")
    
    if not os.path.exists(root_dir):
        print(f"エラー: ディレクトリが存在しません - {root_dir}")
        return None
    
    all_dirs = set()
    for root, dirs, files in os.walk(root_dir):
        for dir_name in dirs:
            all_dirs.add(dir_name.lower() if not config['case_sensitive'] else dir_name)
    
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
# 評価機能（バックボーン対応版）
# ===============================
def evaluate_model(model, healthy_paths, disease_paths, save_dir='/workspace/results'):
    """モデルの定量評価（公式実装準拠）"""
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
            config=model.config,
            transform=model.transform_test, 
            is_healthy_only=False
        )
        healthy_loader = DataLoader(healthy_dataset, batch_size=1, shuffle=False)
        
        with torch.no_grad():
            for images, labels in tqdm(healthy_loader, desc="健康画像処理"):
                if labels.item() == 0:
                    images = images.to(model.device)
                    images_norm = model.normalize(images)
                    
                    teacher_output = model.teacher(images_norm)
                    teacher_norm = (teacher_output - model.teacher_mean) / (model.teacher_std + 1e-8)
                    
                    student_output = model.student(images_norm)
                    student_teacher_part = student_output[:, :model.out_channels]
                    student_ae_part = student_output[:, model.out_channels:]
                    
                    ae_output = model.autoencoder(images)
                    
                    st_score = F.mse_loss(student_teacher_part, teacher_norm, reduction='mean')
                    stae_score = F.mse_loss(student_ae_part, ae_output, reduction='mean')
                    total_score = st_score + stae_score
                    
                    healthy_scores.append(total_score.cpu().item())
    
    # 病気画像のスコア取得
    disease_scores = []
    if disease_paths:
        print("病気画像データセット準備...")
        disease_dataset = SimpleGrapeDataset(
            disease_paths, 
            config=model.config,
            transform=model.transform_test, 
            is_healthy_only=False
        )
        disease_loader = DataLoader(disease_dataset, batch_size=1, shuffle=False)
        
        with torch.no_grad():
            for images, labels in tqdm(disease_loader, desc="病気画像処理"):
                if labels.item() == 1:
                    images = images.to(model.device)
                    images_norm = model.normalize(images)
                    
                    teacher_output = model.teacher(images_norm)
                    teacher_norm = (teacher_output - model.teacher_mean) / (model.teacher_std + 1e-8)
                    
                    student_output = model.student(images_norm)
                    student_teacher_part = student_output[:, :model.out_channels]
                    student_ae_part = student_output[:, model.out_channels:]
                    
                    ae_output = model.autoencoder(images)
                    
                    st_score = F.mse_loss(student_teacher_part, teacher_norm, reduction='mean')
                    stae_score = F.mse_loss(student_ae_part, ae_output, reduction='mean')
                    total_score = st_score + stae_score
                    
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
        mean_diff = np.mean(disease_scores) - np.mean(healthy_scores)
        pooled_std = np.sqrt(((len(healthy_scores)-1)*np.var(healthy_scores) + 
                              (len(disease_scores)-1)*np.var(disease_scores)) / 
                             (len(healthy_scores) + len(disease_scores) - 2))
        cohens_d = mean_diff / pooled_std if pooled_std > 0 else 0
        
        t_stat, p_value = stats.ttest_ind(disease_scores, healthy_scores, equal_var=False)
        
        all_scores = np.concatenate([healthy_scores, disease_scores])
        all_labels = np.concatenate([np.zeros(len(healthy_scores)), np.ones(len(disease_scores))])
        fpr, tpr, thresholds = roc_curve(all_labels, all_scores)
        auc_score = auc(fpr, tpr)
        
        print(f"\n=== 分離性能指標 ===")
        print(f"平均分離度: {mean_diff:.4f}")
        print(f"Cohen's d: {cohens_d:.4f}")
        print(f"統計的有意性: p = {p_value:.6f}")
        print(f"AUC: {auc_score:.4f}")
        
        # 可視化
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        axes[0,0].hist(healthy_scores, bins=30, alpha=0.7, label='Healthy', color='green', density=True)
        axes[0,0].hist(disease_scores, bins=30, alpha=0.7, label='Disease', color='red', density=True)
        axes[0,0].set_xlabel('Anomaly Score')
        axes[0,0].set_ylabel('Density')
        axes[0,0].set_title('Score Distribution Comparison')
        axes[0,0].legend()
        axes[0,0].grid(True, alpha=0.3)
        
        box_data = [healthy_scores, disease_scores]
        box_plot = axes[0,1].boxplot(box_data, labels=['Healthy', 'Disease'], patch_artist=True)
        box_plot['boxes'][0].set_facecolor('lightgreen')
        box_plot['boxes'][1].set_facecolor('lightcoral')
        axes[0,1].set_ylabel('Anomaly Score')
        axes[0,1].set_title('Score Distribution Box Plot')
        axes[0,1].grid(True, alpha=0.3)
        
        axes[1,0].plot(fpr, tpr, linewidth=2, label=f'ROC Curve (AUC = {auc_score:.3f})')
        axes[1,0].plot([0, 1], [0, 1], 'k--', alpha=0.5)
        axes[1,0].set_xlabel('False Positive Rate')
        axes[1,0].set_ylabel('True Positive Rate')
        axes[1,0].set_title('ROC Curve')
        axes[1,0].legend()
        axes[1,0].grid(True, alpha=0.3)
        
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


def predict_single_image(model, image_path, save_dir='/workspace/results', visualize=True):
    """単一画像の詳細予測とマップ生成（バックボーン対応版）"""
    
    if not os.path.exists(image_path):
        print(f"画像が見つかりません: {image_path}")
        return None
    
    print(f"単一画像予測: {os.path.basename(image_path)}")
    
    classification = classify_by_directory_structure(image_path, model.directory_config)
    print(f"ディレクトリベース分類: {classification}")
    
    image = cv2.imread(image_path)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    h, w = image_rgb.shape[:2]
    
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
                
                # Teacher特徴（正規化済み）
                teacher_output = model.teacher(patch_norm)
                teacher_norm = (teacher_output - model.teacher_mean) / (model.teacher_std + 1e-8)
                
                # Student出力（2ヘッド）
                student_output = model.student(patch_norm)
                student_teacher_part = student_output[:, :model.out_channels]
                student_ae_part = student_output[:, model.out_channels:]
                
                # AutoEncoder出力（正規化なし）
                ae_output = model.autoencoder(patch_tensor)
                
                # スコア計算（学習時と同じ方法）
                st_score = F.mse_loss(student_teacher_part, teacher_norm, reduction='mean')
                stae_score = F.mse_loss(student_ae_part, ae_output, reduction='mean')
                combined_score = st_score + stae_score
                
                patch_scores.append(combined_score.cpu().item())
                patch_coords.append((x, y))
    
    patch_scores = np.array(patch_scores)
    base_filename = os.path.splitext(os.path.basename(image_path))[0]
    
    print(f"パッチ数: {len(patch_scores)}")
    if len(patch_scores) > 0:
        print(f"平均異常スコア: {np.mean(patch_scores):.4f}")
        print(f"最大異常スコア: {np.max(patch_scores):.4f}")
        print(f"標準偏差: {np.std(patch_scores):.4f}")
        
        threshold = np.mean(patch_scores) + 2 * np.std(patch_scores)
        high_anomaly_patches = np.sum(patch_scores > threshold)
        anomaly_ratio = high_anomaly_patches / len(patch_scores)
        
        print(f"高異常度パッチ: {high_anomaly_patches} / {len(patch_scores)} ({anomaly_ratio:.1%})")
        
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
        anomaly_map = np.zeros((h, w))
        count_map = np.zeros((h, w))
        
        if len(patch_scores) > 0:
            for score, (x, y) in zip(patch_scores, patch_coords):
                anomaly_map[y:y+patch_size, x:x+patch_size] += score
                count_map[y:y+patch_size, x:x+patch_size] += 1
        
        score_map = anomaly_map / (count_map + 1e-8)
        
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
    
    return {
        'scores': patch_scores,
        'judgment': judgment,
        'confidence': confidence,
        'anomaly_ratio': anomaly_ratio,
        'directory_classification': classification
    }

# ===============================
# 便利関数群
# ===============================
def create_experiment_config(
    data_dir='/workspace/data/chardoney',
    epochs=None,
    batch_size=None,
    patch_size=None,
    stride_ratio=None,
    out_channels=None,
    gpu_ids='auto',
    model_dir=None,
    results_dir=None,
    healthy_dirs=None,
    disease_dirs=None,
    strict_mode=None,
    backbone_type='pdn_small',
    backbone_model_name=None,
    backbone_checkpoint_path=None,
    backbone_pretrained=True,
    freeze_backbone=False
):
    """実験設定辞書を簡単に作成（バックボーン設定対応）"""
    
    config = {
        'data_dir': data_dir,
        'directory_config': DEFAULT_CONFIG['directory_config'].copy(),
        'gpu_config': {
            'use_gpus': gpu_ids
        },
        'training_config': DEFAULT_CONFIG['training_config'].copy(),
        'save_config': DEFAULT_CONFIG['save_config'].copy(),
        'backbone_config': DEFAULT_CONFIG['backbone_config'].copy()
    }
    
    # バックボーン設定
    config['backbone_config']['type'] = backbone_type
    config['backbone_config']['pretrained'] = backbone_pretrained
    config['backbone_config']['freeze_backbone'] = freeze_backbone
    
    if backbone_model_name is not None:
        config['backbone_config']['model_name'] = backbone_model_name
    if backbone_checkpoint_path is not None:
        config['backbone_config']['checkpoint_path'] = backbone_checkpoint_path
    
    # ディレクトリ分類設定
    if healthy_dirs is not None:
        config['directory_config']['healthy_dirs'] = healthy_dirs
    if disease_dirs is not None:
        config['directory_config']['disease_dirs'] = disease_dirs
    if strict_mode is not None:
        config['directory_config']['strict_mode'] = strict_mode
    
    # 学習設定
    if epochs is not None:
        config['training_config']['epochs'] = epochs
    if batch_size is not None:
        config['training_config']['base_batch_size'] = batch_size
    if patch_size is not None:
        config['training_config']['patch_size'] = patch_size
    if stride_ratio is not None:
        config['training_config']['stride_ratio'] = stride_ratio
    if out_channels is not None:
        config['training_config']['out_channels'] = out_channels
    
    # 保存設定
    if model_dir is not None:
        config['save_config']['model_dir'] = model_dir
    if results_dir is not None:
        config['save_config']['results_dir'] = results_dir
    
    return config


def create_original_paper_config(data_dir, **kwargs):
    """EfficientAD元論文準拠の設定を作成 (pdn_smallバックボーン)"""
    print("【設定】論文準拠版（pdn_small、Teacherも学習）を適用します。")
    return create_experiment_config(
        data_dir=data_dir, 
        backbone_type='pdn_small',
        freeze_backbone=False,  # 論文・公式実装準拠: Teacherも学習
        **kwargs
    )


def create_imagenet_config(data_dir='/workspace/data/chardoney', 
                          model_name='resnet50', **kwargs):
    """ImageNet事前学習済みモデル用の設定を作成"""
    print(f"【設定】ImageNet事前学習済みバックボーン（{model_name}）を適用します。")
    return create_experiment_config(
        data_dir=data_dir,
        backbone_type='imagenet',
        backbone_model_name=model_name,
        freeze_backbone=True,  # 事前学習済みなので凍結推奨
        **kwargs
    )


def create_inatural_config(data_dir='/workspace/data/chardoney', **kwargs):
    """iNaturalistモデル用の設定を作成"""
    print("【設定】iNaturalist事前学習済みバックボーンを適用します。")
    return create_experiment_config(
        data_dir=data_dir,
        backbone_type='inatural',
        backbone_model_name='eva02_large_patch14_clip_336.merged2b_ft_inat21',
        freeze_backbone=True,
        **kwargs
    )


def create_plantclef_config(data_dir='/workspace/data/chardoney', 
                           checkpoint_path=None, **kwargs):
    """PlantCLEF DINOv2モデル用の設定を作成"""
    if checkpoint_path is None:
        raise ValueError("PlantCLEF DINOv2にはcheckpoint_pathが必要です")
    
    print("【設定】PlantCLEF DINOv2バックボーンを適用します。")
    return create_experiment_config(
        data_dir=data_dir,
        backbone_type='plantclef_dinov2',
        backbone_checkpoint_path=checkpoint_path,
        backbone_model_name='vit_base_patch14_reg4_dinov2.lvd142m',
        freeze_backbone=True,
        **kwargs
    )


# ===============================
# 統合実験ランナークラス
# ===============================
class ExperimentRunner:
    """統合実験ランナークラス（ディレクトリベース分類対応・バックボーン対応）"""
    
    def __init__(self, config=None):
        self.config = self._merge_config(config)
        validate_config(self.config)
        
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
            print("=== 実験環境セットアップ（バックボーン対応版） ===")
            print(f"パッチサイズ: {self.config['training_config']['patch_size']}")
            print(f"ストライド比率: {self.config['training_config']['stride_ratio']}")
            print(f"バックボーンタイプ: {self.config['backbone_config']['type']}")
            
            torch.manual_seed(42)
            np.random.seed(42)
            random.seed(42)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(42)
            
            self.gpu_manager = GPUManager(self.config['gpu_config'])
            device = self.gpu_manager.primary_device
            
            data_dir = self.config['data_dir']
            print(f"データ検索: {data_dir}")
            
            if not os.path.exists(data_dir):
                raise FileNotFoundError(f"データディレクトリが見つかりません: {data_dir}")
            
            analyze_directory_structure(data_dir, self.config['directory_config'])
            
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
            
            self.model = EfficientAD(
                config=self.config,
                device=device,
                gpu_manager=self.gpu_manager
            )
            
            print(f"モデル初期化完了")
            print(f"Device: {device}")
            print(f"Patch size: {self.model.patch_size}")
            print(f"Feature dim: {self.model.feature_dim}")
            print(f"Backbone type: {self.model.backbone_config['type']}")
            print(self.gpu_manager.get_memory_info())
            
            self.is_setup = True
            return True
            
        except Exception as e:
            print(f"セットアップエラー: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def run_all(self):
        """全実行（セットアップ → 学習 → 評価）"""
        results = {
            'setup': False,
            'training': False,
            'evaluation': None,
            'classification_stats': None,
            'config': self.config,
            'errors': []
        }
        
        if not self.setup():
            results['errors'].append("セットアップ失敗")
            return results
        results['setup'] = True
        results['classification_stats'] = self.classification_stats
        
        if not self.train():
            results['errors'].append("学習失敗")
            return results
        results['training'] = True
        
        eval_results = self.evaluate()
        results['evaluation'] = eval_results
        if eval_results is None:
            results['errors'].append("評価失敗")
        
        return results

    def train(self):
        """学習のみ実行"""
        if not self.is_setup:
            print("エラー: 先にsetup()を実行してください")
            return False
        
        if not self.healthy_paths:
            print("エラー: 健康画像が見つかりません")
            return False
        
        try:
            print(f"\n=== 学習開始（バックボーン対応版） ===")
            print(f"健康画像数: {len(self.healthy_paths)}")
            
            save_dir = self.config['save_config']['model_dir']
            
            self.model.train(
                healthy_image_paths=self.healthy_paths,
                save_dir=save_dir,
                visualize=self.config['save_config']['save_training_plots']
            )
            
            print("学習完了!")
            return True
            
        except Exception as e:
            print(f"学習エラー: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def evaluate(self, model_path=None):
        """評価のみ実行"""
        if not self.is_setup:
            print("エラー: 先にsetup()を実行してください")
            return None
        
        try:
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
            
            print(f"\n=== 評価開始（バックボーン対応版） ===")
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
            import traceback
            traceback.print_exc()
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
            if model_path and os.path.exists(model_path):
                print(f"モデル読み込み: {model_path}")
                self.model.load_model(model_path)
            
            print(f"\n=== 単一画像予測（バックボーン対応版） ===")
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
            import traceback
            traceback.print_exc()
            return None


# ===============================
# 使用例とメイン関数
# ===============================
def example_usage():
    """使用例の表示（バックボーン対応版）"""
    print("""
=== EfficientAD異常検知システム 使用例（バックボーン対応版） ===

# 1. 基本的な使用方法（論文準拠：PDN-Small、Teacherも学習）
from efficientad_paper_version import ExperimentRunner, create_experiment_config

config = create_experiment_config(
    data_dir='/workspace/data/grapes',
    epochs=50,
    patch_size=256,
    backbone_type='pdn_small',   # ランダム初期化
    freeze_backbone=False         # Teacherも学習（論文準拠）
)
runner = ExperimentRunner(config)
results = runner.run_all()

# 2. ImageNet事前学習済みモデルを使用
from efficientad_paper_version import create_imagenet_config

config_imagenet = create_imagenet_config(
    data_dir='/workspace/data/grapes',
    model_name='resnet50',  # or 'efficientnet_b0', 'convnext_base'
    epochs=50,
    patch_size=256
)
runner_imagenet = ExperimentRunner(config_imagenet)
results_imagenet = runner_imagenet.run_all()

# 3. iNaturalistモデルを使用
from efficientad_paper_version import create_inatural_config

config_inat = create_inatural_config(
    data_dir='/workspace/data/grapes',
    epochs=50,
    patch_size=336  # EVA02モデルの推奨サイズ
)
runner_inat = ExperimentRunner(config_inat)
results_inat = runner_inat.run_all()

# 4. PlantCLEF DINOv2モデルを使用
from efficientad_paper_version import create_plantclef_config

config_plant = create_plantclef_config(
    data_dir='/workspace/data/grapes',
    checkpoint_path='./path/to/model_best.pth.tar',
    epochs=50,
    patch_size=224
)
runner_plant = ExperimentRunner(config_plant)
results_plant = runner_plant.run_all()
""")


def main():
    """メイン関数 - コマンドライン実行用（バックボーン対応版）"""
    parser = argparse.ArgumentParser(description='EfficientAD異常検知システム（バックボーン対応版）')
    
    parser.add_argument('--mode', type=str, 
                        choices=['train', 'eval', 'predict', 'all', 'analyze'], 
                        default='all', help='実行モード')
    
    parser.add_argument('--data_dir', type=str, default='/workspace/data/chardoney',
                        help='データディレクトリパス')
    parser.add_argument('--model_path', type=str, help='モデルファイルパス（evalとpredict用）')
    parser.add_argument('--image_path', type=str, help='予測対象画像パス（predict用）')
    
    parser.add_argument('--backbone_type', type=str, 
                        choices=['pdn_small', 'imagenet', 'inatural', 'plantclef_dinov2'],
                        default='pdn_small', help='バックボーンタイプ')
    parser.add_argument('--backbone_model_name', type=str, 
                        default='resnet50',
                        help='バックボーンモデル名')
    parser.add_argument('--backbone_checkpoint_path', type=str, 
                        help='バックボーン重みファイルパス')
    
    parser.add_argument('--epochs', type=int, default=70, help='エポック数')
    parser.add_argument('--batch_size', type=int, default=1, help='バッチサイズ')
    parser.add_argument('--patch_size', type=int, default=256, help='パッチサイズ')
    parser.add_argument('--stride_ratio', type=float, default=0.5, help='ストライド比率')
    
    parser.add_argument('--model_dir', type=str, default='/workspace/models',
                        help='モデル保存ディレクトリ')
    parser.add_argument('--results_dir', type=str, default='/workspace/results',
                        help='結果保存ディレクトリ')
    
    parser.add_argument('--gpu_ids', type=str, default='auto',
                        help='使用するGPU ID (例: 0,1,2 or auto)')
    
    parser.add_argument('--healthy_dirs', type=str, nargs='*', 
                        default=['healthy', 'normal', 'good', 'control', 'negative'],
                        help='健康ディレクトリキーワード')
    parser.add_argument('--disease_dirs', type=str, nargs='*',
                        default=['disease', 'diseased', 'abnormal', 'sick', 'infected', 'positive'],
                        help='病気ディレクトリキーワード')
    
    parser.add_argument('--example', action='store_true', help='使用例を表示')
    
    args = parser.parse_args()
    
    if args.example:
        example_usage()
        return 0
    
    config_kwargs = {
        'data_dir': args.data_dir,
        'epochs': args.epochs,
        'batch_size': args.batch_size,
        'patch_size': args.patch_size,
        'stride_ratio': args.stride_ratio,
        'backbone_type': args.backbone_type,
        'model_dir': args.model_dir,
        'results_dir': args.results_dir,
        'gpu_ids': args.gpu_ids,
        'healthy_dirs': args.healthy_dirs,
        'disease_dirs': args.disease_dirs
    }
    
    if args.backbone_model_name:
        config_kwargs['backbone_model_name'] = args.backbone_model_name
    if args.backbone_checkpoint_path:
        config_kwargs['backbone_checkpoint_path'] = args.backbone_checkpoint_path
    
    try:
        if args.mode == 'analyze':
            directory_config = {
                'healthy_dirs': args.healthy_dirs,
                'disease_dirs': args.disease_dirs,
                'case_sensitive': False,
                'strict_mode': True
            }
            analyze_directory_structure(args.data_dir, directory_config)
            return 0
        
        config = create_experiment_config(**config_kwargs)
        runner = ExperimentRunner(config)
        
        if args.mode == 'train':
            if not runner.setup():
                print("セットアップ失敗")
                return 1
            
            if not runner.train():
                print("学習失敗")
                return 1
            
            print("\n=== 学習完了 ===")
            print(f"モデル保存先: {args.model_dir}")
            
        elif args.mode == 'eval':
            if not args.model_path:
                print("エラー: 評価モードには--model_pathが必要です")
                return 1
            
            if not runner.setup():
                print("セットアップ失敗")
                return 1
            
            eval_results = runner.evaluate(args.model_path)
            if eval_results:
                print(f"\n=== 評価結果 ===")
                print(f"Cohen's d: {eval_results.get('cohens_d', 'N/A'):.4f}")
                print(f"AUC: {eval_results.get('auc_score', 'N/A'):.4f}")
            
        elif args.mode == 'predict':
            if not args.image_path or not args.model_path:
                print("エラー: 予測モードには--image_pathと--model_pathが必要です")
                return 1
            
            if not runner.setup():
                print("セットアップ失敗")
                return 1
            
            result = runner.predict(args.image_path, args.model_path)
            if result:
                print(f"\n=== 予測結果 ===")
                print(f"判定: {result['judgment']}")
                print(f"信頼度: {result['confidence']}")
                print(f"異常領域: {result['anomaly_ratio']:.1%}")
                print(f"ディレクトリ分類: {result['directory_classification']}")
            
        elif args.mode == 'all':
            results = runner.run_all()
            print(f"\n=== 最終結果 ===")
            print(f"バックボーンタイプ: {config['backbone_config']['type']}")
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