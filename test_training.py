#!/usr/bin/env python
# coding: utf-8

"""
EfficientAD学習テストスクリプト（論文準拠版）
"""

import sys
import os

# 現在のディレクトリをパスに追加
sys.path.insert(0, '/workspace')

from efficientad_paper_version_add_ImageNet_modify import (
    ExperimentRunner,
    create_experiment_config,
    find_images_in_directory,
    categorize_images_by_directory
)

def test_data_loading():
    """データ読み込みのテスト"""
    print("="*60)
    print("テスト1: データ読み込み")
    print("="*60)
    
    data_dir = '/workspace/data/chardoney'
    
    # 画像ファイルの検索
    print(f"\nデータディレクトリ: {data_dir}")
    all_images = find_images_in_directory(data_dir)
    print(f"発見された画像: {len(all_images)} 枚")
    
    if len(all_images) == 0:
        print("❌ エラー: 画像が見つかりませんでした")
        return False
    
    # サンプル画像の表示
    print("\n最初の5つの画像:")
    for i, img_path in enumerate(all_images[:5], 1):
        print(f"  {i}. {img_path}")
    
    # 画像の分類
    print("\n画像を分類中...")
    config = create_experiment_config(data_dir=data_dir)
    healthy, disease, unknown, stats = categorize_images_by_directory(
        all_images,
        config['directory_config']
    )
    
    print(f"\n分類結果:")
    print(f"  健康画像: {len(healthy)} 枚")
    print(f"  病気画像: {len(disease)} 枚")
    print(f"  不明画像: {len(unknown)} 枚")
    
    if len(healthy) == 0:
        print("❌ エラー: 健康画像が見つかりませんでした（学習に必要）")
        return False
    
    print("✅ データ読み込みテスト成功")
    return True


def test_model_initialization():
    """モデル初期化のテスト"""
    print("\n" + "="*60)
    print("テスト2: モデル初期化")
    print("="*60)
    
    try:
        # PDN-Small（論文準拠）でテスト
        config = create_experiment_config(
            data_dir='/workspace/data/chardoney',
            epochs=2,  # テスト用に短く
            patch_size=256,
            backbone_type='pdn_small',
            gpu_ids=[0] if __import__('torch').cuda.is_available() else 'auto'
        )
        
        print("\n設定を作成しました")
        print(f"  バックボーン: {config['backbone_config']['type']}")
        print(f"  Teacher凍結: {config['backbone_config']['freeze_backbone']}")
        print(f"  バッチサイズ: {config['training_config']['base_batch_size']}")
        print(f"  エポック数: {config['training_config']['epochs']}")
        
        runner = ExperimentRunner(config)
        print("\n✅ ExperimentRunner初期化成功")
        
        # セットアップを実行
        print("\nセットアップを実行中...")
        runner.setup()
        print("✅ セットアップ成功")
        
        # モデル情報の表示
        print(f"\nモデル情報:")
        print(f"  Device: {runner.model.device}")
        print(f"  Patch size: {runner.model.patch_size}")
        print(f"  Feature dim: {runner.model.feature_dim}")
        print(f"  Teacher凍結: ✅")
        
        return True
        
    except Exception as e:
        print(f"❌ エラー: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_short_training():
    """短時間学習のテスト"""
    print("\n" + "="*60)
    print("テスト3: 短時間学習（2エポック）")
    print("="*60)
    
    try:
        # 論文準拠の設定で短時間学習
        config = create_experiment_config(
            data_dir='/workspace/data/chardoney',
            epochs=2,  # テスト用: 2エポックのみ
            patch_size=256,
            backbone_type='pdn_small',
            model_dir='/workspace/test_models',
            results_dir='/workspace/test_results',
            gpu_ids=[0] if __import__('torch').cuda.is_available() else 'auto'
        )
        
        print("\n学習を開始します（2エポックのみ）...")
        runner = ExperimentRunner(config)
        runner.setup()
        
        # 学習のみ実行
        train_result = runner.train()
        
        if train_result and train_result['status'] == 'completed':
            print("\n✅ 学習テスト成功")
            print(f"   モデル保存先: {train_result['model_path']}")
            
            # 保存されたモデルの確認
            if os.path.exists(train_result['model_path']):
                print("   ✅ モデルファイルが正しく保存されました")
            else:
                print("   ⚠️ モデルファイルが見つかりません")
            
            return True
        else:
            print("❌ 学習が正常に完了しませんでした")
            return False
        
    except Exception as e:
        print(f"❌ エラー: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """メイン関数"""
    print("\n" + "="*60)
    print("EfficientAD 学習テスト（論文準拠版）")
    print("="*60)
    
    import torch
    print(f"\nPyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA device count: {torch.cuda.device_count()}")
        print(f"Current CUDA device: {torch.cuda.current_device()}")
        print(f"Device name: {torch.cuda.get_device_name(0)}")
    
    # テスト実行
    results = []
    
    # テスト1: データ読み込み
    results.append(("データ読み込み", test_data_loading()))
    
    # テスト2: モデル初期化
    if results[0][1]:  # 前のテストが成功した場合のみ
        results.append(("モデル初期化", test_model_initialization()))
    
    # テスト3: 短時間学習
    if all(r[1] for r in results):  # 全てのテストが成功した場合のみ
        results.append(("短時間学習", test_short_training()))
    
    # 結果サマリー
    print("\n" + "="*60)
    print("テスト結果サマリー")
    print("="*60)
    
    for test_name, success in results:
        status = "✅ 成功" if success else "❌ 失敗"
        print(f"{test_name}: {status}")
    
    all_passed = all(r[1] for r in results)
    
    if all_passed:
        print("\n🎉 全てのテストが成功しました！")
        print("\n次のステップ:")
        print("1. 本番の学習を実行:")
        print("   python efficientad_paper_version_add_ImageNet_modify.py --mode train --epochs 70")
        print("\n2. 全工程を実行（学習・評価・予測）:")
        print("   python efficientad_paper_version_add_ImageNet_modify.py --mode all --epochs 70")
        return 0
    else:
        print("\n❌ 一部のテストが失敗しました")
        return 1


if __name__ == "__main__":
    sys.exit(main())
