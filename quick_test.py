#!/usr/bin/env python
# coding: utf-8

"""
クイック学習テスト - 最小限の確認
"""

import sys
sys.path.insert(0, '/workspace')

print("=" * 60)
print("EfficientAD クイック学習テスト")
print("=" * 60)

# 1. インポートテスト
print("\n[1/4] インポートテスト...")
try:
    from efficientad_paper_version_add_ImageNet_modify import (
        ExperimentRunner,
        create_experiment_config
    )
    print("✅ インポート成功")
except Exception as e:
    print(f"❌ インポート失敗: {e}")
    sys.exit(1)

# 2. 設定作成テスト
print("\n[2/4] 設定作成テスト...")
try:
    config = create_experiment_config(
        data_dir='/workspace/data/chardoney',
        epochs=1,  # 1エポックのみ
        patch_size=256,
        backbone_type='pdn_small',
        model_dir='/workspace/test_models',
        results_dir='/workspace/test_results'
    )
    print("✅ 設定作成成功")
    print(f"   - バックボーン: {config['backbone_config']['type']}")
    print(f"   - Teacher凍結: {config['backbone_config']['freeze_backbone']}")
    print(f"   - バッチサイズ: {config['training_config']['base_batch_size']}")
except Exception as e:
    print(f"❌ 設定作成失敗: {e}")
    sys.exit(1)

# 3. ランナー初期化テスト
print("\n[3/4] ランナー初期化テスト...")
try:
    runner = ExperimentRunner(config)
    print("✅ ランナー初期化成功")
except Exception as e:
    print(f"❌ ランナー初期化失敗: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# 4. セットアップテスト
print("\n[4/4] セットアップテスト...")
try:
    runner.setup()
    print("✅ セットアップ成功")
    print(f"   - 健康画像: {len(runner.healthy_paths)} 枚")
    print(f"   - 病気画像: {len(runner.disease_paths)} 枚")
    print(f"   - デバイス: {runner.model.device}")
except Exception as e:
    print(f"❌ セットアップ失敗: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n" + "=" * 60)
print("🎉 基本テスト全て成功！")
print("=" * 60)
print("\n学習を開始する準備ができました。")
print("\n次のコマンドで実際の学習を開始できます:")
print("python efficientad_paper_version_add_ImageNet_modify.py --mode train --epochs 5")
