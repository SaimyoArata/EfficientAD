# run_experiment_B_convnext.py
"""実験B: ConvNeXt (iNaturalist) - 学習のみ"""
import os
from efficientad_advanced_backbone import ExperimentRunner, create_experiment_config

def main():
    print("=" * 60)
    print("実験B: ConvNeXt (iNaturalist) - 学習")
    print("=" * 60)
    
    # パス設定
    convnext_weights = "/root/.cache/huggingface/hub/models--timm--convnext_large_mlp.laion2b_ft_augreg_inat21/snapshots/9b19c95b2a98597667148a79f5bafe203766633b/model.safetensors"
    data_dir = "data/chardoney"  # 実際のパスに変更してください
    
    # 設定パラメータ
    print("\n設定パラメータ:")
    print(f"  データ: {data_dir}")
    print(f"  エポック数: 50")
    print(f"  バッチサイズ: 1")
    print(f"  パッチサイズ: 256")
    print(f"  ストライド比率: 0.5")
    print(f"  バックボーン: ConvNeXt (iNaturalist)")
    print()
    
    # 設定作成
    config = create_experiment_config(
        data_dir=data_dir,
        epochs=50,
        batch_size=1,
        patch_size=256,
        stride_ratio=0.5,
        backbone_type='inatural',
        backbone_model_name='convnext_large_mlp',
        backbone_checkpoint_path=convnext_weights,
        model_dir='results/exp_B_convnext',
        results_dir='results/exp_B_convnext_eval',
        gpu_ids='auto'  # 利用可能なGPUを自動選択
    )
    
    # 実験ランナー作成
    runner = ExperimentRunner(config)
    
    # セットアップ
    print("=" * 60)
    print("セットアップ開始")
    print("=" * 60)
    if not runner.setup():
        print("エラー: セットアップに失敗しました")
        return None
    
    # 学習のみ実行
    print("\n" + "=" * 60)
    print("学習開始")
    print("=" * 60)
    if not runner.train():
        print("エラー: 学習に失敗しました")
        return None
    
    # 完了メッセージ
    print("\n" + "=" * 60)
    print("実験B 学習完了！")
    print("=" * 60)
    print("\n保存先:")
    print(f"  モデル: results/exp_B_convnext/best_model.pth")
    print(f"  学習履歴グラフ: results/exp_B_convnext/training_history.png")
    print()
    print("評価を実行する場合:")
    print("  python run_experiment_B_convnext.py --mode eval")
    print()
    print("または、以下のコマンドで評価:")
    print("  python efficientad_advanced_backbone.py --mode eval \\")
    print("      --data_dir data/your_grape_dataset \\")
    print("      --model_path results/exp_B_convnext/best_model.pth \\")
    print("      --backbone_type inatural \\")
    print(f"      --backbone_checkpoint_path {convnext_weights}")
    
    return True

if __name__ == "__main__":
    success = main()
    if success:
        print("\n✓ 学習が正常に完了しました")
    else:
        print("\n✗ 学習中にエラーが発生しました")