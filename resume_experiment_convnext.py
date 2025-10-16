# resume_experiment_convnext.py
"""実験B: ConvNeXt - エポック1から再開"""
import os
from efficientad_advanced_backbone import ExperimentRunner, create_experiment_config
from datetime import datetime

def main():
    os.makedirs('logs', exist_ok=True)
    
    print("=" * 60)
    print("実験B: ConvNeXt - 学習再開")
    print(f"開始時刻: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)
    
    convnext_weights = "/root/.cache/huggingface/hub/models--timm--convnext_large_mlp.laion2b_ft_augreg_inat21/snapshots/9b19c95b2a98597667148a79f5bafe203766633b/model.safetensors"
    
    # 既存のチェックポイント確認
    checkpoint_path = 'results/exp_B_convnext/best_model.pth'
    
    if os.path.exists(checkpoint_path):
        print(f"\n✓ 既存のチェックポイント発見: {checkpoint_path}")
        import torch
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        if 'history' in checkpoint:
            completed_epochs = len(checkpoint['history']['epochs'])
            print(f"  完了済みエポック数: {completed_epochs}")
            print(f"  最終ST Loss: {checkpoint['history']['st_losses'][-1]:.4f}")
            print(f"  最終AE Loss: {checkpoint['history']['ae_losses'][-1]:.4f}")
            print("\nこのモデルから学習を再開します")
        del checkpoint
    else:
        print("\n! チェックポイントが見つかりません。新規学習を開始します")
    
    # 設定作成
    config = create_experiment_config(
        data_dir="data/chardoney",
        epochs=50,
        batch_size=1,
        patch_size=256,
        stride_ratio=0.5,
        backbone_type='inatural',
        backbone_model_name='convnext_large_mlp',
        backbone_checkpoint_path=convnext_weights,
        model_dir='results/exp_B_convnext',
        results_dir='results/exp_B_convnext_eval',
        gpu_ids='auto'
    )
    
    runner = ExperimentRunner(config)
    
    if not runner.setup():
        print("エラー: セットアップ失敗")
        return False
    
    # チェックポイントから読み込み
    if os.path.exists(checkpoint_path):
        print("\nチェックポイントを読み込んでいます...")
        runner.model.load_model(checkpoint_path)
        print("✓ 読み込み完了")
    
    # 学習再開
    print("\n学習を開始します...")
    if not runner.train():
        print("エラー: 学習失敗")
        return False
    
    print(f"\n✓ 学習完了: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    return True

if __name__ == "__main__":
    main()