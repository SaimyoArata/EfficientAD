import timm
import torch
from safetensors.torch import load_file

try:
    # 1. ダウンロード済みの重みファイルのパスを正確に指定
    weights_path = "/root/.cache/huggingface/hub/models--timm--convnext_large_mlp.laion2b_ft_augreg_inat21/snapshots/9b19c95b2a98597667148a79f5bafe203766633b/model.safetensors"

    # 2. モデルの「骨組み」だけを作成 (オンライン接続を明確に無効化)
    print("モデルの骨組みを作成します...")
    model = timm.create_model(
        'convnext_large_mlp.laion2b_ft_augreg_inat21', 
        pretrained=False  
    )
    print("骨組みの作成に成功。")

    # 3. ダウンロード済みの重みファイルを手動で読み込む
    print(f"ローカルの重みファイル '{weights_path}' を読み込みます...")
    # .safetensors ファイルから状態辞書をロード
    state_dict = load_file(weights_path)
    # モデルに状態辞書を適用
    model.load_state_dict(state_dict)
    
    print("\n✅✅ モデルと重みの読み込みに、今度こそ成功しました！✅✅")

    # 動作確認のためにモデルの情報を一部表示
    print("\nモデルの準備が完了しました。")
    # print(model) # 全ての構造を見たい場合はコメントを外してください

except Exception as e:
    print(f"\n❌ 最終手段でもエラーが発生しました。: {e}")