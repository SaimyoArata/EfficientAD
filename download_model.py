# import timm
# from huggingface_hub import hf_hub_download

# # おすすめのモデル名
# model_name = 'convnext_large_mlp.laion2b_ft_augreg_inat21'
# repo_id = f"timm/{model_name}"

# try:
#     # 1. 重みファイルを手動でダウンロード
#     print(f"'{repo_id}' から重みファイルを手動でダウンロードします...")
#     weights_path = hf_hub_download(
#         repo_id=repo_id,
#         filename="model.safetensors"
#     )
#     print(f"\n✅ ダウンロード成功！ パス: {weights_path}")

#     # 2. ダウンロードしたローカルファイルからモデルを読み込む
#     print(f"\nローカルファイルからモデルを読み込みます...")
#     model = timm.create_model(model_name, checkpoint_path=weights_path)
    
#     print("\n✅✅ モデルの読み込みに成功しました！✅✅")
#     # print(model) # モデル構造の確認

# except Exception as e:
#     print(f"\n❌ エラーが発生しました: {e}")

import timm
from huggingface_hub import hf_hub_download

# 完全なモデル名（ダウンロード用）
model_name_full = 'convnext_large_mlp.laion2b_ft_augreg_inat21'
# ベースモデル名（モデル作成用）
model_name_base = 'convnext_large_mlp'
repo_id = f"timm/{model_name_full}"

try:
    # 1. 重みファイルを手動でダウンロード
    print(f"'{repo_id}' から重みファイルを手動でダウンロードします...")
    weights_path = hf_hub_download(
        repo_id=repo_id,
        filename="model.safetensors"
    )
    print(f"\n✅ ダウンロード成功！ パス: {weights_path}")

    # 2. ダウンロードしたローカルファイルからモデルを読み込む
    print(f"\nローカルファイルからモデルを読み込みます...")
    model = timm.create_model(
        model_name_base,
        num_classes=10000,  # iNaturalist 2021のクラス数
        checkpoint_path=weights_path,
        pretrained=False
    )
    
    print("\n✅✅ モデルの読み込みに成功しました！✅✅")
    print(f"モデルパラメータ数: {sum(p.numel() for p in model.parameters()):,}")
    print(f"クラス数: {model.num_classes}")
    # print(model)  # モデル構造の確認

except Exception as e:
    print(f"\n❌ エラーが発生しました: {e}")