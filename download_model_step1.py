from huggingface_hub import hf_hub_download

# ダウンロードしたいモデル名
model_name = 'convnext_large_mlp.laion2b_ft_augreg_inat21'
# Hugging Face Hub上のリポジトリID (通常は "timm/" + モデル名)
repo_id = f"timm/{model_name}"

print(f"'{repo_id}' から重みファイルを手動でダウンロードします...")

try:
    # ファイルをダウンロードし、保存先のパスを取得する
    weights_path = hf_hub_download(
        repo_id=repo_id,
        filename="model.safetensors" # ほとんどの新しいモデルはこのファイル名
    )
    
    print("\n✅ ダウンロードに成功しました！")
    print(f"   重みファイルの保存先パス: {weights_path}")

except Exception as e:
    print(f"\n❌ ダウンロードに失敗しました。: {e}")