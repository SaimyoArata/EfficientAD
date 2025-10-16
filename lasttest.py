from huggingface_hub import hf_hub_download
import os

# SSL証明書の検証を一時的に無効にする（デバッグ用）
# os.environ['CURL_CA_BUNDLE'] = ''

print("Hugging Face Hubからのファイルダウンロードを試みます...")

try:
    # resnet50の重みファイルをダウンロードしてみる
    model_path = hf_hub_download(repo_id="timm/resnet50.a1_in1k", filename="model.safetensors")
    print(f"✅ ダウンロードに成功しました！ ファイルは {model_path} に保存されました。")
    
except Exception as e:
    print("❌ ダウンロードに失敗しました。")
    print(f"\n--- エラー詳細 ---\n{e}\n------------------")