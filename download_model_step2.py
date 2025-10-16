import timm

# ステップ1で取得した重みファイルのパスをここに貼り付けます
weights_path = "/root/.cache/huggingface/hub/models--timm--convnext_large_mlp.laion2b_ft_augreg_inat21/snapshots/9b19c95b2a98597667148a79f5bafe203766633b/model.safetensors"

# 読み込むモデルの設計図の名前
model_name = 'convnext_large_mlp.laion2b_ft_augreg_inat21'

if "貼り付け" in weights_path:
    print("エラー: 上のコードの 'weights_path' を、ステップ1でコピーしたパスに書き換えてください。")
else:
    try:
        print(f"ローカルファイル '{weights_path}' からモデルを読み込みます...")
        
        # checkpoint_path引数にローカルファイルのパスを指定
        model = timm.create_model(model_name, checkpoint_path=weights_path)
        
        print("\n✅ モデルの読み込みに成功しました！")
        # print(model) # モデルの構造を確認したい場合はコメントを外す

    except Exception as e:
        print(f"\n❌ 読み込みに失敗しました。: {e}")