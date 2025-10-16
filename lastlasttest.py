import timm

# iNaturalistで事前学習されたモデル名の正しい例
inat_model_names = [
    'vit_large_patch14_clip_336.laion2b_ft_augreg_inat21',
    'convnext_large_mlp.laion2b_ft_augreg_inat21',
    'resnet50.a1_in1k_ft_inat18', # iNaturalist 2018で学習されたResNet
]

print("iNaturalistモデルの読み込みテストを開始します...\n")

for model_name in inat_model_names:
    try:
        print(f"--- '{model_name}' の読み込みを試みます ---")
        # pretrained=Trueでモデルを読み込む
        model = timm.create_model(model_name, pretrained=True)
        print(f"✅ '{model_name}' の読み込みに成功しました！")
        # １つでも成功すれば十分な場合は、以下の行のコメントを外してください
        # break 
    except Exception as e:
        print(f"❌ '{model_name}' の読み込み中にエラーが発生しました。")
        print(f"   エラー内容: {e}\n")