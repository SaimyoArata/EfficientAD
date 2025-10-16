import timm

# 'inat'を名前に含む、事前学習済みのモデルをリストアップ
inat_models = timm.list_models('*inat*', pretrained=True)

for model in inat_models:
    print(model)