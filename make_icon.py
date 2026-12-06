"""icon.png / icon.ico を生成する (pip install pillow)。アイコンを変えたいときはこのファイルを編集して再実行。"""
import numpy as np
from PIL import Image, ImageDraw

S = 1024  # 高解像度で描いて縮小(アンチエイリアス)

# 背景: 角丸の四角 + 斜めグラデーション(藍 → 青緑)
yy, xx = np.mgrid[0:S, 0:S] / (S - 1)
t = (xx + yy) / 2
c0, c1 = np.array([34, 40, 98]), np.array([20, 150, 170])
grad = (c0[None, None, :] * (1 - t[..., None]) + c1[None, None, :] * t[..., None]).astype("uint8")
img = Image.fromarray(grad, "RGB").convert("RGBA")
mask = Image.new("L", (S, S), 0)
ImageDraw.Draw(mask).rounded_rectangle([0, 0, S - 1, S - 1], radius=230, fill=255)
img.putalpha(mask)

d = ImageDraw.Draw(img)
W = (255, 255, 255, 255)
# マイク本体(カプセル)
d.rounded_rectangle([382, 170, 642, 560], radius=130, fill=W)
# グリルの横線(背景色で抜く)
for y in (270, 340, 410):
    d.line([(420, y), (604, y)], fill=(34, 40, 98, 90), width=16)
# ホルダー(U字)・スタンド・台座
d.arc([300, 320, 724, 744], start=0, end=180, fill=W, width=44)
d.rectangle([490, 744, 534, 840], fill=W)
d.rounded_rectangle([382, 826, 642, 872], radius=23, fill=W)
# 録音中を示す赤い丸(右上)
d.ellipse([700, 110, 900, 310], fill=(255, 255, 255, 255))
d.ellipse([722, 132, 878, 288], fill=(240, 64, 64, 255))

img.resize((256, 256), Image.LANCZOS).save("icon.png")
img.resize((256, 256), Image.LANCZOS).save(
    "icon.ico", sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
print("icon.png / icon.ico を生成しました")
