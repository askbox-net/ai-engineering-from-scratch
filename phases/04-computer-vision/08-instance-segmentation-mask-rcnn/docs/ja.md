---
title: "インスタンスセグメンテーション — Mask R-CNN"
subtitle: "Faster R-CNN に小さなマスク枝を 1 つ足すとインスタンスセグメンテーションになる。難所は RoIAlign で、見た目より深い"
author: "AI Engineering from Scratch — Phase 4 / Lesson 08"
lang: ja
---

# はじめに — Mask R-CNN の発想

セマンティックセグメンテーションはクラスごとに 1 マスクを出します。**インスタンスセグメンテーションは物体ごとに 1 マスク**を出します——同じクラスの 2 物体でも別マスクとして区別。個体数のカウント、フレーム間追跡、計測（壁のレンガごと・顕微鏡の細胞ごとのバウンディングボックス）——すべてインスタンスセグメンテーションが必要です。

**Mask R-CNN (He ら 2017)** はこれを「**検出 + マスク**」として再定式化しました。設計が綺麗だったため、その後 5 年間ほぼ全てのインスタンスセグ論文が Mask R-CNN の変種で、torchvision 実装は今も中規模データセットの本番デフォルト。

エンジニアリング上の難所はサンプリング：**コーナーがピクセル境界に揃わない提案ボックスから、固定サイズの特徴領域をどう切り出すか**。これを間違えると mAP の 1 割が消える。**RoIAlign がその答え**。

ゴールは次の4つです。

- Mask R-CNN を端から端まで辿る：backbone・FPN・RPN・**RoIAlign**・box ヘッド・mask ヘッド
- **RoIAlign をゼロから実装**し、RoIPool がなぜ廃れたかを説明
- torchvision `maskrcnn_resnet50_fpn_v2` を本番品質のマスクに使う、出力形式を正しく読む
- 小規模カスタムデータセットへの fine-tune（box・mask ヘッド差し替え、backbone 凍結）

---

# 1. アーキテクチャ

5 つの部品：

1. **Backbone**：ResNet-50/101 を ImageNet で事前学習。stride 4/8/16/32 の階層的特徴マップを生成
2. **FPN（Feature Pyramid Network）**：top-down + lateral 接続で全レベルに $C$ チャンネルの意味豊富な特徴を提供。物体サイズに合う FPN レベルに検出をクエリ
3. **RPN（Region Proposal Network）**：各アンカー位置で「物体があるか？」「ボックスをどう精緻化するか？」を予測する小 Conv ヘッド。**1 画像あたり ~1000 提案**
4. **RoIAlign**：任意の FPN レベルの任意のボックスから固定サイズ（例 7×7）の特徴パッチを **bilinear sampling**（量子化なし）で取り出す
5. **2 つのヘッド**：(a) box ヘッド：ボックス精緻化 + クラス選択、(b) mask ヘッド：提案ごとに 28×28 二値マスク

---

# 2. RoIAlign — なぜ RoIPool を捨てたか

これが Mask R-CNN 最大の貢献です。原論文の Section 3 必読。

```{=latex}
\begin{center}
\begin{tikzpicture}[scale=0.55, font=\tiny]
  % ===== 左：RoIPool（座標を丸める）=====
  \begin{scope}[xshift=0cm]
    \node[font=\scriptsize\bfseries] at (4, 9.5) {RoIPool（旧）};
    \node[font=\tiny, gray] at (4, 8.9) {座標を整数に丸める $\Rightarrow$ ズレ累積};

    % 特徴マップグリッド（8×8）
    \foreach \i in {0,...,7} {
      \draw[gray!40] (0, \i) -- (8, \i);
      \draw[gray!40] (\i, 0) -- (\i, 8);
    }
    \draw[gray!40] (0, 8) -- (8, 8);
    \draw[gray!40] (8, 0) -- (8, 8);

    % 真の浮動小数点ボックス（緑、破線）
    \draw[green!60!black, very thick, dashed] (1.7, 2.3) rectangle (6.3, 6.8);
    \node[green!60!black, font=\tiny] at (4, 7.2) {真のボックス (1.7, 2.3, 6.3, 6.8)};

    % 丸めたボックス（赤、太線）
    \draw[red, very thick] (1, 2) rectangle (6, 7);
    \node[red, font=\tiny, fill=white, inner sep=1pt] at (3.5, 4.5) {丸め後 (1, 2, 6, 7)};

    % グリッドセル分割（赤い線、整数境界）
    \draw[red!70, very thick] (2.7, 2) -- (2.7, 7);
    \draw[red!70, very thick] (4.3, 2) -- (4.3, 7);
    \draw[red!70, very thick] (1, 3.7) -- (6, 3.7);
    \draw[red!70, very thick] (1, 5.3) -- (6, 5.3);
    % さらに丸める
    \draw[red, very thick] (3, 2) -- (3, 7);
    \draw[red, very thick] (4, 2) -- (4, 7);
    \draw[red, very thick] (1, 4) -- (6, 4);
    \draw[red, very thick] (1, 5) -- (6, 5);

    \node[font=\tiny, red, anchor=west] at (8.3, 5) {セル境界も丸め};
    \node[font=\tiny, red, anchor=west] at (8.3, 4.4) {$\Rightarrow$ 各セルで max pool};
  \end{scope}

  % ===== 右：RoIAlign（小数のまま）=====
  \begin{scope}[xshift=15cm]
    \node[font=\scriptsize\bfseries] at (4, 9.5) {RoIAlign（新）};
    \node[font=\tiny, gray] at (4, 8.9) {小数のまま、bilinear 補間};

    % 特徴マップグリッド
    \foreach \i in {0,...,7} {
      \draw[gray!40] (0, \i) -- (8, \i);
      \draw[gray!40] (\i, 0) -- (\i, 8);
    }
    \draw[gray!40] (0, 8) -- (8, 8);
    \draw[gray!40] (8, 0) -- (8, 8);

    % 真の浮動小数点ボックス（緑）
    \draw[green!60!black, very thick] (1.7, 2.3) rectangle (6.3, 6.8);
    \node[green!60!black, font=\tiny] at (4, 7.2) {真のボックス (1.7, 2.3, 6.3, 6.8)};

    % グリッドセル分割（小数のまま、青）
    \draw[blue!70, very thick] (3.23, 2.3) -- (3.23, 6.8);
    \draw[blue!70, very thick] (4.77, 2.3) -- (4.77, 6.8);
    \draw[blue!70, very thick] (1.7, 3.8) -- (6.3, 3.8);
    \draw[blue!70, very thick] (1.7, 5.3) -- (6.3, 5.3);

    % サンプル点（青のドット、各セルに 4 点）
    \foreach \cx in {2.5, 4.0, 5.5} {
      \foreach \cy in {3.0, 4.55, 6.1} {
        \fill[blue!70] (\cx, \cy) circle (0.12);
      }
    }

    \node[font=\tiny, blue!70, anchor=west] at (8.3, 5) {小数セル境界};
    \node[font=\tiny, blue!70, anchor=west] at (8.3, 4.4) {各位置で bilinear 補間};
    \node[font=\tiny, blue!70, anchor=west] at (8.3, 3.8) {$\Rightarrow$ ズレなし};
  \end{scope}

  % 下部キャプション
  \node[font=\tiny, gray, align=center] at (11.5, -1.5)
    {左：浮動小数点ボックスを整数に丸める $\to$ 1 マップピクセル分のズレが累積 \\
     右：小数のまま bilinear サンプリング $\to$ ズレなし\\
     COCO で mask AP が \textbf{3〜4 ポイント}向上、無料の改善};
\end{tikzpicture}
\end{center}
```

**読み方**：

- **左（RoIPool、旧）**：浮動小数点ボックス `(1.7, 2.3, 6.3, 6.8)` を整数 `(1, 2, 6, 7)` に丸め、セル境界もさらに丸める。**ズレが累積**——stride 32 の特徴マップでは元画像の 1 ピクセル分のズレに相当
- **右（RoIAlign、新）**：浮動小数点ボックスをそのまま使い、セル境界も小数、**各セル内 4 点で bilinear 補間**してサンプリング。**ズレなし**

COCO で **mask AP が 3〜4 ポイント無料で向上**。YOLOv7 seg・RT-DETR・Mask2Former、ローカリゼーション重視の検出器はすべて RoIAlign。

---

# 3. RPN を 1 段落で

特徴マップの各位置に $K$ 個の異なるサイズ・形状のアンカーボックスを配置。各アンカーに **objectness スコア** + **回帰オフセット**を予測。スコアで上位 ~1,000 ボックスを残し、IoU 0.7 で NMS、残りをヘッドに渡す。RPN は自分専用ミニ損失で訓練——構造は Lesson 6 の YOLO 損失と同じで、クラスが 2 つ（物体 / 非物体）だけ。

---

# 4. Mask ヘッド

各提案（RoIAlign 後）に対し、mask ヘッドは小さな FCN：

```
4 つの 3×3 Conv → 2× deconv → 1×1 Conv（num_classes 出力チャンネル、28×28）
```

**予測クラスのチャンネルだけ残し、他は無視**——これが「マスク予測 ⊥ 分類」の分離。
28×28 マスクを提案の元ピクセルサイズへ upsample して最終二値マスクを得る。

---

# 5. 損失 — 4 項の合計

$$
\mathcal{L} = \mathcal{L}_{\text{rpn-cls}} + \mathcal{L}_{\text{rpn-box}} + \mathcal{L}_{\text{box-cls}} + \mathcal{L}_{\text{box-reg}} + \mathcal{L}_{\text{mask}}
$$

- `L_rpn_cls`, `L_rpn_box` — RPN の objectness + box 回帰
- `L_box_cls` — head 分類器の (C+1) クラス cross-entropy（背景含む）
- `L_box_reg` — head のボックス精緻化 smooth L1
- `L_mask` — 28×28 マスク出力のピクセル binary cross-entropy

各損失に既定重み、torchvision 実装ではコンストラクタ引数で公開。

---

# 6. torchvision の出力形式

`maskrcnn_resnet50_fpn_v2` は画像ごとの dict のリストを返す：

```python
{
    "boxes":  (N, 4),       # (x1, y1, x2, y2) のピクセル座標
    "labels": (N,),         # クラス ID、0 は背景なので実クラスは 1 から
    "scores": (N,),         # 信頼度スコア
    "masks":  (N, 1, H, W), # 0〜1 の float マスク。0.5 でしきい値処理 → 二値
}
```

マスクは**入力画像と同じ解像度に upsample 済み**——28×28 ヘッド出力は内部で拡大されています。

---

# Build It — RoIAlign をゼロから

これは文章より**コードのほうが分かりやすい**コンポーネント。

```python
import torch
import torch.nn.functional as F

def roi_align_single(feature, box, output_size=7, spatial_scale=1/16.0):
    """
    feature: (C, H, W) — 1 画像分の特徴マップ
    box: (x1, y1, x2, y2) — 元画像のピクセル座標
    output_size: 出力グリッドの辺（box ヘッド 7、mask ヘッド 14）
    spatial_scale: 特徴マップの stride の逆数
    """
    C, H, W = feature.shape
    x1, y1, x2, y2 = [c * spatial_scale - 0.5 for c in box]
    bin_w = (x2 - x1) / output_size
    bin_h = (y2 - y1) / output_size

    grid_y = torch.linspace(y1 + bin_h/2, y2 - bin_h/2, output_size)
    grid_x = torch.linspace(x1 + bin_w/2, x2 - bin_w/2, output_size)
    yy, xx = torch.meshgrid(grid_y, grid_x, indexing="ij")

    # grid_sample 用に正規化座標へ
    gx = 2 * (xx + 0.5) / W - 1
    gy = 2 * (yy + 0.5) / H - 1
    grid = torch.stack([gx, gy], dim=-1).unsqueeze(0)
    sampled = F.grid_sample(feature.unsqueeze(0), grid, mode="bilinear", align_corners=False)
    return sampled.squeeze(0)
```

**すべての数値が bilinear サンプリングされた位置のもの**。丸めなし、量子化なし、勾配が落ちる場所なし。

## torchvision と一致確認

```python
from torchvision.ops import roi_align

feature = torch.randn(1, 16, 50, 50)
boxes = torch.tensor([[0, 10, 20, 100, 90]], dtype=torch.float32)   # (batch_idx, x1, y1, x2, y2)

ours   = roi_align_single(feature[0], boxes[0, 1:].tolist(), 7, 1/4)
theirs = roi_align(feature, boxes, output_size=(7, 7), spatial_scale=1/4,
                   sampling_ratio=1, aligned=True)[0]
print(f"max|diff|: {(ours - theirs).abs().max().item():.3e}")
# `sampling_ratio=1, aligned=True` で 1e-5 以内に一致
```

## 事前学習 Mask R-CNN をロード

```python
import torch
from torchvision.models.detection import (
    maskrcnn_resnet50_fpn_v2, MaskRCNN_ResNet50_FPN_V2_Weights,
)

model = maskrcnn_resnet50_fpn_v2(weights=MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT)
model.eval()
print(f"params: {sum(p.numel() for p in model.parameters()):,}")   # 46M
```

COCO で 91 クラス（背景含む）、実検出は ID 1 から。

## 推論

```python
with torch.no_grad():
    x = torch.randn(3, 400, 600)
    predictions = model([x])
p = predictions[0]
print(f"boxes:  {tuple(p['boxes'].shape)}")
print(f"masks:  {tuple(p['masks'].shape)}")

binary_masks = (p['masks'] > 0.5).squeeze(1)            # (N, H, W) bool
```

## カスタムクラス数でヘッドを差し替え

```python
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor

def build_custom_maskrcnn(num_classes):
    model = maskrcnn_resnet50_fpn_v2(weights=MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT)

    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    model.roi_heads.mask_predictor = MaskRCNNPredictor(in_features_mask, 256, num_classes)
    return model

custom = build_custom_maskrcnn(num_classes=5)            # 4 物体クラス + 背景
```

`num_classes` は**背景クラスを含む**——4 物体クラスなら `num_classes=5`。

## Backbone と FPN を凍結

小データセットでは backbone + FPN を凍結、RPN と 2 ヘッドだけ学習：

```python
def freeze_backbone_and_fpn(model):
    # torchvision Mask R-CNN は FPN を model.backbone.fpn として持つので、
    # model.backbone.parameters() で ResNet と FPN 両方を凍結できる
    for p in model.backbone.parameters():
        p.requires_grad = False
    return model

custom = freeze_backbone_and_fpn(custom)
trainable = sum(p.numel() for p in custom.parameters() if p.requires_grad)
print(f"trainable after freeze: {trainable:,}")
```

500 枚規模のデータセットでは「収束 vs 過学習」の差を生みます。

---

# Use It — 訓練ループ

```python
def train_step(model, images, targets, optimizer):
    model.train()
    loss_dict = model(images, targets)
    losses = sum(loss for loss in loss_dict.values())
    optimizer.zero_grad()
    losses.backward()
    optimizer.step()
    return {k: v.item() for k, v in loss_dict.items()}
```

`targets` は画像ごとの dict のリスト：`boxes`、`labels`、`masks`（`(num_instances, H, W)` の二値テンソル）。
モデルは訓練時は 4 つの損失辞書、評価時は予測リストを返す——`model.training` フラグで切り替わる。

評価は **`pycocotools`** が box と mask の **mAP@IoU=0.5:0.95** を計算。両方見て初めて box ヘッドと mask ヘッドのどちらがボトルネックかわかる。

---

# AIとのつながり

| 概念 | どこで使われるか |
|---|---|
| Mask R-CNN | 産業界の本番インスタンスセグの基準 |
| FPN | 全ての多スケール検出器（YOLO・RetinaNet・DETR）|
| RoIAlign | YOLOv7 seg・RT-DETR・Mask2Former、ローカリゼーション重視全般 |
| Mask2Former / OneFormer | 現代 SOTA、Transformer 系、3 タスク統一 |
| SAM（Segment Anything）| prompt ベースのインスタンスセグ、Vision Foundation Model |
| pycocotools | あらゆる検出・セグメンテーション評価の標準 |

---

# 演習

1. **(易)** `box_iou` ならぬ **RoIAlign** を、100 個のランダムボックスで `torchvision.ops.roi_align` と比較。最大絶対差を報告。RoIPool（2017 年以前の挙動）も走らせ、境界付近のボックスで 1〜2 特徴マップピクセル分発散することを示せ。
2. **(中)** カスタム 50 枚データセット（balloons、fish、pothole、logo のいずれか 2 クラス）で `maskrcnn_resnet50_fpn_v2` を fine-tune。backbone 凍結、20 エポック訓練、**mask AP@0.5** を報告。
3. **(難)** Mask R-CNN の mask ヘッドを **28×28 → 56×56** に置き換え、**mAP@IoU=0.75** を改善前後で測定。境界精度 / メモリのトレードオフから予想される結果と一致するか検証。

---

# 用語集

| 用語 | よく言われる説明 | 本当の意味 |
|---|---|---|
| Mask R-CNN | 「検出 + マスク」 | Faster R-CNN + 提案ごとにクラス別 28×28 マスクを出す小 FCN ヘッド |
| FPN | 「特徴ピラミッド」 | top-down + lateral 接続で全 stride レベルに $C$ ch 意味豊富な特徴 |
| RPN | 「領域提案器」 | 画像あたり ~1,000 個の object/no-object 提案を作る小 Conv ヘッド |
| RoIAlign | 「丸めなし切り出し」 | 任意の小数座標ボックスから固定サイズ特徴グリッドを bilinear サンプリング |
| RoIPool | 「2017 以前の切り出し」 | RoIAlign と同じ目的だがボックス座標を丸める、廃止 |
| Mask AP | 「インスタンス mAP」 | box IoU でなく mask IoU で計算する AP、COCO インスタンスセグの標準 |
| 二値マスクヘッド | 「クラス別マスク」 | 提案ごとにクラス別二値マスクを予測、予測クラスのチャンネルだけ残す |
| 背景クラス | 「クラス 0」 | 「物体なし」キャッチオール、実クラスのインデックスは 1 から |

---

# さらに学ぶ

- He et al. (2017): [Mask R-CNN](https://arxiv.org/abs/1703.06870) — 原論文、Section 3（RoIAlign）必読
- Lin et al. (2017): [FPN: Feature Pyramid Networks](https://arxiv.org/abs/1612.03144) — 全ての現代検出器が使う
- [torchvision Mask R-CNN チュートリアル](https://pytorch.org/tutorials/intermediate/torchvision_tutorial.html) — fine-tune ループのリファレンス
- [Detectron2 model zoo](https://github.com/facebookresearch/detectron2/blob/main/MODEL_ZOO.md) — ほぼ全ての検出・セグメンテーション変種の本番実装と訓練済み重み
