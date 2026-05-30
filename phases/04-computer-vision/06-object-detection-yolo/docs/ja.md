---
title: "物体検出 — YOLO をゼロから"
subtitle: "検出 = 分類 + 回帰。それを特徴マップの全位置で実行し、Non-Maximum Suppression で重複を除く"
author: "AI Engineering from Scratch — Phase 4 / Lesson 06"
lang: ja
---

# はじめに — 「検出」が支える世界

分類は「この画像は犬」と言います。**検出は「ピクセル (112, 40, 280, 210) に犬、(400, 180, 560, 310) に猫、それ以外には何もない」と言います**。
画像 1 枚に対するラベル 1 個ではなく、**可変個のラベル付きボックスを予測**——この構造変化が、自動運転・監視・文書レイアウト解析・工場画像検査のすべてが依存する違いです。

検出は**vision のエンジニアリングのトレードオフが一度に全部出る**場所でもあります。

- ボックスを正確に → **回帰ヘッド**
- 各ボックスに正しいクラス → **分類ヘッド**
- 何も検出しないときも分かる → **objectness（物体らしさ）スコア**
- 実物 1 個に対し**予測 1 個**にする → **Non-Maximum Suppression (NMS)**

どれを欠いても、見落とし・幻覚ボックス・同じ物体に対する 15 個の微妙にずれた予測が出ます。

YOLO（You Only Look Once、Redmon ら 2016）は、これを**1 回の Conv ネット forward**で実時間実行する設計でした。同じ構造的決定が今も現代検出器（YOLOv8/v9、YOLO-NAS、RT-DETR）の根幹。**コアを学べば全バリアントが同じ部品の並べ替えに見える**。

ゴールは次の4つです。

- グリッドとアンカーの設計が検出を**密予測問題**に変える仕組みを説明、出力テンソルの各数値の意味を言える
- ボックス間の **IoU** を計算、**NMS** をゼロから実装
- 事前学習バックボーンの上に最小 YOLO ヘッドを構築（分類・objectness・回帰の 3 損失）
- 検出メトリック行（precision@0.5、recall、mAP@0.5、mAP@0.5:0.95）を読み、次に回すツマミを選ぶ

---

# 1. 密予測としての検出

分類器は画像 1 枚に C 個の数値を出します。YOLO 風検出器は画像 1 枚に **$(S \times S \times (5 + C))$ 個の数値**を出します。

$S \times S$ グリッドの各セルが **B 個のボックス**を予測。各ボックスは：

- **4 つの数値**：幾何 `tx, ty, tw, th`
- **1 つの数値**：objectness スコア（「このセルに物体の中心があるか？」）
- **C 個の数値**：クラス確率

合計：セルあたり $B \times (5 + C)$。VOC で $S=13, B=2, C=20$ なら**セルあたり 50 数値**。

## なぜグリッドとアンカーか

素朴な回帰は全物体の $(x, y, w, h)$ を絶対座標で予測しようとします。これは Conv ネットには困難——画像を平行移動しても全予測が同じだけ動くわけではないから（各物体は空間的に固定）。

**グリッド**：各 GT ボックスを「中心が落ちるセル」に割り当て、そのセルだけが責任を負う。

**アンカー**：3×3 Conv が 16 ピクセル受容野から 500 ピクセル幅ボックスを回帰するのは無理。代わりに**B 個の事前定義ボックス形状（アンカー）**をセルごとに置き、各アンカーからの微小デルタを予測。

```{=latex}
\begin{center}
\begin{tikzpicture}[scale=0.4, font=\tiny]
  % 入力画像（仮想の犬画像領域）
  \fill[gray!10] (0, 0) rectangle (16, 16);
  \node[font=\scriptsize\bfseries] at (8, 17) {入力画像 416×416};

  % S×S グリッド（13×13 を 8×8 で簡略化）
  \foreach \i in {0,...,7} {
    \draw[gray!50] (0, 2*\i) -- (16, 2*\i);
    \draw[gray!50] (2*\i, 0) -- (2*\i, 16);
  }
  \draw[gray!50] (0, 16) -- (16, 16);
  \draw[gray!50] (16, 0) -- (16, 16);

  % グリッドラベル
  \node[font=\tiny, gray] at (-0.7, 8) {S};
  \node[font=\tiny, gray] at (8, -0.7) {S};

  % 真の犬ボックス（中心 (10, 8) 付近）
  \draw[green!60!black, very thick] (6, 4) rectangle (13, 11);
  \node[green!60!black, font=\tiny, fill=white, inner sep=1pt] at (9.5, 11.5) {真の犬 (GT)};

  % 担当セル（10/2=5, 8/2=4 → セル (5, 4)）強調
  \fill[yellow!40, opacity=0.6] (10, 8) rectangle (12, 10);
  \node[font=\tiny, anchor=north] at (11, 7.8) {担当セル};

  % 担当セルに 3 種のアンカーを描く（中心 (11, 9)）
  \draw[blue!70, very thick]  (10.4, 8.4) rectangle (11.6, 9.6);     % 小
  \draw[orange!80!black, very thick] (9.5, 7.5) rectangle (12.5, 10.5);   % 中（GT に近い）
  \draw[purple!70, very thick] (7, 5) rectangle (15, 13);             % 大

  % アンカー凡例
  \draw[blue!70, very thick] (18, 14) rectangle (19.2, 14.8);
  \node[font=\tiny, anchor=west] at (19.5, 14.4) {小アンカー (30, 60)};
  \draw[orange!80!black, very thick] (18, 12.5) rectangle (19.5, 13.5);
  \node[font=\tiny, anchor=west] at (19.8, 13.0) {中アンカー (75, 170)};
  \draw[purple!70, very thick] (18, 10.5) rectangle (19.8, 12);
  \node[font=\tiny, anchor=west] at (20.1, 11.25) {大アンカー (200, 380)};
  \draw[green!60!black, very thick] (18, 9) rectangle (19.5, 10);
  \node[font=\tiny, anchor=west] at (19.8, 9.5) {GT ボックス};

  % 説明
  \node[font=\tiny, gray, align=left, anchor=north west] at (18, 8.5)
    {1. GT 中心が落ちる\\セルが「担当」\\
     2. そのセルの 3 アンカー\\の中で GT と最も IoU\\が高いもの（橙）が\\「責任ある」アンカー\\
     3. ネットは橙アンカーから\\の小さなデルタを予測};

  % 下のキャプション
  \node[font=\tiny, gray, align=center] at (8, -2.0)
    {セル $(g_x, g_y)$ × アンカー $a$ ごとに $(t_x, t_y, t_w, t_h, \text{obj}, c_1, \ldots, c_C)$ を予測\\
     セル数 $S \times S$、アンカー数 $B$、合計 $S \times S \times B \times (5 + C)$ 数値};
\end{tikzpicture}
\end{center}
```

**読み方**：

- 灰色グリッド = $S \times S$ セル
- 緑のボックス = **真の犬**（ground truth）
- 黄色セル = GT 中心が落ちる「担当」セル
- 担当セル内の 3 つのアンカー = 小（青）・中（橙、GT に最も近い）・大（紫）
- **「責任ある」アンカー = GT との shape IoU が最大のもの**（この例では橙）
- ネットは橙アンカーから小さなデルタを予測すれば、GT に届く

現代検出器は **FPN** で複数解像度を使い、解像度ごとに異なるアンカー集合（浅い高解像度マップに小アンカー、深い低解像度マップに大アンカー）を持つ——同じアイデアの多スケール化です。

---

# 2. 予測のデコード

生の $t_x, t_y, t_w, t_h$ はボックス座標ではなく**回帰ターゲット**——描画前に変換が必要：

$$
\text{cx} = (\sigma(t_x) + g_x) \cdot \text{stride}, \qquad
\text{cy} = (\sigma(t_y) + g_y) \cdot \text{stride}
$$

$$
\text{w} = \text{anchor}_w \cdot \exp(t_w), \qquad
\text{h} = \text{anchor}_h \cdot \exp(t_h)
$$

- `sigmoid` で中心オフセットがセル内に収まる
- `exp` で幅がアンカーから自由にスケール、符号反転なし
- `stride` でグリッド座標をピクセルに戻す

**YOLOv2 以降すべての YOLO で同じデコード**。

---

# 3. IoU と Non-Maximum Suppression

## IoU — 検出の汎用類似度

$$
\text{IoU}(A, B) = \frac{\text{area}(A \cap B)}{\text{area}(A \cup B)}
$$

- IoU = 1：完全一致
- IoU = 0：重なりなし

予測と GT の IoU で**True Positive かどうかを判定**（通常閾値 0.5）、予測同士の IoU で **NMS が重複を消す**。

## NMS — 最高スコアを残し重複を消す

隣接アンカーで訓練された Conv は**同じ物体に対し重複ボックス**を出す。NMS は最大スコアを残し、IoU が閾値を超える他の予測を削除：

```
NMS(boxes, scores, iou_threshold):
    score 降順にソート
    keep = []
    while boxes が空でない:
        最高スコアを取り出し keep に追加
        その IoU > iou_threshold の他のボックスをすべて削除
    return keep
```

典型閾値：物体検出で **0.45**。現代検出器は soft-NMS・DIoU-NMS・あるいは抑制を学習する（RT-DETR）が、構造的目的は同じ。

---

# 4. 損失 — 3 つの足し算

YOLO 損失は重み付き 3 項：

$$
\mathcal{L} = \lambda_{\text{coord}}\,\mathcal{L}_{\text{box}} + \lambda_{\text{obj}}\,\mathcal{L}_{\text{obj}^+} + \lambda_{\text{noobj}}\,\mathcal{L}_{\text{obj}^-} + \lambda_{\text{cls}}\,\mathcal{L}_{\text{cls}}
$$

**物体を含むセル**だけがボックス回帰・分類損失に寄与。**物体を含まないセル**は objectness 損失だけに寄与（モデルに「黙る」よう教える）。

`λ_noobj` は通常**小さい（~0.5）**——大多数のセルが空で、さもなくば総損失を支配するから。

| 項 | 何を学ばせる | 適用先 |
|---|---|---|
| $\mathcal{L}_{\text{box}}$ | 4 数値を GT に合わせる | obj=1 のセルのみ |
| $\mathcal{L}_{\text{obj}^+}$ | objectness を 1 に | obj=1 のセルのみ |
| $\mathcal{L}_{\text{obj}^-}$ | objectness を 0 に | obj=0 のセル |
| $\mathcal{L}_{\text{cls}}$ | クラス確率を one-hot に | obj=1 のセルのみ |

現代版は MSE ボックス損失を **CIoU/DIoU**（IoU を直接最適化）に、クラス不均衡に **Focal Loss** を使うが、**3 部構造は不変**。

---

# 5. 検出メトリック

精度は検出に使えません。代わりに次の 4 つ：

| メトリック | 何を測るか |
|---|---|
| **Precision@IoU=0.5** | TP と分類した予測のうち、本当に正解な割合 |
| **Recall@IoU=0.5** | 実 GT のうち、見つけた割合 |
| **AP@0.5** | IoU 閾値 0.5 での precision-recall 曲線の面積（クラス 1 つに 1 数値） |
| **mAP@0.5:0.95** | IoU 閾値 0.5, 0.55, ..., 0.95 での平均。**COCO メトリック**、最も厳しく情報量が多い |

**4 つすべて報告すること**。

- mAP@0.5 が高く mAP@0.5:0.95 が低い → **粗いローカリゼーション**、ボックス回帰損失を改善
- precision が高く recall が低い → **保守的すぎる**、confidence 閾値を下げる or objectness 重みを増やす

---

# Build It — 実装で確認する

## IoU

```python
import numpy as np

def box_iou(boxes_a, boxes_b):
    ax1, ay1, ax2, ay2 = boxes_a[:, 0], boxes_a[:, 1], boxes_a[:, 2], boxes_a[:, 3]
    bx1, by1, bx2, by2 = boxes_b[:, 0], boxes_b[:, 1], boxes_b[:, 2], boxes_b[:, 3]

    inter_x1 = np.maximum(ax1[:, None], bx1[None, :])
    inter_y1 = np.maximum(ay1[:, None], by1[None, :])
    inter_x2 = np.minimum(ax2[:, None], bx2[None, :])
    inter_y2 = np.minimum(ay2[:, None], by2[None, :])

    inter_w = np.clip(inter_x2 - inter_x1, 0, None)
    inter_h = np.clip(inter_y2 - inter_y1, 0, None)
    inter = inter_w * inter_h

    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union = area_a[:, None] + area_b[None, :] - inter
    return inter / np.clip(union, 1e-8, None)
```

$N_a \times N_b$ のペア IoU 行列を返す。

## NMS

```python
def nms(boxes, scores, iou_threshold=0.45):
    order = np.argsort(-scores)
    keep = []
    while len(order) > 0:
        i = order[0]
        keep.append(i)
        if len(order) == 1:
            break
        rest = order[1:]
        ious = box_iou(boxes[[i]], boxes[rest])[0]
        order = rest[ious <= iou_threshold]
    return np.array(keep, dtype=np.int64)
```

決定的、ソートの $O(N \log N)$、`torchvision.ops.nms` と同一の挙動。

## エンコード／デコード

```python
def sigmoid(x): return 1.0 / (1.0 + np.exp(-x))

def encode(box_xyxy, cell_x, cell_y, stride, anchor_wh):
    x1, y1, x2, y2 = box_xyxy
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    w, h = x2 - x1, y2 - y1
    tx = cx / stride - cell_x
    ty = cy / stride - cell_y
    tw = np.log(w / anchor_wh[0] + 1e-8)
    th = np.log(h / anchor_wh[1] + 1e-8)
    return np.array([tx, ty, tw, th])

def decode(tx_ty_tw_th, cell_x, cell_y, stride, anchor_wh):
    tx, ty, tw, th = tx_ty_tw_th
    cx = (sigmoid(tx) + cell_x) * stride
    cy = (sigmoid(ty) + cell_y) * stride
    w  = anchor_wh[0] * np.exp(tw)
    h  = anchor_wh[1] * np.exp(th)
    return np.array([cx - w/2, cy - h/2, cx + w/2, cy + h/2])
```

## 最小 YOLO ヘッド

```python
import torch, torch.nn as nn

class YOLOHead(nn.Module):
    def __init__(self, in_c, num_anchors, num_classes):
        super().__init__()
        self.num_anchors = num_anchors
        self.num_classes = num_classes
        self.conv = nn.Conv2d(in_c, num_anchors * (5 + num_classes), kernel_size=1)

    def forward(self, x):
        n, _, h, w = x.shape
        y = self.conv(x)
        y = y.view(n, self.num_anchors, 5 + self.num_classes, h, w)
        return y.permute(0, 3, 4, 1, 2).contiguous()
```

出力形状：`(N, H, W, num_anchors, 5 + C)`。最後の次元が `[tx, ty, tw, th, obj, cls_0, ..., cls_{C-1}]`。

## GT 割り当て

```python
def assign_targets(boxes_xyxy, classes, anchors, stride, grid_size, num_classes):
    num_anchors = len(anchors)
    target = np.zeros((grid_size, grid_size, num_anchors, 5 + num_classes), dtype=np.float32)
    has_obj = np.zeros((grid_size, grid_size, num_anchors), dtype=bool)

    for box, cls in zip(boxes_xyxy, classes):
        x1, y1, x2, y2 = box
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        gx, gy = int(cx / stride), int(cy / stride)
        bw, bh = x2 - x1, y2 - y1

        # アンカー選択：shape IoU が最大のもの
        ious = np.array([
            (min(bw, aw) * min(bh, ah)) / (bw*bh + aw*ah - min(bw, aw) * min(bh, ah))
            for aw, ah in anchors
        ])
        best = int(np.argmax(ious))
        aw, ah = anchors[best]

        target[gy, gx, best, 0] = cx / stride - gx
        target[gy, gx, best, 1] = cy / stride - gy
        target[gy, gx, best, 2] = np.log(bw / aw + 1e-8)
        target[gy, gx, best, 3] = np.log(bh / ah + 1e-8)
        target[gy, gx, best, 4] = 1.0                          # objectness
        target[gy, gx, best, 5 + cls] = 1.0                    # class one-hot
        has_obj[gy, gx, best] = True
    return target, has_obj
```

アンカー選択は「GT との shape IoU 最大」——v2/v3 と同じシンプル戦略。v5+ は task-aligned matching や dynamic k を使うがアイデアは延長線上。

## 3 損失

```python
def yolo_loss(pred, target, has_obj,
              lambda_coord=5.0, lambda_obj=1.0, lambda_noobj=0.5, lambda_cls=1.0):
    has_obj_t = torch.from_numpy(has_obj).bool()
    target_t  = torch.from_numpy(target).float()

    # box-regression: obj=1 のセルのみ
    loss_box = torch.nn.functional.mse_loss(
        pred[..., :4][has_obj_t], target_t[..., :4][has_obj_t], reduction="sum")

    # objectness: pos と neg を分離
    obj_pred, obj_true = pred[..., 4], target_t[..., 4]
    loss_obj_pos = torch.nn.functional.binary_cross_entropy_with_logits(
        obj_pred[has_obj_t], obj_true[has_obj_t], reduction="sum")
    loss_obj_neg = torch.nn.functional.binary_cross_entropy_with_logits(
        obj_pred[~has_obj_t], obj_true[~has_obj_t], reduction="sum")

    # classification: obj=1 のセルのみ
    loss_cls = torch.nn.functional.binary_cross_entropy_with_logits(
        pred[..., 5:][has_obj_t], target_t[..., 5:][has_obj_t], reduction="sum")

    return (lambda_coord * loss_box + lambda_obj * loss_obj_pos
            + lambda_noobj * loss_obj_neg + lambda_cls * loss_cls)
```

**`λ_coord=5, λ_noobj=0.5`** は YOLOv1 原典のままで今も十分なデフォルト。

## 推論パイプライン

```python
def postprocess(pred, anchors, stride, conf_threshold=0.25, iou_threshold=0.45):
    pred = pred.detach().cpu().numpy()
    boxes, scores, classes = [], [], []
    for gy in range(pred.shape[1]):
        for gx in range(pred.shape[2]):
            for a in range(len(anchors)):
                tx, ty, tw, th, obj, *cls = pred[0, gy, gx, a]
                score = sigmoid(obj) * sigmoid(np.array(cls)).max()
                if score < conf_threshold: continue
                cls_idx = int(np.argmax(cls))
                cx = (sigmoid(tx) + gx) * stride
                cy = (sigmoid(ty) + gy) * stride
                w  = anchors[a][0] * np.exp(tw)
                h  = anchors[a][1] * np.exp(th)
                boxes.append([cx-w/2, cy-h/2, cx+w/2, cy+h/2])
                scores.append(float(score)); classes.append(cls_idx)
    if not boxes:
        return np.zeros((0, 4)), np.zeros((0,)), np.zeros((0,), dtype=int)
    boxes, scores, classes = map(np.array, (boxes, scores, classes))
    keep = nms(boxes, scores, iou_threshold)
    return boxes[keep], scores[keep], classes[keep]
```

**head → decode → 閾値 → NMS** — これが評価パス全部。

---

# Use It — torchvision と ultralytics

## Faster R-CNN（torchvision）

```python
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2

model = fasterrcnn_resnet50_fpn_v2(weights="DEFAULT").eval()
with torch.no_grad():
    preds = model([torch.randn(3, 400, 600)])
print(preds[0]["boxes"].shape, preds[0]["scores"].shape, preds[0]["labels"].shape)
```

## YOLOv8（ultralytics、実時間推論の標準）

```python
from ultralytics import YOLO
model = YOLO("yolov8n.pt")
results = model(img)
```

デコードと NMS は内部処理、上で作ったのと同じ `boxes / scores / labels` の 3 つ組が返ります。

---

# AIとのつながり

| 概念 | どこで使われるか |
|---|---|
| Grid + Anchor | YOLO 系全バージョン、SSD、RetinaNet |
| Anchor-free（FCOS, CenterNet）| ヘッドの簡素化、grid のみ・anchor なし |
| IoU + NMS | あらゆる検出パイプライン |
| Objectness | 「物体らしさ」ゲート、binary 検出にも転用 |
| FPN（多スケール） | 検出・セグメンテーション・パノプティック |
| Focal Loss | クラス不均衡の RetinaNet・SAM |
| CIoU/DIoU | YOLOv4+ のボックス損失標準 |
| DETR / RT-DETR | アンカーを排し、Transformer で集合予測 |

---

# 演習

1. **(易)** `box_iou` を実装し、1,000 ペアで `torchvision.ops.box_iou` と比較。最大絶対差が `1e-6` 未満であることを検証。
2. **(中)** `yolo_loss` の MSE ボックス損失を **CIoU** 版に書き換え。100 枚の合成データセットで「CIoU が同エポック数で MSE より高い mAP@0.5:0.95」に収束することを示せ。
3. **(難)** **マルチスケール推論**を実装：同画像を 3 解像度でモデルに通し、ボックス予測を結合してから NMS を 1 回実行。シングルスケール推論との mAP 差を測定。

---

# 用語集

| 用語 | よく言われる説明 | 本当の意味 |
|---|---|---|
| アンカー | 「ボックス事前形状」 | 各セルに置く事前定義ボックス。ネットはそこからのデルタを予測 |
| IoU | 「重なり」 | 2 ボックスの intersection / union。検出の汎用類似度 |
| NMS | 「重複除去」 | 最高スコア予測を保ち、IoU 閾値を超える残りを削除する貪欲アルゴリズム |
| Objectness | 「ここに何かあるか」 | アンカー × セルごとのスカラー、「物体中心がこのセルか」 |
| Grid stride | 「ダウンサンプル率」 | グリッドセルあたりのピクセル。416 px 入力で 13 グリッドなら stride 32 |
| mAP | 「平均 AP」 | precision-recall 曲線下面積をクラス（と COCO では IoU 閾値）平均 |
| AP@0.5 | 「PASCAL VOC AP」 | IoU 閾値 0.5 での AP、緩い指標 |
| mAP@0.5:0.95 | 「COCO AP」 | IoU 閾値 0.5〜0.95 ステップ 0.05 で平均、厳しい現代標準 |

---

# さらに学ぶ

- Redmon et al. (2016): [YOLOv1](https://arxiv.org/abs/1506.02640) — 原論文、以降の YOLO はすべてこの構造の改良
- Redmon & Farhadi (2018): [YOLOv3](https://arxiv.org/abs/1804.02767) — multi-scale FPN ヘッド導入、図が最も明快
- [Ultralytics YOLOv8 docs](https://docs.ultralytics.com) — 現代の本番リファレンス、データ形式・拡張・訓練レシピ
- Jonathan Hui: [The Illustrated Guide to Object Detection](https://jonathan-hui.medium.com/object-detection-series-24d03a12f904) — DETR・RetinaNet・FCOS・YOLO の関係を平易に解説
