---
title: "セマンティックセグメンテーション — U-Net"
subtitle: "セグメンテーションは「全ピクセルへの分類」。U-Net は下りエンコーダ+上りデコーダ+スキップ接続でこれを実現した設計"
author: "AI Engineering from Scratch — Phase 4 / Lesson 07"
lang: ja
---

# はじめに — なぜセグメンテーションが必要か

分類は画像 1 枚にラベル 1 個。検出は画像 1 枚にボックスをいくつか。**セグメンテーションは 1 ピクセルに 1 ラベル**。入力 $H \times W$ に対し出力は $H \times W$（セマンティック）または $H \times W \times N_{\text{instances}}$（インスタンス）——**画像 1 枚あたり数百万予測**です。

この構造こそ、**ほぼ全ての密予測 vision 製品**を支える理由：

- **医療画像**：腫瘍マスク
- **自動運転**：道路・車線・障害物
- **衛星**：建物フットプリント・農作物境界
- **文書解析**：レイアウト領域
- **ロボティクス**：把持可能領域

どれもボックスで囲むだけでは解けない——**正確な輪郭**が必要です。

アーキテクチャ上の問題はシンプル：ネットには**画像のグローバル文脈**（どんなシーンか）と**ローカルピクセル詳細**（このピクセルは道路か歩道か）を**同時に**見せる必要がある。
標準 CNN は空間圧縮で文脈を得るが、詳細を捨てる。**U-Net がこれを解決した設計**。

ゴールは次の4つです。

- **セマンティック / インスタンス / パノプティック**の違いと、問題に応じた選択
- エンコーダ + bottleneck + 転置 Conv デコーダ + スキップ接続の U-Net を PyTorch でゼロから構築
- ピクセル単位 cross-entropy・**Dice 損失**・両者の組み合わせ（医療・産業のデファクト）を実装
- クラス別 IoU/Dice メトリックを読み、悪いスコアの原因が小物体 recall・境界精度・クラス不均衡のどれかを診断

---

# 1. セマンティック vs インスタンス vs パノプティック

| タイプ | 内容 |
|---|---|
| **セマンティック** | 「このピクセルは道路、こっちのピクセルは車」。隣り合う 2 台の車は**ひと塊のブロブ**になる |
| **インスタンス** | 「このピクセルは車 #3、こっちは車 #5」。背景（stuff = 空・道路・草）は無視 |
| **パノプティック** | 両者を統合：全ピクセルにクラスラベル、全インスタンスに固有 ID。stuff も things もセグメント |

本レッスンはセマンティック。次レッスン（Mask R-CNN）でインスタンス。

---

# 2. U-Net の U 字構造

```{=latex}
\begin{center}
\begin{tikzpicture}[scale=0.65, font=\scriptsize,
  enc/.style={draw, rounded corners=2pt, fill=blue!15, minimum height=7mm, minimum width=18mm, align=center, font=\tiny},
  bot/.style={draw, rounded corners=2pt, fill=orange!20, minimum height=7mm, minimum width=18mm, align=center, font=\tiny},
  dec/.style={draw, rounded corners=2pt, fill=green!15, minimum height=7mm, minimum width=18mm, align=center, font=\tiny},
  arr/.style={->, thick}
]
  % ===== 左：エンコーダ（下り）=====
  \node[enc] (e1) at (0, 7) {64 ch\\$H \times W$};
  \node[enc] (e2) at (0, 5.5) {128 ch\\$H/2 \times W/2$};
  \node[enc] (e3) at (0, 4) {256 ch\\$H/4 \times W/4$};
  \node[enc] (e4) at (0, 2.5) {512 ch\\$H/8 \times W/8$};

  \draw[arr, blue!70] (e1) -- node[left, font=\tiny]{Down 2×} (e2);
  \draw[arr, blue!70] (e2) -- node[left, font=\tiny]{Down 2×} (e3);
  \draw[arr, blue!70] (e3) -- node[left, font=\tiny]{Down 2×} (e4);

  % ===== 底：ボトルネック =====
  \node[bot] (b) at (3, 1) {1024 ch\\$H/16 \times W/16$};
  \draw[arr, blue!70] (e4) -- (b);

  % ===== 右：デコーダ（上り）=====
  \node[dec] (d4) at (6, 2.5) {512 ch\\$H/8 \times W/8$};
  \node[dec] (d3) at (6, 4) {256 ch\\$H/4 \times W/4$};
  \node[dec] (d2) at (6, 5.5) {128 ch\\$H/2 \times W/2$};
  \node[dec] (d1) at (6, 7) {64 ch\\$H \times W$};

  \draw[arr, green!50!black] (b) -- (d4);
  \draw[arr, green!50!black] (d4) -- node[right, font=\tiny]{Up 2× + Conv} (d3);
  \draw[arr, green!50!black] (d3) -- node[right, font=\tiny]{Up 2× + Conv} (d2);
  \draw[arr, green!50!black] (d2) -- node[right, font=\tiny]{Up 2× + Conv} (d1);

  % ===== スキップ接続（赤い破線、エンコーダ → デコーダ）=====
  \draw[->, red!70, very thick, dashed] (e1.east) -- node[above, font=\tiny]{skip (concat)} (d1.west);
  \draw[->, red!70, very thick, dashed] (e2.east) -- (d2.west);
  \draw[->, red!70, very thick, dashed] (e3.east) -- (d3.west);
  \draw[->, red!70, very thick, dashed] (e4.east) -- (d4.west);

  % ===== 入力と出力 =====
  \node[font=\bfseries, blue!70!black] at (-2.5, 7) {入力};
  \draw[arr, blue!70] (-1.5, 7) -- (e1);

  \node[font=\bfseries, green!50!black] at (9.0, 7) {出力};
  \draw[arr, green!50!black] (d1) -- (8.0, 7);
  \node[font=\tiny, gray, align=center] at (9.0, 6.3) {1×1 Conv\\$\to$ $C$ クラス};

  % ===== セクションラベル =====
  \node[font=\bfseries, blue!70!black] at (0, 8.0) {Encoder（下り）};
  \node[font=\bfseries, orange!80!black] at (3, 0.3) {Bottleneck};
  \node[font=\bfseries, green!50!black] at (6, 8.0) {Decoder（上り）};

  % 凡例
  \node[font=\tiny, gray, align=center] at (3, -0.8)
    {赤の破線 = \textbf{スキップ接続}（同解像度のエンコーダ特徴を concat）\\
     エンコーダで失われる境界詳細を、デコーダに直接渡す};
\end{tikzpicture}
\end{center}
```

**読み方**：

- **Encoder（青、左）**：空間を 4 回半分にし、チャンネル数を倍々に。**文脈を獲得**するが詳細は失われる
- **Bottleneck（橙、底）**：最深層、最も多くのチャンネル
- **Decoder（緑、右）**：空間を 4 回倍にし、チャンネルを半々に。**詳細を復元**する
- **スキップ接続（赤い破線）**：エンコーダの**同解像度の特徴**を concat してデコーダへ。エンコーダで圧縮された境界詳細を保持

**なぜスキップが必須か**：デコーダは小さな特徴マップしか見ていないので、そのままではピクセル境界を正確に出せない。スキップが**エンコーダ側で計算した高解像度特徴**を渡すことで境界精度が劇的に上がる。

---

# 3. 転置 Conv vs バイリニア upsample

デコーダの空間拡大には 2 つの選択：

- **転置 Conv（`nn.ConvTranspose2d`）**：学習可能 upsample。古典的 U-Net のデフォルト。**stride と kernel が割り切れないとチェッカーボード偽像**が出る
- **Bilinear upsample + 3×3 Conv**：滑らか upsample → Conv。偽像なし、パラメータ少、**現代のデフォルト**

最初の U-Net には **bilinear が安全**。

---

# 4. ピクセル単位 Cross-Entropy

セマンティックセグメンテーション（$C$ クラス）でモデル出力は `(N, C, H, W)`、ターゲットは `(N, H, W)` の整数クラス ID。

$$
\text{Loss} = \frac{1}{N \cdot H \cdot W} \sum_{n, h, w} -\log \text{softmax}(\text{logits}[n, :, h, w])[y_{n,h,w}]
$$

PyTorch の `F.cross_entropy` がこの形状をネイティブ対応。reshape 不要。

---

# 5. Dice Loss と「なぜ必要か」

Cross-entropy は**全ピクセルを平等に扱う**。これは 1 クラスが画面を支配するとき間違い（医療画像：背景 99% / 腫瘍 1%）。**ネットが背景を全部予測しても 99% 精度で「役立たず」**になる。

**Dice 損失は予測マスクと真マスクの重なりを直接最適化**：

$$
\text{Dice}(p, y) = \frac{2 \sum p \cdot y}{\sum p + \sum y + \varepsilon}, \qquad
\mathcal{L}_{\text{Dice}} = 1 - \text{Dice}
$$

ここで $p$ はあるクラスの sigmoid/softmax 確率マップ、$y$ は対応する真の二値マスク。**重なりが完全なときだけ損失 0**。比率ベースなのでクラス不均衡に影響されない。

## 実用は組み合わせ損失

$$
\mathcal{L} = \mathcal{L}_{\text{CE}} + \lambda \,\mathcal{L}_{\text{Dice}} \quad (\lambda \approx 1)
$$

**Cross-entropy が訓練初期に安定した勾配**を提供し、**Dice が訓練終盤にマスク形状を厳密に合わせる**。医療画像のデファクトで、クラス不均衡データならまず破られない。

---

# 6. 評価メトリック

- **ピクセル精度**：安いが分類の精度同様、不均衡データで壊れる
- **クラス別 IoU**：各クラスのマスクの IoU、クラス平均 = **mIoU**
- **Dice (ピクセル F1)**：$\text{Dice} = 2 \text{IoU} / (1 + \text{IoU})$。医療は Dice、自動運転は IoU を好むが単調関係
- **境界 F1**：境界ピクセルだけで F1。小さなズレも罰し、半導体検査などの**高精度タスク**で重要

**必ずクラス別 IoU を報告**。mIoU だけでは 9 クラスが 85% で 1 クラスが 15% でも見えない。

---

# 7. 入力解像度のトレードオフ

U-Net は 4 回半分にするので**入力サイズは 16 で割り切れる必要**がある。医療は 512×512 か 1024×1024、自動運転クロップは 2048×1024。メモリは `H × W × C_max` でスケール、**1024×1024 + 1024 ch bottleneck で forward だけで数 GB VRAM**。

回避策：

1. **タイル化**：256×256 タイルをオーバーラップ付きで処理、後で繋ぐ
2. **Dilated Conv**：bottleneck を dilated に置き換えて解像度を保ちつつ受容野を広げる（**DeepLab 系**）

最初のモデルは **256×256 + base=64 ch** で 8GB VRAM に余裕で収まります。

---

# Build It — 実装で確認する

## DoubleConv ブロック

```python
import torch, torch.nn as nn, torch.nn.functional as F

class DoubleConv(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_c), nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_c), nn.ReLU(inplace=True),
        )
    def forward(self, x):
        return self.net(x)
```

## Down と Up ブロック

```python
class Down(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.net = nn.Sequential(nn.MaxPool2d(2), DoubleConv(in_c, out_c))
    def forward(self, x):
        return self.net(x)

class Up(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.conv = DoubleConv(in_c, out_c)

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([skip, x], dim=1)                    # ← スキップを concat
        return self.conv(x)
```

空間サイズが 16 で割り切れない入力にも対応するため、`F.interpolate` で skip と整合。

## U-Net 本体

```python
class UNet(nn.Module):
    def __init__(self, in_channels=3, num_classes=2, base=64):
        super().__init__()
        self.inc = DoubleConv(in_channels, base)
        self.d1 = Down(base,      base * 2)
        self.d2 = Down(base * 2,  base * 4)
        self.d3 = Down(base * 4,  base * 8)
        self.d4 = Down(base * 8,  base * 16)
        self.u1 = Up(base * 16 + base * 8, base * 8)
        self.u2 = Up(base * 8  + base * 4, base * 4)
        self.u3 = Up(base * 4  + base * 2, base * 2)
        self.u4 = Up(base * 2  + base,     base)
        self.outc = nn.Conv2d(base, num_classes, 1)        # 1×1 で C クラスへ

    def forward(self, x):
        x1 = self.inc(x); x2 = self.d1(x1)
        x3 = self.d2(x2); x4 = self.d3(x3); x5 = self.d4(x4)
        x  = self.u1(x5, x4)
        x  = self.u2(x,  x3)
        x  = self.u3(x,  x2)
        x  = self.u4(x,  x1)
        return self.outc(x)

net = UNet(in_channels=3, num_classes=2, base=32)
x = torch.randn(1, 3, 256, 256)
print(net(x).shape)        # (1, 2, 256, 256) — 入力と同じ空間サイズ、C ch
print(f"params: {sum(p.numel() for p in net.parameters()):,}")   # ~7.7M (base=32)
```

## Dice 損失と組み合わせ損失

```python
def dice_loss(logits, targets, num_classes, eps=1e-6):
    probs = F.softmax(logits, dim=1)
    targets_oh = F.one_hot(targets, num_classes).permute(0, 3, 1, 2).float()
    dims = (0, 2, 3)
    inter = (probs * targets_oh).sum(dim=dims)
    denom = probs.sum(dim=dims) + targets_oh.sum(dim=dims)
    dice  = (2 * inter + eps) / (denom + eps)
    return 1 - dice.mean()

def combined_loss(logits, targets, num_classes, lam=1.0):
    ce = F.cross_entropy(logits, targets)
    dc = dice_loss(logits, targets, num_classes)
    return ce + lam * dc, {"ce": ce.item(), "dice": dc.item()}
```

Dice はクラスごとに計算し平均（macro Dice）。`eps` でバッチに存在しないクラスのゼロ除算を防ぐ。

## クラス別 IoU

```python
@torch.no_grad()
def iou_per_class(logits, targets, num_classes):
    preds = logits.argmax(dim=1)
    ious = torch.zeros(num_classes)
    for c in range(num_classes):
        pc = (preds == c); tc = (targets == c)
        inter = (pc & tc).sum().float()
        union = (pc | tc).sum().float()
        ious[c] = (inter / union) if union > 0 else torch.tensor(float("nan"))
    return ious
```

長さ $C$ のベクトルを返す。`nan` は当該バッチに不在のクラスを示す——mIoU 計算時はそれを除外。

## 訓練ループ

```python
def train_one_epoch(model, loader, optimizer, device, num_classes):
    model.train()
    loss_sum, total = 0.0, 0
    iou_sum = torch.zeros(num_classes)
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss, _ = combined_loss(logits, y, num_classes)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        loss_sum += loss.item() * x.size(0)
        total += x.size(0)
        iou_sum += iou_per_class(logits, y, num_classes).nan_to_num(0)
    return loss_sum / total, iou_sum / len(loader)
```

合成データで 10〜30 エポック走らせると、図形クラスの mIoU が 0.9 を超えるのが見える。

---

# Use It — segmentation_models_pytorch

本番では **`smp`** が標準。torchvision/timm の任意バックボーンで標準アーキテクチャをラップ：

```python
import segmentation_models_pytorch as smp

model = smp.Unet(
    encoder_name="resnet34",
    encoder_weights="imagenet",
    in_channels=3,
    classes=3,
)
```

## 他の選択肢

- **DeepLabV3+**：max-pool 系ダウンサンプルを dilated Conv に置き換え。bottleneck で解像度を保ち、衛星・自動運転の境界が速い
- **SegFormer**：Conv エンコーダを階層的 Transformer に。多くのベンチマークで現代 SOTA
- **Mask2Former / OneFormer**：セマンティック・インスタンス・パノプティックを単一アーキテクチャで統一

すべて `smp` か `transformers` の同じデータローダで差し替え可能。

---

# AIとのつながり

| 概念 | どこで使われるか |
|---|---|
| U-Net 構造 | 医療画像・産業検査・拡散モデルのノイズ予測器 |
| スキップ接続 | ResNet・Transformer の前身的アイデア |
| Dice 損失 | クラス不均衡のあらゆるタスク（医療・小物体） |
| FPN 系統 | 検出と密予測の橋渡し、Mask R-CNN へ |
| DeepLab / Dilated Conv | リアルタイムセグメンテーション、自動運転 |
| Mask2Former / SegFormer | 現代 SOTA、Transformer 系の主流 |
| 拡散モデルの U-Net | Stable Diffusion・DiT 以前の標準 |

---

# 演習

1. **(易)** バイナリセグメンテーション用に **`bce_dice_loss`** を実装。前景が 5% のピクセルの合成 2 クラスデータセットで、BCE 単独より組み合わせ損失が速く収束することを検証。
2. **(中)** Up ブロックの `nn.Upsample + Conv` を **`nn.ConvTranspose2d`** に置き換え、両方で訓練して mIoU を比較。転置 Conv 版で**チェッカーボード偽像**が出る位置を観察。
3. **(難)** 実セグメンテーションデータセット（Oxford-IIIT Pets、Cityscapes mini、医療サブセット）で、`smp.Unet` リファレンスの 2 IoU ポイント以内を目指して訓練。クラス別 IoU を報告し、Dice 追加で最も改善するクラスを特定。

---

# 用語集

| 用語 | よく言われる説明 | 本当の意味 |
|---|---|---|
| セマンティックセグ | 「全ピクセルにラベル」 | C クラスへのピクセル単位分類。同クラスのインスタンスは合体 |
| インスタンスセグ | 「全物体にラベル」 | 同クラスの個別インスタンスを分離、前景のみ |
| パノプティックセグ | 「セマンティック + インスタンス」 | 全ピクセルにクラス、全 thing インスタンスに固有 ID |
| スキップ接続 | 「U-Net の橋」 | 同解像度のエンコーダ特徴をデコーダに concat、高周波詳細を保つ |
| 転置 Conv | 「Deconvolution」 | 学習可能 upsample、チェッカーボード偽像のリスク |
| Dice 損失 | 「重なり損失」 | $1 - 2|A \cap B|/(|A| + |B|)$。マスク重なりを直接最適化、不均衡に頑健 |
| mIoU | 「平均 IoU」 | クラス平均 IoU、セグメンテーションのコミュニティ標準メトリック |
| 境界 F1 | 「境界精度」 | 境界ピクセルだけで F1、精度クリティカルなタスクで重要 |

---

# さらに学ぶ

- Ronneberger et al. (2015): [U-Net: Convolutional Networks for Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597) — 原論文、図はページ 2 に
- Long et al. (2015): [Fully Convolutional Networks](https://arxiv.org/abs/1411.4038) — セグメンテーションをエンドツーエンド Conv 問題にした論文
- [segmentation_models_pytorch](https://github.com/qubvel/segmentation_models.pytorch) — 本番セグメンテーションの参考実装
- [Kaggle: Carvana U-Net walkthrough](https://www.kaggle.com/code/iafoss/carvana-unet-pytorch) — TTA・擬似ラベリング・クラス重みの実データ知見
