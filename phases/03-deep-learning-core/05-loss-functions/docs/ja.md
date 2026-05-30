---
title: "損失関数 — 何を最小化するかが、ネットの正体を決める"
subtitle: "損失関数は数学的な細部ではなく、ネットが「何をうまくやればよいか」の定義そのもの"
author: "AI Engineering from Scratch — Phase 3 / Lesson 05"
lang: ja
---

# はじめに — 損失関数はネットの「目的」を決める

優秀なエンジニアがネットを 2 週間訓練しました。コードは綺麗、学習曲線も下がり、訓練損失は 0.001。
しかし本番で**ひどい性能**。原因：分類問題に MSE を使っていた。**間違った損失を最小化すれば、間違った正解にたどり着きます**。

損失関数は「数学的な細部」ではなく、**ネットが何をうまくやればよいかの定義そのもの**。
分類なら交差エントロピー、回帰なら MSE、検索なら対照学習、不均衡データなら焦点損失。
**選択は実装の前にする**べき選択です。

ゴールは次の4つです。

- 主要損失（MSE、二値交差エントロピー、多クラス交差エントロピー、対照損失、焦点損失）を導関数とともに実装する
- なぜ分類問題に MSE を使うと学習が遅くなるかを、損失曲線で視覚的に説明する
- ラベルスムージングと焦点損失で、不均衡データやノイジーラベルへ対処する
- タスクの種類から損失を 5 秒で選べるようにする

---

# 1. MSE（平均二乗誤差）— 回帰の標準

$$
\mathcal{L}_{\text{MSE}} = \frac{1}{N} \sum_{i=1}^{N} (y_i - \hat{y}_i)^2,
\qquad \frac{\partial \mathcal{L}}{\partial \hat{y}_i} = \frac{2}{N}(\hat{y}_i - y_i)
$$

**良い点**：滑らかで微分が綺麗。外れ値に**大きく**反応するので、誤差を均等に減らしたい回帰には自然。
**注意**：外れ値に過剰に引っ張られる。ロバストにしたいなら Huber 損失（小誤差は MSE、大誤差は MAE）を検討。

---

# 2. 交差エントロピー — 分類の標準

## 二値交差エントロピー（BCE）

シグモイド出力 $\hat{y} \in (0,1)$、真ラベル $y \in \{0, 1\}$：

$$
\mathcal{L}_{\text{BCE}} = -[\, y \log \hat{y} + (1-y) \log(1 - \hat{y}) \,]
$$

$y = 1$ で $\hat{y} \to 0$ なら損失 $\to \infty$、$\hat{y} \to 1$ なら損失 $\to 0$。
**自信を持って間違える**ことを強く罰します。

## 多クラス交差エントロピー（CCE）

Softmax 出力 $\hat{p} \in \mathbb{R}^K$、真ラベル one-hot $y$：

$$
\mathcal{L}_{\text{CCE}} = -\sum_{k=1}^{K} y_k \log \hat{p}_k = -\log \hat{p}_{y^\star}
$$

実装上は「正解クラスの予測確率の対数の負」だけを計算します。
**Softmax と CCE は一緒に使う**——勾配がきれいに $\hat{p} - y$ になり、数値的にも安定します。

---

# 3. なぜ分類に MSE を使うと遅いか

真ラベル $y = 1$、シグモイド出力 $\hat{y} = \sigma(z)$ で訓練するとき、各損失の $z$ に関する勾配を見ます。

- **MSE**：$\partial \mathcal{L}/\partial z = (\hat{y} - 1)\cdot \hat{y}(1-\hat{y})$
- **BCE**：$\partial \mathcal{L}/\partial z = \hat{y} - 1$

$\hat{y} \to 0$（自信を持って 0 と予測しているが真は 1）のとき：

- **MSE 勾配**：$(0-1)\cdot 0 \cdot 1 = 0$ → ほぼ更新されない
- **BCE 勾配**：$0 - 1 = -1$ → しっかり更新される

MSE はシグモイドの飽和領域で**勾配が消える**。BCE はシグモイドの微分項を打ち消すので消えない。

```{=latex}
\begin{center}
\begin{tikzpicture}[scale=1.0, font=\scriptsize]
  % 軸: 横軸 = 予測 p (真ラベル=1)、縦軸 = 損失
  \draw[->, gray!60] (-0.1, 0) -- (5.4, 0) node[right]{予測 $p$（真ラベル $=1$）};
  \draw[->, gray!60] (0, -0.1) -- (0, 4.6) node[above]{損失};
  % x 軸目盛 0 ... 1
  \foreach \i/\lab in {0/0.0, 1/0.2, 2/0.4, 3/0.6, 4/0.8, 5/1.0}
    \draw[gray!40] (\i, 0.07) -- (\i, -0.07) node[below, font=\tiny]{\lab};
  \foreach \y/\lab in {1/1, 2/2, 3/3, 4/4}
    \draw[gray!40] (0.07, \y) -- (-0.07, \y) node[left, font=\tiny]{\lab};
  % MSE: (1-p)^2、横軸 5 = p=1。p = x/5
  \draw[blue, thick, smooth, domain=0:5, samples=40]
    plot (\x, {(1 - \x/5)^2});
  \node[blue, font=\tiny, fill=white, inner sep=1pt] at (1.5, 0.4) {MSE: $(1-p)^2$};
  % BCE: -ln(p)
  \draw[red, thick, smooth, domain=0.05:5, samples=80]
    plot (\x, {-ln(\x/5)});
  \node[red, font=\tiny, fill=white, inner sep=1pt] at (0.95, 3.7) {BCE: $-\log p$};
  % アノテーション
  \draw[gray!60, dashed] (0, 1) -- (5, 1);
  \node[font=\tiny, gray] at (4.6, 1.15) {MSE 最大値};
  \node[font=\tiny, gray, align=center] at (2.6, -0.85)
    {真ラベル $1$、予測 $p \to 0$: MSE は最大 $1$、BCE は $\infty$ に発散\\
     → BCE のほうが「自信を持って間違える」を強く罰する};
\end{tikzpicture}
\end{center}
```

**結論**：分類には必ず交差エントロピー。MSE は回帰のみ。

---

# 4. ラベルスムージング — 過信を防ぐ

正解ラベル $y = 1$ をそのまま使うと、ネットは「自信を持って正解する」ことを学びすぎ、**過信したまま間違える**ようになります。
ラベルスムージング：$y_{\text{soft}} = (1 - \varepsilon) y + \varepsilon/K$（$\varepsilon = 0.1$ など）。
正解は 1.0 ではなく 0.9、他クラスは 0 ではなく 0.025（4 クラスなら）。

これによりキャリブレーションが改善し、テスト精度がしばしば上がります。**Transformer の標準的な訓練設定**。

---

# 5. 対照損失 — 検索・埋め込み学習

埋め込み空間で「似たものは近く、似ていないものは遠く」を学ばせる損失。

## InfoNCE（CLIP・SimCLR で使用）

正例 $(\mathbf{a}, \mathbf{p})$ と $K-1$ 個の負例 $\mathbf{n}_k$ から、

$$
\mathcal{L}_{\text{InfoNCE}} = -\log \frac{\exp(\text{sim}(\mathbf{a}, \mathbf{p})/\tau)}
{\exp(\text{sim}(\mathbf{a}, \mathbf{p})/\tau) + \sum_k \exp(\text{sim}(\mathbf{a}, \mathbf{n}_k)/\tau)}
$$

「正例と $K$ 個の選択肢から正例を選ぶ多クラス分類」と等価。$\tau$ は温度。

## トリプレット損失

正例より負例が遠くなるようにマージン $\alpha$ 分のギャップを開ける：

$$
\mathcal{L}_{\text{triplet}} = \max(0, \, d(\mathbf{a}, \mathbf{p}) - d(\mathbf{a}, \mathbf{n}) + \alpha)
$$

顔認識（FaceNet）などで使用。InfoNCE のほうが現代の標準。

---

# 6. 焦点損失（Focal Loss）— 不均衡データ

クラス 99% が陰性、1% が陽性のような不均衡データでは、ネットは「全部陰性」と予測しても損失が小さく、学べません。
焦点損失は**簡単な例の損失を下げ、難しい例を強調**します：

$$
\mathcal{L}_{\text{focal}} = -(1 - \hat{p}_{y})^\gamma \log \hat{p}_{y}, \qquad \gamma = 2
$$

$\hat{p}_y = 0.99$（正解を自信を持って当てている）なら $(1-0.99)^2 = 0.0001$ で損失ほぼゼロ。
$\hat{p}_y = 0.1$（外している）なら $(0.9)^2 = 0.81$ で損失をほぼそのまま。
物体検出（RetinaNet）が標準採用、不均衡分類でも有効。

---

# 7. どれを選ぶか

| タスク | 損失 | 出力層 |
|---|---|---|
| 回帰（連続値予測） | MSE（または Huber） | 線形（活性化なし） |
| 二値分類 | BCE | Sigmoid |
| 多クラス分類（互いに排他） | CCE | Softmax |
| 多ラベル分類（複数同時可） | BCE（各クラス独立） | Sigmoid（各クラス） |
| 検索・埋め込み学習 | InfoNCE / Triplet | 正規化埋め込み |
| 不均衡分類 | 焦点損失 + クラス重み | Sigmoid / Softmax |
| 言語モデル（次トークン予測） | CCE | Softmax（語彙サイズ） |

---

# Build It — 自分の手で作る

## NumPy 実装

```python
import numpy as np

def mse(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)

def mse_grad(y_true, y_pred):
    return 2 * (y_pred - y_true) / y_true.size

def bce(y_true, y_pred, eps=1e-12):
    p = np.clip(y_pred, eps, 1 - eps)             # log(0) 回避
    return -np.mean(y_true * np.log(p) + (1 - y_true) * np.log(1 - p))

def bce_grad(y_true, y_pred, eps=1e-12):
    p = np.clip(y_pred, eps, 1 - eps)
    return (p - y_true) / (p * (1 - p)) / y_true.size

def softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)

def cross_entropy(y_true, logits):                 # y_true: 整数ラベル（クラス番号）
    p = softmax(logits)
    n = logits.shape[0]
    return -np.mean(np.log(p[np.arange(n), y_true] + 1e-12))

def cross_entropy_grad(y_true, logits):            # ∂L/∂logits = p - y_onehot
    p = softmax(logits)
    n = logits.shape[0]
    p[np.arange(n), y_true] -= 1
    return p / n

def focal_loss(y_true, y_pred, gamma=2.0, eps=1e-12):
    p = np.clip(y_pred, eps, 1 - eps)
    pt = np.where(y_true == 1, p, 1 - p)            # 正解クラスの確率
    return -np.mean((1 - pt) ** gamma * np.log(pt))

def info_nce(anchor, positive, negatives, tau=0.1):
    # anchor: (D,)  positive: (D,)  negatives: (K, D)、すべて L2 正規化済み
    pos_sim = anchor @ positive / tau
    neg_sim = negatives @ anchor / tau              # (K,)
    logits = np.concatenate([[pos_sim], neg_sim])
    return -logits[0] + np.log(np.exp(logits).sum())
```

## MSE vs BCE の勾配を比較する

```python
y_true = 1.0
for p_pred in [0.01, 0.1, 0.5, 0.9, 0.99]:
    z = np.log(p_pred / (1 - p_pred))               # シグモイド逆関数
    g_mse = (p_pred - y_true) * p_pred * (1 - p_pred)
    g_bce = p_pred - y_true
    print(f"p={p_pred}: MSE 勾配={g_mse:+.4f}, BCE 勾配={g_bce:+.4f}")
# p=0.01: MSE -0.0098, BCE -0.99 → BCE が 100倍強い更新シグナル
# p=0.99: MSE -0.0001, BCE -0.01 → 自信があるときは両者とも小さい（健全）
```

「自信を持って間違えている」状態で BCE が圧倒的に強い勾配を出す——だから分類に BCE を使います。

---

# Use It — PyTorch

```python
import torch.nn as nn

# 回帰
loss = nn.MSELoss()                                   # または nn.HuberLoss()

# 二値分類: モデル出力は logits、内部でシグモイド + BCE
loss = nn.BCEWithLogitsLoss()                         # ← 数値安定。生の BCELoss より推奨

# 多クラス分類: モデル出力は logits、内部で softmax + CCE
loss = nn.CrossEntropyLoss(label_smoothing=0.1)       # ラベルスムージング込み

# 焦点損失は標準実装なし: torchvision.ops.sigmoid_focal_loss を使う
from torchvision.ops import sigmoid_focal_loss

# 対照損失（CLIP 風）
import torch.nn.functional as F
def info_nce_loss(anchors, positives, tau=0.07):
    a = F.normalize(anchors, dim=-1)
    p = F.normalize(positives, dim=-1)
    logits = a @ p.T / tau                            # (N, N) 自己バッチ内で他サンプルが負例
    labels = torch.arange(a.size(0), device=a.device)
    return F.cross_entropy(logits, labels)
```

**重要**：`BCEWithLogitsLoss`・`CrossEntropyLoss` は内部で活性化を取るので、モデルの最終層に `Sigmoid`/`Softmax` を**入れない**。二重に取ると勾配が崩れます。

---

# AIとのつながり

| 概念 | どこで使われるか |
|---|---|
| MSE | 回帰、価格予測、VAE の再構成損失 |
| BCE | 二値分類、多ラベル分類、GAN の判別器 |
| CCE | 画像分類、言語モデルの次トークン予測 |
| ラベルスムージング | Transformer の標準訓練設定 |
| InfoNCE | CLIP、SimCLR、DINO、現代の表現学習の中核 |
| トリプレット損失 | FaceNet、初期の埋め込み学習 |
| 焦点損失 | 物体検出（RetinaNet）、不均衡分類 |
| KL ダイバージェンス | VAE、知識蒸留、強化学習（PPO） |

---

# 演習

1. 自作の `mse` と `cross_entropy` で MNIST 分類器を訓練し、学習曲線を比較せよ。MSE で訓練するとどれくらい遅いか？
2. ラベルスムージング（$\varepsilon = 0.1$）を `cross_entropy` に追加実装し、テスト精度と予測の確信度（最大確率の平均）を比較せよ。
3. 1:100 の不均衡二値データを作り、BCE と焦点損失（$\gamma = 2$）で訓練。少数クラスの recall を比較せよ。
4. InfoNCE をミニバッチ内対照学習として実装（バッチ内の他サンプルを負例として使う）。MNIST の埋め込みを学習し、t-SNE で可視化せよ。
5. `BCEWithLogitsLoss` と `Sigmoid + BCELoss` の組み合わせで、極端な logits（例 $z = 100$）に対する数値挙動を比較。なぜ前者が安定か？

---

# 用語集

| 用語 | よく言われる説明 | 本当の意味 |
|---|---|---|
| 損失関数 | 「誤差を測る」 | ネットの予測と真実のズレを 1 つの数に変換する関数。最小化対象 |
| MSE | 「二乗誤差」 | $\frac{1}{N}\sum (y - \hat{y})^2$。回帰の標準。外れ値に敏感 |
| 交差エントロピー | 「分類の損失」 | $-\sum y_k \log \hat{p}_k$。確率分布間の差を測る情報理論量 |
| BCE | 「二値版 CCE」 | 二値分類の交差エントロピー。Sigmoid と一緒に使う |
| Softmax + CCE | 「分類の鉄板組み合わせ」 | 勾配が $\hat{p} - y$ になり数値的に安定 |
| ラベルスムージング | 「ラベルを少しぼかす」 | $y = 1$ を $0.9$ に置き換え、過信を防ぐ。Transformer 標準 |
| 対照損失 | 「似たもの近く、違うもの遠く」 | 埋め込み空間で類似性を学ぶ。検索・自己教師あり学習の核 |
| InfoNCE | 「正例を選ぶ多クラス分類」 | CLIP・SimCLR で使われる対照損失の現代的標準形 |
| トリプレット損失 | 「3つ組」 | アンカー・正例・負例の関係をマージンで規定 |
| 焦点損失 | 「難しい例に集中」 | 簡単な例の損失を $(1-p)^\gamma$ で下げる。不均衡データに有効 |
| Huber 損失 | 「MSE と MAE の中間」 | 小誤差は MSE、大誤差は MAE。外れ値にロバスト |
| KL ダイバージェンス | 「分布の差」 | $\sum p \log(p/q)$。VAE・知識蒸留・PPO で使用 |

---

# さらに学ぶ

- Lin et al. (2017): "Focal Loss for Dense Object Detection" — 焦点損失の原論文（RetinaNet）
- Oord et al. (2018): "Representation Learning with Contrastive Predictive Coding" — InfoNCE の原論文
- Müller et al. (2019): "When Does Label Smoothing Help?" — ラベルスムージングの理論的解析
- [PyTorch Loss Functions Cheatsheet](https://pytorch.org/docs/stable/nn.html#loss-functions) — 全損失関数の公式リファレンス
