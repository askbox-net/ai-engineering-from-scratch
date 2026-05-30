---
title: "正則化 — Dropout・Weight Decay・BatchNorm・LayerNorm・RMSNorm"
subtitle: "訓練 99%・テスト 60% は「学んだ」のではなく「覚えた」。正則化は複雑さに課す税で、汎化を強制する"
author: "AI Engineering from Scratch — Phase 3 / Lesson 07"
lang: ja
---

# はじめに — 過学習の正体

訓練データで 99%、テストデータで 60% の精度。**ネットは学んだのではなく、覚えた**——これが過学習です。

これは仮説ではありません。Zhang ら (2017) は、**ImageNet のラベルを完全にランダムに置き換えて**標準ネットを訓練し、訓練損失がほぼゼロまで下がることを示しました。100 万枚の画像と「学ぶべきパターンが何も無いランダムラベル」のペアを丸暗記したのです。訓練精度は完璧、テスト精度はゼロ。

モデルが大きくなるほど暗記能力も上がります。GPT-3 のパラメータ数 1750 億は、訓練データの相当部分をそのまま記憶できる容量。**正則化なしでは、汎化できる規則ではなく訓練例そのものを吐き出すだけのモデル**になります。

訓練性能とテスト性能の差を**汎化ギャップ**と呼びます。このレッスンの全テクニックは、それぞれ違う角度からこのギャップを攻撃します：

- **Dropout** はネットが特定のニューロンに依存することを防ぐ
- **Weight Decay** はどの重みも大きくなりすぎないようにする
- **BatchNorm** は損失曲面を滑らかにし、平坦な（汎化しやすい）最小値を見つけやすくする
- **LayerNorm** は BatchNorm が苦手なケース（小バッチ、可変長）で同じ効果を出す
- **RMSNorm** は LayerNorm の平均計算を省き 10% 高速化

ゴールは次の4つです。

- Dropout（逆スケーリング）、L2 重み減衰、BatchNorm、LayerNorm、RMSNorm をゼロから実装する
- 訓練/テスト精度ギャップを測定し、正則化実験で過学習を診断する
- Transformer が BatchNorm ではなく LayerNorm を使う理由、現代 LLM が RMSNorm を採用する理由を説明できる
- 過学習の深刻度に応じて、正しい正則化の組み合わせを選べる

---

# 1. 過学習スペクトル — どの位置にいるか

すべてのモデルは「未学習」から「過学習」のスペクトル上にあります：

| 状態 | 訓練精度 | テスト精度 | 兆候 |
|---|---|---|---|
| **未学習** | 60% | 58% | モデルが単純すぎてパターンを捉えられない |
| **良いフィット** | 95% | 92% | ギャップ小、汎化している |
| **過学習** | 99.9% | 65% | ノイズまで記憶した |

ギャップが 10% 超なら**強い正則化**、5〜10% なら**中程度**、5% 未満なら**軽い正則化**——を目安に対処します。

---

# 2. Dropout — ランダムにニューロンを消す

訓練時、確率 $p$ で各ニューロンの出力をゼロにします：

$$
\text{output} = \text{activation}(z) \odot \text{mask}, \qquad \text{mask}_i \sim \text{Bernoulli}(1 - p)
$$

$p = 0.5$ なら、毎回の順伝播でニューロンの半分が消える。**ネットは「どのニューロンが残るか予測できない」ので、冗長な表現を学ばざるを得なくなる**。これが共適応（特定ニューロン同士が組になって特徴を表現すること）を防ぎます。

## アンサンブル解釈

$N$ ニューロンのネットに dropout をかけると、$2^N$ 個の部分ネットワーク（どのニューロンが残るかの全組合せ）が存在します。Dropout 訓練はその $2^N$ 個を**同時並列に**訓練していると見なせる。テスト時は全ニューロンを使い、出力を $(1 - p)$ 倍して訓練時の期待値に合わせる——**$2^N$ 個の予測の平均**＝巨大なアンサンブル。

## 逆 Dropout（実装上の標準）

訓練時にスケールしておけば、テストコードは dropout を知らなくて済みます：

$$
\text{訓練時}: \quad \text{output} = \text{activation}(z) \odot \text{mask} \,/\, (1 - p)
$$
$$
\text{テスト時}: \quad \text{output} = \text{activation}(z) \quad (\text{何もしない})
$$

**典型的な値**：Transformer は $p = 0.1$、MLP は $p = 0.5$、CNN は $p = 0.2$〜$0.3$。

---

# 3. Weight Decay（L2 正則化）

損失に重みの二乗和を足します：

$$
\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{task}} + \frac{\lambda}{2} \sum_i w_i^2
$$

この項の勾配は $\lambda w$。**毎ステップ、各重みは自分の大きさに比例して原点へ縮められる**——大きな重みほどペナルティが強い。

なぜ汎化に効くか：過学習モデルは訓練データのノイズを増幅する大きな重みを持つ傾向がある。Weight decay はそれを抑え、頑健な特徴に依存させる。

典型値：Transformer × AdamW で $\lambda = 0.01$、CNN × SGD で $\lambda = 10^{-4}$、重い過学習で $\lambda = 0.1$。

**重要**：Lesson 06 で見たように、Adam では L2 と weight decay は等価ではありません。Adam を使うときは必ず **AdamW**（分離された weight decay）を使うこと。

---

# 4. BatchNorm — バッチ次元で正規化

各層の出力を、ミニバッチ全体で平均 0・分散 1 に正規化してから次の層に渡します。

$$
\mu_B = \frac{1}{B} \sum_{i=1}^{B} x_i, \qquad
\sigma_B^2 = \frac{1}{B} \sum_{i=1}^{B} (x_i - \mu_B)^2
$$
$$
\hat{x}_i = \frac{x_i - \mu_B}{\sqrt{\sigma_B^2 + \varepsilon}}, \qquad
y_i = \gamma \hat{x}_i + \beta
$$

$\gamma$（スケール）と $\beta$（シフト）は学習可能パラメータ——ネットが望むなら正規化を「取り消す」こともできます。

**訓練と推論の分離**：訓練中は現バッチの $\mu, \sigma$ を使い、推論時には訓練中に蓄積した移動平均を使う（典型: $\text{momentum} = 0.1$ で 90% 古い + 10% 新しい）。

**なぜ効くか**：原論文は「内部共変量シフト」を理由にしたが、Santurkar ら (2018) はそれが誤りであることを示しました。**真の理由は損失曲面が滑らかになる**こと——勾配の予測性が高まり、Lipschitz 定数が小さくなり、より大きな学習率で安全に動ける。

**根本的な制約**：BatchNorm はバッチ統計に依存します。バッチサイズ 1 では意味をなさず、< 32 ではノイジーで性能が落ちる。**物体検出（メモリ制約）や言語モデル（可変長）で使えない**——だから Transformer は LayerNorm を使う。

---

# 5. LayerNorm — 特徴次元で正規化

バッチではなく**サンプル内の特徴次元**で正規化します：

$$
\mu = \frac{1}{D} \sum_{j=1}^{D} x_j, \qquad
\sigma^2 = \frac{1}{D} \sum_{j=1}^{D} (x_j - \mu)^2
$$
$$
\hat{x}_j = \frac{x_j - \mu}{\sqrt{\sigma^2 + \varepsilon}}, \qquad y_j = \gamma_j \hat{x}_j + \beta_j
$$

$D$ は特徴次元。**各サンプルが独立に正規化される**——バッチサイズに依存しません。可変長系列でも、生成時のバッチサイズ 1 でも同じ計算で動く。
だから Transformer は LayerNorm。Self-attention ブロックと feed-forward ブロックの後（Post-LN）または前（Pre-LN、訓練がより安定）に適用されます。

---

# 6. RMSNorm — LayerNorm から平均を抜く

Zhang & Sennrich (2019) の提案：

$$
\text{RMS}(x) = \sqrt{\frac{1}{D} \sum_{j=1}^{D} x_j^2}, \qquad
y_j = \gamma_j \frac{x_j}{\text{RMS}(x)}
$$

平均計算なし、$\beta$ なし。観察：「LayerNorm の中心化（平均を引く）は性能にほとんど寄与しないが計算コストはかかる」。
削っても**同精度で約 10% 高速**。

**LLaMA、LLaMA 2/3、Mistral——現代の主要 LLM はすべて RMSNorm**。数十億パラメータと数兆トークンの規模では、10% 節約は巨大な意味を持ちます。

---

# 7. 3 つの正規化を視覚的に比較する

「どの軸で平均を取るか」が全ての違いを生みます。バッチ $B = 4$、特徴次元 $D = 5$ のグリッドで見ます：

```{=latex}
\begin{center}
\begin{tikzpicture}[scale=0.55, font=\scriptsize]
  % ----- BatchNorm: 縦の列方向（同じ特徴を batch 全体で正規化）-----
  \begin{scope}[xshift=0cm]
    \node[font=\bfseries, blue!60!black] at (2.5, 5.6) {BatchNorm};
    \node[font=\tiny, gray] at (2.5, 5.1) {バッチ次元で正規化};
    % グリッド
    \foreach \i in {0,1,2,3,4} {
      \foreach \j in {0,1,2,3} {
        \draw[gray!50] (\i, \j) rectangle (\i+1, \j+1);
      }
    }
    % 強調：j=1 の列（縦）
    \fill[blue!30, opacity=0.6] (1, 0) rectangle (2, 4);
    \foreach \i in {0,1,2,3,4} {
      \foreach \j in {0,1,2,3} {
        \draw[gray!50] (\i, \j) rectangle (\i+1, \j+1);
      }
    }
    % 軸ラベル
    \node[font=\tiny] at (2.5, -0.6) {特徴 $D$ \(\to\)};
    \node[font=\tiny, rotate=90] at (-0.6, 2) {バッチ $B$ \(\to\)};
    \node[font=\tiny, blue!60!black, fill=white, inner sep=1pt] at (1.5, 4.5) {1 特徴 $\times$ 全 batch};
  \end{scope}

  % ----- LayerNorm: 横の行方向（同じサンプル内の全特徴で正規化）-----
  \begin{scope}[xshift=7cm]
    \node[font=\bfseries, green!50!black] at (2.5, 5.6) {LayerNorm};
    \node[font=\tiny, gray] at (2.5, 5.1) {特徴次元で正規化};
    \foreach \i in {0,1,2,3,4} {
      \foreach \j in {0,1,2,3} {
        \draw[gray!50] (\i, \j) rectangle (\i+1, \j+1);
      }
    }
    % 強調：i=1 の行（横）
    \fill[green!30, opacity=0.6] (0, 1) rectangle (5, 2);
    \foreach \i in {0,1,2,3,4} {
      \foreach \j in {0,1,2,3} {
        \draw[gray!50] (\i, \j) rectangle (\i+1, \j+1);
      }
    }
    \node[font=\tiny] at (2.5, -0.6) {特徴 $D$ \(\to\)};
    \node[font=\tiny, rotate=90] at (-0.6, 2) {バッチ $B$ \(\to\)};
    \node[font=\tiny, green!50!black, fill=white, inner sep=1pt] at (2.5, 4.5) {1 サンプル $\times$ 全特徴};
  \end{scope}

  % ----- RMSNorm: LayerNorm と同じ軸、平均なし -----
  \begin{scope}[xshift=14cm]
    \node[font=\bfseries, orange!70!black] at (2.5, 5.6) {RMSNorm};
    \node[font=\tiny, gray] at (2.5, 5.1) {特徴次元 \& 平均なし};
    \foreach \i in {0,1,2,3,4} {
      \foreach \j in {0,1,2,3} {
        \draw[gray!50] (\i, \j) rectangle (\i+1, \j+1);
      }
    }
    \fill[orange!30, opacity=0.6] (0, 1) rectangle (5, 2);
    \foreach \i in {0,1,2,3,4} {
      \foreach \j in {0,1,2,3} {
        \draw[gray!50] (\i, \j) rectangle (\i+1, \j+1);
      }
    }
    \node[font=\tiny] at (2.5, -0.6) {特徴 $D$ \(\to\)};
    \node[font=\tiny, rotate=90] at (-0.6, 2) {バッチ $B$ \(\to\)};
    \node[font=\tiny, orange!70!black, fill=white, inner sep=1pt] at (2.5, 4.5) {LayerNorm $-$ 平均};
  \end{scope}

  % ----- 説明 -----
  \node[font=\tiny, gray, align=center] at (9, -1.6)
    {青／緑／橙の領域が「同じ統計（平均と分散、または RMS）で正規化される範囲」。\\
     BatchNorm はバッチ依存、LayerNorm/RMSNorm はサンプル独立};
\end{tikzpicture}
\end{center}
```

**ひと目で分かること**：

- **BatchNorm**：同じ特徴を**バッチ横断**で集めて正規化 → バッチサイズが小さいと統計が壊れる
- **LayerNorm**：同じサンプル内の**全特徴**で正規化 → バッチサイズ独立、可変長 OK
- **RMSNorm**：LayerNorm と同じ範囲だが平均を引かない → 同精度・10% 速い

---

# 8. データ拡張と早期終了

## データ拡張

モデルではなくデータ側の正則化。ラベルを保ったまま訓練入力を変換：

- 画像：ランダムクロップ、反転、回転、色ジッタ、Cutout
- テキスト：類義語置換、逆翻訳、ランダム削除
- 音声：時間伸縮、ピッチシフト、ノイズ加算

効果は他の正則化と同じ——訓練データの実効サイズを増やし、暗記を困難にする。元のままの画像は記憶できても、50 通り変換された版があれば**不変構造を学ぶしかない**。

## 早期終了

最もシンプルな正則化：**検証損失が上がり始めたら止める**。実装は「毎エポック検証損失を記録、ベストの重みを保存、N エポック改善しなければ停止しベスト重みをロード」。$N$ は 5〜20 が典型。

---

# 9. どれをいつ使うか

| 訓練-テスト ギャップ | 強度 | 推奨組合せ |
|---|---|---|
| > 10% | 強 | Dropout $p=0.3$〜$0.5$ + Weight Decay $0.01$〜$0.1$ + データ拡張 + 早期終了 |
| 5〜10% | 中 | Dropout $p=0.1$〜$0.2$ + Weight Decay $0.001$〜$0.01$ + BN/LN |
| < 5% | 弱 | Dropout $p=0.05$〜$0.1$ + Weight Decay $10^{-4}$ |

---

# Build It — 自分の手で作る

## Dropout（訓練/評価モード）

```python
import random, math

class Dropout:
    def __init__(self, p=0.5):
        self.p = p
        self.training = True
        self.mask = None

    def forward(self, x):
        if not self.training:
            return list(x)
        self.mask = []
        out = []
        for v in x:
            if random.random() < self.p:
                self.mask.append(0); out.append(0.0)
            else:
                self.mask.append(1); out.append(v / (1 - self.p))    # 逆 Dropout
        return out

    def backward(self, grad_out):
        return [0.0 if m == 0 else g / (1 - self.p)
                for g, m in zip(grad_out, self.mask)]
```

## L2 Weight Decay

```python
def l2_penalty(weights, lam):
    return lam * 0.5 * sum(w * w for w in weights)

def l2_gradient(weights, lam):
    return [lam * w for w in weights]
```

## BatchNorm

```python
class BatchNorm:
    def __init__(self, D, momentum=0.1, eps=1e-5):
        self.gamma = [1.0] * D
        self.beta  = [0.0] * D
        self.eps, self.mom, self.D = eps, momentum, D
        self.running_mean = [0.0] * D
        self.running_var  = [1.0] * D
        self.training = True

    def forward(self, batch):                                    # batch: list[list[float]]
        B = len(batch)
        if self.training:
            mean = [sum(s[j] for s in batch) / B for j in range(self.D)]
            var  = [sum((s[j] - mean[j]) ** 2 for s in batch) / B for j in range(self.D)]
            for j in range(self.D):
                self.running_mean[j] = (1 - self.mom) * self.running_mean[j] + self.mom * mean[j]
                self.running_var[j]  = (1 - self.mom) * self.running_var[j]  + self.mom * var[j]
        else:
            mean, var = list(self.running_mean), list(self.running_var)
        return [[self.gamma[j] * (s[j] - mean[j]) / math.sqrt(var[j] + self.eps) + self.beta[j]
                 for j in range(self.D)]
                for s in batch]
```

## LayerNorm

```python
class LayerNorm:
    def __init__(self, D, eps=1e-5):
        self.gamma = [1.0] * D
        self.beta  = [0.0] * D
        self.eps, self.D = eps, D

    def forward(self, x):                                        # x: 単一サンプル
        mean = sum(x) / len(x)
        var  = sum((xi - mean) ** 2 for xi in x) / len(x)
        return [self.gamma[j] * (x[j] - mean) / math.sqrt(var + self.eps) + self.beta[j]
                for j in range(self.D)]
```

## RMSNorm — 平均なし版

```python
class RMSNorm:
    def __init__(self, D, eps=1e-6):
        self.gamma = [1.0] * D
        self.eps, self.D = eps, D

    def forward(self, x):
        rms = math.sqrt(sum(xi * xi for xi in x) / len(x) + self.eps)
        return [self.gamma[j] * x[j] / rms for j in range(self.D)]
```

LayerNorm と並べると、**「平均計算と $\beta$ パラメータが消えただけ」**——シンプルだが大規模では大差です。

---

# Use It — PyTorch

```python
import torch
import torch.nn as nn

model = nn.Sequential(
    nn.Linear(784, 256),
    nn.BatchNorm1d(256),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(256, 128),
    nn.BatchNorm1d(128),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(128, 10),
)

model.train()                                                    # Dropout ON、BN は batch 統計
out_train = model(torch.randn(32, 784))

model.eval()                                                     # Dropout OFF、BN は running 統計
out_test = model(torch.randn(1, 784))
```

**`model.train()` / `model.eval()` の切り替えが極めて重要**。推論前に `model.eval()` を忘れると、Dropout がオンのままで Batch 統計を使うので**テスト精度がランダムに揺れる**——深層学習で最も多いバグの 1 つ。

## Transformer ブロックの実例

```python
class TransformerBlock(nn.Module):
    def __init__(self, d_model=512, n_head=8, dropout=0.1):
        super().__init__()
        self.attn  = nn.MultiheadAttention(d_model, n_head, dropout=dropout)
        self.norm1 = nn.LayerNorm(d_model)                       # ← BatchNorm ではない
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),                                 # p=0.1 が定番
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        a, _ = self.attn(x, x, x)
        x = self.norm1(x + self.dropout(a))                      # 残差 + Norm
        x = self.norm2(x + self.ff(x))
        return x
```

LayerNorm（BatchNorm ではない）、Dropout $p = 0.1$（$p = 0.5$ ではない）——**これが Transformer のデフォルト**。LLaMA 系は `nn.LayerNorm` を独自の RMSNorm 実装で置き換えます。

---

# AIとのつながり

| 概念 | どこで使われるか |
|---|---|
| Dropout | あらゆる過学習対策。MLP・CNN・Transformer の標準 |
| Weight Decay (AdamW) | Transformer・LLM 訓練の必須要素 |
| BatchNorm | CNN（ResNet, EfficientNet）の標準 |
| LayerNorm | Transformer（BERT, GPT 系）の標準 |
| RMSNorm | LLaMA, Mistral, Falcon——現代 LLM の標準 |
| データ拡張 | 画像分類で必須、テキスト・音声でも有効 |
| 早期終了 | 計算節約と過学習防止の最も簡単な手段 |

---

# 演習

1. **Spatial Dropout** を実装：個別ニューロンではなく特徴チャンネル全体を消す。隣接する特徴を「チャンネル」と見なしてグループごとに落とす。標準 Dropout と train-test ギャップを比較せよ。
2. Lesson 05 のラベルスムージングと Dropout を組み合わせて、4 通り（なし・Dropout のみ・スムージングのみ・両方）で訓練。最終ギャップが最小なのはどれか？
3. 隠れ層と活性化の間に **BatchNorm を挿入**し、$\eta = 0.01, 0.05, 0.1$ で訓練。BatchNorm なしでは発散する高い学習率でも安定するか確認せよ。
4. **早期終了**を実装：毎エポックの検証損失を記録、ベスト重みを保存、20 エポック改善なしで停止しベストをロード。1000 エポック走らせ、何エポックの計算を節約できたか報告。
5. **LayerNorm vs RMSNorm** を 4 層ネットで比較（同じ初期重み）。200 エポック訓練し、最終精度、エポックあたり時間、第 1 層の勾配規模を測定。RMSNorm が同精度で速いことを検証せよ。

---

# 用語集

| 用語 | よく言われる説明 | 本当の意味 |
|---|---|---|
| 過学習 | 「データを暗記」 | 訓練性能がテスト性能を大きく上回る状態。シグナルでなくノイズを学んでいる |
| 正則化 | 「過学習を防ぐ」 | モデルの複雑さに制約をかけ汎化を促す技法の総称 |
| Dropout | 「ランダムにニューロンを消す」 | 訓練時に確率 $p$ で出力を 0 にする。冗長表現を強制、アンサンブル等価 |
| Weight Decay | 「L2 ペナルティ」 | 毎ステップ $\lambda w$ を引いて重みを縮める。AdamW では正しく分離されている |
| BatchNorm | 「バッチで正規化」 | バッチ次元で平均 0・分散 1。訓練/推論で挙動が違う。CNN で標準 |
| LayerNorm | 「サンプルごと正規化」 | 特徴次元で正規化。バッチ独立、Transformer で標準 |
| RMSNorm | 「平均なしの LayerNorm」 | RMS で割るだけ。同精度・10% 高速、LLaMA 系の標準 |
| 早期終了 | 「過学習前に止める」 | 検証損失が改善しなくなったら停止。最も簡単な正則化 |
| データ拡張 | 「少ないデータから多く」 | 変換でデータ実効サイズを増やし、不変性を学ばせる |
| 汎化ギャップ | 「訓練とテストの差」 | 訓練性能 - テスト性能。正則化はこれを最小化することを目指す |

---

# さらに学ぶ

- Srivastava et al. (2014): "Dropout: A Simple Way to Prevent Neural Networks from Overfitting" — Dropout 原論文
- Ioffe & Szegedy (2015): "Batch Normalization" — BatchNorm 原論文
- Zhang & Sennrich (2019): "Root Mean Square Layer Normalization" — RMSNorm 原論文
- Zhang et al. (2017): "Understanding Deep Learning Requires Rethinking Generalization" — ランダムラベル暗記実験
- Santurkar et al. (2018): "How Does Batch Normalization Help Optimization?" — BN の真の効果（損失曲面平滑化）を分析
