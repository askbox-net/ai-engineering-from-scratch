---
title: "多層ネットワークと順伝播"
subtitle: "1つのニューロンは線を引く。積めば、どんな形でも引ける"
author: "AI Engineering from Scratch — Phase 3 / Lesson 02"
lang: ja
---

# はじめに — 線から曲線へ

単一ニューロンは**線を引く機械**です。それだけ。データを通す1本の直線。
AI の現実問題（画像認識、言語理解、囲碁を打つ）はすべて**曲線**を必要とします。ニューロンを**層に積む**——これが曲線の作り方です。

1969年、Minsky と Papert はこの限界が致命的であることを証明：単層ネットは XOR を学べません。「苦戦する」のではなく、**数学的に不可能**。
これがニューラルネットの資金を10年以上枯渇させました。修正は後知恵で明白：**単層をやめる**。
最初の層が入力空間を新しい特徴に切り分け、次の層がそれらを単一の線では作れない決定に組み合わせます。

その積み重ねが**多層ネットワーク**。本日の本番モデルすべての基礎です。
**順伝播**——入力→隠れ層→出力へのデータの流れ——は、他が動く前に作るべき最初のものです。

ゴールは次の4つです。

- Layer と Network クラスで完全な順伝播を行う多層ネットワークをゼロから作る
- 各層の行列次元を追跡し、形状不一致を特定する
- 非線形活性化を積むことで曲線の決定境界を学べる仕組みを説明する
- 2-2-1 構造に手調整したシグモイド重みで XOR を解く

---

# 1. 層：入力・隠れ・出力

多層ネットワークには3種類の層があります。

- **入力層**：実際には層ではない。生データを保持。2特徴なら2入力ノード。ここで計算は起こりません。
- **隠れ層**：仕事が起こる場所。各ニューロンは前層の全出力を取り、重みとバイアスを適用し、活性化関数を通す。
  訓練データで直接見えないので「隠れ」。
- **出力層**：最終的な答え。二値分類は1ニューロン＋シグモイド、多クラスは1クラスあたり1ニューロン。

```{=latex}
\begin{center}
\begin{tikzpicture}[>=Stealth, scale=1.0, font=\scriptsize,
  n/.style={circle, draw, fill=blue!10, minimum size=7mm, inner sep=1pt}]
  % 入力層
  \node[n] (x1) at (0,1.5) {$x_1$};
  \node[n] (x2) at (0,0) {$x_2$};
  % 隠れ層（3ニューロン）
  \node[n, fill=orange!15] (h1) at (2.5,2.2) {$h_1$};
  \node[n, fill=orange!15] (h2) at (2.5,0.75) {$h_2$};
  \node[n, fill=orange!15] (h3) at (2.5,-0.7) {$h_3$};
  % 出力層
  \node[n, fill=green!15] (y) at (5,0.75) {$y$};
  % 全結合
  \foreach \i in {x1,x2}
    \foreach \j in {h1,h2,h3}
      \draw[->, gray] (\i) -- (\j);
  \foreach \j in {h1,h2,h3}
    \draw[->, gray] (\j) -- (y);
  % ラベル
  \node[font=\tiny] at (0,-1.4) {入力 (2)};
  \node[font=\tiny] at (2.5,-1.4) {隠れ (3)};
  \node[font=\tiny] at (5,-1.4) {出力 (1)};
\end{tikzpicture}
\end{center}
```

これが 2-3-1 ネットワーク。**各接続が重みを運び、各ニューロン（入力除く）がバイアスを持ちます**。

各層は「隠れ状態」と呼ばれる数のベクトルを生みます。
テキストでは次元を増やす（単語を768個の数に符号化して意味を捉える）、画像では減らす（数百万ピクセルを扱える表現に圧縮）。
**隠れ状態に学習が宿ります**。

## ニューロンと活性化

各ニューロンは3つのことをします：(1) 各入力に対応する重みを掛ける、(2) 積を合計しバイアスを足す、(3) 合計を活性化関数に通す。
今はシグモイド：

$$
\sigma(z) = \frac{1}{1 + e^{-z}}
$$

シグモイドは任意の数を $(0, 1)$ に押し込みます。**滑らかな曲線**——パーセプトロンの硬いステップと違い、どこでも勾配が存在し、これが学習を可能にします。

---

# 2. 順伝播と行列次元

順伝播はデータを入力からネットワークの層を通して出力へ押し進めます。**学習は起こりません**——純粋な計算：掛け、足し、活性化、繰り返し。
各層で3つの操作が順に：

$$
z = Wx + b \quad (\text{線形変換}), \qquad a = \sigma(z) \quad (\text{活性化})
$$

ある層の出力が次層の入力になります——これが順伝播のすべて。

**次元追跡は深層学習で最重要のデバッグスキル**です。2-3-1 ネットワーク：

| ステップ | 演算 | 次元 | 結果の形 |
|---|---|---|---|
| 入力 | $x$ | — | $(2,)$ |
| 隠れ線形 | $W_1 x + b_1$ | $W_1: (3,2),\ b_1: (3,)$ | $(3,)$ |
| 隠れ活性化 | $\sigma(z_1)$ | — | $(3,)$ |
| 出力線形 | $W_2 h + b_2$ | $W_2: (1,3),\ b_2: (1,)$ | $(1,)$ |
| 出力活性化 | $\sigma(z_2)$ | — | $(1,)$ |

**規則**：層 $k$ の重み行列 $W$ は形 $(\text{層}k\text{のニューロン数},\ \text{層}k{-}1\text{のニューロン数})$。
行が現在層、列が前層。**形が合わなければバグ**です。

## 普遍近似定理

1989年、Cybenko は驚くべきことを証明：**1つの隠れ層と十分なニューロンで、ニューラルネットは任意の連続関数を任意の精度で近似できる**。

これは1隠れ層が常に最良という意味ではありません。理論的に**可能**という意味です。
実用では、深いネット（より多くの層、層あたり少ないニューロン）が、浅く広いネットよりはるかに少ない総パラメータで同じ関数を学びます——だから深層学習が機能します。

---

# Build It — 自分の手で作る

純粋 Python、NumPy なし。すべての行列演算をゼロから書きます。

## Layer と Network クラス

```python
import math, random

def sigmoid(x):
    x = max(-500.0, min(500.0, x))                   # オーバーフロー防止
    return 1.0 / (1.0 + math.exp(-x))

class Layer:
    def __init__(self, n_inputs, n_neurons, weights=None, biases=None):
        if weights is None:
            self.W = [[random.uniform(-1, 1) for _ in range(n_inputs)]
                      for _ in range(n_neurons)]
        else:
            self.W = weights
        self.b = biases if biases is not None else [0.0] * n_neurons

    def forward(self, x):
        # y_j = sigmoid(Σ W_ji x_i + b_j) for each neuron j
        return [sigmoid(sum(w*xi for w, xi in zip(self.W[j], x)) + self.b[j])
                for j in range(len(self.W))]

class Network:
    def __init__(self, layers):
        self.layers = layers

    def forward(self, x):
        for layer in self.layers:
            x = layer.forward(x)                      # 各層の出力が次層の入力に
        return x
```

**順伝播のすべて**：データを入れて全層を流し、反対側から出す。4行のロジック。
重み行列の形 $(n_\text{neurons}, n_\text{inputs})$ ——各行が1つのニューロンの全入力に対する重み。

## XOR を手調整重みで（2-2-1）

```python
hidden = Layer(2, 2,
               weights=[[20.0, 20.0], [-20.0, -20.0]],
               biases=[-10.0, 30.0])
output = Layer(2, 1, weights=[[20.0, 20.0]], biases=[-30.0])
net = Network([hidden, output])

for x, expected in [((0,0),0), ((0,1),1), ((1,0),1), ((1,1),0)]:
    y = net.forward(x)[0]
    print(f"{x} -> {y:.4f} → {1 if y>=0.5 else 0} (expected {expected})")
```

大きな重み（20, -20）でシグモイドをステップ関数のように動かします。
第1隠れニューロンが OR、第2が NAND を近似、出力ニューロンがそれらを AND で組み合わせて XOR に。

## 円分類（曲線の決定境界）

```python
random.seed(42)
data = []
for _ in range(200):
    x, y = random.uniform(-1,1), random.uniform(-1,1)
    label = 1 if x*x + y*y < 0.25 else 0              # 半径 0.5 の円の内/外
    data.append(([x, y], label))

circle_net = Network([Layer(2, 8), Layer(8, 1)])      # ランダム初期化で順伝播のみ
```

ランダム重みでは分類精度は低い——でも順伝播は動きます。学習（次レッスンの逆伝播）後、同じ構造が円の境界を学びます。

---

# Use It — PyTorch

```python
import torch.nn as nn

model = nn.Sequential(
    nn.Linear(2, 8), nn.Sigmoid(),                    # 自作 Layer と同等
    nn.Linear(8, 1), nn.Sigmoid(),
)
```

`nn.Linear(2, 8)` が自作 `Layer`：形 $(8, 2)$ の重み行列＋形 $(8,)$ のバイアス。
`nn.Sequential` が自作 `Network`：層を順に連結。違いは速度とスケール（GPU・バッチ・自動勾配）ですが、**順伝播のロジックは同一**です。

---

# AIとのつながり

| 概念 | どこで使われるか |
|---|---|
| 順伝播 | あらゆるモデルの推論ステップ |
| 隠れ層・隠れ状態 | 表現学習、埋め込み |
| 行列次元の追跡 | デバッグの基礎 |
| シグモイド | 二値出力、ゲート機構 |
| 普遍近似 | 深層学習が任意関数を学べる理論的根拠 |
| 合成可能性 | エンコーダ・デコーダ、Transformer |

---

# 演習

1. 2-4-2-1（隠れ層2つ）ネットを作り、XOR データでランダム重みの順伝播を実行。各層の中間出力を表示せよ。
2. 円分類の隠れ層サイズを 2/8/32 と変え、ランダム重みで順伝播を実行。出力分布はサイズで変わるか。なぜか。
3. `count_parameters` メソッドを実装し、784-256-128-10（MNIST 古典構造）の総パラメータ数を求めよ。
4. 3-4-4-2 ネットの順伝播を作り、RGB（0-1正規化）で2出力を観察せよ。
5. シグモイドを「リーキーステップ」($z<0$ で $0.01z$、それ以外1.0)に置き換え、XOR を手調整重みで動かせ。動くか。なぜ滑らかなシグモイドが好まれるか。

---

# 用語集

| 用語 | よく言われる説明 | 本当の意味 |
|---|---|---|
| 順伝播 | 「モデルを実行」 | 入力を全層に通す——重み倍、バイアス加、活性化——して出力を得る |
| 隠れ層 | 「中間部分」 | 入力と出力の間、値が訓練データに直接現れない層 |
| 多層ネットワーク | 「深層ニューラルネット」 | ニューロンを順次積み、各層の出力が次層の入力に |
| 活性化関数 | 「非線形性」 | 線形変換の後に適用し、決定境界に曲線を導入 |
| シグモイド | 「S字曲線」 | $\sigma(z)=1/(1+e^{-z})$、$(0,1)$ に押し込む、至る所滑らか・微分可能 |
| 重み行列 | 「パラメータ」 | 形 $(\text{現層},\ \text{前層})$ の学習可能な接続強度 |
| バイアスベクトル | 「オフセット」 | 行列積の後に足され、入力ゼロでもニューロンを活性化できる |
| 普遍近似 | 「NN は何でも学べる」 | 1隠れ層＋十分なニューロンで任意連続関数を近似——だが「十分」は数十億になりうる |
| 線形変換 | 「行列積ステップ」 | $z=Wx+b$、活性化前の計算、新空間への写像 |

---

# さらに学ぶ

- [Michael Nielsen: Neural Networks and Deep Learning, Ch. 1-2](http://neuralnetworksanddeeplearning.com/) — 順伝播・ネット構造の最良の無料解説
- [Cybenko (1989): Approximation by Superpositions of a Sigmoidal Function](https://link.springer.com/article/10.1007/BF02551274) — 普遍近似定理の原論文
- [3Blue1Brown: But what is a neural network?](https://www.youtube.com/watch?v=aircAruvnKk) — 層・重み・順伝播の20分視覚解説
- [Goodfellow, Bengio, Courville: Deep Learning, Ch. 6](https://www.deeplearningbook.org/) — 多層ネットの標準リファレンス、無料
