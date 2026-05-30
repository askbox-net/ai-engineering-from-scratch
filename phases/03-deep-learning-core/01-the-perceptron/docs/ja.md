---
title: "パーセプトロン"
subtitle: "パーセプトロンはニューラルネットの原子。割れば、重み・バイアス・決定が出てくる"
author: "AI Engineering from Scratch — Phase 3 / Lesson 01"
lang: ja
---

# はじめに — 1つのニューロンで学ぶ

ベクトルとドット積は知っている。行列が入力を出力に変換することも知っている。
**では、機械はどの変換を使うかをどう「学ぶ」のか？**

パーセプトロンがこれに答えます。最も単純な学習機械：入力を取り、重みを掛け、バイアスを足し、二値の決定を出す。
そして調整する。それだけ。**これまで作られたすべてのニューラルネットは、この発想を層状に積んだもの**です。

パーセプトロンを理解することは、コードでの「学習」が何を意味するかを理解すること——出力が現実と一致するまで数を調整する、ということです。

ゴールは次の4つです。

- パーセプトロンをゼロから実装する（重み更新則とステップ活性化関数）
- 単一パーセプトロンが線形分離可能な問題しか解けないことを説明し、XOR の失敗を示す
- OR・NAND・AND ゲートを組み合わせて多層パーセプトロンで XOR を解く
- シグモイド活性化と誤差逆伝播で2層ネットワークを学習し、XOR を自動で学ぶ

---

# 1. 1ニューロン、1決定

パーセプトロンは $n$ 個の入力を取り、各々に重みを掛け、合計しバイアスを足し、活性化関数を通します。

$$
z = \sum_i w_i x_i + b, \qquad \text{step}(z) = \begin{cases} 1 & z \ge 0 \\ 0 & z < 0 \end{cases}
$$

これは**線形分類器**です。重みとバイアスが線（高次元では超平面）を定義し、入力空間を2領域に分けます。
2入力なら、$w_1 x_1 + w_2 x_2 + b = 0$ が2D空間を通る線になります。

## 学習則

```
各訓練例 (x, y_true) について:
    y_pred = predict(x)
    error = y_true - y_pred
    各重みについて:
        w_i = w_i + lr × error × x_i
    bias = bias + lr × error
```

予測が正しければ error=0 で何も変わらない。0と予測すべきだが1なら重みが増える、逆なら減る。
学習率が調整の大きさを制御します。

---

# 2. XOR 問題 — 単一パーセプトロンの限界

AND と OR は線形分離可能（1本の線で 0 と 1 を分けられる）。**XOR は不可能**——
$(0,0), (1,1)$ と $(0,1), (1,0)$ を分ける単一の線は存在しません。

```{=latex}
\begin{center}
\begin{tikzpicture}[scale=1.4, font=\scriptsize]
  % --- AND（線形分離可能）---
  \begin{scope}
    \draw[->, gray!60] (-0.3,0) -- (1.6,0) node[right]{$x_1$};
    \draw[->, gray!60] (0,-0.3) -- (0,1.6) node[above]{$x_2$};
    % 4点: 00,01,10 = 0（赤×）、11 = 1（青○）
    \node[red, font=\bfseries] at (0,0) {$\times$};
    \node[red, font=\bfseries] at (0,1) {$\times$};
    \node[red, font=\bfseries] at (1,0) {$\times$};
    \filldraw[blue!70] (1,1) circle (2.2pt);
    % 分離線
    \draw[thick, green!50!black] (0.4,1.3) -- (1.3,0.4);
    \node at (0.65,-0.45) {\textbf{AND}（分離可能）};
  \end{scope}
  % --- XOR（線形分離不可能）---
  \begin{scope}[xshift=3cm]
    \draw[->, gray!60] (-0.3,0) -- (1.6,0) node[right]{$x_1$};
    \draw[->, gray!60] (0,-0.3) -- (0,1.6) node[above]{$x_2$};
    % 4点: 00,11 = 0（赤×）、01,10 = 1（青○）
    \node[red, font=\bfseries] at (0,0) {$\times$};
    \node[red, font=\bfseries] at (1,1) {$\times$};
    \filldraw[blue!70] (0,1) circle (2.2pt);
    \filldraw[blue!70] (1,0) circle (2.2pt);
    \node[red!50!black, font=\tiny] at (0.5,0.85) {？};
    \node[red!50!black, font=\tiny] at (0.5,0.15) {？};
    \node at (0.65,-0.45) {\textbf{XOR}（線が引けない）};
  \end{scope}
\end{tikzpicture}
\end{center}
```

これは**根本的な限界**。Minsky と Papert が1969年にこれを証明し、ニューラルネット研究はほぼ10年止まりました。
**修正**：パーセプトロンを層に積む。多層パーセプトロンが2つの線形決定を組み合わせて非線形決定を作ります。

---

# 3. XOR を多層で解く

ヒント：XOR = (x1 OR x2) AND NOT(x1 AND x2)。3つのパーセプトロンを組み合わせます：

$$
\text{OR}(x_1, x_2) \to h_1, \quad \text{NAND}(x_1, x_2) \to h_2, \quad \text{AND}(h_1, h_2) \to y
$$

|入力|OR|NAND|AND(OR, NAND)|XOR 期待値|
|---|---|---|---|---|
|(0,0)|0|1|0|0|
|(0,1)|1|1|1|1|
|(1,0)|1|1|1|1|
|(1,1)|1|0|0|0|

**ゲートを手で配線すれば動きます。** しかし実問題では正しい重みが事前にわかりません——次レッスンの逆伝播でこれを自動学習します。

---

# Build It — 自分の手で作る

## パーセプトロンと論理ゲート

```python
class Perceptron:
    def __init__(self, n_inputs, lr=0.1):
        self.weights = [0.0] * n_inputs
        self.bias = 0.0
        self.lr = lr

    def predict(self, x):
        z = sum(w*xi for w, xi in zip(self.weights, x)) + self.bias
        return 1 if z >= 0 else 0                     # ステップ関数

    def train(self, data, epochs=100):
        for ep in range(epochs):
            errors = 0
            for x, y in data:
                err = y - self.predict(x)
                if err != 0:
                    errors += 1
                    for i in range(len(self.weights)):
                        self.weights[i] += self.lr * err * x[i]   # 重み更新則
                    self.bias += self.lr * err
            if errors == 0:
                return ep + 1                         # 収束したエポック
        return None                                   # 収束せず

# AND は1本の線で分離可能なので収束する
p_and = Perceptron(2)
p_and.train([((0,0), 0), ((0,1), 0), ((1,0), 0), ((1,1), 1)])
print([p_and.predict(x) for x in [(0,0),(0,1),(1,0),(1,1)]])   # [0, 0, 0, 1]

# XOR は分離不可能 → どんなに訓練しても収束しない
p_xor = Perceptron(2)
p_xor.train([((0,0), 0), ((0,1), 1), ((1,0), 1), ((1,1), 0)], epochs=1000)
```

## 2層ネットワーク（シグモイド＋逆伝播の予告）

```python
import math, random

class TwoLayerNet:
    def __init__(self, lr=2.0):
        random.seed(0)
        self.W1 = [[random.uniform(-1,1), random.uniform(-1,1)] for _ in range(2)]
        self.b1 = [random.uniform(-1,1) for _ in range(2)]
        self.W2 = [random.uniform(-1,1) for _ in range(2)]
        self.b2 = random.uniform(-1,1)
        self.lr = lr

    def sig(self, x):
        x = max(-500, min(500, x))
        return 1/(1+math.exp(-x))

    def forward(self, x):
        self.x = x
        self.h = [self.sig(sum(w*xi for w, xi in zip(self.W1[i], x)) + self.b1[i])
                  for i in range(2)]
        self.y = self.sig(sum(w*hi for w, hi in zip(self.W2, self.h)) + self.b2)
        return self.y

    def train_step(self, x, target):
        y = self.forward(x)
        err = target - y
        # 出力の勾配（シグモイドの微分は y(1-y)）
        d_out = err * y * (1 - y)
        # 隠れ層の勾配（連鎖律）
        d_h = [d_out * self.W2[i] * self.h[i] * (1 - self.h[i]) for i in range(2)]
        # 重み更新
        for i in range(2):
            self.W2[i] += self.lr * d_out * self.h[i]
        self.b2 += self.lr * d_out
        for i in range(2):
            for j in range(2):
                self.W1[i][j] += self.lr * d_h[i] * x[j]
            self.b1[i] += self.lr * d_h[i]

net = TwoLayerNet()
for _ in range(10000):
    for x, t in [((0,0),0), ((0,1),1), ((1,0),1), ((1,1),0)]:
        net.train_step(x, t)
print([round(net.forward(x), 3) for x in [(0,0),(0,1),(1,0),(1,1)]])   # XOR を学習
```

2つの違い：(1) シグモイドがステップ関数を置き換え、滑らかなので勾配が存在、(2) `train` が誤差を出力から隠れ層へ逆向きに伝える——
これが**20行の誤差逆伝播**で、Lesson 03 で本格的に導出します。

---

# Use It — scikit-learn

```python
from sklearn.linear_model import Perceptron
import numpy as np

X = np.array([[0,0],[0,1],[1,0],[1,1]])
y = np.array([0, 0, 0, 1])                            # AND
clf = Perceptron(max_iter=100).fit(X, y)
print([clf.predict([x])[0] for x in X])               # [0, 0, 0, 1]
```

5行。自作の30行 Perceptron と同じことをします。中核ループは同一：重み付き和、ステップ関数、誤差で重み更新。

本番ネットワークでは：ステップ関数 → シグモイド/ReLU、重みは逆伝播で自動学習、層は深く（3, 10, 100+）。
同じ原理：**各層が前層の出力から新しい特徴を作る**。単一パーセプトロンは直線しか引けない。積めば、どんな形でも引ける。

---

# AIとのつながり

| 概念 | どこで使われるか |
|---|---|
| 重み・バイアス | あらゆるニューラルネット層のパラメータ |
| ステップ → シグモイド/ReLU | 活性化関数（Lesson 04） |
| XOR と多層 | なぜ深層学習が必要か |
| 重み更新則 | 勾配降下の前身 |
| 誤差逆伝播の芽 | Lesson 03 で本格化 |

---

# 演習

1. NAND ゲートでパーセプトロンを訓練し、重みとバイアスが妥当な決定境界を作ることを確かめよ。
2. 各エポックで決定境界 $w_1 x_1 + w_2 x_2 + b = 0$ を表示し、AND 訓練中に線がどう動くか観察せよ。
3. 3入力のうち少なくとも2つが1のとき1を出すパーセプトロン（多数決）を作れ。線形分離可能か。

---

# 用語集

| 用語 | よく言われる説明 | 本当の意味 |
|---|---|---|
| パーセプトロン | 「偽のニューロン」 | 線形分類器。入力と重みのドット積＋バイアスをステップ関数に通す |
| 重み | 「入力の重要度」 | 各入力の決定への寄与をスケールする倍率 |
| バイアス | 「しきい値」 | 決定境界をずらす定数。入力ゼロでも発火できる |
| 活性化関数 | 「値を押し込む」 | 重み付き和の後に適用——パーセプトロンはステップ、現代はシグモイド/ReLU |
| 線形分離可能 | 「直線で分けられる」 | 単一の超平面でクラスを完全に分けられるデータ |
| XOR 問題 | 「パーセプトロンにできないこと」 | 単層ネットが非線形分離関数を学べないことの証拠 |
| 決定境界 | 「分類器が切り替わる場所」 | $w\cdot x + b = 0$。入力空間を2クラスに分ける |
| 多層パーセプトロン | 「本物のニューラルネット」 | 層に積まれたパーセプトロン。各層の出力が次層の入力に |

---

# さらに学ぶ

- Rosenblatt (1958): "The Perceptron" — すべてを始めた原論文
- Minsky & Papert (1969): "Perceptrons" — XOR が単層で解けないことを示し、10年間研究を止めた本
- [Michael Nielsen: Neural Networks and Deep Learning, Ch. 1](http://neuralnetworksanddeeplearning.com/) — パーセプトロンがネットに合成される最良の視覚的説明
