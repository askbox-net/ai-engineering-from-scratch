---
title: "活性化関数 — 非線形性が深層学習を可能にする"
subtitle: "活性化関数なしでは、深いネットも単なる行列の積——線形変換1つに等価。シグモイドから ReLU、GELU まで、現代を作った非線形性を見る"
author: "AI Engineering from Scratch — Phase 3 / Lesson 04"
lang: ja
---

# はじめに — なぜ「ぐにゃっと曲げる」必要があるのか

10層の超強力ニューラルネットを作ったとします。各層は $h = Wx + b$。活性化関数を入れなかった結果——
$h_{10} = W_{10}(W_9(\dots(W_1 x + b_1) + \dots) + b_9) + b_{10}$ を展開すると、これは**ただ1つの行列乗算と1つのバイアス加算**に等価です。

**活性化関数なしでは、どれだけ層を積んでも線形分類器を超えられません**。XOR は永遠に解けない。
活性化関数は何をするか——**直線を曲げる**。各層の後ろに非線形変換を挟むことで、ネットは曲線・領域・任意の決定境界を表現できるようになります。

ゴールは次の4つです。

- 主要な活性化関数（シグモイド、tanh、ReLU、Leaky ReLU、GELU、Swish、Softmax）を導関数とともに実装する
- なぜ非線形性が必要かを 1 つの式と 2 行のコードで証明する
- 勾配消失問題（深いシグモイドネット）と死んだ ReLU 問題を再現し可視化する
- 隠れ層は ReLU、二値出力はシグモイド、多クラスは Softmax を選ぶ理由を即答できるようにする

---

# 1. なぜ非線形性が必要か——1 行の証明

線形関数の合成は線形。$f(x) = Ax$、$g(x) = Bx$ なら $g(f(x)) = BAx = Cx$。
新しい行列 $C$ を 1 つ持っただけで、表現力は単層と変わらない。

```python
import numpy as np
W1 = np.random.randn(3, 2);  W2 = np.random.randn(1, 3)
x  = np.array([1.0, 2.0])
print(W2 @ (W1 @ x))                          # 2層線形
print((W2 @ W1) @ x)                          # 単層線形（同値）
# どちらも同じ数。10層でも結果は変わらない。
```

これが「活性化を挟む」理由です。$h = \sigma(Wx + b)$ のように非線形 $\sigma$ を入れると、合成は崩れ、ネットは曲面を学べます。

---

# 2. 主要な活性化関数

## 2.1 シグモイド σ(x) = 1/(1 + e^{-x})

出力は (0, 1)。確率に見えるので二値分類の出力層で使われます。
微分は $\sigma'(x) = \sigma(x)(1 - \sigma(x))$、**最大値は 0.25**。

**問題**：飽和した領域（|x| 大）で勾配 ≈ 0 → 勾配消失。深い隠れ層では使わない。

## 2.2 tanh — シグモイドの中央寄せ版

$\tanh(x) = (e^x - e^{-x}) / (e^x + e^{-x})$、出力 (-1, 1)、ゼロ中心。
微分は $1 - \tanh^2(x)$、**最大 1**。シグモイドより勾配は強いが、依然として飽和する。

## 2.3 ReLU — 現代の標準

$$
\text{ReLU}(x) = \max(0, x), \qquad \text{ReLU}'(x) = \begin{cases} 1 & x > 0 \\ 0 & x \le 0 \end{cases}
$$

**正の領域では勾配がそのまま通る**——飽和しない。計算は比較1回。
2012年以降の深層学習革命の主要因。CNN、Transformer の FFN、ResNet——どこでも ReLU。

**問題：死んだ ReLU**。バイアスが大きく負に動くと、すべての入力で出力 0、勾配 0 → 永遠に更新されないニューロン。

## 2.4 Leaky ReLU — 死を防ぐ

$$
\text{LeakyReLU}(x) = \begin{cases} x & x > 0 \\ \alpha x & x \le 0 \end{cases}, \quad \alpha = 0.01
$$

負の領域でも小さな勾配を流すので死なない。ReLU で訓練が不安定なら試す価値あり。

## 2.5 GELU — Transformer の選択

$\text{GELU}(x) = x \cdot \Phi(x)$（$\Phi$ は標準正規分布の累積分布関数）。
ReLU を滑らかにしたもので、負の領域も少し通す（小さな負も出力できる）。
**BERT、GPT、T5——主要な LLM はすべて GELU**。

実装は近似式 $\text{GELU}(x) \approx 0.5 x (1 + \tanh[\sqrt{2/\pi}(x + 0.044715 x^3)])$。

## 2.6 Swish (SiLU) — GELU の親戚

$\text{Swish}(x) = x \cdot \sigma(x)$。Google 提案。EfficientNet、Mistral などで使用。GELU と性能はほぼ同等。

## 2.7 Softmax — 多クラス出力専用

$$
\text{softmax}(z)_i = \frac{e^{z_i}}{\sum_j e^{z_j}}
$$

ベクトル全体を確率分布に変換（合計 1）。**隠れ層には使わない**——出力層のみ。
数値安定化のため通常 $z_i - \max_j z_j$ を引いてから exp を取る（オーバーフロー回避）。

---

# 3. 4 つの活性化関数を 1 枚で見る

```{=latex}
\begin{center}
\begin{tikzpicture}[scale=1.0, font=\scriptsize]
  % 軸
  \draw[->, gray!60] (-3.2, 0) -- (3.2, 0) node[right]{$x$};
  \draw[->, gray!60] (0, -1.6) -- (0, 3.2) node[above]{$f(x)$};
  \foreach \x in {-3,-2,-1,1,2,3}
    \draw[gray!40] (\x, 0.05) -- (\x, -0.05) node[below, font=\tiny]{\x};
  \foreach \y in {-1,1,2,3}
    \draw[gray!40] (0.05, \y) -- (-0.05, \y) node[left, font=\tiny]{\y};
  % sigmoid（青）: 1/(1+e^-x)
  \draw[blue, thick, smooth, domain=-3:3, samples=60]
    plot (\x, {1/(1 + exp(-\x))});
  \node[blue, font=\tiny] at (2.6, 0.7) {sigmoid};
  % tanh（赤）
  \draw[red, thick, smooth, domain=-3:3, samples=60]
    plot (\x, {tanh(\x)});
  \node[red, font=\tiny] at (2.6, 1.2) {tanh};
  % ReLU（緑）
  \draw[green!50!black, thick] (-3, 0) -- (0, 0) -- (3, 3);
  \node[green!50!black, font=\tiny] at (2.6, 2.85) {ReLU};
  % GELU（オレンジ、近似）
  \draw[orange!80!black, thick, smooth, domain=-3:3, samples=60]
    plot (\x, {0.5 * \x * (1 + tanh(0.7978*(\x + 0.044715*\x*\x*\x)))});
  \node[orange!80!black, font=\tiny] at (2.6, 2.3) {GELU};
  % 凡例位置
  \node[font=\tiny, gray] at (0, -2.1) {横軸: 入力 \quad 縦軸: 出力（シグモイドは 0–1、tanh は -1–1、ReLU/GELU は上限なし）};
\end{tikzpicture}
\end{center}
```

**読み方**：
- **シグモイド/tanh** は両端で平坦 → 微分 ≈ 0 → 勾配消失。
- **ReLU** は $x > 0$ で線形、傾き 1 で勾配を保つが、$x \le 0$ で完全に死ぬ。
- **GELU** は ReLU の滑らかな版。負の領域でも小さく勾配を流す——Transformer の標準。

---

# 4. 勾配消失を 10 層で実証する

10 層のシグモイドネットを作り、入力から最初の層への勾配を見ます。
$\sigma'$ の最大が 0.25 なので、10 層で 0.25^{10} ≈ 0.00000095。
最初の層は**ほぼ更新されない**——これが勾配消失問題です。

ReLU に置き換えると、$\text{ReLU}'$ は正領域で 1 なので、勾配は層を通っても縮みません。

---

# 5. どれを選ぶか

| 場所 | 推奨 | 理由 |
|---|---|---|
| 隠れ層（一般） | **ReLU** | 速い・飽和しない・大半のケースで十分 |
| 隠れ層（Transformer/LLM） | **GELU** | BERT/GPT/T5 が採用、滑らかな勾配 |
| 隠れ層（ReLU が死ぬ） | **Leaky ReLU** | 負の領域も勾配を流す |
| 二値分類の出力 | **Sigmoid** | (0, 1) で確率として解釈 |
| 多クラス分類の出力 | **Softmax** | 確率分布（合計 1） |
| 回帰の出力 | **なし**（恒等） | 値域を制限したくない |
| RNN/LSTM のゲート | **Sigmoid + tanh** | (0,1) でゲート、(-1,1) で値 |

---

# Build It — 自分の手で作る

## NumPy 実装（順伝播＋微分）

```python
import numpy as np

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))

def sigmoid_grad(x):
    s = sigmoid(x)
    return s * (1 - s)                            # 最大値 0.25

def tanh(x):
    return np.tanh(x)

def tanh_grad(x):
    return 1 - np.tanh(x) ** 2                    # 最大値 1

def relu(x):
    return np.maximum(0, x)

def relu_grad(x):
    return (x > 0).astype(float)                  # 0 or 1

def leaky_relu(x, alpha=0.01):
    return np.where(x > 0, x, alpha * x)

def leaky_relu_grad(x, alpha=0.01):
    return np.where(x > 0, 1.0, alpha)

def gelu(x):                                       # tanh 近似
    return 0.5 * x * (1 + np.tanh(np.sqrt(2/np.pi) * (x + 0.044715 * x**3)))

def softmax(z):
    z = z - z.max(axis=-1, keepdims=True)         # 数値安定化
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)
```

## 勾配消失を再現する

```python
np.random.seed(0)
def deep_forward(x, n_layers, activation):
    h, grads = x, []
    for _ in range(n_layers):
        W = np.random.randn(len(h), len(h)) * 0.5
        z = W @ h
        h = activation(z)
        grads.append(np.mean(np.abs(z)))          # 各層の活性化規模
    return grads

print("シグモイド勾配（規模）:", deep_forward(np.random.randn(10), 10, sigmoid))
print("ReLU 勾配（規模）:     ", deep_forward(np.random.randn(10), 10, relu))
# 出力例:
# シグモイド: [..., ..., ..., ...] ← 急速に縮む
# ReLU:        [..., ..., ..., ...] ← ほぼ一定
```

## 死んだ ReLU

```python
W = np.array([[-2.0, -2.0], [-2.0, -2.0]])
b = np.array([-5.0, -5.0])
inputs = np.array([[1.0, 1.0], [0.5, 0.5], [2.0, 2.0]])
for x in inputs:
    z = W @ x + b
    print(f"x={x}, z={z}, relu(z)={relu(z)}, grad={relu_grad(z)}")
# どの入力でも出力 0、勾配 0 → 更新されない（死んだニューロン）
```

---

# Use It — PyTorch

```python
import torch.nn as nn

# 隠れ層用
nn.Sigmoid(), nn.Tanh(), nn.ReLU(), nn.LeakyReLU(0.01)
nn.GELU(), nn.SiLU()                                   # SiLU = Swish

# 多クラス出力（通常は CrossEntropyLoss が内部で softmax を取るので明示的には書かない）
nn.Softmax(dim=-1)

# Transformer ブロックでの典型例
ffn = nn.Sequential(
    nn.Linear(768, 3072),
    nn.GELU(),                                         # ← BERT/GPT の選択
    nn.Linear(3072, 768),
)
```

PyTorch では `nn.ReLU(inplace=True)` でメモリ節約も可能（順伝播の入力を上書き）。

---

# AIとのつながり

| 概念 | どこで使われるか |
|---|---|
| ReLU | CNN、ResNet、ほとんどの隠れ層 |
| GELU | BERT、GPT、T5、すべての主要 LLM |
| Sigmoid | ゲート（LSTM/GRU）、二値出力、注意機構の一部 |
| Softmax | 分類出力、注意機構の重み |
| Swish/SiLU | EfficientNet、Mistral |
| Leaky ReLU | GAN の判別器、ReLU が不安定なケース |
| 勾配消失 | RNN を扱う Phase 9、正規化を扱う Phase 6 の動機 |

---

# 演習

1. 隠れ層 50・深さ 5 の MNIST 分類器を、シグモイドと ReLU の 2 種類で訓練し、学習曲線を比較せよ。
2. 自作の `relu` と `relu_grad` を使い、第 1 章 1 行の証明スクリプトに ReLU を挟むと出力が線形にならないことを確認せよ。
3. ある層の重みをすべて大きな負の値に初期化し、訓練前の勾配を計測。死んだ ReLU を再現し、Leaky ReLU に置き換えて挙動の差を見よ。
4. `softmax(z)` と `softmax(z + 1000)` が同じ結果になることをコードで確認（数値安定化の意味）。
5. GELU と Swish を実装し、ある同じネットワークで損失曲線を比較。違いはどれくらいあるか。

---

# 用語集

| 用語 | よく言われる説明 | 本当の意味 |
|---|---|---|
| 活性化関数 | 「ニューロンを発火させる」 | 線形演算 $Wx+b$ の後に適用する非線形関数。これがないと深さは無意味 |
| 非線形性 | 「曲がる」 | $f(\alpha x + \beta y) \neq \alpha f(x) + \beta f(y)$。これにより深層は新しい関数族を表現できる |
| シグモイド | 「S 字曲線」 | $1/(1+e^{-x})$。出力 (0,1)。深い層では勾配消失を起こす |
| tanh | 「ゼロ中心のシグモイド」 | $(-1, 1)$ への双曲正接。シグモイドより勾配が強いが依然飽和 |
| ReLU | 「正なら通す」 | $\max(0, x)$。現代の標準。飽和せず計算が速いが、負側で死ぬ |
| Leaky ReLU | 「死なない ReLU」 | 負領域でも傾き $\alpha$（典型 0.01）で勾配を流す |
| GELU | 「滑らかな ReLU」 | $x \cdot \Phi(x)$。Transformer 系の標準。滑らかで負側も少し通る |
| Swish (SiLU) | 「GELU の親戚」 | $x \cdot \sigma(x)$。Google が提案、EfficientNet/Mistral で使用 |
| Softmax | 「確率に変換」 | ベクトル $z$ を分布に。$z_i - \max z$ で数値安定化が必須 |
| 勾配消失 | 「学べない」 | 深い層で勾配が指数的に縮む。シグモイドの $\sigma' \le 0.25$ が主因 |
| 死んだ ReLU | 「永遠に 0 を出す」 | 大きな負バイアスで全入力に対し出力 0、勾配 0 → 学習不能 |
| 飽和 | 「平坦になる」 | $|x|$ が大きいとき活性化の傾きがほぼ 0、勾配が消える |

---

# さらに学ぶ

- He et al. (2015): "Delving Deep into Rectifiers" — ReLU と PReLU、He 初期化の論文
- Hendrycks & Gimpel (2016): "Gaussian Error Linear Units (GELUs)"
- [Karpathy: Yes you should understand backprop](https://karpathy.medium.com/yes-you-should-understand-backprop-7e7c1d4a4f6) — 死んだ ReLU と勾配消失の実用的な解説
