---
title: "ベクトル・行列とその演算"
subtitle: "ニューラルネットワークとは、ひと手間加えた行列の掛け算にすぎない"
author: "AI Engineering from Scratch — Phase 1 / Lesson 02"
lang: ja
---

# はじめに — なぜ行列演算なのか

ニューラルネットワークを作ろうとコードを読むと、必ずこんな行に出会います。

```
output = activation(weights @ input + bias)
```

この `@` が**行列の掛け算（行列積）**です。`weights` は行列、`input` はベクトル。
これらの演算が何をしているか知らなければ、この行はただの魔法に見えます。
逆に知っていれば、この1行が**ニューラルネット1層の順伝播そのもの**だと分かります。

モデルが処理する画像はピクセル値の行列、単語の埋め込みはベクトル、
そしてあらゆる層は行列による変換です。変数を理解せずにプログラムが書けないのと同じで、
行列演算に習熟せずにAIシステムは作れません。

このレッスンのゴールは次の4つです。

- 要素ごとの演算・行列積・転置・行列式・逆行列を持つ `Matrix` クラスをゼロから作る
- 要素ごとの積と行列積を区別し、それぞれいつ使うか説明できる
- 自作の `Matrix` クラスだけで、全結合層 $\mathrm{relu}(W\mathbf{x} + \mathbf{b})$ を実装できる
- ブロードキャストの規則と、フレームワークでのバイアス加算の仕組みを説明できる

---

# 1. ベクトル — 順序のある数の並び

ベクトルは、**向き**と**大きさ**を持つ数の並びです。AIではデータ点・特徴量・パラメータを表します。

$$
\vect{v} = [3,\ 4] \quad(\text{2次元}), \qquad
\vect{w} = [1,\ 0,\ -2] \quad(\text{3次元})
$$

2次元ベクトル $[3, 4]$ は平面上の座標 $(3, 4)$ を指し、長さ（大きさ）は

$$
\norm{\vect{v}} = \sqrt{3^2 + 4^2} = \sqrt{25} = 5
$$

です（おなじみの「3・4・5の直角三角形」）。

---

# 2. 行列 — 数の格子

行列は数を縦横に並べた2次元の格子です。**行（row）**と**列（column）**を持ち、
$m$ 行 $n$ 列の行列を「$m \times n$ 行列」と呼びます。

$$
A = \begin{bmatrix} 1 & 2 & 3 \\ 4 & 5 & 6 \end{bmatrix}
\qquad (2 \times 3\ \text{行列：2行3列})
$$

ニューラルネットでは、重み行列が入力ベクトルを出力ベクトルへ変換します。
たとえば入力784・出力128の層は、$128 \times 784$ の重み行列を使います。

---

# 3. 形状（shape）がなぜ重要か

行列積には厳格なルールがあります。**内側の次元が一致しなければならない**のです。

$$
(m \times n) \,@\, (n \times p) = (m \times p)
$$

具体的には次のようになります。

$$
\underbrace{(128 \times 784)}_{\text{重み}} \,@\, \underbrace{(784 \times 1)}_{\text{入力}}
= \underbrace{(128 \times 1)}_{\text{出力}}
$$

内側の次元 $784 = 784$ が一致しているので有効です。
PyTorch で「shape mismatch（形状不一致）」エラーが出るのは、まさにこのルール違反が原因です。

外側の次元（左の行数 $m$ と右の列数 $p$）が、結果の形 $m \times p$ になる、と覚えてください。

---

# 4. 演算マップ — どの演算が何に使われるか

| 演算 | 何をするか | ニューラルネットでの用途 |
|---|---|---|
| 加算 | 要素ごとに足す | 出力へのバイアス加算 |
| スカラー倍 | 全要素を定数倍 | 学習率 × 勾配 |
| 行列積 | ベクトルを変換 | 層の順伝播 |
| 転置 | 行と列を入れ替え | 誤差逆伝播 |
| 行列式 | 1つの数に要約 | 可逆かどうかの判定 |
| 逆行列 | 変換を元に戻す | 線形方程式を解く |
| 単位行列 | 何もしない行列 | 初期化、残差結合 |

---

# 5. 要素ごとの積 vs 行列積

初心者がいちばん混乱するのがこの区別です。**まったく別の演算**です。

## 要素ごとの積（アダマール積）

同じ位置どうしを掛けます。**両方の行列が同じ形**でなければなりません。記号は $\odot$ を使います。

$$
\begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}
\odot
\begin{bmatrix} 5 & 6 \\ 7 & 8 \end{bmatrix}
=
\begin{bmatrix} 1{\cdot}5 & 2{\cdot}6 \\ 3{\cdot}7 & 4{\cdot}8 \end{bmatrix}
=
\begin{bmatrix} 5 & 12 \\ 21 & 32 \end{bmatrix}
$$

## 行列積

「左の行」と「右の列」のドット積を取ります。**内側の次元が一致**していれば計算できます。

$$
\begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}
@
\begin{bmatrix} 5 & 6 \\ 7 & 8 \end{bmatrix}
=
\begin{bmatrix} 1{\cdot}5 + 2{\cdot}7 & 1{\cdot}6 + 2{\cdot}8 \\ 3{\cdot}5 + 4{\cdot}7 & 3{\cdot}6 + 4{\cdot}8 \end{bmatrix}
=
\begin{bmatrix} 19 & 22 \\ 43 & 50 \end{bmatrix}
$$

左上の要素 $19$ がどう生まれたか、図で見てみましょう。
**$A$ の1行目** $[1, 2]$ と **$B$ の1列目** $[5, 7]$ のドット積です。

```{=latex}
\begin{center}
\begin{tikzpicture}[scale=0.8]
  % 行列A
  \node at (-0.2,2.2) {$A$};
  \draw (0,1) rectangle (2,3);
  \draw (0,2) -- (2,2);
  \draw (1,1) -- (1,3);
  \node at (0.5,2.5) {1}; \node at (1.5,2.5) {2};
  \node at (0.5,1.5) {3}; \node at (1.5,1.5) {4};
  \draw[red, thick] (0,2) rectangle (2,3); % 1行目を強調
  % 行列B
  \node at (2.8,3.2) {$B$};
  \draw (3,1) rectangle (5,3);
  \draw (3,2) -- (5,2);
  \draw (4,1) -- (4,3);
  \node at (3.5,2.5) {5}; \node at (4.5,2.5) {6};
  \node at (3.5,1.5) {7}; \node at (4.5,1.5) {8};
  \draw[blue, thick] (3,1) rectangle (4,3); % 1列目を強調
  % 結果
  \node at (5.8,2.2) {$=$};
  \draw (6.3,1) rectangle (8.3,3);
  \draw (6.3,2) -- (8.3,2);
  \draw (7.3,1) -- (7.3,3);
  \node[red] at (6.8,2.5) {19}; \node at (7.8,2.5) {22};
  \node at (6.8,1.5) {43}; \node at (7.8,1.5) {50};
  \node[align=center] at (4,0.2) {\small 赤い行 $[1,2]$ と 青い列 $[5,7]$ のドット積 $=1{\cdot}5+2{\cdot}7=19$};
\end{tikzpicture}
\end{center}
```

演算が違えば、ルールも結果も違います。混同しないようにしましょう。

---

# 6. ブロードキャスト

出力の行列に**バイアスベクトル**を足すとき、形が一致しません。
そこで**ブロードキャスト**が、小さい配列を引き伸ばして大きい方に合わせます。

$$
\begin{bmatrix} 1 & 2 & 3 \\ 4 & 5 & 6 \end{bmatrix}
+ [10,\ 20,\ 30]
$$

ベクトルを各行にコピーして引き伸ばすと、

$$
\begin{bmatrix} 1 & 2 & 3 \\ 4 & 5 & 6 \end{bmatrix}
+
\begin{bmatrix} 10 & 20 & 30 \\ 10 & 20 & 30 \end{bmatrix}
=
\begin{bmatrix} 11 & 22 & 33 \\ 14 & 25 & 36 \end{bmatrix}
$$

現代のフレームワークはこれを自動で行います。仕組みを理解しておくと、
「形が合っていないように見えるのにコードが動く」ときに戸惑わずに済みます。

---

# 7. 行列式・逆行列・単位行列

## 行列式（determinant）

行列が面積（2次元）や体積（3次元）を**どれだけ拡大・縮小するか**を表す1つの数です。
$2 \times 2$ 行列なら簡単です。

$$
A = \begin{bmatrix} a & b \\ c & d \end{bmatrix}
\;\Longrightarrow\;
\det A = ad - bc
$$

行列式が $0$ なら、その変換は「ある次元を潰してしまう」——
つまり情報が失われ、**元に戻せません（逆行列が存在しません）**。

## 逆行列（inverse）

変換を打ち消す行列です。$2 \times 2$ なら次の公式で求まります（$\det A \neq 0$ のとき）。

$$
A^{-1} = \frac{1}{ad - bc}
\begin{bmatrix} d & -b \\ -c & a \end{bmatrix}
$$

## 単位行列（identity）

「1を掛ける」ことの行列版です。どんなベクトルも変えずに通します。
残差結合（ResNet）の数学的な土台でもあります。

$$
I = \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix}, \qquad A\,A^{-1} = I
$$

---

# Build It — 自分の手で作る

## ベクトルクラス（Python）

```python
class Vector:
    def __init__(self, data):
        self.data = list(data)
        self.size = len(self.data)

    def __add__(self, other):
        return Vector([a + b for a, b in zip(self.data, other.data)])

    def __mul__(self, scalar):
        return Vector([x * scalar for x in self.data])

    def dot(self, other):
        return sum(a * b for a, b in zip(self.data, other.data))

    def magnitude(self):
        return sum(x ** 2 for x in self.data) ** 0.5
```

## 行列クラス — 中心となる演算

```python
class Matrix:
    def __init__(self, data):
        self.data = [list(row) for row in data]
        self.rows = len(self.data)
        self.cols = len(self.data[0])
        self.shape = (self.rows, self.cols)

    def __add__(self, other):
        return Matrix([
            [self.data[i][j] + other.data[i][j] for j in range(self.cols)]
            for i in range(self.rows)
        ])

    def element_wise_multiply(self, other):     # アダマール積（要素ごと）
        return Matrix([
            [self.data[i][j] * other.data[i][j] for j in range(self.cols)]
            for i in range(self.rows)
        ])

    def matmul(self, other):                    # 行列積 @
        return Matrix([
            [
                sum(self.data[i][k] * other.data[k][j] for k in range(self.cols))
                for j in range(other.cols)
            ]
            for i in range(self.rows)
        ])

    def transpose(self):                        # 転置
        return Matrix([
            [self.data[j][i] for j in range(self.rows)]
            for i in range(self.cols)
        ])

    def determinant(self):                      # 行列式（再帰的な余因子展開）
        if self.shape == (2, 2):
            return self.data[0][0] * self.data[1][1] - self.data[0][1] * self.data[1][0]
        det = 0
        for j in range(self.cols):
            minor = Matrix([
                [self.data[i][k] for k in range(self.cols) if k != j]
                for i in range(1, self.rows)
            ])
            det += ((-1) ** j) * self.data[0][j] * minor.determinant()
        return det

    @staticmethod
    def identity(n):
        return Matrix([[1 if i == j else 0 for j in range(n)] for i in range(n)])
```

`matmul` の二重ループが、第5節で見た「行と列のドット積」をそのまま実装していることに
注目してください。`sum(... for k ...)` の部分が、まさにドット積です。

## ニューラルネットの1層につなげる

```python
import random

inputs = Matrix([[0.5], [0.8], [0.2]])              # 3×1
weights = Matrix([[random.uniform(-1, 1) for _ in range(3)] for _ in range(2)])  # 2×3
bias = Matrix([[0.1], [0.1]])                       # 2×1

def relu_matrix(m):
    return Matrix([[max(0, val) for val in row] for row in m.data])

pre_activation = weights.matmul(inputs) + bias      # (2×3)@(3×1)+(2×1) = (2×1)
output = relu_matrix(pre_activation)
print(output.data)
```

これが全結合層 $\mathbf{y} = \mathrm{relu}(W\mathbf{x} + \mathbf{b})$ です。
あらゆるニューラルネットの全結合層が、まさにこれと同じことをしています。
形の流れ $(2 \times 3) @ (3 \times 1) = (2 \times 1)$ を、第3節のルールで確かめてください。

---

# Use It — 実務ではNumPy

NumPy は上のすべてを、より短く、桁違いに速く実行します。

```python
import numpy as np

A = np.array([[1, 2], [3, 4]])
B = np.array([[5, 6], [7, 8]])

print("A * B (要素ごと) =\n", A * B)        # アダマール積
print("A @ B (行列積)   =\n", A @ B)        # 行列積
print("A^T =\n", A.T)
print("det(A) =", np.linalg.det(A))
print("A^-1 =\n", np.linalg.inv(A))

# ニューラルネットの1層
inputs  = np.random.randn(3, 1)
weights = np.random.randn(2, 3)
bias    = np.array([[0.1], [0.1]])
output  = np.maximum(0, weights @ inputs + bias)    # relu(W@x + b)
```

Python の `@` 演算子は `__matmul__` を呼び出します。NumPy はこれを、C と Fortran で
書かれた最適化済み BLAS ルーチンで実装しており、**同じ数学を100倍速く**こなします。

ブロードキャストも自動です。

```python
matrix = np.array([[1, 2, 3], [4, 5, 6]])
bias = np.array([10, 20, 30])
print(matrix + bias)        # 1次元の bias が各行に自動で引き伸ばされる
```

これが、すべてのニューラルネットフレームワークにおけるバイアス加算の仕組みです。

---

# AIとのつながり

ここで作った `Matrix` クラスは、Phase 3 / Lesson 10 で作る
**ミニ・ニューラルネットフレームワーク**の土台になります。

| 概念 | どこで使われるか |
|---|---|
| 行列積 | すべての層の順伝播、線形変換 |
| 転置 | 誤差逆伝播（勾配の形を合わせる） |
| 要素ごとの積 | 活性化の勾配、ゲート機構（LSTM/GRU） |
| 行列式・逆行列 | 線形方程式の求解、可逆性の判定 |
| 単位行列 | 残差結合（ResNet）、重み初期化 |
| ブロードキャスト | バイアス加算、バッチ処理 |

---

# 演習

1. **逆行列の検証。** `A @ A.inverse_2x2()` を計算し、単位行列になることを確かめよ。
   異なる3つの $2 \times 2$ 行列で試せ。行列式が $0$ のとき何が起きるか。
2. **3×3の逆行列。** 余因子（adjugate）法で $3 \times 3$ の逆行列を計算できるよう拡張し、
   NumPy の `np.linalg.inv` と照合せよ。
3. **2層ネットワーク。** 自作の `Matrix` クラスだけ（NumPy なし）で、
   入力(3) → 隠れ層(4) → 出力(2) の2層ネットを作り、順伝播してすべての形が正しいか確認せよ。

---

# 用語集

| 用語 | よく言われる説明 | 本当の意味 |
|---|---|---|
| ベクトル | 「矢印」 | 順序のある数の並び。AIでは高次元空間の点 |
| 行列 | 「数の表」 | 線形変換。ベクトルをある空間から別の空間へ写す |
| 行列積 | 「数を掛けるだけ」 | 第1行列の各行と第2行列の各列のドット積。順序が重要 |
| 転置 | 「ひっくり返す」 | 行と列の入れ替え。$m\times n$ を $n\times m$ に。逆伝播で必須 |
| 行列式 | 「行列から出る数」 | 面積（2D）/体積（3D）の拡大率。0なら次元を潰す |
| 逆行列 | 「行列を元に戻す」 | 変換を逆転する行列。行列式が0でないときだけ存在 |
| 単位行列 | 「つまらない行列」 | 「1を掛ける」の行列版。残差結合で使う |
| ブロードキャスト | 「形を直す魔法」 | 小さい配列を繰り返して大きい方に合わせる |
| 要素ごとの積 | 「普通の掛け算」 | 同じ位置どうしを掛ける。両者は同じ形（または放送可能）であること |

---

# さらに学ぶ

- [3Blue1Brown: Essence of Linear Algebra](https://www.3blue1brown.com/topics/linear-algebra) — 本レッスンの全演算に対する視覚的な直感
- [NumPy のブロードキャスト解説](https://numpy.org/doc/stable/user/basics.broadcasting.html) — NumPy が従う正確な規則
- [Stanford CS229 線形代数レビュー](http://cs229.stanford.edu/section/cs229-linalg.pdf) — ML向け線形代数の簡潔なリファレンス
