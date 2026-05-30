---
title: "行列による変換"
subtitle: "行列とは空間を作り変える機械。すべての点に何をするか分かれば、変換のすべてが分かる"
author: "AI Engineering from Scratch — Phase 1 / Lesson 03"
lang: ja
---

# はじめに — なぜ「変換」なのか

PCA の説明を読むと「共分散行列の固有ベクトルを求める」と書いてあります。
モデルの安定性の話では「すべての固有値の大きさが1未満か確認する」と出てきます。
データ拡張では「ランダムな回転を適用する」と言われます。
これらは、**行列が空間に対して幾何学的に何をしているか**を理解するまで意味が通りません。

行列はただの数の格子ではありません。**空間を操作する機械**です。
回転行列は点を回し、拡大縮小行列は引き伸ばし、せん断行列は傾けます。
ニューラルネットがデータに施す変換は、すべてこれらの演算か、その合成です。
このレッスンで、その操作を具体的にします。

ゴールは次の4つです。

- 回転・拡大縮小・せん断・反射の行列を作り、2D/3Dの点に適用できる
- 複数の変換を行列積で合成し、「順序が重要」であることを確かめられる
- $2\times2$ 行列の固有値・固有ベクトルを特性方程式から計算できる
- 固有値が PCA の方向・RNN の安定性・スペクトラルクラスタリングを決める理由を説明できる

---

# 1. 変換は行列で書ける

2次元のあらゆる線形変換は $2\times2$ 行列で書けます。鍵は、その行列が
**基底ベクトル $\vect{e_1}=[1,0]$ と $\vect{e_2}=[0,1]$ がどこへ移るか**を教えてくれることです。
基底の行き先さえ分かれば、残りの点はすべてその組み合わせで決まります。

つまり、**行列の各列が「変換後の新しい基底ベクトル」**です。

$$
M = \begin{bmatrix} \uparrow & \uparrow \\ \vect{e_1}' & \vect{e_2}' \\ \downarrow & \downarrow \end{bmatrix}
$$

---

# 2. 回転

角度 $\theta$ の回転は、距離も角度も保ったまま、すべての点を円弧に沿って動かします。

$$
R(\theta) = \begin{bmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{bmatrix}
$$

たとえば点 $(1, 0)$ を $45^\circ$ 回転すると $(\cos 45^\circ, \sin 45^\circ) \approx (0.71, 0.71)$ になります。

```{=latex}
\begin{center}
\begin{tikzpicture}[>=Stealth, scale=1.6]
  \draw[->, gray!60] (-0.3,0) -- (1.4,0) node[right]{$x$};
  \draw[->, gray!60] (0,-0.3) -- (0,1.3) node[above]{$y$};
  \draw[gray!30, dashed] (0,0) circle (1);
  \draw[->, thick, blue] (0,0) -- (1,0) node[right]{$(1,0)$};
  \draw[->, thick, red]  (0,0) -- (0.707,0.707) node[above right]{$(0.71,0.71)$};
  \draw[->, gray, dashed] (0.5,0) arc (0:45:0.5);
  \node[gray] at (0.62,0.27) {$45^\circ$};
\end{tikzpicture}
\end{center}
```

3次元では「軸のまわり」に回します。各軸ごとに回転行列があります。

$$
R_z(\theta) = \begin{bmatrix} \cos\theta & -\sin\theta & 0 \\ \sin\theta & \cos\theta & 0 \\ 0 & 0 & 1 \end{bmatrix},\quad
R_x(\theta) = \begin{bmatrix} 1 & 0 & 0 \\ 0 & \cos\theta & -\sin\theta \\ 0 & \sin\theta & \cos\theta \end{bmatrix},\quad
R_y(\theta) = \begin{bmatrix} \cos\theta & 0 & \sin\theta \\ 0 & 1 & 0 \\ -\sin\theta & 0 & \cos\theta \end{bmatrix}
$$

$R_z$ は $x$-$y$ 平面を回し $z$ を保つ、というように、行列の「1」が並ぶ軸が固定される軸です。

---

# 3. 拡大縮小（スケーリング）

各軸を独立に引き伸ばす/縮める変換です。対角行列で表されます。

$$
S = \begin{bmatrix} s_x & 0 \\ 0 & s_y \end{bmatrix}
\;\Longrightarrow\;
S \begin{bmatrix} x \\ y \end{bmatrix} = \begin{bmatrix} s_x\,x \\ s_y\,y \end{bmatrix}
$$

たとえば $s_x=2,\ s_y=0.5$ なら、点 $(2,1)$ は $(4, 0.5)$ になります。

---

# 4. せん断（シアー）

片方の軸を固定したまま、もう片方を傾けます。**長方形を平行四辺形に変える**変換です。

$$
\mathrm{Sh}_x = \begin{bmatrix} 1 & k \\ 0 & 1 \end{bmatrix} \;(x \text{ を } k\cdot y \text{ だけずらす}), \qquad
\mathrm{Sh}_y = \begin{bmatrix} 1 & 0 \\ k & 1 \end{bmatrix} \;(y \text{ を } k\cdot x \text{ だけずらす})
$$

$k=1$ の $x$ 方向せん断で、単位正方形がどう変わるか見てみましょう。
底辺（$y=0$）は動かず、上辺（$y=1$）が右へ1ずれます。

```{=latex}
\begin{center}
\begin{tikzpicture}[>=Stealth, scale=1.3]
  % 元の正方形
  \draw[gray!60] (-0.3,0) -- (1.4,0);
  \draw[gray!60] (0,-0.3) -- (0,1.4);
  \draw[blue, thick] (0,0) -- (1,0) -- (1,1) -- (0,1) -- cycle;
  \node[blue] at (0.5,-0.25) {元の正方形};
  % 矢印
  \draw[->, thick] (1.7,0.5) -- (2.5,0.5) node[midway, above]{$\mathrm{Sh}_x,\,k=1$};
  % せん断後の平行四辺形
  \begin{scope}[xshift=3cm]
    \draw[gray!60] (-0.3,0) -- (2.4,0);
    \draw[gray!60] (0,-0.3) -- (0,1.4);
    \draw[red, thick] (0,0) -- (1,0) -- (2,1) -- (1,1) -- cycle;
    \node[red] at (1,-0.25) {平行四辺形};
  \end{scope}
\end{tikzpicture}
\end{center}
```

---

# 5. 反射

軸や直線を鏡にして点を反転します。

$$
\text{$y$ 軸で反射:}\ \begin{bmatrix} -1 & 0 \\ 0 & 1 \end{bmatrix}, \qquad
\text{$x$ 軸で反射:}\ \begin{bmatrix} 1 & 0 \\ 0 & -1 \end{bmatrix}
$$

$y$ 軸で反射すると $(2, 1) \to (-2, 1)$ となります。

---

# 6. 合成 — 変換をつなげる

変換 $A$ の後に $B$ を施すことは、行列を掛け合わせることと同じです：
$\text{結果} = B\,A\,\vect{p}$。**順序が重要**で、「回転してから拡大」と「拡大してから回転」は違う結果になります。

点 $(1,0)$ に「$90^\circ$ 回転 → 拡大 $(2, 0.5)$」を施すと、

$$
S R = \begin{bmatrix} 2 & 0 \\ 0 & 0.5 \end{bmatrix}\begin{bmatrix} 0 & -1 \\ 1 & 0 \end{bmatrix}
= \begin{bmatrix} 0 & -2 \\ 0.5 & 0 \end{bmatrix}
\;\Longrightarrow\; (1,0) \to (0,\ 0.5)
$$

逆に「拡大 → $90^\circ$ 回転」だと、

$$
R S = \begin{bmatrix} 0 & -1 \\ 1 & 0 \end{bmatrix}\begin{bmatrix} 2 & 0 \\ 0 & 0.5 \end{bmatrix}
= \begin{bmatrix} 0 & -0.5 \\ 2 & 0 \end{bmatrix}
\;\Longrightarrow\; (1,0) \to (0,\ 2)
$$

結果が違います。**行列の掛け算は交換できない（非可換）**のです。

---

# 7. 固有値と固有ベクトル

ほとんどのベクトルは、行列を掛けると向きが変わります。
**固有ベクトル**は特別で、行列はそれを「伸び縮みさせるだけ」で、向きを変えません。
その伸縮率が**固有値**です。

$$
A\,\vect{v} = \lambda\,\vect{v}
\qquad (\vect{v}: \text{固有ベクトル},\ \lambda: \text{固有値})
$$

例として $A = \begin{bmatrix} 2 & 1 \\ 1 & 2 \end{bmatrix}$ を見ます。

$$
A\begin{bmatrix} 1 \\ 1 \end{bmatrix} = \begin{bmatrix} 3 \\ 3 \end{bmatrix} = 3\begin{bmatrix} 1 \\ 1 \end{bmatrix}, \qquad
A\begin{bmatrix} 1 \\ -1 \end{bmatrix} = \begin{bmatrix} 1 \\ -1 \end{bmatrix} = 1\begin{bmatrix} 1 \\ -1 \end{bmatrix}
$$

つまり方向 $[1,1]$ は3倍に伸び、方向 $[1,-1]$ はそのまま。他のどの方向も、この2つの混ぜ合わせです。

```{=latex}
\begin{center}
\begin{tikzpicture}[>=Stealth, scale=0.9]
  \draw[->, gray!60] (-2.2,0) -- (3.5,0) node[right]{$x$};
  \draw[->, gray!60] (0,-2.2) -- (0,3.5) node[above]{$y$};
  % 固有方向 [1,1]: 3倍に伸びる
  \draw[->, thick, blue] (0,0) -- (1,1) node[above right]{$\vect{v}=(1,1)$};
  \draw[->, thick, red]  (0,0) -- (3,3) node[above right]{$A\vect{v}=3(1,1)$};
  % 固有方向 [1,-1]: 不変
  \draw[->, thick, blue!50!black] (0,0) -- (1,-1) node[below right]{$(1,-1)$, $\lambda=1$ 不変};
\end{tikzpicture}
\end{center}
```

## 特性方程式

固有値は、次の**特性方程式**の解として求まります。

$$
\det(A - \lambda I) = 0
\;\Longrightarrow\;
\lambda^2 - (a+d)\,\lambda + (ad - bc) = 0
\qquad \left(A = \begin{bmatrix} a & b \\ c & d \end{bmatrix}\right)
$$

$(a+d)$ は**トレース（対角和）**、$(ad-bc)$ は**行列式**です。

## 固有分解

行列が $n$ 本の線形独立な固有ベクトルを持つなら、次のように分解できます。

$$
A = V D V^{-1}
$$

ここで $V$ は固有ベクトルを列に並べた行列、$D$ は固有値を並べた対角行列です。
これは「固有ベクトル座標に回す → 各軸で伸縮 → 元に戻す」という意味です。

---

# 8. なぜ固有値が重要か

- **PCA**：共分散行列の固有ベクトルが主成分。固有値はその成分が説明する分散量。
  固有値で並べ替えて上位 $k$ 個を残せば、それが次元削減です。
- **安定性**：RNN や力学系では、大きさが1より大きい固有値は出力を発散させ、
  1より小さい固有値は消失させます。これが**勾配消失・爆発問題**を一言で言い表したものです。
- **スペクトル法**：グラフニューラルネットは隣接行列の固有値を、
  スペクトラルクラスタリングはラプラシアンの固有値を使い、グラフの構造を暴き出します。

---

# 9. 行列式＝面積（体積）の拡大率

変換行列の行列式は、その変換が面積（2D）や体積（3D）を**どれだけ拡大するか**を表します。

| 行列式 | 意味 |
|---|---|
| $\det = 1$ | 面積保存（回転） |
| $\det = 2$ | 面積が2倍 |
| $\det = 0$ | 空間を低次元に潰す（特異・不可逆） |
| $\det = -1$ | 面積保存だが向きが反転（反射） |

| 変換 | 行列式 |
|---|---|
| 回転 | $1$（常に） |
| 拡大 $(s_x, s_y)$ | $s_x \cdot s_y$ |
| せん断 | $1$（面積保存） |
| 反射 | $-1$（向き反転） |

---

# Build It — 自分の手で作る

## 変換行列

```python
import math

def rotation_2d(theta):
    c, s = math.cos(theta), math.sin(theta)
    return [[c, -s], [s, c]]

def scaling_2d(sx, sy):
    return [[sx, 0], [0, sy]]

def shearing_2d(kx, ky):
    return [[1, kx], [ky, 1]]

def mat_vec_mul(matrix, vector):
    return [sum(matrix[i][j] * vector[j] for j in range(len(vector)))
            for i in range(len(matrix))]

print(mat_vec_mul(rotation_2d(math.pi / 4), [1.0, 0.0]))   # ≈ [0.71, 0.71]
print(mat_vec_mul(scaling_2d(2, 3), [1.0, 1.0]))           # [2.0, 3.0]
```

## 合成（順序が結果を変える）

```python
def mat_mul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(len(a[0]))) for j in range(len(b[0]))]
            for i in range(len(a))]

R = rotation_2d(math.pi / 2)
S = scaling_2d(2, 0.5)
print(mat_vec_mul(mat_mul(S, R), [1.0, 0.0]))   # 回転→拡大: ≈ [0, 0.5]
print(mat_vec_mul(mat_mul(R, S), [1.0, 0.0]))   # 拡大→回転: ≈ [0, 2]
```

## 固有値（2×2、特性方程式）

```python
def eigenvalues_2x2(matrix):
    a, b = matrix[0]
    c, d = matrix[1]
    trace, det = a + d, a * d - b * c
    disc = trace ** 2 - 4 * det
    if disc < 0:                                   # 複素固有値 → 回転成分
        real, imag = trace / 2, (-disc) ** 0.5 / 2
        return (complex(real, imag), complex(real, -imag))
    s = disc ** 0.5
    return ((trace + s) / 2, (trace - s) / 2)

print(eigenvalues_2x2([[2, 1], [1, 2]]))           # (3.0, 1.0)
```

固有値が複素数になるのは、その変換に「回転成分」が含まれているサインです。

---

# Use It — NumPy

```python
import numpy as np

theta = np.pi / 4
R = np.array([[np.cos(theta), -np.sin(theta)],
              [np.sin(theta),  np.cos(theta)]])
print(R @ np.array([1.0, 0.0]))                    # 回転

A = np.array([[2, 1], [1, 2]], dtype=float)
eigenvalues, eigenvectors = np.linalg.eig(A)        # 固有値・固有ベクトル
print(eigenvalues)                                  # [3. 1.]

# 固有分解 A = V D V^-1 の再構成
V, D = eigenvectors, np.diag(eigenvalues)
print(np.allclose(V @ D @ np.linalg.inv(V), A))     # True
```

`np.linalg.eig` が、自作の特性方程式ソルバーと同じ答えを返すことを確かめてください。

---

# AIとのつながり

ここで作った固有値・固有ベクトルのコードは、本番の機械学習システムで
**次元削減（PCA）・スペクトラルクラスタリング・安定性解析**を支えるのと同じアルゴリズムです。

| 概念 | どこで使われるか |
|---|---|
| 回転・直交行列 | データ拡張、白色化、姿勢推定 |
| 固有ベクトル | PCA の主成分、グラフ構造の抽出 |
| 固有値の大きさ | RNN の勾配消失・爆発、力学系の安定性 |
| 固有分解 | 行列の対角化、スペクトル法 |
| 行列式 | 可逆性の判定、正規化フロー（確率の体積変化） |

---

# 演習

1. 単位正方形（頂点 $[0,0],[1,0],[1,1],[0,1]$）に回転・拡大・せん断を適用し、
   変換後の頂点を表示せよ。回転が頂点間の距離を保つことを確かめよ。
2. 行列 $\begin{bmatrix}4&2\\1&3\end{bmatrix}$ の固有値を特性方程式から手で求め、
   自作関数および NumPy と照合せよ。
3. 3つの変換（$30^\circ$ 回転、拡大 $[1.5, 0.8]$、せん断 $k_x=0.3$）を合成し、
   円周上の8点に適用せよ。合成行列の行列式が、各変換の行列式の積に等しいことを確かめよ。

---

# 用語集

| 用語 | よく言われる説明 | 本当の意味 |
|---|---|---|
| 回転行列 | 「回す」 | 距離と角度を保ち、点を円弧に沿わせる直交行列。行列式は常に1 |
| 拡大縮小行列 | 「大きくする」 | 各軸を独立に伸縮する対角行列。行列式は伸縮率の積 |
| せん断行列 | 「傾ける」 | 片方の座標をもう片方に比例してずらす。長方形を平行四辺形に。行列式は1 |
| 反射 | 「鏡映」 | 軸/面で空間を反転。行列式は $-1$ |
| 合成 | 「2つやる」 | 変換行列を掛けて連結。順序が重要（$BA$ は $A$ を先に適用） |
| 固有ベクトル | 「特別な方向」 | 行列が伸縮するだけで向きを変えない方向。変換の指紋 |
| 固有値 | 「どれだけ伸びるか」 | 固有ベクトルの伸縮率。負（反転）や複素（回転）もありうる |
| 固有分解 | 「行列を分解」 | $A=VDV^{-1}$。基本的な伸縮方向と大きさに分ける |
| 行列式 | 「行列から出る1つの数」 | 面積/体積の拡大率。0なら不可逆 |
| 特性方程式 | 「固有値の出どころ」 | $\det(A-\lambda I)=0$。根が固有値となる多項式 |

---

# さらに学ぶ

- [3Blue1Brown: Linear Transformations](https://www.3blue1brown.com/lessons/linear-transformations) — 行列が空間を作り変える視覚的直感
- [3Blue1Brown: Eigenvectors and Eigenvalues](https://www.3blue1brown.com/lessons/eigenvalues) — 固有ベクトルの幾何学的意味の最良の解説
- [MIT 18.06 Lecture 21](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/) — Gilbert Strang による古典的講義
