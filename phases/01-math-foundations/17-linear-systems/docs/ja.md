---
title: "線形システム"
subtitle: "Ax = b を解くのは数学最古の問題。それが今もあなたのニューラルネットを動かしている"
author: "AI Engineering from Scratch — Phase 1 / Lesson 17"
lang: ja
---

# はじめに — Ax = b はどこにでもある

線形回帰を学習するたびに線形システムを解いています。最小二乗フィットも、層の $y = Wx + b$ も、
正則化も、ガウス過程のカーネル行列の分解も、マハラノビス距離の共分散行列の反転も——すべて線形システムです。

$Ax = b$ はどこにでも現れます。$A$ は既知の係数行列、$b$ は既知の出力ベクトル、$x$ は求めたい未知ベクトル。
線形回帰では $A$ がデータ行列、$b$ がターゲット、$x$ が重みベクトル。
モデル全体が「$Ax$ が $b$ にできるだけ近くなる $x$ を見つける」に帰着します。

ゴールは次の4つです。

- 部分ピボット付きガウス消去と後退代入で $Ax = b$ を解く
- LU・QR・Cholesky 分解で行列を分解し、それぞれいつ使うか説明する
- 最小二乗の正規方程式を導き、線形回帰・リッジ回帰に結びつける
- 条件数で悪条件のシステムを診断し、正則化で安定化する

---

# 1. Ax = b の幾何 — 行ピクチャと列ピクチャ

**行ピクチャ**：$A$ の各行が1つの方程式（超平面）。解は全超平面の交点。
たとえば $2x + y = 5$ と $x - y = 1$ は $(2, 1)$ で交わります。

```{=latex}
\begin{center}
\begin{tikzpicture}[>=Stealth, scale=0.85]
  \draw[->, gray!60] (-1.3,0) -- (4.3,0) node[right, font=\scriptsize]{$x$};
  \draw[->, gray!60] (0,-2.3) -- (0,5.3) node[above, font=\scriptsize]{$y$};
  % 2x+y=5  -> y = 5-2x
  \draw[thick, blue, domain=-0.3:3.5] plot (\x, {5 - 2*\x});
  \node[blue, font=\scriptsize] at (-0.2,5.0) {$2x+y=5$};
  % x-y=1  -> y = x-1
  \draw[thick, red, domain=-0.8:4.2] plot (\x, {\x - 1});
  \node[red, font=\scriptsize] at (3.9,2.5) {$x-y=1$};
  % 交点
  \filldraw[black] (2,1) circle (2pt) node[above right, font=\scriptsize]{解 $(2,1)$};
\end{tikzpicture}
\end{center}
```

**列ピクチャ**：$A$ の各列はベクトル。問い：「$A$ の列の**どの線形結合**が $b$ を作るか？」
$b$ が $A$ の列空間にあれば解が存在。なければ列空間内で最も近い点を探す——それが最小二乗解です。

解は3通り：**一意**（$A$ 可逆）、**なし**（矛盾）、**無限**（$A$ に零空間）。
ML の多くは「厳密解なし」（方程式＝データ点が未知数＝パラメータより多い）。だから最小二乗が出ます。

---

# 2. ガウス消去と部分ピボット

ガウス消去は $Ax = b$ を上三角システム $Ux = c$ に変換し、**後退代入**で解きます。

```
各列 k について:
  a. 列 k の k 行以下で絶対値最大の要素を見つける（部分ピボット）
  b. その行を k 行と入れ替える
  c. k 行より下の各行 i: 乗数 m = A[i][k]/A[k][k]、行i から m×行k を引く
```

コストは $O(n^3)$。**部分ピボット**が重要な理由：ピボットが0だとゼロ除算、小さいと丸め誤差を増幅します。
常に最大のピボットを選んで誤差増幅を最小化します。

$$
\begin{bmatrix} 0.001 & 1 \\ 1 & 1 \end{bmatrix}
\;\xrightarrow{\text{行入替}}\;
\begin{bmatrix} 1 & 1 \\ 0.001 & 1 \end{bmatrix}
\quad (\text{乗数が小さくなり安定})
$$

---

# 3. 行列分解 — LU・QR・Cholesky

## LU 分解

$A = LU$（$L$ 下三角、$U$ 上三角）。なぜ分解するか——一度 $L, U$ を得れば、新しい $b$ ごとの求解が $O(n^2)$ です。

$$
Ax = b \;\Rightarrow\; LUx = b: \quad
Ly = b\ (\text{前進代入}), \quad Ux = y\ (\text{後退代入})
$$

$O(n^3)$ は分解時に一度払うだけ。同じ $A$ で1000個の $b$ を解くなら、$1000/3$ 倍の節約。
部分ピボット付きでは $PA = LU$（$P$ は行入替の置換行列）。

## QR 分解

$A = QR$（$Q$ は直交 $Q^\top Q = I$、$R$ は上三角）。最小二乗で LU より数値的に安定です。

$$
QRx = b \;\Rightarrow\; Rx = Q^\top b \quad (\text{反転不要、後退代入のみ})
$$

グラム・シュミット法で $Q$ を1列ずつ構成します（Lesson 01 とつながる）。

## Cholesky 分解

$A$ が**対称正定値**なら $A = LL^\top$。LU の2倍速く、記憶は半分。対称正定値行列は頻出します：
共分散行列、ガウス過程のカーネル行列、凸関数の最小でのヘッシアン、そして $A^\top A$ は常に対称半正定値。

$$
A = LL^\top, \qquad L_{ii} = \sqrt{A_{ii} - \textstyle\sum_{k<i} L_{ik}^2}
$$

---

# 4. 最小二乗と正規方程式

$A$ が $m \times n$ で $m > n$（方程式が未知数より多い＝**優決定**）なら厳密解なし。二乗誤差を最小化します。

$$
\min_x \lVert Ax - b\rVert^2
$$

最小化点は**正規方程式**を満たします。

$$
A^\top A\, x = A^\top b
$$

導出：$\lVert Ax-b\rVert^2 = x^\top A^\top A x - 2x^\top A^\top b + b^\top b$ の勾配を0に置くと $2A^\top A x - 2A^\top b = 0$。

## 正規方程式 = 線形回帰

データ行列 $X$、ターゲット $y$、重み $w$ について、これがそのまま線形回帰の閉じた解です。

$$
X^\top X\, w = X^\top y \;\Rightarrow\; w = (X^\top X)^{-1} X^\top y
$$

正則化項 $\lambda I$ を足すと**リッジ回帰**になります。$X^\top X + \lambda I$ は $\lambda>0$ で常に対称正定値——Cholesky で解けます。

$$
(X^\top X + \lambda I)\, w = X^\top y
$$

正則化は条件数を改善し（後述）、重みを0へ縮めて過学習を防ぎます。

---

# 5. 擬似逆行列と条件数

## 擬似逆行列（ムーア–ペンローズ）

$A^+ = V\Sigma^+ U^\top$（SVD 経由、Lesson 11）。最小ノルムの最小二乗解を与えます。
一意解があればそれを、なければ最小二乗解を、無限にあれば $\lVert x\rVert$ 最小のものを返します。

## 条件数

解が入力の小変化にどれだけ敏感かを測ります。

$$
\kappa(A) = \frac{\sigma_{\max}}{\sigma_{\min}}
$$

目安：$\kappa < 100$ 安全、$\kappa \sim 10^k$ で約 $k$ 桁の精度を失う、$\kappa \sim 10^{16}$（float64）で解は無意味（実質特異）。
ML では特徴がほぼ共線のとき悪条件に。正則化は条件数を $\frac{\sigma_{\max}}{\sigma_{\min}}$ から $\frac{\sigma_{\max}+\lambda}{\sigma_{\min}+\lambda}$ に改善します。

## 共役勾配（反復法）

数百万の未知数を持つ大規模疎システムでは、直接法（LU/Cholesky）は高価すぎます。
**共役勾配（CG）**は対称正定値系を反復で解き、最大 $n$ 回で厳密解に達します（固有値が固まっていれば速い）。
大規模最適化（Newton-CG）、PDE 離散化、巨大カーネル行列で使われます。収束は条件数に依存——だから正則化が効きます。

---

# 6. どの手法をいつ使うか

| 手法 | 要件 | コスト | 用途 |
|---|---|---|---|
| ガウス消去 | 正方・非特異 | $O(n^3)$ | 正方系の単発求解 |
| LU 分解 | 正方・非特異 | $O(n^3)$＋$O(n^2)$/解 | 同じ $A$ で複数求解 |
| QR 分解 | 任意（$m\ge n$） | $O(mn^2)$ | 最小二乗、数値的に安定 |
| Cholesky | 対称正定値 | $O(n^3/3)$ | 共分散・カーネル・リッジ |
| 正規方程式 | 優決定 | $O(mn^2+n^3)$ | 線形回帰（小 $n$） |
| SVD / 擬似逆 | 任意 | $O(mn^2)$ | ランク落ち、最小ノルム解 |
| 共役勾配 | 対称正定値・疎 | $O(n\cdot k\cdot \text{nnz})$ | 大規模疎系 |

---

# Build It — 自分の手で作る

## ガウス消去（部分ピボット）

```python
import numpy as np

def gaussian_elimination(A, b):
    n = len(b)
    Ab = np.hstack([A.astype(float), b.reshape(-1, 1).astype(float)])
    for k in range(n):
        p = k + np.argmax(np.abs(Ab[k:, k]))      # 部分ピボット
        Ab[[k, p]] = Ab[[p, k]]
        for i in range(k + 1, n):
            m = Ab[i, k] / Ab[k, k]
            Ab[i, k:] -= m * Ab[k, k:]            # 消去
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):                # 後退代入
        x[i] = (Ab[i, -1] - Ab[i, i+1:n] @ x[i+1:n]) / Ab[i, i]
    return x
```

## Cholesky 分解とリッジ回帰

```python
def cholesky(A):
    n = A.shape[0]
    L = np.zeros_like(A, dtype=float)
    for i in range(n):
        for j in range(i + 1):
            s = A[i, j] - L[i, :j] @ L[j, :j]
            L[i, j] = np.sqrt(s) if i == j else s / L[j, j]
    return L

def ridge_regression(X, y, lam):
    n = X.shape[1]
    A = X.T @ X + lam * np.eye(n)                 # 対称正定値（λ>0）
    return np.linalg.solve(A, X.T @ y)            # Cholesky でも可

def condition_number(A):
    S = np.linalg.svd(A, compute_uv=False)
    return S[0] / S[-1]                            # σ_max / σ_min
```

## 線形回帰の検証

```python
np.random.seed(42)
X = np.column_stack([np.ones(100), np.random.randn(100, 3)])
w_true = np.array([1.0, 2.0, -1.0, 0.5])
y = X @ w_true + np.random.randn(100) * 0.1

w_ours = gaussian_elimination(X.T @ X, X.T @ y)   # 正規方程式
w_np = np.linalg.lstsq(X, y, rcond=None)[0]
print(np.max(np.abs(w_ours - w_np)))              # ≈ 0（一致）
```

---

# AIとのつながり

| 概念 | どこで使われるか |
|---|---|
| 正規方程式 | 線形回帰の閉じた解 |
| Cholesky | リッジ回帰、ガウス過程、共分散の反転 |
| QR 分解 | 安定な最小二乗、直交初期化 |
| 擬似逆 / SVD | ランク落ち系、最小ノルム解 |
| 条件数 | 特徴の共線性診断、正則化の必要性 |
| 共役勾配 | 大規模疎系、Newton-CG、カーネル法 |

---

# 演習

1. `[[1,2,3],[4,5,6],[7,8,10]] x = [6,15,27]` をガウス消去・LU・`np.linalg.solve` で解き、一致を確かめよ。
2. $50\times5$ のランダム $X$ で $w$ を正規方程式・QR・SVD・lstsq で解き、$X^\top X$ の条件数がどの手法を信頼すべきか教えることを示せ。
3. 2列をほぼ同一にしてほぼ特異な行列を作り、条件数を計算。正則化あり/なしで解を比較せよ。
4. $100\times100$ の対称正定値行列に共役勾配を実装し、許容誤差 $10^{-8}$ までの反復回数を数えよ。
5. Cholesky・LU・`np.linalg.solve` を size 10/50/200/500 で計時し、Cholesky が約2倍速いことを確かめよ。

---

# 用語集

| 用語 | 意味 |
|---|---|
| 線形システム | $Ax=b$。変換 $A$ で出力 $b$ を生む入力 $x$ を求める |
| ガウス消去 | 行操作で対角下を消し上三角化、後退代入で解く。$O(n^3)$ |
| 部分ピボット | 消去前に列の最大要素をピボット位置へ。小さな数での除算を防ぐ |
| LU 分解 | $A=LU$。$O(n^3)$ を複数求解で償却 |
| QR 分解 | $A=QR$（$Q$ 直交）。最小二乗で LU より安定 |
| Cholesky 分解 | 対称正定値の $A=LL^\top$。LU の半分のコスト |
| 最小二乗 | 優決定系で $\lVert Ax-b\rVert^2$ を最小化 |
| 正規方程式 | $A^\top A x = A^\top b$。線形回帰の閉じた解 |
| 擬似逆行列 | $A^+=V\Sigma^+U^\top$。最小ノルム最小二乗解 |
| 条件数 | $\sigma_{\max}/\sigma_{\min}$。入力擾乱への感度。約 $\log_{10}\kappa$ 桁失う |
| リッジ回帰 | $(X^\top X+\lambda I)w=X^\top y$。条件改善・過学習防止 |
| 共役勾配 | 対称正定値の反復解法。大規模疎系向け |

---

# さらに学ぶ

- [MIT 18.06: Linear Algebra (Gilbert Strang)](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/) — 線形システムと行列分解の定番講義
- [Numerical Linear Algebra (Trefethen & Bau)](https://people.maths.ox.ac.uk/trefethen/text.html) — 数値安定性・条件数の標準リファレンス
- [Matrix Computations (Golub & Van Loan)](https://www.cs.cornell.edu/cv/GolubVanLoan4/golubandvanloan.htm) — 行列アルゴリズムの百科事典
- [3Blue1Brown: Inverse Matrices](https://www.3blue1brown.com/lessons/inverse-matrices) — $Ax=b$ の幾何学的直感
