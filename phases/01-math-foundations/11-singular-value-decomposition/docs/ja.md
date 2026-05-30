---
title: "特異値分解（SVD）"
subtitle: "SVD は線形代数のスイスアーミーナイフ。どんな行列にも必ず一つある"
author: "AI Engineering from Scratch — Phase 1 / Lesson 11"
lang: ja
---

# はじめに — どんな行列でも分解できる

$1000 \times 2000$ の行列があるとします。ユーザー×映画の評価かもしれません。文書×単語の頻度表かもしれません。
画像のピクセル値かもしれません。これを圧縮したい、ノイズを除きたい、隠れた構造を見つけたい、
最小二乗を解きたい——。

固有値分解は正方行列にしか使えず、しかも線形独立な固有ベクトルが完全に揃っている必要があります。
**SVD はどんな行列にも使えます。** 任意の形、任意のランク、条件なし。
行列を3つの因子に分解し、その行列が空間に何をするかという幾何を明らかにします。
線形代数で最も一般的かつ最も有用な分解です。

ゴールは次の4つです。

- べき乗法で SVD を実装し、$U$・$\Sigma$・$V^\top$ の幾何学的意味を説明する
- 打ち切り SVD を画像圧縮に適用し、圧縮率と再構成誤差を測る
- SVD でムーア–ペンローズ擬似逆行列を計算し、優決定の最小二乗を解く
- SVD を PCA・推薦システム（潜在因子）・NLP の潜在意味解析につなげる

---

# 1. SVD の幾何 — 回転・スケール・回転

どんな形の行列も、3つの操作を順に行います：**回転 → スケール → 回転**。SVD はこれを明示します。

$$
A = U \Sigma V^\top
\qquad
\underset{(\text{任意})}{A_{m\times n}} =
\underset{(\text{回転})}{U_{m\times m}}\,
\underset{(\text{スケール})}{\Sigma_{m\times n}}\,
\underset{(\text{回転})}{V^\top_{n\times n}}
$$

直感はこうです。「この行列は、入力の**球**をまず $V^\top$ で回し、次に $\Sigma$ で引き伸ばして**楕円体**にし、
最後に $U$ で回す」。**特異値は、その楕円体の各軸の長さ**です。

2次元で見ると、単位円の直交基底 $v_1, v_2$ が、$A$ によって $\sigma_1 u_1,\ \sigma_2 u_2$ という
楕円の半軸へ写されます。

```{=latex}
\begin{center}
\begin{tikzpicture}[>=Stealth, scale=0.85]
  % 左: 単位円と直交基底
  \begin{scope}
    \draw[gray!40] (0,0) circle (1);
    \draw[->, thick, blue]  (0,0) -- (1,0) node[right]{$v_1$};
    \draw[->, thick, red]   (0,0) -- (0,1) node[above]{$v_2$};
    \node[font=\small] at (0,-1.5) {単位円（入力空間）};
  \end{scope}
  % 矢印
  \draw[->, very thick] (1.8,0) -- (3.2,0) node[midway, above]{$A = U\Sigma V^\top$};
  % 右: 楕円と特異値軸
  \begin{scope}[xshift=5cm]
    \draw[gray!40, rotate=25] (0,0) ellipse (1.8 and 0.7);
    \draw[->, thick, blue]  (0,0) -- (25:1.8) node[right]{$\sigma_1 u_1$};
    \draw[->, thick, red]   (0,0) -- (115:0.7) node[above left]{$\sigma_2 u_2$};
    \node[font=\small] at (0,-1.5) {楕円（出力空間）};
  \end{scope}
\end{tikzpicture}
\end{center}
```

基本関係：$A v_i = \sigma_i u_i$。行列 $A$ は第 $i$ 右特異ベクトル $v_i$ を $\sigma_i$ 倍して、第 $i$ 左特異ベクトル $u_i$ に写します。

---

# 2. 完全な分解

形 $m \times n$ の行列 $A$ について、

$$
A = U \Sigma V^\top, \qquad
\sigma_1 \ge \sigma_2 \ge \cdots \ge \sigma_r > 0 \quad (r = \text{rank}(A))
$$

- $U$ は $m \times m$ で直交（$U^\top U = I$）。列は**左特異ベクトル**（出力空間の正規直交基底）
- $\Sigma$ は $m \times n$ で対角。対角成分が**特異値**（スケール因子、非負・降順）
- $V$ は $n \times n$ で直交（$V^\top V = I$）。列は**右特異ベクトル**（入力空間の正規直交基底）

特異値0は、その方向を完全に潰すことを意味します。

---

# 3. 外積形式と低ランク近似

SVD は**ランク1行列の和**として書けます。

$$
A = \sigma_1 u_1 v_1^\top + \sigma_2 u_2 v_2^\top + \cdots + \sigma_r u_r v_r^\top
$$

各項がひとつの「構造の層」です。第1項が最も重要なパターン、第2項が次に重要なパターン……。
この和を打ち切れば、そのランクで**可能な限り最良の近似**が得られます（Eckart–Young の定理）。

$$
A_k = U_k \Sigma_k V_k^\top, \qquad
\text{誤差（Frobenius）} = \sqrt{\sigma_{k+1}^2 + \cdots + \sigma_r^2}
$$

これは「良い」近似ではなく、**ランク $k$ の中で証明可能に最良**の近似です。
特異値が速く減衰すれば、小さな $k$ で行列のほとんどを捉えられます。

| 特異値 | 相対的な大きさ | ランク3近似に残す？ |
|---|---|---|
| $\sigma_1, \sigma_2, \sigma_3$ | 大 | 残す |
| $\sigma_4, \dots, \sigma_8$ | 小 | 捨てる（誤差になる） |

---

# 4. 固有値分解との関係

SVD と固有値分解は深くつながっています。$A$ の特異値・特異ベクトルは、$A^\top A$ と $AA^\top$ の固有値・固有ベクトルから直接出ます。

$$
A^\top A = V \Sigma^\top \Sigma V^\top = V D V^\top \quad (D = \text{対角}(\sigma_i^2))
$$

- 右特異ベクトル $V$ は $A^\top A$ の固有ベクトル、特異値の二乗 $\sigma_i^2$ はその固有値
- 左特異ベクトル $U$ は $AA^\top$ の固有ベクトル

ここから3つ分かります。(1) 特異値は常に実数・非負（半正定値行列の固有値の平方根）。
(2) $A^\top A$ 経由で計算すると条件数が二乗され精度を失う——専用 SVD アルゴリズムはこれを避ける。
(3) $A$ が対称半正定値なら、SVD と固有値分解は同じもの。

---

# 5. 応用 — 画像圧縮・推薦・LSA・ノイズ除去

## 画像圧縮

グレースケール画像はピクセル値の行列です。$800 \times 600 = 480{,}000$ 値を、ランク $k$ の SVD で近似すると、

$$
k \times (800 + 600 + 1) \text{ 値} \quad (k=50 \text{ なら元の約 14.6\%})
$$

自然画像は特異値が急速に減衰するので、ランク50あたりで元とほぼ見分けがつかない画質を、85%少ない容量で実現できます。

## 推薦システム（潜在因子）

ユーザー×映画の評価行列（ほとんど欠損）は**低ランク**です。
ユーザーの好みは少数の潜在因子（アクション対ドラマ、新作対旧作…）で説明できるからです。
SVD は $U$（ユーザー像）・$\Sigma$（各因子の重要度）・$V^\top$（映画像）に分解し、低ランク近似が欠損を埋めます。

## 潜在意味解析（LSA）

単語×文書行列に SVD を適用すると、各文書・各単語が低次元の「概念空間」の点になります。
「cat」と「dog」（陸のペット）、「fish」と「ocean」（水の概念）がそれぞれ近くに集まります。
Word2Vec や GloVe はこの発想の子孫です。

## ノイズ除去

きれいな信号は上位の特異値に集中し、ノイズは全特異値に薄く広がります。
特異値に明確なギャップがあれば、その上（信号）を残し下（ノイズ）を捨てて再構成すると、ノイズ除去できます。

---

# 6. 擬似逆行列と数値安定性

ムーア–ペンローズ擬似逆行列 $A^+$ は、非正方・特異な行列にも逆行列の概念を一般化します。SVD で簡単に計算できます。

$$
A^+ = V \Sigma^+ U^\top
$$

$\Sigma^+$ は、$\Sigma$ を転置し、非ゼロの対角成分 $\sigma_i$ を $1/\sigma_i$ に置き換えたもの（ゼロはゼロのまま）。
優決定系 $Ax = b$（方程式が未知数より多い）に厳密解がなくても、$x = A^+ b$ が**最小二乗解**（$\lVert Ax - b\rVert$ 最小）を与えます。

正規方程式 $(A^\top A)^{-1}A^\top b$ と同じ結果ですが、$A^\top A$ を作らないぶん数値的に安定です。
$A$ の条件数が $10^6$ なら、$A^\top A$ の条件数は $10^{12}$——6桁の精度を失います。
だから常に `np.linalg.svd(A)` を `np.linalg.eig(A.T @ A)` より優先します。

---

# 7. PCA との関係

**PCA は中心化データへの SVD そのもの**です。比喩ではなく、文字どおり同じ計算です。

中心化したデータ行列 $X$ について、共分散行列 $C = \frac{1}{n-1}X^\top X$。
$X = U\Sigma V^\top$ なら $X^\top X = V\Sigma^2 V^\top$ なので、

$$
C = \frac{1}{n-1} V \Sigma^2 V^\top
$$

主成分はまさに右特異ベクトル $V$、各成分の説明分散は $\sigma_i^2/(n-1)$。
sklearn の PCA は固有値分解でなく SVD で実装されています（速く安定）。
Lesson 10 で学んだ次元削減は、すべて裏で SVD なのです。

---

# Build It — べき乗法で SVD

最大の特異値とそのベクトルを求めるには、$A^\top A$ にべき乗法を使い、その後行列を「デフレート」して次を繰り返します。

```python
import numpy as np

def power_iteration(M, num_iters=200):
    v = np.random.randn(M.shape[1])
    v = v / np.linalg.norm(v)
    for _ in range(num_iters):
        Mv = M @ v
        v = Mv / np.linalg.norm(Mv)
    return v @ M @ v, v                       # 最大固有値とその固有ベクトル

def svd_from_scratch(A, k=None):
    m, n = A.shape
    k = k or min(m, n)
    sigmas, us, vs = [], [], []
    R = A.copy().astype(float)
    for _ in range(k):
        eigenvalue, v = power_iteration(R.T @ R)   # A^T A の最大固有ベクトル
        if eigenvalue < 1e-10:
            break
        sigma = np.sqrt(eigenvalue)
        u = R @ v / sigma                          # A v = sigma u
        sigmas.append(sigma); us.append(u); vs.append(v)
        R = R - sigma * np.outer(u, v)             # デフレート
    return np.column_stack(us), np.array(sigmas), np.column_stack(vs)

A = np.random.randn(5, 4)
U, S, V = svd_from_scratch(A)
print(np.round(S, 4))                              # NumPy の svd と一致
```

## 画像圧縮と擬似逆行列

```python
def compress_svd(M, k):
    U, S, Vt = np.linalg.svd(M, full_matrices=False)
    return U[:, :k] @ np.diag(S[:k]) @ Vt[:k, :]   # ランク k 近似

# 擬似逆行列で最小二乗を解く
A = np.array([[1, 1], [2, 1], [3, 1]], dtype=float)   # 3式・2未知数（優決定）
b = np.array([3, 5, 6], dtype=float)
U, S, Vt = np.linalg.svd(A, full_matrices=False)
x = Vt.T @ np.diag(1.0 / S) @ U.T @ b              # x = A^+ b
print(x, np.linalg.lstsq(A, b, rcond=None)[0])     # 同じ最小二乗解
```

---

# AIとのつながり

| 概念 | どこで使われるか |
|---|---|
| 打ち切り SVD | 画像・行列の圧縮、低ランク近似（LoRA の発想） |
| 特異値の減衰 | ランクの実態、圧縮可能性の判定 |
| 擬似逆行列 | 最小二乗、線形回帰の安定な求解 |
| 潜在因子 | 推薦システム、LSA、埋め込み |
| PCA = SVD | 次元削減（Lesson 10）の実装そのもの |
| 条件数 | 数値安定性、悪条件の検出 |

---

# 演習

1. べき乗法を使わず、$A^\top A$ の固有値分解から $V$ と特異値を求め、$U = AV\Sigma^{-1}$ で SVD を構成し、精度を比較せよ。
2. 実際のグレースケール画像をランク 1, 5, 10, 25, 50, 100 で圧縮し、各ランクの圧縮率と相対誤差を求めよ。視覚的に許容できるランクは？
3. $10\times 8$ のユーザー×映画評価行列（一部既知）を作り、欠損を行平均で埋め、ランク3近似で欠損を予測せよ。
4. クリーンな低ランク行列（ランク3, $50\times40$）にガウスノイズを加え、$k$ を1〜40で振って最適な打ち切りランクを探せ。

---

# 用語集

| 用語 | よく言われる説明 | 本当の意味 |
|---|---|---|
| SVD | 「どんな行列も分解」 | $A=U\Sigma V^\top$。$U,V$ は直交、$\Sigma$ は非負対角。任意の形に使える |
| 特異値 | 「成分の重要度」 | $\Sigma$ の対角成分。各主方向への引き伸ばし量。非負・降順 |
| 左特異ベクトル | 「出力方向」 | $U$ の列。出力空間の正規直交基底 |
| 右特異ベクトル | 「入力方向」 | $V$ の列。入力空間の正規直交基底 |
| 打ち切り SVD | 「低ランク近似」 | 上位 $k$ 個だけ残す。ランク $k$ で最良の近似（Eckart–Young） |
| 擬似逆行列 | 「一般化逆行列」 | $V\Sigma^+U^\top$。最小二乗を解く |
| 条件数 | 「誤差への敏感さ」 | $\sigma_{\max}/\sigma_{\min}$。大きいほど不安定 |
| 潜在因子 | 「隠れ変数」 | SVD が見つける低ランク空間の次元 |
| Eckart–Young 定理 | 「SVD が最良の圧縮」 | 任意のランク $k$ で打ち切り SVD が近似誤差を最小化 |
| べき乗法 | 「最大固有ベクトルを探す」 | ランダムベクトルに行列を繰り返し掛けて正規化。SVD の構成要素 |

---

# さらに学ぶ

- [3Blue1Brown: But what is the SVD?](https://www.youtube.com/watch?v=vSczTbgc8Rc) — SVD の幾何学的直感
- [We Recommend a Singular Value Decomposition (AMS)](https://www.ams.org/publicoutreach/feature-column/fcarc-svd) — 平易な概観
- [Netflix Prize and Matrix Factorization](https://sifter.org/~simon/journal/20061211.html) — 推薦への SVD（Simon Funk）
- [Numerical Linear Algebra (Trefethen & Bau)](https://people.maths.ox.ac.uk/trefethen/text.html) — SVD アルゴリズムの定番
