---
title: "凸最適化"
subtitle: "凸問題には谷が1つ。ニューラルネットには数百万。その違いを知ることが重要だ"
author: "AI Engineering from Scratch — Phase 1 / Lesson 18"
lang: ja
---

# はじめに — 谷が1つか、数百万か

Lesson 08 で勾配降下・モメンタム・Adam を学びました。これらはどんな曲面でも坂を下りますが、**保証はありません**。
非凸の地形では、悪い局所最小に落ちたり、鞍点で止まったり、永遠に振動したりします。
それでも使ったのは、ニューラルネットが非凸で、他に選択肢がないからです。

しかし ML の多くの問題は**凸**です——線形回帰、ロジスティック回帰、SVM、LASSO、リッジ回帰。
これらには**数学的保証**を伴う最適化が存在します。凸問題は谷がちょうど1つ。
坂を下るどんなアルゴリズムも大域最小に到達します。再起動も、学習率スケジュールも、祈りも不要。

ゴールは次の4つです。

- 定義・2階微分・ヘッシアン基準で関数が凸かを判定する
- ニュートン法を実装し、その2次収束を勾配降下と比較する
- ラグランジュ乗数で制約付き最適化を解き、KKT 条件を解釈する
- ニューラルネットの損失地形が非凸でも SGD が良い解を見つける理由を説明する

---

# 1. 凸集合と凸関数

**凸集合**：集合内の任意の2点を結ぶ線分が、すべて集合内に収まる。
（球・半空間・凸集合の交わりは凸。ドーナツ・穴のある集合は非凸。）

$$
\forall x, y \in S,\ \forall t \in [0,1]: \quad tx + (1-t)y \in S
$$

**凸関数**：定義域が凸集合で、グラフ上の任意の2点を結ぶ線分がグラフの**上か上**にある。

$$
f(tx + (1-t)y) \le t\,f(x) + (1-t)\,f(y)
$$

```{=latex}
\begin{center}
\begin{tikzpicture}[>=Stealth, scale=0.95]
  \draw[->, gray!60] (-2.8,0) -- (3.2,0) node[right, font=\scriptsize]{$x$};
  \draw[->, gray!60] (0,-0.3) -- (0,3.4) node[above, font=\scriptsize]{$f(x)$};
  % 凸関数 f=0.4x^2
  \draw[thick, blue, domain=-2.5:2.7, samples=60] plot (\x, {0.4*\x*\x});
  \node[blue, font=\scriptsize] at (2.4,2.7) {$f$};
  % 2点 A=(-2,1.6), B=(2.5,2.5) と弦
  \filldraw[red] (-2,1.6) circle (1.6pt) node[above left, font=\scriptsize]{$x$};
  \filldraw[red] (2.5,2.5) circle (1.6pt) node[above right, font=\scriptsize]{$y$};
  \draw[thick, red, dashed] (-2,1.6) -- (2.5,2.5);
  \node[red, font=\scriptsize] at (0.9,2.4) {弦は曲線の上};
\end{tikzpicture}
\end{center}
```

代表的な凸関数：$x^2$、$|x|$、$e^x$、$\mathrm{ReLU}(x)=\max(0,x)$、$-\log x$（$x>0$）、線形関数。

---

# 2. 凸性のテスト

3つの実用的なテスト（簡単な順）：

- **2階微分（1D）**：$f''(x) \ge 0$ がすべての $x$ で成り立てば凸。例：$x^2$（$f''{=}2$）凸、$x^3$（$f''{=}6x$）非凸、$e^x$ 凸。
- **ヘッシアン（多変数）**：ヘッシアン $H(x)$ がすべての点で**半正定値**なら凸。
- **定義**：$f(tx+(1-t)y) \le tf(x)+(1-t)f(y)$ を直接確認。

## なぜ凸性が重要か

凸最適化の中心定理：**凸関数では、すべての局所最小が大域最小である。**
勾配降下は罠にはまれません。どの下り坂も同じ答えに至ります。
再起動も、凝った学習率スケジュールも不要で、収束証明が可能、解は一意（平坦領域を除く）。

## ML での凸 / 非凸

| 問題 | 凸？ | 理由 |
|---|---|---|
| 線形回帰（MSE） | ○ | 重みについて二次 |
| ロジスティック回帰 | ○ | 対数損失が凸 |
| SVM（ヒンジ損失） | ○ | 線形関数の最大 |
| LASSO / リッジ | ○ | 凸関数の和 |
| ニューラルネット | × | 非線形活性が非凸地形を作る |
| k-means | × | 離散の割当ステップ |

**線形モデル＋凸損失は凸。** 非線形活性の隠れ層を加えた瞬間、凸性は壊れます。

---

# 3. ヘッシアンとニュートン法

**ヘッシアン** $H$ は2階偏微分の $n\times n$ 行列で、曲率を表します。

$$
H_{ij} = \frac{\partial^2 f}{\partial x_i \partial x_j}
$$

固有値が全て正なら凸（上に湾曲）、全て負なら凹（局所最大）、混在なら鞍点。

**ニュートン法**は1階情報（勾配）でなく2階情報（ヘッシアン）を使い、現在点で2次近似してその最小へ直接跳びます。

$$
\text{ニュートン法: } x \leftarrow x - H^{-1}\nabla f
\qquad
\text{勾配降下: } x \leftarrow x - \eta\,\nabla f
$$

スカラー学習率を逆ヘッシアンに置き換え、局所曲率に応じてステップを自動調整します。

- **利点**：最小近傍で2次収束（誤差が毎ステップ二乗）、学習率不要、スケール不変
- **欠点**：ヘッシアンが $O(n^2)$ 記憶・$O(n^3)$ 反転。100万重みなら $10^{12}$ 要素・$10^{18}$ 演算——深層学習では非現実的

---

# 4. 制約付き最適化 — ラグランジュ乗数と KKT

**ラグランジュ乗数**は制約付き問題を制約なしに変換します。
$f(x)$ を $g(x) = 0$ の下で最小化するには、乗数 $\lambda$ を導入して

$$
L(x, \lambda) = f(x) + \lambda\, g(x), \qquad
\nabla_x L = 0,\ \ \frac{\partial L}{\partial \lambda} = g(x) = 0
$$

幾何的直感：制約付き最小では $f$ の勾配が制約 $g$ の勾配に**平行**。平行でなければ制約面に沿って $f$ をさらに減らせます。

例：$f(x,y)=x^2+y^2$ を $x+y=1$ の下で最小化 → $x=y=0.5$（原点に最も近い直線上の点）。

## KKT 条件

不等式制約 $g_i(x) \le 0$ に拡張します。最適性の必要条件：

$$
\text{(1) 停留性 } \nabla f + \textstyle\sum_i \lambda_i \nabla g_i = 0, \quad
\text{(2) } g_i \le 0, \quad
\text{(3) } \lambda_i \ge 0, \quad
\text{(4) 相補性 } \lambda_i g_i = 0
$$

**相補スラックネス**が鍵：制約が有効（$g_i=0$、解が境界上）か、乗数が0（制約が効かない）かのどちらか。
SVM では、制約が有効な点（$\lambda>0$）が**サポートベクトル**。他の点は $\lambda=0$ で決定境界に影響しません。

---

# 5. 正則化＝制約付き最適化、そして双対性

L1/L2 正則化は恣意的なトリックではなく、**制約付き最適化を変装させたもの**です。

$$
\text{L2(Ridge): } \min \text{Loss}(w) \text{ s.t. } \lVert w\rVert^2 \le t
\;\equiv\; \min \text{Loss}(w) + \lambda\lVert w\rVert^2
$$
$$
\text{L1(LASSO): } \min \text{Loss}(w) \text{ s.t. } \lVert w\rVert_1 \le t
\;\equiv\; \min \text{Loss}(w) + \lambda\lVert w\rVert_1
$$

L2 の制約領域は円、L1 はダイヤ（軸上に角）。損失等高線はダイヤの**角**で触れやすく、そこで重みが0——
だから L1 はスパース（特徴選択）、L2 は縮小のみ（Lesson 14 の単位球と同じ話）。

## 双対性

すべての制約付き問題（主問題）には伴侶（双対問題）があり、凸問題では両者の最適値が一致します（**強双対性**）。
**SVM は双対形で解かれ**、問題がデータ点の内積 $x_i^\top x_j$ だけに依存します。
内積をカーネル $K(x_i, x_j)$ に置き換えると**カーネルトリック**が得られます。

---

# 6. なぜ非凸でも深層学習は機能するのか

ニューラルネットの損失は激しく非凸。古典的な尺度では最適化は失敗するはずですが、SGD は確実に良い解を見つけます。

- **ほとんどの局所最小は十分良い**：高次元では局所最小の損失値が大域最小に近い傾向。
- **真の障害は鞍点**：$n$ パラメータの臨界点で全固有値が正（局所最小）になる確率は約 $2^{-n}$。ほぼすべてが鞍点。SGD のノイズが脱出を助ける。
- **過剰パラメータ化が地形を滑らかに**：パラメータが訓練例より多いと損失面が滑らかで連結。
- **確率的ノイズが暗黙の正則化**：ミニバッチのノイズが鋭い最小（過学習）を避け、平坦な最小（汎化）へ偏らせる。

## 実用的な2階手法

純粋なニュートン法は大規模では非現実的。近似が使われます。

| 手法 | 記憶 | 1ステップ | 用途 |
|---|---|---|---|
| 勾配降下 | $O(n)$ | $O(n)$ | 大規模のベースライン |
| ニュートン法 | $O(n^2)$ | $O(n^3)$ | 小さな凸問題 |
| L-BFGS | $O(mn)$ | $O(mn)$ | 中規模の凸問題 |
| Adam | $O(n)$ | $O(n)$ | 深層学習の既定 |
| K-FAC | $O(n)$ | $O(n)$/層 | 大バッチ学習の研究 |

Adam の2次モーメントはヘッシアン対角の近似、L-BFGS は直近 $m$ 個の勾配差から逆ヘッシアンを近似します。

---

# Build It — 自分の手で作る

## 凸性チェッカー（定義テスト）

```python
import random

def check_convexity(f, dim, bounds=(-5, 5), samples=1000):
    for _ in range(samples):
        x = [random.uniform(*bounds) for _ in range(dim)]
        y = [random.uniform(*bounds) for _ in range(dim)]
        t = random.uniform(0, 1)
        mid = [t * xi + (1 - t) * yi for xi, yi in zip(x, y)]
        if f(mid) > t * f(x) + (1 - t) * f(y) + 1e-10:   # 弦より上なら違反
            return False
    return True

print(check_convexity(lambda p: p[0] ** 2, 1))            # True（凸）
print(check_convexity(lambda p: p[0] ** 3, 1))            # False（非凸）
print(check_convexity(lambda p: p[0] ** 2 + p[1] ** 2, 2))  # True
```

## ニュートン法 vs 勾配降下

```python
def newtons_method(grad_f, hessian_inv_times, x0, steps=20, tol=1e-12):
    x = list(x0)
    for _ in range(steps):
        g = grad_f(x)
        dx = hessian_inv_times(x, g)              # H^{-1} g
        x = [xi - di for xi, di in zip(x, dx)]
        if sum(gi ** 2 for gi in g) < tol:
            break
    return x

# f = 5x^2 + y^2, H = diag(10, 2) は定数。H^{-1}g = [g0/10, g1/2]
grad = lambda x: [10 * x[0], 2 * x[1]]
hinv = lambda x, g: [g[0] / 10, g[1] / 2]
print(newtons_method(grad, hinv, [5.0, 5.0]))    # 二次関数なら1ステップで最小へ
```

ニュートン法は二次関数で1ステップ収束。勾配降下はヘッシアンの固有値が5倍違う細長い谷で何百ステップもかかります。

## ラグランジュ乗数（制約付き最小化）

```python
def lagrange_solve(f_grad, g_val, g_grad, x0, lr=0.01, lr_lam=0.01, steps=5000):
    x, lam = list(x0), 0.0
    for _ in range(steps):
        fg, gg = f_grad(x), g_grad(x)
        x = [xi - lr * (fgi + lam * ggi) for xi, fgi, ggi in zip(x, fg, gg)]
        lam += lr_lam * g_val(x)                   # 制約違反で λ を増やす
    return x

# min x^2+y^2 s.t. x+y=1 → (0.5, 0.5)
print(lagrange_solve(lambda x: [2*x[0], 2*x[1]],
                     lambda x: x[0] + x[1] - 1,
                     lambda x: [1, 1], [0.0, 0.0]))
```

---

# AIとのつながり

| 概念 | どこで使われるか |
|---|---|
| 凸性 | 問題が易しい（凸）か難しい（非凸）かの判断 |
| ニュートン法 / 2階手法 | 凸問題の高速求解、L-BFGS（ロジスティック回帰） |
| ラグランジュ / KKT | SVM、制約付き学習 |
| 正則化＝制約 | L1/L2、特徴選択 vs 縮小 |
| 双対性 | SVM の双対形、カーネルトリック |
| 鞍点・過剰パラメータ化 | 非凸でも SGD が効く理由 |

---

# 演習

1. $x^4$・$\sin x$・$x^2+y^2$・$xy$・$\max(x,0)$ の凸性をチェッカーで判定し、各結果が妥当な理由を説明せよ。
2. $f(x,y)=50x^2+y^2$ を $(10,10)$ から、勾配降下とニュートン法で最小化。各々 loss $<10^{-10}$ までのステップ数は？条件数を上げると勾配降下はどうなるか。
3. $f(x,y)=(x-3)^2+(y-3)^2$ を $x+2y=4$ の下で最小化し、解で $\nabla f$ が $\nabla g$ に平行であることを確かめよ。
4. $(x-3)^2+(y-2)^2$ を $|x|+|y|\le1$ の下で最小化し、解の一座標が0になる（ダイヤ制約のスパース性）ことを示せ。
5. Rosenbrock 関数のヘッシアンを $(1,1)$ と $(-1,1)$ で計算し、固有値から曲率を比較せよ。

---

# 用語集

| 用語 | 意味 |
|---|---|
| 凸集合 | 任意の2点を結ぶ線分が集合内に収まる |
| 凸関数 | グラフ上の任意の2点の弦が曲線の上。ヘッシアンが至る所半正定値 |
| 局所最小 / 大域最小 | 近傍で最低 / 定義域全体で最低。凸では一致 |
| ヘッシアン | 2階偏微分の行列。曲率を符号化 |
| 半正定値 | 全固有値が非負。「2階微分 $\ge 0$」の多次元版 |
| 条件数 | ヘッシアンの最大/最小固有値比。大きいと細長い谷で勾配降下が遅い |
| ニュートン法 | 逆ヘッシアンでステップを決める2階法。最小近傍で2次収束 |
| ラグランジュ乗数 | 制約付きを制約なしに変換する変数 |
| KKT 条件 | 不等式制約での最適性の必要条件。ラグランジュの一般化 |
| 相補スラックネス | 解で制約が有効か乗数が0か。両方非ゼロはない |
| 双対性 / 強双対性 | 主問題に伴侶の双対問題。凸では最適値が一致 |
| L-BFGS | 直近 $m$ 個の勾配差で逆ヘッシアンを近似 |
| 鞍点 | 勾配0だがある方向は最小・別方向は最大 |
| 過剰パラメータ化 | 訓練例より多いパラメータ。地形を滑らかにする |

---

# さらに学ぶ

- [Boyd & Vandenberghe: Convex Optimization](https://web.stanford.edu/~boyd/cvxbook/) — 定番教科書、無料公開
- [Bottou, Curtis, Nocedal: Optimization Methods for Large-Scale ML (2018)](https://arxiv.org/abs/1606.04838) — 凸理論と深層学習の橋渡し
- [Choromanska et al.: The Loss Surfaces of Multilayer Networks (2015)](https://arxiv.org/abs/1412.0233) — 非凸地形が見かけほど悪くない理由
- [Nocedal & Wright: Numerical Optimization](https://link.springer.com/book/10.1007/978-0-387-40065-5) — ニュートン法・L-BFGS・制約最適化の包括的リファレンス
