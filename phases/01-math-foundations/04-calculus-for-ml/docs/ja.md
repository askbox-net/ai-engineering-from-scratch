---
title: "機械学習のための微積分"
subtitle: "微分は「どっちが下り坂か」を教えてくれる。ニューラルネットが学習するのに必要なのは、それだけだ"
author: "AI Engineering from Scratch — Phase 1 / Lesson 04"
lang: ja
---

# はじめに — なぜ微積分なのか

数百万個の重みを持つニューラルネットがあるとします。重みの一つひとつが「つまみ」です。
モデルを少しでも正解に近づけるには、どのつまみをどちら向きに回せばよいかを知る必要があります。
**微積分が、その方向を教えてくれます。**

微積分がなければ、ニューラルネットの学習は「ランダムに変えて運を祈る」ことになります。
微分があれば、各重みが誤差にどう効くかが正確に分かり、毎回すべてのつまみを正しい向きに回せます。

ゴールは次の4つです。

- よく使う関数（$x^2$、シグモイド、交差エントロピー）の数値微分・解析微分を計算できる
- 損失関数を最小化する勾配降下法を1次元・2次元でゼロから実装できる
- 線形回帰モデルの勾配を導出し、手動の重み更新で学習させられる
- ヘッシアン行列・テイラー展開と、それらが最適化手法とどうつながるか説明できる

---

# 1. 微分とは — 変化率、接線の傾き

微分は**変化率**を測ります。関数 $y = f(x)$ について、微分 $f'(x)$ は
「$x$ をほんの少し動かすと $y$ がどれだけ変わるか」を教えます。
幾何学的には、**その点における接線の傾き**です。

$f(x) = x^2$ なら $f'(x) = 2x$ です。点 $x=2$ での傾きは $4$。
$x=0$ では傾き $0$——お椀の底にいる状態です。

```{=latex}
\begin{center}
\begin{tikzpicture}[>=Stealth, scale=0.85]
  \draw[->, gray!60] (-2.6,0) -- (2.8,0) node[right]{$x$};
  \draw[->, gray!60] (0,-0.5) -- (0,5) node[above]{$y$};
  \draw[thick, blue, domain=-2.2:2.2, samples=60] plot (\x, {\x*\x});
  \node[blue] at (2.3,4.6) {$f(x)=x^2$};
  % x=1 の接線: y = 2x - 1, 傾き2
  \filldraw[red] (1,1) circle (1.5pt);
  \draw[thick, red, domain=0.2:2.0] plot (\x, {2*\x - 1});
  \node[red] at (2.3,2.6) {傾き $f'(1)=2$};
  % 底
  \filldraw[black] (0,0) circle (1.5pt);
  \node[anchor=north east] at (0,0) {傾き0};
\end{tikzpicture}
\end{center}
```

形式的な定義は次のとおりです。コードでは極限を取らず、ごく小さい $h$ で近似します（数値微分）。

$$
f'(x) = \lim_{h \to 0} \frac{f(x+h) - f(x)}{h}
$$

---

# 2. 偏微分 — 一度に1変数だけ

現実の関数は入力が多数あります。ニューラルネットの損失は何千もの重みに依存します。
**偏微分**は、1つの変数以外をすべて定数とみなして微分します。

$$
f(x, y) = x^2 + 3xy + y^2
\;\Longrightarrow\;
\frac{\partial f}{\partial x} = 2x + 3y, \qquad
\frac{\partial f}{\partial y} = 3x + 2y
$$

各偏微分は「この重みだけを動かしたら損失はどう変わるか」に答えます。

---

# 3. 勾配 — すべての偏微分を集めたベクトル

**勾配**は、すべての偏微分を1つのベクトルにまとめたものです。

$$
\nabla f = \left[\frac{\partial f}{\partial x},\ \frac{\partial f}{\partial y},\ \frac{\partial f}{\partial z}\right]
$$

勾配は**最も急に増加する方向**を指します。関数を最小化したいなら、その逆を行けばよいのです。

$f(x,y)=x^2+y^2$ はお椀の形で、等高線は同心円、最小は原点 $(0,0)$ です。
点 $(1,1)$ での勾配は $[2,2]$（上り＝最小から離れる方向）、その逆 $[-2,-2]$ が下り＝最小へ向かう方向です。

```{=latex}
\begin{center}
\begin{tikzpicture}[>=Stealth, scale=0.95]
  \draw[->, gray!60] (-2.6,0) -- (2.8,0) node[right]{$x$};
  \draw[->, gray!60] (0,-2.6) -- (0,2.8) node[above]{$y$};
  % 等高線（同心円）
  \draw[gray!40] (0,0) circle (0.7);
  \draw[gray!40] (0,0) circle (1.4);
  \draw[gray!40] (0,0) circle (2.1);
  \filldraw[black] (0,0) circle (1.5pt) node[anchor=north east]{最小};
  % 点(1,1) と 勾配・降下方向
  \filldraw[blue] (1,1) circle (1.5pt) node[above right]{$(1,1)$};
  \draw[->, thick, red]  (1,1) -- (1.9,1.9) node[above right]{$\nabla f=[2,2]$ 上り};
  \draw[->, thick, blue] (1,1) -- (0.1,0.1) node[below left]{$-\nabla f$ 下り};
\end{tikzpicture}
\end{center}
```

これが勾配降下法を一枚の絵にしたものです。**勾配を計算し、符号を反転し、一歩進む。**

---

# 4. 最適化とのつながり — 勾配降下法

ニューラルネットの学習は最適化そのものです。モデルの誤りを測る損失関数
$L(w_1, w_2, \dots, w_n)$ を最小化したい。更新則はこうです。

$$
w_{\text{new}} = w_{\text{old}} - \eta \, \frac{\partial L}{\partial w}
$$

$\eta$ は**学習率**で、一歩の大きさを決めます。大きすぎると行き過ぎ、小さすぎると進みが遅い。

手順は単純です。(1) 各重みについて損失の偏微分を計算 → (2) その小さな倍数を重みから引く → (3) 繰り返す。
勾配降下法は坂を下りますが、**局所最小**にはまることもあります。
ただ高次元（数百万の重み）では、実用上それが問題になることは稀です。

---

# 5. 数値微分 vs 解析微分

微分には2つの計算法があります。

- **解析微分**：微分の公式を手で適用。$f(x)=x^2 \Rightarrow f'(x)=2x$。正確で速い。
- **数値微分**：定義に基づく近似。小さい $h$ で2点を評価して傾きを取る。

実用では**中心差分**を使います（$h=10^{-4}$ 程度が良い）。

$$
f'(x) \approx \frac{f(x+h) - f(x-h)}{2h}
$$

数値微分は遅いが任意の関数に使え、解析微分は速いが式を導く必要があります。
ニューラルネットのフレームワークは第3の方法——**自動微分**——を使い、正確な微分を機械的に計算します（Phase 3 で扱います）。

---

# 6. よく出る導関数

機械学習で何度も登場する導関数です。

| 関数 | 導関数 | 使われる場所 |
|---|---|---|
| $f(x) = x^2$ | $f'(x) = 2x$ | 損失関数（MSE） |
| $f(x) = wx + b$ | $\partial f/\partial w = x$ | 線形層（重みに関する勾配） |
| $f(x) = e^x$ | $f'(x) = e^x$ | ソフトマックス、アテンション |
| $f(x) = \ln x$ | $f'(x) = 1/x$ | 交差エントロピー損失 |
| $\sigma(x) = \dfrac{1}{1+e^{-x}}$ | $\sigma'(x) = \sigma(x)\bigl(1-\sigma(x)\bigr)$ | シグモイド活性化 |

シグモイドの導関数が「自分自身で書ける」点は、逆伝播の計算を軽くする嬉しい性質です。

---

# 7. 連鎖律（チェインルール）

関数が合成されているとき、連鎖律が微分のしかたを教えます。

$$
y = f(g(x)) \;\Longrightarrow\; \frac{dy}{dx} = f'(g(x)) \cdot g'(x)
$$

例：$y = (3x+1)^2$ なら、外側 $f(u)=u^2,\ f'(u)=2u$、内側 $g(x)=3x+1,\ g'(x)=3$ より

$$
\frac{dy}{dx} = 2(3x+1)\cdot 3 = 6(3x+1)
$$

ニューラルネットは関数の鎖です：入力 → 線形 → 活性化 → 線形 → 活性化 → 損失。
**誤差逆伝播（バックプロパゲーション）とは、出力から入力へ連鎖律を繰り返し適用すること**——それがアルゴリズムのすべてです。

---

# 8. ヘッシアン行列 — 曲率を測る

勾配が「傾き」を教えるのに対し、**ヘッシアン**は「曲がり具合（曲率）」を教えます。
2階偏微分を並べた行列です。

$$
H = \begin{bmatrix}
\dfrac{\partial^2 f}{\partial x^2} & \dfrac{\partial^2 f}{\partial x\,\partial y} \\[8pt]
\dfrac{\partial^2 f}{\partial y\,\partial x} & \dfrac{\partial^2 f}{\partial y^2}
\end{bmatrix}
$$

勾配が0になる**臨界点**で、ヘッシアンが点の種類を教えます。

| ヘッシアンの性質 | 意味 | 形 |
|---|---|---|
| 正定値（全固有値 > 0） | 局所最小 | 上向きのお椀 |
| 負定値（全固有値 < 0） | 局所最大 | 下向きのお椀 |
| 不定（固有値が混在） | 鞍点 | 馬の鞍 |

例：鞍関数 $f(x,y)=x^2-y^2$ では $H=\begin{bmatrix}2&0\\0&-2\end{bmatrix}$、固有値 $2, -2$（混在）→ 原点は鞍点。
お椀 $f(x,y)=x^2+y^2$ では $H=\begin{bmatrix}2&0\\0&2\end{bmatrix}$、固有値 $2, 2$（両方正）→ 原点は最小。

## なぜ機械学習で重要か

**ニュートン法**はヘッシアンを使い、勾配降下より良い一歩を踏みます。

$$
\text{ニュートン法:}\quad w_{\text{new}} = w_{\text{old}} - H^{-1}\nabla L,
\qquad
\text{勾配降下:}\quad w_{\text{new}} = w_{\text{old}} - \eta\,\nabla L
$$

ヘッシアンが勾配を「再スケール」するため——急な方向は小さく、平坦な方向は大きく踏む——収束が速い。
ただし $N$ パラメータのモデルではヘッシアンは $N\times N$。100万パラメータなら1兆要素です。
だから実際には近似を使います。

| 手法 | 使う情報 | 1ステップの計算量 | 収束 |
|---|---|---|---|
| 勾配降下 | 1階微分のみ | $O(N)$ | 遅い（線形） |
| ニュートン法 | 完全なヘッシアン | $O(N^3)$ | 速い（2次） |
| L-BFGS | 勾配履歴から近似 | $O(N)$ | 中（超線形） |
| Adam | パラメータごとの適応学習率（対角近似） | $O(N)$ | 中 |

実務ではディープラーニングの既定オプティマイザは **Adam** です。
勾配の移動平均と分散を追跡して、2階情報を安価に近似します。

---

# 9. テイラー展開

なめらかな関数は、その点の近くで多項式に近似できます。

$$
f(x+h) = f(x) + f'(x)\,h + \tfrac{1}{2}f''(x)\,h^2 + \tfrac{1}{6}f'''(x)\,h^3 + \cdots
$$

項を増やすほど近似は良くなりますが、それは**点 $x$ の近くだけ**です。

- **1次テイラー = 勾配降下**：$f(x+h)\approx f(x)+f'(x)h$ という線形近似。これを最小化すると $h=-\eta f'(x)$。
- **2次テイラー = ニュートン法**：$f(x+h)\approx f(x)+f'(x)h+\tfrac12 f''(x)h^2$ という2次近似。最小化で $h=-f'(x)/f''(x)$。

| 近似の次数 | 捉えるもの | 最適化手法 |
|---|---|---|
| 0次（定数） | 値だけ | ランダム探索 |
| 1次（線形） | 傾き | 勾配降下 |
| 2次（2次曲線） | 曲率 | ニュートン法 |

要点：**勾配ベースの最適化はすべて、損失を局所的に近似し、その近似の最小へ一歩進むこと**に尽きます。
だから勾配降下は小さい学習率で最もうまく働きます——各ステップが線形近似の正しさを前提にしているからです。

---

# 10. 機械学習に現れる積分

微分が変化率なら、**積分**は累積——曲線の下の面積です。
手計算することは稀ですが、概念はあらゆる所にあります。

| 積分の概念 | 機械学習での登場場所 |
|---|---|
| 曲線下の面積 | 確率密度からの確率 |
| 期待値 | 損失関数、リスク最小化 |
| KL ダイバージェンス | VAE、方策最適化、蒸留 |
| 正規化定数 | ベイズ事後分布、ソフトマックスの分母 |

たとえば連続確率変数の確率と期待値、分布間の差を測る KL ダイバージェンスは次のとおりです。

$$
P(a < X < b) = \int_a^b p(x)\,dx, \qquad
\mathbb{E}[f(X)] = \int f(x)\,p(x)\,dx
$$

$$
D_{\mathrm{KL}}(p \,\|\, q) = \int p(x)\,\log\frac{p(x)}{q(x)}\,dx
$$

---

# 11. 計算グラフと逆伝播

連鎖律は、一直線のスカラー関数だけでなく、変数が枝分かれ・合流するネットワークにも使えます。
シンプルな順伝播で微分がどう流れるか見てみましょう。

```{=latex}
\begin{center}
\begin{tikzpicture}[>=Stealth, node distance=18mm, every node/.style={font=\small}]
  \node (x) {$x$};
  \node (z1) [right=of x] {$z_1=wx$};
  \node (z2) [right=of z1] {$z_2=wx+b$};
  \node (a)  [right=of z2] {$a=\sigma(z_2)$};
  \node (L)  [right=of a] {$L$};
  \draw[->] (x) -- (z1) node[midway, above]{$\times w$};
  \draw[->] (z1) -- (z2) node[midway, above]{$+b$};
  \draw[->] (z2) -- (a) node[midway, above]{$\sigma$};
  \draw[->] (a) -- (L) node[midway, above]{損失};
\end{tikzpicture}
\end{center}
```

逆伝播は右から左へ勾配を計算します。各矢印で**局所微分を掛けて**いき、
枝が合流する所では寄与を足し合わせます（多変数の連鎖律）。

$$
\frac{\partial L}{\partial w}
= \frac{\partial L}{\partial a}\cdot\frac{\partial a}{\partial z_2}\cdot\frac{\partial z_2}{\partial w}
= \underbrace{\frac{\partial L}{\partial a}}_{\text{損失の勾配}} \cdot
  \underbrace{\sigma(z_2)\bigl(1-\sigma(z_2)\bigr)}_{\text{シグモイド微分}} \cdot
  \underbrace{x}_{\partial z_2/\partial w}
$$

これが逆伝播のすべてです——計算グラフを通して、出力から入力へ連鎖律を体系的に適用するだけ。

## ヤコビアン行列

関数がベクトルをベクトルへ写す（ニューラルネットの層のように）とき、その微分は行列になります。
$f:\mathbb{R}^n \to \mathbb{R}^m$ のヤコビアン $J$ は、すべての出力の各入力に関する偏微分を集めた $m\times n$ 行列です。

$$
J = \begin{bmatrix}
\partial f_1/\partial x_1 & \cdots & \partial f_1/\partial x_n \\
\vdots & \ddots & \vdots \\
\partial f_m/\partial x_1 & \cdots & \partial f_m/\partial x_n
\end{bmatrix}
$$

手で計算することはなく PyTorch が処理しますが、存在を知っておくと逆伝播の「形」が理解できます：
層が $\mathbb{R}^n \to \mathbb{R}^m$ なら、ヤコビアンは $m\times n$、勾配はその転置を通って逆向きに流れます。

---

# Build It — 自分の手で作る

## 数値微分と数値勾配

```python
def numerical_derivative(f, x, h=1e-7):
    return (f(x + h) - f(x - h)) / (2 * h)

def numerical_gradient(f, point, h=1e-7):
    grad = []
    for i in range(len(point)):
        p_plus, p_minus = list(point), list(point)
        p_plus[i] += h
        p_minus[i] -= h
        grad.append((f(p_plus) - f(p_minus)) / (2 * h))
    return grad

print(numerical_derivative(lambda x: x**2, 3.0))          # ≈ 6.0  (= 2x)
print(numerical_gradient(lambda p: p[0]**2 + 3*p[0]*p[1] + p[1]**2, [1.0, 2.0]))
# ≈ [8.0, 7.0]  (解析: [2x+3y, 3x+2y] = [8, 7])
```

## 勾配降下で $f(x)=x^2$ の最小を探す

```python
x, lr = 5.0, 0.1
for step in range(20):
    grad = 2 * x          # f'(x) = 2x
    x = x - lr * grad     # 更新則
print(f"最小点 x ≈ {x:.4f}")    # ≈ 0 に収束
```

## 線形回帰を勾配降下で学習

```python
xs = [1.0, 2.0, 3.0, 4.0, 5.0]
ys = [3.0, 5.0, 7.0, 9.0, 11.0]      # 真の関係: y = 2x + 1
w, b, lr = 0.0, 0.0, 0.01

for epoch in range(200):
    dw = db = 0.0
    for x, y in zip(xs, ys):
        error = (w * x + b) - y
        dw += 2 * error * x           # ∂L/∂w
        db += 2 * error               # ∂L/∂b
    w -= lr * dw / len(xs)
    b -= lr * db / len(xs)

print(f"学習結果: y = {w:.2f}x + {b:.2f}")   # ≈ y = 2.00x + 1.00
```

すべての勾配ベースの学習ループは同じ型です：**予測 → 損失 → 勾配 → 更新**。

---

# Use It — NumPy

```python
import numpy as np

x = np.array([1, 2, 3, 4, 5], dtype=float)
y = np.array([3, 5, 7, 9, 11], dtype=float)
w, b, lr = 0.0, 0.0, 0.01

for epoch in range(200):
    error = (w * x + b) - y
    w -= lr * np.mean(2 * error * x)
    b -= lr * np.mean(2 * error)

print(f"学習結果: y = {w:.2f}x + {b:.2f}")
```

勾配降下をゼロから組みました。PyTorch は勾配計算を自動化しますが、更新ループはこれと同じです。

---

# 演習

1. `numerical_derivative` を2回呼ぶ `numerical_second_derivative(f, x)` を実装し、
   $x^3$ の2階微分が $x=2$ で $12$ になることを確かめよ。
2. 勾配降下で $f(x,y)=(x-3)^2+(y+1)^2$ の最小を $(0,0)$ から探せ。$(3,-1)$ に収束するはず。
3. 勾配降下にモメンタム（過去の勾配を蓄える速度ベクトル）を加え、
   $f(x)=x^4-3x^2$ でモメンタムあり/なしの収束速度を比較せよ。

---

# 用語集

| 用語 | よく言われる説明 | 本当の意味 |
|---|---|---|
| 微分 | 「傾き」 | ある点での関数の変化率。入力の単位変化あたり出力がどれだけ変わるか |
| 偏微分 | 「1変数の微分」 | 他をすべて固定し、1変数について取る微分 |
| 勾配 | 「最急上昇の方向」 | 全偏微分のベクトル。関数を最速で増やす方向を指す |
| 勾配降下 | 「坂を下る」 | 勾配（×学習率）をパラメータから引いて損失を減らす。学習の核 |
| 学習率 | 「歩幅」 | 一歩の大きさを決めるスカラー。大→発散、小→低速 |
| 連鎖律 | 「微分を掛ける」 | 合成関数の微分則。逆伝播の数学的基盤 |
| ヤコビアン | 「微分の行列」 | ベクトル→ベクトル写像の、全出力の全入力に関する偏微分行列 |
| ヘッシアン | 「2階微分の行列」 | 2階偏微分の行列。曲率を表す。臨界点で正定値なら局所最小 |
| テイラー展開 | 「多項式近似」 | 導関数で関数を近似。勾配降下とニュートン法が効く理由 |
| 積分 | 「曲線下の面積」 | 量の累積。確率・期待値・KL を定義する |

---

# さらに学ぶ

- [3Blue1Brown: Essence of Calculus](https://www.3blue1brown.com/topics/calculus) — 微分・積分・連鎖律の視覚的直感
- [Stanford CS231n: Backpropagation](https://cs231n.github.io/optimization-2/) — 勾配がニューラルネットの層をどう流れるか
