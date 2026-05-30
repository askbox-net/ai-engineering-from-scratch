---
title: "線形回帰"
subtitle: "線形回帰はデータに最良の直線を引く。機械学習の「Hello World」である"
author: "AI Engineering from Scratch — Phase 2 / Lesson 02"
lang: ja
---

# はじめに — 機械学習の Hello World

データがある：住宅の広さと販売価格。新しい住宅の広さから価格を予測したい。
散布図で目分量もできますが、**式**が必要です。任意の広さを入れれば価格が出る、データに最もよく合う直線が。

線形回帰がその直線を与えます。さらに重要なのは、**ML の学習ループ全体**を導入すること——
モデルを定義し、コスト関数を定義し、パラメータを最適化する。すべての ML アルゴリズムがこの同じパターンに従います。
最も単純なここでマスターすれば、どこでも見分けられます。

ゴールは次の4つです。

- 平均二乗誤差の勾配降下更新則を導き、線形回帰をゼロから実装する
- 勾配降下と正規方程式を計算量の観点で比較し、使い分ける
- 特徴標準化つきの重回帰を作り、学習した重みを解釈する
- リッジ回帰（L2 正則化）が大きな重みを罰して過学習を防ぐ仕組みを説明する

---

# 1. モデルとコスト関数

線形回帰は入力 $x$ と出力 $y$ の線形関係を仮定します。

$$
y = wx + b \qquad (\text{複数特徴では } y = w_1 x_1 + \cdots + w_n x_n + b = \mathbf{w}^\top \mathbf{x} + b)
$$

$w$（重み・傾き）は $x$ が1増えたとき $y$ がどれだけ変わるか、$b$（バイアス・切片）は $x=0$ のときの $y$。
目標は、全訓練例で予測 $y$ が実際の $y$ にできるだけ近くなる $w, b$ を見つけることです。

「近さ」を測るのが**コスト関数**。最も一般的なのが**平均二乗誤差（MSE）**です。

$$
\text{MSE} = \frac{1}{n}\sum_{i=1}^{n}\bigl(\hat{y}_i - y_i\bigr)^2
$$

なぜ二乗か。(1) 大きな誤差を小さな誤差より強く罰する（誤差10は誤差1の100倍悪い）、
(2) 滑らかで至る所微分可能——最適化が容易。単一の $w, b$ では、MSE 曲面はお椀型（凸）で、底が最小です。

下のように、データ点に**最良の直線**を引き、残差（点と直線の縦の差）の二乗和を最小化します。

```{=latex}
\begin{center}
\begin{tikzpicture}[>=Stealth, scale=0.9]
  \draw[->, gray!60] (-0.3,0) -- (5,0) node[right, font=\scriptsize]{$x$（広さ）};
  \draw[->, gray!60] (0,-0.3) -- (0,4) node[above, font=\scriptsize]{$y$（価格）};
  % 最良適合直線 y = 0.7x + 0.6
  \draw[thick, red] (0.2,0.74) -- (4.6,3.82) node[right, font=\scriptsize]{$\hat{y}=wx+b$};
  % 散布点と残差（点線）
  \foreach \px/\py in {0.6/1.4, 1.3/1.2, 2.0/2.5, 2.7/2.0, 3.4/3.4, 4.1/3.0} {
    \draw[gray!50, dashed] (\px,\py) -- (\px, {0.7*\px + 0.6});
    \filldraw[blue!70] (\px,\py) circle (2.3pt);
  }
  \node[gray, font=\scriptsize] at (3.0,2.55) {残差};
\end{tikzpicture}
\end{center}
```

---

# 2. 勾配降下と正規方程式

**勾配降下**はお椀の底を、坂を下りながら見つけます。$\hat{y} = wx + b$ の MSE について、

$$
\frac{\partial \text{MSE}}{\partial w} = \frac{2}{n}\sum (\hat{y}_i - y_i)\,x_i, \qquad
\frac{\partial \text{MSE}}{\partial b} = \frac{2}{n}\sum (\hat{y}_i - y_i)
$$

$$
w \leftarrow w - \eta\,\frac{\partial \text{MSE}}{\partial w}, \qquad
b \leftarrow b - \eta\,\frac{\partial \text{MSE}}{\partial b}
$$

学習率 $\eta$ が歩幅を決めます。大きすぎると発散、小さすぎると遅い（典型値 0.01, 0.001）。

**正規方程式**は、反復なしで最適な重みを直接与える閉じた式です。

$$
\mathbf{w} = (X^\top X)^{-1} X^\top \mathbf{y}
$$

小さなデータには完璧ですが、特徴数が多い（数千）と行列反転が $O(n^3)$ なので勾配降下が好まれます。

---

# 3. 重回帰・多項式回帰・R²

**重回帰**：複数特徴 $y = w_1 x_1 + \cdots + w_n x_n + b$。MSE も勾配降下も同じ、超平面を当てるだけ。
**特徴スケーリングが重要**——ある特徴が 0〜1、別が 0〜100万だと、コスト曲面が細長くなり勾配降下が苦労します。
標準化（平均を引き標準偏差で割る）してから学習します。

**多項式回帰**：非線形関係には多項式特徴を作ります。$y = w_1 x + w_2 x^2 + w_3 x^3 + b$。
重みについては線形なので「線形」回帰です。高次は複雑な曲線を当てられますが過学習のリスクがあります。

**R²スコア**：MSE はスケールに依存しますが、R² はスケール非依存の指標です。

$$
R^2 = 1 - \frac{\text{残差二乗和}}{\text{平均からの偏差二乗和}} = 1 - \frac{SS_{\text{res}}}{SS_{\text{tot}}}
$$

$R^2 = 1$ で完全予測、$R^2 = 0$ で平均を予測するのと同等、$R^2 < 0$ で平均より悪い。

**リッジ回帰（L2 正則化）**：特徴が多いと大きな重みで過学習します。ペナルティを加えます。

$$
\text{Cost} = \text{MSE} + \lambda \sum_i w_i^2
$$

$\lambda$ が大きいほど重みが小さくなり正則化が強まります。

---

# Build It — 自分の手で作る

## 勾配降下による線形回帰

```python
class LinearRegression:
    def __init__(self, lr=0.01):
        self.w, self.b, self.lr = 0.0, 0.0, lr

    def predict(self, X):
        return [self.w * x + self.b for x in X]

    def fit(self, X, y, epochs=1000):
        n = len(y)
        for _ in range(epochs):
            pred = self.predict(X)
            err = [p - a for p, a in zip(pred, y)]
            dw = (2/n) * sum(e * x for e, x in zip(err, X))   # ∂MSE/∂w
            db = (2/n) * sum(err)                              # ∂MSE/∂b
            self.w -= self.lr * dw
            self.b -= self.lr * db
        return self

    def r_squared(self, X, y):
        pred = self.predict(X)
        ym = sum(y) / len(y)
        ss_res = sum((a - p)**2 for a, p in zip(y, pred))
        ss_tot = sum((a - ym)**2 for a in y)
        return 1 - ss_res / ss_tot

import random
random.seed(42)
X = [random.uniform(0, 10) for _ in range(100)]
y = [3.0 * x + 7.0 + random.gauss(0, 2) for x in X]   # 真: y = 3x + 7
m = LinearRegression(lr=0.005).fit(X, y)
print(f"学習: y = {m.w:.2f}x + {m.b:.2f}, R² = {m.r_squared(X, y):.3f}")
```

## 正規方程式（閉じた解）とリッジ

```python
def normal_equation(X, y):                            # 1変数の閉じた解
    n = len(X)
    xm, ym = sum(X)/n, sum(y)/n
    w = sum((X[i]-xm)*(y[i]-ym) for i in range(n)) / sum((X[i]-xm)**2 for i in range(n))
    return w, ym - w * xm

def ridge_step(weights, X, y, lr, alpha):             # L2 ペナルティ付き勾配
    n, nf = len(y), len(X[0])
    pred = [sum(w*xi for w, xi in zip(weights, row)) for row in X]
    err = [p - a for p, a in zip(pred, y)]
    for j in range(nf):
        grad = (2/n)*sum(err[i]*X[i][j] for i in range(n)) + 2*alpha*weights[j]
        weights[j] -= lr * grad                       # +2αw_j が重みを縮める
    return weights

print(normal_equation(X, y))                          # ≈ (3.0, 7.0)
```

リッジは勾配に $2\alpha w_j$ を足すので、重みが0方向へ縮みます（L1 と違い厳密に0にはならない）。

---

# Use It — scikit-learn

```python
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
import numpy as np

np.random.seed(42)
X = np.random.uniform(0, 10, (100, 1))
y = 3.0 * X.squeeze() + 7.0 + np.random.normal(0, 2, 100)

lr = LinearRegression().fit(X, y)
print(f"w={lr.coef_[0]:.2f}, b={lr.intercept_:.2f}")  # ≈ 3.0, 7.0

Xs = StandardScaler().fit_transform(X)
ridge = Ridge(alpha=1.0).fit(Xs, y)                    # 標準化してリッジ
print(f"Ridge R²: {r2_score(y, ridge.predict(Xs)):.3f}")
```

自作版と scikit-learn は同じ結果を出します。ライブラリは数値安定性・最適化を担い、自作版は理解のためです。

---

# AIとのつながり

| 概念 | どこで使われるか |
|---|---|
| MSE・勾配降下 | あらゆる回帰、NN の学習ループの原型 |
| 正規方程式 | 線形回帰の閉じた解（Lesson 17 とつながる） |
| 特徴スケーリング | 勾配降下の高速化、多特徴モデル |
| R² | 回帰モデルの評価 |
| リッジ回帰 | 過学習防止、多重共線性の安定化 |
| 多項式特徴 | 非線形関係の線形モデル化 |

---

# 演習

1. バッチ・確率的（SGD）・ミニバッチ勾配降下を実装し、収束速度を比較せよ。
2. 3次関数のデータに次数1・3・10の多項式を当て、訓練/テスト R² を比較。どの次数で過学習が明白になるか。
3. Lasso 回帰（L1: $\lambda\sum|w_i|$）を実装し、どの重みが0になるかをリッジと比較。なぜ L1 はスパースか。

---

# 用語集

| 用語 | よく言われる説明 | 本当の意味 |
|---|---|---|
| 線形回帰 | 「データに直線」 | $wx+b$ と実際の $y$ の二乗差和を最小化する $w, b$ を見つける |
| コスト関数 | 「モデルの悪さ」 | パラメータを予測誤差の1数値に写す関数。最適化で最小化 |
| 平均二乗誤差 | 「二乗誤差の平均」 | $\frac1n\sum(\hat y-y)^2$。大きな誤差を強く罰する |
| 勾配降下 | 「坂を下る」 | 偏微分を使いコストを減らす方向にパラメータを反復調整 |
| 学習率 | 「歩幅」 | 1ステップのパラメータ変化量を制御 |
| 正規方程式 | 「直接解く」 | 反復なしの閉じた解 $w=(X^\top X)^{-1}X^\top y$ |
| R² | 「当てはまりの良さ」 | モデルが説明する $y$ の分散の割合 |
| 特徴スケーリング | 「特徴を揃える」 | 似た範囲に変換し勾配降下を速める |
| リッジ回帰 | 「L2 正則化」 | MSE に $\lambda\sum w_i^2$ を足す |
| 多項式回帰 | 「線形数学で曲線」 | 多項式特徴への線形回帰。重みについて線形 |

---

# さらに学ぶ

- [An Introduction to Statistical Learning (ISLR)](https://www.statlearning.com/) — 3・6章が線形回帰と正則化を実例つきで
- [The Elements of Statistical Learning (ESL)](https://hastie.su.domains/ElemStatLearn/) — より数学的な姉妹書
- [Stanford CS229 Lecture Notes](https://cs229.stanford.edu/main_notes.pdf) — 正規方程式と勾配降下を第一原理から導出
- [scikit-learn 線形モデル](https://scikit-learn.org/stable/modules/linear_model.html) — LinearRegression/Ridge/Lasso の実践リファレンス
