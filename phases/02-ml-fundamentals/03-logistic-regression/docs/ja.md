---
title: "ロジスティック回帰"
subtitle: "直線をS字曲線に曲げて、Yes/No の問いに確率で答える"
author: "AI Engineering from Scratch — Phase 2 / Lesson 03"
lang: ja
---

# はじめに — 直線では確率にならない

腫瘍の大きさから悪性か良性かを予測したい。線形回帰を試すと、0.3 や 1.7 や −0.5 といった数が出ます。
1.7 は「とても悪性」？ −0.5 は「とても良性」？ 線形回帰は**無制限の数**を出します。
分類が必要とするのは、**0 と 1 の間の確率**と、明確な決定（Yes か No）です。

ロジスティック回帰がこれを解決します。同じ線形結合 $wx + b$ を**シグモイド関数**に通し、
任意の数を $(0, 1)$ に押し込めます。出力は確率。しきい値（通常 0.5）で決定します。
名前に「回帰」とありますが、**分類アルゴリズム**です。

ゴールは次の4つです。

- シグモイド関数と二値交差エントロピー損失でロジスティック回帰をゼロから実装する
- 二値分類の適合率・再現率・F1・混同行列を計算し解釈する
- なぜ MSE は分類で失敗し、二値交差エントロピーが凸な曲面を作るか説明する
- 多クラス分類の softmax 回帰を作り、しきい値調整のトレードオフを評価する

---

# 1. なぜ線形回帰は分類で失敗するか

合格/不合格（1/0）を勉強時間で予測するとします。線形回帰の直線は、時間1で −0.2、時間10で 1.3 のような予測を出し得ます。
これらは確率ではありません（0未満や1超）。さらに、1つの外れ値（50時間勉強した人）が直線全体を引きずります。

分類には、(1) 0〜1 の値（確率）を出す、(2) 鋭い遷移（決定境界）を作る、(3) 境界から遠い外れ値に歪められない関数が必要です。

---

# 2. シグモイド関数

シグモイドはまさにこれを行います。

$$
\sigma(z) = \frac{1}{1 + e^{-z}}
$$

$z$ が大きく正なら1に近づき、大きく負なら0に近づき、$z=0$ で 0.5。常に $(0,1)$、至る所で滑らか・微分可能。
微分が便利な形 $\sigma'(z) = \sigma(z)\bigl(1 - \sigma(z)\bigr)$ になり、勾配計算が効率的です。

```{=latex}
\begin{center}
\begin{tikzpicture}[>=Stealth, scale=1.0]
  \draw[->, gray!60] (-4,0) -- (4,0) node[right, font=\scriptsize]{$z$};
  \draw[->, gray!60] (0,-0.3) -- (0,2.4) node[above, font=\scriptsize]{$\sigma(z)$};
  \draw[gray!40, dashed] (-4,2) -- (4,2) node[right, font=\scriptsize]{$1$};
  \draw[gray!40, dashed] (-4,1) -- (4,1);
  % シグモイド曲線（縦2倍スケール: 2/(1+e^{-z})）
  \draw[thick, blue, domain=-4:4, samples=80] plot (\x, {2/(1+exp(-\x))});
  \filldraw[red] (0,1) circle (1.6pt) node[below right, font=\scriptsize]{$z{=}0,\ \sigma{=}0.5$};
\end{tikzpicture}
\end{center}
```

**ロジスティック回帰 = 線形モデル + シグモイド**。$z = wx + b$ を計算し $\sigma(z)$ を適用。
出力 $p$ は $P(y{=}1 \mid x)$ と解釈し、決定境界は $wx + b = 0$（シグモイドがちょうど 0.5）です。

---

# 3. 二値交差エントロピーと勾配降下

MSE は使えません。シグモイド＋MSE は非凸な曲面（多数の局所最小）を作るからです。代わりに**二値交差エントロピー（対数損失）**を使います。

$$
\text{Loss} = -\frac{1}{n}\sum_i \Bigl[y_i \log p_i + (1-y_i)\log(1-p_i)\Bigr]
$$

$y{=}1$ で $p$ が1に近ければ損失ほぼ0（正解）、$p$ が0に近ければ損失は巨大（自信ある誤り）。
この損失はロジスティック回帰で**凸**——単一の大域最小が保証されます。勾配はきれいな形です。

$$
\frac{\partial L}{\partial w} = \frac{1}{n}\sum (p_i - y_i)\,x_i, \qquad
\frac{\partial L}{\partial b} = \frac{1}{n}\sum (p_i - y_i)
$$

線形回帰の勾配と同じ形ですが、$p = \sigma(wx+b)$（$wx+b$ ではない）。シグモイドが非線形性を導入します。

---

# 4. 多クラス分類（softmax）と評価指標

$k$ クラスには **softmax** を使います。各クラスが重みベクトルを持ち、スコアを確率（総和1）に変換します。

$$
\mathrm{softmax}(z_i) = \frac{e^{z_i}}{\sum_j e^{z_j}}
$$

損失は**カテゴリカル交差エントロピー** $-\frac1n\sum_i\sum_k y_{ik}\log p_{ik}$（$y$ はワンホット）。

**評価指標**：精度だけでは不十分です（95%陰性のデータで常に陰性予測すれば95%精度だが無用）。

| | 予測 陽性 | 予測 陰性 |
|---|---|---|
| 実際 陽性 | TP | FN |
| 実際 陰性 | FP | TN |

$$
\text{適合率} = \frac{TP}{TP+FP}, \quad
\text{再現率} = \frac{TP}{TP+FN}, \quad
\text{F1} = \frac{2 \cdot \text{適合率} \cdot \text{再現率}}{\text{適合率} + \text{再現率}}
$$

- **適合率重視**：偽陽性が高コスト（スパムフィルタ——正規メールをブロックしたくない）
- **再現率重視**：偽陰性が高コスト（がん検診——腫瘍を見逃したくない）
- **F1**：バランスの取れた単一指標が欲しいとき

---

# Build It — 自分の手で作る

## シグモイドとロジスティック回帰

```python
import math

def sigmoid(z):
    z = max(-500, min(500, z))                     # オーバーフロー防止
    return 1.0 / (1.0 + math.exp(-z))

class LogisticRegression:
    def __init__(self, n_features, lr=0.1):
        self.w, self.b, self.lr = [0.0]*n_features, 0.0, lr

    def predict_proba(self, x):
        z = sum(wi*xi for wi, xi in zip(self.w, x)) + self.b
        return sigmoid(z)

    def predict(self, x, threshold=0.5):
        return 1 if self.predict_proba(x) >= threshold else 0

    def fit(self, X, y, epochs=1000):
        n, nf = len(y), len(X[0])
        for _ in range(epochs):
            dw, db = [0.0]*nf, 0.0
            for i in range(n):
                err = self.predict_proba(X[i]) - y[i]   # p - y
                for j in range(nf):
                    dw[j] += err * X[i][j]
                db += err
            for j in range(nf):
                self.w[j] -= self.lr * dw[j] / n
            self.b -= self.lr * db / n
        return self
```

## 混同行列と指標

```python
class Metrics:
    def __init__(self, y_true, y_pred):
        self.tp = sum(t==1 and p==1 for t, p in zip(y_true, y_pred))
        self.tn = sum(t==0 and p==0 for t, p in zip(y_true, y_pred))
        self.fp = sum(t==0 and p==1 for t, p in zip(y_true, y_pred))
        self.fn = sum(t==1 and p==0 for t, p in zip(y_true, y_pred))

    def precision(self): return self.tp / (self.tp + self.fp or 1)
    def recall(self):    return self.tp / (self.tp + self.fn or 1)
    def f1(self):
        p, r = self.precision(), self.recall()
        return 2*p*r / ((p + r) or 1)

import random
random.seed(42)
X = [[random.gauss(2,1), random.gauss(2,1)] for _ in range(100)] + \
    [[random.gauss(5,1), random.gauss(5,1)] for _ in range(100)]
y = [0]*100 + [1]*100
m = LogisticRegression(2).fit(X, y)
pred = [m.predict(x) for x in X]
met = Metrics(y, pred)
print(f"適合率 {met.precision():.2f}, 再現率 {met.recall():.2f}, F1 {met.f1():.2f}")
```

しきい値を上げると適合率↑・再現率↓、下げると逆になります（トレードオフ）。

---

# Use It — scikit-learn

```python
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.preprocessing import StandardScaler
import numpy as np

np.random.seed(42)
X = np.vstack([np.random.randn(100,2)+[2,2], np.random.randn(100,2)+[5,5]])
y = np.array([0]*100 + [1]*100)
Xs = StandardScaler().fit_transform(X)               # 標準化
clf = LogisticRegression().fit(Xs, y)
print(classification_report(y, clf.predict(Xs)))     # 適合率・再現率・F1 を一括出力
```

自作版と同じ決定境界・指標を出します。scikit-learn はソルバー・正則化・多クラス戦略を加えます。

---

# AIとのつながり

| 概念 | どこで使われるか |
|---|---|
| シグモイド | 二値分類、NN の活性化、ゲート機構 |
| 二値交差エントロピー | 分類の標準損失、凸最適化 |
| softmax | 多クラス分類、言語モデルの出力 |
| 決定境界 | 線形分類器、SVM とつながる |
| 適合率/再現率/F1 | 不均衡データの評価、モデル比較 |
| しきい値調整 | 適合率と再現率のトレードオフ制御 |

---

# 演習

1. 線形分離できないデータ（同心円）でロジスティック回帰の失敗を観察し、多項式特徴 $(x_1^2, x_2^2, x_1 x_2)$ を加えて改善を示せ。
2. 3クラス softmax の多クラス混同行列を実装し、クラスごとの適合率・再現率を計算せよ。
3. ROC 曲線をゼロから作り（0〜1 の100しきい値で TPR/FPR）、台形則で AUC を計算せよ。

---

# 用語集

| 用語 | よく言われる説明 | 本当の意味 |
|---|---|---|
| ロジスティック回帰 | 「分類のための回帰」 | 線形モデル＋シグモイドでクラス確率を出す |
| シグモイド関数 | 「S字曲線」 | $1/(1+e^{-z})$。任意の実数を $(0,1)$ に写す |
| 二値交差エントロピー | 「対数損失」 | $-[y\log p + (1-y)\log(1-p)]$。自信ある誤りを強く罰する |
| 決定境界 | 「分ける線」 | 出力確率が 0.5 になる面 |
| softmax | 「多クラス版シグモイド」 | スコアを総和1の確率に変換 |
| 適合率 | 「選んだうち正しい割合」 | $TP/(TP+FP)$ |
| 再現率 | 「正解のうち拾えた割合」 | $TP/(TP+FN)$ |
| F1 | 「バランス精度」 | 適合率と再現率の調和平均 |
| 混同行列 | 「誤りの内訳」 | TP/TN/FP/FN の表 |
| しきい値 | 「カットオフ」 | クラス1と予測する確率の境（既定0.5、調整可） |

---

# さらに学ぶ

- [An Introduction to Statistical Learning (ISLR)](https://www.statlearning.com/) — 4章が分類とロジスティック回帰
- [Stanford CS229 Lecture Notes](https://cs229.stanford.edu/main_notes.pdf) — シグモイドと最尤推定の導出
- [scikit-learn ロジスティック回帰](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression) — 実践リファレンス
