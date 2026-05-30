---
title: "アンサンブル手法"
subtitle: "正しく組み合わされた弱学習器の集まりは、強学習器になる。これは比喩ではなく定理である"
author: "AI Engineering from Scratch — Phase 2 / Lesson 11"
lang: ja
---

# はじめに — 不完全なモデルを束ねる

単一の決定木は速くて解釈しやすいが過学習します。単一の線形モデルは複雑な境界で未学習します。
完璧なモデルアーキテクチャに何日も費やすこともできますが、**不完全なモデルを束ねれば、どれ単独よりも良いもの**が得られます。

アンサンブル手法はまさにこれを行います。表データの Kaggle で勝つ最も信頼できる技術で、多くの本番 ML システムを支え、
バイアス・バリアンストレードオフの実践例です。**バギングはバリアンスを減らし、ブースティングはバイアスを減らし、
スタッキングはどのモデルをどの入力で信頼するかを学習します**。

ゴールは次の4つです。

- AdaBoost と勾配ブースティングをゼロから実装し、ブースティングが逐次的にバイアスを減らす仕組みを説明する
- バギングを作り、脱相関したモデルの平均がバイアスを増やさずバリアンスを減らすことを示す
- バギング・ブースティング・スタッキングが、それぞれどの誤差成分を狙うか比較する
- アンサンブルの多様性を評価し、独立な弱学習器が増えると多数決精度が上がる理由を説明する

---

# 1. なぜアンサンブルが効くか

精度 $p > 0.5$ の独立な分類器が $N$ 個あれば、多数決の精度は二項分布で計算できます。
60%精度の21個なら多数決は約74%、101個なら約84%。**モデルが異なる誤りをすると誤差が打ち消し合います。**

鍵は**多様性**です。全モデルが同じ誤りをすれば組み合わせても無意味。アンサンブルは多様性を次の方法で生みます：
異なる訓練部分集合（バギング）、異なる特徴部分集合（ランダムフォレスト）、逐次的な誤り訂正（ブースティング）、異なるモデル族（スタッキング）。

---

# 2. バギング vs ブースティング

**バギング（並列）**：各モデルを異なるブートストラップ標本で学習し、予測を平均。バリアンスを減らす。
**ブースティング（逐次）**：モデルを順に学習し、各新モデルが前の誤りを訂正。バイアスを減らす。

```{=latex}
\begin{center}
\begin{tikzpicture}[>=Stealth, scale=0.9, font=\scriptsize,
  b/.style={draw, rounded corners, fill=blue!10, minimum size=5mm, inner sep=2pt}]
  % --- バギング（並列） ---
  \node[b] (d) at (0,1) {データ};
  \node[b] (m1) at (1.6,2) {M1};
  \node[b] (m2) at (1.6,1) {M2};
  \node[b] (m3) at (1.6,0) {M3};
  \node[b, fill=green!12] (avg) at (3.3,1) {平均};
  \draw[->] (d) -- (m1); \draw[->] (d) -- (m2); \draw[->] (d) -- (m3);
  \draw[->] (m1) -- (avg); \draw[->] (m2) -- (avg); \draw[->] (m3) -- (avg);
  \node at (1.65,-0.8) {バギング（並列・分散↓）};
  % --- ブースティング（逐次） ---
  \begin{scope}[xshift=5.5cm]
    \node[b] (b1) at (0,1) {M1};
    \node[b] (b2) at (1.5,1) {M2};
    \node[b] (b3) at (3.0,1) {M3};
    \node[b, fill=green!12] (sum) at (4.5,1) {加重和};
    \draw[->] (b1) -- (b2) node[midway, above, font=\tiny]{誤り};
    \draw[->] (b2) -- (b3) node[midway, above, font=\tiny]{誤り};
    \draw[->] (b3) -- (sum);
    \node at (2.25,-0.8) {ブースティング（逐次・バイアス↓）};
  \end{scope}
\end{tikzpicture}
\end{center}
```

ブートストラップ標本は復元抽出で元と同サイズ。各標本に約63.2%のユニークサンプルが現れ、残り36.8%（out-of-bag）が無料の検証セットになります。
**ランダムフォレスト**はバギング＋各分割でランダムな特徴部分集合（分類で $\sqrt{n}$、回帰で $n/3$）を使い、さらに多様性を高めます。

---

# 3. AdaBoost と勾配ブースティング

**AdaBoost**（適応的ブースティング）は最初の実用的ブースティング。決定切り株（深さ1の木）を使うのが典型です。

```
1. サンプル重みを初期化: w_i = 1/N
2. t = 1..T:
   a. 重み付きデータで弱学習器 h_t を学習
   b. 重み付き誤差: err_t = Σ w_i·I(h_t≠y_i)
   c. モデル重み: α_t = 0.5·ln((1-err_t)/err_t)
   d. 重み更新: w_i ← w_i·exp(-α_t·y_i·h_t(x_i)) → 正規化
3. 最終: H(x) = sign(Σ α_t·h_t(x))
```

誤分類サンプルの重みが上がり、次のモデルがそれに注目します。誤差の小さいモデルほど大きな $\alpha$ を得ます。

**勾配ブースティング**は任意の損失関数に一般化します。サンプルを再重み付けする代わりに、
各新モデルを現在のアンサンブルの**残差（損失の負の勾配）**に当てます。

$$
r_i = -\frac{\partial L(y_i, F_{t-1}(x_i))}{\partial F_{t-1}(x_i)}, \qquad
F_t(x) = F_{t-1}(x) + \eta\,\gamma_t\, h_t(x)
$$

二乗誤差損失では、擬似残差はそのまま実際の残差 $r_i = y_i - F_{t-1}(x_i)$——各木が前のアンサンブルの誤りに当てはまります。
学習率 $\eta$（収縮）が各木の寄与を制御します（小さいほど多くの木が要るが汎化が良い、典型 0.01〜0.3）。

**XGBoost** は勾配ブースティング＋工学的最適化：正則化された目的（葉重みへの L1/L2）、2階近似、欠損値ネイティブ対応、列サブサンプリング、キャッシュ最適化。
**表データでは XGBoost / LightGBM が一貫してニューラルネットを上回ります。**

**スタッキング**：複数のベースモデルの予測をメタ学習器の特徴として使う。メタ学習器がどの入力でどのモデルを信頼するか学びます。
データリークを避けるため、ベースモデルの予測は訓練セット上の交差検証で生成します。

---

# 4. 使い分け

| 手法 | 減らす | 得意 | 注意 |
|---|---|---|---|
| バギング / ランダムフォレスト | バリアンス | ノイジーデータ、多特徴 | バイアスは減らない |
| AdaBoost | バイアス | クリーンデータ、単純な弱学習器 | 外れ値・ノイズに敏感 |
| 勾配ブースティング | バイアス | 表データ、競技 | 学習が遅い、調整なしで過学習 |
| XGBoost / LightGBM | 両方 | 本番の表 ML | ハイパラが多い |
| スタッキング | 両方 | 最後の1-2%精度 | 複雑、メタ学習器の過学習 |

**表データの本番スタック**：(1) LightGBM/XGBoost をデフォルトで、(2) n_estimators・learning_rate・max_depth を調整、(3) 最後の0.5%が必要なら3-5モデルのスタッキング、(4) 全体で交差検証。

---

# Build It — 自分の手で作る

## 決定切り株と AdaBoost

```python
import numpy as np

class DecisionStump:
    def fit(self, X, y, w):                          # y ∈ {-1, +1}, w=サンプル重み
        n, nf = X.shape
        best_err = float("inf")
        for f in range(nf):
            for thr in np.unique(X[:, f]):
                for pol in (1, -1):
                    pred = np.ones(n)
                    pred[pol * X[:, f] < pol * thr] = -1
                    err = w[pred != y].sum()
                    if err < best_err:
                        best_err = err
                        self.f, self.thr, self.pol = f, thr, pol

    def predict(self, X):
        pred = np.ones(X.shape[0])
        pred[self.pol * X[:, self.f] < self.pol * self.thr] = -1
        return pred

class AdaBoost:
    def __init__(self, n=50):
        self.n, self.stumps, self.alphas = n, [], []

    def fit(self, X, y):
        w = np.full(len(y), 1/len(y))
        for _ in range(self.n):
            s = DecisionStump(); s.fit(X, y, w)
            pred = s.predict(X)
            err = np.clip(w[pred != y].sum(), 1e-10, 1-1e-10)
            alpha = 0.5 * np.log((1-err)/err)        # 誤差小→重み大
            w *= np.exp(-alpha * y * pred); w /= w.sum()   # 誤分類の重みを上げる
            self.stumps.append(s); self.alphas.append(alpha)

    def predict(self, X):
        return np.sign(sum(a*s.predict(X) for a, s in zip(self.alphas, self.stumps)))
```

## 勾配ブースティング（残差に当てる）

```python
class GradientBoosting:
    def __init__(self, n=100, lr=0.1):
        self.n, self.lr, self.trees = n, lr, []

    def fit(self, X, y, fit_tree):
        self.init = y.mean()
        pred = np.full(len(y), self.init)
        for _ in range(self.n):
            residuals = y - pred                     # 二乗誤差の擬似残差
            tree = fit_tree(X, residuals)            # 残差に木を当てる
            pred += self.lr * tree.predict(X)
            self.trees.append(tree)

    def predict(self, X):
        return self.init + self.lr * sum(t.predict(X) for t in self.trees)
```

各木が前のアンサンブルの残差（誤り）に当てはまり、学習率で寄与を抑えます。

---

# Use It — scikit-learn / XGBoost

```python
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

X, y = load_iris(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=42)
rf = RandomForestClassifier(n_estimators=100).fit(X_tr, y_tr)   # バギング
gb = GradientBoostingClassifier().fit(X_tr, y_tr)               # ブースティング
print(rf.score(X_te, y_te), gb.score(X_te, y_te))

# 本番では XGBoost / LightGBM
# import xgboost as xgb; xgb.XGBClassifier().fit(X_tr, y_tr)
```

---

# AIとのつながり

| 概念 | どこで使われるか |
|---|---|
| バギング | ランダムフォレスト、バリアンス削減 |
| ブースティング | XGBoost/LightGBM、表データの本番 ML |
| AdaBoost | 顔検出（Viola-Jones）、弱学習器の組み合わせ |
| 勾配ブースティング | Kaggle 競技、ランキング学習 |
| スタッキング | 競技の最終追い込み |
| out-of-bag 誤差 | 無料の検証、ランダムフォレストの評価 |

---

# 演習

1. AdaBoost に各ラウンド後の訓練精度を記録し、推定器数に対しプロットせよ。いつ収束するか。
2. 回帰木にランダム特徴サブサンプリングを足してランダムフォレストを実装し、単一木とのバリアンス削減を比較せよ。
3. 勾配ブースティングに早期停止（検証損失が10ラウンド改善しなければ停止）を加え、実際に必要な木の数を見よ。
4. 3つのベースモデル（ロジスティック回帰・決定木・KNN）とメタ学習器でスタッキングを作り、5分割CVでメタ特徴を生成、各単独と比較せよ。
5. 同じデータで XGBoost をデフォルトで動かし、自作勾配ブースティングと精度・速度を比較せよ。

---

# 用語集

| 用語 | よく言われる説明 | 本当の意味 |
|---|---|---|
| バギング | 「ランダム部分集合で学習」 | ブートストラップ標本で学習し平均、バリアンスを減らす |
| ブースティング | 「難しい例に注目」 | 逐次的に学習し各々が前の誤りを訂正、バイアスを減らす |
| AdaBoost | 「データを再重み付け」 | サンプル重み更新によるブースティング。誤分類点の重みを上げる |
| 勾配ブースティング | 「残差に当てる」 | 損失の負の勾配に各新モデルを当てるブースティング |
| XGBoost | 「Kaggle の武器」 | 正則化・2階最適化・高速化を加えた勾配ブースティング |
| スタッキング | 「モデルの上のモデル」 | ベースモデルの予測をメタ学習器の入力特徴に |
| ランダムフォレスト | 「多数のランダム木」 | バギング＋各分割でランダム特徴サブサンプリング |
| アンサンブル多様性 | 「異なる誤りをする」 | 誤差が無相関でないとアンサンブルは個々を上回れない |
| out-of-bag 誤差 | 「無料の検証」 | ブートストラップに入らない約36.8%が hold-out なしの検証セットに |

---

# さらに学ぶ

- [Friedman: Greedy Function Approximation: A Gradient Boosting Machine (2001)](https://statweb.stanford.edu/~jhf/ftp/trebst.pdf) — 勾配ブースティング原論文
- [Chen & Guestrin: XGBoost (2016)](https://arxiv.org/abs/1603.02754) — XGBoost 論文
- [Wolpert: Stacked Generalization (1992)](https://www.sciencedirect.com/science/article/abs/pii/S0893608005800231) — スタッキング原論文
- [scikit-learn アンサンブル手法](https://scikit-learn.org/stable/modules/ensemble.html) — 実践リファレンス
