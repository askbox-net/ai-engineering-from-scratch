---
title: "特徴選択"
subtitle: "特徴は多い方が良いのではない。正しい特徴の方が良い"
author: "AI Engineering from Scratch — Phase 2 / Lesson 18"
lang: ja
---

# はじめに — 多い特徴は害になる

500 特徴があります。モデルの学習は遅く、絶えず過学習し、何を学んだか誰も説明できません。
性能向上を期待して特徴をさらに追加。**さらに悪化**。

これが**次元の呪い**の働きです。特徴数が増えると特徴空間の体積が爆発し、点が疎になり、点間距離が収束。
本物のパターンを見つけるのに指数的に多くのデータが必要になり、ノイズ特徴が信号特徴を埋もれさせ、過学習が既定状態になります。

**特徴選択は解毒剤**です。ノイズを剥がし、冗長性を除き、目的について実際に情報を持つ特徴だけ残す——
結果、より速い学習、より良い汎化、説明可能なモデル。
**目標は利用可能な情報を全部使うことではなく、正しい情報を使うこと**です。

ゴールは次の4つです。

- フィルタ法（分散しきい値・相互情報量・カイ二乗）とラッパー法（RFE・前進選択）をゼロから実装する
- 相互情報量が相関では捉えられない非線形な特徴-目的関係を捉える理由を説明する
- L1 正則化（埋め込み選択）と RFE（ラッパー選択）を比較し、計算量のトレードオフを評価する
- 複数手法を組み合わせた特徴選択パイプラインを作り、保留データで汎化改善を示す

---

# 1. 3つのカテゴリ

すべての特徴選択法はこの3つのいずれかです。

- **フィルタ法**：各特徴を統計量で独立にスコア。モデル不使用。高速だが特徴の相互作用を見逃す。
  例：分散しきい値、相互情報量、カイ二乗検定、相関フィルタ。
- **ラッパー法**：特徴部分集合を評価するためモデルを学習。モデル性能をスコアに使う。良い結果だが、モデルを何度も再学習するので高価。
  例：再帰的特徴除去（RFE）、前進選択、後退除去。
- **埋め込み法**：選択がモデル学習の一部として起こる。L1 正則化が重みを0に、決定木が有用な特徴で分割。
  例：L1/Lasso 正則化、木ベース重要度、Elastic Net。

| 手法 | 種類 | 速度 | 非線形 | 相互作用 |
|---|---|---|---|---|
| 分散しきい値 | フィルタ | 極速 | × | × |
| 相互情報量 | フィルタ | 速い | ○ | × |
| 相関フィルタ | フィルタ | 速い | × | × |
| RFE | ラッパー | 遅い | モデル次第 | ○ |
| L1 / Lasso | 埋め込み | 速い | ×（線形） | × |
| 木重要度 | 埋め込み | 中 | ○ | ○ |
| 順列重要度 | モデル非依存 | 遅い | ○ | ○ |

---

# 2. フィルタ法 — 統計量で独立にスコア

**分散しきい値**：特徴がサンプル間でほぼ変動しないなら情報を持ちません。1000中999で0の特徴は分散がほぼ0——どんなモデルもクラス区別に使えません。
しきい値（例 0.01）以下の特徴を削除。**他手法の前処理として無コストで明白に無用な特徴を除く**のに有用。
限界：高分散でも純粋ノイズなことはあり、これだけでは不十分です。

**相互情報量**：特徴 $X$ を知ることで目的 $Y$ の不確かさがどれだけ減るか。

$$
I(X; Y) = \sum_{x, y} p(x, y) \log\frac{p(x, y)}{p(x)\,p(y)}
$$

$X$ と $Y$ が独立なら $p(x,y) = p(x)p(y)$ で $I=0$。$X$ が $Y$ について語るほど高い。

**相関に対する鍵となる利点：非線形関係を捉える**。相関ゼロでも MI が高い（二次・周期的関係）ことがあります。
連続特徴はビン化が必要——ビン数が推定に影響（少なすぎ情報損失、多すぎノイズ）。$\sqrt{n}$ ビンか Sturges 則がよくある選択。

---

# 3. ラッパー法と埋め込み法

**再帰的特徴除去（RFE）**：モデル自身の特徴重要度を使って繰り返し剪定するラッパー法。

1. 全特徴でモデル学習
2. 重要度で順位付け（線形モデルは係数、木は不純度減少）
3. 最も重要度の低い特徴を除去
4. 目標数に達するまで繰り返す

RFE は**特徴の相互作用を考慮**します（全残り特徴を一緒に見るから）。1つ除くと他の重要度が変わる——フィルタ法より徹底的。
コスト：500特徴で目標10なら490回の学習。1ステップで複数除去（例 下位10%）で高速化可能。

**L1（Lasso）正則化**：損失に重みの絶対値の和を足します。

$$
\text{loss} = \text{error} + \alpha \sum_i |w_i|
$$

$\alpha$ が大きいほど多くの重みが**厳密に0**に。なぜ厳密に0か——L1 ペナルティが重み空間にダイヤ形の制約領域を作り、
最適解はその角（一部の重みが0）に着地する傾向（L2 は円形制約で重みが縮むだけで0にはなりにくい）。

**埋め込み選択**：モデルが学習中にどの特徴を無視するか学ぶ。**単一学習、相関特徴の処理（一つ選んで他を0に）、ほとんどの線形モデル実装に組み込み済み**。
限界：線形モデルのみ、非線形重要度を捉えられない。

**木ベース重要度**：決定木とアンサンブルは特徴を自然に順位付け。各分割の不純度減少を全木・全ノードで合計。
非線形関係と相互作用を自動的に扱う。**注意**：高カーディナリティ特徴に偏る（ランダム ID は全サンプルを完全分割するので「重要」に見える）——**順列重要度**で健全性チェック。

**順列重要度（モデル非依存）**：(1) ベースライン性能を測定、(2) 各特徴をランダムシャッフルし性能低下を測る。
低下が大きいほど重要。木のカーディナリティ偏りなし。遅い（特徴ごとに完全評価）。

---

# 4. 特徴重要度の例

合成データ（情報あり特徴 5、相関特徴 5、ノイズ特徴 10）に木ベース重要度を当てると、情報あり特徴が突出、ノイズはほぼ0：

```{=latex}
\begin{center}
\begin{tikzpicture}[scale=0.85, font=\scriptsize]
  \draw[->, gray!60] (0,0) -- (0,5.6);
  \draw[->, gray!60] (0,0) -- (6.0,0) node[right]{重要度};
  % 横棒グラフ: 上から下へ
  \foreach \i/\val/\name/\col in {
    1/5.4/info0/blue!70,
    2/4.6/info1/blue!70,
    3/3.6/info2/blue!70,
    4/3.2/info3/blue!70,
    5/2.8/info4/blue!70,
    6/1.5/corr0/blue!30,
    7/1.2/corr1/blue!30,
    8/0.9/corr2/blue!30,
    9/0.5/noise0/gray!50,
    10/0.4/noise1/gray!50,
    11/0.3/noise2/gray!50,
    12/0.2/noise3/gray!50} {
    \pgfmathsetmacro\y{5.5 - 0.4*\i}
    \filldraw[\col] (0,\y-0.13) rectangle (\val,\y+0.13);
    \node[font=\tiny, anchor=east] at (-0.1,\y) {\name};
  }
  \node[blue!60!black, font=\tiny] at (4.5,5.3) {情報あり（高）};
  \node[blue!40!black, font=\tiny] at (3.0,3.1) {相関（中）};
  \node[gray, font=\tiny] at (2.5,1.5) {ノイズ（低）};
\end{tikzpicture}
\end{center}
```

良い選択法は情報あり特徴を上位、ノイズを下位にランクします。

---

# Build It — 自分の手で作る

## 分散しきい値・相互情報量・L1 選択

```python
import numpy as np

def variance_threshold(X, threshold=0.01):
    return X.var(axis=0) > threshold                  # 真なら残す

def mutual_information(X, y, n_bins=10):
    n = len(y)
    mi = np.zeros(X.shape[1])
    y_vals, y_counts = np.unique(y, return_counts=True)
    p_y = y_counts / n
    for f in range(X.shape[1]):
        x = X[:, f]
        bins = np.linspace(x.min(), x.max(), n_bins + 1)
        binned = np.digitize(x, bins[1:-1])
        x_vals, x_counts = np.unique(binned, return_counts=True)
        p_x = dict(zip(x_vals, x_counts / n))
        for xv in x_vals:
            for yi, yv in enumerate(y_vals):
                p_xy = ((binned == xv) & (y == yv)).sum() / n
                if p_xy > 0:
                    mi[f] += p_xy * np.log(p_xy / (p_x[xv] * p_y[yi]))
    return mi

def soft_threshold(w, alpha):                          # L1 の鍵: 軟しきい値演算
    return np.sign(w) * np.maximum(np.abs(w) - alpha, 0)

def l1_logistic(X, y, alpha=0.1, lr=0.01, epochs=500):
    n_features = X.shape[1]
    w, b = np.zeros(n_features), 0.0
    for _ in range(epochs):
        pred = 1.0 / (1.0 + np.exp(-np.clip(X @ w + b, -500, 500)))
        err = pred - y
        w -= lr * (X.T @ err) / len(y)
        w = soft_threshold(w, lr * alpha)              # ペナルティで小さい重みを0に
        b -= lr * err.mean()
    return w, np.abs(w) > 1e-6                         # 非ゼロが選ばれた特徴
```

## RFE と順列重要度

```python
def rfe(X, y, n_keep=5, lr=0.1, epochs=100):
    remaining = list(range(X.shape[1]))
    while len(remaining) > n_keep:
        Xs = X[:, remaining]
        w, _ = l1_logistic(Xs, y, alpha=0.0, lr=lr, epochs=epochs)
        worst = int(np.argmin(np.abs(w)))              # 重要度最小を除外
        remaining.pop(worst)
    return remaining

def permutation_importance(model_score, X, y, rng=None):
    rng = rng or np.random.RandomState(42)
    baseline = model_score(X, y)
    imp = np.zeros(X.shape[1])
    for f in range(X.shape[1]):
        Xp = X.copy()
        Xp[:, f] = rng.permutation(Xp[:, f])           # その特徴だけシャッフル
        imp[f] = baseline - model_score(Xp, y)         # 性能低下が重要度
    return imp
```

---

# Use It — scikit-learn

```python
from sklearn.feature_selection import (
    VarianceThreshold, mutual_info_classif, RFE, SelectFromModel)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

# フィルタ
X1 = VarianceThreshold(threshold=0.01).fit_transform(X)
mi = mutual_info_classif(X, y)                         # 上位 k を取る

# ラッパー（RFE）
rfe = RFE(LogisticRegression(), n_features_to_select=10).fit(X, y)
X_rfe = rfe.transform(X)

# 埋め込み（L1 / 木）
lasso_sel = SelectFromModel(LogisticRegression(penalty="l1", solver="liblinear", C=1.0)).fit(X, y)
rf_imp = RandomForestClassifier(n_estimators=100).fit(X, y).feature_importances_
```

**選択フロー**：50未満なら分散しきい値＋相互情報量、50-500なら L1 か木重要度、500超なら分散＋MI フィルタ→生存者で RFE。
線形モデルなら L1、木なら木重要度＋順列重要度、その他なら RFE。
**最後に必ず**：選択前後でモデル性能を比較し、改善があれば採用、なければ全特徴のまま。

---

# AIとのつながり

| 概念 | どこで使われるか |
|---|---|
| L1 正則化 | Lasso、スパースモデル、特徴選択 |
| 相互情報量 | 非線形依存の検出、Lesson 09 とつながる |
| RFE | モデル駆動の選択、ラッパー法の代表 |
| 木重要度 | XGBoost・ランダムフォレストの解釈 |
| 順列重要度 | 信頼できる説明、モデル非依存 |
| 次元の呪い | 特徴選択の動機、次元削減（PCA）とつながる |

---

# 演習

1. **前進選択**：RFE の逆。0特徴から始め、各ステップで最も性能を向上させる特徴を加える。RFE と比較せよ。
2. **安定性選択**：L1 を50回（80%サブサンプル、$\alpha$ を少し変えて）走らせ、>80%で選ばれる「安定特徴」を識別。単一実行 L1 と比較。
3. **多重共線性検出**：相関行列を計算し、しきい値（0.9）以上のペアから1つ削除（MI 高い方を残す）。冗長特徴が消えるか確かめよ。
4. **特徴選択パイプライン**：分散しきい値→MI フィルタ→RFE を連結。単独 RFE と比較。速いか？同等の精度か？
5. **順列重要度をゼロから**：各特徴を10回シャッフルし F1 低下の平均で重要度を測る。木ベース重要度と比較し、不一致を相関特徴で説明せよ。

---

# 用語集

| 用語 | よく言われる説明 | 本当の意味 |
|---|---|---|
| フィルタ法 | 「特徴を独立にスコア」 | モデルを使わず統計量でランク付け |
| ラッパー法 | 「モデルで特徴を選ぶ」 | 部分集合を学習したモデルの性能で評価 |
| 埋め込み法 | 「学習中に選ぶ」 | L1 が重みを0に、木が有用な特徴で分割 |
| 相互情報量 | 「他方をどれだけ語るか」 | $X$ を知ることで $Y$ の不確かさが減る量。線形・非線形両方 |
| 再帰的特徴除去（RFE） | 「学習→順位→剪定→繰返し」 | モデル係数で最重要度の低い特徴を反復除去 |
| L1 / Lasso 正則化 | 「特徴を殺すペナルティ」 | 重みの絶対値和を罰し、無関係特徴を厳密に0に |
| 分散しきい値 | 「定数特徴を除く」 | 分散がしきい値以下の特徴を削除 |
| 特徴重要度 | 「どの特徴が効くか」 | 予測への寄与スコア。木は分割利得、線形は係数の大きさ |
| 順列重要度 | 「シャッフルして被害を測る」 | 特徴をシャッフルし性能低下で重要度を評価 |
| 次元の呪い | 「特徴過多、データ不足」 | 特徴空間の体積が指数的に増え、データが疎・距離が無意味に |

---

# さらに学ぶ

- [Guyon & Elisseeff (2003): An Introduction to Variable and Feature Selection](https://jmlr.org/papers/v3/guyon03a.html) — 特徴選択の基礎サーベイ
- [scikit-learn 特徴選択ガイド](https://scikit-learn.org/stable/modules/feature_selection.html) — フィルタ・ラッパー・埋め込みの実践リファレンス
- [Meinshausen & Buhlmann (2010): Stability Selection](https://arxiv.org/abs/0809.2932) — サブサンプリングで頑健な特徴選択
- [Strobl et al. (2007): Beware Default Random Forest Importances](https://bmcbioinformatics.biomedcentral.com/articles/10.1186/1471-2105-8-25) — 木重要度のカーディナリティ偏り
