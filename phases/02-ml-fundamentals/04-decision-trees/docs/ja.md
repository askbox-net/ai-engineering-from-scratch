---
title: "決定木とランダムフォレスト"
subtitle: "決定木はただのフローチャート。だが、その森は ML で最も強力な道具の一つになる"
author: "AI Engineering from Scratch — Phase 2 / Lesson 04"
lang: ja
---

# はじめに — 表データではツリーが強い

表形式データ（行＝サンプル、列＝特徴、予測したい目的列）があります。ニューラルネットを投げてもよいですが、
**表データではツリー系モデル（決定木・ランダムフォレスト・勾配ブースティング木）が深層学習を一貫して上回ります**。
構造化データの Kaggle は Transformer ではなく XGBoost・LightGBM が支配します。

なぜか。ツリーは混合型特徴（数値＋カテゴリ）を前処理なしで扱い、非線形関係を特徴量エンジニアリングなしで捉え、
解釈可能（なぜその予測かを木を見れば分かる）です。多数の木を平均するランダムフォレストは過学習に強い。

ゴールは次の4つです。

- Gini 不純度・エントロピー・情報利得を計算し、最適な分割を見つける
- 事前剪定（最大深さ・最小サンプル数）つきの決定木分類器をゼロから作る
- ブートストラップ標本と特徴ランダム化でランダムフォレストを構築し、なぜ分散が減るか説明する
- MDI 特徴重要度と置換重要度を比較し、MDI が偏る場合を見分ける

---

# 1. 決定木とは

決定木は、一連の Yes/No の問いで特徴空間を矩形領域に分割します。
各内部ノードが特徴をしきい値と比較、各葉が予測を出します。新しい点は根から枝をたどって葉に至ります。

```{=latex}
\begin{center}
\begin{tikzpicture}[>=Stealth, scale=1.0, font=\scriptsize,
  tn/.style={draw, rounded corners, fill=blue!10, minimum size=7mm, inner sep=3pt},
  leaf/.style={draw, fill=green!12, minimum size=6mm, inner sep=3pt}]
  \node[tn] (root) at (0,3) {年齢 $<$ 30?};
  \node[tn] (l) at (-2.2,1.5) {収入 $>$ 50k?};
  \node[tn] (r) at (2.2,1.5) {信用 $>$ 700?};
  \node[leaf] (ll) at (-3.3,0) {承認};
  \node[leaf] (lr) at (-1.1,0) {却下};
  \node[leaf] (rl) at (1.1,0) {承認};
  \node[leaf] (rr) at (3.3,0) {却下};
  \draw[->] (root) -- (l) node[midway, above left, font=\tiny]{Yes};
  \draw[->] (root) -- (r) node[midway, above right, font=\tiny]{No};
  \draw[->] (l) -- (ll) node[midway, left, font=\tiny]{Yes};
  \draw[->] (l) -- (lr) node[midway, right, font=\tiny]{No};
  \draw[->] (r) -- (rl) node[midway, left, font=\tiny]{Yes};
  \draw[->] (r) -- (rr) node[midway, right, font=\tiny]{No};
\end{tikzpicture}
\end{center}
```

木は上から下へ、各ノードで「データを最もよく分ける特徴としきい値」を選んで構築されます。「最良」は**分割基準**で定義します。

---

# 2. 分割基準 — 不純度を測る

各ノードで、子ノードができるだけ「純粋」（ほぼ1クラス）になるよう分割したい。

**Gini 不純度**は、ノードのクラス分布でランダムにラベル付けしたとき誤分類する確率です。

$$
\text{Gini}(S) = 1 - \sum_k p_k^2
$$

純粋なノードで 0、二値50/50で 0.5。例：6猫4犬なら $1 - (0.6^2 + 0.4^2) = 0.48$。

**エントロピー**はノードの情報量（無秩序）です（Phase 1 Lesson 09）。

$$
\text{Entropy}(S) = -\sum_k p_k \log_2 p_k
$$

純粋で 0、二値50/50で 1.0。**情報利得**は分割後の不純度の減少です。

$$
IG = \text{Impurity}(S) - \Bigl[\tfrac{n_L}{n}\text{Impurity}(S_L) + \tfrac{n_R}{n}\text{Impurity}(S_R)\Bigr]
$$

貪欲アルゴリズム：各ノードで全特徴・全しきい値を試し、情報利得を最大化する組を選ぶ。
大域最適な木を見つけるのは NP 困難ですが、貪欲分割は実用上うまく働きます。

---

# 3. 停止条件と回帰木

停止条件がなければ、木は各葉が純粋（1サンプル）になるまで成長し、訓練データを完全暗記して汎化に失敗します。

- **事前剪定（pre-pruning）**：最大深さ・最小サンプル数・最小情報利得・最大葉数で早期に止める。単純で速い。
- **事後剪定（post-pruning）**：完全な木を育ててから刈る。コスト複雑度剪定（sklearn）が代表。しばしばより良い木を生む。

**回帰木**では、葉の予測はその葉の目的値の平均、分割基準は**分散削減**（情報利得の回帰版）になります。

$$
VR = \text{Var}(S) - \Bigl[\tfrac{n_L}{n}\text{Var}(S_L) + \tfrac{n_R}{n}\text{Var}(S_R)\Bigr]
$$

---

# 4. ランダムフォレスト — アンサンブルの力

単一の決定木は**高分散**です（データの小変化で全く別の木になる）。ランダムフォレストは多数の木を平均してこれを直します。
木を多様にする2つのランダム性：

- **バギング（ブートストラップ集約）**：各木を**復元抽出**した標本で学習。各標本に元データの約63%が現れる（残りは out-of-bag で検証に使える）。
- **特徴ランダム化**：各分割で特徴のランダムな部分集合のみ考慮（分類で $\sqrt{n}$、回帰で $n/3$）。全木が同じ支配的特徴で分割するのを防ぐ。

**鍵となる洞察：脱相関した多数の木を平均すると、バイアスを増やさず分散を減らせる。** 個々の木は平凡でも、アンサンブルは強力です。

## 特徴重要度

- **MDI（平均不純度減少）**：各特徴が全木・全ノードでもたらす不純度減少の総和。学習中に計算でき高速だが、高カーディナリティ特徴に偏る。
- **置換重要度**：1つの特徴の値をシャッフルして精度低下を測る。より信頼できるが遅い。

## ツリー vs ニューラルネット

| 要因 | ツリー | ニューラルネット |
|---|---|---|
| 混合型（数値＋カテゴリ） | ネイティブ対応 | エンコード必要 |
| 小データ（< 1万行） | うまく動く | 過学習 |
| 解釈可能性 | 完全に透明 | ブラックボックス |
| 学習時間 | 数分 | 数時間 |

NN は空間・系列構造（画像・テキスト・音声）で勝ちます。平らな特徴表ではツリーが既定です。

---

# Build It — 自分の手で作る

## Gini・エントロピー・情報利得

```python
import math

def gini(labels):
    n = len(labels)
    if n == 0: return 0.0
    counts = {}
    for l in labels:
        counts[l] = counts.get(l, 0) + 1
    return 1.0 - sum((c/n)**2 for c in counts.values())

def entropy(labels):
    n = len(labels)
    if n == 0: return 0.0
    counts = {}
    for l in labels:
        counts[l] = counts.get(l, 0) + 1
    return -sum((c/n)*math.log2(c/n) for c in counts.values() if c)

def information_gain(parent, left, right, measure=gini):
    n = len(parent)
    if not left or not right: return 0.0
    child = len(left)/n * measure(left) + len(right)/n * measure(right)
    return measure(parent) - child

print(gini([1,1,1,1,1,1,0,0,0,0]))         # 0.48（6 vs 4）
```

## 決定木とランダムフォレスト（骨格）

```python
import random

def best_split(X, y):
    best_gain, best = 0.0, None
    for j in range(len(X[0])):
        values = sorted(set(row[j] for row in X))
        for a, b in zip(values, values[1:]):
            thr = (a + b) / 2
            left  = [y[i] for i in range(len(X)) if X[i][j] <= thr]
            right = [y[i] for i in range(len(X)) if X[i][j] >  thr]
            gain = information_gain(y, left, right)
            if gain > best_gain:
                best_gain, best = gain, (j, thr)         # 最良の (特徴, しきい値)
    return best

class RandomForest:
    def __init__(self, n_trees=100, max_features="sqrt"):
        self.n_trees, self.max_features, self.trees = n_trees, max_features, []

    def fit(self, X, y, build_tree):
        n = len(X)
        for _ in range(self.n_trees):
            idx = [random.randint(0, n-1) for _ in range(n)]   # ブートストラップ標本
            self.trees.append(build_tree([X[i] for i in idx], [y[i] for i in idx]))

    def predict(self, X):                                       # 多数決
        all_preds = [tree(X) for tree in self.trees]
        return [max(set(col), key=col.count) for col in zip(*all_preds)]
```

各木はブートストラップ標本＋ランダム特徴部分集合で育ち、多数決で集約します。

---

# Use It — scikit-learn

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

X, y = load_iris(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=42)
rf = RandomForestClassifier(n_estimators=100, random_state=42).fit(X_tr, y_tr)
print(f"精度: {rf.score(X_te, y_te):.3f}")
print(f"特徴重要度: {rf.feature_importances_.round(3)}")
```

実務では勾配ブースティング木（XGBoost・LightGBM・CatBoost）がしばしばより強い（木を逐次的に、前の誤りを直しながら育てる）。
ただしランダムフォレストは設定を誤りにくく、ほぼ調整不要です。

---

# AIとのつながり

| 概念 | どこで使われるか |
|---|---|
| Gini・エントロピー・情報利得 | 決定木の分割、特徴選択 |
| 決定木 | 解釈可能なモデル、ルール抽出 |
| バギング・ランダムフォレスト | 表データの強力なベースライン |
| 勾配ブースティング | Kaggle 支配（XGBoost/LightGBM） |
| 特徴重要度 | 特徴選択、モデル説明 |
| 分散削減 | アンサンブルの理論的根拠 |

---

# 演習

1. 3クラスの2Dデータで決定木を学習し、max_depth=2 と 10 の矩形決定境界を比較せよ。
2. 回帰木の分散削減分割を実装し、$y = \sin(x) + \varepsilon$（$\varepsilon$ はノイズ）に当てて区分定数予測を真の曲線と比較せよ。
3. 木の数 1/5/10/50/200 でランダムフォレストを作り、訓練・テスト精度を木の数に対しプロットせよ（過学習に強いことを観察）。
4. Gini とエントロピーを5データセットで比較し、ほぼ同じ結果になる理由を説明せよ。
5. 置換重要度を実装し、高カーディナリティなノイズ特徴で MDI と比較せよ（MDI はノイズを高く評価する）。

---

# 用語集

| 用語 | よく言われる説明 | 本当の意味 |
|---|---|---|
| 決定木 | 「予測のフローチャート」 | if/else 分割で特徴空間を矩形領域に分割するモデル |
| Gini 不純度 | 「ノードの混ざり具合」 | ランダムサンプルを誤分類する確率。0=純粋、二値で0.5が最大 |
| エントロピー | 「ノードの無秩序」 | ノードの情報量。0=純粋、二値で1.0が最大 |
| 情報利得 | 「分割の良さ」 | 分割後の不純度の減少。貪欲な分割基準 |
| 事前剪定 | 「早めに止める」 | 最大深さ・最小サンプルで成長を早期に止める |
| 事後剪定 | 「後で刈る」 | 完全な木を育ててから検証性能の上がらない部分木を削る |
| バギング | 「ランダム部分集合で学習」 | 復元抽出した標本で各モデルを学習 |
| ランダムフォレスト | 「木の集まり」 | ブートストラップ＋ランダム特徴部分集合の決定木アンサンブル |
| MDI 特徴重要度 | 「どの特徴が効くか」 | 各特徴の不純度減少の総和。高速だがノイズに偏る |
| 置換重要度 | 「シャッフルして確認」 | 特徴をシャッフルしたときの精度低下。より信頼できる |
| 分散削減 | 「情報利得の回帰版」 | 目的の分散を最も減らす分割を選ぶ |

---

# さらに学ぶ

- [Breiman: Random Forests (2001)](https://link.springer.com/article/10.1023/A:1010933404324) — ランダムフォレスト原論文
- [Grinsztajn et al. (2022): Why tree-based models outperform deep learning on tabular data](https://arxiv.org/abs/2207.08815) — 表データでのツリー vs NN
- [scikit-learn 決定木](https://scikit-learn.org/stable/modules/tree.html) — 可視化ツール付き実践ガイド
- [XGBoost (Chen & Guestrin, 2016)](https://arxiv.org/abs/1603.02754) — Kaggle を支配する勾配ブースティング
