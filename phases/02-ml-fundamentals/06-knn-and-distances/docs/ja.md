---
title: "k近傍法（KNN）と距離"
subtitle: "すべてを保存し、近傍を見て予測する。実際に機能する最も単純なアルゴリズム"
author: "AI Engineering from Scratch — Phase 2 / Lesson 06"
lang: ja
---

# はじめに — 近傍に投票させる

データセットがある。新しい点が来る。分類するか値を予測したい。
パラメータを学習する代わりに、新しい点に最も近い $K$ 個の訓練点を見つけ、**投票させます**。

これが **k近傍法（KNN）**。学習フェーズがなく、学習するパラメータも最小化する損失もありません。
訓練セット全体を保存し、予測時に距離を計算します。

単純すぎて機能しないように見えますが、小〜中規模データで驚くほど競争力があります。
そして現代 AI のいたる所に別名で現れます——ベクトル DB は埋め込みの KNN 検索、RAG は最近傍の文書チャンク検索、
推薦システムは類似ユーザー/アイテム探索。アルゴリズムは同じ、スケールとデータ構造が違うだけです。

ゴールは次の4つです。

- 設定可能な $K$ と距離重み付き投票で KNN 分類・回帰をゼロから実装する
- L1・L2・コサイン・Minkowski 距離を比較し、データ型に応じて選ぶ
- 次元の呪いを説明し、高次元で KNN が劣化することを示す
- 効率的な最近傍探索のための KD 木を作り、総当たりより優れる条件を分析する

---

# 1. KNN の仕組み

ラベル付き点のデータセットと新しいクエリ点に対し：

1. クエリから全訓練点への距離を計算
2. 距離でソート
3. 最も近い $K$ 個を取る
4. **分類**：$K$ 個の近傍で多数決。**回帰**：$K$ 個の値の（重み付き）平均

```{=latex}
\begin{center}
\begin{tikzpicture}[>=Stealth, scale=0.95, font=\scriptsize]
  % K=5 の円
  \draw[dashed, gray!70] (0,0) circle (1.7);
  \node[gray] at (1.35,1.35) {$K=5$};
  % クエリ点
  \filldraw[black] (0,0) circle (2.2pt);
  \node[font=\tiny] at (0,-0.35) {クエリ ?};
  % クラスA（赤丸）— 円内に3つ
  \filldraw[red!70] (0.6,0.5) circle (2pt);
  \filldraw[red!70] (-0.7,0.6) circle (2pt);
  \filldraw[red!70] (0.3,-1.0) circle (2pt);
  \filldraw[red!70] (2.6,1.4) circle (2pt);          % 円外
  % クラスB（青四角）— 円内に2つ
  \filldraw[blue!70] (-0.9,-0.6) rectangle ++(0.2,0.2);
  \filldraw[blue!70] (1.1,-0.7) rectangle ++(0.2,0.2);
  \filldraw[blue!70] (-2.3,0.8) rectangle ++(0.2,0.2);   % 円外
  \node[red!70!black, font=\tiny] at (3.0,0.0) {赤 3 : 青 2 → 赤に分類};
\end{tikzpicture}
\end{center}
```

これがアルゴリズムのすべて。フィットも勾配降下もエポックもありません。

---

# 2. K の選択と距離計量

$K$ は唯一のハイパーパラメータで、バイアス・バリアンストレードオフを制御します。

| $K$ | 挙動 |
|---|---|
| $K=1$ | 全点に従うギザギザ境界。訓練誤差0。高バリアンス。過学習 |
| 小さい $K$（3-5） | 局所構造に敏感。複雑な境界を捉える |
| 大きい $K$ | 滑らかな境界。ノイズに頑健。未学習しうる |
| $K=N$ | 全点で多数派クラスを予測。最大バイアス |

出発点は $K = \sqrt{N}$。二値分類では同点を避けるため奇数の $K$ を使います。

**距離計量**が「近い」の意味を定めます。

$$
\text{L2: } \sqrt{\textstyle\sum(a_i-b_i)^2}, \quad
\text{L1: } \textstyle\sum|a_i-b_i|, \quad
\text{コサイン: } 1 - \frac{a\cdot b}{\lVert a\rVert\lVert b\rVert}
$$

| データ型 | 最適な計量 | 理由 |
|---|---|---|
| 数値・スケール同じ | L2 | 既定、空間データ向け |
| 数値・外れ値あり | L1 | 頑健、大差を増幅しない |
| テキスト埋め込み | コサイン | 大きさはノイズ、方向が意味 |
| 高次元スパース | コサイン/L1 | L2 は次元の呪いに弱い |

**L2 を使う前に必ず特徴を標準化**します（距離が特徴の大きさに敏感）。

**重み付き KNN**：距離 0.1 の近傍は距離 5.0 より重要。各近傍を距離の逆数で重み付けします（$w_i = 1/(d_i + \epsilon)$）。

---

# 3. 次元の呪い

KNN は高次元で劣化します。これは漠然とした懸念ではなく数学的事実です。

- **距離が収束する**：次元が増えると、最大距離と最小距離の比が1に近づきます。すべての点が等しく「遠く」なり、「最近傍」が無意味に。

$$
d=2: \text{比は広く変動}, \quad d=100: \approx 1.01, \quad d=1000: \approx 1.001
$$

- **体積が爆発する**：固定割合の近傍を捉えるには、探索半径を空間の大部分に広げる必要がある。
- **隅が支配する**：高次元の単位超立方体では、体積のほとんどが隅に集中する。

実用上、KNN は約20〜50特徴までうまく動きます。それ以上は次元削減（PCA・UMAP）が必要です。

---

# 4. KD 木・遅延学習・回帰

**総当たり KNN** は全訓練点への距離を計算（$O(nd)$/クエリ）。大規模だと遅い。
**KD 木**は特徴軸に沿って空間を再帰分割し、低次元で $O(\log n)$ のクエリを実現します。
ただし高次元（$d > 20$）では総当たりの $O(n)$ に劣化します（バックトラックで枝を刈れなくなる）。
**Ball 木**は入れ子の超球で分割し、中程度の次元（〜50）で KD 木より良く働きます。

**遅延学習 vs 即時学習**：KNN は**遅延学習**——学習時に何もせず、予測時に全作業をします。
SVM・NN などの**即時学習**は学習時に重い計算でコンパクトなモデルを作り、予測は高速です。

| 観点 | 遅延（KNN） | 即時（SVM/NN） |
|---|---|---|
| 学習時間 | $O(1)$ 保存のみ | $O(n\cdot\text{epochs})$ |
| 予測時間 | $O(nd)$/クエリ | $O(d)$ |
| 新データ適応 | 即座に追加 | 再学習 |

**KNN 回帰**：多数決の代わりに $K$ 近傍の目的値を平均します。区分定数の予測を生み、
訓練データの範囲外を外挿できません（目的値が 0〜100 なら 200 は決して予測しない）。

---

# Build It — 自分の手で作る

## 距離関数と KNN

```python
import math

def l2(a, b):     return math.sqrt(sum((ai-bi)**2 for ai, bi in zip(a, b)))
def l1(a, b):     return sum(abs(ai-bi) for ai, bi in zip(a, b))
def cosine(a, b):
    dot = sum(ai*bi for ai, bi in zip(a, b))
    na = math.sqrt(sum(ai*ai for ai in a))
    nb = math.sqrt(sum(bi*bi for bi in b))
    return 1.0 - dot/(na*nb) if na and nb else 1.0

class KNN:
    def __init__(self, k=5, dist=l2, weighted=False, task="classification"):
        self.k, self.dist, self.weighted, self.task = k, dist, weighted, task

    def fit(self, X, y):                              # 遅延学習: 保存するだけ
        self.X, self.y = X, y
        return self

    def _predict_one(self, x):
        dists = sorted(((self.dist(x, xi), yi) for xi, yi in zip(self.X, self.y)))
        neighbors = dists[:self.k]                    # 最近傍 K 個
        if self.task == "classification":
            if self.weighted:
                votes = {}
                for d, yi in neighbors:
                    votes[yi] = votes.get(yi, 0) + 1/(d + 1e-9)   # 距離の逆数で重み
                return max(votes, key=votes.get)
            labels = [yi for _, yi in neighbors]
            return max(set(labels), key=labels.count) # 多数決
        return sum(yi for _, yi in neighbors) / self.k  # 回帰: 平均

    def predict(self, X):
        return [self._predict_one(x) for x in X]
```

## 特徴スケーリング（KNN に必須）

```python
def standardize(X):
    n, d = len(X), len(X[0])
    means = [sum(X[i][j] for i in range(n))/n for j in range(d)]
    stds = [max(1e-10, (sum((X[i][j]-means[j])**2 for i in range(n))/n)**0.5)
            for j in range(d)]
    return [[(X[i][j]-means[j])/stds[j] for j in range(d)] for i in range(n)]
```

特徴 0〜1000 が特徴 0〜1 を距離で圧倒しないよう、標準化してから KNN に渡します。

---

# Use It — scikit-learn / FAISS

```python
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

clf = Pipeline([("scaler", StandardScaler()),
                ("knn", KNeighborsClassifier(n_neighbors=5, metric="euclidean"))])
clf.fit(X_train, y_train)
print(f"精度: {clf.score(X_test, y_test):.3f}")
```

scikit-learn は低次元・大規模なら自動で KD 木/Ball 木を使い、高次元では総当たりに戻ります。
数百万ベクトルの大規模最近傍探索には FAISS・Annoy・ベクトル DB（HNSW など）を使います。

```python
import faiss
index = faiss.IndexFlatL2(dim)
index.add(embeddings)
distances, indices = index.search(query_vectors, k=5)
```

---

# AIとのつながり

| 概念 | どこで使われるか |
|---|---|
| KNN 検索 | ベクトル DB、RAG、推薦システム |
| 距離計量 | 埋め込み検索（コサイン）、Lesson 14 |
| 次元の呪い | 次元削減の動機、埋め込み設計 |
| 近似最近傍（HNSW） | 大規模類似検索 |
| 遅延学習 | オンライン追加、ノンパラメトリック手法 |
| Voronoi 境界 | K=1 KNN の決定境界 |

---

# 演習

1. 3クラスの 2D データで K=1/5/15/N の決定境界をプロットし、過学習→未学習の遷移を観察せよ。
2. 2〜500 次元で最大/最小ペア距離比を計算し、次元の呪いを可視化せよ。
3. テキスト分類（TF-IDF）で L1/L2/コサインを比較し、なぜコサインが勝つか説明せよ。
4. KD 木を実装し、1k/10k/100k 点・2D/10D/50D で総当たりとクエリ時間を比較せよ。
5. 重み付き KNN 回帰を $y=\sin(x)+\varepsilon$ に当て、K=3/10/30 で重み付き/なしの滑らかさを比較せよ。

---

# 用語集

| 用語 | 本当の意味 |
|---|---|
| k近傍法 | クエリに最も近い $K$ 個の訓練点で予測するノンパラメトリック手法 |
| 遅延学習 | 学習時に計算せず、予測時に全作業をする。KNN が代表 |
| 即時学習 | 学習時にコンパクトなモデルを作る。多くの ML 手法 |
| 次元の呪い | 高次元で距離が収束し近傍が空間の大部分を覆い、KNN が無効になる |
| KD 木 | 特徴軸に沿って空間を再帰分割する二分木。低次元で $O(\log n)$ |
| Ball 木 | 入れ子の超球の木。中程度の次元（〜50）で KD 木より良い |
| 重み付き KNN | 近傍を距離の逆数で重み付け。近い近傍ほど影響大 |
| 特徴スケーリング | 距離ベース手法に必須の正規化 |
| 多数決 | $K$ 近傍で最も多いクラスに分類 |
| 近似最近傍 | HNSW/LSH/IVF。厳密探索より高速に近い点を見つける |
| Voronoi 図 | 各領域が最も近い訓練点を含む空間分割。K=1 KNN の境界 |

---

# さらに学ぶ

- [Cover & Hart: Nearest Neighbor Pattern Classification (1967)](https://ieeexplore.ieee.org/document/1053964) — KNN 原論文（誤差がベイズ最適の高々2倍と証明）
- [Friedman, Bentley, Finkel (1977): KD-tree](https://dl.acm.org/doi/10.1145/355744.355745) — KD 木原論文
- [Beyer et al. (1999): When Is "Nearest Neighbor" Meaningful?](https://link.springer.com/chapter/10.1007/3-540-49257-7_15) — 次元の呪いの形式的分析
- [scikit-learn 近傍法](https://scikit-learn.org/stable/modules/neighbors.html) — アルゴリズム選択つき実践ガイド
- [FAISS](https://github.com/facebookresearch/faiss) — 10億規模の近似最近傍探索
