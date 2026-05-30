---
title: "次元削減"
subtitle: "高次元データには構造がある。正しい角度から見れば、それが見つかる"
author: "AI Engineering from Scratch — Phase 1 / Lesson 10"
lang: ja
---

# はじめに — 784次元の中の小さな構造

サンプルあたり784個の特徴を持つデータセットがあるとします。手書き数字のピクセル値かもしれません。
784次元は可視化できず、プロットもできず、頭で思い描くことすらできません。

しかし、その784特徴の**ほとんどは冗長**です。本当の情報は、ずっと小さな「面」の上に乗っています。
手書きの「7」を表すのに784個の独立した数は要りません。
必要なのは数個——線の角度、横棒の長さ、傾き具合。残りはノイズです。

**次元削減**は、その小さな面を見つけます。784次元のデータを、
重要な構造を保ったまま 2・10・50 次元に圧縮します。

ゴールは次の4つです。

- PCA をゼロから実装する：データの中心化、共分散行列、固有値分解、射影
- 寄与率（explained variance ratio）とエルボー法で主成分の数を選ぶ
- PCA・t-SNE・UMAP を比較し、それぞれのトレードオフを説明する
- RBF カーネルのカーネル PCA で、標準 PCA では扱えない非線形構造を分離する

---

# 1. 次元の呪い

高次元空間は直感に反します。次元が増えると3つのことが壊れます。

| 現象 | 何が起こるか |
|---|---|
| 距離が無意味になる | ランダムな2点間の距離が、どのペアもほぼ同じ値に収束。最近傍探索が機能しなくなる |
| 体積が隅に集中する | $d$ 次元の単位超立方体は $2^d$ 個の隅を持ち、ほぼ全体積が中心から遠い隅に集まる |
| 必要データが指数的に増える | 同じサンプル密度を保つには、2D→20D で $10^{18}$ 倍のデータが要る |

次元削減は、データ密度を扱える水準に戻します。

---

# 2. PCA — 重要な方向を見つける

**主成分分析（PCA）**は、データが最も大きく変動する軸を見つけます。
座標系を回転させ、第1軸が最大の分散を、第2軸が次の分散を捉えるようにします。

アルゴリズムは5ステップ：

1. **中心化** — 各特徴から平均を引く
2. **共分散行列** — 特徴がどう一緒に動くか
3. **固有値分解** — 主要な方向を見つける
4. **固有値で並べ替え** — 分散が大きい順
5. **射影** — 上位 $k$ 個の固有ベクトルを残し、残りを捨てる

なぜ固有値分解か？ 共分散行列は対称で半正定値。その固有ベクトルは特徴空間の直交方向で、
固有値が各方向の分散量を教えます。最大固有値の固有ベクトルが、最大分散の方向を指します。

斜めに広がったデータ雲を考えてみましょう。PCA は座標系を回し、
**PC1 を最大分散の方向（長く伸びた方向）**に、**PC2 を最小分散の方向（細い方向）**に合わせます。
PC2 を捨てれば、ほとんど情報を失わずに2次元から1次元へ削減できます。

```{=latex}
\begin{center}
\begin{tikzpicture}[>=Stealth, scale=1.0]
  \draw[->, gray!50] (-2.6,0) -- (2.8,0) node[right, font=\scriptsize]{$x$};
  \draw[->, gray!50] (0,-2) -- (0,2.3) node[above, font=\scriptsize]{$y$};
  % 斜めに広がるデータ雲（傾いた楕円）
  \begin{scope}[rotate=30]
    \draw[blue!40, fill=blue!10] (0,0) ellipse (2.1 and 0.7);
    \foreach \p in {(-1.6,0.2),(-1.0,-0.3),(-0.5,0.25),(0.1,-0.1),(0.6,0.2),(1.2,-0.25),(1.7,0.1),(-1.3,-0.1),(0.9,0.3),(0.3,0.15)}
      \filldraw[blue!70] \p circle (1.2pt);
  \end{scope}
  % PC1（長軸方向, 30度）と PC2（短軸方向, 120度）
  \draw[->, very thick, red]   (0,0) -- (30:2.0) node[above right]{PC1（最大分散）};
  \draw[->, very thick, orange](0,0) -- (120:1.0) node[above left]{PC2};
\end{tikzpicture}
\end{center}
```

---

# 3. 寄与率（explained variance ratio）

各主成分は全分散の一部を捉えます。**寄与率**がその割合です。

| 成分 | 固有値 | 寄与率 | 累積 |
|---|---|---|---|
| PC1 | 4.73 | 0.473 | 0.473 |
| PC2 | 2.51 | 0.251 | 0.724 |
| PC3 | 1.12 | 0.112 | 0.836 |
| PC4 | 0.89 | 0.089 | 0.925 |

$$
\text{寄与率}_k = \frac{\lambda_k}{\sum_i \lambda_i}
$$

累積寄与率が 0.95 に達したら、それだけの成分で情報の95%を捉えています。残りはほぼノイズです。

## 成分数の選び方

1. **しきい値** — 分散の90〜95%を説明する数を残す
2. **エルボー法** — 成分ごとの寄与率をプロットし、急に落ちる「肘」を探す
3. **下流性能** — PCA を前処理に使い、$k$ を変えてモデル精度が頭打ちになる点を選ぶ

---

# 4. t-SNE と UMAP — 近傍を保つ

PCA は線形ですが、データが非線形な多様体（manifold）上にあると限界があります。
**t-SNE** と **UMAP** は、高次元の「近さ」を保ったまま2Dへ写す非線形手法です。

- **t-SNE**：元空間で点ペアの距離から確率分布を作り（近い点は高確率）、
  同じ分布が成り立つ2D配置を探す。クラスタ内の構造は良いが、**クラスタ間の距離は無意味**。確率的で遅い（$O(n^2)$）。
- **UMAP**：近似最近傍グラフを使い、t-SNE より速く、**大域構造をより良く保つ**。

## 使い分け

| 手法 | 用途 | 保つもの | 速さ |
|---|---|---|---|
| PCA | 前処理・圧縮 | 大域的な分散 | 速い（数百万サンプル可） |
| t-SNE | 論文品質の2Dプロット | 局所的な近傍 | 遅い（< 1万が理想） |
| UMAP | 大規模の2D可視化 | 局所＋一部の大域構造 | 中（数百万可） |

**経験則**：前処理・圧縮には PCA、2Dで構造を可視化したいときは t-SNE か UMAP。

---

# 5. カーネル PCA

標準 PCA は線形部分空間しか見つけません。同心円のような非線形データは、どんな直線でも分離できません。
**カーネル PCA** は、カーネル関数が誘導する高次元特徴空間で PCA を行います
（座標を明示的に計算しない「カーネルトリック」——SVM と同じ発想）。

| カーネル | 式 | 適する対象 |
|---|---|---|
| RBF（ガウス） | $\exp(-\gamma\lVert x-y\rVert^2)$ | 多くの非線形データ、滑らかな多様体 |
| 多項式 | $(x\cdot y + c)^d$ | 多項式関係 |
| シグモイド | $\tanh(\alpha\,x\cdot y + c)$ | ニューラルネット的な写像 |

古典例は同心円。標準 PCA は両方を同じ直線に潰してしまいますが、
RBF カーネル PCA は内側と外側の円を別領域へ写し、線形分離可能にします。

---

# 6. 再構成誤差

784次元を50次元に圧縮した。何を失ったか？ **再構成誤差**で測れます。

1. $k$ 次元へ射影：$X_{\text{reduced}} = X W_k$
2. 復元：$\hat{X} = X_{\text{reduced}} W_k^\top$
3. MSE を計算：$\text{mean}\bigl((X - \hat{X})^2\bigr)$

PCA では、再構成誤差は寄与率ときれいな関係を持ちます。

$$
\text{失う割合} = \frac{\sum_{\text{捨てた}} \lambda_i}{\sum_{\text{全体}} \lambda_i}
$$

再構成誤差は異常検知にも使えます——誤差が大きいサンプルは、学習した部分空間に合わない外れ値です。

---

# Build It — PCA をゼロから

```python
import numpy as np

class PCA:
    def __init__(self, n_components):
        self.n_components = n_components
        self.components = None
        self.mean = None
        self.explained_variance_ratio_ = None

    def fit(self, X):
        self.mean = np.mean(X, axis=0)
        X_centered = X - self.mean                       # 1. 中心化
        cov = np.cov(X_centered, rowvar=False)           # 2. 共分散行列
        eigenvalues, eigenvectors = np.linalg.eigh(cov)  # 3. 固有値分解
        idx = np.argsort(eigenvalues)[::-1]              # 4. 固有値で並べ替え
        eigenvalues, eigenvectors = eigenvalues[idx], eigenvectors[:, idx]
        self.components = eigenvectors[:, :self.n_components].T
        self.explained_variance_ratio_ = eigenvalues[:self.n_components] / np.sum(eigenvalues)
        return self

    def transform(self, X):
        return (X - self.mean) @ self.components.T       # 5. 射影

    def fit_transform(self, X):
        return self.fit(X).transform(X)
```

`np.linalg.eigh`（対称行列用）が、Lesson 03 で学んだ固有値分解そのものを担っている点に注目してください。
共分散行列が対称・半正定値なので、固有ベクトルは必ず直交します。

```python
np.random.seed(42)
t = np.random.uniform(0, 2 * np.pi, 500)
X = np.column_stack([3*np.cos(t), 3*np.sin(t), 0.5*np.cos(t) + 0.3*np.sin(t)])  # 3D
X = X + np.random.normal(0, 0.1, X.shape)

pca = PCA(n_components=2)
X_reduced = pca.fit_transform(X)
print(X.shape, "->", X_reduced.shape)               # (500, 3) -> (500, 2)
print(pca.explained_variance_ratio_)                # 上位2成分の寄与率
```

---

# Use It — scikit-learn

```python
from sklearn.decomposition import PCA as SklearnPCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# PCA を分類器の前処理に使い、成分数 k を変えて精度を見る
for k in [10, 30, 50, 100, 200]:
    pca_k = SklearnPCA(n_components=k)
    X_tr = pca_k.fit_transform(X_train)
    X_te = pca_k.transform(X_test)
    clf = LogisticRegression(max_iter=1000).fit(X_tr, y_train)
    acc = accuracy_score(y_test, clf.predict(X_te))
    print(f"k={k:>3d}  精度={acc:.4f}  分散={sum(pca_k.explained_variance_ratio_):.4f}")
```

性能は784次元よりずっと手前で頭打ちになります。その頭打ちの点が運用ポイントです。

---

# AIとのつながり

| 概念 | どこで使われるか |
|---|---|
| PCA | 前処理・圧縮、白色化、ノイズ除去 |
| 固有値分解 | PCA の中核（Lesson 03 とつながる） |
| t-SNE / UMAP | 埋め込みの可視化、クラスタ構造の理解 |
| カーネル PCA | 非線形多様体の分離 |
| 再構成誤差 | 成分数の選択、PCA ベースの異常検知 |
| 多様体仮説 | 表現学習、オートエンコーダ |

---

# 演習

1. `inverse_transform` をサポートするよう PCA を拡張せよ。10, 50, 200 成分で MNIST を復元し、再構成誤差を比較。
2. 同じ MNIST 部分集合で t-SNE をパープレキシティ 5, 30, 100 で実行。出力がどう変わるか、なぜか。
3. 50特徴のうち情報を持つのが5つだけのデータ（`make_classification`）に PCA を適用し、
   寄与率曲線が「実効5次元」を正しく示すか確認せよ。

---

# 用語集

| 用語 | よく言われる説明 | 本当の意味 |
|---|---|---|
| 次元の呪い | 「特徴が多すぎ」 | 距離・体積・密度が直感に反する。補うには指数的にデータが要る |
| PCA | 「次元を減らす」 | 座標系を最大分散の方向に回し、低分散の軸を捨てる |
| 主成分 | 「重要な方向」 | 共分散行列の固有ベクトル。データが最も変動する方向 |
| 寄与率 | 「その成分の情報量」 | 1つの主成分が捉える全分散の割合 |
| 共分散行列 | 「特徴の相関」 | 成分 $(i,j)$ が特徴 $i, j$ の連動を測る対称行列 |
| t-SNE | 「あのクラスタ図」 | 近傍確率を保って2Dへ写す非線形手法。可視化向け、前処理には不向き |
| UMAP | 「速い t-SNE」 | トポロジーに基づく非線形手法。局所＋一部の大域構造を保つ |
| パープレキシティ | 「t-SNE のつまみ」 | 各点が考慮する実効的な近傍数 |
| 多様体 | 「データが乗る面」 | 高次元に埋め込まれた低次元の面（紙を3Dで丸めたら2D多様体） |

---

# さらに学ぶ

- [A Tutorial on Principal Component Analysis (Shlens)](https://arxiv.org/abs/1404.1100) — PCA を一から導く明快な解説
- [How to Use t-SNE Effectively (Distill)](https://distill.pub/2016/misread-tsne/) — t-SNE の落とし穴とパラメータ選択
- [UMAP documentation](https://umap-learn.readthedocs.io/) — 理論と実践ガイド
