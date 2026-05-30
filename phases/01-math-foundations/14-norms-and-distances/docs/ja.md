---
title: "ノルムと距離"
subtitle: "距離関数が「似ている」の意味を決める。選び間違えると、下流のすべてが壊れる"
author: "AI Engineering from Scratch — Phase 1 / Lesson 14"
lang: ja
---

# はじめに — 「近さ」は距離関数で決まる

2つのベクトルがあります。単語埋め込みかもしれない、ユーザープロファイルかもしれない、ピクセル列かもしれない。
知りたいのは——**どれくらい近いか？**

答えは、どの距離関数を選ぶかに完全に依存します。
2つのデータ点は、ある計量では最近傍、別の計量では遠く離れていることがあります。
KNN・推薦エンジン・ベクトルDB・クラスタリング・損失関数——すべてこの選択に依存します。

**普遍的に最良の距離はありません。** L2 は空間データ、コサインは NLP、Jaccard は集合、
編集距離は文字列、マハラノビスは相関、Wasserstein は確率質量の移動。それぞれが「似ている」の異なる仮定を符号化します。

ゴールは次の4つです。

- L1・L2・コサイン・マハラノビス・Jaccard・編集距離をゼロから実装する
- タスクに適した距離計量を選び、なぜ他が失敗するか説明する
- L1/L2 ノルムを LASSO/Ridge 正則化とその幾何学的制約領域に結びつける
- 同じデータが計量によって異なる最近傍を生むことを示す

---

# 1. ノルム — ベクトルの大きさ

ノルムはベクトルの「大きさ」を測ります。2ベクトル間のどんな距離も、差のノルムで書けます：$d(a,b) = \lVert a - b\rVert$。
つまり**ノルムを理解すれば距離を理解したことになります。**

## L1 ノルム（マンハッタン距離）

各成分の絶対値の和。碁盤の目を軸沿いに歩く距離（斜めなし）です。

$$
\lVert x\rVert_1 = |x_1| + |x_2| + \cdots + |x_n|
$$

$A=(1,1), B=(4,5)$ なら $|4-1|+|5-1| = 7$。**用途**：高次元スパースデータ、外れ値に頑健、特徴選択（L1正則化はスパース性を促す）。

## L2 ノルム（ユークリッド距離）

直線距離。$n$ 次元のピタゴラス。

$$
\lVert x\rVert_2 = \sqrt{x_1^2 + x_2^2 + \cdots + x_n^2}
$$

同じ $A, B$ なら $\sqrt{3^2+4^2} = 5$。**用途**：低〜中次元の連続データ、特徴のスケールが揃っているとき、画像のピクセル類似度。

| 損失 | 距離 | 性質 |
|---|---|---|
| MAE | L1: $\lvert y - \hat y\rvert$ | 線形ペナルティ、外れ値に頑健 |
| MSE | L2²: $(y - \hat y)^2$ | 二次ペナルティ、外れ値に敏感 |

---

# 2. Lp ノルムの一般族と単位球

L1・L2 は **Lp ノルム**の特殊例です。

$$
\lVert x\rVert_p = \left(|x_1|^p + |x_2|^p + \cdots + |x_n|^p\right)^{1/p}
$$

$p$ の値で「単位球」（原点から距離1の点の集合）の形が変わります。
$p\to\infty$ で**L∞ ノルム**（チェビシェフ距離）$\lVert x\rVert_\infty = \max_i |x_i|$ に収束します。

```{=latex}
\begin{center}
\begin{tikzpicture}[scale=1.3]
  \draw[->, gray!50] (-1.7,0) -- (1.8,0) node[right, font=\scriptsize]{$x$};
  \draw[->, gray!50] (0,-1.7) -- (0,1.8) node[above, font=\scriptsize]{$y$};
  % L-inf 正方形
  \draw[thick, orange] (-1.3,-1.3) rectangle (1.3,1.3);
  \node[orange] at (1.45,1.45) {\scriptsize $p{=}\infty$};
  % L2 円
  \draw[thick, blue] (0,0) circle (1.3);
  \node[blue] at (1.0,1.0) {\scriptsize $p{=}2$};
  % L1 ダイヤ
  \draw[thick, red] (1.3,0) -- (0,1.3) -- (-1.3,0) -- (0,-1.3) -- cycle;
  \node[red] at (0.55,0.55) {\scriptsize $p{=}1$};
\end{tikzpicture}
\end{center}
```

$p=1$ はダイヤ（軸上に角）、$p=2$ は円、$p=\infty$ は正方形。この形の違いが、後で見る L1/L2 正則化のスパース性の差を生みます。

---

# 3. コサイン類似度・距離

コサイン類似度は、**大きさを無視して**2ベクトルの角度を測ります。

$$
\cos\text{-sim}(a, b) = \frac{a\cdot b}{\lVert a\rVert_2\,\lVert b\rVert_2}, \qquad
\cos\text{-dist} = 1 - \cos\text{-sim}
$$

$-1$（逆向き）〜$+1$（同方向）。直交は0。
**NLP・埋め込みで支配的な理由**：文書の長さは類似度に影響すべきでない。
同じ単語分布で長さだけ違う2文書は同方向を向き、コサイン類似度 1.0 になります。
**用途**：テキスト類似度、埋め込み検索（ベクトルDBはほぼコサインかドット積）、推薦。

## ドット積 vs コサイン

$$
a\cdot b = \lVert a\rVert\,\lVert b\rVert\cos\theta
$$

コサインは両方の大きさで正規化したドット積。**両方が単位正規化済みならドット積とコサインは同一**。
ドット積は大きさ情報を含むので、「人気」アイテムを上位にしたい検索で使います。
埋め込みが L2 正規化済みなら、どちらを選んでも同じです。

---

# 4. マハラノビス距離

ユークリッド距離は全次元を平等に扱いますが、特徴が相関したりスケールが違うと誤解を招きます。
**マハラノビス距離**は共分散構造を考慮します。

$$
d_M(x, y) = \sqrt{(x-y)^\top S^{-1} (x-y)}
$$

直感：データを白色化（無相関化・正規化）してから L2 距離を取る。$S$ が単位行列ならユークリッドに一致。
身長と体重は相関するので、「5'0" で 180 lbs」は「6'2" で 180 lbs」より外れ値——
マハラノビスはこれを正しく検出します。**用途**：外れ値検知、相関のある特徴の分類、製造の多変量品質管理。

---

# 5. Jaccard 類似度と編集距離

## Jaccard（集合の重なり）

$$
J(A, B) = \frac{|A \cap B|}{|A \cup B|}
$$

$A=\{cat, dog, fish\}, B=\{cat, bird, fish, snake\}$ なら $2/5 = 0.4$。
**用途**：タグ・カテゴリの比較、単語の有無による文書類似度、近重複検知（MinHash）、セグメンテーション評価（IoU = Jaccard）。

## 編集距離（レーベンシュタイン）

ある文字列を別の文字列に変えるのに必要な、挿入・削除・置換の最小回数。動的計画法で計算します。

$$
\text{"kitten"} \to \text{"sitting"}: \quad
\text{置換 k→s, 置換 e→i, 挿入 g} \;=\; 3
$$

**用途**：スペル訂正、DNA 配列アラインメント、あいまい文字列照合、雑なテキストの重複除去。

---

# 6. KL ダイバージェンスと Wasserstein 距離

## KL（距離ではないが距離のように使われる）

$$
D_{\mathrm{KL}}(P\,\|\,Q) = \sum_x p(x)\log\frac{p(x)}{q(x)}
$$

**非対称**（$D_{\mathrm{KL}}(P\|Q)\neq D_{\mathrm{KL}}(Q\|P)$）で三角不等式も満たさない——距離計量ではなく**ダイバージェンス**です。
前向き KL は「モード網羅的」、逆向き KL は「モード探索的」。VAE・蒸留・RLHF・方策勾配で登場します。

## Wasserstein（earth mover's distance）

一方の分布を他方に変えるのに必要な最小の「仕事」。1次元なら CDF の差の積分です。

$$
W_1(P, Q) = \int |\mathrm{CDF}_P(x) - \mathrm{CDF}_Q(x)|\,dx
$$

**真の計量**（対称・三角不等式）で、分布が重ならなくても勾配を与えます（KL は無限大になる）。
重ならない $P=[1,0,0,0,0], Q=[0,0,0,0,1]$ で、KL は $\infty$、Wasserstein は4（全質量を4ビン移動）。
この性質が Wasserstein GAN（WGAN）の学習安定化の核になりました。

---

# 7. タスクごとに距離が違う理由

| タスク | 最適な距離 | 理由 |
|---|---|---|
| テキスト類似度 | コサイン | 大きさはノイズ、方向が意味 |
| 画像ピクセル比較 | L2 | 空間関係が効く、スケールが揃う |
| 高次元スパース特徴 | L1 | 頑健、稀な大差を増幅しない |
| 集合の重なり | Jaccard | データが集合値 |
| 文字列照合 | 編集距離 | 人間の編集直感に対応 |
| 外れ値検知 | マハラノビス | 相関・スケールを考慮 |
| 分布の比較 | KL | $Q$ で $P$ を符号化する情報損失 |
| GAN 学習 | Wasserstein | 重ならなくても勾配 |
| 埋め込み（ベクトルDB） | コサイン/ドット積 | 意味が方向に符号化される |
| 推薦 | ドット積 | 大きさが人気・確信を符号化 |

---

# 8. 損失・正則化との関係

**損失関数は、予測 vs 正解に適用した距離関数**です。MSE は L2²、MAE は L1、
Huber は大誤差で L1・小誤差で L2、交差エントロピーは KL、Triplet/Contrastive は L2。

**正則化は重みへのノルムペナルティ**です。なぜ L1 はスパース性を生み L2 は生まないか——単位球の形で説明できます。

$$
\text{L1 (Lasso): } \text{loss} + \lambda\lVert w\rVert_1
\qquad
\text{L2 (Ridge): } \text{loss} + \lambda\lVert w\rVert_2^2
$$

L1 の制約領域はダイヤ（角が軸上＝重みが0）、L2 は円（角なし）。
損失の等高線（楕円）はダイヤの**角**で触れやすく、そこでは片方の重みが0——だから L1 はスパースになります。
円では滑らかな点で触れ、両重みが非ゼロのまま。Elastic Net は両者を組み合わせます。

---

# 9. 最近傍探索と ANN

どの距離関数も最近傍探索問題を生みます。厳密な探索は1クエリ $O(nd)$ で、大規模だと遅すぎます。
**近似最近傍（ANN）**はわずかな精度を犠牲に大幅な高速化を得ます。

| アルゴリズム | 手法 | 採用 |
|---|---|---|
| KD木 / Ball木 | 空間分割 | scikit-learn（低〜中次元） |
| LSH | ランダムハッシュ射影 | 近重複検知 |
| HNSW | 階層的グラフ探索 | FAISS, Qdrant, Weaviate |
| IVF | クラスタベースの転置索引 | FAISS（10億規模） |

**HNSW**（Hierarchical Navigable Small World）が現代ベクトルDBの主役。
多層グラフを作り、上層（疎・大ジャンプ）から始めて下層（密・小ジャンプ）へ降りて探索します。

---

# Build It — 距離関数をゼロから

```python
import math

def l1(a, b):       return sum(abs(x - y) for x, y in zip(a, b))
def l2(a, b):       return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))
def linf(a, b):     return max(abs(x - y) for x, y in zip(a, b))

def cosine_sim(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb)

def jaccard(A, B):
    A, B = set(A), set(B)
    return len(A & B) / len(A | B)

def edit_distance(s, t):                          # レーベンシュタイン（DP）
    dp = list(range(len(t) + 1))
    for i, cs in enumerate(s, 1):
        prev, dp[0] = dp[0], i
        for j, ct in enumerate(t, 1):
            prev, dp[j] = dp[j], min(dp[j] + 1, dp[j-1] + 1, prev + (cs != ct))
    return dp[-1]

A, B = (1, 1), (4, 5)
print(l1(A, B), l2(A, B), linf(A, B))             # 7, 5.0, 4
print(round(cosine_sim((1, 0), (1, 1)), 3))       # 0.707
print(jaccard("cat dog fish".split(), "cat bird fish snake".split()))  # 0.4
print(edit_distance("kitten", "sitting"))         # 3
```

`L∞ ≤ L2 ≤ L1` が常に成り立つことに注目してください（同じベクトルに対して）。

---

# Use It — コサイン類似度でベクトル検索

```python
import numpy as np

def cosine_similarity_matrix(X):
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1, norms)
    Xn = X / norms                                 # 各行を単位正規化
    return Xn @ Xn.T                               # 正規化済みなら内積=コサイン

embeddings = np.random.randn(1000, 768)
sim = cosine_similarity_matrix(embeddings)
top5 = np.argsort(sim[0])[::-1][1:6]               # クエリ0に最も近い5件
print(top5, sim[0][top5])
```

`model.encode(text)` でベクトル化し、ベクトルDBで検索する——その裏でこれが起きています
（ANN で全件比較を避けつつ）。

---

# AIとのつながり

| 概念 | どこで使われるか |
|---|---|
| コサイン類似度 | 埋め込み検索、RAG、推薦 |
| L1 / L2 ノルム | LASSO / Ridge 正則化、MAE / MSE |
| マハラノビス | 外れ値検知、異常検知 |
| Jaccard | IoU（セグメンテーション）、近重複検知 |
| KL / Wasserstein | VAE、蒸留、WGAN |
| HNSW / ANN | ベクトルDB、大規模類似検索 |

---

# 演習

1. $(1,2,3)$ と $(4,0,6)$ の L1・L2・L∞ 距離を計算し、$L_\infty \le L_2 \le L_1$ が常に成り立つことを確かめ、なぜか証明せよ。
2. コサイン類似度が高い（>0.9）が L2 距離が大きい（>10）2ベクトルを作れ。幾何学的に何が起きているか説明せよ。
3. データと query を受け取り、L1・L2・コサイン・マハラノビスの最近傍を返す関数を書け。4つが食い違うデータを見つけよ。
4. $[0.5,0.5,0,0]$ と $[0,0,0.5,0.5]$ の Wasserstein 距離を CDF 法で手計算せよ。
5. MinHash で近似 Jaccard を実装し、ハッシュ関数 50/100/200 個で近似誤差を比較せよ。

---

# 用語集

| 用語 | よく言われる説明 | 本当の意味 |
|---|---|---|
| ノルム | 「ベクトルの大きさ」 | 三角不等式・絶対斉次性を満たし、零ベクトルでのみ0になる非負スカラー写像 |
| L1 ノルム | 「マンハッタン距離」 | 絶対値の和。最適化でスパース性を生む。外れ値に頑健 |
| L2 ノルム | 「ユークリッド距離」 | 二乗和の平方根。直線距離 |
| L∞ ノルム | 「最大ノルム / チェビシェフ」 | 絶対値の最大。$p\to\infty$ の極限 |
| コサイン類似度 | 「ベクトルの角度」 | 両大きさで正規化した内積。$-1$〜$+1$。長さを無視 |
| ドット積 | 「正規化なしコサイン」 | 成分積の和。コサイン×両大きさ |
| マハラノビス距離 | 「相関を考慮した距離」 | 白色化した空間での L2 距離 |
| Jaccard 類似度 | 「集合の重なり」 | 共通部分÷和集合。集合用 |
| 編集距離 | 「レーベンシュタイン」 | 挿入・削除・置換の最小回数 |
| KL ダイバージェンス | 「分布間の距離」 | 真の距離でない（非対称）。$Q$ で $P$ を符号化する余分なビット |
| Wasserstein 距離 | 「earth mover's distance」 | 質量を運ぶ最小の仕事。真の計量 |
| 近似最近傍（ANN） | 「ANN 探索」 | HNSW・LSH・IVF など。厳密探索より高速に近い点を見つける |
| L1 正則化 | 「Lasso」 | 重みの L1 を損失に加える。重みを0へ（スパース） |
| L2 正則化 | 「Ridge / 重み減衰」 | 重みの L2² を加える。0にせず縮小 |

---

# さらに学ぶ

- [FAISS: A Library for Efficient Similarity Search](https://github.com/facebookresearch/faiss) — 10億規模 ANN の Meta 製ライブラリ
- [Wasserstein GAN (Arjovsky et al., 2017)](https://arxiv.org/abs/1701.07875) — earth mover's distance を GAN に導入
- [Efficient Estimation of Word Representations (Mikolov et al., 2013)](https://arxiv.org/abs/1301.3781) — Word2Vec、埋め込みでコサインが既定になった
- [sklearn.neighbors documentation](https://scikit-learn.org/stable/modules/neighbors.html) — 距離計量と近傍アルゴリズムの実践ガイド
