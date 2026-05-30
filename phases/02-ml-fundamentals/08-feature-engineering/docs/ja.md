---
title: "特徴量エンジニアリングと選択"
subtitle: "良い特徴は1000個のデータ点に値する"
author: "AI Engineering from Scratch — Phase 2 / Lesson 08"
lang: ja
---

# はじめに — 表現がアルゴリズムより重要

データセットがある。アルゴリズムを選び、学習する。結果は平凡。もっと凝ったアルゴリズムを試す。やはり平凡。
1週間ハイパラを調整する。わずかな改善。

そこへ誰かが生データをより良い特徴に変換すると、単純なロジスティック回帰があなたの調整済み勾配ブースティングを打ち負かします。

これは絶えず起こります。古典 ML では、**データの表現がアルゴリズムの選択より重要**です。
「住所を生の文字列で持つ」モデルより「平方フィート」と「寝室数」を持つモデルが、どんなに高度な学習器でも勝ちます。
アルゴリズムは与えられたものでしか動けません。

**特徴量エンジニアリング**は生データをパターンが見つけやすい表現に変換すること。
**特徴選択**は信号を加えずノイズを加える特徴を捨てること。両者は古典 ML で最もレバレッジの高い活動です。

ゴールは次の4つです。

- 数値変換（標準化・min-max・log・ビニング）を実装し、各々が適切な場面を説明する
- one-hot・label・target エンコーディングを作り、target エンコーディングのデータリークのリスクを特定する
- TF-IDF ベクトライザをゼロから作り、生の単語数より優れる理由を説明する
- フィルタベースの特徴選択（分散しきい値・相関・相互情報量）で次元を削減する

---

# 1. 特徴量パイプライン

特徴量エンジニアリングは一連の段階を踏みます。

```{=latex}
\begin{center}
\begin{tikzpicture}[>=Stealth, scale=0.9, font=\scriptsize,
  b/.style={draw, rounded corners, fill=blue!10, minimum height=7mm, align=center, inner sep=3pt}]
  \node[b] (raw) at (0,0) {生データ};
  \node[b] (miss) at (2.2,0) {欠損値\\処理};
  \node[b] (trans) at (4.6,0.9) {数値変換};
  \node[b] (cat) at (4.6,0) {カテゴリ\\エンコード};
  \node[b] (text) at (4.6,-0.9) {テキスト\\特徴};
  \node[b] (sel) at (7.0,0) {特徴選択};
  \node[b, fill=green!12] (model) at (9.0,0) {モデル};
  \draw[->] (raw) -- (miss);
  \draw[->] (miss) -- (trans);
  \draw[->] (miss) -- (cat);
  \draw[->] (miss) -- (text);
  \draw[->] (trans) -- (sel);
  \draw[->] (cat) -- (sel);
  \draw[->] (text) -- (sel);
  \draw[->] (sel) -- (model);
\end{tikzpicture}
\end{center}
```

---

# 2. 数値特徴

生の数値はモデル向けではありません。よくある変換：

- **スケーリング**：距離ベース手法（K-Means・KNN・SVM）が全特徴を平等に扱うよう、同じ範囲に。
  min-max は $[0,1]$ に、標準化（z-score）は平均0・標準偏差1に。
- **log 変換**：右に歪んだ分布（所得・人口・単語数）を圧縮。乗算関係を加算関係に変える。
- **ビニング**：連続値をカテゴリに。特徴と目的の関係が非線形で段階的なとき有用（年齢層など）。
- **多項式特徴**：$x^2, x^3, x_1 x_2$ を作る。線形モデルが非線形関係を捉えられる（特徴数増加と引き換え）。

$$
\text{min-max: } \frac{x - \min}{\max - \min}, \qquad
\text{標準化: } \frac{x - \mu}{\sigma}, \qquad
\text{log: } \log(x + 1)
$$

---

# 3. カテゴリ特徴

モデルは数値を必要とします。カテゴリはエンコードが必要です。

- **one-hot エンコーディング**：各カテゴリに二値列を作る。「color = red/blue/green」→ is_red, is_blue, is_green の3列。低カーディナリティに良いが、カテゴリが多いと爆発する。
- **label エンコーディング**：各カテゴリを整数に（red=0, blue=1, green=2）。偽の順序を導入（green > blue > red と誤解しうる）。個別値で分割する木系モデルのみ適切。
- **target エンコーディング**：各カテゴリをその目的変数の平均で置き換える。強力だが危険——**データリーク**のリスク大。訓練データのみで計算し、テストに適用する。

平滑化つき target エンコーディング：

$$
\text{enc}(c) = w \cdot \bar{y}_c + (1-w)\cdot \bar{y}, \qquad
w = \frac{n_c}{n_c + \text{smoothing}}
$$

---

# 4. テキスト特徴と欠損値

**カウントベクトライザ**：各単語の出現回数を数える。「the cat sat on the mat」→ {the:2, cat:1, ...}。

**TF-IDF**（Term Frequency–Inverse Document Frequency）：単語を「文書間でどれだけ独特か」で重み付け。
「the」のような共通語は低く、稀で特徴的な語は高くなります。

$$
\text{TF}(w, d) = \frac{\text{count}(w, d)}{\text{総語数}}, \quad
\text{IDF}(w) = \log\frac{\text{総文書数}}{w \text{を含む文書数}}, \quad
\text{TF-IDF} = \text{TF} \times \text{IDF}
$$

**欠損値**の戦略：行を削除（稀かつランダムなとき）、平均/中央値補完（中央値は外れ値に頑健）、最頻値補完（カテゴリ）、
**欠損インジケータ列**（補完前に「欠損だったか」の二値列を追加——欠損自体が情報のことがある）、前方/後方補完（時系列）。

---

# 5. 特徴交互作用と特徴選択

**特徴交互作用**：関係が組み合わせにあることがある。「身長」と「体重」単独より「BMI = 体重/身長²」が予測的。
ドメイン知識で正しいものを選びます。

**特徴選択**：特徴が多いほど良いわけではありません。無関係な特徴はノイズを加え、学習時間を増やし、過学習を招きます。

- **フィルタ法（モデル前）**：相関（互いに高相関な冗長特徴を除く）、相互情報量（特徴が目的の不確かさをどれだけ減らすか）、分散しきい値（ほぼ変化しない特徴を除く）。
- **ラッパー法（モデルベース）**：L1 正則化（Lasso、無関係な重みを厳密に0に）、再帰的特徴除去（学習→最重要度の低い特徴を除去→繰り返し）。

**なぜ選択が重要か**：10個の良い特徴のモデルは、10個の良い特徴＋90個のノイズ特徴のモデルをたいてい上回ります。
ノイズ特徴は、汎化しない訓練データのパターンに過学習する機会を与えるからです。

---

# Build It — 自分の手で作る

## 数値変換とカテゴリエンコーディング

```python
import math

def min_max_scale(v):
    lo, hi = min(v), max(v)
    return [0.0]*len(v) if hi == lo else [(x-lo)/(hi-lo) for x in v]

def standardize(v):
    m = sum(v)/len(v)
    s = math.sqrt(sum((x-m)**2 for x in v)/len(v)) or 1.0
    return [(x-m)/s for x in v]

def one_hot(values):
    cats = sorted(set(values))
    idx = {c: i for i, c in enumerate(cats)}
    return [[1 if i == idx[v] else 0 for i in range(len(cats))] for v in values], cats

def target_encode(feat, target, smoothing=10):
    gmean = sum(target)/len(target)
    stats = {}
    for f, t in zip(feat, target):
        s = stats.setdefault(f, [0.0, 0]); s[0] += t; s[1] += 1
    enc = {}
    for c, (tot, cnt) in stats.items():
        w = cnt / (cnt + smoothing)                 # 平滑化（過学習防止）
        enc[c] = w * (tot/cnt) + (1-w) * gmean
    return [enc[v] for v in feat], enc
```

## TF-IDF と特徴選択

```python
def tfidf(documents):
    docs = [d.lower().split() for d in documents]
    vocab = {w: i for i, w in enumerate({w for d in docs for w in d})}
    df = {}                                          # 文書頻度
    for d in docs:
        for w in set(d):
            df[w] = df.get(w, 0) + 1
    vectors = []
    for d in docs:
        vec = [0.0]*len(vocab)
        for w in set(d):
            tf = d.count(w) / len(d)
            idf = math.log(len(docs) / df[w])
            vec[vocab[w]] = tf * idf                 # 稀な語ほど高い重み
        vectors.append(vec)
    return vectors, vocab

def mutual_information(feature, target, n_bins=10):
    lo, hi = min(feature), max(feature)
    bw = (hi - lo)/n_bins or 1.0
    binned = [min(int((f-lo)/bw), n_bins-1) for f in feature]
    n = len(feature)
    mi = 0.0
    for b in set(binned):
        for t in set(target):
            pj = sum(1 for fb, tv in zip(binned, target) if fb==b and tv==t)/n
            pb = binned.count(b)/n
            pt = target.count(t)/n
            if pj > 0:
                mi += pj * math.log(pj / (pb * pt))  # 特徴と目的の依存度
    return mi
```

---

# Use It — scikit-learn

```python
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

numeric = Pipeline([("imp", SimpleImputer(strategy="median")),  # 欠損→中央値
                    ("scale", StandardScaler())])               # 標準化
categorical = Pipeline([("ohe", OneHotEncoder(sparse_output=False))])

pre = ColumnTransformer([("num", numeric, ["sqft", "age"]),
                         ("cat", categorical, ["neighborhood"])])
```

自作版は各変換の中身を正確に示します。ライブラリは端ケース処理・スパース行列・パイプライン合成を加えますが、数学は同じです。

---

# AIとのつながり

| 概念 | どこで使われるか |
|---|---|
| スケーリング | 距離ベース手法、勾配降下の高速化 |
| one-hot / target エンコード | カテゴリ特徴の表現 |
| TF-IDF | テキスト分類、情報検索のベースライン |
| 欠損値補完 | 実データの前処理 |
| 相互情報量 | 特徴選択（線形相関を超える依存を捉える） |
| データリーク | target エンコード・前処理の落とし穴 |

---

# 演習

1. ロバストスケーリング（平均・標準偏差でなく中央値・IQR）を追加し、外れ値のあるデータで標準スケーリングと比較せよ。
2. leave-one-out target エンコーディング（各行で自身の目的値を除いた平均）を実装し、過学習低減を示せ。
3. 分散しきい値・相関フィルタ・相互情報量ランキングを組み合わせた自動特徴選択を作り、全特徴 vs 選択特徴でモデル性能を比較せよ。

---

# 用語集

| 用語 | よく言われる説明 | 本当の意味 |
|---|---|---|
| 特徴量エンジニアリング | 「新しい列を作る」 | 生データをパターンが見えやすい表現に変換 |
| 標準化 | 「正規化する」 | 平均を引き標準偏差で割る（平均0・標準偏差1） |
| one-hot エンコード | 「ダミー変数」 | カテゴリごとに二値列を作り、各行でちょうど1つが1 |
| target エンコード | 「答えで符号化」 | 各カテゴリを目的値の平均で置換。平滑化で過学習防止 |
| TF-IDF | 「凝った単語数」 | 単語をコーパス間の独特さで重み付け |
| 補完 | 「空白を埋める」 | 欠損値を推定値（平均・中央値・最頻値）で置換 |
| 特徴選択 | 「悪い列を捨てる」 | ノイズ・冗長な特徴を除き、信号のあるものだけ残す |
| 相互情報量 | 「一方が他方をどれだけ語るか」 | $X$ を観測して得られる $Y$ の不確かさの減少 |
| データリーク | 「うっかりカンニング」 | 予測時に得られない情報を学習に使い、楽観的すぎる結果に |

---

# さらに学ぶ

- [Feature Engineering and Selection (Kuhn & Johnson)](http://www.feat.engineering/) — 特徴量エンジニアリングの全体像を扱う無料本
- [scikit-learn 前処理ガイド](https://scikit-learn.org/stable/modules/preprocessing.html) — 全標準変換の実践リファレンス
- [Target Encoding Done Right (Micci-Barreca, 2001)](https://dl.acm.org/doi/10.1145/507533.507538) — 平滑化つき target エンコーディングの原論文
