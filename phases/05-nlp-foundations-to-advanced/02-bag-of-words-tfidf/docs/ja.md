---
title: "Bag of Words・TF-IDF・テキスト表現"
subtitle: "まず数える、後で考える。TF-IDF は 2026 年でも限定タスクで埋め込みに勝つ"
author: "AI Engineering from Scratch — Phase 5 / Lesson 02"
lang: ja
---

# はじめに — 文字列を数値に変える最初の答え

モデルは数値を必要とする。あなたは文字列を持っている。

あらゆる NLP パイプラインが同じ問いに答える必要があります：**可変長のトークン列を、分類器が消費できる固定サイズベクトルにどう変換するか**。最初の答えは**「動く中で最も単純なもの」**でした——**単語を数える、ベクトルを作る**。

そのベクトルは**どの埋め込みモデルよりも多くの本番 NLP**を支えてきました：

- スパムフィルタ・トピック分類
- ログ異常検知・検索ランキング（BM25 以前）
- 感情分析の第 1 波・学術 NLP ベンチマークの最初の 10 年

**2026 年の実務者も限定的な分類タスクではまずこれに手を伸ばす**。高速・解釈可能・「単語の存在」が重要なタスクでは 4 億パラメータの埋め込みモデルと**しばしば区別できない**。

ゴールは次の4つです。

- **BoW** と **TF-IDF** をゼロから実装、各々が何を捨て何を強調するかを理解
- IDF の数式（$\log(N/df)$）と平滑化の意味を導出
- scikit-learn の `CountVectorizer` と `TfidfVectorizer` を 3 行で使う、`ngram_range`・`min_df`・`max_df`・`sublinear_tf` のツマミを選ぶ
- TF-IDF がどこで埋め込みに勝ち、どこで負けるかを判断、**TF-IDF 重み付け埋め込み**のハイブリッドを構築

---

# 1. BoW と TF-IDF — 重み比較

## 数式

**BoW**：単語の生のカウント。順序を捨てる。

**TF-IDF**：BoW を「文書全体の出現頻度」で重み付け：

$$
\text{TF-IDF}(w, d) = \text{TF}(w, d) \cdot \text{IDF}(w)
= \frac{\text{count}(w, d)}{|d|} \cdot \log\!\frac{N}{df(w)}
$$

- **TF**（term frequency）：文書 $d$ 内の $w$ の頻度
- **DF**（document frequency）：$w$ を含む文書数
- **IDF**（inverse document frequency）：**全文書に出る単語**は無情報なので下げる。**コーパスで稀だが特定文書で頻出**な単語は信号なので上げる

**$\log$** が ubiquitous な単語の重みを有界に保つ。

## 視覚化：3 文書 × 5 単語

```{=latex}
\begin{center}
\begin{tikzpicture}[scale=0.65, font=\scriptsize,
  cell/.style={draw, minimum height=8mm, minimum width=14mm, font=\tiny, align=center},
  header/.style={cell, fill=gray!20, font=\tiny\bfseries}
]
  % ===== 文書一覧 =====
  \node[font=\bfseries] at (-8, 8) {3 文書};
  \node[font=\tiny, anchor=west] at (-9.5, 7) {$d_1$: "the cat sat"};
  \node[font=\tiny, anchor=west] at (-9.5, 6.4) {$d_2$: "the dog sat"};
  \node[font=\tiny, anchor=west] at (-9.5, 5.8) {$d_3$: "the cat ran"};

  % ===== BoW 行列 =====
  \node[font=\bfseries, blue!70!black] at (-1.5, 8) {(a) BoW（生カウント）};

  % ヘッダ
  \node[header] at (-4.5, 7.0) {};
  \node[header] at (-3.0, 7.0) {the};
  \node[header] at (-1.5, 7.0) {cat};
  \node[header] at ( 0.0, 7.0) {sat};
  \node[header] at ( 1.5, 7.0) {dog};
  \node[header] at ( 3.0, 7.0) {ran};

  % 行 d1
  \node[header] at (-4.5, 6.2) {$d_1$};
  \node[cell, fill=red!20] at (-3.0, 6.2) {1};
  \node[cell] at (-1.5, 6.2) {1};
  \node[cell] at ( 0.0, 6.2) {1};
  \node[cell] at ( 1.5, 6.2) {0};
  \node[cell] at ( 3.0, 6.2) {0};

  % 行 d2
  \node[header] at (-4.5, 5.4) {$d_2$};
  \node[cell, fill=red!20] at (-3.0, 5.4) {1};
  \node[cell] at (-1.5, 5.4) {0};
  \node[cell] at ( 0.0, 5.4) {1};
  \node[cell, fill=green!20] at ( 1.5, 5.4) {1};
  \node[cell] at ( 3.0, 5.4) {0};

  % 行 d3
  \node[header] at (-4.5, 4.6) {$d_3$};
  \node[cell, fill=red!20] at (-3.0, 4.6) {1};
  \node[cell] at (-1.5, 4.6) {1};
  \node[cell] at ( 0.0, 4.6) {0};
  \node[cell] at ( 1.5, 4.6) {0};
  \node[cell, fill=green!20] at ( 3.0, 4.6) {1};

  \node[font=\tiny, gray, align=center] at (-1.5, 3.7)
    {全カウントが平等扱い\\「the」と「dog」が同重み};

  % ===== TF-IDF 行列 =====
  \node[font=\bfseries, green!50!black] at (-1.5, 2.5) {(b) TF-IDF（IDF 重み付け）};

  % ヘッダ
  \node[header] at (-4.5, 1.5) {};
  \node[header] at (-3.0, 1.5) {the};
  \node[header] at (-1.5, 1.5) {cat};
  \node[header] at ( 0.0, 1.5) {sat};
  \node[header] at ( 1.5, 1.5) {dog};
  \node[header] at ( 3.0, 1.5) {ran};

  % 行 d1
  \node[header] at (-4.5, 0.7) {$d_1$};
  \node[cell, fill=red!10] at (-3.0, 0.7) {0.0};
  \node[cell, fill=yellow!30] at (-1.5, 0.7) {0.4};
  \node[cell, fill=yellow!30] at ( 0.0, 0.7) {0.4};
  \node[cell, fill=gray!10] at ( 1.5, 0.7) {0.0};
  \node[cell, fill=gray!10] at ( 3.0, 0.7) {0.0};

  % 行 d2
  \node[header] at (-4.5, -0.1) {$d_2$};
  \node[cell, fill=red!10] at (-3.0, -0.1) {0.0};
  \node[cell, fill=gray!10] at (-1.5, -0.1) {0.0};
  \node[cell, fill=yellow!30] at ( 0.0, -0.1) {0.4};
  \node[cell, fill=green!40] at ( 1.5, -0.1) {1.1};
  \node[cell, fill=gray!10] at ( 3.0, -0.1) {0.0};

  % 行 d3
  \node[header] at (-4.5, -0.9) {$d_3$};
  \node[cell, fill=red!10] at (-3.0, -0.9) {0.0};
  \node[cell, fill=yellow!30] at (-1.5, -0.9) {0.4};
  \node[cell, fill=gray!10] at ( 0.0, -0.9) {0.0};
  \node[cell, fill=gray!10] at ( 1.5, -0.9) {0.0};
  \node[cell, fill=green!40] at ( 3.0, -0.9) {1.1};

  \node[font=\tiny, gray, align=center] at (-1.5, -1.9)
    {「the」（全 doc 出現）が 0 に下がる\\「dog」「ran」（1 doc のみ）が強調};

  % IDF 値の凡例
  \node[font=\tiny, anchor=west] at (5, 6.2) {IDF 値:};
  \node[font=\tiny, anchor=west] at (5, 5.6) {the: 1.0 (全 doc)};
  \node[font=\tiny, anchor=west] at (5, 5.0) {cat: 1.4 (2/3 doc)};
  \node[font=\tiny, anchor=west] at (5, 4.4) {sat: 1.4 (2/3 doc)};
  \node[font=\tiny, anchor=west] at (5, 3.8) {dog: 1.7 (1/3 doc)};
  \node[font=\tiny, anchor=west] at (5, 3.2) {ran: 1.7 (1/3 doc)};
  \node[font=\tiny, gray, anchor=west] at (5, 2.4) {$\text{IDF} = \log\!\frac{N+1}{df+1} + 1$};

  % キャプション
  \node[font=\tiny, gray, align=center] at (-2, -3.0)
    {BoW は全単語平等、TF-IDF が「全文書出現語」を抑制し「希少語」を強調 \\
     $\Rightarrow$ 「dog」「ran」が分類に効くシグナルとして浮上};
\end{tikzpicture}
\end{center}
```

**読み方**：

- **(a) BoW**（左）：3 文書 × 5 単語の生カウント。`the` は全 doc に 1 回ずつ（赤）、`dog` は $d_2$ のみ（緑）、`ran` は $d_3$ のみ
- **(b) TF-IDF**（左下）：**`the` が 0 に**（IDF 1.0 だが TF-IDF 計算で消える）、**`dog`/`ran` が 1.1 に強調**

**核となる教訓**：TF-IDF が**識別的な単語**を浮上させる——下流分類器の特徴量として遥かに有用。

---

# 2. キープロパティ — 解釈可能性

両者とも**疎ベクトル + 解釈可能な軸**を生成。訓練済み分類器の重みを見れば**どの単語が各クラスへ文書を押すか**が読める。

**768 次元 BERT 埋め込みではこれができない**。

---

# Build It — 実装

## 語彙構築

```python
def build_vocab(docs):
    vocab = {}
    for doc in docs:
        for token in doc:
            if token not in vocab:
                vocab[token] = len(vocab)
    return vocab
```

入力：トークン化済み文書のリスト。出力：`{word: index}` 辞書。**挿入順安定**：単語インデックス 0 は最初の文書の最初の単語。scikit-learn はアルファベット順。

## Bag of Words

```python
def bag_of_words(docs, vocab):
    matrix = [[0] * len(vocab) for _ in docs]
    for i, doc in enumerate(docs):
        for token in doc:
            if token in vocab:
                matrix[i][vocab[token]] += 1
    return matrix

>>> docs = [["cat", "sat", "on", "mat"], ["cat", "cat", "ran"]]
>>> vocab = build_vocab(docs)
>>> bag_of_words(docs, vocab)
[[1, 1, 1, 1, 0], [2, 0, 0, 0, 1]]
```

**行が文書、列が語彙インデックス**。エントリ `[i][j]` は「文書 $i$ で単語 $j$ が出現する回数」。

## TF・DF・IDF

```python
import math

def term_frequency(doc_bow, doc_length):
    return [c / doc_length if doc_length else 0 for c in doc_bow]

def document_frequency(bow_matrix):
    df = [0] * len(bow_matrix[0])
    for row in bow_matrix:
        for j, count in enumerate(row):
            if count > 0:
                df[j] += 1
    return df

def inverse_document_frequency(df, n_docs):
    return [math.log((n_docs + 1) / (d + 1)) + 1 for d in df]
```

**2 つの平滑化トリック**：

1. `(n+1)/(d+1)` でゼロ除算回避
2. 末尾の `+1` で**全文書出現語の IDF が 0 でなく 1** に（scikit-learn デフォルトと一致）

## TF-IDF

```python
def tfidf(bow_matrix):
    n_docs = len(bow_matrix)
    df = document_frequency(bow_matrix)
    idf = inverse_document_frequency(df, n_docs)
    out = []
    for row in bow_matrix:
        length = sum(row)
        tf = term_frequency(row, length)
        out.append([t * i for t, i in zip(tf, idf)])
    return out
```

3 文書・5 語彙で実行 → `the`（全 doc）の IDF は低、`dog`（1 doc）の IDF は高。ベクトルは疎（多くのエントリが小さい）、**識別的な単語が浮上**。

## L2 正規化

```python
def l2_normalize(matrix):
    out = []
    for row in matrix:
        norm = math.sqrt(sum(x * x for x in row))
        out.append([x / norm if norm else 0 for x in row])
    return out
```

**正規化なしでは長い文書のベクトルが大きくなり類似度を支配**。L2 正規化で全文書を**単位超球面**に。コサイン類似度 = 内積で計算可能に。

---

# Use It — scikit-learn

```python
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

docs = ["the cat sat on the mat", "the dog sat on the mat", "the cat ran"]

bow_vec = CountVectorizer()
bow = bow_vec.fit_transform(docs)
print(bow_vec.get_feature_names_out())
print(bow.toarray())

tfidf_vec = TfidfVectorizer()
tfidf = tfidf_vec.fit_transform(docs)
print(tfidf.toarray().round(3))
```

`CountVectorizer` がトークン化 + 語彙 + BoW を 1 呼び出しで。`TfidfVectorizer` が IDF 重み付け + L2 正規化を追加。**両方とも疎行列**を返す。10 万文書では dense はメモリに収まらない——**分類器が要求するまで疎で保つ**。

## すべてを変えるツマミ

| 引数 | 効果 |
|---|---|
| `ngram_range=(1, 2)` | バイグラムも含む。通常分類を改善 |
| `min_df=2` | 2 doc 未満の語を削除。ノイジーデータで語彙を絞る |
| `max_df=0.95` | 95% 以上の doc に出る語を削除。ハードコードリストなしの近似 stopword 削除 |
| `stop_words="english"` | 組み込み stopword リスト。**感情分析では否定語を落とすので使うべきでない** |
| `sublinear_tf=True` | `1 + log(tf)` を使う（生 TF の代わり）。1 doc で同語が大量繰り返しのとき有効 |

---

# 2026 年で TF-IDF が依然勝つ場面

- **スパム検出・トピックラベル付け・ログ異常フラグ**：単語の存在が重要、意味の機微は不要
- **低データ体制**（数百ラベル例）：TF-IDF + ロジスティック回帰は事前学習コストなし
- **遅延重視**：TF-IDF + 線形モデルはマイクロ秒で応答、Transformer 経由の文書埋め込みは 10〜100ms
- **予測の説明が必須**：分類器の係数を inspect、トップ陽性語が理由

---

# TF-IDF が失敗するとき

## 意味盲点

次の 2 文書を考える：

- "The movie was not good at all."
- "The movie was excellent."

一方は否定、一方は肯定レビュー。**TF-IDF オーバーラップは正確に `{the, movie, was}`**。BoW 分類器は **`not` が `good` の近くにあるとラベルが反転すること**を暗記する必要がある——十分なデータで学習可能だが、構文を理解するモデルほど優雅にはならない。

## 推論時の OOV

IMDb で訓練した BoW モデルは**訓練に現れなかった** `Zoomer-approved` トークンに何もできない。サブワード埋め込み（Lesson 04）はこれを扱える。TF-IDF は扱えない。

---

# ハイブリッド — TF-IDF 重み付け埋め込み

**2026 年の中規模データ分類の実用デフォルト**：TF-IDF 重みを単語埋め込みの attention として使う。

```python
def tfidf_weighted_embedding(doc, tfidf_scores, embedding_table, dim):
    vec = [0.0] * dim
    total_weight = 0.0
    for token in doc:
        if token not in embedding_table or token not in tfidf_scores:
            continue
        weight = tfidf_scores[token]
        emb = embedding_table[token]
        for i in range(dim):
            vec[i] += weight * emb[i]
        total_weight += weight
    if total_weight == 0: return vec
    return [v / total_weight for v in vec]
```

**埋め込みから意味容量、TF-IDF から希少語強調**を得る。プール済みベクトルで分類器を訓練。**5 万ラベル例未満の感情・トピック・意図分類で単独より優位**。

---

# AIとのつながり

| 概念 | どこで使われるか |
|---|---|
| BoW | スパムフィルタ・初期トピック分類 |
| TF-IDF | 古典検索（BM25 の前身）、特徴量エンジニアリング |
| L2 正規化 + コサイン類似度 | 全埋め込み検索の基礎 |
| n-gram | 機械翻訳・スペル訂正・古典 NLP |
| `sublinear_tf` | 検索の BM25 saturation の初期形 |
| TF-IDF 重み付け埋め込み | 中規模分類のハイブリッド標準 |
| 解釈可能性 | LIME・SHAP の動機 |

---

# 演習

1. **(易)** L2 正規化済み TF-IDF 出力に対する `cosine_similarity(a, b)` を実装。同一文書で 1.0、語彙不交差で 0.0 を確認。
2. **(中)** `bag_of_words` に **n-gram サポート**を追加。パラメータ `n` が n-gram カウントを生成。`n=2` で `["the", "cat", "sat"]` が `["the cat", "cat sat"]` のバイグラムカウントを生成するか検証。
3. **(難)** **TF-IDF 重み付け埋め込みハイブリッド**を **GloVe 100d** で構築。20 Newsgroups で plain TF-IDF・plain mean-pool 埋め込みと分類精度を比較。どこで誰が勝つか報告。

---

# 用語集

| 用語 | よく言われる説明 | 本当の意味 |
|---|---|---|
| BoW | 「単語頻度ベクトル」 | 1 文書内の語彙単語のカウント。順序を捨てる |
| TF | 「term frequency」 | 文書内の単語カウント、文書長で正規化する場合あり |
| DF | 「document frequency」 | 単語を 1 回以上含む文書の数 |
| IDF | 「inverse document frequency」 | $\log(N / df)$ 平滑化。全文書出現語の重みを下げる |
| 疎ベクトル | 「ほぼゼロ」 | 語彙は通常 1 万〜10 万単語、ほとんどがあらゆる文書に不在 |
| コサイン類似度 | 「ベクトル角度」 | L2 正規化ベクトルの内積。1 が同一、0 が直交 |

---

# さらに学ぶ

- [scikit-learn — feature extraction from text](https://scikit-learn.org/stable/modules/feature_extraction.html#text-feature-extraction) — 全ツマミの API リファレンス
- Salton & Buckley (1988): [Term-weighting approaches in automatic text retrieval](https://www.sciencedirect.com/science/article/pii/0306457388900210) — TF-IDF を 10 年デフォルトにした論文
- [Why TF-IDF Still Beats Embeddings (Medium, 2026)](https://medium.com/@cmtwskb/why-tf-idf-still-beats-embeddings-ad85c123e1b2) — 古い手法が勝つ場面と理由の 2026 年版
