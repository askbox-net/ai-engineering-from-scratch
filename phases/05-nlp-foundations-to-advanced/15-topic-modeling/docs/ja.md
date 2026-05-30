---
title: "トピックモデリング — LDA と BERTopic"
subtitle: "Phase 5 · Lesson 15 — 教師なしで「コーパスは何の話題か」を発見する"
author: "AI Engineering from Scratch"
lang: ja
---

# トピックモデリング — LDA と BERTopic

> **LDA**：文書は **トピックの混合**、トピックは **単語の分布**。
> **BERTopic**：文書は **埋め込み空間でクラスタを作る**、クラスタがトピック。
> 目的は同じ、原料が違う。

**タイプ:** Learn（読み解き）
**言語:** Python
**前提:** Phase 5 · 02（BoW + TF-IDF）, Phase 5 · 03（Word2Vec）
**所要:** 約 45 分

---

## 1. 何を解く問題か

手元に 10,000 件のカスタマーサポートチケット、50,000 本のニュース記事、20 万件のツイート。
**それを読まずに**「何の話題が入っているか」を知りたい。

- ラベル無し。
- カテゴリ数も知らない。
- そもそも何カテゴリあるのかも分からない。

**トピックモデリング** はこれを教師なしで解きます。コーパスを投げると、

- 少数の **首尾一貫した（coherent）トピック**
- 各文書ごとの **トピック分布**

を返します。

主流は 2 系統。

| 手法 | 年 | 原料 | 強み |
|------|----|------|------|
| **LDA** | 2003 | カウント + Dirichlet 事前分布 | **混合所属（mixed-membership）**、解釈可能な単語確率 |
| **BERTopic** | 2020 | 文埋め込み + UMAP + HDBSCAN + class-TFIDF | **短文・SNS・意味的類似性に強い** |

長文ドキュメントは LDA、短文・ツイート系は BERTopic、と覚えてしまえば実務の 8 割。

---

## 2. 中心となる概念

### 2.1 LDA の生成ストーリー

$K$ 個のトピック。各トピック $k$ は語彙上の分布 $\phi_k$。
各文書 $d$ はトピック上の分布 $\theta_d$（混合比）を持つ。

文書 $d$ の単語 $w_{d,i}$ を生成するには:

1. $z_{d,i} \sim \mathrm{Cat}(\theta_d)$ … トピックを 1 つサンプリング。
2. $w_{d,i} \sim \mathrm{Cat}(\phi_{z_{d,i}})$ … そのトピックから単語をサンプリング。

推論はこれを逆に辿ります。**観測した単語** から、

- 文書ごとのトピック分布 $\theta_d$
- トピックごとの単語分布 $\phi_k$

を推定する。Collapsed Gibbs sampling か変分ベイズで解きます。

#### LDA の主要出力

| 行列 | サイズ | 意味 |
|------|--------|------|
| `doc_topic` | $(n_{\text{docs}}, K)$ | 各行が 1 文書のトピック混合、合計 1。 |
| `topic_word` | $(K, V)$ | 各行が 1 トピックの単語分布、合計 1。 |

### 2.2 BERTopic パイプライン

```
文書群
  ↓ (1) 文埋め込み (e.g., all-MiniLM-L6-v2 → 384 次元)
  ↓ (2) UMAP で 5 次元程度に圧縮
  ↓ (3) HDBSCAN でクラスタリング（密度ベース、可変サイズ、外れ値ラベル -1）
  ↓ (4) クラスタごとに class-based TF-IDF で上位語を抽出
トピック
```

出力は **1 文書 = 1 トピック**（+ 外れ値 `-1`）。HDBSCAN の確率ベクトルを使えば soft membership も可能。

### 2.3 図解：LDA vs BERTopic

下図は同じ 5 文書を 2 系統が処理する様子を並べたもの。

```{=latex}
\begin{center}
\begin{tikzpicture}[
  doc/.style={draw, rounded corners=2pt, minimum width=0.7cm, minimum height=0.5cm,
              font=\tiny\ttfamily, fill=gray!12},
  topi/.style={draw, rounded corners=2pt, minimum width=1.6cm, minimum height=0.55cm,
               font=\tiny, align=center},
  clust/.style={draw, circle, dashed, minimum size=1.3cm, font=\tiny, thick},
  arr/.style={->, >=Stealth, thick}
]
  \node[font=\small\bfseries] at (-3.0, 3.0) {LDA};
  \node[doc] (d1) at (-4.5, 2.0) {d1};
  \node[doc] (d2) at (-3.6, 2.0) {d2};
  \node[doc] (d3) at (-2.7, 2.0) {d3};
  \node[doc] (d4) at (-1.8, 2.0) {d4};
  \node[doc] (d5) at (-0.9, 2.0) {d5};

  \node[topi, fill=blue!18]   (t1) at (-4.0, 0.6) {Topic A\\\tiny "tech"};
  \node[topi, fill=green!22]  (t2) at (-2.7, 0.6) {Topic B\\\tiny "sport"};
  \node[topi, fill=orange!22] (t3) at (-1.4, 0.6) {Topic C\\\tiny "food"};

  \draw[arr, blue!50!black] (d1.south) -- (t1.north);
  \draw[arr, blue!30!black] (d1.south) -- (t2.north);
  \draw[arr, green!50!black] (d3.south) -- (t2.north);
  \draw[arr, green!30!black] (d3.south) -- (t3.north);
  \draw[arr, orange!70!black] (d5.south) -- (t3.north);
  \draw[arr, orange!40!black] (d5.south) -- (t2.north);

  \node[font=\tiny, anchor=north] at (-2.7, -0.3) {1 文書 → 複数トピックの混合};

  \node[font=\small\bfseries] at (4.5, 3.0) {BERTopic};
  \node[doc] (e1) at (2.5, 2.3) {d1};
  \node[doc] (e2) at (3.4, 2.6) {d2};
  \node[doc] (e3) at (4.5, 1.9) {d3};
  \node[doc] (e4) at (5.6, 2.4) {d4};
  \node[doc] (e5) at (6.4, 1.7) {d5};

  \node[clust, blue!50!black]   (c1) at (3.0, 2.4) {};
  \node[clust, green!50!black]  (c2) at (5.0, 2.1) {};
  \node[font=\tiny, blue!50!black, anchor=south] at (3.0, 3.0) {cluster A};
  \node[font=\tiny, green!50!black, anchor=south] at (5.0, 2.7) {cluster B};

  \node[topi, fill=blue!18]   (u1) at (3.0, 0.5) {Topic A\\\tiny class-TFIDF};
  \node[topi, fill=green!22]  (u2) at (5.5, 0.5) {Topic B\\\tiny class-TFIDF};

  \draw[arr] (c1.south) -- (u1.north);
  \draw[arr] (c2.south) -- (u2.north);

  \node[font=\tiny, anchor=north] at (4.5, -0.3) {1 文書 → 1 トピック（+ 外れ値 -1）};
\end{tikzpicture}
\end{center}
```

- **LDA（左）** … 各文書から複数のトピックへ細い矢印が伸びる = **混合所属**。`d1` は技術 80% + スポーツ 20% のような言い方ができる。
- **BERTopic（右）** … 埋め込み空間で文書が「島」を作り、HDBSCAN がそれをクラスタ化。各クラスタが 1 トピック。

---

## 3. Build It — 自前で組む

### 3.1 LDA（scikit-learn）

```python
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation
import numpy as np


def fit_lda(documents, n_topics=5, max_features=1000):
    cv = CountVectorizer(
        max_features=max_features,
        stop_words="english",
        min_df=2,
        max_df=0.9,
    )
    X = cv.fit_transform(documents)
    lda = LatentDirichletAllocation(
        n_components=n_topics,
        random_state=42,
        max_iter=50,
        learning_method="online",
    )
    doc_topic = lda.fit_transform(X)
    feature_names = cv.get_feature_names_out()
    return lda, cv, doc_topic, feature_names


def print_top_words(lda, feature_names, n_top=10):
    for idx, topic in enumerate(lda.components_):
        top_idx = np.argsort(-topic)[:n_top]
        words = [feature_names[i] for i in top_idx]
        print(f"topic {idx}: {' '.join(words)}")
```

ポイント:

- **ストップワード除去** 必須。
- `min_df` / `max_df` で **希少語と極端な頻出語** をフィルタ。
- `CountVectorizer`（**TF-IDF ではない**）。LDA は **生のカウント** を期待する。

### 3.2 BERTopic（本番品質）

```python
from bertopic import BERTopic

topic_model = BERTopic(
    embedding_model="sentence-transformers/all-MiniLM-L6-v2",
    min_topic_size=15,
    verbose=True,
)

topics, probs = topic_model.fit_transform(documents)
info = topic_model.get_topic_info()
print(info.head(20))
valid_topics = info[info["Topic"] != -1]["Topic"].tolist()
for topic_id in valid_topics[:5]:
    print(f"topic {topic_id}: {topic_model.get_topic(topic_id)[:10]}")
```

- `Topic != -1` で **外れ値バケット** を除外（HDBSCAN がクラスタリングできなかった文書）。
- `min_topic_size` は HDBSCAN の最小クラスタサイズ。BERTopic のライブラリ既定は 10。1 万件超では 50〜100 に上げる。

### 3.3 評価

両手法とも「トピックを構成する上位語」を返します。問題は **その語群が首尾一貫しているか**。

| 指標 | 何を測る |
|------|---------|
| **Topic Coherence (c_v)** | スライディング窓上のトップ語ペアの NPMI を集約し、コサインで比較。高いほど良い。`gensim.models.CoherenceModel(coherence="c_v")`。 |
| **Topic Diversity** | 全トピックの上位語に含まれるユニーク語の割合。高いほどトピックが重複していない。 |
| **定性的検査** | トップ語を読んで「実在する話題か」を人手で判定。**最後の砦は人間**。 |

---

## 4. どちらを選ぶか

| 状況 | 選択 |
|------|------|
| 短文（ツイート、レビュー、見出し） | BERTopic |
| 長文書 + 混合所属が欲しい | LDA |
| GPU 無し / 計算予算厳しい | LDA か NMF |
| 文書レベルの **複数トピック分布** が必要 | LDA |
| LLM でトピックラベルを自動付与 | BERTopic（直接サポート） |
| エッジ・リソース制約 | LDA |
| 意味的整合性を最大化 | BERTopic |

**最大の実務考慮点は文書長**。BERT 埋め込みはトークン制限で truncate されるが、LDA はカウントなので長さ無制限。**埋め込みモデルの context を超える文書** は、chunk + 集約するか LDA に切り替え。

---

## 5. Use It — 2026 年の本番スタック

- **BERTopic** … 短文・意味が効くケースの既定。
- **`gensim.models.LdaModel`** … 古典 LDA の本番、長年の実績。
- **`sklearn.decomposition.LatentDirichletAllocation`** … 実験用 LDA。
- **NMF** … 非負行列分解。LDA より速く、短文では同等品質。
- **Top2Vec** … BERTopic に似た設計。コミュニティは小さいが一部ベンチで良好。
- **FASTopic** … BERTopic より速い新顔。超大規模コーパス向け。
- **LLM ラベリング** … 任意のクラスタに対し LLM にトピック名を出させる。

---

## 6. Ship It — 残しておくスキル

`outputs/skill-topic-picker.md`:

```markdown
---
name: topic-picker
description: コーパスに対し LDA か BERTopic を選定。ライブラリ・ノブ・評価まで。
version: 1.0.0
phase: 5
lesson: 15
tags: [nlp, topic-modeling]
---

コーパス概要（文書数、平均長、ドメイン、言語、計算予算）を受け取り、以下を出力する:

1. アルゴリズム（LDA / NMF / BERTopic / Top2Vec / FASTopic）と一文の理由。
2. 設定。トピック数の推奨は max(5, round(sqrt(n_docs)))、40,000 件未満は 200 に上限を設ける。
   200 を超えるのは真に大規模（>40k）な場合のみ許容し、計算コスト増を注記する。
   `min_df` / `max_df` フィルタ、ニューラル系の埋め込みモデルもここに含める。
3. 評価。`gensim.models.CoherenceModel` で c_v、トピック多様性、20 件人手読み。
4. プローブすべき失敗モード。LDA は「ジャンクトピック」がストップワード・頻出語を吸収する。
   BERTopic は -1 外れ値クラスタが曖昧文書を吸収する。

埋め込みモデルの文脈窓を超える文書での BERTopic を chunking 戦略なしで提案するのは拒否する。
非常に短いテキスト（10 トークン未満のツイート・レビュー）への LDA は coherence 崩壊で拒否する。
n_topics < 5 はほぼ誤り、40k 未満で > 200 は分裂しすぎと警告する。
```

---

## 7. 練習問題

1. **Easy:** 20 Newsgroups で LDA を 5 トピックで学習。各トピックの上位 10 語を手でラベル付け。実カテゴリと一致したか確認。
2. **Medium:** 同データで BERTopic を走らせ、発見されたトピック数・上位語・定性的整合性を LDA と比較。
3. **Hard:** 自分のコーパスで両手法を 5, 10, 20, 50 トピックで回し、c_v を計算してトピック数 vs coherence をプロット。どちらがトピック数に対して安定か報告。

---

## 8. 用語集

| 用語 | よく語られる説明 | 実際の意味 |
|------|-----------------|-----------|
| トピック | コーパスの話題 | 単語上の確率分布（LDA）or 類似文書のクラスタ（BERTopic）。 |
| Mixed membership | 文書は複数トピック | LDA は各文書に全トピック上の分布を割り当てる。 |
| UMAP | 次元削減 | 局所構造を保存する多様体学習。BERTopic で使用。 |
| HDBSCAN | 密度クラスタリング | 可変サイズクラスタ、外れ値ラベル -1 を出す。 |
| c_v coherence | トピック品質 | スライディング窓上のトップ語の PMI 平均。 |

---

## 9. さらに学ぶ

- **Blei, Ng, Jordan (2003).** *Latent Dirichlet Allocation* — LDA 原論文。
- **Grootendorst (2022).** *BERTopic: Neural topic modeling with a class-based TF-IDF procedure* — BERTopic 原論文。
- **Röder, Both, Hinneburg (2015).** *Exploring the Space of Topic Coherence Measures* — c_v を提示した論文。
- **BERTopic documentation** — 本番リファレンス。例が豊富。
