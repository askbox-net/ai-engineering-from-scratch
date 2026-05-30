---
title: "情報検索と検索（IR & Search）"
subtitle: "Phase 5 · Lesson 14 — BM25 + Dense + RRF + Cross-Encoder Rerank"
author: "AI Engineering from Scratch"
lang: ja
---

# 情報検索と検索（IR & Search）

> BM25 は **精密だが脆い**。Dense は **広く拾うがキーワードを取り逃す**。**Hybrid** が 2026 年の既定。あとは全部チューニング。

**タイプ:** Build（自前で組む）
**言語:** Python
**前提:** Phase 5 · 02（BoW + TF-IDF）, Phase 5 · 04（GloVe, FastText, Subword）
**所要:** 約 75 分

---

## 1. 何を解く問題か

ユーザーが入力する: **"what happens if someone lies to get money"**
返ってきてほしいのは **"Section 420 IPC"**（インド刑法 420 条 = 詐欺罪）。

- **キーワード検索（BM25）** は、共有語彙ゼロのためまったく当たらない。
- **セマンティック検索（Dense）** は、法律テキストで学習されていない埋め込みだとやはり外す。
- **本物の検索は、両方を扱えなければならない**。

IR（Information Retrieval）は、

- すべての **RAG** システム
- すべての **検索バー**
- ドキュメントサイトの **ファジー検索**

の下に走っているパイプライン。2026 年の本番アーキテクチャは **単一手法ではなく**、**互いの失敗を補い合う複数手法のチェーン** です。

このレッスンでは、各層を自前で組み、**どの層がどの失敗を拾うか** に名前を付けます。

---

## 2. 中心となる概念

### 2.1 4 層のチェーン

1. **Sparse retrieval（BM25）** … 高速、完全一致に強い、意味に弱い。逆索引上で実行。100 万件規模で **< 10 ms / クエリ**。法令番号・製品コード・エラーメッセージ・固有名詞に強い。
2. **Dense retrieval** … クエリと文書を **ベクトル化**して最近傍探索。パラフレーズと意味類似性に強い。1 文字違いの完全一致を取り逃す。FAISS or ベクトル DB で **50〜200 ms / クエリ**。
3. **Fusion** … スパースと dense のランクリストを統合。**Reciprocal Rank Fusion (RRF)** が既定（生スコアではなく順位だけ使うのでスケール無関係）。
4. **Cross-encoder rerank** … fusion の上位 30 件に対し、クエリ + 文書を **連結して** スコアリングするモデルを走らせ、上位 5 件を返す。bi-encoder より遅いが圧倒的に正確。**top-30 だけに走らせる** ことでコストを償却する。

### 2.2 図解：4 層パイプライン

```{=latex}
\begin{center}
\begin{tikzpicture}[
  q/.style={draw, rounded corners=2pt, minimum width=1.8cm, minimum height=0.7cm,
            font=\tiny, fill=yellow!25, align=center},
  sp/.style={draw, rounded corners=2pt, minimum width=2.0cm, minimum height=0.7cm,
             font=\tiny, fill=blue!15, align=center},
  ds/.style={draw, rounded corners=2pt, minimum width=2.0cm, minimum height=0.7cm,
             font=\tiny, fill=green!18, align=center},
  fus/.style={draw, rounded corners=2pt, minimum width=2.0cm, minimum height=0.7cm,
              font=\tiny, fill=orange!22, align=center},
  rer/.style={draw, rounded corners=2pt, minimum width=2.0cm, minimum height=0.7cm,
              font=\tiny, fill=red!22, align=center},
  outbox/.style={draw, rounded corners=2pt, minimum width=1.8cm, minimum height=0.7cm,
              font=\tiny\bfseries, fill=gray!18, align=center},
  arr/.style={->, >=Stealth, thick}
]
  \node[q]   (q)  at (0,  0)    {query};
  \node[sp]  (s)  at (2.6, 0.9) {BM25\\(sparse, top-30)};
  \node[ds]  (d)  at (2.6, -0.9) {Bi-Encoder\\(dense, top-30)};
  \node[fus] (f)  at (5.5, 0)   {RRF\\fusion};
  \node[rer] (r)  at (8.4, 0)   {Cross-Encoder\\rerank (top-30)};
  \node[outbox] (o)  at (11.2, 0)  {top-5};

  \draw[arr] (q) -- (s);
  \draw[arr] (q) -- (d);
  \draw[arr] (s) -- (f);
  \draw[arr] (d) -- (f);
  \draw[arr] (f) -- (r);
  \draw[arr] (r) -- (o);

  \node[font=\tiny, anchor=north, blue!70!black] at (2.6, -1.5) {\textless 10ms};
  \node[font=\tiny, anchor=north, green!50!black] at (2.6, 0.4) {50-200ms};
  \node[font=\tiny, anchor=north] at (5.5, -0.5) {順位だけ使う};
  \node[font=\tiny, anchor=north, red!70!black] at (8.4, -0.5) {30 件に絞って実行};
\end{tikzpicture}
\end{center}
```

3 系統（BM25 + dense + **SPLADE のような learned-sparse**）の **three-way** は 2026 ベンチで two-way を上回るが、SPLADE 索引のインフラが要る。多くのチームには **two-way + cross-encoder rerank** が最適点。

---

## 3. Build It — 自前で組む

### 3.1 BM25 をスクラッチで

```python
import math
import re
from collections import Counter

TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text):
    return TOKEN_RE.findall(text.lower())


class BM25:
    def __init__(self, corpus, k1=1.5, b=0.75):
        if not corpus:
            raise ValueError("corpus must not be empty")
        self.corpus = [tokenize(d) for d in corpus]
        self.k1 = k1
        self.b = b
        self.n_docs = len(self.corpus)
        self.avg_dl = sum(len(d) for d in self.corpus) / self.n_docs
        self.df = Counter()
        for doc in self.corpus:
            for term in set(doc):
                self.df[term] += 1

    def idf(self, term):
        n = self.df.get(term, 0)
        return math.log(1 + (self.n_docs - n + 0.5) / (n + 0.5))

    def score(self, query, doc_idx):
        q_tokens = tokenize(query)
        doc = self.corpus[doc_idx]
        dl = len(doc)
        freq = Counter(doc)
        score = 0.0
        for term in q_tokens:
            f = freq.get(term, 0)
            if f == 0:
                continue
            numerator = f * (self.k1 + 1)
            denominator = f + self.k1 * (1 - self.b + self.b * dl / self.avg_dl)
            score += self.idf(term) * numerator / denominator
        return score

    def rank(self, query, top_k=10):
        scored = [(self.score(query, i), i) for i in range(self.n_docs)]
        scored.sort(reverse=True)
        return scored[:top_k]
```

ハイパラは 2 つだけ覚えれば十分:

- **$k_1 = 1.5$** … TF の **飽和** をコントロール。高くするほど語の繰り返しに重みを与える。
- **$b = 0.75$** … **文長正規化** の強さ。0 で無視、1 で完全に正規化。

これは Robertson の原論文の推奨値で、ほぼチューニング不要。

BM25 のスコア式（参考）:

$$
\mathrm{BM25}(q, d) = \sum_{t \in q} \mathrm{IDF}(t) \cdot
\frac{f(t,d) \cdot (k_1 + 1)}{f(t,d) + k_1 \cdot (1 - b + b \cdot |d| / \mathrm{avgdl})}
$$

### 3.2 Dense Retrieval — Bi-Encoder

```python
from sentence_transformers import SentenceTransformer
import numpy as np


def build_dense_index(corpus,
                     model_id="sentence-transformers/all-MiniLM-L6-v2"):
    encoder = SentenceTransformer(model_id)
    embeddings = encoder.encode(corpus, normalize_embeddings=True)
    return encoder, embeddings


def dense_search(encoder, embeddings, query, top_k=10):
    q_emb = encoder.encode([query], normalize_embeddings=True)
    sims = (embeddings @ q_emb.T).flatten()
    order = np.argsort(-sims)[:top_k]
    return [(float(sims[i]), int(i)) for i in order]
```

埋め込みは **L2 正規化** しておく → 内積 = コサイン類似度になる。

エンコーダの選択肢（用途別）:

| 用途 | 推奨モデル |
|------|-----------|
| 英語汎用、軽量 | `sentence-transformers/all-MiniLM-L6-v2`（384 次元） |
| 多言語 | `paraphrase-multilingual-MiniLM-L12-v2` |
| 高精度・許容コスト | `BAAI/bge-large-en-v1.5` or `intfloat/e5-large-v2` |

### 3.3 Reciprocal Rank Fusion

```python
def reciprocal_rank_fusion(rankings, k=60):
    scores = {}
    for ranking in rankings:
        for rank, (_, doc_idx) in enumerate(ranking):
            scores[doc_idx] = scores.get(doc_idx, 0.0) + 1.0 / (k + rank + 1)
    fused = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [(score, doc_idx) for doc_idx, score in fused]
```

RRF のスコア式:

$$
\mathrm{RRF}(d) = \sum_{r \in \text{rankings}} \frac{1}{k + \mathrm{rank}_r(d) + 1}
$$

**$k = 60$** は原論文の既定値。高くするとランク差の影響が薄まり、低くすると上位が支配的に。60 のままで運用するのが普通。

### 3.4 Hybrid 検索 + Cross-Encoder Rerank

```python
from sentence_transformers import CrossEncoder

reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


def hybrid_search(query, bm25, encoder, dense_embeddings, corpus,
                  top_k=5, pool_size=30, reranker=reranker):
    sparse_ranking = bm25.rank(query, top_k=pool_size)
    dense_ranking = dense_search(encoder, dense_embeddings, query, top_k=pool_size)
    fused = reciprocal_rank_fusion([sparse_ranking, dense_ranking])[:pool_size]

    pairs = [(query, corpus[doc_idx]) for _, doc_idx in fused]
    scores = reranker.predict(pairs)
    reranked = sorted(zip(scores, [doc_idx for _, doc_idx in fused]), reverse=True)
    return reranked[:top_k]
```

3 段の合成:

1. **BM25** が字面マッチを掴む。
2. **Dense** が意味マッチを掴む。
3. **RRF** が両者の順位を融合（スコア較正不要）。
4. **Cross-Encoder** がクエリ + 文書をペアで再採点し、bi-encoder の見落としを救う。

### 3.5 評価指標

| 指標 | 意味 |
|------|------|
| **Recall@k** | 正解文書が存在するクエリのうち、top-k に入っている割合。 |
| **MRR** | 最初に出てきた関連文書の **逆順位の平均**。 |
| **nDCG@k** | 関連度のグレード（バイナリでなく多段）も加味した順位品質。 |

RAG 文脈では **Recall@k が最重要**。reader は **無い段落を補えない**。

**デバッグのコツ:** 失敗クエリで sparse と dense のランキングを差分する。一方だけが正解を取れているなら、

- 語彙ミスマッチ（→ もう一方を足す）
- 意味曖昧性（→ 埋め込み改善 or reranker 追加）

のどちらかを示しています。

---

## 4. Use It — 2026 年の本番スタック

| 規模 | 構成 |
|------|------|
| 1k〜100k 件 | インメモリ BM25 + MiniLM 埋め込み + RRF（DB 不要） |
| 100k〜10M 件 | FAISS / pgvector（dense）+ Elasticsearch / OpenSearch（BM25）を並列実行 |
| 10M+ 件 | Qdrant / Weaviate / Vespa / Milvus（hybrid 対応）+ top-30 rerank |
| 品質最大化 | three-way（BM25 + dense + SPLADE）+ ColBERT late-interaction rerank |

### 4.1 2026 年・本番 RAG で学んだ教訓

- **RAG 失敗の 8 割は ingest / chunking が原因**。LLM 入れ替えやプロンプト調整に時間を溶かす前に **chunking を直す**。
- **chunk size より chunking 戦略**。固定長分割は表・コード・ネストヘッダを壊す。文単位がデフォルト、技術ドキュメントは semantic / LLM-based chunking が効く。
- **parent-doc パターン**。**子チャンク** を高精度で取り、複数の子が同じ親に属するなら **親ブロックに差し替える**。再学習なしで品質が上がる定番テクニック。
- **k_rerank = 3 がだいたい最適**。それ以上はトークンコストと生成レイテンシを増やすだけ。k=8 がまだ k=3 より良いなら reranker が弱い。
- **HyDE / クエリ拡張**。質問から仮想回答を生成 → それを埋め込み → 検索。短い質問と長い文書の表現ギャップを橋渡し。学習不要の精度ゲイン。
- **コンテキスト予算は 8K 未満**。常時 8K に張り付くなら reranker 閾値が緩すぎ。
- **何でもバージョン管理**。プロンプト / chunking ルール / 埋め込みモデル / reranker。一つでも漂流すると静かに品質が落ちる。faithfulness / context precision / unanswered-rate を CI で見張る。
- **three-way 検索** が固有名詞 + 意味検索の混在クエリで two-way を上回る。SPLADE 索引が組めるならリリース候補。

**適切な検索設計は、2026 年の業界計測で hallucination を 70〜90% 削減**。RAG 品質向上の大半は、**モデル fine-tune ではなく検索改善** から来ています。

---

## 5. Ship It — 残しておくスキル

`outputs/skill-retrieval-picker.md`:

```markdown
---
name: retrieval-picker
description: コーパスとクエリパターンに応じた検索スタックを選定する。
version: 1.0.0
phase: 5
lesson: 14
tags: [nlp, retrieval, rag, search]
---

要件（コーパスサイズ、クエリパターン、レイテンシ予算、品質基準、インフラ制約）を受け取り、以下を出力する:

1. スタック。BM25 only / dense only / hybrid (BM25+dense+RRF) / hybrid+rerank / three-way のいずれか。
2. Dense エンコーダ。具体モデル名（言語・ドメイン・コンテキスト長で選定）。
3. Reranker。具体的な cross-encoder 名（top-30 で +30〜100 ms のレイテンシ）を明示。
4. 評価計画。Recall@10 が主要指標。複数答えは MRR。ベースライン先行、改善は差分で測る。

固有名詞・エラーコード・SKU を含むコーパスで dense only を提案するのは拒否する
（dense が完全一致を扱える証拠がない限り）。
法務 / 医療など高リスク検索で rerank を省略する提案は拒否する。
```

---

## 6. 練習問題

1. **Easy:** 500 件のコーパスで `hybrid_search` を実装し、20 クエリで BM25-only / dense-only / hybrid の Recall@5 を比較。
2. **Medium:** MRR を計算する関数を追加し、3 つのランキングで MRR を報告。
3. **Hard:** Sentence Transformers の `MultipleNegativesRankingLoss` でドメイン用に dense エンコーダを fine-tune。500 件の query-doc ペアで学習し、Recall を fine-tune 前後で比較。

---

## 7. 用語集

| 用語 | よく語られる説明 | 実際の意味 |
|------|-----------------|-----------|
| BM25 | キーワード検索 | Okapi BM25。TF・IDF・文長で文書スコア。 |
| Dense retrieval | ベクトル検索 | クエリ・文書をベクトル化、最近傍探索。 |
| Bi-encoder | 埋め込みモデル | クエリと文書を **独立に** エンコード。検索時高速。 |
| Cross-encoder | Reranker | クエリ + 文書を **連結して** エンコード。遅いが正確。 |
| RRF | ランク融合 | 2 つのランキングを $1 / (k + \mathrm{rank})$ の和で統合。 |
| Recall@k | 検索指標 | 関連文書が top-k に入っているクエリの割合。 |

---

## 8. さらに学ぶ

- **Robertson & Zaragoza (2009).** *The Probabilistic Relevance Framework: BM25 and Beyond* — BM25 の決定版。
- **Karpukhin et al. (2020).** *Dense Passage Retrieval* — bi-encoder の正典 (DPR)。
- **Formal et al. (2021).** *SPLADE: Sparse Lexical and Expansion Model* — learned-sparse の代表。
- **Cormack, Clarke, Büttcher (2009).** *Reciprocal Rank Fusion* — RRF 原論文。
- **Khattab & Zaharia (2020).** *ColBERT* — late-interaction 検索。
