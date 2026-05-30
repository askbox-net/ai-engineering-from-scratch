---
title: "埋め込みモデル — 2026 年のディープダイブ"
subtitle: "Phase 5 · Lesson 22 — Dense / Sparse / Multi-vector / Matryoshka"
author: "AI Engineering from Scratch"
lang: ja
---

# 埋め込みモデル — 2026 年のディープダイブ

> Word2Vec は **語ごとのベクトル** を返した。現代の埋め込みモデルは **段落ごとのベクトル**、**多言語対応**、**Dense / Sparse / Multi-vector のビュー**、**ストレージ予算に合うサイズ** までを返す。
> 選択を誤ると、**RAG が間違った段落を引いてくる**。

**タイプ:** Learn（読み解き）
**言語:** Python
**前提:** Phase 5 · 03（Word2Vec）, Phase 5 · 14（IR）
**所要:** 約 60 分

---

## 1. 何を解く問題か

RAG が **40% の確率で間違った段落を取ってくる**。原因は通常、ベクトル DB でもプロンプトでもなく、**埋め込みモデル** です。

2026 年に埋め込みを選ぶというのは、**5 つの軸を同時に決める** ことを意味します。

| 軸 | 選択肢 |
|----|--------|
| **モード** | Dense / Sparse / Multi-vector のどれか（または混合） |
| **言語カバレッジ** | 単言語英語 / 多言語 |
| **コンテキスト長** | 512 / 8,192 / 32,768 トークン（実効容量は表示の 60〜70% が現実） |
| **次元予算** | 3,072 float fp32 = **12 KB / ベクトル**。1 億件で **月 $1,300** のストレージ。Matryoshka 切り詰めで **4× 削減**。 |
| **オープン vs ホスト** | 重み公開で運用主導 / 最新を借りる |

このレッスンでは **エビデンスベース** で選べるよう、各軸のトレードオフに名前を付けます。

---

## 2. 中心となる概念

### 2.1 3 つの埋め込みモード

| モード | 仕組み | 強み | 弱み |
|--------|--------|------|------|
| **Dense** | 1 段落 = 1 個の固定長ベクトル（384〜3,072 次元）、コサイン類似度 | 既定。意味的近さを取る。 | キーワード完全一致に弱い。 |
| **Sparse（SPLADE 系）** | Transformer が **語彙各トークンに重み** を予測 → 大半をゼロ化 → スパースベクトル。**BM25 のように字面マッチ** するが、語の重みが学習済み。 | キーワード重視クエリで強い。 | インデックスサイズ大。 |
| **Multi-vector（ColBERT, Late Interaction）** | **1 トークン = 1 ベクトル**。MaxSim スコア（クエリトークンごとに最近接ドックトークンを取り合算）。 | 長文・ドメイン特化で強い。 | ストレージ・スコア計算が重い。 |

### 2.2 BGE-M3 — 3 つすべてを 1 モデルで

**BGE-M3** は単一モデルから dense / sparse / multi-vector を **同時に** 出力します。それぞれ独立にクエリでき、最後にスコアを **加重和** で融合。
**2026 年に「1 つのチェックポイントで柔軟性が欲しい」場合の既定**。

### 2.3 Matryoshka Representation Learning

> **ベクトルの先頭 $N$ 次元だけでも、独立した有効な埋め込みになる** ように学習する。

1,536 次元を 256 次元に切り詰めて、精度は **約 1% しか落ちない** のに、**ストレージは 6 倍節約**。
対応モデル: OpenAI text-3, Cohere v4, Voyage-4, Jina v5, Gemini Embedding 2, Nomic v1.5+。

### 2.4 図解：3 モードの違い

下図は同じ段落 `"Apple released iPhone in 2007"` が、3 モードでどう表現されるかを並べたもの。

```{=latex}
\begin{center}
\begin{tikzpicture}[
  txt/.style={draw, rounded corners=2pt, minimum width=3.5cm, minimum height=0.6cm,
              font=\tiny\ttfamily, fill=gray!12, align=center},
  cell/.style={draw, minimum width=0.35cm, minimum height=0.4cm, font=\tiny},
  dense/.style={cell, fill=blue!22},
  zero/.style={cell, fill=gray!8, font=\tiny\color{gray!60}},
  nz/.style={cell, fill=red!22},
  multi/.style={cell, fill=green!22},
  lbl/.style={font=\tiny, anchor=east}
]
  \node[txt] at (0, 4.0) {"Apple released iPhone in 2007"};

  \node[lbl] at (-2.0, 3.0) {Dense (1536d):};
  \foreach \x in {0,...,9} {
    \node[dense] at (-1.4 + 0.4*\x, 3.0) {};
  }
  \node[font=\tiny] at (3.4, 3.0) {\ldots (続く)};

  \node[lbl] at (-2.0, 2.0) {Sparse (|V|):};
  \node[zero] at (-1.4, 2.0) {};
  \node[nz]   at (-1.0, 2.0) {2.1};
  \node[zero] at (-0.6, 2.0) {};
  \node[zero] at (-0.2, 2.0) {};
  \node[nz]   at ( 0.2, 2.0) {1.8};
  \node[zero] at ( 0.6, 2.0) {};
  \node[zero] at ( 1.0, 2.0) {};
  \node[nz]   at ( 1.4, 2.0) {0.9};
  \node[zero] at ( 1.8, 2.0) {};
  \node[zero] at ( 2.2, 2.0) {};
  \node[nz]   at ( 2.6, 2.0) {1.2};
  \node[font=\tiny, anchor=west] at (3.0, 2.0) {(大半 0)};

  \node[lbl] at (-2.0, 0.9) {Multi (token):};
  \node[multi, minimum width=1.0cm] at (-1.0, 0.9) {Apple};
  \node[multi, minimum width=1.0cm] at ( 0.1, 0.9) {released};
  \node[multi, minimum width=1.0cm] at ( 1.2, 0.9) {iPhone};
  \node[multi, minimum width=1.0cm] at ( 2.3, 0.9) {2007};
  \node[font=\tiny, anchor=west] at (3.4, 0.9) {(各語 1 ベクトル)};

  \node[font=\tiny, anchor=north, blue!50!black] at (1.0, 2.55) {ストレージ小・意味類似性};
  \node[font=\tiny, anchor=north, red!70!black] at (1.0, 1.5) {ストレージ中・キーワード一致};
  \node[font=\tiny, anchor=north, green!50!black] at (1.0, 0.4) {ストレージ大・長文・ドメイン};
\end{tikzpicture}
\end{center}
```

- **Dense（青）**: 同じ段落を 1 本のベクトルに圧縮。意味類似性に強い。
- **Sparse（赤）**: 大部分ゼロ。`Apple`, `iPhone`, `2007` のような有意な語にだけ重みが立つ。**字面マッチ** に強い。
- **Multi（緑）**: 各語が独立のベクトル。**長文と細粒度マッチ** に強いが、ストレージ最大。

### 2.5 MTEB リーダーボードの読み方

**MTEB**（Massive Text Embedding Benchmark）。発足時 56 タスク、v2 で 100+ タスクに拡張。

2026 年初頭の主要トップ:

| 順位 | モデル | スコア |
|------|--------|--------|
| 検索（MTEB-R） | Gemini Embedding 2 | 67.71 |
| 全タスク（MTEB） | Cohere embed-v4 | 65.2 |
| オープン重み多言語 | BGE-M3 | 63.0 |

**リーダーボードは必要だが十分ではない**。自分のドメインで必ずベンチマークし直すこと。

### 2.6 3 層パターン

| 用途 | パターン |
|------|---------|
| 高速 first-pass | Dense bi-encoder（BGE-M3 / text-3-small） |
| Recall 向上 | Sparse（SPLADE / BGE-M3 sparse）+ RRF 融合 |
| top-50 の精度 | Multi-vector（ColBERTv2）or cross-encoder reranker |

本番スタックの大半は **3 つすべて** を使います。

---

## 3. Build It — 動かす

### 3.1 Sentence-BERT で Dense ベースライン

```python
from sentence_transformers import SentenceTransformer
import numpy as np

encoder = SentenceTransformer("BAAI/bge-small-en-v1.5")
corpus = [
    "The first iPhone launched in 2007.",
    "Apple released the iPod in 2001.",
    "Android is an operating system from Google.",
]
emb = encoder.encode(corpus, normalize_embeddings=True)

query = "When was the iPhone released?"
q_emb = encoder.encode([query], normalize_embeddings=True)[0]
scores = emb @ q_emb
print(sorted(enumerate(scores), key=lambda x: -x[1]))
```

`normalize_embeddings=True` で **dot product = cosine** になる。**必ず指定**。

### 3.2 Matryoshka 切り詰め

```python
def truncate(vectors, dim):
    out = vectors[:, :dim]
    return out / np.linalg.norm(out, axis=1, keepdims=True)


emb_256 = truncate(emb, 256)
emb_128 = truncate(emb, 128)
```

切り詰め後は **必ず再正規化**。Nomic v1.5、OpenAI text-3、Voyage-4 などは数段階下まで **ほぼロスレス** に学習されている。**非 Matryoshka モデル**（オリジナル Sentence-BERT など）を切り詰めると **精度が急落**。

### 3.3 BGE-M3 の 3 機能を 1 呼び出しで

```python
from FlagEmbedding import BGEM3FlagModel

model = BGEM3FlagModel("BAAI/bge-m3", use_fp16=True)

output = model.encode(
    corpus,
    return_dense=True,
    return_sparse=True,
    return_colbert_vecs=True,
)
# output["dense_vecs"]:      (n_docs, 1024)
# output["lexical_weights"]: list of {token_id: weight}
# output["colbert_vecs"]:    list of (n_tokens, 1024)
```

スコア融合:

```python
dense_score   = ...  # cosine over dense_vecs
sparse_score  = model.compute_lexical_matching_score(q_lex, d_lex)
colbert_score = model.colbert_score(q_col, d_col)

final = 0.4 * dense_score + 0.2 * sparse_score + 0.4 * colbert_score
```

重みはドメインでチューニング。

### 3.4 MTEB をカスタムタスクで走らせる

```python
from mteb import MTEB

tasks = ["ArguAna", "SciFact", "NFCorpus"]
evaluation = MTEB(tasks=tasks)
results = evaluation.run(encoder, output_folder="./mteb-results")
```

候補モデルを **代表的なサブセット** で走らせる。**リーダーボードのランクだけを信用しない**。

---

## 4. ハマりどころ

### 4.1 同じモデルを query と doc に使うとは限らない

Voyage、Jina-ColBERT などは **非対称エンコード** — query と document が **別経路** を通る。**モデルカードを必ず確認**。

### 4.2 プリフィクスを忘れる

`bge-*` モデルは query 側に
`"Represent this sentence for searching relevant passages: "`
の **プリフィクスが必要**。忘れると **Recall が 3〜5 ポイント低下**。

### 4.3 Matryoshka を切り詰めすぎる

1,536 → 256 は通常安全。1,536 → 64 は **危険**。評価セットで検証。

### 4.4 サイレント truncation

ほとんどのモデルは **最大長を超える入力を黙って打ち切る**。長文書は chunking 必須（Lesson 23）。

### 4.5 レイテンシのテール無視

MTEB スコアは **p99 レイテンシを隠す**。600M モデルが 335M を 2 ポイント上回るが **クエリあたり 3 倍コスト** ということがある。

---

## 5. Use It — 2026 年の本番スタック

| 状況 | 選択 |
|------|------|
| 英語のみ、高速、API | `text-embedding-3-large` or `voyage-3-large` |
| オープン重み、英語 | `BAAI/bge-large-en-v1.5` |
| オープン重み、多言語 | `BAAI/bge-m3` or `Qwen3-Embedding-8B` |
| 長文脈（32k+） | Voyage-3-large / Cohere embed-v4 / Qwen3-Embedding-8B |
| CPU 推論 | Nomic Embed v2（137M params、MoE） |
| ストレージ制約 | Matryoshka 切り詰め + int8 量子化 |
| キーワード重視 | SPLADE sparse を追加し RRF で dense と融合 |

**2026 年のパターン**: BGE-M3 か text-3-large から始め、自分のドメインで MTEB を回し、**ドメイン特化モデルが 3 ポイント超勝つなら乗り換え**。

---

## 6. Ship It — 残しておくスキル

`outputs/skill-embedding-picker.md`:

```markdown
---
name: embedding-picker
description: コーパス・デプロイ条件に応じて埋め込みモデル・次元・検索モードを選定。
version: 1.0.0
phase: 5
lesson: 22
tags: [nlp, embeddings, retrieval]
---

コーパス（サイズ・言語・ドメイン・平均長）、デプロイ先（cloud / edge / on-prem）、
レイテンシ予算、ストレージ予算を受け取り、以下を出力する:

1. モデル。チェックポイント名 or API 名。一文で理由。
2. 次元。フル / Matryoshka 切り詰め / int8 量子化。ストレージ予算と紐付けて理由。
3. モード。Dense / Sparse / Multi-vector / Hybrid。理由。
4. クエリプリフィクス・テンプレート（モデルカードに要求があれば）。
5. 評価計画。ドメイン関連 MTEB タスク + ホールドアウト nDCG@10。

Matryoshka を 64 次元未満に切り詰める提案はドメイン検証なしには拒否する。
1 万件未満のコーパスへの ColBERTv2 提案は拒否する（オーバーヘッド不釣り合い）。
8k トークン超の長文書を 512 トークン窓モデルに流す設計はフラグを立てる。
```

---

## 7. 練習問題

1. **Easy:** 100 文を `bge-small-en-v1.5` でフル次元（384）と Matryoshka 128 で encode。10 クエリで MRR の劣化を計測。
2. **Medium:** BGE-M3 の dense / sparse / colbert を自ドメインの 500 段落で比較。Recall@10 で勝つのはどれか、RRF 融合は単一モードを超えるか。
3. **Hard:** MTEB を 3 候補モデル × ドメイン上位 2 タスクで実施。MTEB スコア・p99 レイテンシ（100 クエリバッチ）・1M クエリあたりコストを報告し、**Pareto 最適** を選定。

---

## 8. 用語集

| 用語 | よく語られる説明 | 実際の意味 |
|------|-----------------|-----------|
| Dense | 1 ベクトル | テキストごとに固定長ベクトル。コサインでランキング。 |
| Sparse | 学習版 BM25 | 語彙各トークンに重み、大半ゼロ、end-to-end 学習。 |
| Multi-vector | ColBERT 系 | トークンごとに 1 ベクトル、MaxSim スコア。インデックス大、Recall 高。 |
| Matryoshka | ロシア人形トリック | 先頭 $N$ 次元が独立に有効な小ベクトル。 |
| MTEB | 標準ベンチマーク | Massive Text Embedding Benchmark。発足時 56、v2 で 100+ タスク。 |
| BEIR | 検索ベンチマーク | 18 ゼロショット検索タスク。cross-domain 堅牢性で頻繁に引用。 |
| 非対称エンコード | query ≠ doc 経路 | query と document に **別投影** を使うモデル。 |

---

## 9. さらに学ぶ

- **Reimers & Gurevych (2019).** *Sentence-BERT* — bi-encoder 論文。
- **Muennighoff et al. (2022).** *MTEB: Massive Text Embedding Benchmark* — リーダーボード論文。
- **Chen et al. (2024).** *BGE-M3: Multi-lingual, Multi-functionality, Multi-granularity* — 3 モード統一モデル。
- **Kusupati et al. (2022).** *Matryoshka Representation Learning* — 次元ラダー学習。
- **Santhanam et al. (2022).** *ColBERTv2* — late interaction の本番版。
- **MTEB leaderboard on Hugging Face** — ライブランキング。
