---
title: "質問応答システム（Question Answering）"
subtitle: "Phase 5 · Lesson 13 — Extractive / RAG / Generative の三つどもえ"
author: "AI Engineering from Scratch"
lang: ja
---

# 質問応答システム（Question Answering）

> 現代の QA を形作った 3 系統。**Extractive** はスパン（範囲）を見つけ、**Retrieval-augmented** は文書で根拠付け、**Generative** は答えを生成する。今あるあらゆる AI アシスタントは、この 3 つの混合物。

**タイプ:** Build（自前で組む）
**言語:** Python
**前提:** Phase 5 · 11（機械翻訳）, Phase 5 · 10（Attention）
**所要:** 約 75 分

---

## 1. 何を解く問題か

ユーザーが「最初の iPhone はいつ発売された？」と入力する。
返ってきてほしい答えは **「2007 年 6 月 29 日」**。
「Apple の歴史は長く多岐にわたります」では困る。「2007」と単独で出てきても困る。**直接的・根拠付き・正しい** 答えが欲しい。

過去 10 年、QA を支配してきた 3 つのアーキテクチャ:

| 系統 | 仕組み | 代表ベンチ |
|------|-------|-----------|
| **Extractive QA** | 質問と「答えを含む段落」を与え、段落内の答えの **開始 / 終了インデックス** を予測。 | SQuAD |
| **Open-domain QA** | 段落が与えられない。**最初に検索** → 抽出 or 生成。**今の RAG パイプラインの土台**。 | Natural Questions, TriviaQA |
| **Generative / Closed-book QA** | 大規模 LLM がパラメトリック記憶のみで回答。**検索なし**。推論最速、事実最も信用ならず。 | TriviaQA closed-book |

2026 年のトレンドは **ハイブリッド** — 関連段落を数件検索し、それを根拠に LLM が答える。これがいわゆる **RAG**。検索側は Lesson 14 が深掘りします。本レッスンでは **QA 側** を組み立てます。

---

## 2. 中心となる概念

### 2.1 3 アーキテクチャの図解

下図は同じ質問「When was the first iPhone released?」に対する 3 系統の振る舞いを並べたもの。

```{=latex}
\begin{center}
\begin{tikzpicture}[
  q/.style={draw, rounded corners=2pt, minimum width=2.3cm, minimum height=0.55cm,
            font=\tiny, fill=yellow!25, align=center},
  p/.style={draw, rounded corners=2pt, minimum width=2.3cm, minimum height=0.55cm,
            font=\tiny, fill=blue!12, align=center},
  m/.style={draw, rounded corners=2pt, minimum width=2.3cm, minimum height=0.7cm,
            font=\tiny, fill=gray!18, align=center},
  ans/.style={draw, rounded corners=2pt, minimum width=2.3cm, minimum height=0.55cm,
              font=\tiny\bfseries, fill=green!22, align=center},
  bad/.style={draw, rounded corners=2pt, minimum width=2.3cm, minimum height=0.55cm,
              font=\tiny, fill=red!18, align=center},
  arr/.style={->, >=Stealth, thick}
]
  \node[font=\small\bfseries] at (-3.0, 3.3) {Extractive};
  \node[q] (q1) at (-3.0, 2.5) {Q: When?};
  \node[p] (p1) at (-3.0, 1.6) {Passage};
  \node[m] (m1) at (-3.0, 0.6) {BERT QA\\(start/end)};
  \node[ans] (a1) at (-3.0, -0.4) {June 29, 2007};
  \draw[arr] (q1) -- (p1);
  \draw[arr] (p1) -- (m1);
  \draw[arr] (m1) -- (a1);

  \node[font=\small\bfseries] at (1.8, 3.3) {RAG};
  \node[q] (q2) at (1.8, 2.5) {Q: When?};
  \node[m, fill=blue!18] (r2) at (1.8, 1.6) {Retriever\\(top-k)};
  \node[m] (m2) at (1.8, 0.6) {Reader\\(LLM/BERT)};
  \node[ans] (a2) at (1.8, -0.4) {June 29, 2007\\\tiny [grounded]};
  \draw[arr] (q2) -- (r2);
  \draw[arr] (r2) -- (m2);
  \draw[arr] (m2) -- (a2);

  \node[font=\small\bfseries] at (6.6, 3.3) {Generative};
  \node[q] (q3) at (6.6, 2.5) {Q: When?};
  \node[m, fill=orange!22] (m3) at (6.6, 1.6) {LLM\\(parametric)};
  \node[bad] (a3) at (6.6, 0.6) {June 2007\\\tiny (hallucination risk)};
  \draw[arr] (q3) -- (m3);
  \draw[arr] (m3) -- (a3);
\end{tikzpicture}
\end{center}
```

- **Extractive（左）** … 段落を必須入力に取る。出力は段落内のスパンなので、**構造的に幻覚しない**。代わりに、段落に答えが無いケースを扱えない。
- **RAG（中央）** … 検索器が段落を運び、読み手（reader）が答える。**根拠付きでスケーラブル**。
- **Generative（右）** … LLM の重みだけで答える。**速いが希少 / 最新事実で破綻**。幻覚率は事前学習データ内の事実頻度に反比例。

### 2.2 各系統の中身

#### Extractive

質問と段落を **連結して** Transformer（BERT 系）に入れ、

- **start head** … 答えトークンの開始位置を予測。
- **end head** … 終了位置を予測。

損失はそれぞれの位置のクロスエントロピー。出力は段落内のスパン。

#### Retrieval-Augmented (RAG)

2 ステージ。

1. **Retriever** がコーパスから top-$k$ 段落を取得。
2. **Reader**（extractive または generative）がそれを使って答える。

Retriever / Reader が独立に評価・改善できる点が重要。最近は両者の間に **Reranker** が入る構成が標準。

#### Generative / Closed-book

GPT / Claude / Llama のような decoder-only LLM が、学習済み重みだけで回答。**よくある事実には強く、希少 / 最新事実で壊滅的**。

---

## 3. Build It — 自前で組む

### 3.1 Extractive QA（事前学習モデル）

```python
from transformers import pipeline

qa = pipeline("question-answering", model="deepset/roberta-base-squad2")

passage = (
    "Apple Inc. released the first iPhone on June 29, 2007. "
    "The device was announced by Steve Jobs at Macworld in January 2007."
)
question = "When was the first iPhone released?"

answer = qa(question=question, context=passage)
print(answer)
# {'score': 0.98, 'start': 57, 'end': 70, 'answer': 'June 29, 2007'}
```

`deepset/roberta-base-squad2` は **SQuAD 2.0**（答えが無い質問を含む版）で学習済み。
ただし `pipeline` のデフォルトは、null スコアが勝っても **最高スコアのスパンを返す**。明示的に「答え無し」を返したいなら `handle_impossible_answer=True` を渡し、null > すべてのスパンスコアの場合に空文字列が返るようにする。**いずれの設定でも `score` フィールドを必ず確認** すること。

### 3.2 RAG パイプライン（スケッチ）

```python
from sentence_transformers import SentenceTransformer
import numpy as np

encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

corpus = [
    "Apple Inc. released the first iPhone on June 29, 2007.",
    "Macworld 2007 featured the iPhone announcement by Steve Jobs.",
    "Android launched in 2008 as Google's mobile operating system.",
    "The first iPod was released in 2001.",
]
corpus_embeddings = encoder.encode(corpus, normalize_embeddings=True)


def retrieve(question, top_k=2):
    q_emb = encoder.encode([question], normalize_embeddings=True)
    sims = (corpus_embeddings @ q_emb.T).squeeze()
    order = np.argsort(-sims)[:top_k]
    return [corpus[i] for i in order]


def answer(question):
    passages = retrieve(question, top_k=2)
    combined = " ".join(passages)
    return qa(question=question, context=combined)


print(answer("When was the first iPhone released?"))
```

- **Dense retriever**（Sentence-BERT）で意味的に近い段落を取得。
- **Extractive reader**（RoBERTa-SQuAD）が、連結した上位段落からスパンを抜き出す。

小コーパスはこれで動く。100 万件規模なら **FAISS** か Qdrant / Weaviate / Vespa などのベクトル DB を使う。

### 3.3 Generative + RAG（プロンプト）

```python
def rag_generate(question, llm):
    passages = retrieve(question, top_k=3)
    prompt = f"""Context:
{chr(10).join('- ' + p for p in passages)}

Question: {question}

Answer using only the context above.
If the context does not contain the answer, say "I don't know."
"""
    return llm(prompt)
```

プロンプトの書き方が決定的に効きます。

- 「**コンテキスト内に限って答える**」を明示。
- 「**含まれていなければ "I don't know" と答える**」を明示。

これだけで、素朴プロンプトと比べて **幻覚率が 40〜60% 減** という報告があります。本番ではここに **citation（引用元の明示）・confidence score・構造化出力** を重ねます。

### 3.4 評価指標 — 現実に合うもの

SQuAD 標準指標:

- **EM（Exact Match）** … 正規化後（小文字化、記号除去、冠詞除去）に **完全一致** すれば 1、そうでなければ 0。
- **Token-level F1** … 予測とリファレンスのトークン重なりで F1。部分点あり。

両者とも **パラフレーズに弱い**。例: 「June 29, 2007」と「June 29th, 2007」は EM=0（"29th" が正規化を超える）になりますが、F1 はそれなりに残る、という典型的な減点パターン。

#### 本番 QA で見るべきもの

1. **回答精度** … LLM-judge または人手判定（指標は意味同値を捉えきれない）。
2. **引用精度** … 引用先の段落が本当に答えを支持しているか（文字列突き合わせで自動チェック可）。
3. **拒否較正（refusal calibration）** … 検索された段落に答えが無いとき、システムが正しく「分からない」と返すか。**False confidence rate** を測る。
4. **検索 Recall** … reader を評価する前に、retriever が top-$k$ に正しい段落を入れているかを測る。reader は無い段落を補えない。

### 3.5 RAGAS — 2026 年の本番評価フレームワーク

`RAGAS` は RAG 専用評価ライブラリで、2026 年の出荷時既定。**ゴールド参照無しで** 4 軸スコアを返します。

| 指標 | 何を測る |
|------|---------|
| **Faithfulness（忠実度）** | 答えの各主張が取得コンテキストに含意されているか（NLI ベース）。**主要な幻覚指標**。 |
| **Answer relevance** | 答えが質問に応えているか。答えから仮想質問を逆生成して比較。 |
| **Context precision** | 取得チャンクのうち実際に関連していたのは何割か。低いとプロンプトのノイズが多い。 |
| **Context recall** | 必要な情報が取得セットに揃っていたか。低いと reader は成功できない。 |

リファレンス不要なので、**本番トラフィックでそのまま走らせて回帰検出** ができます。オープンエンドな質問には LLM-as-judge を上乗せ。

```
pip install ragas
```

---

## 4. Use It — 2026 年の本番スタック

| ユースケース | 推奨 |
|-------------|------|
| 段落が与えられて答えを抜く | `deepset/roberta-base-squad2` |
| 固定コーパス、closed-book 不可 | RAG: dense retriever + LLM reader |
| 大規模ドキュメントストア、リアルタイム | RAG + hybrid（BM25+dense）+ reranker（Lesson 14） |
| 会話的 QA（追問あり） | 会話履歴付き LLM + 毎ターン RAG |
| 規制対象・高事実性 | 権威あるコーパス上の **Extractive**。Generative 単独はダメ。 |

Extractive QA は 2026 年では地味な存在ですが、**逐語引用が必須の領域**（法務リサーチ、規制コンプライアンス、監査）では今も第一選択です。

---

## 5. Ship It — 残しておくスキル

`outputs/skill-qa-architect.md`:

```markdown
---
name: qa-architect
description: QA アーキテクチャ・検索戦略・評価計画を選定する。
version: 1.0.0
phase: 5
lesson: 13
tags: [nlp, qa, rag]
---

要件（コーパスサイズ、質問タイプ、事実性要件、レイテンシ予算）を受け取り、以下を出力する:

1. アーキテクチャ。Extractive / RAG-extractive / RAG-generative / closed-book LLM のいずれかと一文の理由。
2. Retriever。なし / BM25 / dense（エンコーダ名を指定）/ hybrid。
3. Reader。SQuAD-tuned モデル / LLM 名 / "domain-fine-tuned DistilBERT" のいずれか。
4. 評価。ベンチには EM + F1、本番には回答精度 + 引用精度 + 拒否較正。何を何で測るかを明示。

規制対象 / コンプライアンス案件で closed-book LLM 回答は拒否する。
検索 recall を計測していない QA システムは拒否する（reader は無い段落を補えない）。
多段推論が必要な質問は HotpotQA 系の専用 retriever を要求する。
```

---

## 6. 練習問題

1. **Easy:** Wikipedia 10 段落で SQuAD パイプラインを動かし、手作りの 10 質問で正解数を計測。クリーンなら 7〜9 正解が見込み。
2. **Medium:** 上位検索スコアが閾値（例: cosine 0.3）未満なら reader を呼ばずに "I don't know" を返す **refusal 分類** を実装。閾値はホールドアウトでチューニング。
3. **Hard:** 1 万件のコーパスで RAG を構築。Hybrid（BM25 + dense）+ RRF 融合（Lesson 14）を入れ、入れない版と回答精度を比較。質問タイプ別の利得を文書化。

---

## 7. 用語集

| 用語 | よく語られる説明 | 実際の意味 |
|------|-----------------|-----------|
| Extractive QA | 答えのスパンを見つける | 段落内の開始 / 終了インデックスを予測。 |
| Open-domain QA | コーパス上の QA | 段落なし。検索 → 回答。 |
| RAG | 検索＋生成 | Retrieval-Augmented Generation。Retriever + Reader。 |
| SQuAD | カノニカル評価 | Stanford QA Dataset。EM + F1。 |
| Hallucination | でっち上げ回答 | 取得文脈で支持されない reader 出力。 |
| Refusal calibration | 黙ることを学ぶ | 答えが無いとき正しく「分からない」と言うこと。 |

---

## 8. さらに学ぶ

- **Rajpurkar et al. (2016).** *SQuAD: 100,000+ Questions for Machine Comprehension* — ベンチマーク論文。
- **Karpukhin et al. (2020).** *Dense Passage Retrieval for Open-Domain QA* — DPR、QA 用 dense retriever の正典。
- **Lewis et al. (2020).** *Retrieval-Augmented Generation* — RAG と命名された論文。
- **Gao et al. (2023).** *Retrieval-Augmented Generation for LLMs: A Survey* — 2023 までの包括サーベイ。
