---
title: "テキスト要約（Text Summarization）"
subtitle: "Phase 5 · Lesson 12 — 抜粋型と生成型、別タスク・別の罠"
author: "AI Engineering from Scratch"
lang: ja
---

# テキスト要約（Text Summarization）

> 抜粋型（Extractive）は「**何が書いてあったか**」を伝える。生成型（Abstractive）は「**何を言いたかったか**」を伝える。別タスクで、別の罠を持つ。

**タイプ:** Build（自前で組む）
**言語:** Python
**前提:** Phase 5 · 02（BoW + TF-IDF）, Phase 5 · 11（機械翻訳）
**所要:** 約 75 分

---

## 1. 何を解く問題か

2,000 語のニュース記事がフィードに流れてきた。あなたは 120 語にまとめる必要があります。

選択肢は 2 つ。

- **抜粋型（Extractive）** … 記事の中から重要な文を 3 つ選んで並べる。
- **生成型（Abstractive）** … 内容を読み解いて、自分の言葉で書き直す。

どちらも「要約」と呼ばれますが、**完全に別の問題**。

### 抜粋型 = ランキング問題

文ごとにスコアを付けて上位 $k$ 件を返す。出力は **必ず文法的**（元の文をそのまま使うので）。
リスクは「内容が記事全体に分散しているケース」を取りこぼすこと。

### 生成型 = 生成問題

Transformer が入力に条件付けて新しいテキストを生む。出力は流暢で圧縮率も高い。
リスクは **hallucination（幻覚）** — ソースに無い事実を**自信満々に**でっち上げること。

このレッスンでは両方を作り、それぞれが固有に持つ失敗モードを名付けます。

---

## 2. 中心となる概念

### 2.1 抜粋型 = TextRank

記事を「文をノード、文間類似度を辺の重み」とする **グラフ** とみなし、その上で **PageRank** を回します。
他のあらゆる文と強く繋がっている文 = 内容の中心 = 高スコア。

カノニカル実装は **TextRank**（Mihalcea & Tarau, 2004）。

### 2.2 生成型 = Transformer Encoder-Decoder

文書-要約ペアで BART / T5 / Pegasus を fine-tune。推論時はクロスアテンションで全文書を参照しつつトークンを 1 個ずつ生成。**Pegasus** は gap-sentence pretraining 目的関数のおかげで、要約タスクで fine-tune がほぼ要らないほど強い。

### 2.3 図解：抜粋型 vs 生成型

下図は同じ 5 文の入力に対し、2 つのアプローチがどう振る舞うかを並べたもの。

```{=latex}
\begin{center}
\begin{tikzpicture}[
  sent/.style={draw, rounded corners=2pt, minimum width=1.2cm, minimum height=0.55cm,
               font=\tiny\ttfamily, fill=gray!10},
  picked/.style={sent, fill=blue!25},
  gen/.style={draw, rounded corners=2pt, minimum width=1.4cm, minimum height=0.55cm,
              font=\tiny\ttfamily, fill=orange!25},
  modelbox/.style={draw, rounded corners=2pt, minimum width=2.6cm, minimum height=0.9cm,
                   font=\tiny, align=center},
  arr/.style={->, >=Stealth, thick}
]
  \node[font=\small\bfseries] at (0, 2.4) {Extractive (TextRank)};
  \node[sent]   (a1) at (-2.4, 1.4) {s1};
  \node[picked] (a2) at (-1.2, 1.4) {s2};
  \node[sent]   (a3) at ( 0.0, 1.4) {s3};
  \node[picked] (a4) at ( 1.2, 1.4) {s4};
  \node[sent]   (a5) at ( 2.4, 1.4) {s5};

  \node[modelbox, fill=blue!10] (rank) at (0, 0.2) {PageRank / Sim graph};
  \draw[arr] (a1.south) -- (rank.north);
  \draw[arr] (a2.south) -- (rank.north);
  \draw[arr] (a3.south) -- (rank.north);
  \draw[arr] (a4.south) -- (rank.north);
  \draw[arr] (a5.south) -- (rank.north);

  \node[picked] (o1) at (-0.6, -1.0) {s2};
  \node[picked] (o2) at ( 0.6, -1.0) {s4};
  \draw[arr] (rank.south) -- (o1.north);
  \draw[arr] (rank.south) -- (o2.north);
  \node[font=\tiny, anchor=north] at (0, -1.5) {出力 = 原文のまま};

  \node[font=\small\bfseries] at (8.5, 2.4) {Abstractive (BART/Pegasus)};
  \node[sent] (b1) at ( 6.1, 1.4) {s1};
  \node[sent] (b2) at ( 7.3, 1.4) {s2};
  \node[sent] (b3) at ( 8.5, 1.4) {s3};
  \node[sent] (b4) at ( 9.7, 1.4) {s4};
  \node[sent] (b5) at (10.9, 1.4) {s5};

  \node[modelbox, fill=orange!10] (enc) at (8.5, 0.2) {Encoder + Decoder};
  \draw[arr] (b1.south) -- (enc.north);
  \draw[arr] (b2.south) -- (enc.north);
  \draw[arr] (b3.south) -- (enc.north);
  \draw[arr] (b4.south) -- (enc.north);
  \draw[arr] (b5.south) -- (enc.north);

  \node[gen] (g1) at (7.3, -1.0) {new1};
  \node[gen] (g2) at (8.5, -1.0) {new2};
  \node[gen] (g3) at (9.7, -1.0) {new3};
  \draw[arr] (enc.south) -- (g1.north);
  \draw[arr] (enc.south) -- (g2.north);
  \draw[arr] (enc.south) -- (g3.north);
  \node[font=\tiny, anchor=north, red!70!black] at (8.5, -1.5)
    {出力 = 新しい文（hallucination リスク）};
\end{tikzpicture}
\end{center}
```

左（抜粋型）は元の文を **そのまま並べる** ので、出力に存在する文は必ずソースに存在する → **幻覚は原理的に起きない**。
右（生成型）は新しい文を生む → **流暢だが、ソースに無い主張をすることがある**。

### 2.4 ROUGE 評価

**ROUGE**（Recall-Oriented Understudy for Gisting Evaluation）。

- **ROUGE-1** … unigram の重なり
- **ROUGE-2** … bigram の重なり
- **ROUGE-L** … 最長共通部分列（LCS）

ROUGE-L で **40 = 良い、50 = 例外的**。要約論文は 3 つ全てを報告するのが慣例。実装は `rouge-score`。

---

## 3. Build It — 自前で組む

### 3.1 TextRank（抜粋型）

```python
import math
import re
from collections import Counter


def sentence_split(text):
    return re.split(r"(?<=[.!?])\s+", text.strip())


def similarity(s1, s2):
    w1 = Counter(s1.lower().split())
    w2 = Counter(s2.lower().split())
    intersection = sum((w1 & w2).values())
    denom = math.log(len(w1) + 1) + math.log(len(w2) + 1)
    if denom == 0:
        return 0.0
    return intersection / denom


def textrank(text, top_k=3, damping=0.85, iterations=50, epsilon=1e-4):
    sentences = sentence_split(text)
    n = len(sentences)
    if n <= top_k:
        return sentences

    sim = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i != j:
                sim[i][j] = similarity(sentences[i], sentences[j])

    scores = [1.0] * n
    for _ in range(iterations):
        new_scores = [1 - damping] * n
        for i in range(n):
            total_out = sum(sim[i]) or 1e-9
            for j in range(n):
                if sim[i][j] > 0:
                    new_scores[j] += damping * sim[i][j] / total_out * scores[i]
        if max(abs(s - ns) for s, ns in zip(scores, new_scores)) < epsilon:
            scores = new_scores
            break
        scores = new_scores

    ranked = sorted(range(n), key=lambda k: scores[k], reverse=True)[:top_k]
    ranked.sort()
    return [sentences[i] for i in ranked]
```

ポイント:

- 類似度には log 正規化単語重なり（オリジナル TextRank の流儀）を使用。TF-IDF コサインでも同等。
- damping 0.85、反復 50 は PageRank の既定値。

### 3.2 BART で生成型要約

```python
from transformers import pipeline

summarizer = pipeline("summarization", model="facebook/bart-large-cnn")

article = """(long news article text)"""

summary = summarizer(article, max_length=120, min_length=60, do_sample=False)
print(summary[0]["summary_text"])
```

`bart-large-cnn` は CNN/DailyMail で fine-tune 済み、ニュース調の要約をすぐに吐きます。論文・対話・法務など他ドメインでは Pegasus のドメイン版（`pegasus-pubmed`, `pegasus-arxiv` など）か、自分で fine-tune。

### 3.3 ROUGE 計測

```python
from rouge_score import rouge_scorer

scorer = rouge_scorer.RougeScorer(
    ["rouge1", "rouge2", "rougeL"], use_stemmer=True,
)
scores = scorer.score(reference_summary, generated_summary)
print({k: round(v.fmeasure, 3) for k, v in scores.items()})
```

**ステミングは必ず ON**。OFF だと `running` と `run` が別単語扱いになり、ROUGE が過小評価されます。

### 3.4 ROUGE だけでは足りない（2026）

20 年間 ROUGE が要約評価の主役でしたが、**2026 では単独使用は不十分**。

- **BERTScore** … 文脈埋め込みのコサイン類似度。2023 以降、ROUGE と並んで報告される標準指標。
- **BARTScore** … 評価を生成として扱う。事前学習 BART が要約に与える尤度でスコアリング。
- **MoverScore** … 文脈埋め込み上の Earth Mover's Distance。2025 のベンチで首位。
- **G-Eval** … GPT-4 にコヒーレンス・整合性・流暢さ・関連性を CoT で採点させる LLM-judge プロンプト連鎖。**人手と 80% 一致**。

本番推奨: ROUGE-L（レガシー比較）+ BERTScore（意味重なり）+ G-Eval（コヒーレンス・忠実度）。50〜100 件の人手ラベルで校正してから本番。

### 3.5 忠実性（factuality）の問題

生成型要約は **hallucination リスクを構造的に抱える**。抜粋型は基本的に持ちません（ただし「文を文脈から切り離して引用する」「古い文を選ぶ」などで誤誘導はあり得る）。

#### 名前のある hallucination パターン

| パターン | 例 |
|---------|-----|
| **Entity swap** | ソース「John Smith」 → 要約「John Brown」 |
| **Number drift** | ソース「25,000」 → 要約「25 million」 |
| **Polarity flip** | ソース「rejected the offer」 → 要約「accepted the offer」 |
| **Fact invention** | ソースに CEO の言及無し → 要約「CEO が承認した」 |

#### 効く忠実性評価

- **FactCC** … ソース文と要約文の含意（entailment）を 2 値分類。
- **QA-based factuality** … ソースから答えが取れる質問を QA モデルに投げ、要約版でも同じ答えが出るか確認。
- **Entity-level F1** … 固有名詞集合をソースと要約で比較。要約だけにある固有名詞は **要監査**。

**ユーザー対面 × 事実重要度が高い領域**（ニュース、医療、法務、金融）では、抜粋型を既定にすべき。生成型を使うなら **必ず忠実性チェックを噛ませる**。

---

## 4. Use It — 2026 年の本番スタック

| ユースケース | 推奨 |
|-------------|------|
| 英語ニュース、3-5 文要約 | `facebook/bart-large-cnn` |
| 学術論文 | `google/pegasus-pubmed` or 調整済み T5 |
| 複数文書・長文 | 32k+ 文脈の LLM + プロンプト |
| 対話要約 | `philschmid/bart-large-cnn-samsum` |
| 抜粋型（構造的に hallucination ゼロ） | TextRank or `sumy` の LSA / LexRank |

長文脈の LLM は、計算予算が許せばしばしば専用モデルを上回ります。トレードオフはコストと再現性で、**専用モデルは出力が安定**。

---

## 5. Ship It — 残しておくスキル

`outputs/skill-summary-picker.md`:

```markdown
---
name: summary-picker
description: 抜粋型/生成型・ライブラリ・忠実性チェックを選定する。
version: 1.0.0
phase: 5
lesson: 12
tags: [nlp, summarization]
---

タスク（文書種別、コンプライアンス要件、長さ、計算予算）を受け取り、以下を出力する:

1. アプローチ（抜粋型 or 生成型）と一文での理由。
2. 出発モデル / ライブラリ。`sumy.TextRankSummarizer` / `facebook/bart-large-cnn` /
   `google/pegasus-pubmed` / LLM プロンプト のいずれか。
3. 評価計画。ROUGE-1/2/L（rouge-score + stemming）+ 抽象型なら忠実性チェック。
4. 監視すべき失敗モード 1 つ。生成型ニュース要約では entity swap が最多。
   ソース固有名詞が要約に出ているかを確認。

医療 / 法務 / 金融 / 規制対象では、忠実性ゲート無しの生成型要約は拒否する。
モデル文脈窓を超える入力は chunked map-reduce を要求する（単純な truncation は禁止）。
```

---

## 6. 練習問題

1. **Easy:** 5 件のニュース記事で TextRank を回し、参照要約と ROUGE-L を比較。CNN/DailyMail 風記事で 30〜45 程度が見込み。
2. **Medium:** spaCy で固有名詞を抽出し、ソース→要約の固有名詞 recall と要約→ソースの precision を計算。precision が低ければ **hallucination** の証拠。
3. **Hard:** 50 件の CNN/DailyMail 記事で BART-large-CNN と LLM（Claude / GPT-4）を比較。ROUGE-L、entity F1、コストを報告し、それぞれが勝つ領域を文書化。

---

## 7. 用語集

| 用語 | よく語られる説明 | 実際の意味 |
|------|-----------------|-----------|
| Extractive | 文を選ぶ | ソースの文をそのまま返す。原理的に hallucination 無し。 |
| Abstractive | 書き直す | ソースに条件付けて新しいテキストを生成。hallucination リスクあり。 |
| ROUGE | 要約指標 | n-gram / LCS の重なり。 |
| TextRank | グラフ抜粋 | 文間類似度グラフで PageRank。 |
| Factuality | 事実整合性 | 要約の主張がソースに支持されているか。 |
| Hallucination | でっち上げ | ソースに無い内容を要約が主張する現象。 |

---

## 8. さらに学ぶ

- **Mihalcea & Tarau (2004).** *TextRank: Bringing Order into Texts* — 抜粋型の正典。
- **Lewis et al. (2019).** *BART: Denoising Seq2Seq Pre-training* — BART 論文。
- **Zhang et al. (2019).** *PEGASUS: Gap-sentences Pre-training* — Pegasus 論文。
- **Lin (2004).** *ROUGE: A Package for Automatic Evaluation of Summaries* — ROUGE 原論文。
- **Maynez et al. (2020).** *On Faithfulness and Factuality in Abstractive Summarization* — 忠実性論文。
