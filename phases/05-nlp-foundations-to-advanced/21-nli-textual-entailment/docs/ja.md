---
title: "自然言語推論（NLI） — テキスト含意"
subtitle: "Phase 5 · Lesson 21 — 一見地味だが本番では荷重を支える"
author: "AI Engineering from Scratch"
lang: ja
---

# 自然言語推論（NLI） — テキスト含意

> 「**t は h を含意（entail）する**」とは、**t を読んだ人間が h は真と結論づける** こと。
> NLI は **含意 / 矛盾 / 中立** を予測するタスク。表面的には地味だが、**本番では荷重を支える**。

**タイプ:** Learn（読み解き）
**言語:** Python
**前提:** Phase 5 · 05（感情分析）, Phase 5 · 13（QA）
**所要:** 約 60 分

---

## 1. 何を解く問題か

3 つの実問題を見てみます。

- 要約器を作った。要約が出てきた。**幻覚を含んでいないか、どう確認する？**
- チャットボットが「yes」と答えた。**検索された段落がその答えを支持しているか、どう確認する？**
- 1 万件のニュース記事をトピック分類したい。**ラベルゼロ。**モデルは使い回せる？

3 つすべてが、実は **NLI（Natural Language Inference）** に帰着します。

NLI が問うのは:

> **前提 `t` とヒポセシス `h` が与えられたとき、`h` は `t` から含意されるか、矛盾するか、それとも中立（無関係）か**

- **幻覚チェック** … `t` = ソース文書、`h` = 要約の主張。**含意でない = 幻覚**。
- **根拠付き QA** … `t` = 検索された段落、`h` = 生成された答え。**含意でない = 捏造**。
- **ゼロショット分類** … `t` = 文書、`h` = ラベルを文化した命題（"This is about sports"）。**含意 = 予測ラベル**。

**1 つのタスクで 3 つの本番用途**。これが、すべての RAG 評価フレームワークが内部で NLI モデルを使う理由です。

---

## 2. 中心となる概念

### 2.1 3 つのラベル

| ラベル | 定義 | 例（前提: "The cat is on the mat"） |
|--------|------|-----|
| **Entailment（含意）** | $t \Rightarrow h$ | "There is a cat." → 含意 |
| **Contradiction（矛盾）** | $t \Rightarrow \neg h$ | "There is no cat." → 矛盾 |
| **Neutral（中立）** | どちらも言えない | "The cat is hungry." → 中立 |

### 2.2 論理的含意ではなく「自然な含意」

NLI は **Natural** Language Inference — **典型的な読者が推論しそうなこと** であり、厳密な一階述語論理ではありません。

例:
- **NLI**: "John walked his dog" → "John has a dog" を **含意する** と判定。
- **厳密な論理**: 所有関係を公理化しなければ含意とは言えない。

### 2.3 図解：NLI と 3 つの本番用途

下図は、同じ NLI モデルが 3 つのタスクをどう兼ねるかを示します。

```{=latex}
\begin{center}
\begin{tikzpicture}[
  premise/.style={draw, rounded corners=2pt, minimum width=2.6cm, minimum height=0.8cm,
                  font=\tiny, fill=blue!12, align=center},
  hyp/.style={draw, rounded corners=2pt, minimum width=2.6cm, minimum height=0.8cm,
              font=\tiny, fill=orange!18, align=center},
  nlibox/.style={draw, rounded corners=2pt, minimum width=2.0cm, minimum height=0.8cm,
                 font=\small\bfseries, fill=gray!18, align=center},
  ent/.style={draw, rounded corners=2pt, minimum width=1.6cm, minimum height=0.5cm,
              font=\tiny, fill=green!25, align=center},
  con/.style={draw, rounded corners=2pt, minimum width=1.6cm, minimum height=0.5cm,
              font=\tiny, fill=red!22, align=center},
  arr/.style={->, >=Stealth, thick}
]
  \node[premise] (p1) at (-3.7, 3.2)
    {\textbf{Hallucination check}\\source doc};
  \node[hyp]     (h1) at (-3.7, 1.8)
    {summary claim};

  \node[premise] (p2) at (0.0, 3.2)
    {\textbf{Grounded QA}\\retrieved passage};
  \node[hyp]     (h2) at (0.0, 1.8)
    {generated answer};

  \node[premise] (p3) at (3.7, 3.2)
    {\textbf{Zero-shot Cls.}\\document};
  \node[hyp]     (h3) at (3.7, 1.8)
    {"This is about sports"};

  \node[nlibox] (m) at (0, 0.4) {NLI Model\\\tiny (DeBERTa-mnli)};

  \draw[arr] (p1.south) -- (m.north west);
  \draw[arr] (h1.south) -- (m.north west);
  \draw[arr] (p2.south) -- (m.north);
  \draw[arr] (h2.south) -- (m.north);
  \draw[arr] (p3.south) -- (m.north east);
  \draw[arr] (h3.south) -- (m.north east);

  \node[ent] (e) at (-2.0, -0.9) {entail};
  \node[con] (n) at (0.0, -0.9) {neutral};
  \node[con] (c) at (2.0, -0.9) {contradict};

  \draw[arr] (m.south) -- (e.north);
  \draw[arr] (m.south) -- (n.north);
  \draw[arr] (m.south) -- (c.north);

  \node[font=\tiny, anchor=north, green!50!black] at (-2.0, -1.4) {= 忠実};
  \node[font=\tiny, anchor=north, red!70!black] at (2.0, -1.4) {= 幻覚};
\end{tikzpicture}
\end{center}
```

3 つの異なるタスクが、**同じ NLI モデル** に「前提 / ヒポセシス」のペアとして渡される。出力の `entail / neutral / contradict` の解釈は用途ごとに違うが、モデルは 1 本。

### 2.4 代表データセット

| データセット | 年 | 規模・特徴 |
|-------------|----|-----------|
| **SNLI** | 2015 | 570k ペア、画像キャプションを前提に。狭ドメイン。 |
| **MultiNLI** | 2017 | 433k ペア、10 ジャンル。**2026 年の標準学習コーパス**。 |
| **ANLI** | 2019 | Adversarial。人間が既存モデルを **破るために** 作った難問。 |
| **DocNLI, ConTRoL** | 2020-21 | **文書長** の前提。多段推論と長距離推論を試す。 |

### 2.5 アーキテクチャ

Transformer エンコーダ（BERT / RoBERTa / DeBERTa）に

```
[CLS] premise [SEP] hypothesis [SEP]
```

を流し、`[CLS]` 表現を **3-way softmax** に通す。MNLI で学習すると、in-distribution ペアで **90%+ 精度**。

### 2.6 NLI を使ったゼロショット分類の仕組み

文書とラベル候補を受け取り、各ラベルを **ヒポセシスに言語化**（"This text is about sports"）。
含意確率を計算し、**最大** のものを予測ラベルにする。

これが Hugging Face の `zero-shot-classification` パイプラインの中身。

---

## 3. Build It — 動かす

### 3.1 事前学習 NLI モデル

```python
from transformers import pipeline

nli = pipeline("text-classification",
               model="facebook/bart-large-mnli",
               top_k=None)  # 全ラベル返す（旧 return_all_scores=True の置換）

premise = "The cat is sleeping on the couch."
hypothesis = "There is a cat in the room."

result = nli({"text": premise, "text_pair": hypothesis})[0]
print(result)
# [{'label': 'entailment',    'score': 0.97},
#  {'label': 'neutral',       'score': 0.02},
#  {'label': 'contradiction', 'score': 0.01}]
```

本番 NLI の既定は `facebook/bart-large-mnli` と `microsoft/deberta-v3-large-mnli`。**DeBERTa-v3 がリーダーボード首位**。

### 3.2 ゼロショット分類

```python
zs = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")

text = "The stock market rallied after the central bank cut interest rates."
labels = ["finance", "sports", "politics", "technology"]

result = zs(text, candidate_labels=labels)
print(result)
# {'labels': ['finance', 'politics', 'technology', 'sports'],
#  'scores': [0.92, 0.05, 0.02, 0.01]}
```

既定テンプレートは `"This example is about {label}."`。`hypothesis_template` で差し替え可能。**学習データ不要・fine-tune 不要**。

### 3.3 RAG の忠実性チェック

```python
def is_faithful(answer, context, threshold=0.5):
    result = nli({"text": context, "text_pair": answer})[0]
    entail = next(s for s in result if s["label"] == "entailment")
    return entail["score"] > threshold
```

これが **RAGAS faithfulness** の核。生成された答えを **原子主張** に分解し、それぞれを取得文脈と NLI でチェックし、含意の割合を報告する、というのが標準パイプライン。

### 3.4 手作り NLI 分類器（概念実証）

学習データ無しで作るなら、**語彙重なり + 否定検出** という素朴な実装でも形にはなります（`code/main.py` 参照）。

- Transformer モデルに **競合する精度は出ない**。
- ただしタスクの形（**2 つのテキスト入力 → 3-way ラベル、損失 = `{entail, contradict, neutral}` 上のクロスエントロピー**）は明確に見える。

---

## 4. ハマりどころ

### 4.1 Hypothesis-only ショートカット

モデルが **ヒポセシスだけ** を見て SNLI で **60% 精度** を出すことがある。"not"/"nobody"/"never" が contradiction と相関するため。ラベルリーク検出の強力なベースラインとして覚えておく。

### 4.2 Lexical overlap heuristic

「すべての部分系列は含意される」というヒューリスティックは SNLI を通るが **HANS / ANLI で破綻**。**adversarial benchmark を必ず併用** する。

### 4.3 文書長での劣化

単文 NLI モデルは、**文書長の前提で F1 が 20 以上落ちる**。長文脈には DocNLI 学習モデルを。

### 4.4 ゼロショットのテンプレート感度

`"This example is about {label}"` vs `"{label}"` vs `"The topic is {label}"` で **精度が 10 ポイント以上** 揺れることがある。テンプレートは必ずチューニング。

### 4.5 ドメインミスマッチ

MNLI は一般英語で学習。**法務 / 医療 / 科学** にはドメイン特化版（SciNLI, MedNLI）を使う。

---

## 5. Use It — 2026 年の本番スタック

| ユースケース | モデル |
|-------------|--------|
| 汎用 NLI | `microsoft/deberta-v3-large-mnli` |
| 高速 / エッジ | `cross-encoder/nli-deberta-v3-base` |
| ゼロショット分類（軽量） | `facebook/bart-large-mnli` |
| 文書レベル NLI | `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` |
| 多言語 | `MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli` |
| RAG の幻覚検出 | RAGAS / DeepEval 内の NLI 層 |

**2026 年のメタパターン**: NLI はテキスト理解の **ガムテープ**。「A が B を支持するか?」「A が B と矛盾するか?」が必要になったら、**別の LLM 呼び出しを足す前に、まず NLI に手を伸ばす**。

---

## 6. Ship It — 残しておくスキル

`outputs/skill-nli-picker.md`:

```markdown
---
name: nli-picker
description: 分類 / 忠実性 / ゼロショットタスクに対し NLI モデル・ラベルテンプレ・評価を選定。
version: 1.0.0
phase: 5
lesson: 21
tags: [nlp, nli, zero-shot]
---

ユースケース（忠実性チェック / ゼロショット分類 / 文書レベル推論）を受け取り、以下を出力する:

1. モデル。NLI チェックポイント名。ドメイン・長さ・言語との適合理由。
2. テンプレート（ゼロショット時）。言語化パターンと例。
3. 閾値。決定ルールの含意確率カットオフ。較正に基づく理由。
4. 評価。ホールドアウト精度 + hypothesis-only ベースライン + adversarial サブセット。

100 件のラベル付きサニティチェックなしでゼロショット分類のリリースは拒否する。
文書長の前提に文単位 NLI モデルを使う設計は拒否する。
「NLI が幻覚を解決する」という主張はフラグを立てる（**減らすが、なくしはしない**）。
```

---

## 7. 練習問題

1. **Easy:** 3 クラスを網羅した手作り 20 ペアで `facebook/bart-large-mnli` を評価。"I did not eat the cake" vs "I ate the cake" のような **subsequence trap** を仕込んで、モデルが崩壊するか確認。
2. **Medium:** AG News 見出し 100 件で、3 種のテンプレートの精度を比較し、揺れ幅を報告。
3. **Hard:** RAG 忠実性チェッカーを構築（原子主張分解 + 各主張 NLI）。50 件の RAG 生成回答で、人手ラベル比 false-positive / false-negative 率を計測。

---

## 8. 用語集

| 用語 | よく語られる説明 | 実際の意味 |
|------|-----------------|-----------|
| NLI | Natural Language Inference | 前提-ヒポセシス関係の 3-way 分類。 |
| RTE | Recognizing Textual Entailment | NLI の古い呼び名。同じタスク。 |
| Entailment | "t が h を含意" | 典型的読者が "h は真" と推論する。 |
| Contradiction | "t が h を排除" | 典型的読者が "h は偽" と推論する。 |
| Neutral | "判定不能" | t から h への推論ができない。 |
| ゼロショット分類 | NLI を分類器に | ラベルをヒポセシスに言語化、含意確率 argmax。 |
| Faithfulness | 答えは支持されているか | (取得文脈, 生成回答) ペアでの NLI。 |

---

## 9. さらに学ぶ

- **Bowman et al. (2015).** *A large annotated corpus for learning natural language inference* — SNLI。
- **Williams, Nangia, Bowman (2017).** *A Broad-Coverage Challenge Corpus* — MultiNLI。
- **Nie et al. (2019).** *Adversarial NLI* — ANLI。
- **Yin, Hay, Roth (2019).** *Benchmarking Zero-shot Text Classification* — NLI を分類器に転用。
- **He et al. (2021).** *DeBERTa: Decoding-enhanced BERT with Disentangled Attention* — 2026 NLI の主力。
