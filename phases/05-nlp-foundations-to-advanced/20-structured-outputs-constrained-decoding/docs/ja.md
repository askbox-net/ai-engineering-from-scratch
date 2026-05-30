---
title: "構造化出力と制約付きデコーディング"
subtitle: "Phase 5 · Lesson 20 — 「JSON が返ってくることもある」を「必ず返ってくる」に変える"
author: "AI Engineering from Scratch"
lang: ja
---

# 構造化出力と制約付きデコーディング

> LLM に JSON を頼めば、**たいてい** JSON が返ってくる。本番では「たいてい」が問題になる。
> **Constrained decoding** は、サンプリング前に logits を編集して、「たいてい」を「**必ず**」に変える。

**タイプ:** Build（自前で組む）
**言語:** Python
**前提:** Phase 5 · 17（チャットボット）, Phase 5 · 19（サブワードトークン化）
**所要:** 約 60 分

---

## 1. 何を解く問題か

ある分類器が LLM にこうプロンプトする:

> "Return one of {positive, negative, neutral}."

モデルが返してきたのは:

> "The sentiment is positive — this review is overwhelmingly favorable because the customer explicitly states that they ..."

パーサが落ちる。分類器の F1 は **0.0**。

**自由生成は契約ではなく、提案**。本番システムには契約が要ります。

2026 年には 3 つのレイヤが揃っています。

| 層 | 仕組み | 信頼性 |
|----|--------|--------|
| **プロンプティング** | "Return only the JSON object." と頼む | フロンティアで 〜80%、小モデルでさらに低い |
| **ネイティブ構造化出力 API** | OpenAI `response_format`、Anthropic tool use、Gemini JSON mode | スキーマ対応分は信頼性高い。**ベンダーロックイン**。 |
| **Constrained decoding** | 生成各ステップで logits を編集、**無効トークンを出せないようにする** | **構造的に 100%**。ローカルモデルでも動く。 |

このレッスンでは 3 層すべての直観を作り、**どこで何に手を伸ばすか** に名前を付けます。

---

## 2. 中心となる概念

### 2.1 Constrained Decoding の仕組み

各生成ステップで、

1. LLM が語彙全体（〜100k トークン）の **logit ベクトル** を出す。
2. **Logit Processor** がモデルとサンプラの間に挟まり、現在の文法位置（JSON Schema / regex / CFG）から **有効な次トークン** を計算。
3. 無効トークンの logit を **$-\infty$** に。
4. softmax で残った有効トークンだけに確率質量が集まる。

### 2.2 図解：1 ステップでのマスキング

```{=latex}
\begin{center}
\begin{tikzpicture}[
  bar/.style={draw, minimum width=0.8cm, font=\tiny},
  valid/.style={bar, fill=green!30},
  invalid/.style={bar, fill=red!25, font=\tiny\color{red!70!black}},
  arr/.style={->, >=Stealth, thick}
]
  \node[font=\small\bfseries, anchor=south] at (3.2, 2.6) {生 logits};
  \node[bar, fill=blue!20, minimum height=1.6cm] (l1) at (0.0, 1.5) {};
  \node[bar, fill=blue!20, minimum height=2.0cm] (l2) at (0.9, 1.7) {};
  \node[bar, fill=blue!20, minimum height=1.0cm] (l3) at (1.8, 1.2) {};
  \node[bar, fill=blue!20, minimum height=1.4cm] (l4) at (2.7, 1.4) {};
  \node[bar, fill=blue!20, minimum height=0.6cm] (l5) at (3.6, 1.0) {};
  \node[bar, fill=blue!20, minimum height=1.8cm] (l6) at (4.5, 1.6) {};
  \node[font=\tiny, anchor=north] at (0.0, 0.6) {pos};
  \node[font=\tiny, anchor=north] at (0.9, 0.6) {neg};
  \node[font=\tiny, anchor=north] at (1.8, 0.6) {neutral};
  \node[font=\tiny, anchor=north] at (2.7, 0.6) {The};
  \node[font=\tiny, anchor=north] at (3.6, 0.6) {is};
  \node[font=\tiny, anchor=north] at (4.5, 0.6) {bad};

  \node[font=\large\bfseries] at (5.7, 1.5) {$\Rightarrow$};

  \node[font=\small\bfseries, anchor=south] at (9.2, 2.6) {マスク後};
  \node[valid, minimum height=1.6cm] (m1) at (6.4, 1.5) {};
  \node[valid, minimum height=2.0cm] (m2) at (7.3, 1.7) {};
  \node[valid, minimum height=1.0cm] (m3) at (8.2, 1.2) {};
  \node[invalid, minimum height=0.1cm] (m4) at (9.1, 0.85) {};
  \node[invalid, minimum height=0.1cm] (m5) at (10.0, 0.85) {};
  \node[invalid, minimum height=0.1cm] (m6) at (10.9, 0.85) {};
  \node[font=\tiny, anchor=north] at (6.4, 0.6) {pos};
  \node[font=\tiny, anchor=north] at (7.3, 0.6) {neg};
  \node[font=\tiny, anchor=north] at (8.2, 0.6) {neutral};
  \node[font=\tiny\color{red!70!black}, anchor=north] at (9.1, 0.6) {$-\infty$};
  \node[font=\tiny\color{red!70!black}, anchor=north] at (10.0, 0.6) {$-\infty$};
  \node[font=\tiny\color{red!70!black}, anchor=north] at (10.9, 0.6) {$-\infty$};

  \node[font=\tiny, anchor=north] at (3.2, -0.2)
    {Sentiment スキーマ: \{pos, neg, neutral\} のみ許可};
  \node[font=\tiny, green!50!black, anchor=north] at (9.2, -0.2)
    {softmax 後に有効トークンだけが残る};
\end{tikzpicture}
\end{center}
```

スキーマが許すトークン（pos / neg / neutral）はそのまま、許さないトークン（The / is / bad ...）は **$-\infty$** に潰される。softmax を通すと、**有効トークンだけに確率質量が集まる**。

### 2.3 2026 年の実装

| ライブラリ | アプローチ | 強み | 弱み |
|-----------|-----------|------|------|
| **Outlines** | JSON Schema / regex を **FSM** にコンパイル | 各トークン O(1) でルックアップ | 再帰スキーマは平坦化が必要 |
| **XGrammar / llguidance** | **CFG** エンジン | 再帰 JSON Schema OK、デコードオーバーヘッド極小 | 統合がやや重い |
| **vLLM guided decoding** | 上記をバックエンドに統合 | サーバサイド統合 | 自前推論サーバ前提 |
| **Instructor** | Pydantic ベースのラッパー、**バリデーション失敗時にリトライ** | クロスプロバイダ | logit は触らない、リトライ分のレイテンシ |

> OpenAI は 2025 年の構造化出力実装で **llguidance** を採用したことを公表しています。

### 2.4 反直感的な事実

**Constrained decoding は、非制約生成より速いことが多い**。

理由は 2 つ:

1. **次トークンの探索空間を縮める**。
2. 賢い実装は **強制トークンを生成スキップ** する（`{"name": "` のような scaffolding は **1 バイトずつ確定** している）。

### 2.5 「契約は守った、ロジックは破った」罠 — Field Order

**フィールド順序は、フォーマットではなくロジック**。

```json
// BAD: answer に先にコミットしてから理由を捏造
{"answer": "yes", "reasoning": "because ..."}

// GOOD: 推論 → 結論
{"reasoning": "... therefore ...", "answer": "yes"}
```

JSON Schema 的には両方 valid。しかし「先に書いたフィールドにモデルが **commit**」してしまう挙動があり、`answer` を先に出すと、その後の `reasoning` は「結論を後付けで正当化する文章」になります。**バリデーションはこれを捕まえない**。

---

## 3. Build It — 自前で組む

### 3.1 Regex 制約デコーダ（スクラッチ）

中核は 30 行で書けます。

```python
def mask_logits(logits, valid_token_ids):
    mask = [float("-inf")] * len(logits)
    for tid in valid_token_ids:
        mask[tid] = logits[tid]
    return mask


def generate_constrained(model, tokenizer, prompt, fsm):
    ids = tokenizer.encode(prompt)
    state = fsm.initial_state
    while not fsm.is_accept(state):
        logits = model.next_token_logits(ids)
        valid = fsm.valid_tokens(state, tokenizer)
        logits = mask_logits(logits, valid)
        tok = sample(logits)
        ids.append(tok)
        state = fsm.transition(state, tok)
    return tokenizer.decode(ids)
```

FSM は **「文法のどこまで満たしたか」** を追跡する。`valid_tokens(state, tokenizer)` は、現在の状態から **accepting path を維持できるトークン** だけを返す。

### 3.2 Outlines（JSON Schema）

```python
from pydantic import BaseModel
from typing import Literal
import outlines


class Review(BaseModel):
    sentiment: Literal["positive", "negative", "neutral"]
    confidence: float
    evidence_span: str


model = outlines.models.transformers("meta-llama/Llama-3.2-3B-Instruct")
generator = outlines.generate.json(model, Review)

result = generator(
    "Classify: 'The wait staff was attentive and the food arrived hot.'"
)
print(result)
# Review(sentiment='positive', confidence=0.93,
#        evidence_span='attentive ... hot')
```

**バリデーションエラーゼロ**。FSM が無効出力を到達不能にする。

### 3.3 Instructor（プロバイダ非依存）

```python
import instructor
from anthropic import Anthropic
from pydantic import BaseModel, Field


class Invoice(BaseModel):
    vendor: str
    total_usd: float = Field(ge=0)
    line_items: list[str]


client = instructor.from_anthropic(Anthropic())
invoice = client.messages.create(
    model="claude-opus-4-7",
    max_tokens=1024,
    response_model=Invoice,
    messages=[
        {"role": "user",
         "content": "Extract from: 'Acme Corp $420. Widget, Gizmo.'"},
    ],
)
```

仕組みが違う点に注意:

- Instructor は **logits を触らない**。
- スキーマをプロンプトに埋め込み、出力をパース、バリデーション失敗時に **リトライ（既定 3 回）**。
- 任意プロバイダで動くが、リトライ分のレイテンシ・コストがかかる。**売りはクロスプロバイダ可搬性**。

### 3.4 ベンダーネイティブ API

```python
from openai import OpenAI

client = OpenAI()
response = client.responses.create(
    model="gpt-5",
    input=[{"role": "user", "content": "Classify: 'The food was cold.'"}],
    text={"format": {
        "type": "json_schema",
        "name": "sentiment",
        "schema": {
            "type": "object",
            "required": ["sentiment"],
            "properties": {
                "sentiment": {"type": "string",
                              "enum": ["positive", "negative", "neutral"]}
            },
        },
    }},
)
print(response.output_parsed)
```

**サーバサイド constrained decoding**。Outlines と同等の信頼性で、ローカルモデル管理不要。代償は **ベンダーロックイン**。

---

## 4. ハマりどころ

### 4.1 再帰スキーマ

Outlines は再帰を **固定深さに平坦化**。木構造（コメントスレッド、AST）には **XGrammar / llguidance**（CFG）が必要。

### 4.2 巨大な enum

10,000 候補の enum はコンパイルが遅い／タイムアウト。**Retriever で先に top-k を絞り、そこに制約**。

### 4.3 過度に厳しい文法

`date: "YYYY-MM-DD"` 正規表現を強制すると、欠損日付に対して `"unknown"` を返せず、モデルが **日付を捏造** する。**`null` か sentinel を許容** する。

### 4.4 Premature commitment（早すぎるコミット）

§ 2.5 のフィールド順問題。**reasoning を必ず先に置く**。

### 4.5 スキーマなし JSON モード

純粋な JSON mode は **JSON 構文を保証するだけ**。**スキーマ整合は保証しない**。必ずフルスキーマを与える。

---

## 5. Use It — 2026 年の本番スタック

| 状況 | 選択 |
|------|------|
| OpenAI / Anthropic / Google モデル + 単純スキーマ | ベンダーネイティブ構造化出力 |
| 任意プロバイダ + Pydantic、リトライ許容 | Instructor |
| ローカルモデル、**100% 妥当性必須**、平坦スキーマ | Outlines（FSM） |
| ローカルモデル、再帰スキーマ | XGrammar / llguidance |
| 自前推論サーバ | vLLM guided decoding |
| バッチ処理、リトライ許容 | Instructor + 最安モデル |

---

## 6. Ship It — 残しておくスキル

`outputs/skill-structured-output-picker.md`:

```markdown
---
name: structured-output-picker
description: 構造化出力の方式・スキーマ設計・検証計画を選定する。
version: 1.0.0
phase: 5
lesson: 20
tags: [nlp, llm, structured-output]
---

ユースケース（プロバイダ、レイテンシ予算、スキーマ複雑度、失敗許容度）を受け取り、以下を出力する:

1. 方式。ベンダーネイティブ / Instructor リトライ / Outlines FSM / XGrammar CFG と一文の理由。
2. スキーマ設計。フィールド順（reasoning 先、answer 後）、欠損時の nullable、enum vs regex、必須フィールド。
3. 失敗戦略。最大リトライ数、フォールバックモデル、null の優雅な扱い、OOD 拒否。
4. 検証計画。スキーマ準拠率（目標 100%）、意味的妥当性（LLM-judge）、フィールド網羅率、レイテンシ p50/p99。

answer / decision を reasoning 系より先に置く設計は拒否する。
スキーマ無しの裸 JSON モードは拒否する。
再帰スキーマを FSM-only ライブラリで扱う設計は警告する。
```

---

## 7. 練習問題

1. **Easy:** 小規模オープンモデル（例: Llama-3.2-3B）に制約なしで `Review(sentiment, confidence, evidence_span)` を要求。100 件のレビューで **valid JSON としてパースできる割合** を計測。
2. **Medium:** 同コーパスで Outlines JSON モードを使い、準拠率・レイテンシ・意味的精度を比較。
3. **Hard:** 電話番号正規表現 `\d{3}-\d{3}-\d{4}` 用の制約デコーダをスクラッチ実装。1,000 サンプルで **無効出力ゼロ** を検証。

---

## 8. 用語集

| 用語 | よく語られる説明 | 実際の意味 |
|------|-----------------|-----------|
| Constrained decoding | 妥当出力を強制 | 各生成ステップで無効トークンの logit をマスク。 |
| Logit processor | 制約を実装する関数 | `(logits, state) -> masked_logits`。 |
| FSM | 有限状態機械 | 文法のコンパイル形式。O(1) で次有効トークンを引ける。 |
| CFG | 文脈自由文法 | 再帰を扱える。FSM より表現力高く、ややオーバーヘッドあり。 |
| Schema field order | 順序は関係ある？ | **ある**。最初のフィールドがコミットを起こす。常に reasoning 先・answer 後。 |
| Guided decoding | vLLM の呼称 | 同じ概念、推論サーバに統合。 |
| JSON mode | OpenAI 初期版 | JSON 構文は保証、スキーマ整合は **保証しない**。 |

---

## 9. さらに学ぶ

- **Willard & Louf (2023).** *Efficient Guided Generation for LLMs* — Outlines 論文。
- **XGrammar paper (2024).** 高速 CFG-based constrained decoding。
- **vLLM Structured Outputs docs** — 推論サーバ統合。
- **OpenAI Structured Outputs guide** — API リファレンスと罠。
- **Instructor library docs** — Pydantic + 任意プロバイダ + リトライ。
- **JSONSchemaBench (2025)** — 6 つの制約デコーディングフレームワークのベンチマーク。
