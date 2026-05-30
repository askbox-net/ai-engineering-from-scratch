---
title: "LLM 評価フレームワーク — RAGAS / DeepEval / G-Eval"
subtitle: "Phase 5 · Lesson 27 — LLM-as-judge と信頼の層"
author: "AI Engineering from Scratch"
lang: ja
---

# LLM 評価フレームワーク — RAGAS / DeepEval / G-Eval

> Exact-match と F1 は **意味的同値を取り逃す**。人手レビューは **スケールしない**。
> **LLM-as-judge** が 2026 年の本番解 — ただし **「数値を信じる」までの較正レイヤ付き** で。

**タイプ:** Build（自前で組む）
**言語:** Python
**前提:** Phase 5 · 13（QA）, Phase 5 · 14（IR）
**所要:** 約 75 分

---

## 1. 何を解く問題か

RAG システムが答えた: **"June 29th, 2007."**
ゴールド参照は: **"June 29, 2007."**

- **Exact Match**: 0 点。
- **F1**: 約 75%。
- **人間**: 100 点。

これを **1 万件のテスト** に掛けるとどうなるか。さらに retriever / chunking / prompt / モデルの **変更ごと** に再走するとどうなるか。

要件:

- **意味を理解する** 評価器
- **スケールで安く動く**
- **回帰について嘘をつかない**
- **正しい失敗モードを浮かび上がらせる**

2026 年にはこの問題を抱える 3 フレームワークが定着しています:

| フレームワーク | 役割 |
|---------------|------|
| **RAGAS** | Retrieval-Augmented Generation ASsessment。RAG 用 4 指標（faithfulness / answer-relevance / context-precision / context-recall）。NLI + LLM-judge backend。 |
| **DeepEval** | **LLM 用の pytest**。G-Eval / task-completion / hallucination / bias など多指標。CI/CD ネイティブ。 |
| **G-Eval** | **手法であり、DeepEval の 1 メトリクス**。Chain-of-thought + カスタム基準で 0〜1 採点。 |

3 つともコアは **LLM-as-judge**。このレッスンでは **手法とその信頼層** に名前を付けます。

---

## 2. 中心となる概念

### 2.1 LLM-as-judge

静的指標を **rubric を与えられた LLM** に置き換える。
`(query, context, answer)` を渡し、judge LLM に「faithfulness を 0〜1 で採点せよ」と頼む。

**なぜ効くか**: LLM は **人手判定を僅かなコストで近似**。GPT-4o-mini で **1 件あたり ~$0.003** → 1,000 サンプル regression eval が **$5 以下**。

**サイレントに失敗する 3 つの理由**:

1. **Judge バイアス** … 長い回答・自モデル系列の回答・プロンプトスタイル一致の回答を好む。
2. **JSON パース失敗** … 不正 JSON → NaN スコア → サイレントに aggregate から除外。RAGAS ユーザーがよく踏む。try/except + 明示的失敗モードでガード。
3. **モデルバージョン跨ぎのドリフト** … judge をアップグレードすると **全指標が変わる**。**judge model + version は固定**。

### 2.2 RAG の 4 指標（RAGAS）

| 指標 | 何を問う | バックエンド |
|------|---------|-------------|
| **Faithfulness** | 答えの各主張は取得文脈に裏付けられているか？ | NLI による entailment |
| **Answer relevance** | 答えは質問に応えているか？ | 答えから仮想質問を逆生成 → 実質問と比較 |
| **Context precision** | 取得チャンクのうち、関連していたのは何割？ | LLM-judge |
| **Context recall** | 取得は必要なものを全部持って来たか？ | gold 答えに対し LLM-judge |

### 2.3 G-Eval

**カスタム基準** を定義: 「答えは正しいソースを引用しているか？」
フレームワークが **chain-of-thought 評価ステップに自動展開** し、0〜1 で採点。RAGAS が扱わない **ドメイン固有品質** に適している。

### 2.4 較正（calibration）

> **人手ラベルとの相関を取るまで生のスコアを信じない**。

100 件の手ラベル例を準備 → judge vs human をプロット → **Spearman ρ** を計算。
**ρ < 0.7 なら rubric を見直す**。

### 2.5 図解：LLM-as-judge アーキテクチャ + 4 指標

```{=latex}
\begin{center}
\begin{tikzpicture}[
  inp/.style={draw, rounded corners=2pt, minimum width=2.0cm, minimum height=0.65cm,
              font=\tiny, fill=gray!12, align=center},
  judge/.style={draw, rounded corners=4pt, minimum width=2.6cm, minimum height=1.0cm,
                font=\small\bfseries, fill=orange!22, align=center, thick},
  metr/.style={draw, rounded corners=2pt, minimum width=2.6cm, minimum height=0.55cm,
               font=\tiny, fill=blue!15, align=center},
  cal/.style={draw, rounded corners=2pt, minimum width=2.6cm, minimum height=0.6cm,
              font=\tiny, fill=green!22, align=center},
  arr/.style={->, >=Stealth, thick}
]
  \node[inp] (q) at (-4.0, 3.0) {Query};
  \node[inp] (c) at (-4.0, 2.0) {Context (top-k)};
  \node[inp] (a) at (-4.0, 1.0) {Answer};
  \node[inp] (g) at (-4.0, 0.0) {Gold (任意)};

  \node[judge] (j) at (-0.5, 1.5) {LLM-as-Judge\\\tiny + rubric};

  \draw[arr] (q.east) -- (j.west);
  \draw[arr] (c.east) -- (j.west);
  \draw[arr] (a.east) -- (j.west);
  \draw[arr] (g.east) -- (j.west);

  \node[metr] (m1) at (3.3, 3.0) {Faithfulness\\\tiny (NLI)};
  \node[metr] (m2) at (3.3, 2.0) {Answer relevance\\\tiny (逆生成)};
  \node[metr] (m3) at (3.3, 1.0) {Context precision};
  \node[metr] (m4) at (3.3, 0.0) {Context recall};

  \draw[arr] (j.east) -- (m1.west);
  \draw[arr] (j.east) -- (m2.west);
  \draw[arr] (j.east) -- (m3.west);
  \draw[arr] (j.east) -- (m4.west);

  \node[cal] (h) at (-0.5, -0.8) {Human labels (50-100)};
  \node[font=\tiny, anchor=west, green!50!black] at (1.5, -0.8)
    {Spearman $\rho \geq 0.7$ で信頼};
  \draw[arr, green!50!black, dashed] (h.north) -- (j.south);
\end{tikzpicture}
\end{center}
```

入力 4 種類 → Judge LLM が rubric に従って採点 → 4 指標スコア。
**下段の calibration ループ**（人手ラベルとの Spearman ρ）が「信頼レイヤ」。

---

## 3. Build It — 動かす

### 3.1 NLI で Faithfulness（RAGAS 風）

```python
from typing import Callable
from transformers import pipeline

nli = pipeline("text-classification",
               model="MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli",
               top_k=None)

# llm は prompt -> 生成文字列 を返す callable
LLM = Callable[[str], str]


def atomic_claims(answer: str, llm: LLM) -> list[str]:
    prompt = f"""Break this answer into simple factual claims (one per line):
{answer}
"""
    return llm(prompt).splitlines()


def faithfulness(answer: str, context: str, llm: LLM) -> float:
    claims = atomic_claims(answer, llm)
    if not claims:
        return 0.0
    supported = 0
    for claim in claims:
        result = nli({"text": context, "text_pair": claim})[0]
        entail = next((s for s in result if s["label"] == "entailment"), None)
        if entail and entail["score"] > 0.5:
            supported += 1
    return supported / len(claims)
```

答えを **原子主張に分解** → 取得文脈と NLI で各主張をチェック → **支持された割合**。

### 3.2 Answer relevance

```python
import numpy as np
from sentence_transformers import SentenceTransformer


def answer_relevance(question: str, answer: str, encoder, llm: LLM, n: int = 3) -> float:
    prompt = f"Write {n} questions this answer could be the answer to:\n{answer}"
    generated = [line for line in llm(prompt).splitlines() if line.strip()][:n]
    if not generated:
        return 0.0
    q_emb = np.asarray(encoder.encode([question], normalize_embeddings=True)[0])
    g_embs = np.asarray(encoder.encode(generated, normalize_embeddings=True))
    sims = [float(q_emb @ g_emb) for g_emb in g_embs]
    return sum(sims) / len(sims)
```

答えから **「この答えに対応しうる質問」を逆生成** し、実質問との類似度を見る。**ズレていれば relevance が下がる**。

### 3.3 G-Eval（カスタム指標）

```python
from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCaseParams, LLMTestCase

metric = GEval(
    name="Correctness",
    criteria="The answer should be factually accurate and match the expected output.",
    evaluation_steps=[
        "Read the expected output.",
        "Read the actual output.",
        "List factual claims in the actual output.",
        "For each claim, mark supported or unsupported by the expected output.",
        "Return score = fraction supported.",
    ],
    evaluation_params=[
        LLMTestCaseParams.INPUT,
        LLMTestCaseParams.ACTUAL_OUTPUT,
        LLMTestCaseParams.EXPECTED_OUTPUT,
    ],
)

test = LLMTestCase(
    input="When was the first iPhone released?",
    actual_output="June 29th, 2007.",
    expected_output="June 29, 2007.",
)
metric.measure(test)
print(metric.score, metric.reason)
```

**evaluation_steps が rubric**。暗黙の "score 0-1" プロンプトより、**明示的ステップ** の方が遥かに安定。

### 3.4 CI ゲート

```python
import deepeval
from deepeval.metrics import FaithfulnessMetric, ContextualRelevancyMetric


def test_rag_system():
    cases = load_regression_cases()
    faith = FaithfulnessMetric(threshold=0.85)
    rel = ContextualRelevancyMetric(threshold=0.7)
    for case in cases:
        faith.measure(case)
        assert faith.score >= 0.85, f"faithfulness regression on {case.id}"
        rel.measure(case)
        assert rel.score >= 0.7, f"relevancy regression on {case.id}"
```

pytest ファイルとして配置。PR ごとに走らせ、**回帰でマージをブロック**。

---

## 4. ハマりどころ

### 4.1 較正なし

人手との相関 0.3 の judge は **ノイズ**。リリース前に必ず較正ラン。

### 4.2 自己評価

**生成と評価に同じ LLM** を使うと、スコアが **10〜20% インフレ**。judge は **別モデルファミリ** を使う。

### 4.3 ペア判定の位置バイアス

judge は **先に提示された方を好む**。順序をランダム化して両側で実行。

### 4.4 集計平均が失敗を隠す

平均 0.85 の裏に **5% の致命的失敗** が潜むことがある。**必ず下位分位を確認**。

### 4.5 ゴールドデータセットの腐敗

バージョン管理されていない eval セットが時間とともにドリフト → 縦断比較が壊れる。**変更ごとにタグ付け**。

### 4.6 LLM コスト

スケールでは **judge 呼び出しがコスト支配**。較正閾値を満たす最安モデル（GPT-4o-mini, Claude Haiku, Mistral-small）を選ぶ。

---

## 5. Use It — 2026 年の本番スタック

| ユースケース | フレームワーク |
|-------------|---------------|
| RAG 品質モニタリング | RAGAS（4 指標） |
| CI/CD 回帰ゲート | DeepEval + pytest |
| カスタムドメイン基準 | DeepEval 内の G-Eval |
| オンライン本番トラフィック監視 | RAGAS の reference-free モード |
| 人間介在スポットチェック | LangSmith / Phoenix の annotation UI |
| Red-teaming / 安全性 eval | Promptfoo + DeepEval |

典型スタック: **RAGAS で監視 + DeepEval で CI + G-Eval で新規軸**。3 つを並走させると **有用に意見が割れる**。

---

## 6. Ship It — 残しておくスキル

`outputs/skill-eval-architect.md`:

```markdown
---
name: eval-architect
description: 較正済み judge と CI ゲート付きの LLM 評価計画を設計。
version: 1.0.0
phase: 5
lesson: 27
tags: [nlp, evaluation, rag]
---

ユースケース（RAG / agent / 生成タスク）を受け取り、以下を出力する:

1. 指標。Faithfulness / relevance / context-precision / context-recall + カスタム G-Eval（基準明示）。
2. Judge モデル。名前 + version、コストと精度の根拠。
3. 較正。手ラベル件数、目標 Spearman ρ vs human > 0.7。
4. データセットバージョン管理。タグ戦略、変更ログ、層化。
5. CI ゲート。指標ごとの閾値、回帰ウィンドウ論理、下位分位アラート。

50 件以上の人手ラベルで未検証の judge への依存は拒否する。
同モデルでの生成 + 評価（self-evaluation）は拒否する。
下位 10% を表面化しない aggregate-only 報告は拒否する。
judge アップグレードを並走ベースライン eval なしでデプロイするのはフラグを立てる。
```

---

## 7. 練習問題

1. **Easy:** 既知の幻覚を含む 10 件で RAGAS を走らせ、faithfulness 指標が捕捉するか確認。
2. **Medium:** 50 件の QA 答えを手で 0/1 ラベル付け、G-Eval で採点。Spearman ρ を計算。
3. **Hard:** DeepEval の pytest CI ゲートを実装。意図的に retriever を悪化させ、ゲートが落ちることを確認。下位 10% アラートも実装。

---

## 8. 用語集

| 用語 | よく語られる説明 | 実際の意味 |
|------|-----------------|-----------|
| LLM-as-judge | LLM で採点 | rubric を与えた judge モデルが 0〜1 を返す。 |
| RAGAS | RAG 評価ライブラリ | 4 つの reference-free RAG 指標を提供する OSS。 |
| Faithfulness | 答えは根拠付きか | 答えの主張のうち取得文脈で entail される割合。 |
| Context precision | 取得は関連していたか | top-K のうち実際に関連していた割合。 |
| Context recall | 必要なものを引けたか | gold 答えの主張のうち取得チャンクで支持される割合。 |
| G-Eval | カスタム LLM judge | rubric + CoT 評価ステップ + 0〜1 スコア。 |
| Calibration | 信頼確認 | judge と人手スコアの Spearman ρ。 |

---

## 9. さらに学ぶ

- **Es et al. (2023).** *RAGAS: Automated Evaluation of Retrieval Augmented Generation* — RAGAS 原論文。
- **Liu et al. (2023).** *G-Eval: NLG Evaluation using GPT-4 with Better Human Alignment* — G-Eval 論文。
- **DeepEval docs** — オープン本番スタック。
- **Zheng et al. (2023).** *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena* — バイアス・較正・限界。
- **MLflow GenAI Scorer** — RAGAS / DeepEval / Phoenix を統合するフレームワーク。
