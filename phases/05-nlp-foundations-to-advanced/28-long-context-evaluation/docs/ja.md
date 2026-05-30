---
title: "長コンテキスト評価 — NIAH / RULER / LongBench / MRCR"
subtitle: "Phase 5 · Lesson 28 — 「広告された window」≠「使える window」"
author: "AI Engineering from Scratch"
lang: ja
---

# 長コンテキスト評価 — NIAH / RULER / LongBench / MRCR

> Gemini 3 Pro は **10M トークン** の context を謳う。1M トークンで 8-needle MRCR は **26.3%** まで落ちる。
> **広告 ≠ 実用**。長コンテキスト評価は、**今リリースしようとしているモデルの実容量** を測る。

**タイプ:** Learn（読み解き）
**言語:** Python
**前提:** Phase 5 · 13（QA）, Phase 5 · 23（Chunking）
**所要:** 約 60 分

---

## 1. 何を解く問題か

200 ページの契約書がある。モデルは「1M トークン context」を謳う。
契約書を貼り付けて訊く: **「解約条項は？」**

モデルは答える。**ただし表紙から答える**。なぜなら解約条項は **120k トークン目に潜んでいて**、モデルが実際には注意を向けていない位置だから。

これが **2026 年の context-capacity ギャップ**。

- **スペックシート**: 1M〜10M。
- **現実**: そのうち **60〜70% が usable**。
- **「usable」はタスク依存**:
  - **Retrieval（単一 needle）**: 広告最大付近まで近似完璧。
  - **Multi-hop / 集約**: 約 128k で多くのモデルが急落。
  - **分散した事実上の推論**: 最初に壊れる。

長コンテキスト評価はこれらの軸を計測します。本レッスンでは **何を測るベンチか・自社用 needle テストの組み方** に名前を付けます。

---

## 2. 中心となる概念

### 2.1 代表ベンチマーク

| ベンチ | 何を測る |
|--------|---------|
| **NIAH (2023)** | "needle"（"the magic word is pineapple" のような事実）を **指定深さ** に埋め、retrieve させる。**Depth × Length** をスイープ。**フロンティアモデルはこれを飽和** — 必要だが十分ではないベースライン。 |
| **RULER (Nvidia, 2024)** | 4 カテゴリ × 13 タスク（retrieval / multi-hop tracing / aggregation / QA）。Context 長設定可（4k〜128k+）。NIAH を飽和するが multi-hop で失敗するモデルを暴く。**2024 年公開時、32k+ を謳う 17 モデルの半分しか 32k で品質を維持できなかった**。 |
| **LongBench v2 (2024)** | 503 件の多選質問、8k〜2M 語 context、6 カテゴリ（single-doc QA / multi-doc QA / long in-context learning / long dialogue / code repo / long structured data）。**現実世界の長コンテキスト挙動向け本番ベンチ**。 |
| **MRCR** | Multi-Round Coreference Resolution。8/24/100-needle 変種。**モデルが attention を保てる事実数** を露出させる。 |
| **NoLiMa** | "Non-lexical needle"。needle とクエリに **語の重なりが無い** — 検索に 1 ステップの意味推論が必要。NIAH より硬い。 |
| **HELMET** | 複数文書を連結し、その中の 1 つから質問。**選択的注意** をテスト。 |
| **BABILong** | bAbI 推論連鎖を無関係な haystack に埋め込む。**haystack 中の推論**（retrieval ではない）を測る。 |

### 2.2 何を報告すべきか

| 値 | 意味 |
|----|------|
| **広告された context window** | スペックシート上の数字。 |
| **Effective retrieval length** | NIAH を閾値（例: 90%）でクリアする長さ。 |
| **Effective reasoning length** | Multi-hop / 集約を閾値でクリアする長さ。 |
| **劣化曲線** | タスク種別ごとに精度 vs 長さをプロット。 |

**スペックシートに載せるべき 2 数値**: **retrieval-effective** と **reasoning-effective**。後者は通常、広告窓の **25〜50%**。

### 2.3 図解：NIAH ヒートマップとタスク階層

下図は左に NIAH の depth × length スイープ（緑＝合格、赤＝失敗）、右に「ベンチ階層」（retrieval → multi-needle → multi-hop → reasoning）を並べた構成。

```{=latex}
\begin{center}
\begin{tikzpicture}[
  cell/.style={draw, minimum width=0.7cm, minimum height=0.55cm, font=\tiny\bfseries},
  pass/.style={cell, fill=green!30},
  warn/.style={cell, fill=yellow!35},
  fail/.style={cell, fill=red!30},
  axis/.style={font=\tiny},
  tier/.style={draw, rounded corners=2pt, minimum width=2.6cm, minimum height=0.55cm,
               font=\tiny, align=center}
]
  \node[axis, anchor=south] at (1.4, 3.0) {NIAH heatmap: depth $\times$ length};
  \node[axis, anchor=east] at (-0.1, 2.4) {1k};
  \node[axis, anchor=east] at (-0.1, 1.8) {16k};
  \node[axis, anchor=east] at (-0.1, 1.2) {128k};
  \node[axis, anchor=east] at (-0.1, 0.6) {1M};

  \node[pass]  at (0.4, 2.4) {1.0};
  \node[pass]  at (1.1, 2.4) {1.0};
  \node[pass]  at (1.8, 2.4) {1.0};
  \node[pass]  at (2.5, 2.4) {1.0};

  \node[pass]  at (0.4, 1.8) {.98};
  \node[pass]  at (1.1, 1.8) {.95};
  \node[pass]  at (1.8, 1.8) {.97};
  \node[pass]  at (2.5, 1.8) {.93};

  \node[pass]  at (0.4, 1.2) {.91};
  \node[warn]  at (1.1, 1.2) {.78};
  \node[warn]  at (1.8, 1.2) {.72};
  \node[pass]  at (2.5, 1.2) {.88};

  \node[warn]  at (0.4, 0.6) {.74};
  \node[fail]  at (1.1, 0.6) {.41};
  \node[fail]  at (1.8, 0.6) {.26};
  \node[warn]  at (2.5, 0.6) {.62};

  \node[axis, anchor=north] at (0.4, 0.25) {d=0};
  \node[axis, anchor=north] at (1.1, 0.25) {.25};
  \node[axis, anchor=north] at (1.8, 0.25) {.50};
  \node[axis, anchor=north] at (2.5, 0.25) {.75};
  \node[axis, anchor=north] at (1.4, -0.2) {depth (lost-in-the-middle)};

  \node[axis, anchor=south] at (7.0, 3.0) {タスク階層（難度上昇 →）};
  \node[tier, fill=green!22]  at (7.0, 2.4) {Single needle (NIAH)};
  \node[tier, fill=yellow!22] at (7.0, 1.8) {Multi-needle (MRCR)};
  \node[tier, fill=orange!25] at (7.0, 1.2) {Multi-hop tracing (RULER)};
  \node[tier, fill=red!22]    at (7.0, 0.6) {Reasoning in haystack (BABILong)};

  \draw[->, >=Stealth, thick, gray] (7.0, 2.1) -- (7.0, 0.9);
  \node[font=\tiny, anchor=west, align=left] at (8.4, 1.5) {精度劣化が\\早く来る};
\end{tikzpicture}
\end{center}
```

左のヒートマップは **「中央の深さ」と「128k〜1M の長さ」で精度が崩れる** 典型像（**lost-in-the-middle** 効果）。右はベンチの難度階層 — **NIAH → MRCR → RULER → BABILong** の順に「同じ context 長でも先に壊れる」。

---

## 3. Build It — 自前で組む

### 3.1 自社ドメイン用 NIAH

```python
def build_haystack(filler_text, needle, depth_ratio, total_tokens):
    if not (0.0 <= depth_ratio <= 1.0):
        raise ValueError(f"depth_ratio must be in [0, 1], got {depth_ratio}")
    if total_tokens <= 0:
        raise ValueError(f"total_tokens must be positive, got {total_tokens}")

    filler_tokens = tokenize(filler_text)
    needle_tokens = tokenize(needle)
    if not filler_tokens:
        raise ValueError("filler_text produced no tokens")

    body_len = max(total_tokens - len(needle_tokens), 0)
    while len(filler_tokens) < body_len:
        filler_tokens = filler_tokens + filler_tokens
    filler_tokens = filler_tokens[:body_len]

    insert_at = min(int(body_len * depth_ratio), body_len)
    haystack = filler_tokens[:insert_at] + needle_tokens + filler_tokens[insert_at:]
    return " ".join(haystack)


def score_niah(model, haystack, question, expected):
    answer = model.complete(
        f"Context: {haystack}\nQ: {question}\nA:", max_tokens=50)
    return 1 if expected.lower() in answer.lower() else 0
```

`depth_ratio ∈ {0, 0.25, 0.5, 0.75, 1.0}` × `total_tokens ∈ {1k, 4k, 16k, 64k}` をスイープ。ヒートマップにプロット → 対象モデルの **NIAH カード** 完成。

### 3.2 Multi-needle 変種

```python
def build_multi_needle(filler, needles, total_tokens):
    depths = [0.1, 0.4, 0.7]
    chunks = [filler[:int(total_tokens * 0.1)]]
    for depth, needle in zip(depths, needles):
        chunks.append(needle)
        next_chunk = filler[int(total_tokens * depth):
                            int(total_tokens * (depth + 0.3))]
        chunks.append(next_chunk)
    return " ".join(chunks)
```

「3 つの magic word を全部挙げよ」のようなクエリは **3 つすべての取得** を要求。**単一 needle の成功は multi-needle の成功を予測しない**。

### 3.3 Multi-hop 変数トレース（RULER 風）

```python
haystack = (
    "X1 = 42. ... (filler) ... "
    "X2 = X1 + 10. ... (filler) ... "
    "X3 = X2 * 2."
)
question = "What is X3?"
```

3 つの代入を **チェーン** する必要がある。フロンティアモデルでも 128k で **50〜70% に落ちる**。

### 3.4 LongBench v2 を自社スタックで

```python
from datasets import load_dataset
longbench = load_dataset("THUDM/LongBench-v2")


def eval_model_on_longbench(model, subset="single-doc-qa"):
    tasks = [x for x in longbench["test"] if x["task"] == subset]
    correct = 0
    for x in tasks:
        answer = model.complete(
            x["context"] + "\n\nQ: " + x["question"], max_tokens=20)
        if normalize(answer) == normalize(x["answer"]):
            correct += 1
    return correct / len(tasks)
```

**カテゴリごとに精度を報告**。集計はタスク間の差を隠す。

---

## 4. ハマりどころ

### 4.1 NIAH だけで評価

1M トークン NIAH に合格しても **multi-hop については何も言えない**。RULER か自社 multi-hop を **必ず併走**。

### 4.2 一様な depth サンプリング

多くの実装が **depth=0.5 だけ** をテスト。`0, 0.25, 0.5, 0.75, 1.0` を網羅 — **lost-in-the-middle** は実在する。

### 4.3 Needle と filler の語彙重複

needle が filler とキーワードを共有していると **retrieval が自明** になる。**NoLiMa 風の非重複 needle** を使う。

### 4.4 レイテンシ無視

1M トークンプロンプトは **prefill に 30〜120 秒**。**TTFT（time-to-first-token）も精度と並べて測定**。

### 4.5 ベンダー自己申告の数値

OpenAI / Google / Anthropic は **自社スコアを公表する**。常に **自社ユースケースで独立に再走** すべき。

---

## 5. Use It — 2026 年の本番スタック

| 状況 | ベンチマーク |
|------|-------------|
| クイックサニティ | 3 深さ × 3 長さのカスタム NIAH |
| 本番モデル選定 | RULER（13 タスク）をターゲット長で |
| 実世界 QA 品質 | LongBench v2 single-doc-QA サブセット |
| Multi-hop 推論 | BABILong or カスタム変数トレース |
| 対話・会話 | MRCR 8-needle をターゲット長で |
| モデルアップグレード回帰 | 固定 NIAH + RULER ハーネス、新モデル毎に走らせる |

**経験則**: **NIAH + 推論タスク 1 つを意図した長さで通すまで、context window を信用しない**。

---

## 6. Ship It — 残しておくスキル

`outputs/skill-long-context-eval.md`:

```markdown
---
name: long-context-eval
description: 対象モデルとユースケースに応じた長コンテキスト評価バッテリを設計。
version: 1.0.0
phase: 5
lesson: 28
tags: [nlp, long-context, evaluation]
---

ターゲットモデル、ターゲット context 長、ユースケースを受け取り、以下を出力する:

1. テスト。NIAH depth × length グリッド、RULER multi-hop、ドメイン特化タスク。
2. サンプリング。各長さで深さ 0, 0.25, 0.5, 0.75, 1.0。
3. 指標。Retrieval 合格率、Reasoning 合格率、TTFT、クエリあたりコスト。
4. カットオフ。Effective retrieval length（90% 合格）と Effective reasoning length（70% 合格）を併報。
5. 回帰。固定ハーネス、モデルアップグレードごとに再走、差分を表面化。

モデルカード単独で context window を信じるのは拒否する。
Multi-hop ワークロードで NIAH-only 評価は拒否する。
ベンダー自己申告の長コンテキストスコアを独立証拠として扱うのは拒否する。
```

---

## 7. 練習問題

1. **Easy:** depth 3 × length 3 の NIAH（0.25/0.5/0.75 × 1k/4k/16k）を任意モデルで走らせ、3×3 ヒートマップをプロット。
2. **Medium:** 3-needle 変種を追加し、各長さでの「3 つ全取得」率を測定。単一 needle 合格率と比較。
3. **Hard:** 64k filler の中に X1→X2→X3 の 3-hop 変数トレースを埋め込み、3 つのフロンティアモデルで精度を測定。モデル別の effective reasoning length を報告。

---

## 8. 用語集

| 用語 | よく語られる説明 | 実際の意味 |
|------|-----------------|-----------|
| NIAH | needle in haystack | filler に事実を埋めて retrieve させる。 |
| RULER | NIAH 強化版 | 13 タスクで retrieval / multi-hop / 集約 / QA を測定。 |
| Effective context | 実容量 | 精度が閾値以上を維持できる長さ。 |
| Lost in the middle | 深さバイアス | 長文中央のコンテンツへ注意が向きにくい現象。 |
| Multi-needle | 複数事実同時 | 複数 needle を埋め、attention のジャグリング能力を測る。 |
| MRCR | 多ラウンド coref | 8/24/100-needle 共参照。Attention 飽和を露出。 |
| NoLiMa | 非語彙的 needle | needle とクエリに語の重なり無し。**推論を強制**。 |

---

## 9. さらに学ぶ

- **Kamradt (2023).** *Needle in a Haystack analysis* — オリジナル NIAH リポジトリ。
- **Hsieh et al. (2024).** *RULER: What's the Real Context Size of Your Long-Context LMs?* — 多タスクベンチ。
- **Bai et al. (2024).** *LongBench v2* — 実世界長コンテキスト eval。
- **Modarressi et al. (2024).** *NoLiMa: Non-lexical needles* — より硬い needle。
- **Kuratov et al. (2024).** *BABILong* — haystack 中の推論。
- **Liu et al. (2024).** *Lost in the Middle: How Language Models Use Long Contexts* — 深さバイアス論文。
