---
title: "対話状態追跡（Dialogue State Tracking）"
subtitle: "Phase 5 · Lesson 29 — タスク指向対話の Hinge"
author: "AI Engineering from Scratch"
lang: ja
---

# 対話状態追跡（Dialogue State Tracking）

> 「北部で安いレストランがいい...いや、moderate にして... あとイタリアンも」
> 3 ターン、3 つの状態更新。**DST はスロット辞書を同期させる** 機構。これが壊れると予約も壊れる。

**タイプ:** Build（自前で組む）
**言語:** Python
**前提:** Phase 5 · 17（チャットボット）, Phase 5 · 20（構造化出力）
**所要:** 約 75 分

---

## 1. 何を解く問題か

タスク指向対話システムでは、**ユーザーのゴールは slot-value ペア集合** で表現されます。

```
{cuisine: italian, area: north, price: moderate}
```

各ターンでユーザーは **スロットを追加 / 変更 / 削除** できる。システムは **会話全体を読んで、現在の状態を正確に出力** しなければなりません。

スロットを 1 つでも間違えば:
- 別のレストランを予約する
- 別のフライトを取る
- 別のカードに請求する

**DST は「ユーザーが言ったこと」と「バックエンドが実行すること」の蝶番**。

### 2026 年に LLM があっても DST が要る理由

- **コンプライアンス領域**（銀行、医療、航空予約）は **決定論的スロット値** を要求する。**自由生成では不可**。
- **Tool-use エージェント** は API 呼び出し前にスロット解決が必要。
- **複数ターンの訂正** は見かけより難しい: 「いや、木曜日にして」。

モダンパイプライン = **古典 DST の概念 + LLM 抽出器 + 構造化出力ガードレール**。

---

## 2. 中心となる概念

### 2.1 タスク構造

**スキーマ** がドメイン（restaurant, hotel, taxi）とそのスロット（cuisine, area, price, people）を定義。
各スロットは:

- **空**
- **クローズドセットの値**（price: {cheap, moderate, expensive}）
- **自由形式の値**（name: "The Copper Kettle"）

### 2.2 2 つの DST 定式化

| 形式 | 仕組み | 性質 |
|------|--------|------|
| **Classification** | 各 (slot, candidate_value) ペアに yes/no を予測 | クローズド語彙向け。2020 以前の標準 |
| **Generation** | 対話履歴からスロット値を **自由テキスト** で生成 | オープン語彙対応。**モダン既定** |

### 2.3 指標 — Joint Goal Accuracy (JGA)

> **全てのスロットが正解** だったターンの割合。**All-or-nothing**。

MultiWOZ 2.4 リーダーボードは 2026 年で **約 83%** がトップ。

### 2.4 アーキテクチャの系譜

| 世代 | 手法 | 備考 |
|------|------|------|
| **ルールベース** | スロット正規表現 + キーワード | 狭ドメインで強い、デバッグ可 |
| **TripPy / BERT-DST** | BERT エンコーディング + コピーベース生成 | LLM 以前の標準 |
| **LDST (LLaMA + LoRA)** | 指示チューニング LLM + domain-slot プロンプト | MultiWOZ 2.4 で ChatGPT 級 |
| **Ontology-free (2024-26)** | スキーマなし、スロット名と値を直接生成 | オープンドメイン対応 |
| **Prompt + 構造化出力 (2024-26)** | LLM + Pydantic スキーマ + constrained decoding | **5 行で本番品質** |

### 2.5 図解：3 ターンの状態更新

下図は 3 ターンの対話で state がどう変化するかを示します。

```{=latex}
\begin{center}
\begin{tikzpicture}[
  utter/.style={draw, rounded corners=2pt, minimum width=5.0cm, minimum height=0.7cm,
                font=\tiny\ttfamily, fill=blue!12, align=left},
  state/.style={draw, rounded corners=2pt, minimum width=4.5cm, minimum height=1.0cm,
                font=\tiny\ttfamily, fill=green!18, align=left},
  upd/.style={draw, rounded corners=2pt, minimum width=2.2cm, minimum height=0.55cm,
              font=\tiny, fill=orange!22, align=center},
  arr/.style={->, >=Stealth, thick}
]
  \node[utter] (u1) at (-2.0, 4.4)
    {Turn 1 (user): "cheap restaurant in the north"};
  \node[state] (s1) at (4.0, 4.4)
    {state: \{area: north,\\
              \phantom{state: \{}price: cheap\}};
  \draw[arr] (u1.east) -- (s1.west);

  \node[utter] (u2) at (-2.0, 3.0)
    {Turn 2 (user): "actually make it moderate"};
  \node[upd] (op2) at (1.3, 3.0) {OVERWRITE\\price};
  \node[state] (s2) at (4.7, 3.0)
    {state: \{area: north,\\
              \phantom{state: \{}price: \textbf{moderate}\}};
  \draw[arr] (u2.east) -- (op2.west);
  \draw[arr] (op2.east) -- (s2.west);

  \node[utter] (u3) at (-2.0, 1.6)
    {Turn 3 (user): "and add Italian"};
  \node[upd] (op3) at (1.3, 1.6) {ADD\\cuisine};
  \node[state] (s3) at (4.7, 1.6)
    {state: \{area: north,\\
              \phantom{state: \{}price: moderate,\\
              \phantom{state: \{}cuisine: \textbf{italian}\}};
  \draw[arr] (u3.east) -- (op3.west);
  \draw[arr] (op3.east) -- (s3.west);

  \node[font=\tiny, anchor=north] at (1.0, 0.6)
    {**触れていないスロットを絶対にリセットしないこと** が不変条件};
\end{tikzpicture}
\end{center}
```

3 ターン経過で `cuisine / area / price` の 3 スロットが揃う。**Turn 2 の "actually..." で price だけ上書き、area は維持される** のがミソ。

### 2.6 古典的失敗モード

| モード | 例 |
|--------|----|
| **ターン間の coreference** | 「最初のオプションにして」 — どの "first" か解決必要 |
| **上書き vs 追加** | 「Italian を追加」 — cuisine を置き換えるのか追加するのか |
| **暗黙の確認** | 「OK, cool」 — 提示された予約を受諾したのか |
| **訂正** | 「いや、19 時で」 — 他スロットをクリアせず時刻だけ更新 |
| **システム発話への参照** | 「はい、それで」 — どの "それ" か |

---

## 3. Build It — 自前で組む

### 3.1 ルールベース スロット抽出器

```python
CUISINE_SYNONYMS = {
    "italian": ["italian", "pasta", "pizza", "italy"],
    "chinese": ["chinese", "chow mein", "noodles"],
}


def extract_cuisine(utterance):
    for canonical, synonyms in CUISINE_SYNONYMS.items():
        if any(syn in utterance.lower() for syn in synonyms):
            return canonical
    return None
```

正規表現 + 類義語辞書で狭ドメインの **約 70% の標準発話** はカバー可能。語彙外で脆い。決定論的なスロット確認には十分。

### 3.2 状態更新ループ

```python
def update_state(state, utterance):
    new_state = dict(state)
    for slot, extractor in SLOT_EXTRACTORS.items():
        value = extractor(utterance)
        if value is not None:
            new_state[slot] = value
    for slot in NEGATION_CLEARS:
        if is_negated(utterance, slot):
            new_state[slot] = None
    return new_state
```

3 つの不変条件:

- **ユーザーが触れていないスロットを絶対にリセットしない**。
- **明示的否定**（"never mind the cuisine"）は **必ずクリア**。
- **ユーザー訂正**（"actually..."）は **追加ではなく上書き**。

### 3.3 LLM 駆動 DST（構造化出力）

```python
from pydantic import BaseModel
from typing import Literal, Optional
import instructor


class RestaurantState(BaseModel):
    cuisine: Optional[Literal["italian", "chinese", "indian", "thai", "any"]] = None
    area: Optional[Literal["north", "south", "east", "west", "center"]] = None
    price: Optional[Literal["cheap", "moderate", "expensive"]] = None
    people: Optional[int] = None
    day: Optional[str] = None


def llm_dst(history, llm):
    prompt = f"""You track the slot values of a restaurant booking across turns.
Dialogue so far:
{render(history)}

Update the state based on the latest user turn. Output only the JSON state."""
    return llm(prompt, response_model=RestaurantState)
```

**Instructor + Pydantic で valid state を保証**。正規表現なし、スキーマ不一致なし、幻覚スロットなし。

### 3.4 JGA 評価

```python
def joint_goal_accuracy(predicted_states, gold_states):
    correct = sum(1 for p, g in zip(predicted_states, gold_states) if p == g)
    return correct / len(predicted_states)
```

較正: **全スロット正解** のターン割合は？ MultiWOZ 2.4 の 2026 トップは **80〜83%**。狭語彙のドメインモデルなら **これを上回る** べき。下回るなら LLM ベースラインに負けている。

### 3.5 訂正の扱い

```python
CORRECTION_CUES = {"actually", "no wait", "on second thought", "change that to"}


def is_correction(utterance):
    return any(cue in utterance.lower() for cue in CORRECTION_CUES)
```

訂正検出時は、**末尾追加ではなく最後に更新したスロットを上書き**。LLM 補助なしでは難しい。

**モダンなパターン**: **毎ターンで履歴全体から state を再生成** する（インクリメンタル更新ではなく）→ **訂正が自然に処理される**。

---

## 4. ハマりどころ

### 4.1 履歴全体再生成のコスト

毎ターン LLM が state を再生成すると **総コスト O(n²)**。**履歴に上限** or **古いターンを要約**。

### 4.2 スキーマドリフト

新スロットを後から追加すると **過去の学習データが壊れる**。**スキーマをバージョン管理**。

### 4.3 大文字小文字

"Italian" vs "italian" vs "ITALIAN" — どこでも **正規化**。

### 4.4 暗黙の継承

ユーザーが既に "4 人で" と指定済みなら、別の時刻リクエストで people をクリアしてはいけない。**履歴を必ず全部渡す**。

### 4.5 自由形式 vs クローズドセット

名前・時刻・住所は自由形式、cuisine・area はクローズド。**スキーマで混在させる**。

---

## 5. Use It — 2026 年の本番スタック

| 状況 | アプローチ |
|------|-----------|
| 狭ドメイン（1〜2 インテント） | ルールベース + 正規表現 |
| 広ドメイン、ラベルあり | LDST（LLaMA + LoRA を MultiWOZ 風データで） |
| 広ドメイン、ラベル無し、本番リリース | LLM + Instructor + Pydantic スキーマ |
| 音声 | ASR + 正規化 + LLM-DST |
| マルチドメイン予約フロー | ドメインごとに Pydantic モデルを持つ schema-guided LLM |
| コンプライアンス | ルールベース primary、LLM fallback + 確認フロー |

---

## 6. Ship It — 残しておくスキル

`outputs/skill-dst-designer.md`:

```markdown
---
name: dst-designer
description: 対話状態トラッカーを設計（スキーマ・抽出器・更新ポリシ・評価）。
version: 1.0.0
phase: 5
lesson: 29
tags: [nlp, dialogue, task-oriented]
---

ユースケース（ドメイン、言語、語彙のオープン性、コンプライアンス要件）を受け取り、以下を出力する:

1. スキーマ。ドメインリスト、ドメインごとのスロット、スロットごとのオープン/クローズ語彙。
2. 抽出器。ルールベース / seq2seq / LLM+Pydantic と理由。
3. 更新ポリシ。全体再生成 / インクリメンタル、訂正処理、否定処理。
4. 評価。Held-out 対話セットで JGA、スロット単位 P/R、最難スロットの混同。
5. 確認フロー。明示的にユーザー確認を求めるタイミング（破壊的アクション、低信頼抽出）。

コンプライアンス対象スロットでルールベース二次チェックなしの LLM-only DST は拒否する。
ユーザー訂正でスロットを巻き戻せない DST は拒否する。
バージョンタグなしのスキーマはフラグを立てる。
```

---

## 7. 練習問題

1. **Easy:** 3 スロット（cuisine / area / price）のルールベース状態トラッカーを実装。10 件の手作り対話で JGA を計測。
2. **Medium:** 同データを Instructor + Pydantic + 小型 LLM で実装、JGA を比較。最難ターンを観察。
3. **Hard:** 両方を実装してルーティング: ルールベース primary、ルールベース信頼度の低い（< 2 スロット）ときに LLM fallback。複合 JGA と推論コスト/ターンを計測。

---

## 8. 用語集

| 用語 | よく語られる説明 | 実際の意味 |
|------|-----------------|-----------|
| DST | 対話状態追跡 | 対話ターン全体で slot-value 辞書を維持。 |
| Slot | ユーザー意図の単位 | バックエンドが必要とする名前付きパラメータ（cuisine, date）。 |
| Domain | タスク領域 | restaurant / hotel / taxi — スロット集合の単位。 |
| JGA | Joint Goal Accuracy | 全スロット正解のターン割合。All-or-nothing。 |
| MultiWOZ | ベンチマーク | Multi-domain WOZ データセット。標準 DST 評価。 |
| Ontology-free DST | スキーマなし | スロット名と値を直接生成、固定リスト無し。 |
| Correction | 「いや...」 | 既に埋まったスロットを上書きするターン。 |

---

## 9. さらに学ぶ

- **Budzianowski et al. (2018).** *MultiWOZ — A Large-Scale Multi-Domain Wizard-of-Oz* — カノニカルベンチ。
- **Feng et al. (2023).** *Towards LLM-driven Dialogue State Tracking (LDST)* — LLaMA + LoRA 指示チューニング。
- **Heck et al. (2020).** *TripPy* — コピーベース DST の主力。
- **King & Flanigan (2024).** *Unsupervised End-to-End Task-Oriented Dialogue with LLMs* — EM ベースの教師なし TOD。
- **MultiWOZ leaderboard** — カノニカル DST 結果。

---

## Phase 5 完走

このレッスンで Phase 5「NLP Foundations to Advanced」は **完結** です。

01 のテキスト処理から始まり、29 の対話状態追跡まで、**NLP の古典から 2026 年の本番現場まで** を一気通貫で学びました。次は **Phase 6 以降** で、より大きな AI システム設計へ進みます。
