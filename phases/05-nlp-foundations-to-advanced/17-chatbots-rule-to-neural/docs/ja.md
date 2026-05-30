---
title: "チャットボット — ルールベースから LLM エージェントへ"
subtitle: "Phase 5 · Lesson 17 — 4 つのパラダイムが解いてきた失敗の系譜"
author: "AI Engineering from Scratch"
lang: ja
---

# チャットボット — ルールベースから LLM エージェントへ

> **ELIZA** はパターンマッチで返した。**DialogFlow** はインテントでルーティングした。**GPT** は重みから答えた。**Claude** はツールを呼び、結果を検証する。
> どの世代も、**前世代の最悪の失敗** を解くために生まれた。

**タイプ:** Learn（読み解き）
**言語:** Python
**前提:** Phase 5 · 13（QA）, Phase 5 · 14（IR）
**所要:** 約 75 分

---

## 1. 何を解く問題か

ユーザーが言う:

> "I want to change my flight."

システムは、

1. **何をしたいのか** を理解する。
2. **何の情報が不足しているか** を把握する。
3. **どう聞き出すか** を決める。
4. **どう実行するか** を組み立てる。

次にユーザーがこう続ける:

> "wait, what if I cancel instead?"

システムは **文脈を保持** したまま、**タスクを切り替え**、**状態を保存** する必要があります。

会話は ML にとって難問です。

- 入力は **オープンエンド**。
- 出力は **複数ターンにわたって整合** していなければならない。
- **世界に作用する**（便を変更する、カードを請求する）必要がある。
- **どのミスもユーザーに直接見える**。

チャットボットのアーキテクチャは、**前世代の失敗が目立ちすぎたから次が生まれた**、という形で 4 世代を経てきました。2026 年の本番は、最後の 2 世代の **ハイブリッド** です。

---

## 2. 中心となる概念

### 2.1 4 つのパラダイム

| 世代 | 代表 | 仕組み | 強み・弱み |
|------|------|--------|-----------|
| **ルールベース** | ELIZA, AIML, DialogFlow | 手書きパターン → 応答テンプレート、インテント分類 + slot-filling | 設計範囲内では完璧。範囲外で即死。**幻覚許容ゼロの領域では今も現役**。 |
| **検索ベース** | FAQ システム | (発話, 応答) ペアを事前埋め込み、最近傍を返却 | 言い換えに強い。生成しないので **幻覚ゼロ**。 |
| **ニューラル (seq2seq)** | Google Meena, FB Blender | 会話ログで encoder-decoder 学習、応答を毎回生成 | 流暢。しかし「I don't know」連発・事実ドリフト・話題逸脱。**2016-2019 年のチャットボットが軒並み失敗した理由**。 |
| **LLM エージェント** | Claude / GPT-4 + tools | LLM を **plan → tool → observe → next-step** のループでラップ | 2026 年の本番アーキテクチャ。RAG で根拠付け、tool call で実行、検証で確定。 |

### 2.2 図解：4 世代の進化

```{=latex}
\begin{center}
\begin{tikzpicture}[
  era/.style={draw, rounded corners=2pt, minimum width=2.6cm, minimum height=1.0cm,
              font=\tiny, align=center},
  fail/.style={font=\tiny, anchor=north, red!70!black, align=center},
  arr/.style={->, >=Stealth, very thick}
]
  \node[era, fill=gray!15]   (e1) at (0.0, 0)  {Rule-based\\\tiny ELIZA / DialogFlow};
  \node[era, fill=blue!15]   (e2) at (3.3, 0)  {Retrieval\\\tiny FAQ encode + NN};
  \node[era, fill=green!15]  (e3) at (6.6, 0)  {Neural seq2seq\\\tiny Meena / Blender};
  \node[era, fill=orange!22] (e4) at (9.9, 0)  {LLM Agent\\\tiny plan + tool + verify};

  \draw[arr] (e1) -- (e2);
  \draw[arr] (e2) -- (e3);
  \draw[arr] (e3) -- (e4);

  \node[fail] at (e1.south) {範囲外で死ぬ\\→ 検索で言い換え対応};
  \node[fail] at (e2.south) {応答が固定\\→ 生成で自然な言葉};
  \node[fail] at (e3.south) {幻覚 / 話題逸脱\\→ Agent で根拠付け};
  \node[font=\tiny, anchor=north, green!50!black] at (e4.south)
    {2026 本番アーキ};
\end{tikzpicture}
\end{center}
```

各世代の下の赤字は **「その世代が抱えた最悪の失敗」**。緑字は「次世代がそれをどう解いたか」。

### 2.3 本番は単一でなく **ハイブリッド**

2026 年の実務では 4 つを **使い分け** ます。

- 認証・破壊的アクション（決済・キャンセル）→ **ルールベース**（fail-safe）
- FAQ → **検索ベース**（幻覚ゼロ）
- 自然な言い回し → **ニューラル生成**
- 曖昧なオープンエンド → **LLM エージェント**

ルーティング層自体は小さな intent classifier で十分です。

---

## 3. Build It — 各層を組む

### 3.1 ルールベース（ELIZA 風）

```python
import re


class RulePattern:
    def __init__(self, pattern, response_template):
        self.regex = re.compile(pattern, re.IGNORECASE)
        self.template = response_template


PATTERNS = [
    RulePattern(r"my name is (\w+)", "Nice to meet you, {0}."),
    RulePattern(r"i (need|want) (.+)", "Why do you {0} {1}?"),
    RulePattern(r"i feel (.+)", "Why do you feel {0}?"),
    RulePattern(r"(.*)", "Tell me more about that."),
]


def rule_based_respond(user_input):
    for pattern in PATTERNS:
        m = pattern.regex.match(user_input.strip())
        if m:
            return pattern.template.format(*m.groups())
    return "I don't understand."
```

ELIZA を 20 行で。"I feel sad" → "Why do you feel sad" のような **反射トリック** は Weizenbaum (1966) のオリジナル。今でも学習価値あり。

### 3.2 検索ベース（FAQ）

```python
from sentence_transformers import SentenceTransformer
import numpy as np


FAQ = [
    ("how do i reset my password", "Go to Settings > Security > Reset Password."),
    ("how do i cancel my order", "Go to Orders, find the order, click Cancel."),
    ("what is your return policy", "30-day returns on unused items, original packaging."),
]


encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
faq_questions = [q for q, _ in FAQ]
faq_embeddings = encoder.encode(faq_questions, normalize_embeddings=True)


def faq_respond(user_input, threshold=0.5):
    q_emb = encoder.encode([user_input], normalize_embeddings=True)[0]
    sims = faq_embeddings @ q_emb
    best = int(np.argmax(sims))
    if sims[best] < threshold:
        return None
    return FAQ[best][1]
```

**閾値で拒否する設計** が肝。十分に近い候補が無ければ `None` を返し、上位ハンドラ（LLM など）にエスカレーション。

### 3.3 ニューラル生成（ベースライン）

```python
from transformers import pipeline

chatbot = pipeline("text2text-generation", model="google/flan-t5-small")

response = chatbot("Respond politely to: Hi there!", max_new_tokens=40)
print(response[0]["generated_text"])
```

2026 年に **単独で本番投入は不可**（矛盾・話題逸脱・事実ナンセンス）。**自然な言い回し担当** としてハイブリッドの中で生きる。

### 3.4 LLM エージェントループ（2026 本番形）

```python
def agent_loop(user_message, tools, llm, max_steps=5):
    history = [{"role": "user", "content": user_message}]
    for _ in range(max_steps):
        response = llm(history, tools=tools)
        tool_call = response.get("tool_call")
        if tool_call:
            tool_name = tool_call.get("name")
            args = tool_call.get("arguments")
            if not isinstance(tool_name, str) or tool_name not in tools:
                history.append({"role": "assistant", "tool_call": tool_call})
                history.append({"role": "tool", "name": str(tool_name),
                                "content": f"error: unknown tool {tool_name!r}"})
                continue
            if not isinstance(args, dict):
                history.append({"role": "assistant", "tool_call": tool_call})
                history.append({"role": "tool", "name": tool_name,
                                "content": f"error: arguments must be a dict"})
                continue
            fn = tools[tool_name]
            result = fn(**args)
            history.append({"role": "assistant", "tool_call": tool_call})
            history.append({"role": "tool", "name": tool_name, "content": result})
        else:
            return response["content"]
    return "I could not complete the task in the step budget."
```

3 つのポイント:

- **Tools** … LLM が呼び出せる関数群。
- **終了条件** … LLM が tool_call ではなく最終回答を返した時点。
- **Step budget** … 曖昧なタスクで無限ループしないためのハードリミット。

本番では追加で:

- **Retrieval-first grounding** … 各 LLM 呼び出し前に関連ドキュメントを注入。
- **Guardrails** … 破壊的アクションは確認なしに実行禁止。
- **Observability** … 全ステップをログ。
- **Evals** … エージェント挙動が仕様に沿っているかを自動チェック。

### 3.5 ハイブリッドルーティング

```python
def hybrid_chat(user_input):
    if is_destructive_action(user_input):
        return structured_flow(user_input)

    faq_answer = faq_respond(user_input, threshold=0.6)
    if faq_answer:
        return faq_answer

    return agent_loop(user_input, tools, llm)


def is_destructive_action(text):
    danger_words = ["delete", "cancel", "charge", "refund", "transfer"]
    return any(w in text.lower() for w in danger_words)
```

**パターン:** 破壊的アクションは決定論的ルール、定型 FAQ は検索、それ以外は LLM エージェント。2026 のカスタマーサポート系で実際に出荷されている構成。

---

## 4. Use It — 2026 年の本番スタック

| ユースケース | アーキテクチャ |
|-------------|---------------|
| 予約・決済・認証 | ルールベース state machine + slot filling |
| カスタマーサポート FAQ | 厳選された回答コーパス上の検索 |
| オープンエンドな質問 | LLM エージェント + RAG + tool call |
| 内部ツール / IDE アシスタント | LLM エージェント + tool call（search / read / write） |
| キャラクター / 同伴チャット | persona system prompt 付き LLM + 知識検索 |

本番では **必ずハイブリッドルーティング**。単一アーキで全リクエストを捌けない。

---

## 5. 今でも本番で出る失敗モード

### 5.1 Confident Fabrication（自信満々の捏造）

LLM エージェントが「実行した」と主張するが、実際は実行されていない。
**対策:** 結果を検証、tool call をログ、成功した tool 返却なしに「やった」と LLM に言わせない。

### 5.2 Prompt Injection（プロンプトインジェクション）

ユーザー入力に system prompt を上書きする文字列を埋め込む攻撃。
**2025 OWASP Top 10 for LLM Applications で LLM01（最上位）**。

2 種類:

- **直接インジェクション** … チャットに直接貼り付け。
- **間接インジェクション** … ドキュメント・メール・tool 出力に潜ませ、エージェントが読んだときに発動。

成功率は環境次第:

- 一般的なツール使用・コーディングベンチで **0.5〜8.5%**。
- 高リスク構成（適応的攻撃 vs AI コーディングエージェント、脆弱なオーケストレーション）で **約 84%**。
- 実 CVE 例: **EchoLeak（CVE-2025-32711, CVSS 9.3）** — Microsoft 365 Copilot のゼロクリック・データ流出脆弱性。攻撃者制御のメールがトリガー。

**対策**:

- ユーザー入力をループ全体で untrusted として扱う。
- tool 呼び出し前にサニタイズ。
- tool 出力を main prompt から **分離**。
- **Plan-Verify-Execute (PVE) パターン** — 先に計画 → 各アクションを計画と照合 → 実行（tool 結果が未計画アクションを注入することを止める）。
- 破壊的アクションはユーザー確認必須。
- tool スコープに **least-privilege**。

プロンプトエンジニアリングだけでは完全には防げない。**外部ランタイム防御層**（LLM Guard、allowlist 検証、semantic anomaly detection）が必要。

### 5.3 その他

| 失敗 | 対策 |
|------|------|
| Scope creep（脱線） | tool 契約を狭く、system prompt をフォーカス、off-task rate の eval |
| 無限ループ | step budget、tool-call de-duplication、"進捗あり?" の LLM judge |
| Context window exhaustion | 古いターンを要約、類似度で過去ターン取得、long-context モデル |

---

## 6. Ship It — 残しておくスキル

`outputs/skill-chatbot-architect.md`:

```markdown
---
name: chatbot-architect
description: 与えられたユースケースに対するチャットボットスタックを設計する。
version: 1.0.0
phase: 5
lesson: 17
tags: [nlp, agents, chatbot]
---

製品文脈（ユーザーニーズ、コンプライアンス制約、利用可能ツール、データ量）を受け取り、以下を出力する:

1. アーキテクチャ。ルールベース / 検索 / ニューラル / LLM エージェント / ハイブリッド（どの経路にどれを割り当てるか明示）。
2. LLM 選定（該当時）。Claude / GPT-4 / Llama-3.1 / Mixtral などのファミリー名と、ツール使用品質・コストの妥当性。
3. グラウンディング戦略。RAG のソース、検索手法（Lesson 14 参照）、tool 契約。
4. 評価計画。タスク成功率、tool 呼び出し正当率、off-task 率、held-out 対話での幻覚率。

決済 / アカウント削除 / データ改変などの破壊的アクションを、構造化確認フローなしの純 LLM エージェントに任せるのは拒否する。
書き込み権限ありエージェントは、プロンプトインジェクション監査を省略するなら拒否する。
```

---

## 7. 練習問題

1. **Easy:** コーヒーショップ注文ボット用に 10 パターンのルールベース応答を実装。複数注文・修正・キャンセル・曖昧意図のエッジケースをテスト。
2. **Medium:** SaaS 製品向けの 50 件 FAQ + LLM フォールバックハイブリッドを構築。100 件の実サポート質問で拒否率と精度を計測。
3. **Hard:** Agent ループに 3 ツール（search / read-user-data / send-email）を実装。プロンプトインジェクション試行を含む 50 シナリオで評価し、off-task 率・タスク失敗率・インジェクション成功有無を報告。

---

## 8. 用語集

| 用語 | よく語られる説明 | 実際の意味 |
|------|-----------------|-----------|
| Intent | ユーザーが何を求めるか | カテゴリラベル（book_flight, reset_password）。ハンドラへルーティング。 |
| Slot | 必要な情報の 1 つ | パラメータ（日付・行き先）。Slot filling = それを聞き出す系列。 |
| RAG | 検索 + 生成 | 関連ドキュメント取得 → LLM 応答を根拠付け。 |
| Tool call | 関数呼び出し | LLM が name + args の構造化呼び出しを emit、ランタイムが実行して返す。 |
| Agent loop | 計画 → 実行 → 検証 | LLM 呼び出しと tool 呼び出しを交互に走らせるコントローラ。 |
| Prompt injection | プロンプト乗っ取り | system prompt を上書きしようとする悪意ある入力。 |

---

## 9. さらに学ぶ

- **Weizenbaum (1966).** *ELIZA — A Computer Program For the Study of Natural Language Communication* — ルールベース原典。
- **Thoppilan et al. (2022).** *LaMDA: Language Models for Dialog Applications* — ニューラルチャット時代後期の Google 論文。
- **Yao et al. (2022).** *ReAct: Synergizing Reasoning and Acting in Language Models* — Agent ループ命名論文。
- **Anthropic.** *Building effective agents* — 2024 本番ガイダンス、2026 でも有効。
- **Greshake et al. (2023).** *Not what you've signed up for* — 間接プロンプトインジェクション論文。
- **OWASP Top 10 for LLM Applications 2025 — LLM01 Prompt Injection** — プロンプトインジェクションを最上位リスクに位置づけた基準。
- **EchoLeak (CVE-2025-32711)** — 間接インジェクションによるゼロクリックデータ流出 CVE の代表例。
