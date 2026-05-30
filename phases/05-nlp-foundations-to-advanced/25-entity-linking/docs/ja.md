---
title: "エンティティリンキングと曖昧性解消"
subtitle: "Phase 5 · Lesson 25 — その「Paris」はどの Paris か"
author: "AI Engineering from Scratch"
lang: ja
---

# エンティティリンキング（EL）と曖昧性解消

> NER は **"Paris"** を見つけた。
> Entity Linking が決める: パリ（フランス）？ パリス・ヒルトン？ パリス（テキサス）？ パリス（トロイの王子）？
> リンキングが無ければ、知識グラフは曖昧なまま。

**タイプ:** Build（自前で組む）
**言語:** Python
**前提:** Phase 5 · 06（NER）, Phase 5 · 24（共参照解析）
**所要:** 約 60 分

---

## 1. 何を解く問題か

「Jordan beat the press.」という文。NER は `Jordan` を **PERSON** とタグ付けする。良し。
**しかしどの Jordan か？**

- Michael Jordan（バスケットボール選手）？
- Michael B. Jordan（俳優）？
- Michael I. Jordan（バークレーの ML 教授 — ML 論文でこの混同は実在）？
- Jordan（国名）？
- Jordan（ヘブライ語の名前）？

**Entity Linking（EL）** は、各言及を **知識ベース（KB）の一意なエントリに解決** します。KB は Wikidata / Wikipedia / DBpedia、あるいは自社ドメイン KB。

タスクは 2 段階:

1. **Candidate generation（候補生成）**: "Jordan" に対し、KB のどのエントリが候補か。
2. **Disambiguation（曖昧性解消）**: 文脈から、どの候補が正解か。

両ステップとも学習可能・ベンチマーク済み。**パイプラインは 10 年安定**。変わるのは disambiguator の品質。

---

## 2. 中心となる概念

### 2.1 Candidate generation（候補生成）

言及の表層形（"Jordan"）から、**alias インデックス** で候補を引きます。

> Wikipedia の alias 辞書は固有名詞の大半をカバー。
> 例: `"JFK"` → John F. Kennedy / Jacqueline Kennedy / JFK 空港 / JFK（映画）。

典型的には **1 言及あたり 10〜30 候補** が返る。

### 2.2 Disambiguation（曖昧性解消）— 3 アプローチ

| 世代 | 手法 | 備考 |
|------|------|------|
| **Prior + context (Milne & Witten, 2008)** | $P(\text{entity} \mid \text{mention}) \times \mathrm{context\text{-}sim}(\text{entity}, \text{text})$ | 高速・学習不要・十分強い |
| **Embedding ベース (BLINK, REL, ESS)** | 言及+文脈と候補記述を埋め込み → 最大 cos | **2020〜2024 年の既定** |
| **Generative (GENRE 2021, LLM 2023+)** | エンティティの正規名を **トークン単位で生成**。trie 制約で必ず有効な KB id を出す | 2026 で簡潔に組める |

### 2.3 End-to-end vs パイプライン

最新モデル（ELQ, BLINK, ExtEnD, GENRE）は **NER + 候補生成 + 曖昧性解消を 1 パスで** 実行。
ただし本番では **パイプライン型が依然主流** — コンポーネントを **差し替えできる** から。

### 2.4 2 つの計測値

| 指標 | 何を測る |
|------|---------|
| **Mention recall（候補生成）** | gold 言及のうち、候補リストに正解 KB エントリが含まれている割合。**全パイプラインの天井**。 |
| **Disambiguation accuracy / F1** | 正しい候補が与えられたとき、top-1 が正解の割合。 |

**両方必ず報告**。Disambiguation 99% × Candidate recall 80% は、**全体としては 80% パイプライン**。

### 2.5 図解：EL パイプライン

下図は `"Jordan beat the press"` という入力から、最終 KB エントリに至る流れ。

```{=latex}
\begin{center}
\begin{tikzpicture}[
  txt/.style={draw, rounded corners=2pt, minimum width=3.2cm, minimum height=0.7cm,
              font=\tiny\ttfamily, fill=gray!12, align=center},
  ment/.style={draw, rounded corners=2pt, minimum width=1.5cm, minimum height=0.55cm,
               font=\tiny, fill=yellow!25},
  cand/.style={draw, rounded corners=2pt, minimum width=2.8cm, minimum height=0.55cm,
               font=\tiny, fill=blue!12, align=center},
  picked/.style={draw, rounded corners=2pt, minimum width=2.8cm, minimum height=0.55cm,
                 font=\tiny\bfseries, fill=green!25, align=center, thick},
  rej/.style={draw, rounded corners=2pt, minimum width=2.8cm, minimum height=0.55cm,
              font=\tiny, fill=red!12, align=center},
  arr/.style={->, >=Stealth, thick}
]
  \node[txt] (text) at (0, 4.0) {"Jordan beat the press."};
  \node[ment] (m) at (0, 2.8) {Jordan};
  \draw[arr] (text.south) -- (m.north) node[midway, right, font=\tiny] {NER};

  \node[font=\tiny, anchor=east] at (-3.0, 1.7) {Alias index:};
  \node[cand] (c1) at (0, 1.8) {Q41421\\\tiny Michael Jordan (basketball)};
  \node[cand] (c2) at (0, 1.0) {Q810\\\tiny Jordan (country)};
  \node[cand] (c3) at (0, 0.2) {Q254110\\\tiny Michael B. Jordan (actor)};
  \node[cand] (c4) at (0, -0.6) {Q3308285\\\tiny Michael I. Jordan (ML prof)};

  \draw[arr] (m.south) -- (c1.north);
  \draw[arr] (m.south) -- (c2.north);
  \draw[arr] (m.south) -- (c3.north);
  \draw[arr] (m.south) -- (c4.north);

  \node[font=\small\bfseries, anchor=west] at (4.0, 2.5) {Disambiguator};
  \node[font=\tiny, anchor=west] at (4.0, 2.1) {context "beat the press" を読む};
  \node[picked] (p) at (5.5, 0.5) {Q41421\\\tiny Michael Jordan (basketball)};
  \draw[arr, very thick, green!60!black] (c1.east) to[bend left=10] (p.west);

  \node[font=\tiny, red!70!black, anchor=west] at (4.0, -0.6) {他は文脈不一致で棄却};
\end{tikzpicture}
\end{center}
```

NER で言及スパンが取れ、alias index から 4 つの候補が湧き、**文脈 "beat the press"**（記者会見を切り抜けた / 報道陣を破った）からバスケットボールの Michael Jordan に解決される、という流れ。

---

## 3. Build It — 自前で組む

### 3.1 Wikipedia リダイレクトから alias インデックス

```python
alias_to_entities = {
    "jordan": [
        "Q41421 (Michael Jordan)",
        "Q810 (Jordan, country)",
        "Q254110 (Michael B. Jordan)",
    ],
    "paris": [
        "Q90 (Paris, France)",
        "Q663094 (Paris, Texas)",
        "Q55411 (Paris Hilton)",
    ],
    "apple": [
        "Q312 (Apple Inc.)",
        "Q89 (apple, fruit)",
    ],
}
```

Wikipedia alias データは **約 1,800 万** ペア（alias, entity）。Wikidata ダンプからダウンロードし、転置索引で持つ。

### 3.2 文脈ベースの disambiguation

```python
def disambiguate(mention, context, alias_index, entity_desc):
    candidates = alias_index.get(mention.lower(), [])
    if not candidates:
        return None, 0.0
    context_words = set(tokenize(context))
    best, best_score = None, -1
    for entity_id in candidates:
        desc_words = set(tokenize(entity_desc[entity_id]))
        union = len(context_words | desc_words)
        score = len(context_words & desc_words) / union if union else 0.0
        if score > best_score:
            best, best_score = entity_id, score
    return best, best_score
```

Jaccard 重なりはおもちゃ。**埋め込みコサインに差し替える**。

### 3.3 Embedding ベース（BLINK 風）

```python
from sentence_transformers import SentenceTransformer
encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


def embed_mention(text, mention_span):
    start, end = mention_span
    marked = (f"{text[:start]} [MENTION] {text[start:end]} "
              f"[/MENTION] {text[end:]}")
    return encoder.encode([marked], normalize_embeddings=True)[0]


def embed_entity(entity_id, description):
    return encoder.encode([f"{entity_id}: {description}"],
                          normalize_embeddings=True)[0]
```

- **索引時**: KB の全エンティティを 1 回だけ埋め込む。
- **クエリ時**: 言及 + 文脈を 1 回埋め込み、候補プールに dot 積、最大を取る。

### 3.4 Generative Entity Linking（概念）

**GENRE** は Wikipedia タイトルを **文字単位で生成**。**Constrained decoding**（Lesson 20）で、有効なタイトルしか出力できない。
モダンな後継は **REL-GEN** と **LLM プロンプト + 構造化出力 EL**。

```python
prompt = f"""Text: {text}
Mention: {mention}
List the best Wikipedia title for this mention.
Respond with JSON: {{"title": "..."}}"""
```

Outlines の `choice` でホワイトリスト制約をかければ、**2026 年最も簡潔な EL パイプライン**。

### 3.5 AIDA-CoNLL で評価

AIDA-CoNLL は EL の標準ベンチ:
- 1,393 件の Reuters 記事
- 34k 言及
- Wikipedia エンティティ。

報告:
- **in-KB accuracy** (`P@1`)
- **out-of-KB NIL 検出率**

---

## 4. ハマりどころ

### 4.1 NIL ハンドリング

ある言及は **KB に存在しない**（新興エンティティ、無名人物）。
**間違ったエンティティに当てるくらいなら NIL を予測すべき**。NIL 検出は別指標で測る。

### 4.2 言及境界エラー

上流 NER が部分スパンを取りこぼす（"Bank of America" を `Bank` だけタグ付け）→ EL の recall も連鎖して低下。

### 4.3 人気バイアス

学習済みシステムは **頻出エンティティを過剰予測**。ML 論文中の "Michael I. Jordan" が **バスケの Jordan に飛ぶ** という典型例。

### 4.4 Cross-lingual EL

中国語テキストの言及を英語 Wikipedia エントリにマップ。**多言語エンコーダ** または翻訳ステップが要る。

### 4.5 KB 鮮度

新企業・新イベント・新人物は前年の Wikipedia ダンプには無い。本番には **リフレッシュループ** が必須。

---

## 5. Use It — 2026 年の本番スタック

| 状況 | 選択 |
|------|------|
| 英語汎用 + Wikipedia | BLINK or REL |
| 多言語、KB = Wikipedia | mGENRE |
| 1 日数件、LLM 既定スタックがある | Claude / GPT-4 に候補リスト + 制約 JSON |
| ドメイン KB（医療・法務） | カスタム BERT + KB-aware 検索 + ドメイン fine-tune |
| 超低レイテンシ | exact-match prior のみ（Milne-Witten ベースライン） |
| 研究 SOTA | GENRE / ExtEnD / generative LLM-EL |

**本番パターン**: **NER → coref → 各言及に EL → クラスタを 1 つの正規エンティティに collapse**。出力は **文書あたりエンティティごとに 1 つの KB id**（言及ごとに 1 つではない）。

---

## 6. Ship It — 残しておくスキル

`outputs/skill-entity-linker.md`:

```markdown
---
name: entity-linker
description: KB・候補生成・曖昧性解消・評価を含む EL パイプラインを設計。
version: 1.0.0
phase: 5
lesson: 25
tags: [nlp, entity-linking, knowledge-graph]
---

ユースケース（ドメイン KB、言語、量、レイテンシ予算）を受け取り、以下を出力する:

1. 知識ベース。Wikidata / Wikipedia / カスタム KB。バージョン日付・更新頻度。
2. 候補生成器。Alias-index / embedding / hybrid。Target mention recall @ K。
3. 曖昧性解消器。Prior+context / embedding-based / generative / LLM プロンプト。
4. NIL 戦略。トップスコア閾値 / 分類器 / 明示的 NIL 候補。
5. 評価。Mention recall@30、top-1 accuracy、NIL 検出 F1。

mention-recall ベースライン無しの EL パイプラインは拒否する
（候補生成が正解を含まないと曖昧性解消は評価不能）。
有効 KB id への制約出力なしの LLM プロンプト EL は拒否する。
名前衝突（minority entity）で人気バイアスが効くシステムは、ドメイン fine-tune を要求する。
```

---

## 7. 練習問題

1. **Easy:** Paris / Jordan / Apple の曖昧 10 言及で `code/main.py` の prior+context 解消器を実装。手ラベルで精度を計測。
2. **Medium:** 50 件の曖昧言及を sentence transformer で埋め込み、候補記述との embedding-based 解消を Jaccard と比較。
3. **Hard:** 自社の 1k エンティティ KB（社員 + プロダクト）を構築。NER + EL の end-to-end パイプラインを実装し、100 文で precision / recall。

---

## 8. 用語集

| 用語 | よく語られる説明 | 実際の意味 |
|------|-----------------|-----------|
| Entity linking (EL) | Wikipedia にリンク | 言及を KB の一意エントリにマップ。 |
| Candidate generation | 候補を出す | 言及の妥当 KB エントリのショートリスト。 |
| Disambiguation | 正解を選ぶ | 文脈で候補をスコアリング、勝者を選ぶ。 |
| Alias index | ルックアップ表 | 表層形 → 候補エンティティのマップ。 |
| NIL | KB に無い | 「該当エントリ無し」の明示的予測。 |
| KB | 知識ベース | Wikidata / Wikipedia / DBpedia / ドメイン KB。 |
| AIDA-CoNLL | ベンチマーク | gold エンティティリンク付き 1,393 件の Reuters 記事。 |

---

## 9. さらに学ぶ

- **Milne & Witten (2008).** *Learning to Link with Wikipedia* — prior+context の正典。
- **Wu et al. (2020).** *Zero-shot Entity Linking with Dense Entity Retrieval (BLINK)* — embedding-based の主力。
- **De Cao et al. (2021).** *Autoregressive Entity Retrieval (GENRE)* — constrained decoding + generative EL。
- **Hoffart et al. (2011).** *Robust Disambiguation of Named Entities in Text (AIDA)* — ベンチ論文。
- **REL: An Entity Linker Standing on the Shoulders of Giants (2020)** — オープン本番スタック。
