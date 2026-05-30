---
title: "関係抽出と知識グラフ構築"
subtitle: "Phase 5 · Lesson 26 — エッジを引いてグラフにする"
author: "AI Engineering from Scratch"
lang: ja
---

# 関係抽出（RE）と知識グラフ構築

> NER がエンティティを見つけ、Entity Linking がそれらを KB に固定した。
> Relation Extraction は **エンティティ間のエッジ** を見つける。
> 知識グラフ = **ノード + エッジ + provenance（出所）** の総和。

**タイプ:** Build（自前で組む）
**言語:** Python
**前提:** Phase 5 · 06（NER）, Phase 5 · 25（Entity Linking）
**所要:** 約 60 分

---

## 1. 何を解く問題か

アナリストが読む: **"Tim Cook became CEO of Apple in 2011."**

ここに 4 つの事実が埋まっている:

- `(Tim Cook, role, CEO)`
- `(Tim Cook, employer, Apple)`
- `(Tim Cook, start_date, 2011)`
- `(Apple, type, Organization)`

**Relation Extraction (RE)** は、自由文を **構造化トリプル `(subject, relation, object)`** に変換します。
コーパス全体で集約すれば **知識グラフ**、それを問い合わせれば **RAG・分析・コンプライアンス監査** の基盤になります。

### 2026 年の問題

LLM は **熱心にトリプルを抽出する** — **熱心すぎる**。原文に支持されないトリプルを幻覚する。
**provenance（出所）が無ければ、実トリプルと尤もらしいフィクションを区別できない**。

2026 年の答えは **AEVS 系** の "anchor and verify" パイプライン。

---

## 2. 中心となる概念

### 2.1 トリプルの形

$$
(\text{subject\_entity}, \;\text{relation\_type}, \;\text{object\_entity})
$$

relation は **クローズドオントロジー**（Wikidata properties, FIBO, UMLS）か **オープン集合**（OpenIE 風、何でも）から来る。

### 2.2 3 つの抽出アプローチ

| 世代 | 仕組み | 性質 |
|------|--------|------|
| **ルール / パターン** | Hearst パターン "X such as Y" → `(Y, isA, X)`、手書き regex | 脆い、高精度、説明可能 |
| **教師あり分類器** | 2 つのエンティティ言及のペアから関係を固定セットから予測。TACRED / ACE / KBP で学習 | 2015〜2022 年の標準 |
| **Generative LLM** | LLM にトリプルを出力させる | 既定で動くが、**provenance 無しだと幻覚** |

### 2.3 AEVS（2026）— 4 ステージで幻覚を抑える

> **A**nchor → **E**xtract → **V**erify → **S**upplement

| ステージ | 何をする |
|---------|---------|
| **Anchor** | エンティティスパン・関係句スパンを **正確な文字位置** で識別 |
| **Extract** | アンカースパンに紐づけてトリプルを生成 |
| **Verify** | 各トリプル要素を **原文と再照合**、支持されないものを棄却 |
| **Supplement** | カバレッジパス: アンカーされたスパンを取りこぼしていないか確認 |

幻覚率は急減。計算は余分にかかるが、**監査可能**。

### 2.4 オープン vs クローズドのトレードオフ

| 種類 | 強み | 弱み |
|------|------|------|
| **クローズドオントロジー** | プロパティリストが固定（Wikidata の 11,000+）。予測可能・クエリ可能。 | 新規関係を発明できない |
| **Open IE** | 任意の動詞句を関係に。高 Recall。 | 低 Precision、クエリしづらい |

本番では **混ぜる**: Open IE で発見 → 主グラフへマージ前にクローズドオントロジーへ正規化。

### 2.5 図解：text → triples → knowledge graph

```{=latex}
\begin{center}
\begin{tikzpicture}[
  txt/.style={draw, rounded corners=2pt, minimum width=8.5cm, minimum height=0.7cm,
              font=\tiny\ttfamily, fill=gray!12, align=left},
  trip/.style={draw, rounded corners=2pt, font=\tiny\ttfamily, fill=blue!12,
               minimum height=0.5cm, align=center},
  node/.style={draw, rounded corners=8pt, font=\small\bfseries, align=center,
               minimum width=1.7cm, minimum height=0.7cm, thick},
  ner/.style={node, fill=orange!22},
  org/.style={node, fill=blue!18},
  yr/.style={node, fill=green!22},
  edge/.style={->, >=Stealth, thick},
  rel/.style={font=\tiny, midway, fill=white, inner sep=1pt}
]
  \node[txt] at (0, 4.6) {"Tim Cook became CEO of Apple in 2011."};

  \node[trip] (t1) at (-3.5, 3.6) {(Tim Cook, role, CEO)};
  \node[trip] (t2) at (-0.5, 3.6) {(Tim Cook, employer, Apple)};
  \node[trip] (t3) at ( 2.8, 3.6) {(Tim Cook, start\_date, 2011)};

  \draw[edge, gray] (-2.0, 4.3) -- (t1.north);
  \draw[edge, gray] ( 0.5, 4.3) -- (t2.north);
  \draw[edge, gray] ( 2.5, 4.3) -- (t3.north);

  \node[ner] (cook)  at (-3.5, 1.6) {Tim Cook};
  \node[org] (apple) at ( 0.5, 1.6) {Apple};
  \node[yr]  (year)  at ( 0.5, -0.2) {2011};
  \node[node, fill=orange!12] (ceo) at (-3.5, -0.2) {CEO};

  \draw[edge] (cook) -- (ceo)   node[rel] {role};
  \draw[edge] (cook) -- (apple) node[rel] {employer};
  \draw[edge] (cook.south east) to[bend right=20] node[rel] {start\_date} (year.west);

  \node[font=\tiny, anchor=north] at (0, -0.9)
    {ノード = エンティティ（NER + EL で正規化）、エッジ = 関係（RE）};
\end{tikzpicture}
\end{center}
```

1 文 → 3 トリプル → ノード 4 個＋ラベル付きエッジ 3 本のサブグラフ。コーパス全体で集約すると **知識グラフ** になる。

---

## 3. Build It — 自前で組む

### 3.1 パターンベース抽出

```python
PATTERNS = [
    (r"(?P<s>[A-Z]\w+) (?:is|was) (?:a|an|the) (?P<o>[A-Z]?\w+)", "isA"),
    (r"(?P<s>[A-Z]\w+) (?:is|was) born in (?P<o>\w+)", "bornIn"),
    (r"(?P<s>[A-Z]\w+) works? (?:at|for) (?P<o>[A-Z]\w+)", "worksAt"),
    (r"(?P<s>[A-Z]\w+) founded (?P<o>[A-Z]\w+)", "founded"),
]
```

`code/main.py` に完全なおもちゃ実装あり。**Hearst パターンは今もドメイン特化パイプラインで現役** — **デバッグ可能** だから。

### 3.2 教師あり関係分類（REBEL）

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification

tok = AutoTokenizer.from_pretrained("Babelscape/rebel-large")
model = AutoModelForSequenceClassification.from_pretrained("Babelscape/rebel-large")

text = "Tim Cook was born in Alabama. He later became CEO of Apple."
encoded = tok(text, return_tensors="pt", truncation=True)
output = model.generate(**encoded, max_length=200)
triples = tok.batch_decode(output, skip_special_tokens=False)
```

**REBEL** は seq2seq の関係抽出器:
- 入力: テキスト。
- 出力: **Wikidata プロパティ id 形式の** トリプル。
- distant supervision データで学習済み。
- オープン重みの標準ベースライン。

### 3.3 LLM プロンプト抽出（アンカー付き）

```python
prompt = f"""Extract (subject, relation, object) triples from the text.
For each triple, include the exact character span in the source text.

Text: {text}

Output JSON:
[{{"subject": {{"text": "...", "span": [start, end]}},
   "relation": "...",
   "object":  {{"text": "...", "span": [start, end]}}}}, ...]

Only include triples fully supported by the text. No inference beyond what is stated.
"""
```

返却された **全 span を原文と照合**。`text[start:end] != triple_entity` なら **棄却**。これが AEVS の "Verify" の最小形。

### 3.4 クローズドオントロジーに正規化

```python
RELATION_MAP = {
    "is the CEO of": "P169",   # chief executive officer
    "was born in":   "P19",    # place of birth
    "founded":       "P112",   # founded by (主語/目的語反転)
    "works at":      "P108",   # employer
}


def canonicalize(relation):
    rel_low = relation.lower().strip()
    if rel_low in RELATION_MAP:
        return RELATION_MAP[rel_low]
    return None   # 未マップは捨てるか人手レビューに回す
```

**正規化は実装工数の 60〜80%**。最初から予算を取っておく。

### 3.5 小さなグラフを作ってクエリ

```python
triples = extract(text)
graph = {}
for s, r, o in triples:
    graph.setdefault(s, []).append((r, o))


def neighbors(node, relation=None):
    return [(r, o) for r, o in graph.get(node, [])
            if relation is None or r == relation]


print(neighbors("Tim Cook", relation="P108"))    # -> [(P108, Apple)]
```

これが **RAG-over-KG の最小単位**。スケールするには:

- RDF triple store: Blazegraph, Virtuoso
- プロパティグラフ: Neo4j
- ベクトル拡張グラフストア

---

## 4. ハマりどころ

### 4.1 RE の前に Coref

「**He** founded Apple」— RE は "he" が誰か知る必要がある。**Coref を必ず先に**（Lesson 24）。

### 4.2 エンティティ正規化

"Apple Inc" と "Apple" は同じノードに解決すべき。**Entity Linking を先に**（Lesson 25）。

### 4.3 幻覚トリプル

LLM は原文に支持されないトリプルを emit する。**スパン検証を強制**。

### 4.4 関係正規化のドリフト

Open IE 関係は不整合（"was born in" / "came from" / "is a native of"）。**正規 id に collapse** しないと、グラフはクエリ不能。

### 4.5 時間的エラー

「Tim Cook is CEO of Apple」 — 今は真、2005 年は偽。多くの関係は **時間境界** を持つ。**qualifier** を使う（Wikidata の `P580` = start time、`P582` = end time）。

### 4.6 ドメインミスマッチ

REBEL は Wikipedia 学習。**法務 / 医療 / 科学** にはドメイン fine-tune が必要。

---

## 5. Use It — 2026 年の本番スタック

| 状況 | 選択 |
|------|------|
| 汎用ドメイン、本番速度 | REBEL or LlamaPred + Wikidata 正規化 |
| ドメイン特化（生医・法務） | SciREX 風ドメイン fine-tune + カスタムオントロジー |
| LLM プロンプト + 監査必須 | AEVS パイプライン: anchor → extract → verify → supplement |
| 高ボリュームニュース IE | パターン + 教師ありのハイブリッド |
| KG をスクラッチ構築 | Open IE + 手動正規化パス |
| 時間付き KG | 開始/終了時刻 qualifier を抽出時に同時取得 |

**統合パターン**: NER → coref → EL → RE → オントロジー mapping → グラフロード。**各段が品質ゲート**。

---

## 6. Ship It — 残しておくスキル

`outputs/skill-re-designer.md`:

```markdown
---
name: re-designer
description: provenance と正規化付きの関係抽出パイプラインを設計。
version: 1.0.0
phase: 5
lesson: 26
tags: [nlp, relation-extraction, knowledge-graph]
---

コーパス（ドメイン、言語、量）と下流用途（KG-RAG、分析、コンプライアンス）を受け取り、以下を出力する:

1. 抽出器。Pattern / supervised / LLM / AEVS hybrid。Precision vs Recall 目標と紐付けた理由。
2. オントロジー。クローズドプロパティリスト（Wikidata / ドメイン）or Open IE + 正規化パス。
3. Provenance。各トリプルは source char-span + doc id を持つ。**監査のために非交渉**。
4. マージ戦略。正規 entity id + relation id + 時間 qualifier、dedup ポリシー。
5. 評価。200 件の手ラベル付きトリプルで P/R、LLM 抽出サンプルでの幻覚率。

スパン検証（source provenance）なしの LLM ベース RE は拒否する。
正規化なしで Open IE 出力を本番グラフに流すのは拒否する。
時間境界関係（employer, spouse, position）に temporal qualifier が無いパイプラインはフラグを立てる。
```

---

## 7. 練習問題

1. **Easy:** `code/main.py` のパターン抽出器を 5 件のニュース文に当てて、手動で precision を確認。
2. **Medium:** REBEL（または小型 LLM）を同じ文に当ててトリプルを比較。Precision / Recall がどちらが高いか。
3. **Hard:** AEVS パイプラインを構築（LLM 抽出 + スパン検証）。50 件の Wikipedia 風文で、verify 前後の幻覚率を計測。

---

## 8. 用語集

| 用語 | よく語られる説明 | 実際の意味 |
|------|-----------------|-----------|
| Triple | (主語, 関係, 目的語) | KG の原子単位の `(s, r, o)` タプル。 |
| Open IE | 何でも抽出 | オープン語彙の関係句。Recall 高・Precision 低。 |
| クローズドオントロジー | 固定スキーマ | 有限の関係型集合（Wikidata, UMLS, FIBO）。 |
| Canonicalization | 全て正規化 | 表層名・関係を正規 id にマップ。 |
| AEVS | 接地抽出 | Anchor-Extraction-Verification-Supplement（2026）。 |
| Provenance | 出所リンク | 各トリプルが doc id + char-span を保持。 |
| Distant supervision | 安いラベル | 既存 KG とテキストを整列して訓練データを作る。 |

---

## 9. さらに学ぶ

- **Mintz et al. (2009).** *Distant supervision for relation extraction without labeled data* — distant-supervision 論文。
- **Huguet Cabot & Navigli (2021).** *REBEL: Relation Extraction By End-to-end Language generation* — seq2seq RE。
- **Wadden et al. (2019).** *DyGIE++* — エンティティ・関係・イベント抽出の同時実行。
- **AEVS フレームワーク（2026）** — 幻覚緩和の設計指針。
- **Wikidata SPARQL tutorial** — グラフクエリの正典。
