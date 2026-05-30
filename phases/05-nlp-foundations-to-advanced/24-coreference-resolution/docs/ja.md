---
title: "共参照解析（Coreference Resolution）"
subtitle: "Phase 5 · Lesson 24 — 誰が誰を指しているのかを解く"
author: "AI Engineering from Scratch"
lang: ja
---

# 共参照解析（Coreference Resolution）

> 「She called him. He did not answer. The doctor was at lunch.」
> 3 つの参照が 2 人を指していて、**名前は 1 つも出てこない**。誰が誰かを解くのが Coreference Resolution。

**タイプ:** Learn（読み解き）
**言語:** Python
**前提:** Phase 5 · 06（NER）, Phase 5 · 07（POS & Parsing）
**所要:** 約 60 分

---

## 1. 何を解く問題か

300 語の記事から **Apple Inc. への言及をすべて** 抜き出したい。

- "Apple" と書いてあるとき → 簡単。
- "the company", "they", "Cupertino's technology giant", "Jobs's firm" → **同じエンティティを指していると認識する必要がある**。

これを解かないと、NER パイプラインは言及の **60〜80% を取りこぼし** ます。

**Coreference Resolution** は、同じ実世界エンティティを指す **すべての表現を 1 つのクラスタにまとめる**。表層 NLP（NER, parsing）と下流の意味処理（IE, QA, 要約, 知識グラフ）を **接着する** 層です。

### 2026 年に重要な理由

- **要約**: 「The CEO announced...」と「Tim Cook announced...」— 要約には CEO の名前を出すべき。
- **質問応答**: 「Who did she call?」を解くには "she" の解決が必須。
- **情報抽出**: 知識グラフに「PER1 founded Apple」と「Jobs founded Apple」を別々に入れてしまえば誤り。
- **多文書 IE**: 同じイベントを扱う複数の記事の言及をマージする = **cross-document coreference**。

---

## 2. 中心となる概念

### 2.1 タスクの形

> **入力**: 文書
> **出力**: 言及スパンの **クラスタリング**（1 クラスタ = 1 エンティティ）

### 2.2 言及（mention）の種類

| 種別 | 例 |
|------|----|
| Named entity（固有名詞） | "Tim Cook" |
| Nominal（名詞句） | "the CEO", "the company" |
| Pronominal（代名詞） | "he", "she", "they", "it" |
| Appositive（同格） | "Tim Cook, Apple's CEO," |

### 2.3 アーキテクチャの系譜

| 世代 | 手法 | 備考 |
|------|------|------|
| **ルールベース (Hobbs, 1978)** | 構文木 + 文法規則で代名詞解決 | 代名詞では今でも侮れないベースライン |
| **Mention-pair classifier** | 全 (m_i, m_j) ペアで coref を 2 値分類 → 推移閉包でクラスタ化 | 2016 以前の標準 |
| **Mention-ranking** | 各言及に対し候補先行詞を順位付け（"なし" 含む） | より自然な定式化 |
| **Span-based end-to-end (Lee et al., 2017)** | Transformer エンコーダ + 全候補スパン列挙 + 先行詞確率 + 貪欲クラスタリング | **2026 年のモダン既定** |
| **Generative (2024+)** | LLM に「代名詞と先行詞を JSON で」と頼む | 簡単ケースで強い。長文書・希少参照に弱い |

### 2.4 評価指標

5 つの標準指標（MUC, B³, CEAF, BLANC, LEA）。
**単一指標では不十分** なので、最初の 3 つの平均を **CoNLL F1** として報告。2026 年の CoNLL-2012 SOTA は **約 83 F1**。

### 2.5 図解：mention → cluster

下図は短い 2 文に対する coreference clustering の例。

```{=latex}
\begin{center}
\begin{tikzpicture}[
  m1/.style={draw, rounded corners=2pt, minimum width=1.6cm, minimum height=0.55cm,
             font=\tiny, fill=blue!22},
  m2/.style={draw, rounded corners=2pt, minimum width=1.6cm, minimum height=0.55cm,
             font=\tiny, fill=green!22},
  ent/.style={draw, rounded corners=8pt, font=\tiny\bfseries, align=center, thick,
              minimum height=0.9cm},
  arr/.style={->, >=Stealth, thick}
]
  \node[font=\small, anchor=west] at (-5.5, 3.0)
    {Text: "\textit{Apple announced new products. The company said they would ship soon.}"};

  \node[m1] (a) at (-4.5, 2.0) {Apple};
  \node[m2] (b) at (-2.7, 2.0) {new products};
  \node[m1] (c) at (-0.8, 2.0) {The company};
  \node[m1] (d) at ( 1.2, 2.0) {they};
  \node[m2] (e) at ( 3.0, 2.0) {(ship)};

  \node[ent, fill=blue!18, minimum width=2.8cm] (e1) at (-2.0, 0.4)
    {Cluster 1: Apple\\(ORG)};
  \node[ent, fill=green!18, minimum width=2.8cm] (e2) at (2.0, 0.4)
    {Cluster 2:\\new products};

  \draw[arr, blue!60!black] (a.south) -- (e1.north);
  \draw[arr, blue!60!black] (c.south) -- (e1.north);
  \draw[arr, blue!60!black] (d.south) -- (e1.north);
  \draw[arr, green!50!black] (b.south) -- (e2.north);
  \draw[arr, green!50!black, dashed] (e.south) -- (e2.north);

  \node[font=\tiny, anchor=north] at (-2.0, -0.4) {Apple = The company = they};
  \node[font=\tiny, anchor=north] at (2.0, -0.4) {商品が「ship」する主体};
\end{tikzpicture}
\end{center}
```

- "Apple"（固有名詞）、"The company"（nominal）、"they"（代名詞）の **3 言及が同じクラスタ**。
- "new products" は別エンティティで独立クラスタ。
- "they would ship" の "they" を product 側に解決してしまうのが **古典的な誤り**（gender / number は合うが、文脈的に商品ではなく企業）。

### 2.6 知っておくべき難ケース

- **長距離 definite descriptions**: ページをまたぐ参照（"the company" がページ前半でしか紹介されていない）。
- **Bridging anaphora**: "I bought a car. **The wheels** were bad." — wheels はその car の wheels。
- **Zero anaphora**: 中国語・日本語にしばしばある主語省略。
- **Cataphora**（前方参照）: "**When she walked in, Mary smiled.**"

---

## 3. Build It — 動かす

### 3.1 事前学習ニューラル coref（AllenNLP / spaCy-experimental）

```python
import spacy
nlp = spacy.load("en_coreference_web_trf")   # experimental model
doc = nlp("Apple announced new products. The company said they would ship soon.")
for cluster in doc._.coref_clusters:
    print(cluster, "->", [m.text for m in cluster])
```

長文書では:

- Cluster 1: `[Apple, The company, they]`
- Cluster 2: `[new products]`

### 3.2 ルールベース代名詞解決（教育用）

`code/main.py` には stdlib のみで動く実装があります。

1. **言及抽出**:
   - 固有名詞（大文字始まりスパン）
   - 代名詞（辞書ルックアップ）
   - definite descriptions（"the X"）
2. **代名詞ごとに直前 K 言及をスコア**:
   - 性 / 数の一致（ヒューリスティック）
   - 直近性（近いほど高得点）
   - 構文的役割（主語優先）
3. **最高スコア先行詞** にリンク。

**ニューラルには勝てない** が、**「end-to-end モデルが解くべき探索空間と決定」が見える**。

### 3.3 LLM ベースの coref

```python
prompt = f"""Text: {text}

List every pronoun and noun phrase that refers to a person or company.
Cluster them by what they refer to. Output JSON:
[{{"entity": "Apple", "mentions": ["Apple", "the company", "it"]}}, ...]
"""
```

警戒する失敗モード:

- **過剰マージ** … "him" と "her" を同一人物に混ぜる。
- **サイレントドロップ** … 長文書で言及をこっそり落とす。

**スパンオフセット検査で必ず検証**。

### 3.4 評価

標準は **CoNLL-2012 スクリプト**: MUC + B³ + CEAF-φ4 を計算し平均を取る。
自前評価では、まず **スパン単位 precision/recall**、次に **言及リンキング F1** を見る。

---

## 4. ハマりどころ

### 4.1 Singleton 爆発

すべての言及を「自分だけのクラスタ」として返すシステムがある。**B³ は緩く、MUC は罰する**。3 指標すべてをチェック。

### 4.2 長文脈での代名詞精度低下

文書が 2,000 トークンを超えると **F1 が約 15 ポイント低下**。**慎重な chunking**（Lesson 23）が要る。

### 4.3 性別の決め打ち

ハードコードした性別ルールは **non-binary、組織、動物** で壊れる。**学習済みモデル** または **中立スコア** を使う。

### 4.4 LLM の長文書ドリフト

1 回の API 呼び出しで 50+ 段落をまたぐ言及を **確実にはクラスタリングできない**。**スライディング窓 + マージ** が必要。

---

## 5. Use It — 2026 年の本番スタック

| 状況 | 選択 |
|------|------|
| 英語、単一文書 | `en_coreference_web_trf`（spaCy-experimental）or AllenNLP neural coref |
| 多言語 | OntoNotes / Multilingual CoNLL で学習した SpanBERT / XLM-R |
| Cross-document event coref | 専用 end-to-end モデル（2025-26 SOTA） |
| 簡易 LLM ベースライン | GPT-4o / Claude + 構造化出力プロンプト |
| 本番対話システム | ルールベース fallback + ニューラル primary + 重要スロットは人手レビュー |

**2026 年の統合パターン**: NER 先行 → coref → coref クラスタを NER エンティティにマージ。下流タスクは **言及ごとではなくクラスタごと** にエンティティを見る。

---

## 6. Ship It — 残しておくスキル

`outputs/skill-coref-picker.md`:

```markdown
---
name: coref-picker
description: Coref の手法・評価計画・統合戦略を選定。
version: 1.0.0
phase: 5
lesson: 24
tags: [nlp, coref, information-extraction]
---

ユースケース（単文書 / 多文書、ドメイン、言語）を受け取り、以下を出力する:

1. アプローチ。ルールベース / ニューラル span-based / LLM プロンプト / ハイブリッドと一文で理由。
2. モデル。ニューラルならチェックポイント名。
3. 統合。順序: tokenize → NER → coref → 下流タスク。
4. 評価。CoNLL F1（MUC + B³ + CEAF-φ4 平均）+ 20 文書での手動クラスタレビュー。

2,000 トークン超の文書に対しスライディング窓マージなしの LLM-only coref は拒否する。
言及単位 precision-recall を報告しないパイプラインは拒否する。
人口統計的に多様なテキストでの性別ヒューリスティックシステムはフラグを立てる。
```

---

## 7. 練習問題

1. **Easy:** `code/main.py` のルールベース解決器を 5 段落で動かし、言及リンク精度を実測。
2. **Medium:** ニュース記事にニューラル coref を当て、自前ラベルとクラスタを比較。失敗箇所を文書化。
3. **Hard:** Coref 強化型 NER パイプラインを構築（NER → coref クラスタでマージ）。100 記事で NER 単独比のエンティティカバレッジ改善を計測。

---

## 8. 用語集

| 用語 | よく語られる説明 | 実際の意味 |
|------|-----------------|-----------|
| Mention | 参照 | エンティティを指すテキストスパン（名前・代名詞・名詞句）。 |
| Antecedent | "it" の先行詞 | 後続言及が共参照する直前の言及。 |
| Cluster | エンティティの言及集合 | 同じ実世界エンティティを指す言及の集合。 |
| Anaphora | 後方参照 | 「he」→「John」のような後発言及。 |
| Cataphora | 前方参照 | 「When he arrived, John...」のような先発代名詞。 |
| Bridging | 暗黙参照 | "a car. The wheels..." の wheels は **その** car のもの。 |
| CoNLL F1 | リーダーボード指標 | MUC + B³ + CEAF-φ4 の F1 平均。 |

---

## 9. さらに学ぶ

- **Jurafsky & Martin, SLP3 Ch. 26.** *Coreference Resolution and Entity Linking* — 教科書の正典。
- **Lee et al. (2017).** *End-to-end Neural Coreference Resolution* — span-based end-to-end。
- **Joshi et al. (2020).** *SpanBERT* — coref で効く事前学習。
- **Pradhan et al. (2012).** *CoNLL-2012 Shared Task* — ベンチマーク。
- **Hobbs (1978).** *Resolving Pronoun References* — ルールベースの古典。
