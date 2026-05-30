---
title: "固有表現抽出（Named Entity Recognition）"
subtitle: "Phase 5 · Lesson 06 — テキストから「名前」を構造化された形で取り出す"
author: "AI Engineering from Scratch"
lang: ja
---

# 固有表現抽出（Named Entity Recognition）

> テキストから名前を引き抜く。簡単そうに聞こえるが、境界の曖昧さ・入れ子・専門用語が出てきた途端、急に難しくなる。

**タイプ:** Build（自前で組む）
**言語:** Python
**前提:** Phase 5 · 02（BoW + TF-IDF）, Phase 5 · 03（単語埋め込み）
**所要:** 約 75 分

---

## 1. 何を解く問題か

> "Apple sued Google over its iPhone search deal in the US."
> （Apple は iPhone の検索取引を巡って米国で Google を提訴した）

ここには 5 つのエンティティが潜んでいます。

| トークン | 種類 |
|----------|------|
| Apple | ORG（組織） |
| Google | ORG（組織） |
| iPhone | PRODUCT（製品） |
| search deal | （文脈次第） |
| US | GPE（地政学的実体: 国・州・都市） |

良い NER システムは、これらを **正しい型** ですべて取り出します。
ダメな NER は、`iPhone` を取りこぼし、フルーツの apple と企業の Apple を混同し、`US` を PERSON にしてしまったりします。

NER は **構造化抽出パイプラインの最下層** にいる、文字通りの働き者です。

- 履歴書パーサ
- コンプライアンス監査のログスキャン
- 医療記録の匿名化
- 検索クエリ理解
- チャットボットのグラウンディング
- 法務契約書からの条項抽出

ユーザーには見えないけれど、必ず依存している層。
このレッスンは、

> 古典（ルールベース → HMM → CRF）→ ニューラル（BiLSTM-CRF）→ Transformer

の進化を、**各段階が何の限界を解いたか** に注目して辿ります。**進化のパターンそのものがレッスン** です。

---

## 2. 中心となる概念

### 2.1 BIO タギング — スパン抽出を「系列ラベリング」に変える

NER を扱いやすくする最大の発明は、**BIO（または BILOU）タギング** です。
スパン抽出問題を「各トークンに 1 つのラベルを貼る系列ラベリング問題」に置き換えます。

- `B-TYPE` … エンティティの **B**eginning（先頭トークン）
- `I-TYPE` … エンティティの **I**nside（先頭以外、内側のトークン）
- `O` … エンティティの **O**utside（どのエンティティにも属さない）

```
Apple    B-ORG
sued     O
Google   B-ORG
over     O
its      O
iPhone   B-PRODUCT
search   O
deal     O
in       O
the      O
US       B-GPE
.        O
```

複数トークンのエンティティはチェーンします。
`New B-GPE`, `York I-GPE`, `City I-GPE` のように。BIO を理解したモデルは **任意長のスパン** を抽出できるようになります。

### 2.2 BIO タギングの図解

下図は文「Apple sued Google over iPhone in the US .」の各トークンに対する BIO ラベル付けの様子を示しています。色のついた箱が「エンティティの一部」になっているトークンです。

```{=latex}
\begin{center}
\begin{tikzpicture}[
  tok/.style={draw, rounded corners=2pt, minimum width=1.2cm, minimum height=0.7cm,
              font=\small\ttfamily},
  outbox/.style={tok, fill=gray!10},
  orgbox/.style={tok, fill=red!20},
  prodbox/.style={tok, fill=blue!20},
  gpebox/.style={tok, fill=green!25},
  lab/.style={font=\tiny\ttfamily, anchor=north}
]
  \node[orgbox]  (t1) at (0.0, 0) {Apple};
  \node[outbox]  (t2) at (1.4, 0) {sued};
  \node[orgbox]  (t3) at (2.8, 0) {Google};
  \node[outbox]  (t4) at (4.2, 0) {over};
  \node[prodbox] (t5) at (5.6, 0) {iPhone};
  \node[outbox]  (t6) at (7.0, 0) {in};
  \node[outbox]  (t7) at (8.4, 0) {the};
  \node[gpebox]  (t8) at (9.8, 0) {US};
  \node[outbox]  (t9) at (11.2, 0) {.};

  \node[lab, red!70!black] at (t1.south) {B-ORG};
  \node[lab] at (t2.south) {O};
  \node[lab, red!70!black] at (t3.south) {B-ORG};
  \node[lab] at (t4.south) {O};
  \node[lab, blue!70!black] at (t5.south) {B-PRODUCT};
  \node[lab] at (t6.south) {O};
  \node[lab] at (t7.south) {O};
  \node[lab, green!50!black] at (t8.south) {B-GPE};
  \node[lab] at (t9.south) {O};

  \node[font=\tiny, anchor=north] at (5.6, -1.2)
    {各トークンに 1 つの BIO タグ → スパン抽出が系列ラベリングに帰着};
\end{tikzpicture}
\end{center}
```

複数トークンのエンティティ（例: `New B-GPE`, `York I-GPE`, `City I-GPE`）であれば、`B-` のあとに `I-` を連ねるだけで表現可能になります。

### 2.3 アーキテクチャの進化

| アプローチ | 何を学習・利用 | 強み | 弱み |
|------------|---------------|------|------|
| ルール + ガゼッタ | 正規表現＋既知エンティティ辞書 | 既知名に対し高い precision | 未知名のカバレッジ 0 |
| HMM | 排出確率 $P(w \mid t)$ と遷移 $P(t_i \mid t_{i-1})$、Viterbi 復号 | 系列モデルの基礎 | 特徴を混ぜられない |
| CRF | 識別モデル。任意特徴（語形・大文字・近傍語）を混合可能 | **2026 でも低リソース運用の本命** | 特徴設計が手作業 |
| BiLSTM-CRF | LSTM が双方向で文脈を読む。上に CRF | 手作業特徴が要らない | 数万件以上のラベルが必要 |
| Transformer + 分類ヘッド | BERT を token-classification で fine-tune | 最高精度 | 学習・推論コスト大 |

---

## 3. Build It — 自前で組む

### 3.1 BIO ヘルパー関数

```python
def spans_to_bio(tokens, spans):
    labels = ["O"] * len(tokens)
    for start, end, label in spans:
        labels[start] = f"B-{label}"
        for i in range(start + 1, end):
            labels[i] = f"I-{label}"
    return labels


def bio_to_spans(tokens, labels):
    spans = []
    current = None
    for i, label in enumerate(labels):
        if label.startswith("B-"):
            if current:
                spans.append(current)
            current = (i, i + 1, label[2:])
        elif label.startswith("I-") and current and current[2] == label[2:]:
            current = (current[0], i + 1, current[2])
        else:
            if current:
                spans.append(current)
                current = None
    if current:
        spans.append(current)
    return spans
```

```python
>>> tokens = ["Apple", "sued", "Google", "over", "iPhone", "sales", "."]
>>> labels = ["B-ORG", "O", "B-ORG", "O", "B-PRODUCT", "O", "O"]
>>> bio_to_spans(tokens, labels)
[(0, 1, 'ORG'), (2, 3, 'ORG'), (4, 5, 'PRODUCT')]
```

### 3.2 手作りの特徴量

古典（非ニューラル）NER では、**特徴量設計こそが勝負どころ**。よく効くものを並べると:

```python
def token_features(token, prev_token, next_token):
    return {
        "lower": token.lower(),
        "is_upper": token.isupper(),
        "is_title": token.istitle(),
        "has_digit": any(c.isdigit() for c in token),
        "suffix_3": token[-3:].lower(),
        "shape": word_shape(token),
        "prev_lower": prev_token.lower() if prev_token else "<BOS>",
        "next_lower": next_token.lower() if next_token else "<EOS>",
    }


def word_shape(word):
    out = []
    for c in word:
        if c.isupper():
            out.append("X")
        elif c.islower():
            out.append("x")
        elif c.isdigit():
            out.append("d")
        else:
            out.append(c)
    return "".join(out)
```

- `word_shape("iPhone")` → `xXxxxx`
- `word_shape("USA-2024")` → `XXX-dddd`

**大文字小文字パターンは固有名詞検出に強い手がかり** です。

### 3.3 ルール＋辞書ベースライン

```python
ORG_GAZETTEER = {"Apple", "Google", "Microsoft", "OpenAI", "Meta", "Amazon", "Netflix"}
GPE_GAZETTEER = {"US", "USA", "UK", "India", "Germany", "France"}
PRODUCT_GAZETTEER = {"iPhone", "Android", "Windows", "ChatGPT", "Claude"}


def rule_based_ner(tokens):
    labels = []
    for token in tokens:
        if token in ORG_GAZETTEER:
            labels.append("B-ORG")
        elif token in GPE_GAZETTEER:
            labels.append("B-GPE")
        elif token in PRODUCT_GAZETTEER:
            labels.append("B-PRODUCT")
        else:
            labels.append("O")
    return labels
```

本番のガゼッタは Wikipedia や DBpedia から数百万件をスクレイプして作ります。カバレッジは素晴らしいですが、**曖昧性解消** （フルーツ Apple vs 企業 Apple）は壊滅的。
だから統計モデルが勝った、というのが歴史です。

### 3.4 CRF — `sklearn-crfsuite` を使う

CRF をスクラッチで 50 行に詰めるのは確率論の地盤がないとあまり学びになりません。実務では `sklearn-crfsuite` を使うのが妥当です。

```python
import sklearn_crfsuite

def to_features(tokens):
    out = []
    for i, tok in enumerate(tokens):
        prev = tokens[i - 1] if i > 0 else ""
        nxt = tokens[i + 1] if i + 1 < len(tokens) else ""
        out.append({
            "word.lower()": tok.lower(),
            "word.isupper()": tok.isupper(),
            "word.istitle()": tok.istitle(),
            "word.isdigit()": tok.isdigit(),
            "word.suffix3": tok[-3:].lower(),
            "word.shape": word_shape(tok),
            "prev.word.lower()": prev.lower(),
            "next.word.lower()": nxt.lower(),
            "BOS": i == 0,
            "EOS": i == len(tokens) - 1,
        })
    return out


crf = sklearn_crfsuite.CRF(
    algorithm="lbfgs",
    c1=0.1,
    c2=0.1,
    max_iterations=100,
    all_possible_transitions=True,
)
X_train = [to_features(s) for s in sentences_tokenized]
crf.fit(X_train, bio_labels_train)
```

- `c1`, `c2` は L1・L2 正則化。
- `all_possible_transitions=True` は、たとえ訓練データに登場しなくても「`O` のあとに `I-ORG`」のような **非合法な遷移** をモデルが学習対象として扱えるようにします。これにより、**「BIO 制約を人間が書かなくても、CRF が自動的に学んで守る」** という挙動になります。

### 3.5 BiLSTM-CRF が足すもの

特徴量を「手作り」から「学習」に置き換える層が **BiLSTM**。

- 入力: トークン埋め込み（GloVe や fastText）。
- LSTM が左→右、右→左の両方向で文脈を読む。
- それぞれの隠れ状態を連結し、CRF 出力層に渡す。
- CRF は引き続きラベル列の整合性を強制。LSTM が **手作り特徴の置き換え** になる。

```python
import torch
import torch.nn as nn


class BiLSTM_CRF_Head(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, n_labels):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_dim,
                            bidirectional=True, batch_first=True)
        self.fc = nn.Linear(hidden_dim * 2, n_labels)

    def forward(self, token_ids):
        e = self.embed(token_ids)
        h, _ = self.lstm(e)
        emissions = self.fc(h)
        return emissions
```

CRF 層は `torchcrf.CRF`（`pip install pytorch-crf`）を使うのが楽。
手作り CRF からの改善は **測定可能** ですが、**数万件以上のラベルがないと期待ほど伸びない** ことが多い、という点は覚えておきましょう。

---

## 4. Use It — 既存実装で動かす

### 4.1 spaCy — 6 行で本番品質

```python
import spacy

nlp = spacy.load("en_core_web_sm")
doc = nlp("Apple sued Google over its iPhone search deal in the US.")
for ent in doc.ents:
    print(f"{ent.text:20s} {ent.label_}")
```

```
Apple                ORG
Google               ORG
iPhone               ORG
US                   GPE
```

`iPhone` が `PRODUCT` ではなく `ORG` になっているのに注目。`en_core_web_sm`（小モデル）は **PRODUCT のカバレッジが弱い** からです。
`en_core_web_lg` のほうが良く、`en_core_web_trf`（Transformer 版）はさらに良くなります。

### 4.2 Hugging Face — BERT ベースの NER

```python
from transformers import pipeline

ner = pipeline("ner", model="dslim/bert-base-NER",
               aggregation_strategy="simple")
print(ner("Apple sued Google over its iPhone in the US."))
```

```
[{'entity_group': 'ORG', 'word': 'Apple', ...},
 {'entity_group': 'ORG', 'word': 'Google', ...},
 {'entity_group': 'MISC', 'word': 'iPhone', ...},
 {'entity_group': 'LOC', 'word': 'US', ...}]
```

`aggregation_strategy="simple"` を指定すると、`B-X` と `I-X` の隣接トークンを **1 つのスパン** にまとめてくれます。指定しないとサブワード単位のラベルが返ってきて、自前でマージが必要になります。

### 4.3 LLM ベース NER（2026 年の選択肢）

ゼロショット／フューショットの LLM による NER は、いまや多くのドメインで fine-tune 済みモデルと **拮抗** しており、**ラベルが希少なら圧勝** することも増えています。

- **ゼロショットプロンプト** … エンティティ型リストと出力スキーマを与え、JSON で返させる。新しいドメインでもそこそこ動く。
- **多段プロンプト（ZeroTuneBio 風）** … 候補抽出 → 意味説明 → 判定 → 再チェック、と段階分け。バイオメディカル NER で精度が大きく伸びる。法務・金融・科学にもそのまま転用可能。
- **RAG による動的プロンプト** … 小さなアノテーション済みシードから「最も似た例」を都度検索してフューショットに差し込む。2026 のベンチで GPT-4 のバイオメディカル NER F1 を **+11〜12 ポイント** 改善した報告がある。
- **エンティティ型ごとの分解** … 長文では「1 回で全タイプ抽出」だと recall が落ちる。**タイプごとに別パスを走らせる**。推論コストは上がるが精度は大きく改善。臨床ノートや法務契約の標準形。

**2026 年の本番推奨フロー:** まず LLM ゼロショットでベースラインを引く。それで F1 が十分なら fine-tune は不要、というケースが激増しています。

### 4.4 古典 NER が今も勝つ場面

LLM が選択肢に入った後でも、**古典 NER が勝つ条件** はまだしっかりあります。

- レイテンシ要件が **50 ms 以下**。
- 数千件以上のラベル済みデータがあり、**F1 98%+** を要求される。
- ドメインのオントロジーが安定しており、既存の CRF や BiLSTM がそのまま転移できる。
- **オンプレ／生成系不可** が規制要件。

### 4.5 NER がよく壊れる場面

- **ドメインシフト。** CoNLL で訓練した NER を法務契約に当てると、ガゼッタにすら負けることがある。ドメインデータでの fine-tune が必須。
- **入れ子（ネスト）。** 例: `"Bank of America Tower"` は ORG であり同時に FACILITY。**標準 BIO はオーバーラップを表現できない**。span-based モデルや多段抽出が必要。
- **長いエンティティ。** `"United States Federal Deposit Insurance Corporation"` をトークン単位モデルが分割してしまうことがある。`aggregation_strategy` か後処理で対処。
- **スパースな型。** 医療 NER の `DRUG_BRAND`、`ADVERSE_EVENT`、`DOSE` などは一般モデルが知らない。**Scispacy** や **BioBERT** が出発点。

---

## 5. Ship It — 残しておくスキル

`outputs/skill-ner-picker.md` に保存しておくと、新しい抽出案件が来たときに引き出せるベース知識になります。

```markdown
---
name: ner-picker
description: 与えられた抽出タスクに適した NER のやり方を選定する。
version: 1.0.0
phase: 5
lesson: 06
tags: [nlp, ner, extraction]
---

タスク記述（ドメイン、ラベル集合、言語、レイテンシ、データ量）を受け取り、以下を出力する:

1. アプローチ（ルール+辞書 / CRF / BiLSTM-CRF / Transformer fine-tune のいずれか）。
2. 出発モデル名（spaCy モデル ID、HuggingFace チェックポイント ID、"スクラッチ" のいずれか）。
3. ラベリング方式（BIO / BILOU / span-based）と一文での理由。
4. 評価方法。`seqeval` を使い、必ず entity-level F1 を報告（token-level ではない）。

ラベル 500 件未満で Transformer を fine-tune する提案は拒否する
（ただし既にドメイン事前学習モデルがある場合を除く）。
入れ子エンティティが必要な場合は span-based か多段抽出を要求する。
ユーザーが "production scale" を口にしつつラベルが CoNLL-2003 のままなら、
ガゼッタ監査を要求する。
```

---

## 6. 練習問題

1. **Easy:** `bio_to_spans` を実装し、`spans_to_bio` とのラウンドトリップを 10 文で検証。
2. **Medium:** 上記の `sklearn-crfsuite` CRF を CoNLL-2003 英語 NER で学習し、`seqeval` でエンティティごとの F1 を報告。典型値は **約 84 F1**。
3. **Hard:** `distilbert-base-cased` をドメイン固有 NER（医療・法務・金融のいずれか）で fine-tune。spaCy small モデルと比較。データリークの検査手順と「意外だったこと」を書き残す。

---

## 7. 用語集

| 用語 | よく語られる説明 | 実際の意味 |
|------|-----------------|-----------|
| NER | 名前を抽出 | トークンスパンに型（PERSON, ORG, GPE, DATE, ...）を貼る。 |
| BIO | タグスキーム | `B-X` は始まり、`I-X` は継続、`O` は外側。 |
| BILOU | 改良版 BIO | `L-X`（末尾）、`U-X`（単独）を加えて境界がきれいになる。 |
| CRF | 構造化分類器 | 排出だけでなくラベル間の **遷移** をモデル化。妥当な系列を強制。 |
| 入れ子 NER | 重なるエンティティ | 1 つのスパンと、その内部スパンが別の型を持つ。BIO で表現不可。 |
| Entity-level F1 | NER の正しい指標 | 予測スパンが真スパンと完全一致して初めて正解。token-level F1 は精度を過大評価する。 |

---

## 8. さらに学ぶ

- **Lample et al. (2016).** *Neural Architectures for Named Entity Recognition* — BiLSTM-CRF を提示した正典論文。
- **Devlin et al. (2018).** *BERT: Pre-training of Deep Bidirectional Transformers* — トークン分類ヘッドの標準形を導入。
- **spaCy 言語素性 — Named Entities** — `Doc.ents` と `Span` の全属性の実用リファレンス。
- **seqeval** — 正しい指標ライブラリ。常にこれを使う。
