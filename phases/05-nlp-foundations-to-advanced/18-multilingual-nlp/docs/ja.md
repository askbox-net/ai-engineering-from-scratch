---
title: "多言語 NLP（Multilingual NLP）"
subtitle: "Phase 5 · Lesson 18 — 1 モデル / 100+ 言語 / ゼロショット転移"
author: "AI Engineering from Scratch"
lang: ja
---

# 多言語 NLP（Multilingual NLP）

> **1 モデル、100+ 言語、そのほとんどに学習データなし**。Cross-lingual transfer は 2020 年代の実践的な奇跡。

**タイプ:** Learn（読み解き）
**言語:** Python
**前提:** Phase 5 · 04（GloVe / FastText / Subword）, Phase 5 · 11（機械翻訳）
**所要:** 約 45 分

---

## 1. 何を解く問題か

- **英語** … 数十億件のラベル付き例。
- **ウルドゥー語** … 数千件。
- **マイティリー語** … ほとんどゼロ。

グローバルに使われる NLP システムは、**タスク固有データが存在しない長尾の言語** で動かないといけません。

**多言語モデル** は、これを「**1 つのモデルを多言語同時で学習する**」ことで解きます。共有表現の中で、

- 高リソース言語で学んだスキルが
- 低リソース言語にも自動的に転移する

**英語の感情分析で fine-tune したモデルが、ウルドゥー語にもそのまま使える** — これが **ゼロショット cross-lingual transfer**。

このレッスンでは、トレードオフ・代表モデル・**初心者が必ずハマる「ソース言語の選び方」** に名前を付けます。

---

## 2. 中心となる概念

### 2.1 共有語彙（Shared Vocabulary）

多言語モデルは、全ターゲット言語のテキストで学習した **SentencePiece** か **WordPiece** トークナイザを使います。

> **語彙が共有されている**。同じサブワード単位が、関連言語間で同じ形態素を表す。
> 例: 英語の `anti-` とイタリア語の `anti-` は同じトークン。

### 2.2 共有表現（Shared Representation）

多言語 MLM（masked language modeling）で事前学習された Transformer は、

> **意味的に類似した文は、言語を超えて似た隠れ状態を作る**

ことを学習します。

- 英語 `cat`、フランス語 `chat`、スペイン語 `gato` の埋め込みが **近くに集まる**。
- 同じ意味の文全体の埋め込みも同様に集まる。

mBERT、XLM-R、NLLB はすべてこの性質を示します。

### 2.3 ゼロショット転移

```
[英ラベル付きデータ] → fine-tune → モデル → [仏 / 西 / 印 ... で推論]
```

ターゲット言語のラベル **不要**。類型論的に近い言語で強く、遠い言語で弱くなる。

### 2.4 Few-shot fine-tuning

ターゲット言語 100〜500 件のラベルを足すと、**英語ベースライン精度の 95〜98%** まで上がります。**多言語 NLP で最もコスパが良いレバー**。

### 2.5 図解：cross-lingual transfer の仕組み

```{=latex}
\begin{center}
\begin{tikzpicture}[
  langbox/.style={draw, rounded corners=2pt, minimum width=2.0cm, minimum height=0.7cm,
                  font=\tiny, align=center},
  shared/.style={draw, rounded corners=2pt, minimum width=3.4cm, minimum height=1.0cm,
                 font=\small\bfseries, fill=orange!18, align=center},
  task/.style={draw, rounded corners=2pt, minimum width=2.6cm, minimum height=0.7cm,
               font=\tiny, align=center, fill=green!20},
  arr/.style={->, >=Stealth, thick}
]
  \node[langbox, fill=blue!15] (en) at (-3.0, 2.5) {English\\\tiny ラベル豊富};
  \node[langbox, fill=blue!12] (fr) at (-1.0, 2.5) {French\\\tiny ラベル中};
  \node[langbox, fill=blue!8]  (hi) at ( 1.0, 2.5) {Hindi\\\tiny ラベル少};
  \node[langbox, fill=blue!5]  (ur) at ( 3.0, 2.5) {Urdu\\\tiny ラベル極小};

  \node[shared] (sh) at (0, 0.8) {Shared Multilingual\\Encoder (XLM-R)};

  \draw[arr] (en) -- (sh);
  \draw[arr] (fr) -- (sh);
  \draw[arr] (hi) -- (sh);
  \draw[arr] (ur) -- (sh);

  \node[task] (t1) at (-2.5, -0.7) {English fine-tune\\(sentiment)};
  \node[task] (t2) at ( 2.5, -0.7) {Urdu 推論\\(zero-shot)};

  \draw[arr, green!50!black, very thick] (sh.south) -- (t1.north);
  \draw[arr, green!50!black, very thick] (t1.east) to[bend right=20] (t2.west);

  \node[font=\tiny, anchor=north] at (0, -1.4)
    {1 言語で学んだスキルが共有表現を通じて他言語に転移};
\end{tikzpicture}
\end{center}
```

英語の感情分析で fine-tune したヘッドが、共有エンコーダの **言語非依存な意味表現** の上に乗っているため、**ウルドゥー語にもそのまま適用できる**。

---

## 3. 代表モデル

| モデル | 年 | カバー | 備考 |
|--------|----|--------|------|
| **mBERT** | 2018 | 104 言語 | Wikipedia 学習。初の実用多言語 LM。低リソースに弱い。 |
| **XLM-R** | 2019 | 100 言語 | CommonCrawl 学習（Wikipedia より遥かに大規模）。**cross-lingual のベースライン基準**。base 270M / large 550M。 |
| **XLM-V** | 2023 | 100 言語 | XLM-R + **語彙 1M トークン**（vs 250k）。低リソースで改善。 |
| **mT5** | 2020 | 101 言語 | T5 の多言語生成版。 |
| **NLLB-200** | 2022 | 200 言語 | Meta の翻訳モデル。**55 個の低リソース言語を含む**。 |
| **BLOOM** | 2022 | 46 言語 + 13 プログラミング | オープン 176B 多言語 LLM。 |
| **Aya-23** | 2024 | 23 言語 | Cohere の多言語 LLM。アラビア・ヒンディー・スワヒリで強い。 |

選び方:

- **分類** → XLM-R-base がデフォルトの正解。
- **生成** → mT5（オープン生成） / NLLB（翻訳）。
- **LLM 風** → Aya-23 or Claude を明示的に多言語プロンプトで。

---

## 4. ソース言語の選択（2026 年の研究）

多くのチームは「fine-tune は英語をソースにする」と無自覚に決めます。**最近の研究はこれを否定しています**。

> **転移品質は、コーパスサイズより「言語類似度」によって決まる。**

- **スラブ系ターゲット** → ドイツ語 or ロシア語が英語より効くことが多い。
- **インド系ターゲット** → ヒンディー語が英語より効くことが多い。

定量化指標:

- **qWALS**（2026、WALS 言語素性に基づく）
- **LANGRANK**（Lin et al., ACL 2019、言語類似度・コーパスサイズ・系統的近さの組合せ）

**実践ルール**: ターゲット言語に類型論的に近い高リソース言語があるなら、まずそれで fine-tune を試して、英語と比較する。

---

## 5. Build It — 自前で動かす

### 5.1 ゼロショット cross-lingual 分類

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

tok = AutoTokenizer.from_pretrained("joeddav/xlm-roberta-large-xnli")
model = AutoModelForSequenceClassification.from_pretrained(
    "joeddav/xlm-roberta-large-xnli")


def classify(text, candidate_labels,
             hypothesis_template="This text is about {}."):
    scores = {}
    for label in candidate_labels:
        hypothesis = hypothesis_template.format(label)
        inputs = tok(text, hypothesis, return_tensors="pt", truncation=True)
        with torch.no_grad():
            logits = model(**inputs).logits[0]
        entail_score = torch.softmax(logits, dim=-1)[2].item()
        scores[label] = entail_score
    return dict(sorted(scores.items(), key=lambda x: -x[1]))


print(classify("I love this product!", ["positive", "negative", "neutral"]))
# Hindi: "Mujhe yah utpaad pasand hai!"（実コードでは Devanagari 文字列を渡す）
print(classify("Mujhe yah utpaad pasand hai!", ["positive", "negative", "neutral"]))
print(classify("J'adore ce produit !", ["positive", "negative", "neutral"]))
```

1 モデル・3 言語・同じ API。NLI で学習した XLM-R は、entailment トリックで分類タスクに転移します。

### 5.2 多言語埋め込み空間

```python
from sentence_transformers import SentenceTransformer
import numpy as np

model = SentenceTransformer(
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

pairs = [
    ("The cat is sleeping.", "Le chat dort."),
    ("The cat is sleeping.", "El gato está durmiendo."),
    ("The cat is sleeping.", "Die Katze schläft."),
    ("The cat is sleeping.", "The dog is barking."),
]

for eng, other in pairs:
    emb_eng = model.encode([eng], normalize_embeddings=True)[0]
    emb_other = model.encode([other], normalize_embeddings=True)[0]
    sim = float(np.dot(emb_eng, emb_other))
    print(f"  {eng!r} <-> {other!r}: cos={sim:.3f}")
```

訳文は埋め込み空間で近くに、別文は遠くに。これが **cross-lingual な検索・クラスタリング・類似度** を可能にする原理。

### 5.3 Few-shot fine-tune の戦略

```python
from transformers import TrainingArguments, Trainer
from datasets import Dataset


def few_shot_finetune(base_model, base_tokenizer, examples):
    ds = Dataset.from_list(examples)

    def tokenize_fn(ex):
        out = base_tokenizer(ex["text"], truncation=True, max_length=128)
        out["labels"] = ex["label"]
        return out

    ds = ds.map(tokenize_fn)
    args = TrainingArguments(
        output_dir="out",
        per_device_train_batch_size=8,
        num_train_epochs=5,
        learning_rate=2e-5,
        save_strategy="no",
    )
    trainer = Trainer(model=base_model, args=args, train_dataset=ds)
    trainer.train()
    return base_model
```

100〜500 件のターゲット言語ラベルなら **`epochs=5` / `lr=2e-5`** が安全な既定。これより高い学習率は **多言語アライメントを崩壊** させ、結果として **「英語専用モデル」** が出来上がってしまいます。

---

## 6. 評価 — 集計しない

| 指標 | 何を見る |
|------|---------|
| **言語別の held-out 精度** | **集計しない**。aggregate は長尾の失敗を隠す。 |
| **単言語ベースライン対比** | データが十分にある言語では、スクラッチ単言語モデルが多言語モデルを上回ることがある。検証必須。 |
| **エンティティレベルのテスト** | ターゲット言語の固有名詞。ラテン文字遠い言語ではトークン化が弱い。 |
| **Cross-lingual consistency** | 同じ意味の 2 言語版で予測が一致するか。ギャップを測る。 |

---

## 7. Use It — 2026 年の本番スタック

| タスク | 推奨 |
|-------|------|
| 100 言語の分類 | XLM-R-base（〜270M）を fine-tune |
| ゼロショットテキスト分類 | `joeddav/xlm-roberta-large-xnli` |
| 多言語文埋め込み | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` |
| 200 言語の翻訳 | `facebook/nllb-200-distilled-600M`（Lesson 11） |
| 多言語生成 | Claude / GPT-4 / Aya-23 / mT5-XXL |
| 低リソース言語 | XLM-V or 関連高リソース言語での fine-tune |

性能が重要なら、**ターゲット言語の fine-tune 予算は必ず確保**。ゼロショットは出発点であり最終解ではない。

### 7.1 トークン化税（低リソース言語で何が起こるか）

多言語モデルは **全言語で 1 つのトークナイザ** を共有。その語彙は **英語・フランス語・スペイン語・中国語・ドイツ語が支配的なコーパス** で学習されています。優勢セットの外側の言語には、3 つの **税** が静かに積み上がります。

- **Fertility 税** … 低リソース言語のテキストは英語の **3〜5 倍** のトークンに化ける。文脈窓・学習効率・レイテンシを全部食う。
- **Variant 回復税** … 誤字・ダイアクリティック差・Unicode 正規化不一致・大文字小文字の変動が、埋め込み空間で **完全に無関係な系列** になる。母語話者には自明な文字対応が、モデルには学べない。
- **Capacity あふれ税** … 上の 2 税が文脈位置・層深さ・埋め込み次元を消費する。**実際の推論に残る容量は、高リソース言語のそれより常に小さい**。

実害の出方: 「Hindi で学習、loss も perplexity もまとも、本番出力が **微妙に間違う**」。形態論が文中で崩壊し、希少屈折が回復不能になる。

> **データ量で「壊れたトークナイザ」を補うことはできない**。

対策:

- ターゲット言語のカバレッジが良いトークナイザを選ぶ（**XLM-V の 1M 語彙** が直接的な改善）。
- 学習前に held-out ターゲットテキストの **fertility** を必ず計測。
- 真の長尾スクリプトには **byte-level フォールバック**（SentencePiece `byte_fallback=True`、GPT-2 風 byte-level BPE）を使い、**OOV を絶対に作らない**。

---

## 8. Ship It — 残しておくスキル

`outputs/skill-multilingual-picker.md`:

```markdown
---
name: multilingual-picker
description: 多言語 NLP タスク向けにソース言語・ターゲットモデル・評価計画を選定する。
version: 1.0.0
phase: 5
lesson: 18
tags: [nlp, multilingual, cross-lingual]
---

要件（対象言語、タスク種別、言語別ラベル件数）を受け取り、以下を出力する:

1. Fine-tune のソース言語。既定は英語。ターゲットに類型論的近縁の高リソース言語があるなら LANGRANK / qWALS で確認。
2. ベースモデル。XLM-R（分類） / mT5（生成） / NLLB（翻訳） / Aya-23（生成 LLM）。
3. Few-shot 予算。可能なら 100-500 件のターゲット言語例から開始。ゼロショットはラベリング不可能時のみ。
4. 評価計画。**言語別** 精度（集計しない）、cross-lingual 一貫性、非ラテン文字のエンティティ F1。

言語別評価なしの多言語モデルリリースは拒否する（集計は長尾失敗を隠す）。
トークン化カバレッジの低いスクリプト（アムハラ・ティグリニャ・多くのアフリカ系）には byte-fallback 対応モデルを要求する。
```

---

## 9. 練習問題

1. **Easy:** 英・仏・印・アラビアの 4 言語 × 10 文でゼロショット分類。言語別の精度を報告。仏が強く、印は中程度、アラビアはバラつくはず。
2. **Medium:** `paraphrase-multilingual-MiniLM-L12-v2` で多言語コーパスを跨ぐ cross-lingual retriever を構築。英語でクエリし、任意言語の文書を取得、Recall@5 を計測。
3. **Hard:** ヒンディー語分類タスクで「英語ソース fine-tune」と「ヒンディー語ソース fine-tune」を 500 件ずつで比較。どちらが勝つかと差を報告。LANGRANK 理論の小実証。

---

## 10. 用語集

| 用語 | よく語られる説明 | 実際の意味 |
|------|-----------------|-----------|
| Multilingual model | 1 モデル多言語 | 共有語彙と共有パラメータ。 |
| Cross-lingual transfer | A 言語で学習・B 言語で推論 | ソースで fine-tune、ターゲットラベル不要で評価。 |
| Zero-shot | ターゲットラベル無し | ターゲット言語で fine-tune せずに転移。 |
| Few-shot | 小規模ターゲットラベル | 100-500 件で fine-tune。 |
| mBERT | 初の多言語 LM | 104 言語、Wikipedia 学習。 |
| XLM-R | cross-lingual 標準 | 100 言語、CommonCrawl 学習の RoBERTa。 |
| NLLB | Meta 200 言語 MT | No Language Left Behind。低リソース 55 言語を含む。 |

---

## 11. さらに学ぶ

- **Conneau et al. (2019).** *Unsupervised Cross-lingual Representation Learning at Scale* — XLM-R 論文。
- **Pires, Schlinger, Garrette (2019).** *How Multilingual is Multilingual BERT?* — cross-lingual transfer 研究を立ち上げた解析論文。
- **Costa-jussà et al. (2022).** *No Language Left Behind* — NLLB-200 論文。
- **Üstün et al. (2024).** *Aya Model* — Cohere の多言語 LLM。
- **Language Similarity Predicts Cross-Lingual Transfer Learning Performance (2026)** — qWALS / LANGRANK ソース言語論文。
