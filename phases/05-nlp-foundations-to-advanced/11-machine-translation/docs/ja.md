---
title: "機械翻訳（Machine Translation）"
subtitle: "Phase 5 · Lesson 11 — NLP 研究を 30 年食わせ続け、今も食わせ続けるタスク"
author: "AI Engineering from Scratch"
lang: ja
---

# 機械翻訳（Machine Translation）

> 翻訳は、NLP 研究を 30 年食わせ続けてきたタスクであり、今も食わせ続けている。

**タイプ:** Build（自前で組む）
**言語:** Python
**前提:** Phase 5 · 10（Attention）, Phase 5 · 04（GloVe / FastText / Subword）
**所要:** 約 75 分

---

## 1. 何を解く問題か

ある言語の文を読んで、別の言語の文を生成する。それだけのタスクに見えますが、内側で起きていることはかなり複雑です。

- 入力長と出力長が異なる。
- 語順が言語間で異なる。
- ソース 1 語がターゲットでは複数語に展開されたり、逆もある。
- イディオムは 1 対 1 対応を拒む。

例: 「I miss you」のフランス語は **"tu me manques"**。直訳すると「**あなた**が私に欠けている」。語レベルのアラインメントは保たれません。

機械翻訳（MT）は、NLP に次々と発明を強いた **元凶のタスク** です。

- エンコーダ-デコーダ
- Attention
- Transformer
- そして LLM パラダイム

これら全てが「翻訳品質が測定可能で、人間との差が頑固に縮まらない」という現実から生まれました。

このレッスンでは歴史を飛ばし、**2026 年の現役パイプライン** を直接組みます。

- 多言語事前学習エンコーダ-デコーダ（**NLLB-200** または **mBART**）
- サブワードトークン化
- Beam search
- BLEU と chrF（と COMET）の評価
- 本番でいまだに「サイレントに通過する」5 つの失敗モード

---

## 2. 中心となる概念

現代の MT は **Transformer エンコーダ-デコーダ + 対訳テキスト学習**。

- エンコーダはソースをその言語のトークン化で読む。
- デコーダはターゲットをサブワード単位で 1 個ずつ生成。エンコーダ出力は **クロスアテンション**（Lesson 10）で参照される。
- デコーディングは beam search（greedy の罠を避ける）。
- 出力は detokenize、truecase 復元、参照訳と比較してスコア化。

実運用品質を左右する操作的決定は 3 つだけ。

| 決定 | 既定値（2026） |
|------|---------------|
| **トークナイザ** | 多言語混合コーパスで学習した SentencePiece BPE。NLLB のゼロショット対は **共有語彙** が支えている。 |
| **モデルサイズ** | `nllb-200-distilled-600M`（ラップトップ） / `nllb-200-3.3B`（本番標準） / `54.5B`（研究上限） |
| **デコーディング** | beam 幅 4–5、length penalty、用語整合性が要るときは constrained decoding。 |

### 図解：MT パイプライン

```{=latex}
\begin{center}
\begin{tikzpicture}[
  box/.style={draw, rounded corners=2pt, minimum width=2.0cm, minimum height=0.8cm,
              font=\small, align=center},
  src/.style={box, fill=blue!12},
  tgt/.style={box, fill=orange!22},
  modelbox/.style={box, fill=gray!15, minimum width=2.3cm},
  tokbox/.style={box, fill=green!18, minimum width=2.0cm},
  arr/.style={->, >=Stealth, thick}
]
  \node[src]      (s) at (0.0, 0)  {ソース\\\ttfamily The cats run.};
  \node[tokbox]   (st) at (2.6, 0) {SentencePiece\\(src=eng\_Latn)};
  \node[modelbox] (enc) at (5.4, 0) {Encoder\\(Transformer)};
  \node[modelbox] (dec) at (8.2, 0) {Decoder\\(beam=5)};
  \node[tokbox]   (dt) at (10.9, 0) {detokenize\\(tgt=fra\_Latn)};
  \node[tgt]      (t) at (13.5, 0)  {ターゲット\\\ttfamily Les chats courent.};

  \draw[arr] (s) -- (st);
  \draw[arr] (st) -- (enc);
  \draw[arr] (enc) -- (dec) node[midway, above, font=\tiny] {cross-attn};
  \draw[arr] (dec) -- (dt);
  \draw[arr] (dt) -- (t);

  \node[font=\tiny, anchor=north] at (5.4, -0.7)
    {\texttt{forced\_bos\_token\_id = "fra\_Latn"} で出力言語を強制};
\end{tikzpicture}
\end{center}
```

`forced_bos_token_id` がデコーダの **生成開始言語** を指定する仕組みです。これを間違えると **off-target generation**（後述）の原因になります。

---

## 3. Build It — 自前で組む

### 3.1 事前学習 MT を 1 回呼ぶ

```python
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

model_id = "facebook/nllb-200-distilled-600M"
tok = AutoTokenizer.from_pretrained(model_id, src_lang="eng_Latn")
model = AutoModelForSeq2SeqLM.from_pretrained(model_id)

src = "The cats are running."
inputs = tok(src, return_tensors="pt")

out = model.generate(
    **inputs,
    forced_bos_token_id=tok.convert_tokens_to_ids("fra_Latn"),
    num_beams=5,
    length_penalty=1.0,
    max_new_tokens=64,
)
print(tok.batch_decode(out, skip_special_tokens=True)[0])
# => Les chats courent.
```

重要な 3 点。

- `src_lang` … トークナイザに「どの言語の文字種・分割規則を使うか」を教える。
- `forced_bos_token_id` … デコーダに「何語で生成するか」を強制する。
- いずれも **NLLB 固有の流儀**。mBART や M2M-100 は別の流儀で、互換性はありません。

### 3.2 BLEU と chrF

- **BLEU** … 出力と参照の n-gram (1〜4) の精度の幾何平均 + brevity penalty。範囲 [0, 100]。読みづらい指標。
  - 30 BLEU = 使い物になる
  - 40 BLEU = 良い
  - 50 BLEU = 例外的
  - 差 1 未満はノイズ
- **chrF** … 文字レベルの F スコア。形態論的に豊かな言語（日本語、ロシア語、フィンランド語など）で BLEU が過小評価する分を補う。BLEU と並べて報告するのが標準。

```python
import sacrebleu

hypotheses = ["Les chats courent."]
references = [["Les chats courent."]]

bleu = sacrebleu.corpus_bleu(hypotheses, references)
chrf = sacrebleu.corpus_chrf(hypotheses, references)
print(f"BLEU: {bleu.score:.1f}  chrF: {chrf.score:.1f}")
```

必ず **sacrebleu** を使う。トークン化を内部で正規化してくれるので、論文間スコアが比較可能になります。**自前 BLEU 実装は誤解を招くベンチマークの温床**。

### 3.3 2026 年の評価ヒエラルキー（3 階層）

| 階層 | 代表指標 | 用途 |
|------|---------|------|
| **ヒューリスティック** | BLEU, chrF | 高速、参照ベース、解釈容易、言い換えに鈍感。レガシー比較・回帰検知。 |
| **学習型** | COMET, BLEURT, BERTScore | 人手評価で学習したニューラル指標。意味類似性を測る。**2026 本番の既定** は COMET。 |
| **LLM-as-judge** | GPT-4 / Claude 採点 | 参照なしで流暢さ・忠実度・トーン・文化適合性を評価。良いルーブリックなら **人手と 80% 一致**。 |

少なくとも **2 種類** を併用してリリース。リファレンスのない長尾言語対では **reference-free**（COMET-QE, BLEURT-QE, LLM-judge）が役立ちます。

### 3.4 本番で何が壊れるか — 5 つの失敗モード

事前学習パイプラインは **8 割** は流暢に翻訳し、**2 割** は静かに失敗します。

1. **Hallucination（幻覚）** … ソースに無い内容を発明。専門用語のドメインで多発。対策: ドメイン用語の constrained decoding、規制系コンテンツの人手レビュー、`len(出力) >> len(入力)` のアラート。
2. **Off-target generation** … モデルが **間違った言語** に訳す。NLLB は希少言語対で起こしがち。対策: `forced_bos_token_id` の二重チェック + 出力に言語 ID モデル（fasttext `lid.176` / langdetect）をかける。
3. **Terminology drift（用語ぶれ）** … `Sign up` を doc1 で `s'inscrire`、doc2 で `créer un compte` に。UI 文字列では **品質よりも一貫性** が重要。対策: 用語集制約付きデコーディング、ポストエディット辞書。
4. **Formality mismatch（敬語ミス）** … フランス語 `tu` vs `vous`、日本語の丁寧度。学習データで頻度の高い形に倒れる。対策: 敬語トークンプリフィクス、敬体専用コーパスで小モデルを fine-tune。
5. **Length explosion on short input** … 5 トークン未満のソースでは length penalty が崩れて出力が暴走。対策: ソース長に比例した **ハード上限**。

### 3.5 ドメイン fine-tune の最小レシピ

事前学習モデルは generalist。法務 / 医療 / ゲーム会話のような領域は、対訳での fine-tune で測定可能に改善します。

```python
from transformers import Trainer, TrainingArguments
from datasets import Dataset

pairs = [
    {"src": "The defendant pleaded guilty.",
     "tgt": "L'accusé a plaidé coupable."},
]

ds = Dataset.from_list(pairs)


def preprocess(ex):
    return tok(
        ex["src"],
        text_target=ex["tgt"],
        truncation=True,
        max_length=128,
        padding="max_length",
    )


ds = ds.map(preprocess, remove_columns=["src", "tgt"])

args = TrainingArguments(
    output_dir="out",
    per_device_train_batch_size=4,
    num_train_epochs=3,
    learning_rate=3e-5,
)
Trainer(model=model, args=args, train_dataset=ds).train()
```

経験則: **高品質な対訳 数千件 ≫ Web スクレイプのノイジー 数十万件**。学習データの品質は本番品質を左右する最大のレバー。

---

## 4. Use It — 2026 年の本番スタック

| ユースケース | 出発点 |
|-------------|--------|
| 任意言語対、200 言語 | `facebook/nllb-200-distilled-600M`（laptop） / `nllb-200-3.3B`（本番） |
| 英語中心、50 言語、高品質 | `facebook/mbart-large-50-many-to-many-mmt` |
| 英⇄仏 / 独 / 西、安く速く | Helsinki-NLP / Marian |
| ブラウザ内・低レイテンシ | ONNX 量子化 Marian（〜50 MB） |
| 品質最大化、コスト許容 | GPT-4 / Claude / Gemini に翻訳プロンプト |

2026 時点で、慣用表現・長文脈の翻訳では **LLM が専用 MT を上回る** 言語対も増えています。
トレードオフはトークン単価とレイテンシ。**スタイル一貫性・文脈長・プロンプトによるドメイン適応** が優先なら LLM、**スループット** 優先なら専用 MT。

---

## 5. Ship It — 残しておくスキル

`outputs/skill-mt-evaluator.md`:

```markdown
---
name: mt-evaluator
description: 翻訳出力のリリース可否を評価する。
version: 1.0.0
phase: 5
lesson: 11
tags: [nlp, translation, evaluation]
---

ソースと翻訳候補を受け取り、以下を出力する:

1. 自動スコア推定（BLEU/chrF 期待レンジ、参照の有無）。
2. 人手チェック 5 項目: (a) 内容保存（hallucination なし）/ (b) 正しい言語 / (c) 敬語整合 / (d) 用語集との整合 / (e) 長さ妥当性。
3. ドメイン固有チェック 1 件。例: 法務なら固有名詞と判例引用、医療なら薬品名と用量、UI ならプレースホルダー `{name}`。
4. 信頼度フラグ「Ship / Ship with review / Do not ship」。

言語 ID チェック無しの翻訳リリースは拒否する。
ユーザーが reference-free を明示しない限り、参照なし評価は拒否する。
1000 トークン超は chunked 翻訳が必要と警告する。
```

---

## 6. 練習問題

1. **Easy:** 英 5 文を仏 → 英にラウンドトリップ。意味は保存されるが語選択がドリフトする現象を確認。
2. **Medium:** 翻訳出力に `fasttext lid.176` または `langdetect` の言語 ID チェックを統合し、off-target 出力を返却前にトラップ。
3. **Hard:** 5,000 対のドメインコーパスで `nllb-200-distilled-600M` を fine-tune。BLEU の前後比較と、改善 / 回帰した文タイプを定性分析。

---

## 7. 用語集

| 用語 | よく語られる説明 | 実際の意味 |
|------|-----------------|-----------|
| BLEU | 翻訳スコア | n-gram 精度 + brevity penalty、[0, 100]。 |
| chrF | 文字レベル F | 文字 n-gram の F スコア。形態論豊かな言語に強い。 |
| NMT | ニューラル翻訳 | Transformer エンコーダ-デコーダ + 対訳学習。2017+ の既定。 |
| NLLB | 200 言語 MT | Meta の 200 言語事前学習モデル群。 |
| Constrained decoding | 制約付き生成 | 特定トークンや n-gram を出力に強制 / 禁止。 |
| Hallucination | 幻覚 | ソースに無い内容をモデルが発明する現象。 |

---

## 8. さらに学ぶ

- **Costa-jussà et al. (2022).** *No Language Left Behind* — NLLB 原論文。
- **Post (2018).** *A Call for Clarity in Reporting BLEU Scores* — sacrebleu 必須の理由。
- **Popović (2015).** *chrF* — chrF 原論文。
- **Hugging Face MT guide** — fine-tune の実践ウォークスルー。
