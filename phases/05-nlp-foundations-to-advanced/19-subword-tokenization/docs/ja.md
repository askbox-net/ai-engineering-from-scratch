---
title: "サブワードトークン化 — BPE, WordPiece, Unigram, SentencePiece"
subtitle: "Phase 5 · Lesson 19 — 現代 LLM が必ず通る最初のレイヤ"
author: "AI Engineering from Scratch"
lang: ja
---

# サブワードトークン化 — BPE, WordPiece, Unigram, SentencePiece

> 単語トークナイザは **未知語で詰まる**。文字トークナイザは **系列長が爆発する**。サブワードはその中間を取る。現代の **全ての** LLM はこの上で動いている。

**タイプ:** Learn（読み解き）
**言語:** Python
**前提:** Phase 5 · 01（テキスト処理）, Phase 5 · 04（GloVe / FastText / Subword）
**所要:** 約 60 分

---

## 1. 何を解く問題か

50,000 語の語彙を持つトークナイザ。ユーザーが `"untokenizable"` と入力する。
返ってくるのは `[UNK]`。モデルにはこの語の手がかりが **何も残らない**。

さらに悪いのは、コーパスの 90 パーセンタイル文書には **40 個の希少語** が含まれている、という現実。**文書 1 件あたり 40 ビットの情報が落ちる** ことになります。

**サブワードトークン化** はこれを解きます。

- 頻出語は 1 トークンのまま。
- 希少語は **意味のある断片** に分解される。
  例: `untokenizable` → `un`, `token`, `izable`。
- どんな文字列も最終的にバイト列なので、**学習データは原理的に全てをカバー**。

2026 年のフロンティア LLM は、すべて以下の組合せでデプロイされています。

| アルゴリズム | ライブラリ |
|-------------|-----------|
| BPE / Unigram / WordPiece のいずれか | tiktoken / SentencePiece / HF Tokenizers のいずれか |

**言語モデルを出荷するなら、必ずどちらかから選ぶ**ことになります。

---

## 2. 中心となる概念

### 2.1 アルゴリズム 4 種

| アルゴリズム | 仕組み | 採用モデル |
|-------------|--------|-----------|
| **BPE (Byte-Pair Encoding)** | 文字レベルから出発し、最頻出ペアを次々マージ。語彙サイズに達するまで繰り返す。 | GPT-2/3/4, Llama, Gemma, Qwen2, Mistral |
| **Byte-level BPE** | BPE をユニコード文字ではなく **256 個の生バイト** 上で実行。**`[UNK]` が原理的にゼロ**。 | GPT-2（50,257 = 256 + 50,000 merges + 1 special） |
| **Unigram** | 巨大な候補語彙から出発し、各トークンに unigram 確率を割当。**コーパス log-likelihood を最も下げない** トークンから順に枝刈り。サブワード正則化（推論時サンプリング）が可能。 | T5, mBART, ALBERT, XLNet, Gemma |
| **WordPiece** | 生頻度ではなく **コーパスの尤度を最大化** するペアをマージ。 | BERT, DistilBERT, ELECTRA |

### 2.2 ライブラリ 3 種

- **SentencePiece** … 語彙を **訓練する** ライブラリ（BPE / Unigram 両対応）。生 Unicode テキストから直接、空白を `▁` でエンコード。
- **tiktoken** … OpenAI の **エンコーダ専用**（Rust）。事前構築済み語彙（cl100k_base, o200k_base）への高速エンコード。**訓練機能なし**。
- **HF Tokenizers** … 訓練もサービングも両方。

#### 使い分けの目安

| やりたいこと | 選ぶもの |
|-------------|---------|
| 新規語彙の訓練（多言語、前トークン化なし） | SentencePiece か HF Tokenizers |
| GPT 互換の高速エンコード | tiktoken (cl100k_base, o200k_base) |
| 訓練 + サービングを 1 ライブラリで | HF Tokenizers |

### 2.3 図解：BPE のマージ進行

下図は単語 `lower` の BPE が、文字レベルから 4 回のマージを経て **1 トークン化** されるまでを示しています。

```{=latex}
\begin{center}
\begin{tikzpicture}[
  tok/.style={draw, rounded corners=2pt, minimum width=0.6cm, minimum height=0.55cm,
              font=\tiny\ttfamily, fill=gray!12},
  merged/.style={tok, fill=blue!22},
  done/.style={tok, fill=green!25, thick},
  arr/.style={->, >=Stealth, thick},
  it/.style={font=\tiny, anchor=east}
]
  \node[it] at (-0.4, 4.4) {Iter 0 (chars):};
  \node[tok] at (0.2, 4.4) {l};
  \node[tok] at (0.9, 4.4) {o};
  \node[tok] at (1.6, 4.4) {w};
  \node[tok] at (2.3, 4.4) {e};
  \node[tok] at (3.0, 4.4) {r};
  \node[tok] at (3.9, 4.4) {\textless/w\textgreater};

  \node[it] at (-0.4, 3.3) {Iter 1: l+o $\to$ lo};
  \node[merged] at (0.4, 3.3) {lo};
  \node[tok] at (1.4, 3.3) {w};
  \node[tok] at (2.1, 3.3) {e};
  \node[tok] at (2.8, 3.3) {r};
  \node[tok] at (3.7, 3.3) {\textless/w\textgreater};

  \node[it] at (-0.4, 2.2) {Iter 2: lo+w $\to$ low};
  \node[merged] at (0.5, 2.2) {low};
  \node[tok] at (1.7, 2.2) {e};
  \node[tok] at (2.4, 2.2) {r};
  \node[tok] at (3.3, 2.2) {\textless/w\textgreater};

  \node[it] at (-0.4, 1.1) {Iter 3: e+r $\to$ er};
  \node[merged] at (0.5, 1.1) {low};
  \node[merged] at (1.8, 1.1) {er};
  \node[tok] at (2.8, 1.1) {\textless/w\textgreater};

  \node[it] at (-0.4, 0.0) {Iter 4: low+er+\textless/w\textgreater\ $\to$ lower\textless/w\textgreater};
  \node[done] at (1.3, 0.0) {lower\textless/w\textgreater};

  \draw[arr, gray] (1.6, 4.0) -- (1.6, 3.7);
  \draw[arr, gray] (1.6, 2.9) -- (1.6, 2.6);
  \draw[arr, gray] (1.6, 1.8) -- (1.6, 1.5);
  \draw[arr, gray] (1.6, 0.7) -- (1.6, 0.4);

  \node[font=\tiny, anchor=west, align=left] at (5.0, 2.2)
    {\textbullet\ 最頻出ペアから順にマージ\\
     \textbullet\ \texttt{</w>} は単語末マーカー\\
     \textbullet\ マージ順序は保存され\\
     \phantom{\textbullet\ }推論時に同じ順で適用};
\end{tikzpicture}
\end{center}
```

**`</w>`** は単語末マーカー。これで `"low"`（接尾）と `"lower"`（接頭）が衝突しない。マージリストは **順序保存** され、推論時には同じ順で適用されます。

---

## 3. Build It — 自前で組む

### 3.1 BPE スクラッチ実装

```python
from collections import Counter


def train_bpe(corpus, num_merges):
    vocab = {tuple(word) + ("</w>",): count for word, count in corpus.items()}
    merges = []
    for _ in range(num_merges):
        pairs = Counter()
        for symbols, freq in vocab.items():
            for a, b in zip(symbols, symbols[1:]):
                pairs[(a, b)] += freq
        if not pairs:
            break
        best = pairs.most_common(1)[0][0]
        merges.append(best)
        vocab = apply_merge(vocab, best)
    return merges
```

アルゴリズムが暗黙に表現している 3 つの事実:

- `</w>` は **単語末マーカー**。接尾辞と接頭辞を区別する。
- **頻度重み付け** で高頻度ペアが先勝。
- マージリストは **順序付き**。推論時は学習順に適用。

### 3.2 学習済みマージで encode

```python
def encode_bpe(word, merges):
    symbols = list(word) + ["</w>"]
    for a, b in merges:
        i = 0
        while i < len(symbols) - 1:
            if symbols[i] == a and symbols[i + 1] == b:
                symbols = symbols[:i] + [a + b] + symbols[i + 2:]
            else:
                i += 1
    return symbols
```

素朴版は $O(n \cdot |\text{merges}|)$。tiktoken / HF Tokenizers の本番実装は **merge-rank ルックアップ + 優先度付きキュー** で **準線形時間**。

### 3.3 SentencePiece の実用

```python
import sentencepiece as spm

spm.SentencePieceTrainer.train(
    input="corpus.txt",
    model_prefix="my_tokenizer",
    vocab_size=8000,
    model_type="bpe",            # or "unigram"
    character_coverage=0.9995,   # CJK では 0.995 程度に下げる
    normalization_rule_name="nmt_nfkc",
)

sp = spm.SentencePieceProcessor(model_file="my_tokenizer.model")
print(sp.encode("untokenizable", out_type=str))
# ['▁un', 'token', 'izable']
```

押さえどころ:

- **前トークン化不要** … 生テキストを直接受ける。
- 空白は **`▁`** でエンコード。
- `character_coverage` … 希少文字を残すか `<unk>` にマップするかの閾値（英語 0.9995 / 日本語 0.995 が目安）。

### 3.4 tiktoken（OpenAI 互換語彙の高速エンコード）

```python
import tiktoken

enc = tiktoken.get_encoding("o200k_base")
print(enc.encode("untokenizable"))         # [127340, 101028]
print(len(enc.encode("Hello, world!")))    # 4
```

エンコード専用。Rust バックエンドで **高速**。バイト数計算・コスト見積・コンテキスト窓予算で GPT-4/5 と **完全一致**。

---

## 4. 2026 年でも本番でハマる落とし穴

### 4.1 Tokenizer drift（語彙ドリフト）

語彙 A で学習、語彙 B でデプロイ。トークン ID がズレ、出力がゴミに。
**対策:** `tokenizer.json` のハッシュを **CI でチェック**。

### 4.2 Whitespace ambiguity

BPE では `"hello"` と `" hello"` が **別トークン** になる。
**対策:** `add_special_tokens` と `add_prefix_space` を **明示**。

### 4.3 多言語のアンダートレーニング

英語偏重コーパスで学習した語彙は、**非ラテン文字を 5〜10 倍のトークンに分割**。同じプロンプトでも、日本語・アラビア語は GPT-3.5 で **5〜10 倍のコスト**。`o200k_base` で部分的に改善。

### 4.4 絵文字スプリット

1 個の絵文字が **5 トークン** になることもある。コンテキスト予算時に **絵文字の取り扱いを必ずチェックポイント**。

---

## 5. Use It — 2026 年の本番スタック

| 状況 | 選択 |
|------|------|
| 単言語モデルをスクラッチ学習 | HF Tokenizers（BPE） |
| 多言語モデルを学習 | SentencePiece（Unigram, `character_coverage=0.9995`） |
| OpenAI 互換 API のサービング | tiktoken（GPT-4+ は `o200k_base`） |
| ドメイン特化語彙（コード / 数学 / タンパク質） | カスタム BPE をドメインコーパスで訓練、基底語彙とマージ |
| エッジ推論、小モデル | Unigram（小語彙の方が効く） |

**語彙サイズはスケーリング決定**。定数ではない。ざっくり指標:

| モデル規模 | 語彙サイズ |
|-----------|-----------|
| < 1B params | 32k |
| 1〜10B | 50〜100k |
| 多言語・フロンティア | 200k+ |

---

## 6. Ship It — 残しておくスキル

`outputs/skill-bpe-vs-wordpiece.md`:

```markdown
---
name: tokenizer-picker
description: コーパスとデプロイ先に応じてトークナイザのアルゴリズム・語彙サイズ・ライブラリを選定。
version: 1.0.0
phase: 5
lesson: 19
tags: [nlp, tokenization]
---

コーパス（サイズ・言語・ドメイン）とデプロイ先（スクラッチ学習 / fine-tune / API 互換推論）
を受け取り、以下を出力する:

1. アルゴリズム。BPE / Unigram / WordPiece と一文の理由。
2. ライブラリ。SentencePiece / HF Tokenizers / tiktoken と理由。
3. 語彙サイズ。1k 単位で丸める。モデル規模と言語カバレッジから根拠。
4. カバレッジ設定。`character_coverage`、`byte_fallback`、特殊トークンリスト。
5. 検証計画。held-out での平均 tokens-per-word、OOV 率、圧縮率、エンコード→デコードの往復一致。

希少文字含むコーパスで `character_coverage < 0.995` の学習は拒否する。
CI で `tokenizer.json` ハッシュチェックなしのリリースは拒否する。
単言語語彙が 16k 未満ならアンダースペックの可能性ありと警告する。
```

---

## 7. 練習問題

1. **Easy:** `code/main.py` の小コーパスで 500 マージの BPE を訓練し、held-out 3 単語をエンコード。**正確に 1 トークン** になった数と **複数トークン** になった数を集計。
2. **Medium:** 100 件の英語 Wikipedia 文に対し、`cl100k_base` / `o200k_base` / 自前 SentencePiece BPE（語彙 32k）で **圧縮率** を比較。
3. **Hard:** 同コーパスを BPE / Unigram / WordPiece で訓練し、下流の感情分類器で F1 を比較。**1 ポイント超** の差が出るか確認。

---

## 8. 用語集

| 用語 | よく語られる説明 | 実際の意味 |
|------|-----------------|-----------|
| BPE | Byte-Pair Encoding | 最頻出文字ペアの貪欲マージを語彙サイズ達成まで繰り返す。 |
| Byte-level BPE | 未知トークン無し | 生 256 バイト上の BPE。GPT-2 / Llama で採用。 |
| Unigram | 確率的トークナイザ | 大候補集合から log-likelihood で枝刈り。T5 / Gemma で採用。 |
| SentencePiece | 空白対応の訓練ライブラリ | 生テキスト上で BPE/Unigram を訓練。空白を `▁` でエンコード。 |
| tiktoken | 高速エンコーダ | OpenAI の Rust 製 BPE エンコーダ。**訓練機能なし**。 |
| Merge list | マージの魔法表 | `(a, b) → ab` の順序リスト。推論時は同じ順で適用。 |
| Character coverage | 希少文字の閾値 | 訓練コーパスの何 % の文字を語彙でカバーするか。〜0.9995 が典型。 |

---

## 9. さらに学ぶ

- **Sennrich, Haddow, Birch (2015).** *Neural Machine Translation of Rare Words with Subword Units* — BPE 原論文。
- **Kudo (2018).** *Subword Regularization with Unigram Language Model* — Unigram 論文。
- **Kudo & Richardson (2018).** *SentencePiece: A simple and language independent subword tokenizer* — ライブラリ論文。
- **Hugging Face Tokenizer Summary** — 簡潔な比較リファレンス。
- **OpenAI tiktoken repo** — cookbook と語彙一覧。
