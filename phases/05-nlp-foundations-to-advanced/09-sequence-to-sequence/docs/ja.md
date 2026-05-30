---
title: "Sequence-to-Sequence モデル"
subtitle: "Phase 5 · Lesson 09 — Attention が必要になる理由を体感する"
author: "AI Engineering from Scratch"
lang: ja
---

# Sequence-to-Sequence モデル

> 翻訳者のふりをする 2 つの RNN。彼らがぶつかる **ボトルネック**こそ、Attention が生まれた理由。

**タイプ:** Build（自前で組む）
**言語:** Python
**前提:** Phase 5 · 08（CNN/RNN for Text）, Phase 3 · 11（PyTorch 入門）
**所要:** 約 75 分

---

## 1. 何を解く問題か

これまで扱ってきた分類タスクは、**可変長の系列 → 1 つのラベル** という写像でした。
翻訳は違います。**可変長の系列 → もう一つの可変長の系列** という写像で、

- 入力と出力の **語彙が違う**
- **言語が違う** こともある
- **長さが等しい保証もない**

このタスクを「あえてシンプルに」割った成功例が、Sutskever, Vinyals, Le (2014) の **seq2seq** アーキテクチャです。レシピはこう。

1. RNN を 2 本用意する。
2. 1 本目（**エンコーダ**）でソース文を読み、最後の隠れ状態を **コンテキストベクトル** として吐く。
3. 2 本目（**デコーダ**）はそのベクトルから出発し、1 トークンずつターゲット文を生成する。

実装は Lesson 08 で組んだ RNN を **2 つ繋げ替えただけ**。

このレッスンを学ぶ理由は 2 つ。

- **「ボトルネック」という失敗を体で覚える。** これが NLP で最も教育的な失敗事例。Attention と Transformer が「何のために生まれたのか」を腑に落とすには、まずここで失敗を踏む必要があります。
- **学習レシピ（teacher forcing、scheduled sampling、推論時の beam search）が今も全部使える。** 現代の LLM 生成系統にもそのまま継承されています。

---

## 2. 中心となる概念

### 2.1 アーキテクチャ全体像

- **エンコーダ。** ソース文を読む RNN。最終隠れ状態が **コンテキストベクトル** = 入力全体の固定長要約。
- **デコーダ。** コンテキストベクトルで初期化される別の RNN。各ステップで「直前に生成したトークン」を入力に取り、語彙上の確率分布を出力。argmax か sample で次のトークンを選び、それをまた入力に戻して繰り返す。`<EOS>` トークンが出るか最大長に達したら終了。
- **学習。** デコーダの各ステップでクロスエントロピー損失を計算し、系列で総和。両ネットを通して BPTT。

### 2.2 Teacher Forcing と Exposure Bias

**Teacher forcing** … 学習時、デコーダの $t$ ステップ目の入力には、**1 つ前のステップで自分が予測したトークンではなく、正解のトークン** を渡します。これをやらないと、序盤のミスが連鎖して学習が立ち上がりません。

しかし推論時には自分の予測しか使えないので、

> **学習時の入力分布 ≠ 推論時の入力分布**

というギャップが必ず生じます。これが **Exposure Bias**（露出バイアス）。

### 2.3 ボトルネックの正体

エンコーダが学んだ情報の **すべて** が、たった一つのコンテキストベクトルに圧縮されなければなりません。

- 長文 → ディテールを失う。
- 希少語 → 表現が不鮮明に。
- 語順の反転（仏語 `chat noir` → 英語 `black cat`） → モデルが「計算する」のではなく「丸暗記する」しかない。

Attention（Lesson 10）はこのボトルネックを **デコーダがエンコーダの全ステップを見られるようにする** ことで、原理的に解消します。

### 2.4 図解：seq2seq の情報フロー

下図は、3 トークン入力 `je suis là` を 3 トークン出力 `i am here` に翻訳する seq2seq の情報フローを示しています。

```{=latex}
\begin{center}
\begin{tikzpicture}[
  enc/.style={draw, rounded corners=2pt, minimum width=1.1cm, minimum height=0.6cm,
              font=\tiny, fill=blue!15},
  dec/.style={draw, rounded corners=2pt, minimum width=1.1cm, minimum height=0.6cm,
              font=\tiny, fill=orange!25},
  ctx/.style={draw, circle, minimum size=0.9cm, font=\tiny\bfseries, fill=red!20},
  tok/.style={font=\tiny\ttfamily},
  arr/.style={->, >=Stealth, thick}
]
  \node[tok] (s1) at (0.0, 1.6) {je};
  \node[tok] (s2) at (1.2, 1.6) {suis};
  \node[tok] (s3) at (2.4, 1.6) {là};

  \node[enc] (e1) at (0.0, 0.6) {h1};
  \node[enc] (e2) at (1.2, 0.6) {h2};
  \node[enc] (e3) at (2.4, 0.6) {h3};

  \draw[arr] (s1.south) -- (e1.north);
  \draw[arr] (s2.south) -- (e2.north);
  \draw[arr] (s3.south) -- (e3.north);
  \draw[arr, blue!70!black] (e1) -- (e2);
  \draw[arr, blue!70!black] (e2) -- (e3);

  \node[ctx] (c) at (4.2, 0.6) {ctx};
  \draw[arr, red!70!black, very thick] (e3) -- (c) node[midway, above, font=\tiny] {圧縮};

  \node[dec] (d1) at (6.0, 0.6) {s1};
  \node[dec] (d2) at (7.2, 0.6) {s2};
  \node[dec] (d3) at (8.4, 0.6) {s3};

  \draw[arr, red!70!black, very thick] (c) -- (d1);
  \draw[arr, orange!80!black] (d1) -- (d2);
  \draw[arr, orange!80!black] (d2) -- (d3);

  \node[tok] (o1) at (6.0, -0.4) {i};
  \node[tok] (o2) at (7.2, -0.4) {am};
  \node[tok] (o3) at (8.4, -0.4) {here};
  \draw[arr] (d1.south) -- (o1.north);
  \draw[arr] (d2.south) -- (o2.north);
  \draw[arr] (d3.south) -- (o3.north);

  \node[font=\tiny, anchor=north, red!70!black] at (4.2, -0.2)
    {ここが唯一の情報経路 = ボトルネック};
\end{tikzpicture}
\end{center}
```

エンコーダの隠れ状態 `h1, h2, h3` のうち、**デコーダが見られるのは `h3` 経由のコンテキストベクトル 1 本だけ**。`h1`（"je"）の情報も `h2`（"suis"）の情報も、`h3` に圧縮された形でしか使えません。

---

## 3. Build It — 自前で組む

### 3.1 エンコーダ

```python
import torch
import torch.nn as nn


class Encoder(nn.Module):
    def __init__(self, src_vocab_size, embed_dim, hidden_dim):
        super().__init__()
        self.embed = nn.Embedding(src_vocab_size, embed_dim, padding_idx=0)
        self.gru = nn.GRU(embed_dim, hidden_dim, batch_first=True)

    def forward(self, src):
        e = self.embed(src)
        outputs, hidden = self.gru(e)
        return outputs, hidden
```

- `outputs` は `[batch, seq_len, hidden_dim]` … 入力 1 位置ごとの隠れ状態。
- `hidden` は `[1, batch, hidden_dim]` … **最終ステップだけ**。

Lesson 08 では分類用に `outputs` を pool しました。ここでは **`hidden`（最終状態）だけ** をコンテキストとして使い、`outputs` は **捨てます**。後で Attention がこの捨てた `outputs` を「取り戻す」ことになります。

### 3.2 デコーダ

```python
class Decoder(nn.Module):
    def __init__(self, tgt_vocab_size, embed_dim, hidden_dim):
        super().__init__()
        self.embed = nn.Embedding(tgt_vocab_size, embed_dim, padding_idx=0)
        self.gru = nn.GRU(embed_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, tgt_vocab_size)

    def forward(self, token, hidden):
        e = self.embed(token)
        out, hidden = self.gru(e, hidden)
        logits = self.fc(out)
        return logits, hidden
```

デコーダは **1 ステップずつ** 呼びます。入力はバッチ単位の単一トークン＋現在の隠れ状態。出力は語彙ロジット＋更新後の隠れ状態。

### 3.3 学習ループ（teacher forcing 付き）

```python
def train_batch(encoder, decoder, src, tgt, bos_id, optimizer,
                teacher_forcing_ratio=0.9):
    optimizer.zero_grad()
    _, hidden = encoder(src)
    batch_size, tgt_len = tgt.shape
    input_token = torch.full((batch_size, 1), bos_id, dtype=torch.long)
    loss = 0.0
    loss_fn = nn.CrossEntropyLoss(ignore_index=0)

    for t in range(tgt_len):
        logits, hidden = decoder(input_token, hidden)
        step_loss = loss_fn(logits.squeeze(1), tgt[:, t])
        loss += step_loss
        use_teacher = torch.rand(1).item() < teacher_forcing_ratio
        if use_teacher:
            input_token = tgt[:, t].unsqueeze(1)
        else:
            input_token = logits.argmax(dim=-1)

    loss.backward()
    optimizer.step()
    return loss.item() / tgt_len
```

ハイパラ 2 つ。

- `ignore_index=0` … パディングトークンの損失を計算しない。
- `teacher_forcing_ratio` … 各ステップで「正解トークンを使う確率」。`1.0` から始め、学習が進むにつれて `0.5` 程度に下げていく **scheduled sampling** で、推論時のギャップを縮めます。

### 3.4 推論ループ（greedy）

```python
@torch.no_grad()
def greedy_decode(encoder, decoder, src, bos_id, eos_id, max_len=50):
    _, hidden = encoder(src)
    batch_size = src.shape[0]
    input_token = torch.full((batch_size, 1), bos_id, dtype=torch.long)
    output_ids = []
    for _ in range(max_len):
        logits, hidden = decoder(input_token, hidden)
        next_token = logits.argmax(dim=-1)
        output_ids.append(next_token)
        input_token = next_token
        if (next_token == eos_id).all():
            break
    return torch.cat(output_ids, dim=1)
```

**Greedy** は毎ステップで最高確率トークンを選ぶ最も素朴な方法。一度決めたトークンは取り消せないので暴走しがち。

**Beam search** は上位 $k$ 個の部分系列を並行に保ち、最後にスコアの最も高い完成形を選びます。実務では **beam 幅 3〜5** が標準。

### 3.5 ボトルネックを実演する

ソースとターゲットを **同一にする** 単純なコピータスクで挙動を見ます。

| 系列長 | コピー精度 |
|--------|-----------|
| 5      | 98%       |
| 10     | 91%       |
| 20     | 62%       |
| 40     | 23%       |

GRU 隠れ状態 1 本では、40 トークンの入力を **損失なく圧縮できません**。情報はエンコーダの各ステップに存在しているのに、デコーダが最終状態しか見られないからです。Attention が直接これを解決します。

---

## 4. Use It — 既存実装で動かす

PyTorch には `nn.Transformer` と `nn.LSTM` ベースの seq2seq テンプレートがあります。Hugging Face `transformers` には **エンコーダ-デコーダ事前学習済みモデル**（BART, T5, mBART, NLLB）が揃っています。

```python
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

tok = AutoTokenizer.from_pretrained("facebook/bart-base")
model = AutoModelForSeq2SeqLM.from_pretrained("facebook/bart-base")

src = tok("Translate this to French: Hello, how are you?",
          return_tensors="pt")
out = model.generate(**src, max_new_tokens=50, num_beams=4)
print(tok.decode(out[0], skip_special_tokens=True))
```

現代のエンコーダ-デコーダは中身が RNN → Transformer に変わっただけで、**高レイヤの構造（エンコーダ + デコーダ + トークン逐次生成）は 2014 年の seq2seq と完全に同じ**。

### 4.1 RNN ベース seq2seq を今あえて使う場面

新規案件ではほぼ **ない** が、例外として、

- **ストリーミング翻訳。** 入力 1 トークンずつ来る、メモリ制約が厳しい。
- **オンデバイス生成。** Transformer のメモリが乗らない端末。
- **教育目的。** ボトルネックを体感するのが Transformer を最短で理解する道。

### 4.2 Exposure Bias 緩和策

- **Scheduled sampling** … 学習中に teacher forcing 比率を徐々に下げる。
- **Minimum risk training** … トークン単位 CE ではなく文単位 BLEU を最大化。
- **強化学習による fine-tune** … 系列単位の報酬で生成器を更新。**LLM の RLHF はこの系譜**。

いずれも Transformer ベース生成にもそのまま適用できます。

---

## 5. Ship It — 残しておくプロンプト

`outputs/prompt-seq2seq-design.md`:

```markdown
---
name: seq2seq-design
description: 与えられたタスクに対し seq2seq パイプラインを設計する。
phase: 5
lesson: 09
---

タスク（翻訳 / 要約 / 言い換え / クエリ書き換え）を受け取り、以下を出力する:

1. アーキテクチャ。事前学習 Transformer エンコーダ-デコーダ（BART / T5 / mBART / NLLB）が既定。RNN seq2seq は制約付き案件のみ。
2. 出発チェックポイント名（`facebook/bart-base`, `google/flan-t5-base`, `facebook/nllb-200-distilled-600M` など）と、タスク・言語カバレッジへの適合理由。
3. デコーディング戦略。決定論には greedy、品質には beam 4-5、多様性には温度付きサンプリング。一文で正当化。
4. リリース前に確認すべき失敗モードを 1 つ。Exposure bias は長文出力でドリフトとして現れる。
   90 パーセンタイル長で 20 件生成し目で確認。

100 万件未満の対訳でスクラッチ学習する提案は拒否。
ユーザー対面の生成で greedy を使うパイプラインは「ループや反復を起こしやすい」と指摘する。
```

---

## 6. 練習問題

1. **Easy:** Lesson 09 のコピータスクを実装。長さ 5, 10, 20 で精度を測り、ボトルネック現象を再現。
2. **Medium:** Beam search（幅 3）を実装し、小さな対訳コーパスで greedy と BLEU を比較。どこで beam が勝ち、どこで差がないかを文書化。
3. **Hard:** `facebook/bart-base` を 1 万件の言い換えデータで fine-tune。base モデルの beam-4 出力と比較し、BLEU と定性 10 例を報告。

---

## 7. 用語集

| 用語 | よく語られる説明 | 実際の意味 |
|------|-----------------|-----------|
| エンコーダ | 入力 RNN | ソースを読み、ステップごとの隠れ状態と最終コンテキストを返す。 |
| デコーダ | 出力 RNN | コンテキストから初期化。ターゲットを 1 トークンずつ生成。 |
| コンテキストベクトル | 要約 | エンコーダ最終隠れ状態。固定長。Attention が解消するボトルネック。 |
| Teacher forcing | 正解トークン使用 | 学習時にデコーダ入力として直前の **正解** を渡す。 |
| Exposure bias | 学習-推論ギャップ | 自分のミスからのリカバリを訓練していない。 |
| Beam search | より良いデコーディング | 上位 k 個の部分系列を保持しながら最良完成形を探索。 |

---

## 8. さらに学ぶ

- **Sutskever, Vinyals, Le (2014).** *Sequence to Sequence Learning with Neural Networks* — seq2seq 原論文。4 ページ。
- **Cho et al. (2014).** *Learning Phrase Representations using RNN Encoder-Decoder for SMT* — GRU とエンコーダ-デコーダ枠組みを導入。
- **Bahdanau, Cho, Bengio (2014).** *NMT by Jointly Learning to Align and Translate* — Attention 論文。次レッスンへ直結。
- **PyTorch "NLP from Scratch" チュートリアル** — seq2seq + Attention の実装ガイド。
