---
title: "テキスト向け CNN と RNN（TextCNN, LSTM, GRU）"
subtitle: "Phase 5 · Lesson 08 — Attention 直前の到達点を体感する"
author: "AI Engineering from Scratch"
lang: ja
---

# テキスト向け CNN と RNN（TextCNN, LSTM, GRU）

> 畳み込みは n-gram を学習する。再帰は記憶する。どちらも Attention によって主役の座を譲ったが、**制約付きハードウェアでは今も現役**。

**タイプ:** Build（自前で組む）
**言語:** Python
**前提:** Phase 3 · 11（PyTorch 入門）, Phase 5 · 03（単語埋め込み）, Phase 4 · 02（畳み込みをスクラッチで）
**所要:** 約 75 分

---

## 1. 何を解く問題か

TF-IDF や Word2Vec が出力するのは **語順を無視したフラットなベクトル** でした。

> `dog bites man` と `man bites dog`

を、これらの表現に基づく分類器は区別できません。
ところが現実には、**語順そのものが信号** になる場面はたくさんあります。

Transformer が現れる前、この穴を埋めたのが次の 2 系統のニューラルアーキテクチャです。

- **テキスト向け CNN（TextCNN）** … 単語埋め込み列に 1 次元畳み込みをかける。幅 3 のフィルタは「学習可能な trigram 検出器」。複数の幅 (2,3,4,5) を重ねれば多スケールの n-gram を一斉に検出。Max-pool で固定長表現にまとめる。**並列・速い・浅い**。
- **再帰ニューラルネット（RNN, LSTM, GRU）** … トークンを 1 個ずつ読み、隠れ状態に情報を引き継ぐ。**逐次・記憶あり・可変長**。2014〜2017 年は系列モデリングの王座。そこに Attention が来た。

このレッスンでは両方を組んでから、「**それでも Attention が必要になった理由**」までを言語化します。

---

## 2. 中心となる概念

### 2.1 TextCNN（Kim, 2014）

1. トークン → 埋め込みベクトル列 $\vect{X} \in \mathbb{R}^{L \times d}$。
2. 幅 $k$ の 1D 畳み込みで連続する $k$-gram にフィルタをかけ、特徴マップを得る。
3. **Global max-pooling** で時間軸を畳み、各フィルタにつき 1 スカラに圧縮。
4. 複数の幅（2, 3, 4 …）の出力を連結し、線形分類器で出力。

なぜ効くのか:

- **フィルタ＝学習可能な n-gram。**
- **Max-pool は位置不変。** `not good` が文頭でも文中でも同じ特徴が発火する。
- 3 種類の幅 × 100 個 = **300 個の n-gram 検出器** が同時に立ち上がる。
- 学習は **完全並列**。逐次依存なし。

### 2.2 RNN, LSTM, GRU

各時刻 $t$ で隠れ状態を更新します。

$$
\vect{h}_t = f(\vect{W} \vect{x}_t + \vect{U} \vect{h}_{t-1} + \vect{b})
$$

$\vect{W}, \vect{U}, \vect{b}$ は時間で共有。$\vect{h}_T$ は系列全体のプレフィックスを **要約** している、というメンタルモデル。

しかし素の RNN は **勾配消失 / 勾配爆発** を起こします（後述）。

- **LSTM** … 入力ゲート・忘却ゲート・出力ゲートに加え **セル状態 $\vect{c}_t$** を持ち、勾配が「ハイウェイ」を通って長距離を流れる。
- **GRU** … ゲートを 2 つに圧縮した簡易版。LSTM とほぼ同精度、パラメータが少ない。

**双方向（Bidirectional）** RNN は、順方向と逆方向の 2 本を走らせ、各トークンの表現に **左右両方の文脈** を埋め込みます。タギング系タスクで必須。

### 2.3 図解：TextCNN と BiLSTM の違い

下図は、同じ系列 `the cats were running .` に対して 2 つのアーキテクチャがどう特徴を取り出すかを示しています。

```{=latex}
\begin{center}
\begin{tikzpicture}[
  emb/.style={draw, rounded corners=2pt, minimum width=1.0cm, minimum height=0.6cm,
              font=\tiny\ttfamily, fill=gray!10},
  filt/.style={draw, rounded corners=2pt, minimum width=1.6cm, minimum height=0.6cm,
              font=\tiny, fill=blue!15},
  pool/.style={draw, rounded corners=2pt, minimum width=1.6cm, minimum height=0.6cm,
              font=\tiny, fill=blue!30},
  hid/.style={draw, circle, minimum size=0.5cm, font=\tiny, fill=orange!20},
  arr/.style={->, >=Stealth, thick, gray}
]
  \node[font=\small\bfseries] at (0, 2.4) {TextCNN};
  \node[emb] (e1) at (-2.0, 1.3) {the};
  \node[emb] (e2) at (-1.0, 1.3) {cats};
  \node[emb] (e3) at ( 0.0, 1.3) {were};
  \node[emb] (e4) at ( 1.0, 1.3) {run.};
  \node[emb] (e5) at ( 2.0, 1.3) {.};

  \node[filt] (f1) at (-1.5, 0.3) {w=2};
  \node[filt] (f2) at ( 0.0, 0.3) {w=3};
  \node[filt] (f3) at ( 1.5, 0.3) {w=4};

  \node[pool] (p) at (0, -0.7) {global max-pool};

  \draw[arr] (e1.south) -- (f1.north);
  \draw[arr] (e2.south) -- (f1.north);
  \draw[arr] (e2.south) -- (f2.north);
  \draw[arr] (e3.south) -- (f2.north);
  \draw[arr] (e4.south) -- (f2.north);
  \draw[arr] (e3.south) -- (f3.north);
  \draw[arr] (e4.south) -- (f3.north);
  \draw[arr] (e5.south) -- (f3.north);
  \draw[arr] (f1.south) -- (p.north);
  \draw[arr] (f2.south) -- (p.north);
  \draw[arr] (f3.south) -- (p.north);

  \node[font=\small\bfseries] at (8.5, 2.4) {BiLSTM};
  \node[emb] (g1) at (6.5, 1.3) {the};
  \node[emb] (g2) at (7.5, 1.3) {cats};
  \node[emb] (g3) at (8.5, 1.3) {were};
  \node[emb] (g4) at (9.5, 1.3) {run.};
  \node[emb] (g5) at (10.5, 1.3) {.};

  \node[hid] (h1) at (6.5, 0.3) {h1};
  \node[hid] (h2) at (7.5, 0.3) {h2};
  \node[hid] (h3) at (8.5, 0.3) {h3};
  \node[hid] (h4) at (9.5, 0.3) {h4};
  \node[hid] (h5) at (10.5, 0.3) {h5};

  \draw[arr] (g1.south) -- (h1.north);
  \draw[arr] (g2.south) -- (h2.north);
  \draw[arr] (g3.south) -- (h3.north);
  \draw[arr] (g4.south) -- (h4.north);
  \draw[arr] (g5.south) -- (h5.north);

  \draw[arr, blue!70!black] (h1) -- (h2);
  \draw[arr, blue!70!black] (h2) -- (h3);
  \draw[arr, blue!70!black] (h3) -- (h4);
  \draw[arr, blue!70!black] (h4) -- (h5);
  \draw[arr, red!70!black] (h5) to[bend right=25] (h4);
  \draw[arr, red!70!black] (h4) to[bend right=25] (h3);
  \draw[arr, red!70!black] (h3) to[bend right=25] (h2);
  \draw[arr, red!70!black] (h2) to[bend right=25] (h1);

  \node[font=\tiny, blue!70!black] at (8.5, -0.4) {順方向 →};
  \node[font=\tiny, red!70!black]  at (8.5, -0.8) {← 逆方向};
\end{tikzpicture}
\end{center}
```

- **TextCNN（左）**: 幅の異なるフィルタが同時に効き、max-pool で位置不変な特徴に。**並列で速い**。
- **BiLSTM（右）**: 隠れ状態が左右両方向に伝播し、各トークンが全文脈を見られる。**逐次だが長距離依存に強い**。

---

## 3. Build It — 自前で組む

### 3.1 TextCNN（PyTorch）

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class TextCNN(nn.Module):
    def __init__(self, vocab_size, embed_dim, n_classes,
                 filter_widths=(2, 3, 4), n_filters=64, dropout=0.3):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.convs = nn.ModuleList([
            nn.Conv1d(embed_dim, n_filters, kernel_size=k)
            for k in filter_widths
        ])
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(n_filters * len(filter_widths), n_classes)

    def forward(self, token_ids):
        x = self.embed(token_ids).transpose(1, 2)
        pooled = []
        for conv in self.convs:
            c = F.relu(conv(x))
            p = F.max_pool1d(c, c.size(2)).squeeze(2)
            pooled.append(p)
        h = torch.cat(pooled, dim=1)
        return self.fc(self.dropout(h))
```

`transpose(1, 2)` の意味:

- 埋め込み層出力は `[batch, seq_len, embed_dim]`。
- `nn.Conv1d` は **中央軸をチャンネル** とみなすので、`[batch, embed_dim, seq_len]` に並べ替える。
- max-pool 後の出力は **入力長に依存しない固定長**。

### 3.2 LSTM 分類器

```python
class LSTMClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, n_classes,
                 bidirectional=True, dropout=0.3):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim,
                            batch_first=True, bidirectional=bidirectional)
        factor = 2 if bidirectional else 1
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * factor, n_classes)

    def forward(self, token_ids):
        x = self.embed(token_ids)
        out, _ = self.lstm(x)
        pooled = out.max(dim=1).values
        return self.fc(self.dropout(pooled))
```

**最終隠れ状態ではなく max-pool** を使うのが実務的なコツ。長い系列では「最終状態」だけだと末尾の情報が支配的になり、初頭の手がかりを取りこぼします。

### 3.3 勾配消失の直観

素の RNN は長距離依存を学べません。理由は、

$$
\frac{\partial \mathcal{L}}{\partial \vect{h}_1} \;\propto\; \prod_{t=2}^{T} \frac{\partial \vect{h}_t}{\partial \vect{h}_{t-1}}
$$

長さ $T$ の系列を逆伝播するとき、再帰重み（の固有値）を **$T-1$ 回掛け算** することになります。

- 重みが 1 より小さければ → 急速に **消失（vanishing）**
- 1 より大きければ → 急速に **爆発（exploding）**

```python
def vanishing_gradient_sim(seq_len, recurrent_weight=0.9):
    return recurrent_weight ** seq_len


# weight=0.9, 100 ステップ:
#   0.9 ** 100 ≈ 2.7e-5
# 1 ステップ目への勾配は事実上ゼロ。
```

LSTM は **セル状態** をネットワークの長距離方向に通し、原則として **加算的に** 更新する構造を入れることでこれを緩和します（忘却ゲートは乗算的だが、それでも勾配は「ハイウェイ」を流れる）。GRU はパラメータ少なめで同じ効果。100+ ステップでも安定して学習できます。

### 3.4 それでも足りなかった 3 点

LSTM/GRU でもなお残った問題が、Attention 登場の動機です。

1. **逐次計算のボトルネック。** 長さ 1000 を学習するには 1000 ステップの直列前向き／逆向きが必要。**時間軸で並列化できない**。
2. **encoder-decoder の固定長コンテキスト。** Decoder は Encoder の最終隠れ状態 1 本だけを見る。長い入力は **情報が圧縮されすぎ** て細部を失う。Lesson 09 でここを直接扱う。
3. **遠距離依存の精度天井。** LSTM は素の RNN を超えるが、それでも 200+ ステップを超える依存は安定して伝わらない。

これら 3 つを一気に解決したのが **Attention** であり、それを骨格にしたのが **Transformer**。Lesson 10 が転回点になります。

---

## 4. Use It — 既存ライブラリで動かす

`nn.LSTM`, `nn.GRU`, `nn.Conv1d` はそのまま本番品質。学習ループは標準形で問題ありません。

Hugging Face の事前学習済みエンコーダを **入力層** として差し込むパターンもよく使います。

```python
from transformers import AutoModel

encoder = AutoModel.from_pretrained("bert-base-uncased")
for param in encoder.parameters():
    param.requires_grad = False  # フリーズ


class BertCNN(nn.Module):
    def __init__(self, n_classes, filter_widths=(2, 3, 4), n_filters=64):
        super().__init__()
        self.encoder = encoder
        self.convs = nn.ModuleList([
            nn.Conv1d(768, n_filters, kernel_size=k) for k in filter_widths
        ])
        self.fc = nn.Linear(n_filters * len(filter_widths), n_classes)

    def forward(self, input_ids, attention_mask):
        with torch.no_grad():
            out = self.encoder(input_ids=input_ids,
                               attention_mask=attention_mask).last_hidden_state
        x = out.transpose(1, 2)
        pooled = [
            F.max_pool1d(F.relu(conv(x)), kernel_size=conv(x).size(2)).squeeze(2)
            for conv in self.convs
        ]
        return self.fc(torch.cat(pooled, dim=1))
```

### 4.1 CNN / RNN が今も最適な場面

- **エッジ / オンデバイス推論。** TextCNN + GloVe は Transformer の **1/10〜1/100** のサイズ。スマホ展開ならここ一択。
- **ストリーミング / オンライン分類。** RNN は 1 トークンずつ処理可能。Transformer は系列全体が必要。リアルタイム流入テキストでは RNN が今も勝つ。
- **小モデルのベースライン。** CPU で 5 分で訓練。新タスクの fast iteration に最適。
- **限られたラベルでの系列ラベリング。** BiLSTM-CRF（Lesson 06）は 1k–10k ラベル規模で今でも実用解。

これら以外は Transformer に渡しましょう。

---

## 5. Ship It — 残しておくプロンプト

`outputs/prompt-text-encoder-picker.md`:

```markdown
---
name: text-encoder-picker
description: 制約条件からテキストエンコーダのアーキテクチャを選定する。
phase: 5
lesson: 08
---

制約条件（タスク、データ量、レイテンシ予算、デプロイ先、計算予算）を受け取り、以下を出力する:

1. アーキテクチャ: TextCNN / BiLSTM / BiLSTM-CRF / Transformer fine-tune / フリーズ Transformer + 小ヘッド のいずれか。
2. 埋め込みの初期化: ランダム / GloVe / fastText フリーズ / 文脈化 Transformer 埋め込み。
3. 学習レシピを 5 行: optimizer, learning rate, batch size, epochs, 正則化。
4. 監視指標を 1 つ。RNN/CNN なら「長距離依存を取りこぼしていないか」（長さ別の精度を見る）。
   Transformer なら fine-tune 崩壊（LR を上げすぎ）を train loss で確認。

ラベル 500 件未満で Transformer fine-tune を提案するのは、TextCNN/BiLSTM ベースラインが頭打ちになったと示せない限り拒否する。
エッジデプロイは「アーキテクチャ > 全てに優先」と明示する。
```

---

## 6. 練習問題

1. **Easy:** 3 クラスのおもちゃデータで TextCNN を学習。フィルタ幅 (2,3,4) の組合せが単一幅 (3) を平均 F1 で上回ることを確認。
2. **Medium:** LSTM 分類器に対し、max-pool / mean-pool / last-state-pool の 3 種を比較。どれが勝つか、その仮説を文書化。
3. **Hard:** Lesson 06 と本レッスンを合体させ、BiLSTM-CRF NER タガーを作る。CoNLL-2003 で学習し、Lesson 06 の CRF 単体と BERT fine-tune の 3 者を比較。学習時間・メモリ・F1 を報告。

---

## 7. 用語集

| 用語 | よく語られる説明 | 実際の意味 |
|------|-----------------|-----------|
| TextCNN | テキスト向け CNN | 単語埋め込み列に 1D 畳み込み + global max-pool。Kim (2014)。 |
| RNN | 再帰ネット | 隠れ状態を毎時刻更新: $h_t = f(W x_t + U h_{t-1})$。 |
| LSTM | ゲート付き RNN | 入力 / 忘却 / 出力ゲート + セル状態。長距離安定。 |
| GRU | 簡易 LSTM | ゲートが 2 つ。パラメータ少なめで似た精度。 |
| Bidirectional | 双方向 | 順方向 + 逆方向の連結。各トークンに両側文脈。 |
| 勾配消失 | 訓練信号が死ぬ | 再帰重みを T 回掛けると指数的に減衰する現象。 |

---

## 8. さらに学ぶ

- **Kim, Y. (2014).** *Convolutional Neural Networks for Sentence Classification* — TextCNN の原著。8 ページ、読みやすい。
- **Hochreiter & Schmidhuber (1997).** *Long Short-Term Memory* — LSTM の原著。意外と平易。
- **Olah, C. (2015).** *Understanding LSTM Networks* — LSTM 図解の決定版。
