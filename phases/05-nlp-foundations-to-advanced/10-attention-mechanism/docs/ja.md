---
title: "Attention メカニズム — ブレイクスルー"
subtitle: "Phase 5 · Lesson 10 — デコーダがソース全体を見られるようになる"
author: "AI Engineering from Scratch"
lang: ja
---

# Attention メカニズム — ブレイクスルー

> デコーダは、圧縮された要約を目を細めて読むのをやめ、**ソース全体を直接見られる** ようになる。これ以降の進化は本質的に「Attention + エンジニアリング」。

**タイプ:** Build（自前で組む）
**言語:** Python
**前提:** Phase 5 · 09（Sequence-to-Sequence）
**所要:** 約 45 分

---

## 1. 何を解く問題か

Lesson 09 は「計測された失敗」で終わりました。GRU エンコーダ-デコーダをコピータスクで学習させると、

- 長さ 5: 89% の精度
- 長さ 80: ほぼランダムに近い精度

になります。**これは学習バグではなく構造的限界**。エンコーダが汲み取った情報のすべてが固定長隠れ状態 1 つに収まらねばならず、デコーダはそれ 1 つしか見られない。

Bahdanau, Cho, Bengio (2014) は「3 行の修正」を提案しました。

> **エンコーダの最終状態だけを渡すのをやめ、全ての隠れ状態を取っておく。**
> デコーダの各ステップで、それらの **加重平均** をその場で計算し、コンテキストにする。重みは「今このデコーダステップで、エンコーダの位置 $i$ をどれだけ見たいか」を表す。

これだけです。

- Transformer はこのアイディアを拡張。
- **Self-attention** は、同じ系列を Q と K/V の双方に使うバージョン。
- **Multi-head attention** はそれを並列に走らせるバージョン。

2014 年の Bahdanau Attention の時点で **ボトルネックはすでに崩れていて**、その後の Transformer への移行は「概念」ではなく「工学」の問題でした。

---

## 2. 中心となる概念

### 2.1 Bahdanau Attention の手続き

各デコーダステップ $t$ で:

1. **クエリ** $\vect{s}_{t-1}$ … 直前のデコーダ隠れ状態。
2. **スコア** $e_{t,i}$ … 全てのエンコーダ隠れ状態 $\vect{h}_1, \dots, \vect{h}_T$ それぞれと比べる。位置ごとに 1 スカラ。
3. **重み** $\alpha_{t,i} = \mathrm{softmax}(e_{t,\cdot})_i$ … スコアを正規化し、$\sum_i \alpha_{t,i} = 1$。
4. **コンテキスト** $\vect{c}_t = \sum_i \alpha_{t,i} \vect{h}_i$ … エンコーダ隠れ状態の加重平均。
5. デコーダは $\vect{c}_t$ と直前出力トークンを入力に取り、次のトークンを生成。

「`Je` を `I` に訳すとき、`Je` 上のエンコーダ状態の重みが高い」「`not` を出すとき `pas` の重みが高い」 — **コンテキストはステップごとに毎回作り直される**。

### 2.2 図解：Attention の重み付き加重和

下図は、デコーダステップ $t$ で「`am` を出そうとしている」瞬間のアラインメント。エンコーダ 3 状態のうち、`suis`（h2）に強い重みが集まり、コンテキスト $\vect{c}_t$ がそこに引き寄せられている様子です。

```{=latex}
\begin{center}
\begin{tikzpicture}[
  enc/.style={draw, rounded corners=2pt, minimum width=1.0cm, minimum height=0.6cm,
              font=\tiny, fill=blue!15},
  dec/.style={draw, rounded corners=2pt, minimum width=1.0cm, minimum height=0.6cm,
              font=\tiny, fill=orange!25},
  ctx/.style={draw, circle, minimum size=0.9cm, font=\tiny\bfseries, fill=red!25},
  lab/.style={font=\tiny},
  arrlow/.style={->, >=Stealth, thick, gray!50},
  arrmid/.style={->, >=Stealth, thick, gray!70},
  arrhigh/.style={->, >=Stealth, very thick, red!70!black}
]
  \node[lab] (s1) at (0.0, 2.4) {je};
  \node[lab] (s2) at (1.5, 2.4) {suis};
  \node[lab] (s3) at (3.0, 2.4) {là};

  \node[enc] (h1) at (0.0, 1.7) {h1};
  \node[enc] (h2) at (1.5, 1.7) {h2};
  \node[enc] (h3) at (3.0, 1.7) {h3};

  \node[ctx] (c) at (1.5, 0.2) {$c_t$};

  \draw[arrlow]  (h1) -- (c) node[midway, left=2pt, font=\tiny] {$\alpha_{t,1}=0.10$};
  \draw[arrhigh] (h2) -- (c) node[midway, right=2pt, font=\tiny, red!70!black]
                                   {$\alpha_{t,2}=0.80$};
  \draw[arrmid]  (h3) -- (c) node[midway, right=2pt, font=\tiny] {$\alpha_{t,3}=0.10$};

  \node[dec] (s) at (6.0, 1.7) {$s_{t-1}$};
  \node[dec] (d) at (6.0, 0.2) {$s_t$};
  \node[lab] (out) at (6.0, -0.7) {am};

  \draw[arrhigh] (s.west) to[bend left=15] (h1.north east);
  \draw[arrhigh] (s.west) to[bend left=15] (h2.north east);
  \draw[arrhigh] (s.west) to[bend left=15] (h3.north east);
  \node[font=\tiny, anchor=south] at (4.6, 2.0) {クエリで全 h を採点};

  \draw[->, >=Stealth, thick, red!70!black] (c.east) -- (d.west);
  \draw[->, >=Stealth, thick] (s.south) -- (d.north);
  \draw[->, >=Stealth, thick] (d.south) -- (out.north);
\end{tikzpicture}
\end{center}
```

`s_{t-1}` がクエリ。3 つのエンコーダ状態を採点 → softmax → 重み $\alpha$ → 加重平均で $\vect{c}_t$。これがデコーダに合流して次のトークン `am` を生む、という流れ。

---

## 3. Shapes — 全員ハマる関門

Attention の実装で **最初に必ず詰まる** のがテンソル形状です。ゆっくり読みましょう。

| もの | Shape | メモ |
|------|-------|------|
| エンコーダ隠れ状態 $\vect{H}$ | $(T_{\text{enc}}, d_h)$ | BiLSTM なら $d_h = 2 \cdot d_{\text{hidden}}$ |
| デコーダ隠れ状態 $\vect{s}_{t-1}$ | $(d_s,)$ | 1 本のベクトル |
| Attention スコア $e_{t,i}$ | スカラ | エンコーダ位置ごとに 1 個 |
| Attention 重み $\alpha_{t,i}$ | スカラ | softmax 後、$\sum_i \alpha_{t,i} = 1$ |
| コンテキスト $\vect{c}_t$ | $(d_h,)$ | エンコーダ状態と同じ shape |

### 3.1 Bahdanau（加法的）スコア

$$
e_{t,i} = \vect{v}_\alpha^\top \tanh(\vect{W}_a \vect{s}_{t-1} + \vect{U}_a \vect{h}_i)
$$

- $\vect{s}_{t-1} \in \mathbb{R}^{d_s}$、$\vect{h}_i \in \mathbb{R}^{d_h}$。
- $\vect{W}_a$ は $(d_{\text{attn}} \times d_s)$、$\vect{U}_a$ は $(d_{\text{attn}} \times d_h)$。
- 和は $\tanh$ の中で $(d_{\text{attn}},)$ になる。
- $\vect{v}_\alpha \in \mathbb{R}^{d_{\text{attn}}}$ との内積で **スカラ** に潰れる。$\vect{v}_\alpha$ の役割は「Attention 次元ベクトルをスカラに投影する」 — 魔法ではない。

### 3.2 Luong（乗法的）スコア

- **dot**: $e_{t,i} = \vect{s}_t^\top \vect{h}_i$。$d_s = d_h$ という強い制約付き。BiLSTM なら使えない。
- **general**: $e_{t,i} = \vect{s}_t^\top \vect{W} \vect{h}_i$ ($\vect{W}$ は $(d_s, d_h)$)。次元揃え不要。
- **concat**: 実質的に Bahdanau 形。上 2 つが安いのでほぼ使われない。

### 3.3 名前を呼んでおきたい罠

- **Bahdanau** は $\vect{s}_{t-1}$（**現在の単語を生成する前** の状態）を使う。
- **Luong** は $\vect{s}_t$（**生成した後** の状態）を使う。

これを混ぜると、微妙に間違った勾配が流れ、デバッグが極めて難しくなります。**論文を 1 本決めて、その流儀で通す。**

---

## 4. Build It — NumPy で組む

### 4.1 Bahdanau（加法的）

```python
import numpy as np


def softmax(x):
    x = x - np.max(x)
    e = np.exp(x)
    return e / e.sum()


def additive_attention(decoder_state, encoder_states, W_a, U_a, v_a):
    projected_dec = W_a @ decoder_state
    projected_enc = encoder_states @ U_a.T
    combined = np.tanh(projected_enc + projected_dec)
    scores = combined @ v_a
    weights = softmax(scores)
    context = weights @ encoder_states
    return context, weights
```

形状チェック（上の表と必ず突き合わせる）:

- `encoder_states`: $(T_{\text{enc}}, d_h)$
- `projected_enc`: $(T_{\text{enc}}, d_{\text{attn}})$
- `projected_dec`: $(d_{\text{attn}},)$、ブロードキャスト
- `combined`: $(T_{\text{enc}}, d_{\text{attn}})$
- `scores`: $(T_{\text{enc}},)$
- `weights`: $(T_{\text{enc}},)$
- `context`: $(d_h,)$

### 4.2 Luong dot と general

```python
def dot_attention(decoder_state, encoder_states):
    scores = encoder_states @ decoder_state
    weights = softmax(scores)
    return weights @ encoder_states, weights


def general_attention(decoder_state, encoder_states, W):
    projected = W.T @ decoder_state
    scores = encoder_states @ projected
    weights = softmax(scores)
    return weights @ encoder_states, weights
```

各 3 行。Luong 論文がそのまま「型」として残ったのは、**精度がほぼ同じで、コードが圧倒的に短い** からです。

### 4.3 小さな数値例

```python
H = np.array([
    [1.0, 0.0, 0.2],
    [0.5, 0.5, 0.1],
    [0.1, 0.9, 0.3],
])

s_close_to_cat = np.array([0.9, 0.1, 0.2])
ctx, w = dot_attention(s_close_to_cat, H)
print("weights:", w.round(3))
```

```
weights: [0.464 0.305 0.231]
```

第 1 行（"cat" 寄り）に重みが集まる。クエリを 3 行目寄りに動かすと重みも 3 行目に移る。これが「**Attention とは明示的なアラインメント** である」という直観の正体です。

### 4.4 Transformer への橋渡し（Q/K/V）

ここで言葉を **Q/K/V** に翻訳します。

| 名前 | 古典 Attention での正体 |
|------|------------------------|
| **Query** $\vect{q}$ | デコーダ隠れ状態 $\vect{s}_{t-1}$ |
| **Key** $\vect{k}$ | エンコーダ隠れ状態（スコアに使う側） |
| **Value** $\vect{v}$ | エンコーダ隠れ状態（重みで平均する側） |

古典 Attention では **K と V は同じもの**。Self-attention はこれを分離し、Q/K/V を別々の学習可能な投影で作ります。Multi-head attention はこれを並列に複数本走らせます。Transformer はこのステージを多段に積んで、RNN を完全に捨てます。

**数学的にはほぼ同じ**。Bahdanau から **scaled dot-product attention** への跳躍は、ほとんど表記法の問題です。

---

## 5. Use It — 既存ライブラリで動かす

PyTorch / TensorFlow には Attention 層が直接入っています。

```python
import torch
import torch.nn as nn

mha = nn.MultiheadAttention(embed_dim=128, num_heads=8, batch_first=True)
query = torch.randn(2, 5, 128)
key   = torch.randn(2, 10, 128)
value = torch.randn(2, 10, 128)

output, weights = mha(query, key, value)
print(output.shape, weights.shape)
```

```
torch.Size([2, 5, 128]) torch.Size([2, 5, 10])
```

これがそのまま **Transformer の Attention 層**。クエリ 5 位置、key/value 10 位置、各 128 次元、8 ヘッド。`output` は文脈で拡張されたクエリ、`weights` は可視化可能な $5 \times 10$ アラインメント行列。

### 5.1 古典 Attention の知識が今も効く場面

- **教育目的。** 単一ヘッド・単一層・RNN ベースの素朴版が、全概念を「見える化」してくれる。
- **オンデバイス系列処理。** Transformer が乗らない端末。
- **2014〜2017 年の論文を読むとき。** Bahdanau の流儀を知らないと読み違える。
- **アラインメント解析。** Attention 重みは Transformer でも解釈ツールとして使う。読むには「何の重みか」を分かっている必要がある。

### 5.2 「Attention = 説明可能性」の罠

Attention 重みは「位置上で和が 1」「プロットできる」「高い＝そこを見た」と見え、**いかにも解釈できそうに見えます**。査読者にも好まれます。

しかし **Jain & Wallace (2019)** は、

> いくつかのタスクで、Attention 分布を任意の別分布に置き換えてもモデル予測が変わらない

ことを示しました。**「Attention 重みが推論の根拠だ」と主張するなら、必ず ablation か counterfactual を通すこと**。

---

## 6. Ship It — 残しておくプロンプト

`outputs/prompt-attention-shapes.md`:

```markdown
---
name: attention-shapes
description: Attention 実装の形状バグをデバッグする。
phase: 5
lesson: 10
---

壊れた Attention 実装を受け取り、形状ミスマッチを特定し、以下を出力する:

1. どの行列の形状が間違っているか。テンソル名を指定。
2. 正しい形状（d_s, d_h, d_attn, T_enc, T_dec, batch_size から導出）。
3. 一行修正案（transpose / reshape / project のいずれか）。
4. 回帰テスト案。典型は
   `assert output.shape == (batch, T_dec, d_h)`、
   `assert weights.shape == (batch, T_dec, T_enc)`、
   `assert weights.sum(dim=-1).allclose(1.0)`。

サイレントブロードキャストに依存する修正は拒否する
（後から精度劣化として現れる最悪のバグ）。

Bahdanau なら入力は s_{t-1}（生成前）、Luong なら s_t（生成後）と必ず明示。
dot-product なら、クエリとキーの次元不一致が最頻出バグであることを警告する。
```

---

## 7. 練習問題

1. **Easy:** softmax の前にマスクを入れて、エンコーダ側のパディングトークンに重み 0 を割り当てる実装をする。可変長バッチで検証。
2. **Medium:** Luong general 形に multi-head を追加。$d_h$ を `n_heads` グループに分割し、ヘッドごとに Attention を回して concat。シングルヘッドの場合に元の実装と一致することを確認。
3. **Hard:** Bahdanau Attention 付きの GRU エンコーダ-デコーダを Lesson 09 のコピータスクで学習。Attention なしのベースラインと、長さに対する精度曲線を比較。長くなるほど Attention の効きが広がる現象を再現せよ。

---

## 8. 用語集

| 用語 | よく語られる説明 | 実際の意味 |
|------|-----------------|-----------|
| Attention | あちこちを見る | Value 系列の加重平均。重みは Query と Key の類似度から計算。 |
| Query, Key, Value | QKV | 3 つの投影。Q が問い、K が照合先、V が返す中身。 |
| 加法的 Attention | Bahdanau | $v^\top \tanh(W q + U k)$。フィードフォワード型スコア。 |
| 乗法的 Attention | Luong dot / general | $q^\top k$ または $q^\top W k$。安い・同精度。 |
| アラインメント行列 | きれいな図 | $(T_{\text{dec}}, T_{\text{enc}})$ 形の重み行列。モデルが何を見たかが読める。 |

---

## 9. さらに学ぶ

- **Bahdanau, Cho, Bengio (2014).** *Neural Machine Translation by Jointly Learning to Align and Translate* — 原論文。
- **Luong, Pham, Manning (2015).** *Effective Approaches to Attention-based NMT* — 3 つのスコア関数の比較。
- **Jain & Wallace (2019).** *Attention is not Explanation* — 解釈可能性の警告。
- **Dive into Deep Learning — Bahdanau Attention** — PyTorch 実装ウォークスルー。
