---
title: "GloVe・FastText・サブワード埋め込み"
subtitle: "Word2Vec は単語ごとに 1 埋め込み。GloVe は共起行列を因子分解。FastText はピースを埋め込む。BPE が Transformer への橋"
author: "AI Engineering from Scratch — Phase 5 / Lesson 04"
lang: ja
---

# はじめに — Word2Vec が残した 3 つの問い

Word2Vec は 3 つの問いを残しました：

1. **共起行列を直接因子分解する**（LSA・HAL）方法と、オンライン skip-gram 更新のどちらが本質的に優れているか？ → **GloVe** が答え：慎重に選んだ損失での行列分解は Word2Vec と並ぶか上回り、訓練コストも低い
2. **見たことのない単語**をどう扱うか？ `Zoomer-approved`・`dogecoin`・先週造語された固有名詞・希少語の屈折形全部 → **FastText** が解決：文字 n-gram の埋め込み和、**未見語も妥当なベクトル**
3. **Transformer 時代**になり、語彙は数百万を超え、言語は本来開いている → **BPE** とその親類が解決：頻出サブワード単位の学習語彙ですべてをカバー

**現代 LLM の全 tokenizer がサブワード tokenizer**。本レッスンで 3 つを歩き、いつどれを使うかを示します。

ゴールは次の4つです。

- **GloVe** が共起行列をどう因子分解し、なぜ Word2Vec に並ぶか
- **FastText** が文字 n-gram で OOV を扱う仕組み
- **BPE**（Byte-Pair Encoding）のマージ過程を実装、Transformer tokenizer の標準を理解
- 3 つから状況別に選べる

---

# 1. BPE のマージプロセス — 視覚化

```{=latex}
\begin{center}
\begin{tikzpicture}[scale=0.7, font=\scriptsize,
  tokbox/.style={draw, rounded corners=1pt, fill=blue!15, minimum height=6mm, minimum width=8mm, font=\tiny},
  merged/.style={draw, rounded corners=1pt, fill=green!25, minimum height=6mm, font=\tiny\bfseries}
]
  % ===== Iteration 0: 個別文字 =====
  \node[font=\bfseries] at (-7, 7) {Iter 0};
  \node[font=\tiny, gray] at (-7, 6.5) {初期：個別文字};

  \node[tokbox] at (-3, 7) {l};
  \node[tokbox] at (-2, 7) {o};
  \node[tokbox] at (-1, 7) {w};
  \node[tokbox] at (0, 7) {e};
  \node[tokbox] at (1, 7) {s};
  \node[tokbox] at (2, 7) {t};
  \node[tokbox] at (3, 7) {</w>};

  \node[font=\tiny, gray, anchor=west] at (4.5, 7) {"lowest" = 7 トークン};

  % 矢印
  \draw[->, thick] (0, 6.6) -- (0, 5.8);
  \node[font=\tiny, anchor=west] at (0.2, 6.2) {最頻ペア $(e, s)$ をマージ};

  % ===== Iteration 1 =====
  \node[font=\bfseries] at (-7, 5.3) {Iter 1};
  \node[font=\tiny, gray] at (-7, 4.8) {$(e, s) \to es$};

  \node[tokbox] at (-3, 5.3) {l};
  \node[tokbox] at (-2, 5.3) {o};
  \node[tokbox] at (-1, 5.3) {w};
  \node[merged] at (0, 5.3) {es};
  \node[tokbox] at (1, 5.3) {t};
  \node[tokbox] at (2, 5.3) {</w>};

  \node[font=\tiny, gray, anchor=west] at (4.5, 5.3) {6 トークン};

  \draw[->, thick] (0, 4.9) -- (0, 4.1);
  \node[font=\tiny, anchor=west] at (0.2, 4.5) {次に最頻ペア $(es, t)$};

  % ===== Iteration 2 =====
  \node[font=\bfseries] at (-7, 3.6) {Iter 2};
  \node[font=\tiny, gray] at (-7, 3.1) {$(es, t) \to est$};

  \node[tokbox] at (-3, 3.6) {l};
  \node[tokbox] at (-2, 3.6) {o};
  \node[tokbox] at (-1, 3.6) {w};
  \node[merged] at (0, 3.6) {est};
  \node[tokbox] at (1, 3.6) {</w>};

  \node[font=\tiny, gray, anchor=west] at (4.5, 3.6) {5 トークン};

  \draw[->, thick] (0, 3.2) -- (0, 2.4);
  \node[font=\tiny, anchor=west] at (0.2, 2.8) {$(l, o)$ も頻出、$(est, </w>)$ も};

  % ===== Iteration N =====
  \node[font=\bfseries] at (-7, 1.9) {Iter N};
  \node[font=\tiny, gray] at (-7, 1.4) {サブワード語彙};

  \node[merged] at (-2, 1.9) {low};
  \node[merged] at (0, 1.9) {est</w>};

  \node[font=\tiny, gray, anchor=west] at (4.5, 1.9) {2 トークン};

  % キャプション
  \node[font=\tiny, gray, align=center] at (0, 0.5)
    {頻出ペアを反復マージ \quad 頻出サブワード（low, est, ing, tion）が単一トークンに\\
     稀な単語は既知の小ピースに分解 \quad \textbf{OOV ゼロ}（あらゆる文字列が何かにトークン化）};

  % 数式
  \node[font=\small, align=center, fill=yellow!20, draw=gray!50, rounded corners=2pt, inner sep=4pt]
    at (0, -0.8)
    {語彙サイズ = $k + 256$ トークン（$k$ マージ + 初期 256 バイト）};
\end{tikzpicture}
\end{center}
```

**読み方**（5 段階の進化）：

- **Iter 0**：個別文字、`"lowest"` = 7 トークン
- **Iter 1**：最頻ペア `(e, s)` をマージ → `es` という新トークン誕生、6 トークンに
- **Iter 2**：`(es, t)` → `est`、5 トークンに
- **Iter N**：`low` と `est</w>` がそれぞれ単一トークン、`"lowest"` = **2 トークン**

**結果**：頻出サブワード（`low`・`est`・`ing`・`tion`・`the`）が単一トークン、希少語は既知ピースに分解、**OOV ゼロ**。GPT/BERT/T5 は **30,000〜100,000 マージ**を学習。

---

# 2. GloVe — 共起行列の因子分解

語-語**共起行列** $X$ を構築（$X[i][j]$ = 単語 $j$ が単語 $i$ の文脈に出現する頻度）。次を満たすベクトルを訓練：

$$
v_i \cdot v_j + b_i + b_j \approx \log X[i][j]
$$

**頻出ペアが損失を支配しないように重み付け**：

$$
f(x) = \begin{cases} (x / x_{\max})^\alpha & x < x_{\max} \\ 1 & \text{otherwise} \end{cases}
$$

これだけ。**Word2Vec と並ぶか上回る、訓練コストは低い**。

---

# 3. FastText — サブワード認識埋め込み

**単語 = 文字 n-gram の和 + 単語自体**：

```
where → {<wh, whe, her, ere, re>, <whe, wher, here, ere>, <wher, where, here>, <where>}
```

単語ベクトル = **n-gram ベクトルの和**。skip-gram 訓練で Word2Vec の単一ベクトルをこれに置換。

**利点**：未見語 `whereupon` も既知 n-gram から合成。`<wh`・`her`・`ere`・`<where` を `where` と共有 → 2 つが空間で近い位置に着地。

---

# 4. BPE — 学習サブワード語彙

```
1. 個別バイト（または文字）の語彙から開始
2. コーパスで隣接ペアを全カウント
3. 最頻ペアを新トークンにマージ
4. k 回繰り返し
→ k + 256 トークンの語彙、頻出サブワードが単一トークンに
```

---

# Build It — 実装

## GloVe：共起行列を因子分解

```python
import numpy as np
from collections import Counter

def build_cooccurrence(docs, window=5):
    pair_counts = Counter()
    vocab = {}
    for doc in docs:
        for token in doc:
            if token not in vocab:
                vocab[token] = len(vocab)
    for doc in docs:
        indexed = [vocab[t] for t in doc]
        for i, center in enumerate(indexed):
            for j in range(max(0, i - window), min(len(indexed), i + window + 1)):
                if i != j:
                    distance = abs(i - j)
                    pair_counts[(center, indexed[j])] += 1.0 / distance   # 距離で重み付け
    return vocab, pair_counts

def glove_train(vocab, pair_counts, dim=16, epochs=100, lr=0.05,
                x_max=100, alpha=0.75, seed=0):
    n = len(vocab)
    rng = np.random.default_rng(seed)
    W       = rng.normal(0, 0.1, size=(n, dim))
    W_tilde = rng.normal(0, 0.1, size=(n, dim))
    b       = np.zeros(n)
    b_tilde = np.zeros(n)

    for epoch in range(epochs):
        for (i, j), x_ij in pair_counts.items():
            weight = (x_ij / x_max) ** alpha if x_ij < x_max else 1.0
            diff = W[i] @ W_tilde[j] + b[i] + b_tilde[j] - np.log(x_ij)
            coef = weight * diff

            W[i]       -= lr * coef * W_tilde[j]
            W_tilde[j] -= lr * coef * W[i]
            b[i]       -= lr * coef
            b_tilde[j] -= lr * coef

    return W + W_tilde                                                    # 中心 + 文脈の和
```

**2 つの重要な部品**：

- **重み関数 $f(x) = (x/x_{\max})^\alpha$**：`(the, and)` のような極端な頻出ペアの損失支配を防ぐ
- **最終埋め込み = `W + W_tilde`**：両テーブルの和が単独より良い（公表トリック）

## FastText：サブワード認識埋め込み

```python
def char_ngrams(word, n_min=3, n_max=6):
    wrapped = f"<{word}>"
    grams = {wrapped}
    for n in range(n_min, n_max + 1):
        for i in range(len(wrapped) - n + 1):
            grams.add(wrapped[i:i + n])
    return grams

>>> char_ngrams("where")
{'<where>', '<wh', 'whe', 'her', 'ere', 're>',
 '<whe', 'wher', 'here', 'ere>', '<wher', 'where', 'here>'}

def fasttext_vector(word, ngram_table):
    grams = char_ngrams(word)
    vecs = [ngram_table[g] for g in grams if g in ngram_table]
    if not vecs: return None
    return np.sum(vecs, axis=0)
```

**未見語でも、既知 n-gram があればベクトル生成可能**。

## BPE：学習サブワード語彙

```python
def learn_bpe(corpus, k_merges):
    vocab = Counter()
    for word, freq in corpus.items():
        tokens = tuple(word) + ("</w>",)
        vocab[tokens] = freq

    merges = []
    for _ in range(k_merges):
        pair_freq = Counter()
        for tokens, freq in vocab.items():
            for a, b in zip(tokens, tokens[1:]):
                pair_freq[(a, b)] += freq
        if not pair_freq: break
        best = pair_freq.most_common(1)[0][0]
        merges.append(best)

        # 新しいマージペアを語彙の全エントリに適用
        new_vocab = Counter()
        for tokens, freq in vocab.items():
            new_tokens = []
            i = 0
            while i < len(tokens):
                if i + 1 < len(tokens) and (tokens[i], tokens[i+1]) == best:
                    new_tokens.append(tokens[i] + tokens[i+1])
                    i += 2
                else:
                    new_tokens.append(tokens[i])
                    i += 1
            new_vocab[tuple(new_tokens)] = freq
        vocab = new_vocab
    return merges

def apply_bpe(word, merges):
    tokens = list(word) + ["</w>"]
    for a, b in merges:
        new_tokens = []
        i = 0
        while i < len(tokens):
            if i + 1 < len(tokens) and tokens[i] == a and tokens[i+1] == b:
                new_tokens.append(a + b)
                i += 2
            else:
                new_tokens.append(tokens[i])
                i += 1
        tokens = new_tokens
    return tokens

>>> corpus = Counter({"low": 5, "lower": 2, "newest": 6, "widest": 3})
>>> merges = learn_bpe(corpus, k_merges=10)
>>> apply_bpe("lowest", merges)
['low', 'est</w>']
```

**実 GPT/BERT/T5 tokenizer は 3〜10 万マージを学習**。**任意のテキストが有界長の既知 ID 列にトークン化、OOV ゼロ**。

---

# Use It — 事前学習を読む

## FastText

```python
import fasttext.util
fasttext.util.download_model("en", if_exists="ignore")
ft = fasttext.load_model("cc.en.300.bin")
print(ft.get_word_vector("whereupon").shape)                              # (300,)
print(ft.get_word_vector("zoomerapproved").shape)                         # (300,) でも動く
```

## Transformer 時代の BPE 系トークナイザ

```python
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("gpt2")
print(tok.tokenize("unbelievably tokenized"))
# ['un', 'bel', 'iev', 'ably', 'Ġtoken', 'ized']
```

**`Ġ` プレフィックスが単語境界**（GPT-2 規約）。**全現代トークナイザは BPE 系・WordPiece（BERT）・SentencePiece（T5・LLaMA）**。

## 状況別の選択

| 状況 | 選択 |
|---|---|
| 事前学習汎用単語ベクトル、OOV 不要 | **GloVe 300d** |
| 事前学習汎用単語ベクトル、誤字/造語/形態的に豊かな言語 | **FastText** |
| Transformer に入る任意のもの（訓練・推論） | **モデル同梱の tokenizer**、絶対に差し替えない |
| 自分の言語モデルをゼロから訓練 | コーパスで **BPE/SentencePiece** を訓練 |
| 線形モデルでの本番テキスト分類 | 依然 **TF-IDF**（Lesson 02） |

---

# AIとのつながり

| 概念 | どこで使われるか |
|---|---|
| GloVe | NLP プロトタイプ、軽量埋め込み |
| FastText | 多言語 NLP、形態的に豊かな言語 |
| BPE | GPT-2/3/4、Llama、Mistral——主要 LLM |
| WordPiece | BERT、RoBERTa |
| SentencePiece | T5、LLaMA——言語非依存トークナイゼーション |
| バイトレベル BPE | GPT-2 以降、すべて表現可能 |
| トークナイザ-モデルの一致 | 本番 LLM 配備の最重要規約 |

---

# 演習

1. **(易)** `char_ngrams("playing")` と `char_ngrams("played")` を実行。2 つの n-gram 集合の **Jaccard 重複**を計算。`pla`・`lay`・`play` などの大きな共有 → FastText が形態変種を横断する理由。
2. **(中)** `learn_bpe` を**語彙成長を追跡**するよう拡張。`tokens-per-corpus-character` をマージ数の関数としてプロット。最初急速圧縮、~2-3 文字/トークンで漸近的。
3. **(難)** Shakespeare 全集で **1k マージ BPE** を訓練。一般語と稀な固有名詞のトークン化を比較。前後の平均トークン/単語を測定。**驚いた発見**を書け。

---

# 用語集

| 用語 | よく言われる説明 | 本当の意味 |
|---|---|---|
| 共起行列 | 「語-語頻度表」 | $X[i][j]$ = 単語 $j$ が単語 $i$ の窓に出現する頻度 |
| サブワード | 「単語の一部」 | 文字 n-gram（FastText）または学習トークン（BPE/WordPiece/SentencePiece） |
| BPE | 「Byte-pair encoding」 | 最頻隣接ペアを目標語彙サイズまで反復マージ |
| OOV | 「Out of vocabulary」 | モデル未見の単語。Word2Vec/GloVe 失敗、FastText/BPE は扱える |
| バイトレベル BPE | 「生バイトの BPE」 | GPT-2 方式。256 バイトから開始、OOV ゼロ |

---

# さらに学ぶ

- Pennington, Socher, Manning (2014): [GloVe: Global Vectors for Word Representation](https://nlp.stanford.edu/pubs/glove.pdf) — GloVe 論文、7 ページ、損失の最良の導出
- Bojanowski et al. (2017): [Enriching Word Vectors with Subword Information](https://arxiv.org/abs/1607.04606) — FastText
- Sennrich, Haddow, Birch (2016): [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909) — BPE を現代 NLP に導入
- [Hugging Face tokenizer summary](https://huggingface.co/docs/transformers/tokenizer_summary) — BPE・WordPiece・SentencePiece が実際にどう違うか
