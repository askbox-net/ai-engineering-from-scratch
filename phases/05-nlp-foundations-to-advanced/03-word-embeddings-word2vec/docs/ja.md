---
title: "Word Embeddings — Word2Vec をゼロから"
subtitle: "「単語はその近傍が定義する」。この発想で浅いネットを訓練すると、幾何学が現れる"
author: "AI Engineering from Scratch — Phase 5 / Lesson 03"
lang: ja
---

# はじめに — 「dog」と「puppy」を近づける

TF-IDF は `dog` と `puppy` が**異なる単語**だと知っています。**ほぼ同じ意味**であることは知らない。`dog` で訓練した分類器は `puppy` のレビューに汎化できません。同義語リストで誤魔化せますが、希少語・ドメイン専門用語・予期しなかった言語で破綻します。

欲しいのは、**`dog` と `puppy` が空間で近くに着地する表現**。`king - man + woman` が `queen` の近くに着地する空間。`dog` で訓練したモデルが `puppy` に**無料で信号を転移する**空間。

**Word2Vec がそれを与えました**。2 層ニューラルネット、1 兆トークン訓練、2013 年発表。アーキテクチャは恥ずかしいほど単純。**結果は NLP を 10 年再構築**しました。

ゴールは次の4つです。

- **分布仮説**（Firth, 1957）と Word2Vec の 2 つの flavor（**Skip-gram と CBOW**）の区別
- **Negative Sampling** で softmax over 100k 語を二値分類に変換するトリックを実装
- 埋め込み空間で**ベクトル算術**（`king - man + woman ≈ queen`）が機能する理由を理解
- Word2Vec が依然勝つ場面（軽量ドメイン特化検索・解釈可能性）と失敗する場面（**多義性の壁・OOV**）

---

# 1. 分布仮説と 2 つの flavor

> "You shall know a word by the company it keeps." — Firth (1957)

**2 単語が似た文脈に現れるなら、たぶん似た意味**。

Word2Vec は 2 つの flavor、両方この発想を活用：

| flavor | 構造 | 例（window=2）|
|---|---|---|
| **Skip-gram** | 中心語から周辺語を予測 | `cat → (the, sat, on)` |
| **CBOW** | 周辺語から中心語を予測 | `(the, sat, on) → cat` |

**Skip-gram は遅いが希少語に強い**——デフォルトに。

## ネットワーク構造

```
one-hot(center) ── W ──▶ hidden (d 次元) ── W' ──▶ softmax(vocab)
                          ↑
                     これが埋め込み
```

**隠れ層 1 つ、非線形なし**。訓練後**出力層を捨てて、隠れ層の重みを埋め込みとして使う**。

**トリック**：10 万語の softmax は計算量が爆発 → **Negative Sampling** で二値分類に変換。「この context 語は center 語の近くに出現したか? Yes/No」。語彙全体ではなく、訓練ペアごとに**負例を数個サンプル**。

---

# 2. ベクトル算術 — 幾何学が意味を捉える

```{=latex}
\begin{center}
\begin{tikzpicture}[scale=1.0, font=\scriptsize,
  vertex/.style={draw, circle, fill=blue!20, minimum size=8mm, font=\tiny\bfseries, inner sep=0pt},
  arr/.style={->, very thick}
]
  % 軸（2D 埋め込み空間の象徴）
  \draw[->, gray!50] (-5, -2.5) -- (5, -2.5) node[right]{};
  \draw[->, gray!50] (-5, -2.5) -- (-5, 3) node[above]{};
  \node[font=\tiny, gray, anchor=west] at (-4.8, 2.7) {埋め込み空間（概念的 2D 表示）};

  % 4 つの単語ベクトル位置
  \node[vertex] (man)   at (-2.5, -1.5) {man};
  \node[vertex] (king)  at (-1.0,  1.5) {king};
  \node[vertex, fill=red!30] (woman) at ( 1.5, -1.5) {woman};
  \node[vertex, fill=green!40] (queen) at ( 3.0,  1.5) {queen};

  % man → king のベクトル（"royal" 方向）
  \draw[arr, blue!70] (man) -- (king);
  \node[font=\tiny, blue!70!black, anchor=south east, align=right] at (-1.5, 0.0) {king - man\\($\approx$ "royal" 方向)};

  % woman → queen のベクトル（同じ "royal" 方向）
  \draw[arr, green!50!black] (woman) -- (queen);
  \node[font=\tiny, green!50!black, anchor=south west, align=left] at (1.8, 0.0) {queen - woman\\($\approx$ 同じ方向)};

  % ベクトル算術の説明矢印
  \draw[arr, red!70, dashed] (woman) -- ++(1.5, 3.0) coordinate (predicted);
  \fill[red!70] (predicted) circle (3pt);
  \node[font=\tiny, red!70!black, anchor=west] at (predicted) {\quad 予測：$\text{woman} + (\text{king}-\text{man})$};

  % queen との一致を示す円
  \draw[red!70, dashed, thick] (queen) circle (0.7);
  \node[font=\tiny, red!70!black, anchor=west] at (3.5, 1.8) {$\approx$ queen};

  % 中央の数式
  \node[font=\small, align=center, fill=yellow!20, draw=gray!50, rounded corners=2pt, inner sep=4pt]
    at (0, -3.5)
    {$\text{king} - \text{man} + \text{woman} \approx \text{queen}$};

  \node[font=\tiny, gray, align=center] at (0, -4.5)
    {ベクトル（king - man）が「royal」概念の方向を捕える \quad
     woman に加えると「royal-female」領域へ着地 \quad そこに queen がある};
\end{tikzpicture}
\end{center}
```

**読み方**：

- 4 単語が埋め込み空間（概念的に 2D で表示）に配置
- **`king - man`**（青矢印）が「royal」方向のベクトル
- **`woman` に同じベクトルを足す**（赤破線）と **queen の近く**に着地
- 結果：$\text{king} - \text{man} + \text{woman} \approx \text{queen}$

**なぜか**：王族の意味は「ジェンダー」と独立した方向に符号化される。ベクトル算術がこれを利用。**モデルは王族を「知っている」のではなく、`king` と `man` の差が「royal」軸の何かを捉えている**だけ。

---

# Build It — 実装

## Skip-gram 訓練ペア

```python
def skipgram_pairs(docs, window=2):
    pairs = []
    for doc in docs:
        for i, center in enumerate(doc):
            for j in range(max(0, i - window), min(len(doc), i + window + 1)):
                if i == j: continue
                pairs.append((center, doc[j]))
    return pairs

>>> skipgram_pairs([["the", "cat", "sat", "on", "mat"]], window=2)
[('the', 'cat'), ('the', 'sat'),
 ('cat', 'the'), ('cat', 'sat'), ('cat', 'on'),
 ...]
```

**ウィンドウ内の各 (center, context) ペアが訓練の正例**。

## 埋め込みテーブル

```python
import numpy as np

def init_embeddings(vocab_size, dim, seed=0):
    rng = np.random.default_rng(seed)
    W       = rng.normal(0, 0.1, size=(vocab_size, dim))   # 中心語埋め込み（保持）
    W_prime = rng.normal(0, 0.1, size=(vocab_size, dim))   # 文脈語埋め込み（破棄 or 平均）
    return W, W_prime
```

**2 つの行列**：`W` が「保持する」中心語埋め込み、`W'` が「破棄するか平均する」文脈語埋め込み。

## Negative Sampling 目的関数

```python
def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))

def train_pair(W, W_prime, center_idx, context_idx, negative_indices, lr):
    v_c = W[center_idx]
    u_pos = W_prime[context_idx]
    u_negs = W_prime[negative_indices]

    pos_score = sigmoid(v_c @ u_pos)                       # 正例：1 に近く
    neg_scores = sigmoid(u_negs @ v_c)                     # 負例：0 に近く

    grad_center = (pos_score - 1) * u_pos
    for i, u in enumerate(u_negs):
        grad_center += neg_scores[i] * u

    W_prime[context_idx] -= lr * (pos_score - 1) * v_c
    for i, neg_idx in enumerate(negative_indices):
        W_prime[neg_idx] -= lr * neg_scores[i] * v_c
    W[center_idx] -= lr * grad_center
```

**正例ペアでロジスティック損失**（sigmoid が 1 近く）+ **負例ペアでロジスティック損失**（sigmoid が 0 近く）。両テーブルへ勾配が流れる。

## ベクトル算術と類推

```python
def nearest(vocab, W, target_vec, topk=5, exclude=None):
    exclude = exclude or set()
    inv_vocab = {i: w for w, i in vocab.items()}
    W_norm = W / (np.linalg.norm(W, axis=1, keepdims=True) + 1e-9)
    target = target_vec / (np.linalg.norm(target_vec) + 1e-9)
    sims = W_norm @ target
    order = np.argsort(-sims)
    out = []
    for i in order:
        if i in exclude: continue
        out.append((inv_vocab[i], float(sims[i])))
        if len(out) == topk: break
    return out

def analogy(vocab, W, a, b, c, topk=5):
    v = W[vocab[b]] - W[vocab[a]] + W[vocab[c]]
    return nearest(vocab, W, v, topk=topk,
                   exclude={vocab[a], vocab[b], vocab[c]})

>>> analogy(vocab, W, "man", "king", "woman")
[('queen', 0.71), ('monarch', 0.62), ('princess', 0.59), ...]
```

**`king - man + woman = queen`**——モデルが王族を「知っている」のではなく、ベクトル `(king - man)` が「royal」のような何かを捉え、`woman` に足すと「royal-female」領域に着地する。

---

# Use It — gensim と事前学習ベクトル

```python
from gensim.models import Word2Vec

sentences = [
    ["the", "cat", "sat", "on", "the", "mat"],
    ["the", "dog", "ran", "across", "the", "room"],
]

model = Word2Vec(
    sentences,
    vector_size=100,
    window=5,
    min_count=1,
    sg=1,                                                  # skip-gram
    negative=5,                                            # negative sampling
    workers=4,
    epochs=30,
)
print(model.wv["cat"])
print(model.wv.most_similar("cat", topn=3))
```

**実用ではほぼ自分で訓練しない**。事前学習ベクトルをダウンロード：

- **GloVe**（Stanford）：50/100/200/300 次元の checkpoint、一般的カバレッジ良好。Lesson 04
- **fastText**（Facebook）：文字 n-gram を埋め込む Word2Vec 拡張、**OOV を扱える**。Lesson 04
- **Google News Word2Vec**：300 次元、300 万語彙、2013 年発表、今も日々ダウンロードされる

## 2026 年でも Word2Vec が勝つ場面

- **軽量ドメイン特化検索**：医療抄録で 1 時間訓練、汎用モデルが捕えない特化ベクトル
- **類推風の特徴量エンジニアリング**：`gender_vector = mean(man - woman pairs)`。他の単語から引いて gender-neutral 軸を得る。**fairness 研究で今も使用**
- **解釈可能性**：100 次元は PCA / t-SNE で描いてクラスタ形成を見られる小ささ
- **GPU なしの on-device 推論**：Word2Vec ルックアップは行 1 つ取得

## Word2Vec が失敗する場面

### 多義性の壁

`bank` には 1 ベクトル。「川の bank」と「金融 bank」が**共有**。`table`（スプレッドシート vs 家具）も共有。**下流分類器はベクトルから語義を区別できない**。

**Contextual embeddings**（ELMo・BERT・以降の全 Transformer）が解決——**周辺文脈に基づき各出現に異なるベクトル**を生成。これが**Word2Vec → BERT への跳躍**：静的 → 文脈的。Phase 7 で Transformer 側を扱う。

### OOV 問題

Word2Vec は訓練データになかった `Zoomer-approved` を見たことがない。フォールバックなし。**fastText が subword 合成で解決**（Lesson 04）。

---

# AIとのつながり

| 概念 | どこで使われるか |
|---|---|
| 分布仮説 | あらゆる現代埋め込みモデルの基礎 |
| Skip-gram + Negative Sampling | Word2Vec・FastText・初期の対照学習 |
| ベクトル算術 | fairness 研究・特徴量エンジニアリング |
| 静的埋め込み | 軽量検索・ドメイン特化システム |
| Contextual 埋め込み | BERT・GPT・全 Transformer |
| OOV | サブワードトークナイザの動機 |

---

# 演習

1. **(易)** 小さなコーパス（猫と犬についての 20 文）で訓練ループを実行。200 エポック後、`nearest(vocab, W, W[vocab["cat"]])` がトップ 3 で `dog` を返すか検証。返さなければエポックか語彙を増やす。
2. **(中)** **頻出語のサブサンプリング**を追加：頻度 $> 10^{-5}$ の単語を頻度に比例した確率で訓練ペアから drop。希少語類似度への効果を測定。
3. **(難)** 20 Newsgroups コーパスでモデルを訓練。**2 つのバイアス軸**を計算：`he - she` と `doctor - nurse`。職業語を両軸に射影。**最大バイアスギャップを持つ職業**を報告。**fairness 研究で使われるプローブ**。

---

# 用語集

| 用語 | よく言われる説明 | 本当の意味 |
|---|---|---|
| 単語埋め込み | 「単語をベクトルに」 | 文脈から学習された密で低次元（通常 100-300）の表現 |
| Skip-gram | 「Word2Vec のトリック」 | 中心語から文脈語を予測。CBOW より遅いが希少語に強い |
| Negative Sampling | 「訓練ショートカット」 | 全語彙 softmax を $k$ ランダム語との二値分類に置換 |
| 静的埋め込み | 「単語あたり 1 ベクトル」 | 文脈に関わらず同ベクトル。多義性で失敗 |
| Contextual 埋め込み | 「文脈感応ベクトル」 | 周辺語に基づく出現別ベクトル。Transformer が生成 |
| OOV | 「Out of vocabulary」 | 訓練未出単語。Word2Vec はベクトル生成不可 |

---

# さらに学ぶ

- Mikolov et al. (2013): [Distributed Representations of Words and Phrases](https://arxiv.org/abs/1310.4546) — Negative Sampling 論文、短く読みやすい
- Rong (2014): [word2vec Parameter Learning Explained](https://arxiv.org/abs/1411.2738) — 勾配の最も明解な導出、原論文の数学が密に感じるなら
- [gensim Word2Vec チュートリアル](https://radimrehurek.com/gensim/models/word2vec.html) — 実際動く本番訓練設定
