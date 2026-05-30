---
title: "Transformer 以前のテキスト生成 — N-gram 言語モデル"
subtitle: "Phase 5 · Lesson 16 — Perplexity と Smoothing の系譜"
author: "AI Engineering from Scratch"
lang: ja
---

# Transformer 以前のテキスト生成 — N-gram 言語モデル

> 単語が **驚き** を生むなら、モデルは悪い。**Perplexity** は驚きを数値にする。**Smoothing** はそれを有限に保つ。

**タイプ:** Build（自前で組む）
**言語:** Python
**前提:** Phase 5 · 01（テキスト処理）, Phase 2 · 14（ナイーブベイズ）
**所要:** 約 45 分

---

## 1. 何を解く問題か

Transformer 以前。RNN 以前。単語埋め込み以前。
言語モデルは、**「前 $n-1$ 語のあとに、次の語が何回出てきたか」を数える** だけのものでした。

- 「the cat」 → 「sat」 が 47 回
- 「the cat」 → 「jumped」 が 12 回
- 「the cat」 → 「refrigerator」 が 0 回

正規化すれば確率分布になります。これが **N-gram 言語モデル**。

1980〜2015 年の **音声認識・スペルチェッカ・フレーズベース機械翻訳のすべて** がこの仕組みで動いていました。今もオンデバイスで「軽くて速い」を要求される場面では現役です。

しかし重要な問題があります。

> **学習データに無い n-gram はすべて確率ゼロ**

これでは長文の評価が破綻します（長文には必ず未観測の n-gram が含まれる）。
**Smoothing（スムージング）** の 50 年史は、この「ゼロ問題」と戦った歴史です。最終形が **Kneser-Ney**。現代のディープラーニングも、この経験主義の伝統を継承しています。

---

## 2. 中心となる概念

### 2.1 N-gram 確率

固定の $n$（典型は trigram=3、4-gram=4）に対し、

$$
P(w_i \mid w_{i-n+1}, \dots, w_{i-1}) = \frac{\mathrm{count}(w_{i-n+1}, \dots, w_i)}{\mathrm{count}(w_{i-n+1}, \dots, w_{i-1})}
$$

### 2.2 ゼロカウント問題

2007 年の Brown コーパス研究では、**4-gram モデルですら held-out 4-gram の 30% が未観測**。
スムージング無しでは現実のテキスト評価ができません。

### 2.3 スムージングの系譜

| 手法 | 仕組み | 評価 |
|------|--------|------|
| **Laplace（add-one）** | すべてのカウントに 1 を足す | シンプル、希少事象に最悪 |
| **Good-Turing** | 頻度の頻度（frequency-of-frequencies）を使って未観測に質量を再配分 | 改善 |
| **Interpolation** | n-gram, (n-1)-gram, … を重み付き混合 | 安定 |
| **Backoff (Katz)** | n-gram が 0 なら (n-1)-gram にフォールバック | 妥当 |
| **Absolute discounting** | すべてのカウントから固定値 $D$ を引き、未観測に再配分 | 良い |
| **Kneser-Ney** | Absolute discounting + 下位モデルに **continuation probability** | **n-gram の最良解** |

### 2.4 Kneser-Ney の深さ

Kneser-Ney の鍵は **「Francisco の例」** にあります。

- "San Francisco" は頻出 bigram。
- "Francisco" は単独 unigram としては高頻度（"San" の後にしか出ないにもかかわらず）。
- 素朴な absolute discounting は "Francisco" に高い unigram 確率を与えてしまう。
- すると「新しい bigram の末尾が Francisco」というケースに、過大な確率を割り振る。

**Kneser-Ney の発明**: 「Francisco が出現する **異なる文脈の数**」を下位モデルの確率に使う。Francisco は 1 つの文脈（"San"）にしか出ないので、**continuation probability** は低くなる。結果として、新規 bigram の末尾としての確率も適切に低くなる。

定式化:

$$
P_{\text{KN}}(w \mid c) = \frac{\max(\mathrm{count}(c, w) - D, 0)}{\mathrm{count}(c)} + \lambda(c) \cdot P_{\text{cont}}(w)
$$

ここで $P_{\text{cont}}(w) \propto |\{c': \mathrm{count}(c', w) > 0\}|$。

### 2.5 Perplexity（評価指標）

held-out テストセット上での「平均負対数尤度の指数」。**低いほど良い**。

$$
\mathrm{PPL} = \exp\!\left( -\frac{1}{N} \sum_{i=1}^{N} \log P(w_i \mid \text{context}_i) \right)
$$

PPL = 100 は「**100 語からの一様選択と同程度に困惑している**」状態。

| モデル | Brown 上の PPL |
|--------|---------------|
| Laplace trigram | ~250 |
| Kneser-Ney 4-gram | ~140 |
| Transformer LM | 15-30 |

10 倍の差。**この差が「分野が次に進んだ理由」**。

### 2.6 図解：N-gram からの単語生成

下図は trigram モデルが `<s> the cat` の続きを生成する 1 ステップを示しています。

```{=latex}
\begin{center}
\begin{tikzpicture}[
  tok/.style={draw, rounded corners=2pt, minimum width=1.0cm, minimum height=0.6cm,
              font=\tiny\ttfamily},
  ctx/.style={tok, fill=gray!15},
  cand/.style={tok, fill=blue!15},
  picked/.style={tok, fill=green!25, thick},
  prob/.style={font=\tiny, anchor=west},
  arr/.style={->, >=Stealth, thick}
]
  \node[ctx] (a) at (0.0, 1.4) {\textless s\textgreater};
  \node[ctx] (b) at (1.3, 1.4) {the};
  \node[ctx] (c) at (2.6, 1.4) {cat};
  \node[font=\tiny, anchor=south] at (1.3, 2.0) {context (n-1 = 2)};

  \node[picked]  (w1) at (5.5, 2.2) {sat};
  \node[cand]    (w2) at (5.5, 1.4) {jumped};
  \node[cand]    (w3) at (5.5, 0.6) {ran};
  \node[cand]    (w4) at (5.5, -0.2) {refrigerator};

  \node[prob, green!50!black] at (6.2, 2.2) {0.47 \;←\; argmax / sample};
  \node[prob] at (6.2, 1.4) {0.12};
  \node[prob] at (6.2, 0.6) {0.08};
  \node[prob, red!70!black] at (6.2, -0.2) {1e-9 \;(KN 救済値)};

  \draw[arr] (c.east) -- (w1.west);
  \draw[arr] (c.east) -- (w2.west);
  \draw[arr] (c.east) -- (w3.west);
  \draw[arr] (c.east) -- (w4.west);

  \node[font=\tiny, anchor=north] at (3.5, -0.8)
    {Laplace なら 0 にならない / Kneser-Ney なら continuation で滑らかに};
\end{tikzpicture}
\end{center}
```

文脈 `the cat` から、語彙の各語の確率が計算される。`refrigerator` のような未観測語にも **smoothing が小さな値を与える** ことで、確率ゼロを避ける。

---

## 3. Build It — 自前で組む

### 3.1 Trigram カウント

```python
from collections import Counter, defaultdict


def train_ngram(corpus_tokens, n=3):
    ngrams = Counter()
    contexts = Counter()
    for sentence in corpus_tokens:
        padded = ["<s>"] * (n - 1) + sentence + ["</s>"]
        for i in range(len(padded) - n + 1):
            ctx = tuple(padded[i:i + n - 1])
            word = padded[i + n - 1]
            ngrams[ctx + (word,)] += 1
            contexts[ctx] += 1
    return ngrams, contexts


def raw_probability(ngrams, contexts, context, word):
    ctx = tuple(context)
    if contexts.get(ctx, 0) == 0:
        return 0.0
    return ngrams.get(ctx + (word,), 0) / contexts[ctx]
```

入力はトークン化済み文のリスト。`<s>` / `</s>` は文境界マーカー。

### 3.2 Laplace スムージング

```python
def laplace_probability(ngrams, contexts, vocab_size, context, word):
    ctx = tuple(context)
    numerator = ngrams.get(ctx + (word,), 0) + 1
    denominator = contexts.get(ctx, 0) + vocab_size
    return numerator / denominator
```

すべてのカウントに +1。**スムージングはできるが、希少な「既知」事象にまでペナルティが波及** するのが弱点。

### 3.3 Kneser-Ney（bigram + interpolation）

```python
def kneser_ney_bigram_model(corpus_tokens, discount=0.75):
    unigrams = Counter()
    bigrams = Counter()
    unigram_contexts = defaultdict(set)

    for sentence in corpus_tokens:
        padded = ["<s>"] + sentence + ["</s>"]
        for i, w in enumerate(padded):
            unigrams[w] += 1
            if i > 0:
                prev = padded[i - 1]
                bigrams[(prev, w)] += 1
                unigram_contexts[w].add(prev)

    total_unique_bigrams = sum(
        len(ctx_set) for ctx_set in unigram_contexts.values()
    )
    continuation_prob = {
        w: len(ctx_set) / total_unique_bigrams
        for w, ctx_set in unigram_contexts.items()
    }

    context_totals = Counter()
    for (prev, w), count in bigrams.items():
        context_totals[prev] += count

    unique_follow = defaultdict(set)
    for (prev, w) in bigrams:
        unique_follow[prev].add(w)

    def prob(prev, w):
        count = bigrams.get((prev, w), 0)
        denom = context_totals.get(prev, 0)
        if denom == 0:
            return continuation_prob.get(w, 1e-9)
        first_term = max(count - discount, 0) / denom
        lambda_prev = discount * len(unique_follow[prev]) / denom
        return first_term + lambda_prev * continuation_prob.get(w, 1e-9)

    return prob
```

3 つの可動部:

- `continuation_prob` … 「この語は **何種類の文脈** に出るか」（Kneser-Ney の発明）。
- `lambda_prev` … discount で空いた質量を backoff に渡す重み。
- 最終確率 = 割引後の主項 + 重み付き continuation 項。

### 3.4 サンプリング生成

```python
import random


def generate(prob_fn, vocab, prefix, max_len=30, seed=0):
    rng = random.Random(seed)
    tokens = list(prefix)
    for _ in range(max_len):
        candidates = [(w, prob_fn(tokens[-1], w)) for w in vocab]
        total = sum(p for _, p in candidates)
        r = rng.random() * total
        acc = 0.0
        for w, p in candidates:
            acc += p
            if r <= acc:
                tokens.append(w)
                break
        if tokens[-1] == "</s>":
            break
    return tokens
```

確率比例サンプリング。Beam search 的にしたいなら各ステップで argmax（greedy）にし、`temperature` ノブで多様性を調整。

### 3.5 Perplexity 計算

```python
import math


def perplexity(prob_fn, sentences):
    total_log_prob = 0.0
    total_tokens = 0
    for sentence in sentences:
        padded = ["<s>"] + sentence + ["</s>"]
        for i in range(1, len(padded)):
            p = prob_fn(padded[i - 1], padded[i])
            total_log_prob += math.log(max(p, 1e-12))
            total_tokens += 1
    return math.exp(-total_log_prob / total_tokens)
```

Brown コーパスでチューニングされた 4-gram KN は **PPL ≈ 140**。Transformer LM は同じテストセットで **15-30**。

---

## 4. Use It — 今でも N-gram を使う場面

- **古典 NLP の教育** … スムージング・MLE・Perplexity の最も透明な入門。
- **KenLM** … 本番 n-gram ライブラリ。音声認識や MT の **再スコアリング** で今も使われる。
- **オンデバイス自動補完** … キーボードアプリの trigram モデル。
- **ベースライン** … ニューラル LM を「良い」と主張する前に、必ず n-gram PPL を計算。KN を圧勝で超えていなければ何かがおかしい。

---

## 5. Ship It — 残しておくプロンプト

`outputs/prompt-lm-baseline.md`:

```markdown
---
name: lm-baseline
description: ニューラル LM を学習する前に、再現可能な n-gram ベースラインを構築する。
phase: 5
lesson: 16
---

コーパスと目的（次語予測 / 再スコアリング / Perplexity ベースライン）を受け取り、以下を出力する:

1. N-gram 次数。汎用英語なら trigram、大規模なら 4-gram、音声再スコアリングなら 5-gram。
2. スムージング。modified Kneser-Ney が既定。Laplace は教育目的のみ。
3. ライブラリ。本番は `kenlm`、教育は `nltk.lm`、自前は学習目的でのみ。
4. 評価。train と test でトークン化を一致させたうえでの held-out perplexity。

トークン化が一致していない比較での perplexity 報告は拒否する
（PPL は同一トークン化下でのみ比較可能）。
テストセットの OOV 率を必ず明示。KN は <UNK> トークンを学習時に予約しないと OOV を扱えない。
```

---

## 6. 練習問題

1. **Easy:** 1,000 文の Shakespeare コーパスで trigram LM を学習し、20 文生成。**局所的に妥当、全体的に支離滅裂** という古典的デモを再現。
2. **Medium:** KN モデルの Perplexity を実装し、Laplace と比較。KN が **30〜50% 低い PPL** を出すはず。
3. **Hard:** trigram スペル補正器を作る。誤字とその文脈から補正候補を生成し、LM のもとでの文脈確率でランキング。Birkbeck spelling corpus で評価。

---

## 7. 用語集

| 用語 | よく語られる説明 | 実際の意味 |
|------|-----------------|-----------|
| N-gram | 語列 | $n$ 個の連続トークン。 |
| Smoothing | ゼロ回避 | 未観測事象に非ゼロ確率を再配分。 |
| Perplexity | LM 品質 | `exp(-平均 log 確率)`。低いほど良い。 |
| Backoff | 短い文脈に逃げる | trigram が 0 なら bigram。Katz backoff が形式化。 |
| Kneser-Ney | n-gram 最良 smoothing | absolute discounting + continuation probability。 |
| Continuation probability | KN 固有 | 語が出現する **文脈の数** で重み付けした確率。 |

---

## 8. さらに学ぶ

- **Jurafsky & Martin.** *Speech and Language Processing*, Chap. 3（2026 draft）— n-gram と smoothing の正典。
- **Chen & Goodman (1998).** *An Empirical Study of Smoothing Techniques for Language Modeling* — KN を最良 smoother として定着させた論文。
- **Kneser & Ney (1995).** *Improved Backing-off for M-gram Language Modeling* — KN 原論文。
- **KenLM** — 高速な本番 n-gram LM。レイテンシ重視の 2026 でも現役。
