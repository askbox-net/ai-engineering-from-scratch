---
title: "感情分析（Sentiment Analysis）"
subtitle: "Phase 5 · Lesson 05 — NLP の代表タスクで古典分類を体系化する"
author: "AI Engineering from Scratch"
lang: ja
---

# 感情分析（Sentiment Analysis）

> NLP の代表タスク。古典的なテキスト分類で押さえるべきことの大半は、ここで一度全部出てくる。

**タイプ:** Build（自前で組む）
**言語:** Python
**前提:** Phase 5 · 02（BoW + TF-IDF）, Phase 2 · 14（ナイーブベイズ）
**所要:** 約 75 分

---

## 1. 何を解く問題か

たとえば **"The food was not great."**（食事は良くなかった）という一文。これはポジティブか、ネガティブか。

「感情分析」と聞くと、いかにも単純そうに聞こえます。レビュアーが何かを「気に入った」か「気に入らなかった」かをラベル付けするだけ、と。
ところが、このタスクが NLP の代表選手になった理由は、**簡単に見える例文の裏には必ず難しいケースが潜んでいる**からです。

- **否定（negation）** … 「not great」と書いただけで意味は反転する。
- **皮肉（sarcasm）** … 「素晴らしい仕事だね（呆れ顔）」のように、字面と真逆。
- **二重否定** … 「not bad at all（全然悪くない）」は、ネガティブ語が 2 つあるのにポジティブ。
- **絵文字** … 周囲の語より、嘔吐や愛情を表す顔文字の方がよほど強い手がかり。
- **ドメイン語彙** … 音楽レビューで `tight`（タイト）は褒め言葉、服のレビューで `tight` はネガティブ。

つまり感情分析は、**古典 NLP の総合演習場**として機能します。
「素朴なベースラインがなぜ特定のパターンで失敗するのか」を理解できれば、その後に登場した複雑なモデルが**なぜ必要だったか**まで一直線につながります。

このレッスンでは、

1. **ナイーブベイズ** をゼロから組む。
2. **ロジスティック回帰** に拡張する。
3. 本番の感情分析が「コンプライアンス級」の難しさを持つ理由（評価指標・否定処理・ドメイン依存）を言語化する。

の順で進みます。

---

## 2. 中心となる概念

古典的な感情分析は、シンプルな **2 ステップのレシピ** です。

1. **表現（Represent）** … テキストを特徴ベクトルに変換する。BoW、TF-IDF、n-gram など。
2. **分類（Classify）** … ラベル付きデータで線形モデル（ナイーブベイズ・ロジスティック回帰・SVM）を学習。

### 2.1 ナイーブベイズ — "一番アホで一番効く" モデル

ナイーブベイズは、

> **すべての特徴は、ラベル条件のもとで互いに独立である**

と仮定します。実際には大ウソですが、**スパース（疎）なテキスト特徴**＋**そこそこのデータ量** という条件下では、驚くほど強い精度が出ます。

具体的には、各単語 $w$ について

$$
P(w \mid \text{positive}), \quad P(w \mid \text{negative})
$$

をカウントから推定し、推論時には文書 $d = (w_1, w_2, \dots, w_n)$ に対して

$$
\hat{y} = \arg\max_{c \in \{\text{pos}, \text{neg}\}} \; \log P(c) + \sum_{i=1}^{n} \log P(w_i \mid c)
$$

を計算するだけ。**和（対数の足し算）で済む** ので、数百万件のドキュメントでもミリ秒で動きます。

「独立性の仮定が間違っている」のに精度が出る理由は、**分類器が気にするのは「どの単語がどちら寄りか」だけ** で、「どれだけ寄っているか」は二次的だから、と説明できます。

### 2.2 ロジスティック回帰 — 独立性の呪縛から抜ける

ナイーブベイズの限界は「特徴間の関係を学習できない」ことです。
ロジスティック回帰は、**各特徴に重み $w_j$ を学習** し、負の重みも自然に扱えます。

$$
P(y = 1 \mid \vect{x}) = \sigma(\vect{w}^\top \vect{x} + b), \qquad \sigma(z) = \frac{1}{1 + e^{-z}}
$$

たとえば bigram（2-gram）特徴量 `not_good` に **負の重み** を与えることで、「`good` 単体は + 、`not_good` は −」というふうに、否定の影響を直接モデル化できます。
ナイーブベイズだとラベル済みの bigram でしかこれを真似できません。

---

## 3. Build It — ゼロから組む

### 3.1 ミニデータセット

```python
POSITIVE = [
    "absolutely loved this movie",
    "beautiful cinematography and a great story",
    "one of the best films of the year",
    "brilliant acting from the lead",
    "heartwarming and funny",
]

NEGATIVE = [
    "boring and far too long",
    "not worth your time",
    "the plot made no sense",
    "terrible acting, awful script",
    "i want my two hours back",
]
```

意図的に小さくしてあります。本番では IMDb・SST-2・Yelp Polarity のような数万件のデータを使いますが、**数学そのものは完全に同じ** です。

### 3.2 多項ナイーブベイズをスクラッチ実装

```python
import math
from collections import Counter


def train_nb(docs_by_class, vocab, alpha=1.0):
    class_priors = {}
    class_word_probs = {}
    total_docs = sum(len(d) for d in docs_by_class.values())

    for cls, docs in docs_by_class.items():
        class_priors[cls] = len(docs) / total_docs
        counts = Counter()
        for doc in docs:
            for token in doc:
                counts[token] += 1
        total = sum(counts.values()) + alpha * len(vocab)
        class_word_probs[cls] = {
            w: (counts[w] + alpha) / total for w in vocab
        }
    return class_priors, class_word_probs


def predict_nb(doc, class_priors, class_word_probs):
    scores = {}
    for cls in class_priors:
        s = math.log(class_priors[cls])
        for token in doc:
            if token in class_word_probs[cls]:
                s += math.log(class_word_probs[cls][token])
        scores[cls] = s
    return max(scores, key=scores.get)
```

`alpha=1.0` は **ラプラス・スムージング**（加算スムージング）。
これを入れないと、あるクラスで一度も出てこなかった単語の確率が 0 になり、$\log 0 = -\infty$ で全体が破綻します。実務では `alpha=0.01` も多用しますが、教科書のデフォルトは `1.0` です。

### 3.3 ロジスティック回帰もスクラッチで

```python
import numpy as np


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))


def train_lr(X, y, epochs=500, lr=0.05, l2=0.01):
    n_features = X.shape[1]
    w = np.zeros(n_features)
    b = 0.0
    for _ in range(epochs):
        logits = X @ w + b
        preds = sigmoid(logits)
        err = preds - y
        grad_w = X.T @ err / len(y) + l2 * w
        grad_b = err.mean()
        w -= lr * grad_w
        b -= lr * grad_b
    return w, b


def predict_lr(X, w, b):
    return (sigmoid(X @ w + b) >= 0.5).astype(int)
```

**L2 正則化** が地味に効きます。テキスト特徴は次元が高くスパースなので、L2 を入れないと簡単に訓練例を丸暗記して過学習します。`l2=0.01` から始めて、検証セットでチューニングしましょう。

### 3.4 否定処理（古典 NLP の失敗モードナンバーワン）

`"not good"` と `"not bad"` を考えます。

- **単語 BoW** は、$\{not, good\}$ と $\{not, bad\}$ という袋詰めとしてしか見えません。「`not` が両方に出る」だけで、極性は曖昧。
- **bigram BoW** なら `not_good` と `not_bad` を別の特徴量として持てる。これだけで多くのケースが解決します。

bigram が使えない（語彙が爆発するなど）場合の古典的な簡易対策が **否定スコープ（negation scoping）** です。

> 否定語のあとに来るトークンに、次の句読点まで `NOT_` プレフィックスを付ける。

```python
NEGATION_WORDS = {"not", "no", "never", "nor", "none", "nothing", "neither"}
NEGATION_TERMINATORS = {".", "!", "?", ",", ";"}


def apply_negation(tokens):
    out = []
    negate = False
    for token in tokens:
        if token in NEGATION_TERMINATORS:
            negate = False
            out.append(token)
            continue
        if token in NEGATION_WORDS:
            negate = True
            out.append(token)
            continue
        out.append(f"NOT_{token}" if negate else token)
    return out
```

```python
>>> apply_negation(["not", "good", "at", "all", ".", "but", "funny"])
['not', 'NOT_good', 'NOT_at', 'NOT_all', '.', 'but', 'funny']
```

これで `good` と `NOT_good` が別の特徴量になり、分類器がそれぞれ反対の重みを学べます。**たった数行の前処理** で、感情分析ベンチで明確な精度向上が観測できます。

### 図解：否定スコープの伝播

下図は `not good at all . but funny` というトークン列に対し、否定スコープがどう伝播し、どこで切れるかを示しています。

```{=latex}
\begin{center}
\begin{tikzpicture}[
  tok/.style={draw, rounded corners=2pt, minimum width=1.4cm, minimum height=0.7cm,
              font=\small\ttfamily},
  posbox/.style={tok, fill=blue!10},
  negbox/.style={tok, fill=red!15},
  termbox/.style={tok, fill=yellow!25},
  arr/.style={->, >=Stealth, thick, red!70!black}
]
  \node[negbox] (t1) at (0, 0) {not};
  \node[negbox] (t2) at (1.6, 0) {NOT\_good};
  \node[negbox] (t3) at (3.2, 0) {NOT\_at};
  \node[negbox] (t4) at (4.8, 0) {NOT\_all};
  \node[termbox] (t5) at (6.4, 0) {.};
  \node[posbox] (t6) at (8.0, 0) {but};
  \node[posbox] (t7) at (9.6, 0) {funny};

  \draw[arr] (t1.south) to[bend right=30] (t2.south);
  \draw[arr] (t2.south) to[bend right=30] (t3.south);
  \draw[arr] (t3.south) to[bend right=30] (t4.south);
  \draw[red!70!black, dashed, thick] (t4.east) -- ++(0.3, 0) node[right, font=\tiny] {scope 終了};

  \node[font=\tiny, anchor=north] at (1.6, -1.0) {否定スコープ ON};
  \node[font=\tiny, anchor=north] at (6.4, -1.0) {句読点で OFF};
  \node[font=\tiny, anchor=north] at (8.8, -1.0) {通常トークンに復帰};
\end{tikzpicture}
\end{center}
```

否定語 `not` から `,` `.` `!` などの **終端記号** までを「否定スコープ」とみなし、その範囲のトークンに `NOT_` を付けます。終端のあとは通常モードに戻り、`funny` はそのまま「ポジティブ寄りの単語」として扱われます。

### 3.5 ちゃんと意味のある評価指標

**Accuracy（正解率）だけでは判断できません**。本物の感情コーパスはたいていクラスが偏っており（ポジが 70-80%、もしくはネガが 70-80%）、多数派クラスをいつも出力するだけのモデルでも accuracy 80% が出てしまいます。**役立たずなのに 80% に見える** わけです。

最低限、次のすべてを報告するべきです。

- **クラスごとの precision・recall。** 各クラス 1 ペア。
- **Macro-F1（クラス不均衡時の主要指標）。** クラスごとの F1 の単純平均。少数派クラスの性能を必ず可視化する。
- **Weighted-F1。** クラス頻度で重みづけた平均。ビジネス的にクラス比が意味を持つときに併記。
- **混同行列（confusion matrix）。** 生のカウント。スカラー指標を信じる前に必ず眺める。
- **クラスごとの誤分類例 5 件ずつ。** 必ず目で読む。読まないと本当に何も気づけません。

データの偏りが 95-5 のような極端な場合は、**AUROC** と **AUPRC** を優先します。AUPRC は少数派クラスへの感度が高く、スパム・不正検知・希少感情などで欲しい指標です。

> **やりがちなバグ:** 不均衡データで micro-F1 を主要指標として報告してしまうこと。多数派クラスに支配されて見かけは高くなりますが、**少数派の崩壊が完全に隠蔽** されます。

```python
def evaluate(y_true, y_pred):
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "precision": precision, "recall": recall, "f1": f1}
```

---

## 4. Use It — 既存ライブラリで本番品質を 6 行で

scikit-learn なら、**ちゃんと動くベースラインが 6 行** で組めます。

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

pipe = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2,
                              sublinear_tf=True, stop_words=None)),
    ("clf", LogisticRegression(C=1.0, max_iter=1000)),
])
pipe.fit(X_train, y_train)
print(pipe.score(X_test, y_test))
```

注目すべきポイントは 3 つ。

1. `stop_words=None` … 否定語（not, no, never）はストップワードに含めない。
2. `ngram_range=(1, 2)` … bigram を入れて `not_good` を 1 つの特徴に。
3. `sublinear_tf=True` … TF を $1 + \log(\text{tf})$ で抑える。長文の影響を緩和。

このフラグ 3 つの違いだけで、SST-2 で **accuracy 75% → 85% 級** までは比較的素直に伸びます。

### Transformer に手を伸ばすべきとき

- **皮肉検出。** 古典モデルは原理的にここで死にます。
- **長文レビュー** で文中に感情が反転するもの。
- **アスペクトベース感情分析（ABSA）。**
  例: "Camera was great but battery was terrible." → カメラに対する評価とバッテリーに対する評価を別々に出す必要がある。これは Transformer / 構造化出力モデルでないと無理。
- **多言語・低リソース言語。** 多言語 BERT を使えば、ゼロショットでもそれなりのベースラインが立ち上がる。

これらが必要なら、Phase 7（Transformer 深掘り）まで一気に飛んでよいです。
逆に、上記のどれにも該当しないなら、**TF-IDF + bigram + 否定スコープ + ロジスティック回帰** が 2026 年でも実用ベースラインとして十分通用します。

### 再現性の罠（再び）

感情モデルを **再学習** することはルーチンですが、**正しく再評価する** ことはしばしばできていません。
論文で報告されている accuracy 値は、特定の分割・特定の前処理・特定のトークナイザに依存しています。
あなたの新モデルと比較するなら、**論文の数字をそのまま使ってはいけません。** 同じパイプラインで自分でベースラインを引き直してください。

---

## 5. Ship It — 成果物として残すプロンプト

`outputs/prompt-sentiment-baseline.md` として保存しておくと、新しいデータセットが来るたびに使い回せます。

```markdown
---
name: sentiment-baseline
description: 新しいデータセットの感情分析ベースラインを設計する。
phase: 5
lesson: 05
---

データセットの概要（ドメイン、言語、サイズ、ラベル粒度、レイテンシ要件）を受け取り、以下を出力する:

1. 特徴抽出のレシピ（トークナイザ、n-gram 範囲、ストップワード方針、否定処理）。
2. 分類器（NB か LR か Transformer か）と選択理由。
3. 評価計画（precision・recall・F1・混同行列・クラス別誤分類例）。
4. デプロイ後に監視すべき失敗モードを 1 つ（ドメインドリフトと皮肉が筆頭）。

感情分析でストップワードを除去する提案は拒否する。
不均衡データで accuracy だけを単独指標として報告する提案は拒否する。
サブワードが豊かな言語については、word-level TF-IDF より FastText/Transformer 系の埋め込みを推奨する。
```

---

## 6. 練習問題

1. **Easy:** scikit-learn のパイプラインに `apply_negation` を前処理として組み込み、F1 の変化量を測る。
2. **Medium:** クラス重み付きロジスティック回帰を実装（`class_weight="balanced"` か、勾配を手で導出）。90-10 の人工的不均衡データで挙動を比較。
3. **Hard:** 感情モデルの **残差** を学習する第二の分類器として皮肉検出器を作る。実験設計を文書化。2 クラス皮肉のチャンスレベルは 50% で、最初の試みはここに張り付くことが多いと正直に報告すること。

---

## 7. 用語集

| 用語 | よく語られる説明 | 実際の意味 |
|------|-----------------|-----------|
| Polarity（極性） | ポジ・ネガ | 2 値ラベル。中立や 5 段階に拡張されることも。 |
| Aspect-based sentiment | アスペクトごとの感情 | 文中で言及される特定のエンティティ／属性に感情を紐づける。 |
| Negation scoping | 近傍トークンを反転 | "not" のあとのトークンに句読点まで `NOT_` を付ける。 |
| Laplace smoothing | カウントに 1 を足す | NB でゼロ確率を防ぐ。 |
| L2 正則化 | 重みを縮める | 損失に $\lambda \sum_j w_j^2$ を加える。スパースなテキスト特徴では必須。 |

---

## 8. さらに学ぶ

- **Pang & Lee (2008).** *Opinion Mining and Sentiment Analysis* — 古典 NLP の基礎サーベイ。長いが最初の 4 章で古典の全体像が分かる。
- **Wang & Manning (2012).** *Baselines and Bigrams: Simple, Good Sentiment and Topic Classification* — 「短文なら bigram + NB は強い」と決定的に示した論文。
- **scikit-learn テキスト特徴抽出ドキュメント** — `CountVectorizer`, `TfidfVectorizer` のあらゆるノブのリファレンス。
