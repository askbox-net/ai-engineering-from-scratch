---
title: "ベイズの定理"
subtitle: "確率は「何を予想するか」の話。ベイズの定理は「何を学ぶか」の話である"
author: "AI Engineering from Scratch — Phase 1 / Lesson 07"
lang: ja
---

# はじめに — 99%正確な検査の罠

ある病気の検査が「99%正確」だとします。あなたは陽性でした。本当に病気である確率は？

多くの人は「99%」と答えます。**本当の答えは、その病気がどれだけ稀かに依存します。**
もし1万人に1人しかかからない病気なら、陽性でも実際に病気である確率はわずか **約1%**。
残り99%の陽性は、健康な人の「偽陽性」なのです。

これはひっかけ問題ではありません。**ベイズの定理**です。
スパムフィルタ、医療診断、不確かさを定量化するすべての機械学習モデルが、
この同じ推論を使います。**最初に信念があり、証拠を見て、更新する。**

ゴールは次の4つです。

- 事前確率・尤度・証拠から事後確率を計算する
- ラプラススムージングと対数空間計算つきのナイーブベイズ分類器をゼロから作る
- MLE と MAP を比較し、MAP が L2 正則化に対応することを説明する
- ベータ–二項共役事前分布で逐次ベイズ更新（A/Bテスト）を実装する

---

# 1. 条件付き確率からベイズの定理へ

Lesson 06 で学んだ条件付き確率は次のとおりでした。

$$
P(A \mid B) = \frac{P(A \cap B)}{P(B)}, \qquad
P(B \mid A) = \frac{P(A \cap B)}{P(A)}
$$

両者は同じ分子 $P(A \cap B)$ を共有します。これを等しいと置いて整理すると——

$$
P(A \cap B) = P(A \mid B)\,P(B) = P(B \mid A)\,P(A)
\;\Longrightarrow\;
\boxed{\,P(A \mid B) = \frac{P(B \mid A)\,P(A)}{P(B)}\,}
$$

これが**ベイズの定理**。4つの量、1つの式です。

---

# 2. 4つの要素

| 記号 | 名前 | 意味 |
|---|---|---|
| $P(A \mid B)$ | 事後確率（posterior） | 証拠 $B$ を見た後の、$A$ についての更新された信念 |
| $P(B \mid A)$ | 尤度（likelihood） | $A$ が真なら証拠 $B$ がどれだけ起こりやすいか |
| $P(A)$ | 事前確率（prior） | 証拠を見る前の $A$ についての信念 |
| $P(B)$ | 証拠（evidence） | あらゆる可能性のもとで $B$ を見る全確率（正規化項） |

証拠 $P(B)$ は全確率の法則で展開できます。

$$
P(B) = P(B \mid A)\,P(A) + P(B \mid \lnot A)\,P(\lnot A)
$$

---

# 3. 医療検査の例

病気は1万人に1人。検査は99%正確（病気の人の99%を陽性に、健康な人を1%の確率で誤って陽性に）。

$$
\begin{aligned}
P(\text{病気}) &= 0.0001 &\text{(事前: 稀)} \\
P(\text{陽性} \mid \text{病気}) &= 0.99 &\text{(尤度)} \\
P(\text{陽性} \mid \text{健康}) &= 0.01 &\text{(偽陽性率)}
\end{aligned}
$$

証拠と事後確率を計算すると、

$$
P(\text{陽性}) = 0.99 \times 0.0001 + 0.01 \times 0.9999 = 0.010098
$$

$$
P(\text{病気} \mid \text{陽性}) = \frac{0.99 \times 0.0001}{0.010098} \approx 0.0098 = 0.98\%
$$

**1%未満です。** 事前確率が支配します。病気が稀なら、正確な検査でも陽性の大半は偽陽性。
だから医師は確認検査を追加するのです。これを無視すると、過信した予測を世に出すことになります。

---

# 4. スパムフィルタの例

「lottery（宝くじ）」という単語を含むメール。スパムか？

$$
P(\text{spam})=0.3,\quad
P(\text{lottery} \mid \text{spam})=0.05,\quad
P(\text{lottery} \mid \text{ham})=0.001
$$

$$
P(\text{spam} \mid \text{lottery}) = \frac{0.05 \times 0.3}{0.05 \times 0.3 + 0.001 \times 0.7} \approx 0.955 = 95.5\%
$$

たった1単語で確率が 30% から 95.5% へ。実際のスパムフィルタは数百の単語に同時にベイズを適用します。

---

# 5. ナイーブベイズ — 独立仮定

ナイーブベイズは、**すべての特徴がクラスのもとで条件付き独立**と仮定して、複数特徴に拡張します。

$$
P(\text{class} \mid f_1, \dots, f_n) \propto P(\text{class}) \prod_{i=1}^{n} P(f_i \mid \text{class})
$$

「ナイーブ（素朴）」なのはこの独立仮定です。実際には単語は独立でない（"New" と "York" は相関）が、
分類器はクラスを**順位付け**できればよいので、実用上は驚くほどうまく働きます。
分母は全クラス共通なので、分子（スコア）だけ比較して最大のクラスを選びます。

## ラプラススムージング

$P(f_i \mid \text{class})$ は訓練データの頻度で推定します（これが **MLE**）。
しかし、ある単語が訓練中に一度も現れないと確率0になり、積全体が0になってしまいます。
**ラプラススムージング**（全カウントに1を足す）で防ぎます。

$$
P(\text{word} \mid \text{class}) = \frac{\text{count}(\text{word}, \text{class}) + 1}{\text{total words in class} + |\text{vocabulary}|}
$$

---

# 6. MLE と MAP

- **MLE（最尤推定）**：$P(\text{data} \mid \text{params})$ を最大にするパラメータを選ぶ。事前分布なし。
- **MAP（最大事後確率）**：$P(\text{params} \mid \text{data})$ を最大にする。ベイズより $\propto P(\text{data} \mid \text{params})\,P(\text{params})$。

MAP は**パラメータ自体への事前分布**を加えます。「パラメータは小さいはず」と信じるなら、
大きな値を罰する事前分布として符号化します。**これは ML の L2 正則化と同一**です。
リッジ回帰の「リッジ」ペナルティは、文字どおり重みへのガウス事前分布なのです。

| 推定 | 最大化するもの | ML での対応 |
|---|---|---|
| MLE | $P(\text{data} \mid \text{params})$ | 正則化なしの学習 |
| MAP | $P(\text{data} \mid \text{params})\,P(\text{params})$ | L2 / L1 正則化 |

---

# 7. ベイジアン vs 頻度論

- **頻度論**：パラメータを固定の未知数とみなす。「この実験を何度も繰り返したら何が起こるか？」
- **ベイジアン**：パラメータを分布とみなす。「観測したことを踏まえ、パラメータについて何を信じるか？」

| 観点 | 頻度論 | ベイジアン |
|---|---|---|
| 出力 | 点推定 | 値の分布 |
| 不確かさ | 信頼区間（手続きについて） | 信用区間（パラメータについて） |
| 少データ | 過学習しうる | 事前分布が正則化として働く |
| 計算 | 速いことが多い | サンプリング（MCMC）が必要なことが多い |

本番 ML の多くは頻度論的（SGD・点推定）ですが、較正された不確かさが必要なとき
（医療判断、安全重視システム）やデータが乏しいとき（few-shot、コールドスタート）にベイズが光ります。

---

# 8. 共役事前分布

事前分布と事後分布が**同じ分布族**に属するとき、その事前分布を**共役**と呼びます。
これにより、数値積分なしで閉じた形の事後分布が得られます。

| 尤度 | 共役事前分布 | 事後分布 | 例 |
|---|---|---|---|
| ベルヌーイ | $\text{Beta}(a, b)$ | $\text{Beta}(a + 成功, b + 失敗)$ | コインの偏り推定 |
| 正規（既知分散） | $\text{Normal}(\mu_0, \sigma_0)$ | $\text{Normal}(\text{加重平均}, \text{より小さい分散})$ | センサー較正 |
| ポアソン | $\text{Gamma}(a, b)$ | $\text{Gamma}(a + \sum 件数, b + n)$ | 到着率のモデル化 |
| 多項 | $\text{Dirichlet}(\alpha)$ | $\text{Dirichlet}(\alpha + 件数)$ | トピックモデル |

最もよく使うのは**ベータ分布**。$\text{Beta}(a, b)$ は確率パラメータへの信念を表し、平均は $a/(a+b)$、
$a+b$ が大きいほど分布が尖る（確信が強い）。$\text{Beta}(1,1)$ は一様（意見なし）です。

---

# 9. 逐次ベイズ更新

ベイズ推論は本質的に逐次的です。**今日の事後分布が、明日の事前分布になります。**
これにより、過去の生データを保存せずに、増分的に学習できます。

コインが公平かを推定する例（更新規則は $\text{Beta}(a,b)$ に成功 $s$・失敗 $f$ で $\text{Beta}(a+s, b+f)$）。

```{=latex}
\begin{center}
\begin{tikzpicture}[>=Stealth, node distance=8mm and 16mm, every node/.style={font=\small}]
  \node (p0) [draw, rounded corners, align=center] {事前\\$\mathrm{Beta}(1,1)$\\平均 0.50};
  \node (p1) [draw, rounded corners, align=center, right=of p0] {事後1\\$\mathrm{Beta}(8,4)$\\平均 0.67};
  \node (p2) [draw, rounded corners, align=center, right=of p1] {事後2\\$\mathrm{Beta}(13,9)$\\平均 0.59};
  \draw[->] (p0) -- (p1) node[midway, above, font=\scriptsize]{7表 3裏};
  \draw[->] (p1) -- (p2) node[midway, above, font=\scriptsize]{+5表 5裏};
\end{tikzpicture}
\end{center}
```

観測の順序は関係ありません。全12表8裏を一度に $\text{Beta}(1,1)$ へ適用しても同じ $\text{Beta}(13,9)$。
**逐次更新とバッチ更新は数学的に等価**です。これがオンライン学習（Thompson サンプリング、
ストリーミング異常検知）の基礎になっています。

---

# 10. A/B テストはベイズ推論

ボタンの色 A（青）と B（緑）でクリック率を比較するとします。
両方 $\text{Beta}(1,1)$ から始め、データで更新します。

$$
A: \tfrac{50}{1000} \to \text{Beta}(51, 951),\ \text{平均}\ 0.051
\qquad
B: \tfrac{65}{1000} \to \text{Beta}(66, 936),\ \text{平均}\ 0.066
$$

**$P(B > A)$**（B の真のコンバージョン率が A より高い確率）をモンテカルロで求めます。
各分布から10万サンプル引き、$B > A$ となった割合を数えるだけ。
$P(B > A) > 0.95$ なら B を採用。頻度論と違い、「97%の確率で B が良い」と直接言え、
いつ結果を確認しても偽陽性率が膨らみません（peeking 問題がない）。

---

# Build It — 自分の手で作る

## ベイズの定理

```python
def bayes(prior, likelihood, false_positive_rate):
    evidence = likelihood * prior + false_positive_rate * (1 - prior)
    return likelihood * prior / evidence

print(bayes(prior=0.0001, likelihood=0.99, false_positive_rate=0.01))   # ≈ 0.0098
```

## ナイーブベイズ分類器（対数空間）

```python
import math
from collections import defaultdict

class NaiveBayes:
    def __init__(self, smoothing=1.0):
        self.smoothing = smoothing
        self.class_counts = defaultdict(int)
        self.word_counts = defaultdict(lambda: defaultdict(int))
        self.class_word_totals = defaultdict(int)
        self.vocab = set()

    def train(self, documents, labels):
        for doc, label in zip(documents, labels):
            self.class_counts[label] += 1
            for word in doc.lower().split():
                self.word_counts[label][word] += 1
                self.class_word_totals[label] += 1
                self.vocab.add(word)

    def predict(self, document):
        words = document.lower().split()
        total_docs = sum(self.class_counts.values())
        vocab_size = len(self.vocab)
        best_class, best_score = None, float("-inf")
        for cls in self.class_counts:
            score = math.log(self.class_counts[cls] / total_docs)   # log P(class)
            for word in words:
                count = self.word_counts[cls].get(word, 0)
                total = self.class_word_totals[cls]
                # ラプラススムージング + 対数空間（アンダーフロー回避）
                score += math.log((count + self.smoothing) / (total + self.smoothing * vocab_size))
            if score > best_score:
                best_score, best_class = score, cls
        return best_class
```

対数確率を足すことで、多数の小さな確率を掛けたときのアンダーフローを防ぎます
（数学的には積と等価）。

---

# Use It — scikit-learn

```python
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

vectorizer = CountVectorizer()
X_train = vectorizer.fit_transform(train_docs)
clf = MultinomialNB()                 # スムージング・対数確率を内部で処理
clf.fit(X_train, train_labels)
print(clf.predict(vectorizer.transform(["free money waiting for you"])))
```

同じアルゴリズムです。自作版が40行でやっていることを、ライブラリがやってくれます。

---

# AIとのつながり

| 概念 | どこで使われるか |
|---|---|
| 事前分布 = 正則化 | 重みへのガウス事前 = L2、ラプラス事前 = L1 |
| 事後分布 = 不確かさ | 較正された確率、ベイジアンニューラルネット |
| ベイズ更新 = オンライン学習 | Thompson サンプリング、増分推薦 |
| ナイーブベイズ | テキスト分類のベースライン、スパムフィルタ |
| 共役事前分布 | A/Bテスト、トピックモデル（Dirichlet） |

---

# 演習

1. 独立な検査（ともに99%正確、有病率1/10000）で2回連続陽性のとき $P(\text{病気})$ は？
   1回目の事後を2回目の事前に使え。
2. スムージング値 0.01, 0.1, 1.0, 10.0 でスパム分類器を動かし、上位単語確率の変化を見よ。
   smoothing=0 で ham にしか出ない単語があると何が起きるか。
3. メッセージ長（短/長）も特徴に加えるよう `NaiveBayes` を拡張せよ。
4. 10回中7表のデータに $\text{Beta}(2,2)$ 事前を使い、偏りの MAP 推定を計算し、MLE（7/10）と比較せよ。

---

# 用語集

| 用語 | よく言われる説明 | 本当の意味 |
|---|---|---|
| 事前確率 | 「最初の推測」 | 証拠を見る前の $P(\text{仮説})$。ML では正則化項 |
| 尤度 | 「データの当てはまり」 | $P(\text{証拠} \mid \text{仮説})$ |
| 事後確率 | 「更新した信念」 | $P(\text{仮説} \mid \text{証拠})$。事前×尤度を正規化 |
| 証拠 | 「正規化定数」 | 全仮説にわたる $P(\text{データ})$ |
| ナイーブベイズ | 「あの単純な分類器」 | 特徴がクラスのもとで独立と仮定。誤った仮定でもよく効く |
| ラプラススムージング | 「add-one 平滑化」 | 全特徴に小さなカウントを足し、確率0を防ぐ |
| MLE | 「頻度を使う」 | $P(\text{data} \mid \text{params})$ を最大化。事前なし |
| MAP | 「事前つき MLE」 | $P(\text{data} \mid \text{params})P(\text{params})$ を最大化。正則化と等価 |
| 対数確率 | 「対数空間で計算」 | アンダーフローを防ぐため $\log P$ を使う |
| 共役事前分布 | 「都合のよい事前」 | 事後が事前と同じ族。閉じた形で更新できる |

---

# さらに学ぶ

- [3Blue1Brown: Bayes' theorem](https://www.youtube.com/watch?v=HZGCoVF3YvM) — 医療検査の例による視覚的説明
- [Stanford CS229: Generative Learning Algorithms](https://cs229.stanford.edu/notes2022fall/cs229-notes2.pdf) — ナイーブベイズと識別モデルの関係
- [Think Bayes](https://greenteapress.com/wp/think-bayes/) — 無料の本。Python でベイズ統計
