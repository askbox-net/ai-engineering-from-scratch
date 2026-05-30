---
title: "ナイーブベイズ"
subtitle: "「ナイーブ」な仮定は間違っているのに、それでも機能する。そこが美しい"
author: "AI Engineering from Scratch — Phase 2 / Lesson 14"
lang: ja
---

# はじめに — 間違った仮定が、なぜか効く

テキストを分類したい。メールをスパム/非スパムに、レビューを肯定/否定に、サポートチケットをカテゴリに。
数千の特徴（単語ごとに1つ）と限られた訓練データ。

多くの分類器はここで詰まります。ロジスティック回帰は数千の重みを推定するのに十分なサンプルが必要。
決定木は単語1つで分割して過学習し、KNN は1万次元ではすべての点が等距離になり無意味。

**ナイーブベイズはこれを扱えます。** 数学的に間違った仮定（特徴がクラス条件下で独立）をしますが、
小さな訓練セットのテキスト分類で「賢い」モデルを上回ります。データを1回通すだけで学習し、数百万特徴にスケールします。

**間違った仮定がなぜ良い予測につながるかを理解することが、ML の基礎を教えてくれます：
最良のモデルは最も正しいモデルではなく、データに対して最良のバイアス・バリアンスバランスを持つモデル**です。

ゴールは次の4つです。

- Laplace スムージングつき Multinomial ナイーブベイズをテキスト分類のためにゼロから実装する
- ナイーブな独立性仮定が数学的に間違っているのに、実用上は正しいクラス順位を生む理由を説明する
- Multinomial・Bernoulli・Gaussian の各変種を比較し、特徴型に応じて選ぶ
- 高次元スパースデータでナイーブベイズをロジスティック回帰と比較評価する

---

# 1. ベイズの定理と独立性仮定

ベイズの定理は条件付き確率を反転させます。

$$
P(\text{class} \mid \text{features}) = \frac{P(\text{features} \mid \text{class})\,P(\text{class})}{P(\text{features})}
$$

$P(\text{features})$ は全クラスで同じなので比較時は無視できます。
**問題**：1万単語の語彙で同時確率 $P(w_1,\dots,w_n \mid \text{class})$ を直接推定するには $2^{10000}$ 通りが必要——不可能。

**ナイーブな仮定**：すべての特徴がクラス条件下で独立。

$$
P(w_1, \dots, w_n \mid \text{class}) = \prod_i P(w_i \mid \text{class})
$$

一つの不可能な同時分布の代わりに、$n$ 個の単純な単語別分布を推定するだけ——カウントだけで済みます。
仮定は明らかに間違いです（"machine" と "learning" は独立ではない）が、分類器に必要なのは**正しい順位**であり、独立性のもたらす系統誤差は全クラスに同様に影響するので順位は保たれます。

---

# 2. なぜ機能するのか

3つの理由：

1. **順位 > 較正**：分類が要るのは「正解クラスが最上位」だけ。$P(\text{spam}){=}0.999$ が真値0.7でも、スパムを正しく選びます。**正しい勝者**を選べればよく、正しい確率は要りません。
2. **高バイアス・低バリアンス**：独立性仮定は強い事前。モデルを大きく制約し過学習を防ぎます。データが少ないとき、わずかに誤りでも安定なモデルが、理論上正しいが大きく不安定なモデルに勝ちます。
3. **特徴の冗長性が相殺**：相関特徴は重複した証拠を与え、ナイーブベイズはそれを二重カウントしますが、**正しいクラスについて二重カウント**します。

加えて、**ナイーブベイズは極めて高速**——学習は頻度カウントの1パス、予測は行列積。100万文書を数秒で学習できます。

---

# 3. 計算例と単語確率プロファイル

2クラス（spam/ham）、語彙 {"free", "money", "meeting"}。
スパムでは "free" 80回・"money" 60回・"meeting" 10回（計150）、ハムでは 5/10/100（計115）。事前 $P(\text{spam}){=}0.4$。

Laplace スムージング（$\alpha{=}1$）で：

$$
P(\text{free}\mid\text{spam}) = \tfrac{80+1}{150+3} = 0.53, \quad
P(\text{money}\mid\text{spam}) = 0.40, \quad
P(\text{meeting}\mid\text{spam}) = 0.07
$$

$$
P(\text{free}\mid\text{ham}) = \tfrac{5+1}{115+3} = 0.05, \quad
P(\text{money}\mid\text{ham}) = 0.09, \quad
P(\text{meeting}\mid\text{ham}) = 0.86
$$

```{=latex}
\begin{center}
\begin{tikzpicture}[scale=1.0, font=\scriptsize]
  % --- スパム ---
  \begin{scope}
    \draw[->, gray!60] (0,0) -- (3.5,0);
    \draw[->, gray!60] (0,0) -- (0,2.4);
    \node at (1.5,2.3) {\textbf{spam}};
    \foreach \x/\h/\lab in {0.4/2.12/free, 1.4/1.60/money, 2.4/0.28/meeting} {
      \filldraw[red!70] (\x,0) rectangle ++(0.5,\h);
      \node[font=\tiny] at (\x+0.25,-0.3) {\lab};
    }
    \node[font=\tiny] at (-0.35,2.0) {0.5};
  \end{scope}
  % --- ハム ---
  \begin{scope}[xshift=4.5cm]
    \draw[->, gray!60] (0,0) -- (3.5,0);
    \draw[->, gray!60] (0,0) -- (0,2.4);
    \node at (1.5,2.3) {\textbf{ham}};
    \foreach \x/\h/\lab in {0.4/0.20/free, 1.4/0.36/money, 2.4/3.44/meeting} {
      \filldraw[blue!70] (\x,0) rectangle ++(0.5, {min(\h,2.2)});
      \node[font=\tiny] at (\x+0.25,-0.3) {\lab};
    }
  \end{scope}
  \node[font=\tiny, gray] at (4.5,-0.9) {クラスごとに単語の出現確率が大きく異なる → 分類の手がかり};
\end{tikzpicture}
\end{center}
```

新メール `{"free": 2, "money": 1, "meeting": 0}` の対数事後（meeting は不在で $0 \cdot \log P = 0$）：

$$
\log P(\text{spam}\mid \text{mail}) = \log 0.4 + 2\log 0.53 + \log 0.40 = -3.11
$$
$$
\log P(\text{ham}\mid \text{mail}) = \log 0.6 + 2\log 0.05 + \log 0.09 = -8.84
$$

**スパムが大差で勝ちます。** Multinomial NB では不在の単語は両方に0寄与（Bernoulli NB は不在を明示的に罰します）。

---

# 4. 3種類の変種と Laplace スムージング

| 変種 | 特徴型 | 用途 | 例 |
|---|---|---|---|
| Multinomial | カウント・頻度 | テキスト分類、bag-of-words | スパム、トピック分類 |
| Gaussian | 連続値 | 表データ、正規分布的特徴 | Iris、センサーデータ |
| Bernoulli | 二値 (0/1) | 短文、二値特徴 | SMS スパム |

**Laplace スムージング**：訓練に出ない単語が現れたら？ スムージングなしなら $P(w\mid c) = 0$ で全積が0になり、1単語が予測全体を破壊。

$$
P(w_i \mid c) = \frac{\text{count}(w_i, c) + \alpha}{\text{総単語数}(c) + \alpha \cdot |\text{vocab}|}
$$

$\alpha{=}1$ で全単語に最小確率を与える。**Bayes 的には単語分布への一様 Dirichlet 事前**と等価。
$\alpha$ が大きいほど分布が均一に近づきます。

**対数空間**：何百もの小確率の積はアンダーフローします。対数の和を使うと**予測は行列積**になります。

$$
\log P(c \mid \mathbf{x}) = \log P(c) + \sum_i x_i \log P(w_i \mid c) \quad \Rightarrow \quad \text{scores} = X \cdot \log P^\top + \log\pi
$$

これがナイーブベイズが速い理由——単層線形モデルと同じ演算です。

---

# 5. NB vs ロジスティック回帰

両方ともテキストの線形分類器ですが、**モデル化の対象が違います**。

| 観点 | ナイーブベイズ | ロジスティック回帰 |
|---|---|---|
| 種類 | 生成モデル（$P(X\mid Y)$ をモデル化） | 識別モデル（$P(Y\mid X)$ を直接） |
| 学習 | 頻度カウント | 損失関数を最適化 |
| 小データ | 強い事前で有利 | 重み推定に不足 |
| 大データ | 仮定の誤りが効く | 柔軟な境界で有利 |
| 速度 | 1パス、極速 | 反復最適化 |
| 較正 | 確率は較正されていない | より良い確率 |

**経験則**：まずナイーブベイズ。データが十分で頭打ちならロジスティック回帰へ。

---

# Build It — 自分の手で作る

## Multinomial NB（テキスト用）

```python
import numpy as np

class MultinomialNB:
    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        n_features = X.shape[1]
        self.class_log_prior_ = np.zeros(len(self.classes_))
        self.feature_log_prob_ = np.zeros((len(self.classes_), n_features))
        for i, c in enumerate(self.classes_):
            Xc = X[y == c]
            self.class_log_prior_[i] = np.log(len(Xc) / len(X))            # log P(c)
            counts = Xc.sum(axis=0) + self.alpha                            # Laplace
            self.feature_log_prob_[i] = np.log(counts / counts.sum())       # log P(w|c)
        return self

    def predict(self, X):
        log_scores = X @ self.feature_log_prob_.T + self.class_log_prior_   # 行列積！
        return self.classes_[np.argmax(log_scores, axis=1)]
```

予測が単一の行列積になっていることに注目してください——これが NB の高速さの源です。

## Gaussian NB（連続値用）

```python
class GaussianNB:
    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.means_ = np.zeros((len(self.classes_), X.shape[1]))
        self.vars_ = np.zeros_like(self.means_)
        self.priors_ = np.zeros(len(self.classes_))
        for i, c in enumerate(self.classes_):
            Xc = X[y == c]
            self.means_[i] = Xc.mean(axis=0)
            self.vars_[i] = Xc.var(axis=0) + 1e-9                          # 0分散防止
            self.priors_[i] = len(Xc) / len(X)
        return self

    def predict(self, X):
        # log P(x|c) = -0.5 Σ [(x-μ)²/σ² + log(2πσ²)]
        log_post = []
        for i in range(len(self.classes_)):
            ll = -0.5 * np.sum(np.log(2*np.pi*self.vars_[i])
                              + (X - self.means_[i])**2 / self.vars_[i], axis=1)
            log_post.append(np.log(self.priors_[i]) + ll)
        return self.classes_[np.argmax(np.array(log_post).T, axis=1)]
```

---

# Use It — scikit-learn

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB, BernoulliNB, GaussianNB
from sklearn.pipeline import Pipeline

# テキスト分類: TF-IDF + MultinomialNB は最強のベースライン
text_clf = Pipeline([("tfidf", TfidfVectorizer()),
                     ("clf", MultinomialNB(alpha=0.1))]).fit(train_texts, train_labels)

# 較正された確率が欲しいなら CalibratedClassifierCV で包む
from sklearn.calibration import CalibratedClassifierCV
calibrated = CalibratedClassifierCV(MultinomialNB(), cv=5, method="sigmoid")
```

**よくある落とし穴**：MultinomialNB は非負特徴のみ（負があれば Gaussian へ）、GaussianNB は0分散を 1e-9 で防ぐ、
クラス不均衡だと強すぎる事前が証拠を圧倒（`class_prior` で手動設定）、特徴スケーリングは不要。

---

# AIとのつながり

| 概念 | どこで使われるか |
|---|---|
| Multinomial NB + TF-IDF | テキスト分類の最強ベースライン |
| Bernoulli NB | 短文（SMS・チャット）、二値特徴 |
| Gaussian NB | 表データ、センサーデータ |
| Laplace スムージング | カウントベース推定一般、$n$-グラム言語モデル |
| 対数空間計算 | 数値安定性、確率の積を和に |
| 生成 vs 識別モデル | モデル設計の根本的選択 |

---

# 演習

1. テキストデータで MultinomialNB を $\alpha \in \{0.01, 0.1, 1, 10, 100\}$ で学習し、精度のピークを見よ。なぜ大 $\alpha$ で性能低下するか。
2. 明らかに相関した2単語（"machine" と "learning"）で $P(w_1\mid c)P(w_2\mid c)$ と $P(w_1, w_2 \mid c)$ を比較。独立性仮定はどれくらい間違っているか。
3. BernoulliNB を実装し、bag-of-words を二値化して MultinomialNB と比較。Bernoulli が勝つのはいつか。
4. NB とロジスティック回帰を訓練サイズ 100〜10000 でプロット。LR が追い越す点はどこか。
5. 生のメールテキストからのスパム分類器を構築（トークン化→語彙→bag-of-words→MultinomialNB）。精度ではなく適合率・再現率で評価する理由は？

---

# 用語集

| 用語 | よく言われる説明 | 本当の意味 |
|---|---|---|
| ナイーブベイズ | 「単純な確率的分類器」 | 特徴がクラス条件下で独立と仮定してベイズの定理を適用 |
| 条件付き独立 | 「特徴は互いに影響しない」 | $P(A,B\mid C) = P(A\mid C)P(B\mid C)$ |
| Laplace スムージング | 「+1 スムージング」 | 全特徴に小さなカウントを足し0確率の暴走を防ぐ |
| 事前 | 「データ前の信念」 | $P(\text{class})$。観測前のクラス確率 |
| 尤度 | 「データの当てはまり」 | $P(\text{features}\mid\text{class})$ |
| 事後 | 「データ後の信念」 | $P(\text{class}\mid\text{features})$ |
| 生成モデル | 「データ生成をモデル化」 | $P(X\mid Y)$ と $P(Y)$ を学習し、ベイズで $P(Y\mid X)$ |
| 識別モデル | 「決定境界をモデル化」 | $P(Y\mid X)$ を直接学習 |
| 対数確率 | 「アンダーフロー回避」 | 確率の積を対数の和に。NB の予測は行列積になる |

---

# さらに学ぶ

- [scikit-learn ナイーブベイズ](https://scikit-learn.org/stable/modules/naive_bayes.html) — 3変種の数学的詳細
- [McCallum & Nigam (1998): Multinomial vs Bernoulli for Text](https://www.cs.cmu.edu/~knigam/papers/multinomial-aaaiws98.pdf) — テキスト分類での古典比較
- [Rennie et al. (2003): Tackling the Poor Assumptions of NB Text Classifiers](https://people.csail.mit.edu/jrennie/papers/icml03-nb.pdf) — NB のテキスト向け改善
- [Ng & Jordan (2001): On Discriminative vs. Generative Classifiers](https://ai.stanford.edu/~ang/papers/nips01-discriminativegenerative.pdf) — NB が少データで LR より速く収束する証明
