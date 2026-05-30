---
title: "確率と分布"
subtitle: "確率とは、AIが「不確かさ」を表現するために使う言語である"
author: "AI Engineering from Scratch — Phase 1 / Lesson 06"
lang: ja
---

# はじめに — なぜ確率なのか

分類器は `[0.03, 0.91, 0.06]` を出力します。言語モデルは5万個の候補から次の単語を選びます。
拡散モデルは学習した分布からサンプリングして画像を生成します。これらはすべて**確率の実践**です。

モデルの予測はどれも**確率分布**です。損失関数はどれも「予測分布が真の分布からどれだけ離れているか」を測ります。
学習の各ステップは、一方の分布をもう一方に近づけるようパラメータを調整します。
確率なしでは、ML 論文を1本も読めず、モデルを1つもデバッグできず、
学習損失がなぜ NaN になるのかも理解できません。

ゴールは次の4つです。

- ベルヌーイ・カテゴリカル・ポアソン・一様・正規分布の PMF/PDF をゼロから実装する
- 期待値・分散を計算し、中心極限定理でなぜガウス分布が支配的かを説明する
- 数値安定化トリック（最大ロジットを引く）つきの softmax・log-softmax を作る
- ロジットから交差エントロピー損失を計算し、負の対数尤度と結びつける

---

# 1. 事象・標本空間・確率の公理

**標本空間** $S$ は起こりうるすべての結果の集合、**事象**はその部分集合です。
確率は事象を $0$ から $1$ の数に対応させます。

$$
\text{コイン投げ: } S=\{H, T\},\ P(H)=P(T)=0.5
\qquad
\text{サイコロ: } P(\text{偶数})=P(\{2,4,6\})=\tfrac{3}{6}=0.5
$$

確率はたった3つの公理で定義されます。

1. 任意の事象 $A$ について $P(A) \ge 0$
2. $P(S) = 1$（何かは必ず起こる）
3. $A, B$ が同時に起こりえないとき $P(A \cup B) = P(A) + P(B)$

ベイズの定理も期待値も分布も、すべてこの3つから導かれます。

---

# 2. 条件付き確率と独立

$P(A \mid B)$ は「$B$ が起きたという条件のもとでの $A$ の確率」です。

$$
P(A \mid B) = \frac{P(A \cap B)}{P(B)}
$$

例：トランプで $P(\text{キング} \mid \text{絵札}) = \dfrac{4/52}{12/52} = \dfrac{4}{12} = \dfrac{1}{3}$。

2つの事象が**独立**とは、一方を知っても他方について何も分からないことです。

$$
P(A \mid B) = P(A) \;\Longleftrightarrow\; P(A \cap B) = P(A)\,P(B)
$$

コイン投げは独立、引いたカードを戻さない抽出は独立ではありません。

---

# 3. PMF と PDF

**離散**確率変数は**確率質量関数（PMF）**を持ちます。各結果に具体的な確率が割り当てられ、直接読み取れます。

$$
\text{公平なサイコロ: } P(X=k)=\tfrac{1}{6}\ (k=1,\dots,6),\qquad \sum_k P(X=k)=1
$$

**連続**確率変数は**確率密度関数（PDF）**を持ちます。**1点での密度は確率ではありません**。
確率は密度を区間で積分して得られます。

$$
P(a \le X \le b) = \int_a^b f(x)\,dx, \qquad \int_{-\infty}^{\infty} f(x)\,dx = 1
$$

密度 $f(x)$ は $1$ を超えることもあります（確率ではないので）。
この区別は ML で重要です：分類の出力は PMF（離散の選択）、VAE の潜在空間は PDF（連続）です。

---

# 4. よく使う分布

| 分布 | PMF / PDF | 平均 / 分散 | ML での用途 |
|---|---|---|---|
| ベルヌーイ | $P(X{=}1){=}p,\ P(X{=}0){=}1{-}p$ | $p$ / $p(1-p)$ | 二値分類 |
| カテゴリカル | $P(X{=}i){=}p_i,\ \sum p_i{=}1$ | — | 多クラス分類（softmax 出力） |
| 一様（離散） | $P(X{=}k){=}1/n$ | — | ランダム初期化 |
| 正規（ガウス） | $\dfrac{1}{\sqrt{2\pi\sigma^2}}e^{-(x-\mu)^2/2\sigma^2}$ | $\mu$ / $\sigma^2$ | 重み初期化、ノイズ |
| ポアソン | $\dfrac{\lambda^k e^{-\lambda}}{k!}$ | $\lambda$ / $\lambda$ | 稀な事象の件数 |

正規分布（ベル曲線）は特に重要です。標準正規（$\mu=0,\sigma=1$）では、
データの $68\%$ が $\pm1\sigma$、$95\%$ が $\pm2\sigma$、$99.7\%$ が $\pm3\sigma$ に収まります。

```{=latex}
\begin{center}
\begin{tikzpicture}[>=Stealth, scale=1.0]
  \draw[->, gray!60] (-3.6,0) -- (3.8,0) node[right]{$x$};
  \draw[->, gray!60] (0,-0.2) -- (0,1.8) node[above]{$f(x)$};
  % ガウス曲線 f(x)=exp(-x^2/2)/sqrt(2pi) を 4倍スケールで表示
  \draw[thick, blue, domain=-3.4:3.4, samples=80]
    plot (\x, {4*exp(-\x*\x/2)/sqrt(2*pi)});
  % ±1σ, ±2σ, ±3σ の目盛
  \foreach \s/\lab in {-3/-3\sigma, -2/-2\sigma, -1/-1\sigma, 1/1\sigma, 2/2\sigma, 3/3\sigma}
    \draw[gray!50] (\s,0.05) -- (\s,-0.05) node[below, font=\scriptsize]{$\lab$};
  \draw[gray!50] (0,0.05) -- (0,-0.05) node[below, font=\scriptsize]{$\mu$};
  \node[blue] at (2.6,1.2) {$\mathcal{N}(\mu,\sigma^2)$};
  \node[font=\scriptsize] at (0,0.9) {68\%};
\end{tikzpicture}
\end{center}
```

---

# 5. 期待値と分散

**期待値**は確率で重み付けした平均、**分散**は平均まわりの広がりです。

$$
\mathbb{E}[X] = \sum_i x_i\,P(X=x_i)
\quad\text{または}\quad
\int x\,f(x)\,dx
$$

$$
\mathrm{Var}(X) = \mathbb{E}\bigl[(X-\mathbb{E}[X])^2\bigr] = \mathbb{E}[X^2] - (\mathbb{E}[X])^2,
\qquad
\sigma = \sqrt{\mathrm{Var}(X)}
$$

ML では、期待値は損失関数（データ分布上の平均損失）として現れます。
分散はモデルの安定性を表し、勾配の分散が大きいと学習がノイジーになります。

---

# 6. 同時分布と周辺分布

**同時分布** $P(X, Y)$ は2つの確率変数をまとめて記述します。
表の行・列の合計が**周辺分布**です（もう一方の変数を足し合わせて消す）。

$$
P(X=x) = \sum_y P(X=x,\, Y=y)
$$

| | $Y{=}0$（傘なし） | $Y{=}1$（傘あり） | 周辺 $P(X)$ |
|---|---|---|---|
| $X{=}0$（晴れ） | 0.40 | 0.10 | 0.50 |
| $X{=}1$（雨） | 0.05 | 0.45 | 0.50 |
| **周辺 $P(Y)$** | 0.45 | 0.55 | 1.00 |

---

# 7. なぜ正規分布はどこにでも現れるのか

**中心極限定理（CLT）**：多数の独立な確率変数の和（または平均）は、
元の分布が何であれ、正規分布に収束します。

$$
\text{1個のサイコロ: 一様（平ら）}\ \to\
\text{2個の平均: 三角形}\ \to\
\text{30個の平均: ほぼ完全なベル曲線}
$$

だから——測定誤差はほぼ正規（多数の小さな独立要因の和）、
ニューラルネットの重み初期化は正規分布を使い、
SGD の勾配ノイズはほぼ正規（多数のサンプル勾配の和）になります。
正規分布は、平均と分散を固定したときの**最大エントロピー分布**でもあります。

---

# 8. 対数確率

生の確率は数値問題を起こします。小さな確率を多数掛けると、すぐに $0$ にアンダーフローします。

$$
P(\text{文}) = P(w_1)P(w_2)\cdots P(w_n) = 0.01 \times 0.003 \times \cdots \to 0
$$

**対数確率**がこれを解決します。掛け算が足し算になります。

$$
\log P(\text{文}) = \sum_i \log P(w_i) = -4.6 + (-5.8) + \cdots \to \text{有限の値}
$$

規則：$\log(ab)=\log a + \log b$、対数確率は常に $\le 0$（$0 < P \le 1$ なので）、
より負なほど起こりにくい。**交差エントロピー損失は、正解クラスの負の対数確率**です。

---

# 9. softmax — スコアを確率分布に変える

ニューラルネットは生のスコア（**ロジット**）を出力します。softmax がそれを正しい確率分布に変えます。

$$
\mathrm{softmax}(z_i) = \frac{e^{z_i}}{\sum_j e^{z_j}}
$$

性質：すべて $(0,1)$ に入る、総和が $1$、入力の大小順を保つ、$\exp$ がロジット間の差を強調する。

## 数値安定化トリック

指数を取る前に**最大ロジットを引く**と、オーバーフローを防げます（結果は同じ）。

$$
z = [100, 101, 102] \;\to\; e^{102}\ \text{でオーバーフロー}
$$
$$
z - \max(z) = [-2, -1, 0] \;\to\; e^{0}=1\ \text{（安全、同じ結果）}
$$

log-softmax は softmax と log を組み合わせて安定化します。PyTorch は交差エントロピー損失で内部的にこれを使います。

$$
\text{交差エントロピー} = -\log\bigl(\mathrm{softmax}(z)_{\text{正解}}\bigr) = -\Bigl(z_{\text{正解}} - \log\textstyle\sum_j e^{z_j}\Bigr)
$$

---

# Build It — 自分の手で作る

## PMF / PDF

```python
import math

def normal_pdf(x, mu, sigma):
    coeff = 1.0 / (sigma * math.sqrt(2 * math.pi))
    return coeff * math.exp(-0.5 * ((x - mu) / sigma) ** 2)

def poisson_pmf(k, lam):
    fact = 1
    for i in range(2, k + 1):
        fact *= i
    return (lam ** k) * math.exp(-lam) / fact
```

## 期待値と分散

```python
def expected_value(values, probs):
    return sum(v * p for v, p in zip(values, probs))

def variance(values, probs):
    mu = expected_value(values, probs)
    return sum(p * (v - mu) ** 2 for v, p in zip(values, probs))

die_values, die_probs = [1, 2, 3, 4, 5, 6], [1/6] * 6
print(expected_value(die_values, die_probs))   # 3.5
print(variance(die_values, die_probs))         # ≈ 2.9167
```

## softmax・log-softmax・交差エントロピー（数値安定版）

```python
def softmax(logits):
    m = max(logits)                              # 最大ロジットを引く
    exps = [math.exp(z - m) for z in logits]
    total = sum(exps)
    return [e / total for e in exps]

def log_softmax(logits):
    m = max(logits)
    log_sum_exp = m + math.log(sum(math.exp(z - m) for z in logits))
    return [z - log_sum_exp for z in logits]

def cross_entropy_loss(logits, target_index):
    return -log_softmax(logits)[target_index]

print(softmax([2.0, 1.0, 0.1]))                  # ≈ [0.659, 0.242, 0.099]
print(cross_entropy_loss([2.0, 1.0, 0.1], 0))    # ≈ 0.417
```

## 正規分布からのサンプリング（Box-Muller 法）

```python
import random

def sample_normal(mu, sigma):
    u1, u2 = random.random(), random.random()
    z = math.sqrt(-2 * math.log(u1)) * math.cos(2 * math.pi * u2)
    return mu + sigma * z
```

---

# Use It — NumPy / SciPy

```python
import numpy as np
from scipy import stats
from scipy.special import softmax, log_softmax

normal = stats.norm(loc=0, scale=1)
samples = normal.rvs(size=10000)
print(np.mean(samples), np.std(samples))         # ≈ 0, ≈ 1
print(normal.cdf(1.96))                           # ≈ 0.975

logits = np.array([2.0, 1.0, 0.1])
print(softmax(logits))                            # ライブラリ版
print(log_softmax(logits))
```

ゼロから作ったので、ライブラリ呼び出しが何をしているか分かるようになりました。

---

# AIとのつながり

| 概念 | どこで使われるか |
|---|---|
| カテゴリカル分布 / softmax | 多クラス分類、言語モデルの次トークン予測 |
| 交差エントロピー | 分類の標準的な損失関数 |
| 正規分布 / CLT | 重み初期化、VAE、拡散モデル、勾配ノイズ |
| 期待値 | 損失関数、強化学習のリターン |
| 対数確率 | 系列の尤度、数値安定性、ビームサーチ |
| サンプリング | ドロップアウト、データ拡張、生成（言語・拡散） |

---

# 演習

1. 指数分布の逆変換サンプリングを実装し、1万個サンプリングしてヒストグラムを真の PDF と比較せよ。
2. イカサマな2個のサイコロの同時分布表を作り、周辺分布を計算して独立かどうか調べよ。
3. 5クラス分類でロジット $[2.0, 0.5, -1.0, 3.0, 0.1]$、正解がインデックス3のときの交差エントロピー損失を計算し、
   PyTorch の `nn.CrossEntropyLoss` と照合せよ。
4. 対数確率のリストを受け取り、合計対数確率と等価な生の確率を返す関数を書け。
   各単語の確率が $0.01$ の50単語の文で試せ。

---

# 用語集

| 用語 | よく言われる説明 | 本当の意味 |
|---|---|---|
| 標本空間 | 「すべての可能性」 | 実験の起こりうる全結果の集合 $S$ |
| PMF | 「確率関数」 | 各離散結果の正確な確率を与え、総和が1になる関数 |
| PDF | 「確率曲線」 | 連続変数の密度関数。区間で積分すると確率になる |
| 条件付き確率 | 「何かを前提にした確率」 | $P(A\mid B)=P(A\cap B)/P(B)$。ベイズの基礎 |
| 独立 | 「互いに影響しない」 | $P(A\cap B)=P(A)P(B)$。一方を知っても他方は不変 |
| 期待値 | 「平均」 | 確率で重み付けした全結果の和。損失関数は期待値 |
| 分散 | 「広がり具合」 | 平均からの二乗偏差の期待値。大→ノイジー |
| 正規分布 | 「ベル曲線」 | CLT のためにどこにでも現れる釣鐘型分布 |
| 中心極限定理 | 「平均は正規になる」 | 多数の独立サンプルの平均は、元の分布に関わらず正規に収束 |
| 同時分布 | 「2変数を一緒に」 | $P(X,Y)$。X と Y の全組み合わせの確率 |
| 周辺分布 | 「他の変数を足し消す」 | $P(X)=\sum_y P(X,Y)$ |
| 対数確率 | 「確率の対数」 | 積を和に変え、長い系列でのアンダーフローを防ぐ |
| softmax | 「スコアを確率に」 | ロジットを正しい確率分布へ写す |
| 交差エントロピー | 「損失関数」 | $-\sum p_{\text{真}}\log p_{\text{予測}}$。分布の違いを測る。小さいほど良い |
| ロジット | 「生のモデル出力」 | softmax 前の未正規化スコア |
| サンプリング | 「ランダムに値を引く」 | 分布に従って値を生成。モデルが出力を作る方法 |

---

# さらに学ぶ

- [3Blue1Brown: But what is the Central Limit Theorem?](https://www.youtube.com/watch?v=zeJD6dqJ5lo) — 平均が正規になる理由の視覚的証明
- [Stanford CS229 Probability Review](https://cs229.stanford.edu/section/cs229-prob.pdf) — 簡潔なリファレンス
- [The Log-Sum-Exp Trick](https://gregorygundersen.com/blog/2020/02/09/log-sum-exp/) — 数値安定性がなぜ重要か
