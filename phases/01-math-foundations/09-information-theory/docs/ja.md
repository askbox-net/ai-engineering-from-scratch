---
title: "情報理論"
subtitle: "情報理論は「驚き」を測る。損失関数はその上に作られている"
author: "AI Engineering from Scratch — Phase 1 / Lesson 09"
lang: ja
---

# はじめに — 同じ考えの別の帽子

分類モデルを学習させるたびに `CrossEntropyLoss()` を呼びます。
言語モデルの論文には必ず「パープレキシティ」が出てきます。
VAE・蒸留・RLHF では KL ダイバージェンスを目にします。
これらはバラバラの概念ではありません。**すべて同じ考えが別の帽子をかぶっているだけ**です。

情報理論は、不確かさ・圧縮・予測を論じる言語を与えます。
クロード・シャノンが1948年に通信問題を解くために発明しました。
そして、ニューラルネットの学習もまた通信問題なのです——
モデルは、学習した重みというノイズの多い通信路を通して、正しいラベルを伝えようとしています。

ゴールは次の4つです。

- エントロピー・交差エントロピー・KL ダイバージェンスをゼロから計算し、その関係を説明する
- 交差エントロピー損失の最小化が対数尤度の最大化と等価である理由を導く
- 特徴と目的変数の相互情報量を計算し、特徴の重要度を順位付けする
- パープレキシティを「モデルが選ぶ実効的な語彙サイズ」として説明する

---

# 1. 情報量（驚き）

ありそうにないことが起こると、より多くの情報を運びます。コインが表？驚かない。宝くじ当選？大いに驚く。
確率 $p$ の事象の**情報量**は次のとおりです。

$$
I(x) = -\log p(x)
$$

底を2にすると **bit**、自然対数にすると **nat**。同じ考え、単位が違うだけです。

| 事象 | 確率 | 驚き（bit） |
|---|---|---|
| 公平なコインの表 | 0.5 | 1.0 |
| サイコロで6 | 0.167 | 2.58 |
| 1/1000 の事象 | 0.001 | 9.97 |
| 確実な事象 | 1.0 | 0.0 |

確実な事象の情報量はゼロ。起こると分かりきっているからです。

---

# 2. エントロピー（平均の驚き）

**エントロピー**は、分布のすべての結果にわたる驚きの期待値です。

$$
H(P) = -\sum_x p(x) \log p(x)
$$

公平なコインは二値変数で最大エントロピー（1 bit）。偏ったコイン（99%表）は低エントロピー（0.08 bit）——
何が起こるかほぼ分かっているので、各投げはほとんど情報を与えません。

$$
H(\text{公平}) = -(0.5\log_2 0.5 + 0.5\log_2 0.5) = 1.0,\qquad
H(\text{偏り}) = -(0.99\log_2 0.99 + 0.01\log_2 0.01) = 0.08
$$

エントロピーは分布の**還元できない不確かさ**を測ります。これより下には圧縮できません。

---

# 3. 交差エントロピー（毎日使う損失）

**交差エントロピー**は、分布 $P$ から来る事象を、分布 $Q$ で符号化したときの平均の驚きです。

$$
H(P, Q) = -\sum_x p(x) \log q(x)
$$

$P$ は真の分布（ラベル）、$Q$ はモデルの予測。$Q$ が $P$ に完全一致すれば交差エントロピーはエントロピーに等しく、
ズレがあるほど大きくなります。分類では $P$ はワンホット（正解クラスだけ確率1）なので、式は単純になります。

$$
H(P, Q) = -\log q(\text{正解クラス})
$$

これが分類の交差エントロピー損失のすべて——**正解クラスの予測確率を最大化せよ**、という意味です。

---

# 4. KL ダイバージェンス（分布間の距離）

**KL ダイバージェンス**は、$P$ の代わりに $Q$ を使うことで生じる「余分な驚き」を測ります。

$$
D_{\mathrm{KL}}(P \,\|\, Q) = \sum_x p(x) \log\frac{p(x)}{q(x)} = H(P, Q) - H(P)
$$

つまり**交差エントロピー = エントロピー + KL ダイバージェンス**。
学習中、真の分布のエントロピー $H(P)$ は定数なので、
**交差エントロピーの最小化は KL ダイバージェンスの最小化と同じ**——モデルの分布を真の分布へ押し寄せているのです。

KL は対称ではありません：$D_{\mathrm{KL}}(P\|Q) \neq D_{\mathrm{KL}}(Q\|P)$。真の距離計量ではないのです。

---

# 5. 相互情報量と条件付き・結合エントロピー

**相互情報量** $I(X;Y)$ は、一方の変数を知ることで他方についてどれだけ不確かさが減るかを測ります。

$$
I(X;Y) = H(X) - H(X \mid Y) = H(X) + H(Y) - H(X, Y)
= \sum_{x,y} p(x,y)\log\frac{p(x,y)}{p(x)p(y)}
$$

これらの関係は、2つの円が重なる**情報のベン図**で一目で分かります。

```{=latex}
\begin{center}
\begin{tikzpicture}[scale=1.0]
  \begin{scope}
    \clip (-0.7,0) circle (1.5);
    \fill[blue!18] (0.7,0) circle (1.5);
  \end{scope}
  \draw[thick, blue!70] (-0.7,0) circle (1.5);
  \draw[thick, red!70]  (0.7,0) circle (1.5);
  \node[blue!70!black] at (-1.8,1.35) {$H(X)$};
  \node[red!70!black]  at (1.8,1.35) {$H(Y)$};
  \node[font=\scriptsize] at (-1.45,0) {$H(X{\mid}Y)$};
  \node[font=\scriptsize] at (1.45,0)  {$H(Y{\mid}X)$};
  \node[font=\scriptsize] at (0,0) {$I(X;Y)$};
  \node[font=\scriptsize, gray] at (0,-1.95) {$H(X,Y) = H(X) + H(Y) - I(X;Y)$};
\end{tikzpicture}
\end{center}
```

主な関係式：

$$
H(X,Y) = H(X) + H(Y \mid X), \qquad
I(X;Y) = H(X) - H(X \mid Y) = I(Y;X)
$$

性質：$I(X;Y) \ge 0$（観測で情報を失うことはない）、$X, Y$ が独立なときに限り $I(X;Y)=0$、対称（KL と違う）。

## 特徴選択への応用

相関は線形関係しか捉えませんが、**相互情報量はあらゆる統計的依存**を捉えます。

| 手法 | 検出するもの | カテゴリ対応 |
|---|---|---|
| ピアソン相関 | 線形関係 | × |
| スピアマン相関 | 単調関係 | × |
| 相互情報量 | 任意の依存関係 | ○ |

各特徴 $X_i$ について $I(X_i; Y)$ を計算し、スコアで順位付けして上位 $k$ を残す——
これが原理的な特徴選択です。

---

# 6. ラベルスムージング

標準の分類は「ハードターゲット」$[0,0,1,0]$ を使います。**ラベルスムージング**はこれを柔らかくします。

$$
\text{soft} = (1-\epsilon)\cdot\text{hard} + \frac{\epsilon}{\text{クラス数}}
$$

$\epsilon=0.1$、4クラスなら $[0,0,1,0] \to [0.025, 0.025, 0.925, 0.025]$。
情報理論的には、ターゲット分布のエントロピーを上げています。ハードなワンホットはエントロピー0（不確かさなし）。
これにより、モデルがロジットを極端な値に追い込むのを防ぎ（正則化）、較正を改善します。

---

# 7. なぜ交差エントロピーが「分類の」損失なのか

3つの視点、同じ結論。

- **情報理論の視点**：真の分布の代わりにモデルの分布を使うことで「無駄にする bit 数」。最小化＝現実の最も効率的な符号化器になる。
- **最尤推定の視点**：$N$ 個の訓練データの負の対数尤度 $-\sum_i \log q(y_i)$ が、まさに交差エントロピー損失。最小化＝尤度の最大化。
- **勾配の視点**：ロジットに関する交差エントロピーの勾配は単純に $(\text{予測} - \text{真})$。きれいで安定。だから softmax と完璧に組み合わさる。

---

# 8. bit と nat、そしてパープレキシティ

違いは対数の底だけです。

$$
\log_2 \to \text{bit（情報理論の伝統）},\qquad
\log_e \to \text{nat（ML の慣習、PyTorch/TF の既定）}
$$

**パープレキシティ**は交差エントロピーの指数です。モデルが迷っている「実効的な選択肢の数」を表します。

$$
\text{Perplexity} = e^{H(P,Q)} \quad(\text{nat の場合})
$$

パープレキシティ50の言語モデルは、平均して「50個の候補から一様に選ぶ」のと同じくらい迷っています。
低いほど良い。GPT-2 は一般ベンチで約30、現代モデルは得意領域なら一桁です。

---

# Build It — 自分の手で作る

## 情報量とエントロピー

```python
import math

def information_content(p, base=2):
    return -math.log(p) / math.log(base)

def entropy(probs, base=2):
    return sum(p * information_content(p, base) for p in probs if p > 0)

print(entropy([0.5, 0.5]))        # 1.0 bit（公平なコイン）
print(entropy([0.99, 0.01]))      # ≈ 0.08 bit（偏ったコイン）
print(entropy([1/6] * 6))         # ≈ 2.585 bit（公平なサイコロ）
```

## 交差エントロピーと KL ダイバージェンス

```python
def cross_entropy(p, q, base=2):
    total = 0.0
    for pi, qi in zip(p, q):
        if pi > 0:
            if qi <= 0:
                return float('inf')
            total += pi * (-math.log(qi) / math.log(base))
    return total

def kl_divergence(p, q, base=2):
    return cross_entropy(p, q, base) - entropy(p, base)

true = [0.7, 0.2, 0.1]
good, bad = [0.6, 0.25, 0.15], [0.1, 0.1, 0.8]
print(kl_divergence(true, good))   # 小さい（良いモデル）
print(kl_divergence(true, bad))    # 大きい（悪いモデル）
```

## 交差エントロピー＝負の対数尤度（分類損失）

```python
def softmax(logits):
    m = max(logits)
    exps = [math.exp(z - m) for z in logits]
    total = sum(exps)
    return [e / total for e in exps]

def cross_entropy_loss(true_class, logits):
    return -math.log(softmax(logits)[true_class])

loss = cross_entropy_loss(0, [2.0, 1.0, 0.1])
print(f"loss = {loss:.4f} nats, perplexity = {math.exp(loss):.2f}")
```

## 相互情報量

```python
def mutual_information(joint, base=2):
    rows, cols = len(joint), len(joint[0])
    mx = [sum(joint[i][j] for j in range(cols)) for i in range(rows)]
    my = [sum(joint[i][j] for i in range(rows)) for j in range(cols)]
    mi = 0.0
    for i in range(rows):
        for j in range(cols):
            pxy = joint[i][j]
            if pxy > 0:
                mi += pxy * math.log(pxy / (mx[i] * my[j])) / math.log(base)
    return mi

print(mutual_information([[0.25, 0.25], [0.25, 0.25]]))   # ≈ 0（独立）
print(mutual_information([[0.45, 0.05], [0.05, 0.45]]))   # > 0（依存）
```

---

# Use It — NumPy

```python
import numpy as np

def np_entropy(p):
    p = np.asarray(p, float); m = p > 0
    return -(p[m] * np.log(p[m])).sum()

def np_kl(p, q):
    p, q = np.asarray(p, float), np.asarray(q, float); m = p > 0
    return -(p[m] * np.log(q[m])).sum() - np_entropy(p)

print(np_kl([0.7, 0.2, 0.1], [0.6, 0.25, 0.15]))   # nat 単位
```

`torch.nn.CrossEntropyLoss()` が内部でやっていることを、ゼロから作りました。
学習中に損失が下がるのは、モデルの予測分布が真の分布に近づき、無駄にする情報（nat）が減っているからです。

---

# AIとのつながり

| 概念 | どこで使われるか |
|---|---|
| 交差エントロピー | あらゆる分類モデルの損失 |
| KL ダイバージェンス | VAE、知識蒸留、RLHF、変分推論 |
| 相互情報量 | 特徴選択、表現学習（InfoNCE） |
| エントロピー | 決定木の分割基準、探索のボーナス |
| パープレキシティ | 言語モデルの評価指標 |
| ラベルスムージング | 分類の正則化・較正改善 |

---

# 演習

1. 英語アルファベット（26文字）のエントロピーを一様分布で計算し、実際の文字頻度でも推定せよ。どちらが高いか、なぜか。
2. 真クラス1のサンプルにロジット $[5.0, 2.0, 0.5]$。交差エントロピー損失を手計算し、関数で検証せよ。損失0にするロジットは？
3. KL が非対称であることを示せ。$P, Q$ を選び $D_{\mathrm{KL}}(P\|Q)$ と $D_{\mathrm{KL}}(Q\|P)$ を比較。
4. トークン予測の系列に対しパープレキシティを計算する関数を書け。

---

# 用語集

| 用語 | よく言われる説明 | 本当の意味 |
|---|---|---|
| 情報量 | 「驚き」 | 事象を符号化するのに必要な bit/nat 数 $-\log p$ |
| エントロピー | 「ランダムさ」 | 分布の全結果にわたる平均の驚き。還元できない不確かさ |
| 交差エントロピー | 「損失関数」 | 真の分布 $P$ の事象をモデル分布 $Q$ で符号化したときの平均の驚き |
| KL ダイバージェンス | 「分布間の距離」 | $Q$ を使うことで無駄にする bit。$H(P,Q)-H(P)$。非対称 |
| 相互情報量 | 「X と Y の関連度」 | $Y$ を知ることで減る $X$ の不確かさ。0なら独立 |
| パープレキシティ | 「モデルの迷い度」 | 交差エントロピーの指数。各ステップで選ぶ実効的な語彙サイズ |
| bit / nat | 「シャノン/ML の単位」 | 底2 = bit、自然対数 = nat（PyTorch 既定） |
| 負の対数尤度 | 「NLL 損失」 | ワンホットラベルでは交差エントロピーと同一 |

---

# さらに学ぶ

- [Shannon 1948: A Mathematical Theory of Communication](https://people.math.harvard.edu/~ctm/home/text/others/shannon/entropy/entropy.pdf) — 原論文、今も読める
- [Visual Information Theory (Chris Olah)](https://colah.github.io/posts/2015-09-Visual-Information/) — エントロピーと KL の最良の視覚的説明
- [PyTorch CrossEntropyLoss docs](https://pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html) — フレームワークの実装
