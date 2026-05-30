---
title: "最適化"
subtitle: "ニューラルネットの学習とは、谷の底を見つけること、ただそれだけだ"
author: "AI Engineering from Scratch — Phase 1 / Lesson 08"
lang: ja
---

# はじめに — 谷を下る戦略

損失関数があります。モデルがどれだけ間違っているかを教えてくれます。
勾配があります。どちらへ動かすと損失が悪化するかを教えてくれます。
あとは**坂を下る戦略**が必要です。

素朴な方法は単純です。勾配の逆方向へ動き、ステップを**学習率**という数で調整し、繰り返す。
これが勾配降下法で、ちゃんと動きます。ただし注意つきです。
学習率が大きすぎれば谷を飛び越えて壁の間で跳ね回り、小さすぎれば何千歩もかけて這い進む。
鞍点に当たれば、最小に達していないのに止まってしまう。

ディープラーニングのあらゆるオプティマイザは、同じ問いへの答えです——
**どうすれば、より速く確実に谷の底へ到達できるか？**

ゴールは次の4つです。

- バニラ勾配降下・モメンタム付き SGD・Adam をゼロから実装する
- ロゼンブロック関数で収束を比較し、Adam が重みごとに学習率を適応させる理由を説明する
- 凸と非凸の損失地形を区別し、高次元での鞍点の役割を説明する
- 学習率スケジュール（ステップ減衰、コサインアニーリング、ウォームアップ）を設定する

---

# 1. 最適化とは

最適化とは、関数を最小（または最大）にする入力値を見つけることです。
ML では、関数は**損失**、入力は**モデルの重み**。**学習＝最適化**です。

$$
\min_{w} L(w) \qquad (L: \text{損失関数},\ w: \text{重み（数百万個ありうる）})
$$

---

# 2. 勾配降下法（バニラ）

最も単純なオプティマイザ。損失の各重みに関する勾配を計算し、重みを勾配の逆方向へ、
学習率で調整して動かす。

$$
w \leftarrow w - \eta\,\nabla L(w)
$$

これがアルゴリズムのすべて。たった1行です。

---

# 3. 学習率 — 最重要のハイパーパラメータ

学習率 $\eta$ はステップの大きさを決め、収束のすべてを左右します。

| 学習率 | 挙動 |
|---|---|
| 大きすぎる（例 $\eta=1.0$） | 谷を飛び越えて発散、壁の間で跳ね回る |
| 小さすぎる（例 $\eta=0.0001$） | 1歩が小さすぎ、1万歩かけて這い進む |
| ちょうどよい（例 $\eta=0.01$） | 約100歩で収束 |

正しい学習率の公式はありません。実験で見つけます。
よくある出発点：Adam なら 0.001、モメンタム付き SGD なら 0.01。

---

# 4. バッチ vs SGD vs ミニバッチ

| 種類 | バッチサイズ | 勾配の質 | 1歩の速さ | ノイズ |
|---|---|---|---|---|
| バッチ勾配降下 | データ全体 | 正確 | 遅い | なし |
| SGD（確率的） | 1サンプル | 非常にノイジー | 速い | 高い |
| ミニバッチ | 32〜256 | 良い推定 | バランス | 中程度 |

実際に皆が使うのは**ミニバッチ**です。SGD やミニバッチのノイズはバグではありません——
浅い局所最小や鞍点から脱出するのを助けます。

---

# 5. モメンタム — 坂を転がるボール

バニラ勾配降下は現在の勾配しか見ません。勾配がジグザグする（細長い谷でよくある）と進みが遅い。
**モメンタム**は過去の勾配を**速度**項に蓄えて、これを解決します。

$$
v \leftarrow \beta v + \nabla L, \qquad w \leftarrow w - \eta\,v
$$

比喩は「坂を転がるボール」。デコボコのたびに止まって再出発せず、
一貫した方向に速度をため、振動を抑えます。$\beta$（通常 0.9）が履歴をどれだけ保つかを決めます。

```{=latex}
\begin{center}
\begin{tikzpicture}[>=Stealth, scale=0.95]
  % 左: モメンタムなし（ジグザグ）
  \begin{scope}
    \draw[gray!40] (0,0) ellipse (1.2 and 0.5);
    \draw[gray!40] (0,0) ellipse (0.7 and 0.3);
    \filldraw[black] (0,0) circle (1pt);
    \draw[->, thick, red] (-1.1,0.4) -- (0.5,-0.25) -- (-0.4,0.18) -- (0.25,-0.12) -- (0,0);
    \node[font=\small] at (0,-0.95) {モメンタムなし（ジグザグ）};
  \end{scope}
  % 右: モメンタムあり（滑らか）
  \begin{scope}[xshift=4cm]
    \draw[gray!40] (0,0) ellipse (1.2 and 0.5);
    \draw[gray!40] (0,0) ellipse (0.7 and 0.3);
    \filldraw[black] (0,0) circle (1pt);
    \draw[->, thick, blue] (-1.1,0.4) .. controls (-0.3,0.1) and (-0.1,-0.05) .. (0,0);
    \node[font=\small] at (0,-0.95) {モメンタムあり（滑らか）};
  \end{scope}
\end{tikzpicture}
\end{center}
```

---

# 6. Adam — 適応的な学習率

重みごとに必要な学習率は違います。めったに大きな勾配を受けない重みは、いざというとき大きく動くべき。
常に巨大な勾配を受ける重みは小さく動くべき。**Adam（Adaptive Moment Estimation）**は重みごとに2つを追跡します。

- **1次モーメント** $m$：勾配の移動平均（モメンタムのよう）
- **2次モーメント** $v$：勾配の二乗の移動平均（勾配の大きさ）

$$
\begin{aligned}
m &\leftarrow \beta_1 m + (1-\beta_1)\,g, &\quad \hat{m} &= \frac{m}{1-\beta_1^t} \\
v &\leftarrow \beta_2 v + (1-\beta_2)\,g^2, &\quad \hat{v} &= \frac{v}{1-\beta_2^t}
\end{aligned}
\qquad
w \leftarrow w - \eta\,\frac{\hat{m}}{\sqrt{\hat{v}} + \epsilon}
$$

鍵は $\sqrt{\hat{v}}$ での割り算です。勾配が大きい重みは大きな数で割られ（実効ステップ小）、
小さい重みは小さな数で割られる（実効ステップ大）。**各重みが自分専用の学習率を得ます。**
$\hat{m}, \hat{v}$ の補正は、$m, v$ を0で初期化したことの偏りを序盤で打ち消します。
既定値 $\eta=0.001,\ \beta_1=0.9,\ \beta_2=0.999,\ \epsilon=10^{-8}$ は多くの問題でうまく働きます。

---

# 7. 学習率スケジュール

固定学習率は妥協です。序盤は大きく進み、終盤は小さく微調整したい。

| スケジュール | 式 | 用途 |
|---|---|---|
| ステップ減衰 | $N$ エポックごとに $\eta \mathrel{*}= \text{factor}$ | 単純、手動制御 |
| 指数減衰 | $\eta = \eta_0 \cdot \text{decay}^t$ | 滑らかな減少 |
| コサインアニーリング | $\eta_{\min} + \tfrac12(\eta_{\max}-\eta_{\min})(1+\cos\tfrac{\pi t}{T})$ | Transformer、現代的学習 |
| ウォームアップ+減衰 | 線形に上げてから減衰 | 大規模モデル、序盤の不安定を防ぐ |

---

# 8. 凸 vs 非凸

**凸関数**は最小が1つだけ。勾配降下は必ずそこへ到達します（$f(x)=x^2$ は凸）。
**ニューラルネットの損失は非凸**で、多数の局所最小・鞍点・平坦領域を持ちます。

```{=latex}
\begin{center}
\begin{tikzpicture}[>=Stealth, scale=0.9]
  % 凸
  \begin{scope}
    \draw[->, gray!60] (-1.8,0) -- (1.9,0) node[right, font=\scriptsize]{$w$};
    \draw[->, gray!60] (0,-0.3) -- (0,2.2);
    \draw[thick, blue, domain=-1.5:1.5, samples=40] plot (\x, {0.8*\x*\x});
    \filldraw[black] (0,0) circle (1.2pt);
    \node[font=\small] at (0,-0.6) {凸: 谷は1つ};
  \end{scope}
  % 非凸
  \begin{scope}[xshift=5cm]
    \draw[->, gray!60] (-2.2,0) -- (2.3,0) node[right, font=\scriptsize]{$w$};
    \draw[->, gray!60] (0,-0.3) -- (0,2.2);
    \draw[thick, red, domain=-2:2, samples=80]
      plot (\x, {0.35*\x*\x + 0.6*sin(deg(3.2*\x)) + 0.6});
    \node[font=\small] at (0,-0.6) {非凸: 谷が複数・鞍点};
  \end{scope}
\end{tikzpicture}
\end{center}
```

高次元のニューラルネットでは局所最小はめったに問題になりません（多くは大域最小に近い損失値）。
真の障害は**鞍点**（ある方向には最小、別の方向には最大）。モメンタムとミニバッチのノイズが脱出を助けます。
なお、**鋭い最小は汎化が悪く、平坦な最小は汎化が良い**——
これがモメンタム付き SGD が最終精度で Adam を上回ることがある理由です（ノイズが鋭い最小を避ける）。

---

# Build It — オプティマイザを自分の手で作る

## テスト関数（ロゼンブロック）

最小は $(1,1)$ で、細く曲がった谷の中にあります。「見つけやすいが、たどりにくい」古典的ベンチマークです。

$$
f(x, y) = (1 - x)^2 + 100\,(y - x^2)^2
$$

```python
def rosenbrock(params):
    x, y = params
    return (1 - x) ** 2 + 100 * (y - x ** 2) ** 2

def rosenbrock_gradient(params):
    x, y = params
    return [-2 * (1 - x) + 200 * (y - x ** 2) * (-2 * x),
            200 * (y - x ** 2)]
```

## 3つのオプティマイザ

```python
class GradientDescent:
    def __init__(self, lr=0.001):
        self.lr = lr
    def step(self, params, grads):
        return [p - self.lr * g for p, g in zip(params, grads)]

class SGDMomentum:
    def __init__(self, lr=0.001, momentum=0.9):
        self.lr, self.momentum, self.velocity = lr, momentum, None
    def step(self, params, grads):
        if self.velocity is None:
            self.velocity = [0.0] * len(params)
        self.velocity = [self.momentum * v + g for v, g in zip(self.velocity, grads)]
        return [p - self.lr * v for p, v in zip(params, self.velocity)]

class Adam:
    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8):
        self.lr, self.beta1, self.beta2, self.epsilon = lr, beta1, beta2, epsilon
        self.m, self.v, self.t = None, None, 0
    def step(self, params, grads):
        if self.m is None:
            self.m = [0.0] * len(params)
            self.v = [0.0] * len(params)
        self.t += 1
        self.m = [self.beta1 * m + (1 - self.beta1) * g for m, g in zip(self.m, grads)]
        self.v = [self.beta2 * v + (1 - self.beta2) * g ** 2 for v, g in zip(self.v, grads)]
        m_hat = [m / (1 - self.beta1 ** self.t) for m in self.m]   # 偏り補正
        v_hat = [v / (1 - self.beta2 ** self.t) for v in self.v]
        return [p - self.lr * mh / (vh ** 0.5 + self.epsilon)
                for p, mh, vh in zip(params, m_hat, v_hat)]
```

## 実行して比較

```python
def optimize(optimizer, grad_func, start, steps=5000):
    params = list(start)
    for _ in range(steps):
        params = optimizer.step(params, grad_func(params))
    return params

start = [-1.0, 1.0]
for name, opt in [("GD", GradientDescent(0.0005)),
                  ("SGD+M", SGDMomentum(0.0001, 0.9)),
                  ("Adam", Adam(0.01))]:
    final = optimize(opt, rosenbrock_gradient, start)
    print(f"{name:6s} -> ({final[0]:.4f}, {final[1]:.4f}), loss={rosenbrock(final):.6f}")
```

Adam が最速で収束し、SGD+モメンタムは滑らかな経路をたどり、バニラ GD は細い谷をゆっくり進みます。

---

# Use It — PyTorch

```python
import torch

model = torch.nn.Linear(784, 10)
sgd   = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
adam  = torch.optim.Adam(model.parameters(), lr=0.001)
adamw = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(adam, T_max=100)
```

経験則：

- まず **Adam（lr=0.001）**。多くの問題で調整なしに動く。
- 最終精度を追い込みたいなら **モメンタム付き SGD（lr=0.01, momentum=0.9）**。
- Transformer には **AdamW**（重み減衰を分離した Adam）。
- 数エポックを超える学習では必ず学習率スケジュールを使う。
- 不安定なら学習率を下げ、遅すぎるなら上げる。

---

# AIとのつながり

ここで作ったオプティマイザは、Phase 3 でニューラルネットをゼロから学習させるときに再登場します。

| 概念 | どこで使われるか |
|---|---|
| 勾配降下 | あらゆるモデルの学習の核 |
| モメンタム | 細長い谷の高速化、振動の抑制 |
| Adam / AdamW | ディープラーニング・Transformer の既定 |
| 学習率スケジュール | 大規模学習の安定化 |
| 鞍点・損失地形 | 高次元最適化の理解、汎化（鋭い vs 平坦） |

---

# 演習

1. **学習率スイープ。** ロゼンブロックでバニラ GD を学習率 [0.0001, 0.0005, 0.001, 0.005, 0.01] で実行し、
   5000歩後の最終損失を比較。収束する最大の学習率を見つけよ。
2. **モメンタム比較。** モメンタム値 [0.0, 0.5, 0.9, 0.99] で SGD を実行。最速で収束するのは？ 行き過ぎるのは？
3. **鞍点脱出。** $f(x,y)=x^2-y^2$（原点が鞍点）で $(0.01, 0.01)$ から開始。GD・SGD+M・Adam の挙動を比較。どれが脱出するか。
4. **学習率減衰。** `GradientDescent` に指数減衰 $\eta = \eta_0 \cdot 0.999^{\text{step}}$ を追加し、減衰あり/なしの収束を比較せよ。

---

# 用語集

| 用語 | よく言われる説明 | 本当の意味 |
|---|---|---|
| 勾配降下 | 「坂を下る」 | 勾配×学習率を引いて重みを更新。最も基本的なオプティマイザ |
| 学習率 | 「歩幅」 | 各更新の移動量を決めるスカラー。大→発散、小→無駄 |
| モメンタム | 「転がり続ける」 | 過去の勾配を速度に蓄積。振動を抑え一貫方向を加速 |
| SGD | 「ランダム抽出」 | 確率的勾配降下。全データでなく部分集合で勾配を計算 |
| ミニバッチ | 「データの塊」 | 勾配推定に使う小さな部分集合（32〜256）。速さと精度のバランス |
| Adam | 「既定のオプティマイザ」 | 重みごとに勾配と二乗勾配の移動平均を追跡し、各重みに学習率を与える |
| 偏り補正 | 「コールドスタート修正」 | $m, v$ を0初期化した偏りを $(1-\beta^t)$ で割って補正 |
| 学習率スケジュール | 「lr を時間で変える」 | 序盤は大きく、終盤は小さく |
| 凸関数 | 「谷は1つ」 | 局所最小が大域最小。勾配降下が必ず到達。NN 損失は非凸 |
| 鞍点 | 「平坦だが最小でない」 | 勾配0だが、ある方向は最小・別方向は最大。高次元で頻出 |
| 損失地形 | 「地形」 | 重み空間上の損失。2方向に切って可視化 |

---

# さらに学ぶ

- [Sebastian Ruder: An overview of gradient descent optimization algorithms](https://ruder.io/optimizing-gradient-descent/) — 主要オプティマイザの包括的サーベイ
- [Why Momentum Really Works (Distill)](https://distill.pub/2017/momentum/) — モメンタムの動きのインタラクティブ可視化
- [Adam: A Method for Stochastic Optimization (Kingma & Ba, 2014)](https://arxiv.org/abs/1412.6980) — Adam 原論文（短く読みやすい）
- [Visualizing the Loss Landscape of Neural Nets (Li et al., 2018)](https://arxiv.org/abs/1712.09913) — 鋭い vs 平坦な最小を示した論文
