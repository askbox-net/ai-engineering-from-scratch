---
title: "オプティマイザ — SGD・Momentum・Adam・AdamW"
subtitle: "勾配は「どの方向へ」を教えるだけ。「どれだけ・どう動くか」を決めるのがオプティマイザ。SGD は方位磁石、Adam は渋滞情報つき GPS"
author: "AI Engineering from Scratch — Phase 3 / Lesson 06"
lang: ja
---

# はじめに — 0.003 とは「何の単位」か

重み 4,721 番を 0.003 だけ小さくすれば損失が減る、と勾配が教えてくれました。**でも 0.003 とは何の単位**？ ステップ 1 とステップ 1000 で同じだけ動かしてよいのか？

素朴な勾配降下 `w = w - lr * grad` には、深層学習を実用化するうえで 3 つの致命的な問題があります。

1. **谷を横断する振動**：損失曲面は「お椀」ではなく「細長い谷」。勾配は谷を**横切る**（急な方向）方を指し、谷に**沿う**（学習が必要な方向）にはほとんど向かない。SGD は左右に跳ねながらわずかしか進めない。
2. **全パラメータに同じ学習率は誤り**：あるパラメータは大きな更新が必要、別は微調整。同じ lr では片方を破壊する。
3. **サドル点と平坦領域**：高次元では勾配がほぼゼロの平坦領域が大量にある。SGD は「止まったように見える」が実際は動けないだけ。

**Adam はこの 3 つを同時に解きます**——勾配の平均（モメンタム）と二乗平均（適応的学習率）を保持し、序盤数ステップのバイアス補正を加える。デフォルト値で 80% の問題に対応できる「万能オプティマイザ」になります。

ゴールは次の4つです。

- SGD・Momentum・Adam・AdamW を Python でゼロから実装する
- Adam のバイアス補正が、ゼロ初期化された 1次・2次モーメントの「立ち上がり」をどう補うかを説明する
- AdamW が Adam + L2 正則化より汎化性能が良くなる理由を、重み減衰の式を見ながら理解する
- Transformer、CNN、GAN、ファインチューニング——タスクごとに最適なオプティマイザとデフォルト値を即答できる

---

# 1. SGD（確率的勾配降下法）

最も単純なオプティマイザ。ミニバッチで勾配を計算し、逆向きに 1 歩進む：

$$
w \leftarrow w - \eta \, g, \qquad g = \nabla_w \mathcal{L}_{\text{minibatch}}
$$

「確率的」は、データ全体ではなくランダムな部分集合（ミニバッチ）で勾配を推定すること。
ノイズは**良くも悪くも作用**します——鋭い局所最小値から脱出するのに役立つ反面、振動の原因にもなる。

学習率 $\eta$ がほぼ唯一のツマミ：大きすぎれば発散、小さすぎれば永遠に時間がかかる。現代ネットの典型値は 0.01〜0.1。

---

# 2. モメンタム — 過去の勾配の慣性

「ボールが谷を転がる」の比喩は古いが正確。勾配そのものではなく、過去の勾配の**指数移動平均**で動きます：

$$
m_t = \beta\, m_{t-1} + g_t, \qquad w \leftarrow w - \eta\, m_t
$$

$\beta = 0.9$ は「直近およそ $1/(1-\beta) = 10$ 個の勾配の平均」を保持する係数。

**なぜ振動が止まるか**：細長い谷を横切る勾配は毎ステップ符号が反転 → 打ち消し合って減衰。
谷に沿う勾配は同じ向きが続く → 累積して加速。**有用な方向だけ強化される**。

実測：素の SGD で 10,000 ステップかかる問題が、モメンタム付きで 3,000〜5,000 ステップに短縮される——些細な高速化ではありません。

---

# 3. RMSProp — パラメータごとの適応学習率

Hinton が Coursera 講義で提案した（論文未刊行）。**勾配の大きさで学習率を割る**：

$$
s_t = \beta\, s_{t-1} + (1-\beta)\, g_t^2, \qquad
w \leftarrow w - \frac{\eta}{\sqrt{s_t} + \varepsilon}\, g_t
$$

勾配が常に大きいパラメータは大きな数で割られ実効学習率が小さく → 既に目標に近いと判断され減速。
勾配が常に小さいパラメータは小さな数で割られ実効学習率が大きく → 取り残された重みが加速。
$\varepsilon = 10^{-8}$ はゼロ除算回避。

---

# 4. Adam = モメンタム + RMSProp + バイアス補正

Adam はモメンタムと RMSProp を統合し、ゼロ初期化問題に**バイアス補正**を加えます：

$$
m_t = \beta_1 m_{t-1} + (1-\beta_1)\, g_t, \qquad
v_t = \beta_2 v_{t-1} + (1-\beta_2)\, g_t^2
$$

$$
\hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \qquad
\hat{v}_t = \frac{v_t}{1 - \beta_2^t}
$$

$$
w \leftarrow w - \eta\, \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \varepsilon}
$$

**バイアス補正の正体**：$\beta_1 = 0.9$ で $m_1 = 0.1\, g_1$、つまり初期値が真の勾配の 10 分の 1 しかない。
このまま使うと序盤の更新が小さすぎる。$1/(1-\beta_1^t)$ で割ると $t=1$ で 10 倍に補正されて等価。
**ステップ ~10 までは効き、~50 以降ではほぼ 1 倍に収束**する自然な「ウォームアップ」。

Adam のデフォルト：$\eta = 0.001$、$\beta_1 = 0.9$、$\beta_2 = 0.999$、$\varepsilon = 10^{-8}$。
80% の問題で動く——調整するならまず $\eta$、次に $\beta_2$、$\beta_1$ と $\varepsilon$ はほぼ触らない。

---

# 5. AdamW — 重み減衰を「分離」する

L2 正則化は損失に $\lambda w^2$ を足す手法。素の SGD ではこれが「重み減衰」（毎ステップ $\lambda w$ を引く）と等価。
**Adam ではこの等価性が崩れます**。

Loshchilov & Hutter の洞察：L2 を勾配経由で入れると、Adam の適応学習率が**正則化項にも適用される**。
勾配分散が大きい重みは正則化が弱く、小さい重みは正則化が強くなる——これは望ましくありません。

AdamW の修正：**重み減衰を Adam 更新の外側で直接適用**します：

$$
w \leftarrow w - \eta\, \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \varepsilon} \;-\; \eta \lambda w
$$

正則化項 $\eta\lambda w$ は適応スケーリングを受けない——**全パラメータが同じ比率で縮む**。
細かい違いに見えますが、**実質すべてのタスクで Adam + L2 より良い解に収束**します。
BERT・GPT・LLaMA・Stable Diffusion——現代の主要モデルはすべて AdamW。

---

# 6. 学習率スケジュール — Warmup + Cosine Decay

学習率は「単一の値」ではなく「時間関数」。現代の標準は **Warmup + Cosine Decay**：

```{=latex}
\begin{center}
\begin{tikzpicture}[scale=1.0, font=\scriptsize]
  % 軸
  \draw[->, gray!60] (-0.1, 0) -- (8.2, 0) node[right]{ステップ};
  \draw[->, gray!60] (0, -0.1) -- (0, 3.2) node[above]{学習率 $\eta$};
  % 目盛
  \foreach \x/\lab in {0/0, 1/10\%, 4/50\%, 7.5/100\%}
    \draw[gray!40] (\x, 0.07) -- (\x, -0.07) node[below, font=\tiny]{\lab};
  \draw[gray!40] (0.07, 1.5) -- (-0.07, 1.5) node[left, font=\tiny]{$\eta_{\max}/2$};
  \draw[gray!40] (0.07, 3.0) -- (-0.07, 3.0) node[left, font=\tiny]{$\eta_{\max}$};
  % Warmup：0 から 1 まで線形に lr=3 へ
  \draw[blue, very thick] (0, 0) -- (1, 3);
  % Cosine Decay：1 から 7.5 まで、cos((x-1)/6.5 * pi) でスムーズに 0 へ
  \draw[blue, very thick, smooth, domain=1:7.5, samples=80]
    plot (\x, {1.5 * (1 + cos(((\x - 1)/6.5) * 180))});
  % 注釈
  \draw[gray!60, dashed] (1, 0) -- (1, 3);
  \node[font=\tiny, fill=white, inner sep=1pt] at (1.0, 3.3) {ピーク};
  \node[blue, font=\tiny, fill=white, inner sep=1pt] at (0.55, 1.7) {Warmup};
  \node[blue, font=\tiny, fill=white, inner sep=1pt] at (4.5, 1.8) {Cosine Decay};
  \node[font=\tiny, gray, align=center] at (4, -0.85)
    {最初の 1{-}10\% で 0 \(\to\) $\eta_{\max}$ に線形上昇、残りで 0 へ cosine で滑らかに減衰};
\end{tikzpicture}
\end{center}
```

なぜこの形か：

- **Warmup**：訓練初期は勾配統計が不安定。いきなり大きい lr で進むと発散する。最初の 1〜10% で 0 から $\eta_{\max}$ へ線形に上げると安定。
- **Cosine Decay**：最初は粗く探索（大 lr）、後半は微調整（小 lr）。最小値付近で振動せず収束する。

LLM の標準的な訓練設定：AdamW + Warmup（最初の 1〜2%） + Cosine Decay（残り）。

---

# 7. どれを選ぶか

| モデル | 推奨 | デフォルト値 |
|---|---|---|
| Transformer / LLM | **AdamW** + Warmup + Cosine | $\eta = 10^{-4}$, $\lambda = 0.01$〜$0.1$ |
| CNN / ResNet | **SGD + Momentum** | $\eta = 0.1$, $\beta = 0.9$, $\lambda = 10^{-4}$ |
| GAN | **Adam** | $\eta = 2 \times 10^{-4}$, $\beta_1 = 0.5$ |
| ファインチューニング | **AdamW** | $\eta = 2 \times 10^{-5}$, $\lambda = 0.01$ |
| 迷ったら | **AdamW** | $\eta = 3 \times 10^{-4}$, $\lambda = 0.01$ |

**学習率はハイパーパラメータの王**。1 つだけチューニングするなら $\eta$。
10 倍違うと、どんなアーキテクチャ選択よりも結果に効きます。

---

# Build It — 自分の手で作る

## SGD と Momentum

```python
class SGD:
    def __init__(self, lr=0.01):
        self.lr = lr

    def step(self, params, grads):
        for i in range(len(params)):
            params[i] -= self.lr * grads[i]

class SGDMomentum:
    def __init__(self, lr=0.01, beta=0.9):
        self.lr, self.beta = lr, beta
        self.velocities = None

    def step(self, params, grads):
        if self.velocities is None:
            self.velocities = [0.0] * len(params)
        for i in range(len(params)):
            self.velocities[i] = self.beta * self.velocities[i] + grads[i]
            params[i] -= self.lr * self.velocities[i]
```

## Adam — バイアス補正つき

```python
import math

class Adam:
    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps = lr, beta1, beta2, eps
        self.m = self.v = None
        self.t = 0

    def step(self, params, grads):
        if self.m is None:
            self.m = [0.0] * len(params)
            self.v = [0.0] * len(params)
        self.t += 1
        for i in range(len(params)):
            self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * grads[i]
            self.v[i] = self.b2 * self.v[i] + (1 - self.b2) * grads[i] ** 2
            m_hat = self.m[i] / (1 - self.b1 ** self.t)         # バイアス補正
            v_hat = self.v[i] / (1 - self.b2 ** self.t)
            params[i] -= self.lr * m_hat / (math.sqrt(v_hat) + self.eps)
```

## AdamW — 分離された重み減衰

```python
class AdamW:
    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.01):
        self.lr, self.b1, self.b2, self.eps, self.wd = lr, beta1, beta2, eps, weight_decay
        self.m = self.v = None
        self.t = 0

    def step(self, params, grads):
        if self.m is None:
            self.m = [0.0] * len(params)
            self.v = [0.0] * len(params)
        self.t += 1
        for i in range(len(params)):
            self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * grads[i]
            self.v[i] = self.b2 * self.v[i] + (1 - self.b2) * grads[i] ** 2
            m_hat = self.m[i] / (1 - self.b1 ** self.t)
            v_hat = self.v[i] / (1 - self.b2 ** self.t)
            params[i] -= self.lr * m_hat / (math.sqrt(v_hat) + self.eps)
            params[i] -= self.lr * self.wd * params[i]          # ← Adam の外で減衰
```

## 4 つを同じ問題で比較する

円形分類データセットで 4 オプティマイザを比較すれば、SGD < Momentum < Adam < AdamW の収束差が定量的に見えます——
Adam が一番早く損失を下げ、AdamW が最も汎化性能の高い解にたどり着く傾向。

---

# Use It — PyTorch

```python
import torch
import torch.optim as optim

model = torch.nn.Sequential(
    torch.nn.Linear(784, 256),
    torch.nn.ReLU(),
    torch.nn.Linear(256, 10),
)

opt = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=100)

for epoch in range(100):
    opt.zero_grad()
    out = model(torch.randn(32, 784))
    loss = torch.nn.functional.cross_entropy(out, torch.randint(0, 10, (32,)))
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)   # 勾配クリッピング
    opt.step()
    sched.step()
```

**順序は不変**：`zero_grad → forward → loss → backward → (clip) → step → (schedule)`。
`scheduler.step()` を `optimizer.step()` より前で呼ぶと、よくある微妙なバグになります（pytorch が警告を出します）。

CNN では今でも SGD + Momentum（$\eta = 0.1$、$\beta = 0.9$、$\lambda = 10^{-4}$）+ step または cosine スケジュールが好まれます。
**SGD は平坦な最小値を見つけやすく、汎化が良い**ことがしばしばあるため。
一方、Transformer/LLM では AdamW + Warmup + Cosine が事実上の標準——測定された理由なしに反抗しない方が無難です。

---

# AIとのつながり

| 概念 | どこで使われるか |
|---|---|
| AdamW | BERT, GPT, LLaMA, Stable Diffusion——主要 LLM・拡散モデルの標準 |
| SGD + Momentum | ResNet, CNN——平坦最小値による汎化の良さ |
| Adam | GAN（特に DCGAN）、初期の Transformer |
| バイアス補正 | 序盤の学習を安定化、特に小バッチで重要 |
| Warmup + Cosine | LLM 訓練の事実上の標準スケジュール |
| 勾配クリッピング | RNN/Transformer の勾配爆発を抑える、大規模訓練で必須 |
| 重み減衰 | 過学習を抑える正則化、AdamW で正しく機能する |

---

# 演習

1. **Nesterov モメンタム**を実装せよ：勾配を「先読み位置」$w - \eta \beta v$ で計算する。円分類で通常のモメンタムと比較。
2. **Warmup スケジュール**を実装：最初の 10% で 0 → $\eta_{\max}$ に線形、その後 cosine で 0 まで減衰。Warmup なし／ありで Adam を比較し、90% 精度到達までのエポック数を測定。
3. Adam 訓練中の**実効学習率** $\eta \hat{m} / (\sqrt{\hat{v}} + \varepsilon)$ をパラメータごとに記録。10/50/200 ステップでヒストグラムを描き、すべてのパラメータが同じ速度で更新されているか確認せよ。
4. **勾配クリッピング**（global norm を 1.0 に）を実装し、高い学習率（$\eta = 0.01$）で 10 シードずつ訓練。クリッピングなしで何回 NaN に発散するかを数えよ。
5. 重みを $[-5, 5]$ で初期化し（通常より大きい）、weight_decay=0.1 で Adam と AdamW を比較。重みの L2 ノルムの推移を訓練を通じてプロット。AdamW のほうが速く収縮するか？

---

# 用語集

| 用語 | よく言われる説明 | 本当の意味 |
|---|---|---|
| 学習率 | 「歩幅」 | 勾配更新にかかるスカラー倍率。訓練で最も影響の大きいハイパーパラメータ |
| SGD | 「素の勾配降下」 | ミニバッチで勾配を計算し $w -= \eta g$。ノイズが平坦最小値の探索に有利 |
| モメンタム | 「ボールの慣性」 | 過去勾配の指数移動平均。振動を抑え、一貫した方向を加速 |
| RMSProp | 「適応学習率」 | 勾配の二乗平均で割る。常に大きく動く重みを減速、小さい重みを加速 |
| Adam | 「デフォルトのオプティマイザ」 | モメンタム（1次）と RMSProp（2次）にバイアス補正を加えた統合手法 |
| AdamW | 「正しく直された Adam」 | 重み減衰を Adam の外で適用。L2 正則化とは別物。現代 LLM の標準 |
| バイアス補正 | 「移動平均のウォームアップ」 | $1/(1-\beta^t)$ で割り、ゼロ初期化された $m, v$ の立ち上がりを補う |
| 重み減衰 | 「重みを縮める」 | 毎ステップ $\eta \lambda w$ を引く正則化。大きな重みにペナルティ |
| 学習率スケジュール | 「lr を時間で変える」 | Warmup（線形に上昇）+ Cosine Decay（滑らかに減衰）が現代標準 |
| 勾配クリッピング | 「勾配の上限」 | グローバル norm がしきい値超なら縮小。爆発防止に必須 |

---

# さらに学ぶ

- Kingma & Ba (2014): "Adam: A Method for Stochastic Optimization" — 原論文。収束解析とバイアス補正の導出
- Loshchilov & Hutter (2017): "Decoupled Weight Decay Regularization" — L2 と重み減衰が Adam では非等価であることを証明、AdamW を提案
- Smith (2017): "Cyclical Learning Rates for Training Neural Networks" — LR Range Test と周期的スケジュール
- Ruder (2016): "An Overview of Gradient Descent Optimization Algorithms" — 全オプティマイザの最良サーベイ
