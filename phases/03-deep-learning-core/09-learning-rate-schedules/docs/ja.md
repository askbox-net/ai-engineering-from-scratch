---
title: "学習率スケジュールと Warmup"
subtitle: "学習率は最も重要なハイパーパラメータ。アーキテクチャでも、データセットでも、活性化関数でもない——学習率。1 つしかチューニングしないなら、これを"
author: "AI Engineering from Scratch — Phase 3 / Lesson 09"
lang: ja
---

# はじめに — 「定数の学習率」は最適でない

学習率を 0.1 にすると、訓練は**3 ステップで損失が無限大に発散**。
0.0001 にすると、100 エポック経っても**ほとんど動かない**。
0.01 にすると、50 エポックは順調だが、その後**最小値の周りで永遠に振動**——歩幅が大きすぎて谷底に届かない。

**最適な学習率は定数ではありません**。訓練の段階によって変わります。序盤は大きく歩いて広い範囲を探索、終盤は小さく歩いて鋭い最小値に収まる——この差が 90% 精度のモデルと 95% 精度のモデルを分けます。

過去 3 年の主要モデルは**全て**学習率スケジュールを使っています。

- **LLaMA 3** (405B): ピーク $3 \times 10^{-4}$、2000 ステップ warmup、cosine で $3 \times 10^{-5}$ へ
- **GPT-3** (175B): ピーク $6 \times 10^{-4}$、3.75 億トークン warmup
- **BERT** (340M): ピーク $10^{-4}$、10K ステップ warmup、線形減衰
- **ResNet-50**: ピーク $0.1$、warmup なし、エポック 30/60/90 で step 減衰

これらは**任意の選択ではなく、膨大な探索の結果**です。

ゴールは次の4つです。

- 定数・Step Decay・Cosine Annealing・Warmup + Cosine・1cycle の 5 つのスケジュールをゼロから実装する
- 学習率選択の 3 つの失敗モード（発散・停滞・振動）を再現する
- Adam 系オプティマイザになぜ Warmup が必要か、序盤を安定化させる仕組みを説明する
- 同じタスクで 5 つを比較し、計算予算に応じて適切なものを選べる

---

# 1. 5 つのスケジュール

## 定数（Constant）

$$
\eta(t) = \eta_0
$$

最も単純。**滅多に最適にならない**——終盤には大きすぎ（振動）、序盤には小さすぎ（時間の無駄）。デバッグや小モデルでのみ可。

## Step Decay — 古典的、ResNet 時代の標準

固定エポックごとに 10 倍ずつ下げる：

$$
\eta(t) = \eta_0 \cdot \gamma^{\lfloor t / \tau \rfloor}, \qquad \gamma = 0.1
$$

ResNet-50：$\eta = 0.1$、エポック 30/60/90 で 10 分の 1 ずつ。**問題**：最適な減衰点は問題依存で再チューニングが必要。境目で損失がスパイクする。

## Cosine Annealing — 現代の標準ベース

最大 → 最小へ cosine で滑らかに減衰：

$$
\eta(t) = \eta_{\min} + \tfrac{1}{2}(\eta_{\max} - \eta_{\min}) \left[1 + \cos\!\left(\pi \cdot \frac{t}{T}\right)\right]
$$

$t = 0$ で $\cos = 1 \Rightarrow \eta = \eta_{\max}$、$t = T$ で $\cos = -1 \Rightarrow \eta = \eta_{\min}$。
**序盤と終盤は減衰が緩く、中盤で急に下がる**——「最も学習が起こる中盤で適切な歩幅を保つ」という経験則に一致。$\eta_{\max}$ と $\eta_{\min}$ 以外チューニング不要。

## Warmup — なぜ「最初は小さく」始めるか

Adam 系は勾配の 1 次・2 次モーメントの移動平均を保持しますが、**ステップ 0 ではゼロ初期化**。
最初の数ステップは「ゴミ統計」に基づく更新です。このとき学習率が大きいと、**方向が間違った巨大な歩み**を取ってしまう。

**Warmup の修正**：最初 $W$ ステップで $0$ から $\eta_{\max}$ へ線形に上昇。

$$
\eta(t) = \eta_{\max} \cdot \frac{t}{W} \qquad (t < W)
$$

$\eta_{\max}$ に達する頃には Adam の統計が安定済み。典型：訓練全体の 1〜5%。

## Linear Warmup + Cosine Decay — 現代の事実上の標準

$$
\eta(t) = \begin{cases}
\eta_{\max} \cdot \dfrac{t}{W} & t < W \\[1ex]
\eta_{\min} + \tfrac{1}{2}(\eta_{\max} - \eta_{\min})\!\left[1 + \cos\!\left(\pi \cdot \dfrac{t - W}{T - W}\right)\right] & t \ge W
\end{cases}
$$

LLaMA・GPT・PaLM・主要 Transformer **全て**がこれ。Warmup で序盤を安定化、Cosine で良い最小値へ収束。

## 1cycle — Leslie Smith の発見（2018）

訓練の前半で**学習率を増やす**、後半で激減：

- フェーズ 1 ($0 \to T/2$): $\eta_{\max}/25 \to \eta_{\max}$
- フェーズ 2 ($T/2 \to T$): $\eta_{\max} \to \eta_{\max}/10000$

**反直感**——なぜ途中で増やすのか。理論：高 lr は最適化軌道にノイズを加える正則化。前半で広く損失曲面を探索、後半で良い谷底に落ち着く。固定予算では**しばしば Cosine より速く収束**しますが、**総ステップ数を事前に知っている必要**があります。

---

# 2. 5 つを 1 枚で比較する

```{=latex}
\begin{center}
\begin{tikzpicture}[scale=1.0, font=\scriptsize]
  % 軸
  \draw[->, gray!60] (-0.1, 0) -- (10.3, 0) node[right]{訓練ステップ \(t/T\)};
  \draw[->, gray!60] (0, -0.1) -- (0, 3.6) node[above]{学習率 \(\eta\)};
  % x 軸目盛
  \foreach \x/\lab in {0/0, 2.5/0.25, 5/0.5, 7.5/0.75, 10/1.0}
    \draw[gray!40] (\x, 0.07) -- (\x, -0.07) node[below, font=\tiny]{\lab};
  % y 軸目盛
  \draw[gray!40] (0.07, 1) -- (-0.07, 1) node[left, font=\tiny]{$\eta_{\max}/3$};
  \draw[gray!40] (0.07, 2) -- (-0.07, 2) node[left, font=\tiny]{$2\eta_{\max}/3$};
  \draw[gray!40] (0.07, 3) -- (-0.07, 3) node[left, font=\tiny]{$\eta_{\max}$};

  % (1) Constant（青）— 水平線
  \draw[blue, very thick] (0, 2.4) -- (10, 2.4);
  \node[blue, font=\tiny, fill=white, inner sep=1pt] at (9.0, 2.65) {Constant};

  % (2) Step Decay（緑）— 階段状（0..3.3: 3、3.3..6.6: 0.9、6.6..10: 0.27）
  \draw[green!50!black, very thick]
    (0, 3.0) -- (3.3, 3.0) -- (3.3, 0.9) -- (6.6, 0.9) -- (6.6, 0.27) -- (10, 0.27);
  \node[green!50!black, font=\tiny, fill=white, inner sep=1pt] at (2.0, 3.2) {Step Decay};

  % (3) Cosine（赤）: 3 * 0.5 * (1 + cos(pi * x/10))
  \draw[red, very thick, smooth, domain=0:10, samples=80]
    plot (\x, {1.5 * (1 + cos((\x / 10) * 180))});
  \node[red, font=\tiny, fill=white, inner sep=1pt] at (4.0, 1.7) {Cosine};

  % (4) Warmup + Cosine（紫）: 0..1 で線形 0→3、1..10 で cosine で 0 へ
  \draw[purple!80, very thick] (0, 0) -- (1, 3.0);
  \draw[purple!80, very thick, smooth, domain=1:10, samples=80]
    plot (\x, {1.5 * (1 + cos(((\x - 1) / 9) * 180))});
  \node[purple!80, font=\tiny, fill=white, inner sep=1pt] at (1.4, 3.25) {Warmup + Cosine};

  % (5) 1cycle（オレンジ）: 0..5 で 0.12→3、5..10 で 3→0.0003 線形
  \draw[orange!90!black, very thick] (0, 0.12) -- (5, 3.0) -- (10, 0.05);
  \node[orange!90!black, font=\tiny, fill=white, inner sep=1pt] at (5.0, 3.25) {1cycle};

  % 注釈
  \node[font=\tiny, gray, align=center] at (5, -0.85)
    {横軸: 訓練進捗 (0=開始, 1=終了)\quad 縦軸: 学習率 \(\eta\)\\
     現代の事実上の標準は紫の \textbf{Warmup + Cosine}（LLaMA, GPT, PaLM, BERT）};
\end{tikzpicture}
\end{center}
```

**読み方**：

- **Constant**（青）：最後まで一定。最小値の周りで振動して収束しない。
- **Step Decay**（緑）：階段状に下がる。境目で損失がスパイクすることがある。
- **Cosine**（赤）：滑らかに最大→最小へ。Warmup なしなので序盤が不安定。
- **Warmup + Cosine**（紫）：線形上昇→cosine 減衰。**現代の標準**。
- **1cycle**（オレンジ）：前半で上げ、後半で激減。短い訓練に強い。

---

# 3. 学習率の 3 つの失敗モード

| 学習率 | 症状 | 損失曲線 |
|---|---|---|
| **大きすぎる**（$\eta = 1.0$） | **発散** | 数ステップで NaN、損失が無限大 |
| **小さすぎる**（$\eta = 10^{-4}$） | **停滞** | 100 エポックでも初期値からほぼ動かない |
| **減衰なし**（$\eta = 0.01$ 固定） | **振動** | 50 エポックは収束、その後最小値周りで永遠に揺れる |
| **正しい**（schedule あり） | **収束** | 滑らかに損失が下がり、終盤に最小値に落ち着く |

---

# 4. 実モデルの設定値

| モデル | ピーク $\eta_{\max}$ | Warmup | スケジュール |
|---|---|---|---|
| LLaMA 3 (405B) | $3 \times 10^{-4}$ | 2,000 ステップ | Cosine → $3 \times 10^{-5}$ |
| GPT-3 (175B) | $6 \times 10^{-4}$ | 3.75 億トークン | Cosine → 0 |
| BERT (340M) | $1 \times 10^{-4}$ | 10,000 ステップ | 線形減衰 |
| ResNet-50 | $0.1$ | なし | Step ×0.1 @ epoch 30/60/90 |

迷ったら **Warmup（全体の 3〜5%） + Cosine**。これでほとんど全てに通用します。

---

# Build It — 自分の手で作る

## 5 つのスケジュール関数

各関数は「現在ステップ」を受け取り、その時点の学習率を返します。

```python
import math

def constant_schedule(step, lr=0.01, **_):
    return lr

def step_decay_schedule(step, lr=0.1, step_size=100, gamma=0.1, **_):
    return lr * (gamma ** (step // step_size))

def cosine_schedule(step, lr=0.01, total_steps=1000, lr_min=1e-5, **_):
    if step >= total_steps:
        return lr_min
    return lr_min + 0.5 * (lr - lr_min) * (1 + math.cos(math.pi * step / total_steps))

def warmup_cosine_schedule(step, lr=0.01, total_steps=1000, warmup_steps=100, lr_min=1e-5, **_):
    if step < warmup_steps:
        return lr * step / max(warmup_steps, 1)                  # 線形 warmup
    progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
    return lr_min + 0.5 * (lr - lr_min) * (1 + math.cos(math.pi * progress))

def one_cycle_schedule(step, lr=0.01, total_steps=1000, **_):
    mid = max(total_steps // 2, 1)
    if step < mid:
        return (lr / 25) + (lr - lr / 25) * step / mid           # フェーズ1: 上昇
    progress = (step - mid) / max(total_steps - mid, 1)
    return lr * (1 - progress) + (lr / 10000) * progress         # フェーズ2: 激減
```

## 学習率を可視化する

```python
def visualize_schedule(name, fn, total=500, **kw):
    steps = list(range(0, total, total // 20))
    lrs = [fn(s, total_steps=total, **kw) for s in steps]
    mx = max(lrs)
    print(f"\n{name}:")
    for s, lr in zip(steps, lrs):
        bar = "#" * int(lr / mx * 40)
        print(f"  Step {s:4d}: lr={lr:.6f} {bar}")
```

## 失敗モードを再現する

```python
for lr in [1.0, 0.1, 0.01, 0.001, 0.0001]:
    losses = train_with_schedule(constant_schedule, data, epochs=100, base_lr=lr)
    start, end = losses[0], losses[-1]
    if math.isnan(end) or end > start:    status = "発散"
    elif end > start * 0.9:               status = "停滞"
    elif end < 0.15:                       status = "収束"
    else:                                   status = "学習中"
    print(f"lr={lr:>8.4f}: start={start:.4f}, end={end:.4f}  → {status}")
```

`lr=1.0` で発散、`lr=0.0001` で停滞、`lr=0.01` で収束を 1 スクリプトで確認できます。

---

# Use It — PyTorch と HuggingFace

## PyTorch 標準

```python
import torch
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, OneCycleLR, StepLR

model = torch.nn.Sequential(torch.nn.Linear(10, 64), torch.nn.ReLU(), torch.nn.Linear(64, 1))
optimizer = optim.Adam(model.parameters(), lr=3e-4)

scheduler = CosineAnnealingLR(optimizer, T_max=1000, eta_min=1e-5)

for step in range(1000):
    loss = train_step(model, optimizer)
    optimizer.step()
    scheduler.step()                                              # 必ず optimizer.step() の後
```

**順序が重要**：`optimizer.step()` → `scheduler.step()`。逆にすると PyTorch から警告が出ます。

## HuggingFace の Warmup + Cosine（最も使われる）

```python
from transformers import get_cosine_schedule_with_warmup

scheduler = get_cosine_schedule_with_warmup(
    optimizer,
    num_warmup_steps=2000,
    num_training_steps=100000,
)
```

LLaMA や GPT のファインチューニングスクリプトはほぼ全てこれを使います。
**Warmup = 総ステップの 3〜5%** にしておけば、ほぼ全てのタスクで動きます。

---

# AIとのつながり

| 概念 | どこで使われるか |
|---|---|
| Warmup + Cosine | LLaMA, GPT, PaLM, BERT, T5——主要 LLM 全部 |
| Step Decay | ResNet, VGG——CNN 時代の遺産 |
| 1cycle | 高速プロトタイピング、Kaggle コンペ、短時間訓練 |
| Cosine Warm Restarts (SGDR) | アンサンブル化（snapshot ensemble） |
| LR Range Test | Leslie Smith の方法、最適 $\eta_{\max}$ 探索 |
| 線形スケーリング則 | 大バッチ訓練：batch を $k$ 倍したら lr も $k$ 倍 + warmup |

---

# 演習

1. **指数減衰** $\eta(t) = \eta_0 \gamma^t$（$\gamma = 0.999$）を実装し、cosine と比較せよ。
2. **LR Range Test** を実装：数百ステップで $\eta$ を $10^{-7}$ から 1 まで指数的に増やし、損失 vs lr をプロット。損失が上昇直前の lr が最適 $\eta_{\max}$。
3. Warmup 長を 0%, 1%, 5%, 10%, 20% で変えて訓練。最も安定するスイートスポットを見つけよ。
4. **SGDR（warm restart 付き cosine）** を実装：$T$ ステップごとに $\eta_{\max}$ にリセットして再度減衰。標準 cosine と長期訓練で比較。
5. 「スケジュール外科医」を作れ：訓練損失を監視し、損失が安定したら warmup から cosine に切り替え、プラトーが続いたら lr を下げる自動システム。

---

# 用語集

| 用語 | よく言われる説明 | 本当の意味 |
|---|---|---|
| 学習率 | 「学習の速さ」 | 勾配を掛けるスカラー。歩幅を決める |
| スケジュール | 「lr を時間で変える」 | ステップ → lr の写像。収束最適化のために設計された関数 |
| Warmup | 「最初は小さく」 | 0 から $\eta_{\max}$ へ線形上昇。Adam 統計の初期不安定を吸収 |
| Cosine Annealing | 「滑らかな減衰」 | $\eta_{\max} \to \eta_{\min}$ を cosine 曲線で。現代標準のベース |
| Step Decay | 「節目で下げる」 | 固定エポックで $\gamma$（典型 0.1）倍。古典的、CNN 時代 |
| 1cycle | 「上げて下げる」 | Smith の方法。前半上昇、後半激減。短時間訓練で速い |
| LR Range Test | 「最適 lr 探し」 | lr を増やしながら訓練、損失発散直前の値を採用 |
| Warm Restarts (SGDR) | 「リセットして繰り返す」 | 周期的に $\eta_{\max}$ に戻し再減衰。アンサンブル化に有用 |
| $\eta_{\min}$ | 「lr の床」 | スケジュールが減衰する下限値 |
| ピーク学習率 | 「最大 lr」 | Warmup 後に達する最高値、しばしば「学習率」と呼ばれる値 |

---

# さらに学ぶ

- Loshchilov & Hutter (2017): "SGDR: Stochastic Gradient Descent with Warm Restarts" — Cosine と warm restart の原論文
- Smith (2018): "Super-Convergence" — 1cycle policy 原論文
- Touvron et al. (2023): "Llama 2" — 大規模 warmup + cosine の設定を公開
- Goyal et al. (2017): "Accurate, Large Minibatch SGD" — 線形スケーリング則と warmup の根拠
