---
title: "重み初期化 — 訓練が「始まる」かどうかはここで決まる"
subtitle: "間違えれば訓練は始まらない。正しく選べば 50 層が 3 層のように滑らかに学習する"
author: "AI Engineering from Scratch — Phase 3 / Lesson 08"
lang: ja
---

# はじめに — なぜ「ただの初期値」が訓練を決めるのか

重みをすべて 0 で初期化したとします。**何も学習しません**。すべてのニューロンが同じ関数を計算し、同じ勾配を受け取り、同じだけ更新される。1 万エポック訓練しても、512 ニューロンの隠れ層は「512 個の同じニューロン」のまま。512 個分のメモリを払って、1 個分の能力しか得られません。

大きすぎる値で初期化すれば、活性化は層ごとに爆発：層 10 で値が $10^{15}$、層 20 で $\infty$ にオーバーフロー。勾配も同様。
標準正規分布（標準偏差 1）で初期化すれば、3 層なら動きます。**50 層では破綻**——スケールが少しだけ大きいか小さいかで、信号は爆発するか消失するか。「動く」と「動かない」の境界は紙のように薄い。

**重み初期化は深層学習で最も過小評価された決定**です。アーキテクチャは論文になり、オプティマイザはブログに書かれるが、初期化は脚注扱い。しかし間違えれば、訓練が始まる前にネットは死んでいます。

ゴールは次の4つです。

- ゼロ・ランダム・Xavier/Glorot・Kaiming/He の 4 つの初期化を実装し、50 層を通る活性化規模を測る
- Xavier の $\text{Var}(w) = 2/(\text{fan\_in} + \text{fan\_out})$ と Kaiming の $\text{Var}(w) = 2/\text{fan\_in}$ がどこから出てくるかを導出する
- ゼロ初期化の対称性問題を実証し、「ランダムなだけ」では不十分な理由を説明する
- 活性化関数に合った初期化を即答できる：シグモイド/tanh は Xavier、ReLU/GELU は Kaiming、Transformer 残差は $1/\sqrt{2N}$

---

# 1. 対称性問題 — なぜ「ランダム」が必要か

層内のすべてのニューロンは同じ構造を持ちます：「入力に重みを掛けて足し、バイアスを足し、活性化を通す」。
**もしすべての重みが同じ初期値なら**：

- すべてのニューロンが同じ出力を計算
- 逆伝播ですべてのニューロンが同じ勾配を受け取る
- 更新ですべてのニューロンが同じだけ変化

数百のパラメータがすべて「同じ動き」をする——これが**対称性**。
ランダム初期化はこの対称性を「力任せに」破る方法。各ニューロンが重み空間の別の点から出発するので、別々の特徴を学べる。

**しかし「ランダム」だけでは不十分**——スケールが間違えば訓練は破綻します。

---

# 2. 分散伝播 — Var(w) はどのくらいであるべきか

ある層の出力 $z = \sum_{i=1}^{n} w_i x_i$ について、$w_i$ が分散 $\text{Var}(w)$、$x_i$ が分散 $\text{Var}(x)$、それぞれ独立とすると：

$$
\text{Var}(z) = n_{\text{in}} \cdot \text{Var}(w) \cdot \text{Var}(x)
$$

ここで $n_{\text{in}}$ は層の入力数（**fan_in**）。

- $\text{Var}(w) = 1$、$n_{\text{in}} = 512$ なら、出力分散は入力の $512$ 倍。10 層後：$512^{10} = 1.2 \times 10^{27}$ → **爆発**。
- $\text{Var}(w) = 0.001$ なら、出力分散は $0.001 \times 512 = 0.512$ 倍。10 層後：$0.512^{10} = 1.3 \times 10^{-4}$ → **消失**。

**ゴール**：$\text{Var}(z) = \text{Var}(x)$ となる $\text{Var}(w)$ を選ぶ → 信号が層を通っても規模が保たれる。

---

# 3. Xavier/Glorot 初期化 — シグモイド/tanh 用

Glorot & Bengio (2010) は順伝播と逆伝播の**両方**で分散が保存される条件を導出：

$$
\text{Var}(w) = \frac{2}{n_{\text{in}} + n_{\text{out}}}
$$

実装は次のいずれか：

- **正規分布**：$w \sim \mathcal{N}\!\left(0,\, \tfrac{2}{n_{\text{in}} + n_{\text{out}}}\right)$
- **一様分布**：$w \sim \text{Uniform}(-L, L)$、$L = \sqrt{6/(n_{\text{in}} + n_{\text{out}})}$

シグモイドと tanh は 0 付近で**ほぼ線形**——正しく初期化された活性化はその線形領域に収まるので、分散保存の理論がそのまま成立します。
50 層通しても信号は安定。

---

# 4. Kaiming/He 初期化 — ReLU/GELU 用

ReLU は出力の半分を 0 にします（負の半分はすべて 0）。
**実効的な fan_in は半減**：入力の平均半分はゼロ化されているから。
Xavier はこれを考慮しないので**分散が層ごとに半減する**——50 層で $0.5^{50} = 8.8 \times 10^{-16}$、信号は完全に消える。

He et al. (2015) の修正：

$$
\text{Var}(w) = \frac{2}{n_{\text{in}}}
$$

$$
w \sim \mathcal{N}\!\left(0,\, \sqrt{\tfrac{2}{n_{\text{in}}}}\right)
$$

分子の 2 が「ReLU が半分を殺す」分を補償します。**ReLU/GELU/Swish——現代ネットの標準的な初期化**。

---

# 5. Transformer の残差スケーリング

GPT-2 (2019) が導入した特殊なパターン。残差接続 $x \leftarrow x + \text{sublayer}(x)$ は加算ごとに分散を増やします。
$N$ 層の残差ブロックを通ると、累積分散は $N$ に比例して成長——126 層の LLaMA 3 のような巨大モデルでは破綻します。

**修正**：残差ブロックの出力重みを $1/\sqrt{2N}$ でスケール（$N$ は残差層の総数）。
これで累積信号の規模が層数に依らず安定します。LLaMA・GPT・Falcon——主要 LLM がすべて採用。

---

# 6. 50 層を通る信号規模を 1 枚で見る

```{=latex}
\begin{center}
\begin{tikzpicture}[scale=1.0, font=\scriptsize]
  % 軸（縦は log10 スケール）
  \draw[->, gray!60] (-0.1, 0) -- (8.5, 0) node[right]{層番号};
  \draw[->, gray!60] (0, -3.5) -- (0, 3.5) node[above]{$\log_{10}$(平均活性化規模)};
  % x 目盛 1, 10, 20, 30, 40, 50
  \foreach \x/\lab in {0/1, 1.6/10, 3.2/20, 4.8/30, 6.4/40, 8/50}
    \draw[gray!40] (\x, 0.08) -- (\x, -0.08) node[below, font=\tiny]{\lab};
  % y 目盛
  \foreach \y/\lab in {-3/-3, -2/-2, -1/-1, 0/0, 1/1, 2/2, 3/3}
    \draw[gray!40] (0.08, \y) -- (-0.08, \y) node[left, font=\tiny]{\lab};
  % ゼロライン
  \draw[gray!50, dashed] (0, 0) -- (8, 0);
  \node[font=\tiny, gray, fill=white, inner sep=1pt] at (8.05, -0.25) {1.0};

  % Random N(0,1) + ReLU: 爆発（傾き +0.5/層 で右肩上がり）
  \draw[red, very thick, smooth, domain=0:5, samples=20]
    plot (\x, {0.6 * \x});
  \node[red, font=\tiny, fill=white, inner sep=1pt] at (3.2, 2.4) {Random $\mathcal{N}(0,1)$};
  \node[red, font=\tiny] at (4.0, 3.05) {爆発};

  % Random N(0,0.01) + ReLU: 消失（傾き -0.45/層 で右肩下がり）
  \draw[orange!80!black, very thick, smooth, domain=0:6, samples=20]
    plot (\x, {-0.5 * \x});
  \node[orange!80!black, font=\tiny, fill=white, inner sep=1pt] at (3.2, -2.0) {Random $\mathcal{N}(0,0.01)$};
  \node[orange!80!black, font=\tiny] at (3.5, -2.85) {消失};

  % Xavier + Sigmoid: 安定（ほぼ 0 のまま、わずか減少）
  \draw[blue, very thick, smooth, domain=0:8, samples=40]
    plot (\x, {-0.05 * \x + 0.05*sin(\x * 100)});
  \node[blue, font=\tiny, fill=white, inner sep=1pt] at (6.5, 0.45) {Xavier + sigmoid};

  % Kaiming + ReLU: 安定（ほぼ 0 のまま）
  \draw[green!50!black, very thick, smooth, domain=0:8, samples=40]
    plot (\x, {0.03 * \x + 0.05*cos(\x * 80) - 0.15});
  \node[green!50!black, font=\tiny, fill=white, inner sep=1pt] at (6.5, -0.5) {Kaiming + ReLU};

  % 注釈
  \node[font=\tiny, gray, align=center] at (4, -4.1)
    {縦軸は $\log_{10}$ スケール、$0$ が「初期信号と同規模」\\
     Xavier/Kaiming は 50 層通っても規模が保たれる。Random はすぐ破綻};
\end{tikzpicture}
\end{center}
```

**読み方**：

- **Random $\mathcal{N}(0,1)$**（赤）：ReLU と組み合わせると数層で爆発、$10^{27}$ 超でオーバーフロー。
- **Random $\mathcal{N}(0,0.01)$**（オレンジ）：層ごとに縮み、10 層で測定不可能なゼロへ。
- **Xavier + シグモイド**（青）：50 層通してもほぼ同じ規模を保つ。
- **Kaiming + ReLU**（緑）：同上。**現代ネットの基本**。

---

# 7. どれを選ぶか

| 活性化関数 | 初期化 | 分散 |
|---|---|---|
| Sigmoid / Tanh | **Xavier/Glorot** | $\text{Var}(w) = 2/(n_{\text{in}} + n_{\text{out}})$ |
| ReLU / Leaky ReLU | **Kaiming/He** | $\text{Var}(w) = 2/n_{\text{in}}$ |
| GELU / Swish | **Kaiming/He**（ReLU と同じ） | $\text{Var}(w) = 2/n_{\text{in}}$ |
| Transformer 残差 | **GPT-2 スケーリング** | 出力重みを $1/\sqrt{2N}$ 倍 |
| SELU | **LeCun** | $\text{Var}(w) = 1/n_{\text{in}}$ |

**チェック方法**：初期化後、全 50 層の平均活性化規模を測定。0.5〜2.0 の範囲を保っていれば OK。

---

# Build It — 自分の手で作る

## 4 つの初期化戦略

```python
import math
import random

def zero_init(fan_in, fan_out):
    return [[0.0 for _ in range(fan_in)] for _ in range(fan_out)]

def random_init(fan_in, fan_out, scale=1.0):
    return [[random.gauss(0, scale) for _ in range(fan_in)] for _ in range(fan_out)]

def xavier_init(fan_in, fan_out):
    std = math.sqrt(2.0 / (fan_in + fan_out))                  # Glorot
    return [[random.gauss(0, std) for _ in range(fan_in)] for _ in range(fan_out)]

def kaiming_init(fan_in, fan_out):
    std = math.sqrt(2.0 / fan_in)                              # He
    return [[random.gauss(0, std) for _ in range(fan_in)] for _ in range(fan_out)]
```

## 50 層フォワードパスと活性化規模測定

```python
def sigmoid(x):
    x = max(-500, min(500, x))
    return 1.0 / (1.0 + math.exp(-x))

def relu(x):
    return max(0.0, x)

def forward_deep(init_fn, activation_fn, n_layers=50, width=64, n_samples=100):
    random.seed(42)
    layer_mags = []
    inputs = [[random.gauss(0, 1) for _ in range(width)] for _ in range(n_samples)]

    for layer in range(n_layers):
        W = init_fn(width, width)
        b = [0.0] * width
        new_inputs = []
        for x in inputs:
            out = []
            for i in range(width):
                z = sum(W[i][j] * x[j] for j in range(width)) + b[i]
                out.append(activation_fn(z))
            new_inputs.append(out)
        inputs = new_inputs
        mag = sum(sum(abs(v) for v in s) / width for s in inputs) / len(inputs)
        layer_mags.append(mag)
    return layer_mags
```

## 対称性デモ — ゼロ初期化は実質 1 ニューロン

```python
random.seed(42)
W = zero_init(2, 4)                                            # 4 ニューロン、入力 2
b = [0.0] * 4
x = [0.5, -0.3]
outs = [sigmoid(sum(W[i][j] * x[j] for j in range(2)) + b[i]) for i in range(4)]
print("各ニューロン出力:", outs)
# [0.5, 0.5, 0.5, 0.5] — 4 つすべて同一。実効パラメータは 1 つ分のみ
```

ゼロ初期化以外でも、全重みが同じ定数なら対称性は壊れません——**ランダムでなければならない**ことの実証です。

## 実験：50 層を通す

```python
configs = [
    ("Zero + Sigmoid",         lambda fi, fo: zero_init(fi, fo),               sigmoid),
    ("Random N(0,1) + ReLU",   lambda fi, fo: random_init(fi, fo, 1.0),         relu),
    ("Random N(0,0.01) + ReLU",lambda fi, fo: random_init(fi, fo, 0.01),        relu),
    ("Xavier + Sigmoid",       xavier_init,                                     sigmoid),
    ("Kaiming + ReLU",         kaiming_init,                                    relu),
]
print(f"{'戦略':<28} {'L1':>10} {'L10':>10} {'L25':>10} {'L50':>10}")
for name, init_fn, act in configs:
    m = forward_deep(init_fn, act)
    row = f"{name:<28}"
    for idx in [0, 9, 24, 49]:
        v = m[idx]
        if   v > 1e6: row += f" {'EXPLODED':>10}"
        elif v < 1e-6: row += f" {'VANISHED':>10}"
        else:          row += f" {v:>10.4f}"
    print(row)
```

実行すると、Random $\mathcal{N}(0,1)$ は数層で EXPLODED、Random $\mathcal{N}(0,0.01)$ は VANISHED、Xavier と Kaiming のみが 50 層通して規模を保つことが**数値で確認**できます。

---

# Use It — PyTorch

```python
import torch
import torch.nn as nn

layer = nn.Linear(512, 256)

# Xavier（シグモイド/tanh 用）
nn.init.xavier_uniform_(layer.weight)
nn.init.xavier_normal_(layer.weight)

# Kaiming（ReLU/GELU 用）
nn.init.kaiming_uniform_(layer.weight, nonlinearity='relu')
nn.init.kaiming_normal_(layer.weight, nonlinearity='relu')

# バイアスは通常 0 で初期化
nn.init.zeros_(layer.bias)
```

`nn.Linear(512, 256)` を呼ぶと、**PyTorch はデフォルトで Kaiming uniform で初期化**します——
だから「だいたいのネットがそのまま動く」のは PyTorch が正しい選択をしているから。
ただし**20 層を超える独自アーキテクチャを組むときは、デフォルトに頼らず明示的に初期化**すべきです。

Transformer では HuggingFace モデルが `_init_weights` メソッドで処理します。
ゼロから Transformer を組むなら、GPT-2 の残差スケーリング（$1/\sqrt{2N}$）を自分で入れる必要があります：

```python
class TransformerBlock(nn.Module):
    def __init__(self, dim, n_layers):
        super().__init__()
        self.attn = nn.Linear(dim, dim)
        self.ff = nn.Linear(dim, dim)
        scale = 1.0 / math.sqrt(2 * n_layers)
        nn.init.normal_(self.attn.weight, std=scale)            # 残差出力をスケールダウン
        nn.init.normal_(self.ff.weight, std=scale)
```

---

# AIとのつながり

| 概念 | どこで使われるか |
|---|---|
| Kaiming 初期化 | ResNet, ViT, CNN——ReLU/GELU 系すべて |
| Xavier 初期化 | LSTM, RNN（tanh 系）、古典的なシグモイドネット |
| GPT-2 残差スケーリング | LLaMA, GPT, Falcon——全主要 LLM |
| 対称性破り | あらゆるネットの根本的要件 |
| 分散伝播の理論 | Batch Norm, Layer Norm の動機 |
| 直交初期化 | 深い RNN、特殊な Transformer 変種 |
| 死んだネットの診断 | 訓練が始まらないときの第一の確認項目 |

---

# 演習

1. **LeCun 初期化**（$\text{Var}(w) = 1/n_{\text{in}}$、SELU 用）を追加。50 層を LeCun + tanh で実験し、Xavier + tanh と比較せよ。
2. **GPT-2 残差スケーリング**を実装：各層の出力を $1/\sqrt{2N}$ で乗じてから残差に加える。スケーリングあり／なしで残差規模の成長速度を比較。
3. **初期化健診関数**を作れ：層次元と活性化関数を入力に取り、正しい初期化を推奨し、現在の初期化が問題を起こすか警告する。
4. fan_in = 16 vs fan_in = 1024 で実験。Xavier/Kaiming は fan_in に適応するが random はしない——層が大きくなるほど「動く／壊れる」の境界が狭くなることを示せ。
5. **直交初期化**を実装：ランダム行列を作り SVD で分解、直交行列 U を使う。50 層 ReLU ネットで Kaiming と比較。

---

# 用語集

| 用語 | よく言われる説明 | 本当の意味 |
|---|---|---|
| 重み初期化 | 「重みをランダムに設定」 | 訓練可能か否かを決める戦略。スケールが命 |
| 対称性破り | 「ニューロンを別々にする」 | ランダム初期化で各ニューロンが別の特徴を学べるようにする |
| fan_in | 「入力の数」 | 層への入力数。出力分散が累積する係数 |
| fan_out | 「出力の数」 | 層からの出力数。逆伝播での勾配分散維持に関係 |
| Xavier/Glorot | 「シグモイド用初期化」 | $\text{Var}(w) = 2/(n_{\text{in}} + n_{\text{out}})$。順・逆両方向の分散を保存 |
| Kaiming/He | 「ReLU 用初期化」 | $\text{Var}(w) = 2/n_{\text{in}}$。ReLU が半分を殺すことを補償 |
| 分散伝播 | 「信号がどう増減するか」 | 層ごとの活性化分散の数学的解析。初期化と Norm の理論的基礎 |
| 残差スケーリング | 「GPT-2 の初期化技」 | 残差出力を $1/\sqrt{2N}$ 倍。$N$ 層の Transformer で分散爆発を防ぐ |
| 死んだネット | 「何も学ばない」 | 不適切な初期化で全勾配が 0、または全活性化が飽和する状態 |
| 活性化爆発 | 「値が無限大」 | 重み分散が大きすぎ、活性化が層ごとに指数的に成長 |

---

# さらに学ぶ

- Glorot & Bengio (2010): "Understanding the difficulty of training deep feedforward neural networks" — Xavier 原論文
- He et al. (2015): "Delving Deep into Rectifiers" — Kaiming 初期化を導入
- Radford et al. (2019): GPT-2 paper — 残差スケーリングを導入
- Mishkin & Matas (2016): "All You Need is a Good Init" — 経験的な層ごと単位分散初期化
