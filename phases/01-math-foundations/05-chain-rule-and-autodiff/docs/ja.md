---
title: "連鎖律と自動微分"
subtitle: "連鎖律は、学習するすべてのニューラルネットを動かすエンジンである"
author: "AI Engineering from Scratch — Phase 1 / Lesson 05"
lang: ja
---

# はじめに — なぜ自動微分なのか

単純な関数の微分はもう計算できます。しかしニューラルネットは単純な関数ではありません。
**何百もの関数を合成したもの**です——行列積、バイアス加算、活性化、また行列積、ソフトマックス、
交差エントロピー損失。出力は「関数の関数の関数」になっています。

ネットワークを学習させるには、**損失の、すべての重みに関する勾配**が必要です。
これを手で計算するのは数百万パラメータでは不可能。数値微分（有限差分）では遅すぎます。

連鎖律が数学を、**自動微分（autodiff）**がアルゴリズムを与えます。
両者を合わせると、任意の関数合成について、**順伝播1回分とほぼ同じ時間で正確な勾配**を計算できます。
これが PyTorch・TensorFlow・JAX の仕組みです。ここではそのミニ版をゼロから作ります。

ゴールは次の4つです。

- 演算を記録し逆方向自動微分で勾配を計算する最小の autograd エンジン（`Value` クラス）を作る
- トポロジカルソートを使い、計算グラフの順伝播・逆伝播を実装する
- 自作 autograd だけで多層パーセプトロン（MLP）を XOR で学習させる
- 数値微分との比較（勾配チェック）で自動微分の正しさを検証する

---

# 1. 連鎖律

$y = f(g(x))$ のとき、$y$ の $x$ に関する微分は次のとおりです。

$$
\frac{dy}{dx} = \frac{dy}{dg}\cdot\frac{dg}{dx} = f'(g(x))\cdot g'(x)
$$

**鎖（チェイン）に沿って局所微分を掛け合わせる**——各リンクが自分の局所微分を寄与します。

例：$y = \sin(x^2)$ なら、$g(x)=x^2,\ g'(x)=2x$、$f(g)=\sin g,\ f'(g)=\cos g$ より

$$
\frac{dy}{dx} = \cos(x^2)\cdot 2x
$$

合成が深くなれば鎖も伸びます。$y=f(g(h(x)))$ なら $\dfrac{dy}{dx}=f'(g(h(x)))\,g'(h(x))\,h'(x)$。
**ニューラルネットの各層は、この鎖の1つのリンク**です。

---

# 2. 計算グラフ

計算グラフは連鎖律を「見える化」します。各演算がノードになり、
値は前向きに流れ（順伝播）、勾配は後ろ向きに流れます（逆伝播）。

例として $y = \mathrm{relu}(x_1 x_2 + b)$ を、$x_1=2,\ x_2=3,\ b=1$ で計算します。

```{=latex}
\begin{center}
\begin{tikzpicture}[>=Stealth, node distance=14mm and 16mm, every node/.style={font=\small}]
  \node (x1) {$x_1=2$};
  \node (x2) [below=of x1] {$x_2=3$};
  \node (mul) [right=of x1, yshift=-7mm, draw, circle] {$\times$};
  \node (b) [below=of mul] {$b=1$};
  \node (add) [right=of mul, draw, circle] {$+$};
  \node (relu) [right=of add, draw, rounded corners, rectangle] {relu};
  \node (y) [right=of relu] {$y=7$};
  \draw[->] (x1) -- (mul);
  \draw[->] (x2) -- (mul);
  \draw[->] (mul) -- (add) node[midway, above]{$a=6$};
  \draw[->] (b) -- (add);
  \draw[->] (add) -- (relu) node[midway, above]{$c=7$};
  \draw[->] (relu) -- (y);
\end{tikzpicture}
\end{center}
```

逆伝播は出力から入力へ勾配を流します。$c=7>0$ なので relu は恒等（微分1）。
各ノードで連鎖律を適用すると、

$$
\frac{dy}{dc}=1,\quad
\frac{dy}{da}=1,\quad
\frac{dy}{db}=1,\quad
\frac{dy}{dx_1}=x_2=3,\quad
\frac{dy}{dx_2}=x_1=2
$$

掛け算ノードの局所微分が「相手の入力値」になる点に注目してください
（$a=x_1 x_2$ なので $\partial a/\partial x_1 = x_2$）。

---

# 3. 順方向モード vs 逆方向モード

連鎖律をグラフに適用するには2つの方向があります。

- **順方向モード（forward mode）**：入力から出発し、$dx/dx=1$ を種にして前へ伝播。入力が少なく出力が多いときに有利。
- **逆方向モード（reverse mode）**：出力から出発し、$dy/dy=1$ を種にして後ろへ伝播。入力が多く出力が少ないときに有利。

$y=\sin(x^2)$ を $x=2$ で見ると、どちらも同じ答え $\cos(4)\cdot 4 \approx -2.615$ に達します。

| モード | 種 | 向き | 得意な状況 |
|---|---|---|---|
| 順方向 | $dx_i/dx_i = 1$ | 入力 → 出力 | 入力が少なく出力が多い |
| 逆方向 | $dy/dy = 1$ | 出力 → 入力 | 入力が多く出力が少ない（ニューラルネット） |

ニューラルネットは入力（重み）が数百万、出力（損失）が1つ。
**逆方向モードなら、1回の逆伝播ですべての勾配が得られます。**だから誤差逆伝播は逆方向モードを使うのです。

---

# 4. 双対数（順方向モードの実装）

順方向モードは**双対数**で美しく実装できます。$\varepsilon^2 = 0$ となる $\varepsilon$ を使い、
数を $a + b\varepsilon$ の形で表します。$(\text{値},\ \text{微分})$ のペアと思えば十分です。

$$
\begin{aligned}
(a, a') + (b, b') &= (a+b,\ a'+b') \\
(a, a') \times (b, b') &= (ab,\ a'b + ab') \\
\sin(a, a') &= (\sin a,\ \cos a \cdot a')
\end{aligned}
$$

入力変数の微分を $1$ で種付けすれば、微分がすべての演算を通って自動で伝播します。

---

# 5. autograd エンジンに必要な3つのこと

1. **値のラップ**：すべての数を、値と勾配を持つオブジェクトで包む。
2. **グラフの記録**：各演算が、入力と局所勾配関数を記録する。
3. **逆伝播**：グラフをトポロジカルソートし、逆順にたどって各ノードで連鎖律を適用する。

これは PyTorch の `autograd` がやっていることそのものです。
`torch.Tensor` は値を包み、`requires_grad=True` のとき演算を記録し、
`.backward()` で勾配を計算します。グラフは**動的（define-by-run）**で、
順伝播のたびに作り直されます。だから PyTorch はモデル内の `if`/ループに対応できるのです。

---

# Build It — 最小の autograd エンジン

## `Value` クラス

```python
class Value:
    def __init__(self, data, children=(), op=''):
        self.data = data
        self.grad = 0.0
        self._backward = lambda: None    # このノードの局所勾配を流す関数
        self._prev = set(children)       # このノードを生んだ子ノード
        self._op = op
```

## 勾配追跡つきの演算

```python
    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), '+')
        def _backward():
            self.grad  += out.grad        # d(a+b)/da = 1
            other.grad += out.grad        # d(a+b)/db = 1
        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), '*')
        def _backward():
            self.grad  += other.data * out.grad   # d(ab)/da = b
            other.grad += self.data  * out.grad   # d(ab)/db = a
        out._backward = _backward
        return out

    def relu(self):
        out = Value(max(0, self.data), (self,), 'relu')
        def _backward():
            self.grad += (1.0 if out.data > 0 else 0.0) * out.grad
        out._backward = _backward
        return out
```

各演算は**クロージャ**を作り、局所勾配を計算して上流の勾配 `out.grad` を掛けます。
`+=`（加算）にしているのは、1つの値が複数の演算で使われる場合に勾配を**足し合わせる**ためです
（多変数の連鎖律）。

## 逆伝播（トポロジカルソート）

```python
    def backward(self):
        topo, visited = [], set()
        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)
        build_topo(self)

        self.grad = 1.0                  # 種: dy/dy = 1
        for v in reversed(topo):
            v._backward()
```

トポロジカルソートが「各ノードの勾配が、子へ流す前に完全に計算済みである」ことを保証します。

## ミニ MLP を XOR で学習

`tanh`・`__pow__` などを足した完全な `Value` クラスがあれば、PyTorch も NumPy もなしで
ニューラルネットを作れます。ニューロン・層・MLP を組み、`loss.backward()` で全パラメータに勾配が流れます。

```python
import random
random.seed(42)
model = MLP([2, 4, 1])              # 入力2, 隠れ層4, 出力1
xs = [[0, 0], [0, 1], [1, 0], [1, 1]]
ys = [-1, 1, 1, -1]                 # XOR（tanh 用に -1/1）

for step in range(100):
    preds = [model(x) for x in xs]
    loss  = sum((p - y) ** 2 for p, y in zip(preds, ys))
    for p in model.parameters():
        p.grad = 0.0                # 勾配をリセット
    loss.backward()                 # 逆伝播
    for p in model.parameters():
        p.data -= 0.05 * p.grad     # 更新
```

これが **micrograd**——純 Python・自動微分つきの、完全なニューラルネット学習ループです。
商用のディープラーニングフレームワークも、巨大なスケールで同じことをしています。

## 勾配チェック

自動微分が正しいとどう確かめる？ 数値微分と比べます。これが**勾配チェック**です。

```python
def gradient_check(build_expr, x_val, h=1e-7):
    x = Value(x_val); y = build_expr(x); y.backward()
    autodiff_grad = x.grad
    y_plus  = build_expr(Value(x_val + h)).data
    y_minus = build_expr(Value(x_val - h)).data
    numerical_grad = (y_plus - y_minus) / (2 * h)
    return autodiff_grad, numerical_grad, abs(autodiff_grad - numerical_grad)

# 例: f(x) = tanh(x^3 + 2x + 1) で差が < 1e-5 ならOK
```

新しい演算を実装するときは必須です。逆伝播にバグがあれば数値チェックが捕まえます。

| 状況 | 勾配チェックする？ |
|---|---|
| autograd に新しい演算を追加 | 必ずする |
| 収束しない学習ループのデバッグ | まず勾配を確認 |
| 本番学習 | しない（パラメータあたり2回の順伝播で遅すぎる） |
| autograd のユニットテスト | 自動化してする |

---

# Use It — PyTorch で検証

```python
import torch

x1 = torch.tensor(2.0, requires_grad=True)
x2 = torch.tensor(3.0, requires_grad=True)
y = torch.relu(x1 * x2 + 1.0)
y.backward()

print(x1.grad.item())   # 3.0 (= x2)
print(x2.grad.item())   # 2.0 (= x1)
```

自作エンジンと**同じ勾配**になります。数学が同じ——連鎖律による逆方向自動微分——だからです。

---

# AIとのつながり

ここで作った `Value` クラスは、Phase 3 のニューラルネット学習ループの土台です。

| 概念 | どこで使われるか |
|---|---|
| 連鎖律 | あらゆる層の勾配計算 |
| 計算グラフ | PyTorch/JAX の autograd、勾配の流れの可視化 |
| 逆方向モード | 誤差逆伝播（多入力1出力に最適） |
| 勾配累積（`+=`） | 枝分かれするネットワーク、勾配蓄積学習 |
| 勾配チェック | 新しい層・損失関数のデバッグ |

---

# 演習

1. `Value` に `__pow__` を追加し、$\dfrac{d}{dx}x^3$ が $x=2$ で $12.0$ になることを確かめよ。
2. `tanh` を活性化関数として追加し、$\tanh'(0)=1$、$\tanh'(2)\approx 0.0707$ を確かめよ。
3. 単一ニューロン $y=\mathrm{relu}(w_1 x_1 + w_2 x_2 + b)$ の計算グラフを作り、5つの勾配を PyTorch と照合せよ。
4. 双対数で順方向モード自動微分を実装し、逆方向モードと同じ微分が得られることを確かめよ。

---

# 用語集

| 用語 | よく言われる説明 | 本当の意味 |
|---|---|---|
| 連鎖律 | 「微分を掛ける」 | 合成関数の微分は、各関数の局所微分を正しい点で評価して掛けたもの |
| 計算グラフ | 「ネットワーク図」 | ノードが演算、辺が値（順）や勾配（逆）を運ぶ有向非巡回グラフ |
| 順方向モード | 「微分を前へ押す」 | 入力→出力へ微分を伝播。入力変数ごとに1回 |
| 逆方向モード | 「逆伝播」 | 出力→入力へ勾配を伝播。出力変数ごとに1回 |
| autograd | 「自動勾配」 | 演算を記録しグラフを作り、連鎖律で正確な勾配を計算する仕組み |
| 双対数 | 「値＋微分」 | $a+b\varepsilon$（$\varepsilon^2=0$）。演算を通して微分情報を運ぶ |
| トポロジカルソート | 「依存順」 | すべての依存先の後に来るようノードを並べる。正しい勾配伝播に必須 |
| 勾配累積 | 「置換でなく加算」 | 値が複数演算に入るとき、勾配は入ってくる寄与の総和 |
| 動的グラフ | 「define-by-run」 | 順伝播のたびに作り直すグラフ。モデル内の制御フローを許す（PyTorch流） |
| 勾配チェック | 「数値検証」 | 自動微分の勾配を数値微分と比べて正しさを確認。デバッグに必須 |

---

# さらに学ぶ

- [3Blue1Brown: Backpropagation calculus](https://www.youtube.com/watch?v=tIeHLnjs5U8) — ニューラルネットにおける連鎖律の視覚的説明
- [PyTorch Autograd mechanics](https://pytorch.org/docs/stable/notes/autograd.html) — 本物の仕組み
- [Baydin et al., Automatic Differentiation in ML: a Survey](https://arxiv.org/abs/1502.05767) — 包括的なリファレンス
