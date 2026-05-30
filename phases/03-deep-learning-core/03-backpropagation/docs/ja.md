---
title: "誤差逆伝播をゼロから"
subtitle: "誤差逆伝播は学習を可能にするアルゴリズム。これなしでは、ニューラルネットは高価な乱数発生器に過ぎない"
author: "AI Engineering from Scratch — Phase 3 / Lesson 03"
lang: ja
---

# はじめに — 230万の重みをどう更新するか

ネットワークの単一隠れ層が入力768・出力3072。重みは**2,359,296個**。誤った予測をしました。
どの重みが誤差の原因か？ 1つずつ試せば230万回の順伝播が必要。
**誤差逆伝播は単一の逆伝播ですべての勾配を計算します**。これは最適化ではなく、**訓練可能か不可能かの差**です。

素朴な方法：1つの重みを微小に動かし、順伝播を再実行し、損失の変化を測る。
これを全重みで繰り返し、訓練ステップが数千、データが数百万なら**地質学的な時間**が必要です。

逆伝播がこれを解決します。1回の順伝播、1回の逆伝播で全勾配を計算。
鍵は**連鎖律を計算グラフに体系的に適用**すること——これが深層学習を実用化したアルゴリズムです。

ゴールは次の4つです。

- 計算グラフを構築しトポロジカルソートで勾配を計算する Value ベースの自動微分エンジンを実装する
- 連鎖律で加算・乗算・シグモイドの逆向きパスを導く
- ゼロから作った逆伝播エンジンだけで XOR と円分類を多層ネットで学習する
- 深いシグモイドネットでの勾配消失問題を特定し、勾配が指数的に縮む理由を説明する

---

# 1. 計算グラフと連鎖律

連鎖律の復習：$y = f(g(x))$ なら $dy/dx = f'(g(x))\cdot g'(x)$。
ニューラルネットでは「鎖」は入力から損失への一連の演算。各層が重みを掛け、バイアスを足し、活性化を通す。
**逆伝播はこの鎖を後ろ向きにたどり、各演算が誤差にどう寄与したかを計算します**。

各順伝播はグラフを構築：各ノードが演算（×、＋、シグモイド）、各エッジが値（前向き）と勾配（後向き）を運びます。

```{=latex}
\begin{center}
\begin{tikzpicture}[>=Stealth, scale=1.0, font=\scriptsize,
  op/.style={draw, circle, fill=blue!10, minimum size=6mm, inner sep=0pt},
  val/.style={font=\small}]
  \node[val] (x) at (-0.5,0.7) {$x$};
  \node[val] (w) at (-0.5,1.5) {$w$};
  \node[val] (b) at (-0.5,-0.2) {$b$};
  \node[op] (mul) at (1.2,1.1) {$\times$};
  \node[op] (add) at (3.0,0.5) {$+$};
  \node[op] (sig) at (4.8,0.5) {$\sigma$};
  \node[val] (y) at (6.5,0.5) {$L$};
  \node[val] (t) at (6.5,1.4) {target};
  % forward（黒）
  \draw[->] (x) -- (mul);  \draw[->] (w) -- (mul);
  \draw[->] (mul) -- (add) node[midway, above, font=\tiny]{$z_1{=}wx$};
  \draw[->] (b) -- (add);
  \draw[->] (add) -- (sig) node[midway, above, font=\tiny]{$z_2$};
  \draw[->] (sig) -- (y) node[midway, above, font=\tiny]{$a$};
  \draw[->] (t) -- (y);
  % backward（赤）
  \draw[->, red!70, dashed] (4.9,0.15) to[bend right=20] (3.1,0.15)
    node[midway, below, font=\tiny]{$\frac{\partial L}{\partial z_2}$};
  \draw[->, red!70, dashed] (3.1,0.15) to[bend right=20] (1.3,0.7)
    node[midway, below, font=\tiny]{$\frac{\partial L}{\partial z_1}$};
  \draw[->, red!70, dashed] (6.4,0.2) to[bend right=20] (4.9,0.15)
    node[midway, below, font=\tiny]{$\frac{\partial L}{\partial a}$};
  \node[font=\tiny, gray] at (3.5,-0.75) {黒 = 順伝播の値、赤 = 逆伝播の勾配};
\end{tikzpicture}
\end{center}
```

**順伝播**：値が左→右に流れる。$x, w \to z_1 = wx \to z_2 = z_1 + b \to a = \sigma(z_2) \to L$。
**逆伝播**：勾配が右→左に流れる。$\partial L/\partial a$ から始め、$\partial a/\partial z_2$ を掛けて $\partial L/\partial z_2$、
分岐して $\partial L/\partial b$ と $\partial L/\partial z_1$、さらに $\partial L/\partial w = \partial L/\partial z_1 \cdot x$。

**各ノードの逆向きの仕事**：上から来た勾配に**局所微分**を掛けて下へ渡す。それだけ。

順伝播はすべての中間値（$z$、$a$、各層の入力）を保存します——
逆伝播がそれらを必要とするからです。これは**メモリと計算のトレードオフ**：活性化を保存する代わりに、何百万回ではなく1回で済ませる。

---

# 2. 2層ネットワークの勾配を導く

順伝播：

$$
z_1 = W_1 x + b_1,\quad a_1 = \sigma(z_1),\quad
z_2 = W_2 a_1 + b_2,\quad a_2 = \sigma(z_2),\quad L = (a_2 - y)^2
$$

連鎖律をステップごとに適用すると、

$$
\frac{\partial L}{\partial a_2} = 2(a_2 - y), \quad
\frac{\partial L}{\partial z_2} = \frac{\partial L}{\partial a_2}\cdot a_2(1 - a_2)
$$

$$
\frac{\partial L}{\partial W_2} = \frac{\partial L}{\partial z_2}\cdot a_1, \quad
\frac{\partial L}{\partial a_1} = \frac{\partial L}{\partial z_2}\cdot W_2
$$

$$
\frac{\partial L}{\partial z_1} = \frac{\partial L}{\partial a_1}\cdot a_1(1 - a_1), \quad
\frac{\partial L}{\partial W_1} = \frac{\partial L}{\partial z_1}\cdot x
$$

**すべての勾配は損失から遡る局所微分の積**——それが逆伝播のすべてです。

---

# 3. 勾配消失問題

各層で勾配にシグモイド微分が掛かります。シグモイド微分 $\sigma(z)(1-\sigma(z))$ は最大 0.25（$z=0$ で）。
3層深い：$\le 0.25^3 = 0.0156$。10層深い：$\le 0.25^{10} = 10^{-6}$。

**早い層は受け取る勾配がほぼゼロで、ほとんど学習しません**——これが**勾配消失問題**。
深いシグモイドネットがほぼ訓練不可能な理由です。逆伝播は完璧に動いていますが、**通すものに問題**があります。
修正（ReLU など）は次レッスンです。

---

# Build It — 自分の手で作る

## Value ノードと演算

各数は `Value` になり、データ・勾配・どう作られたか（後方計算法）を保持します。

```python
class Value:
    def __init__(self, data, children=(), op=''):
        self.data = data
        self.grad = 0.0
        self._backward = lambda: None              # 最初は無演算
        self._children = set(children)
        self._op = op

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), '+')
        def _backward():
            self.grad  += out.grad                  # d(a+b)/da = 1
            other.grad += out.grad
        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), '*')
        def _backward():
            self.grad  += other.data * out.grad     # d(ab)/da = b
            other.grad += self.data  * out.grad     # d(ab)/db = a
        out._backward = _backward
        return out

    def sigmoid(self):
        import math
        x = max(-500, min(500, self.data))
        s = 1.0 / (1.0 + math.exp(-x))
        out = Value(s, (self,), 'sigmoid')
        def _backward():
            self.grad += s * (1 - s) * out.grad     # σ'(z) = σ(z)(1-σ(z))
        out._backward = _backward
        return out
```

`+=` が重要——1つの `Value` が複数演算に使われると、勾配は全経路からの合計になります（多変数連鎖律）。

## 逆伝播：トポロジカルソート

```python
    def backward(self):
        topo, visited = [], set()
        def build(v):
            if v not in visited:
                visited.add(v)
                for c in v._children:
                    build(c)
                topo.append(v)
        build(self)
        self.grad = 1.0                              # dL/dL = 1（種）
        for v in reversed(topo):
            v._backward()                            # 局所微分を伝播
```

トポロジカルソートが「ノードの勾配は子へ伝播する前に完全に蓄積される」ことを保証します。

## ニューロン・層・ネットワークと XOR 訓練

```python
import random

class Neuron:
    def __init__(self, n_inputs):
        scale = (2.0 / n_inputs) ** 0.5             # 重み初期化（次レッスンで詳説）
        self.w = [Value(random.uniform(-scale, scale)) for _ in range(n_inputs)]
        self.b = Value(0.0)
    def __call__(self, x):
        z = sum((wi * xi for wi, xi in zip(self.w, x)), self.b)
        return z.sigmoid()
    def parameters(self):
        return self.w + [self.b]

class Network:
    def __init__(self, sizes):
        self.layers = [[Neuron(sizes[i]) for _ in range(sizes[i+1])]
                       for i in range(len(sizes)-1)]
    def __call__(self, x):
        for layer in self.layers:
            x = [n(x) for n in layer]
        return x[0] if len(x) == 1 else x
    def parameters(self):
        return [p for L in self.layers for n in L for p in n.parameters()]
    def zero_grad(self):
        for p in self.parameters():
            p.grad = 0.0

random.seed(42)
net = Network([2, 4, 1])
data = [((0,0), 0.0), ((0,1), 1.0), ((1,0), 1.0), ((1,1), 0.0)]

for epoch in range(1000):
    total = Value(0.0)
    for inp, target in data:
        pred = net([Value(v) for v in inp])
        diff = pred + Value(-target)
        total = total + diff * diff                 # MSE 損失
    net.zero_grad()
    total.backward()                                # ここで全勾配が計算される
    for p in net.parameters():
        p.data -= 1.0 * p.grad                      # SGD 更新
```

`total.backward()` が1ステップで全勾配を計算します。`zero_grad()` を忘れると勾配が累積してしまうので注意。

---

# Use It — PyTorch

```python
import torch.nn as nn, torch
model = nn.Sequential(nn.Linear(2, 4), nn.Sigmoid(), nn.Linear(4, 1), nn.Sigmoid())
opt = torch.optim.SGD(model.parameters(), lr=1.0)
loss_fn = nn.MSELoss()

X = torch.tensor([[0,0],[0,1],[1,0],[1,1]], dtype=torch.float32)
y = torch.tensor([[0],[1],[1],[0]], dtype=torch.float32)
for _ in range(1000):
    opt.zero_grad()
    loss_fn(model(X), y).backward()                  # = total.backward()
    opt.step()                                       # = p.data -= lr * p.grad
```

`loss.backward()` が自作の `total.backward()`、`optimizer.step()` が手動の `p.data -= lr * p.grad`、
`optimizer.zero_grad()` が `net.zero_grad()`。**同じアルゴリズム、産業強度の実装**。
PyTorch は GPU・混合精度・勾配チェックポイント・数百の層を扱いますが、逆伝播は同じ連鎖律です。

---

# AIとのつながり

| 概念 | どこで使われるか |
|---|---|
| 自動微分（autograd） | PyTorch/JAX/TensorFlow の中核 |
| 計算グラフ | 動的（PyTorch）・静的（TF1）の違いの基礎 |
| 連鎖律 | あらゆる深層学習の学習 |
| 勾配消失 | 深いネットの訓練問題、ReLU/正規化の動機 |
| トポロジカルソート | 任意の計算 DAG の正しい逆伝播 |
| 勾配累積 | バッチ更新・分散学習 |

---

# 演習

1. `__sub__` と `__neg__` を `Value` に追加。$(a-b)^2$ の勾配が手計算と一致するか確認。
2. `relu` を追加（$\max(0,x)$、微分は $x>0$ で 1 else 0）。シグモイドを ReLU に置き換え XOR を再訓練。収束速度を比較せよ。
3. `__pow__` を追加し、`mse_loss` を `(pred - target) ** 2` で書き直して同一勾配を確認。
4. 学習ループに勾配クリッピング（[-1, 1]）を追加。4層以上の深いシグモイドネットで損失曲線を比較せよ。
5. XOR 訓練後、全パラメータの勾配を表示。どの層が最小勾配を持つか——勾配消失を実証せよ。

---

# 用語集

| 用語 | よく言われる説明 | 本当の意味 |
|---|---|---|
| 逆伝播 | 「ネットが学習する」 | 連鎖律を計算グラフに後ろ向きに適用し、全重みの $dL/dw$ を計算 |
| 計算グラフ | 「ネット構造」 | ノードが演算、辺が値（前）と勾配（後）を運ぶ有向非巡回グラフ |
| 連鎖律 | 「微分を掛ける」 | $y=f(g(x))\Rightarrow dy/dx=f'(g(x))g'(x)$——逆伝播の数学的基礎 |
| 勾配 | 「最急上昇の方向」 | 損失の各パラメータに関する偏微分 |
| 勾配消失 | 「深いネットが学ばない」 | シグモイドのような飽和活性化で勾配が層ごとに指数的に縮む |
| 順伝播 | 「ネットを実行」 | 入力を各層に順に適用し中間値を保存 |
| 逆伝播パス | 「勾配を計算」 | 計算グラフを逆順に辿り、連鎖律で勾配を累積 |
| 学習率 | 「どれだけ速く学ぶか」 | 重み更新の歩幅：$w \leftarrow w - \eta \nabla L$ |
| トポロジカルソート | 「正しい順序」 | 依存先より後にノードが来る並び——勾配の正しい累積に必須 |
| 自動微分 | 「自動勾配計算」 | 順伝播でグラフを作り自動で勾配を計算（PyTorch の autograd） |

---

# さらに学ぶ

- Rumelhart, Hinton & Williams (1986): "Learning representations by back-propagating errors" — 逆伝播を主流にした論文
- [3Blue1Brown: Neural Networks シリーズ](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi) — 逆伝播と勾配流の最良の視覚的解説
- [Karpathy: micrograd](https://github.com/karpathy/micrograd) — 100行で書かれた本格的な autograd エンジン
