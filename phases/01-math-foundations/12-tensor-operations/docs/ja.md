---
title: "テンソル演算"
subtitle: "テンソルはデータと深層学習の共通言語。すべての画像・文・勾配がそこを流れる"
author: "AI Engineering from Scratch — Phase 1 / Lesson 12"
lang: ja
---

# はじめに — 形状エラーとの戦い

Transformer を作り、順伝播はきれいに見える。実行すると——
`RuntimeError: mat1 and mat2 shapes cannot be multiplied (32x768 and 512x768)`。
形状をにらむ。転置を試す。今度は `Expected 4D input (got 3D input)`。unsqueeze を足す。別の所が壊れる。

**形状エラーは深層学習コードで最も多いバグ**です。概念的に難しくはありません——
各演算には形状の契約があります——が、すぐに積み重なります。
Transformer には reshape・transpose・broadcast が何十も連なり、軸を1つ間違えるとエラーが連鎖します。
さらに悪いことに、エラーを投げずに**間違った軸でブロードキャストして静かにゴミを出す**こともあります。

行列は2つの集合の関係しか扱えません。現実のデータは2次元に収まりません。
32枚の RGB 画像（224×224）は4次元テンソル $(32, 3, 224, 224)$。
12ヘッドの自己注意も4次元 $(\text{batch}, \text{heads}, \text{seq}, \text{dim})$。
任意の次元数に一般化し、すべての次元できれいに合成できるデータ構造——それが**テンソル**です。

ゴールは次の4つです。

- 形状・ストライド・reshape・transpose・要素ごと演算を持つテンソルクラスをゼロから実装する
- ブロードキャスト規則を適用し、データをコピーせず異なる形状のテンソルを演算する
- ドット積・行列積・外積・バッチ演算の einsum 式を書く
- マルチヘッド注意の各ステップを通して、正確なテンソル形状を追跡する

---

# 1. テンソルとは

テンソルは、一様なデータ型を持つ多次元配列です。次元の数を**ランク（階数）**、各次元を**軸（axis）**、
各軸のサイズを並べたタプルを**形状（shape）**と呼びます。

```{=latex}
\begin{center}
\begin{tikzpicture}[>=Stealth, scale=0.9, every node/.style={font=\footnotesize}]
  % スカラー
  \filldraw[blue!60] (0,0.4) circle (2pt);
  \node at (0,-0.4) {スカラー};
  \node at (0,-0.8) {rank 0};
  % ベクトル
  \begin{scope}[xshift=2cm]
    \foreach \y in {0,0.3,0.6} \filldraw[blue!60] (0,\y+0.1) rectangle (0.3,\y+0.3);
    \node at (0.15,-0.4) {ベクトル};
    \node at (0.15,-0.8) {rank 1};
  \end{scope}
  % 行列
  \begin{scope}[xshift=4cm]
    \foreach \x in {0,0.3} \foreach \y in {0,0.3,0.6}
      \filldraw[blue!40] (\x,\y+0.1) rectangle (\x+0.3,\y+0.3);
    \node at (0.3,-0.4) {行列};
    \node at (0.3,-0.8) {rank 2};
  \end{scope}
  % 3Dテンソル（キューブ）
  \begin{scope}[xshift=6.5cm]
    \draw[fill=blue!20] (0,0) rectangle (0.7,0.7);
    \draw[fill=blue!30] (0,0.7) -- (0.25,0.95) -- (0.95,0.95) -- (0.7,0.7) -- cycle;
    \draw[fill=blue!15] (0.7,0) -- (0.95,0.25) -- (0.95,0.95) -- (0.7,0.7) -- cycle;
    \node at (0.35,-0.4) {3Dテンソル};
    \node at (0.35,-0.8) {rank 3};
  \end{scope}
\end{tikzpicture}
\end{center}
```

全要素数は各サイズの積です。形状 $(2,3,4)$ なら $2\times3\times4=24$ 要素。

---

# 2. 深層学習でのテンソル形状

データ型ごとに、慣習的なテンソル形状があります。

| 用途 | 形状 | 例 |
|---|---|---|
| 画像（Vision） | $(B, C, H, W)$ | $(32, 3, 224, 224)$ |
| 系列（NLP） | $(B, T, D)$ | $(16, 128, 768)$ |
| 注意（Attention） | $(B, H, T, D)$ | $(16, 12, 128, 64)$ |
| 線形層の重み | $(\text{out}, \text{in})$ | — |
| Conv2D の重み | $(\text{out}_c, \text{in}_c, k_H, k_W)$ | — |

PyTorch は **NCHW**（チャンネル先）、TensorFlow は既定で **NHWC**（チャンネル後）。
レイアウトの不一致は、静かな速度低下やエラーを招きます。

---

# 3. メモリレイアウトとストライド

2次元配列もメモリ上は1次元のバイト列です。**ストライド**は「各軸に沿って1歩進むのに何要素飛ばすか」を表します。

形状 $(3, 4)$ の行優先（C order）なら、ストライドは $(4, 1)$——
1行進むには4要素、1列進むには1要素飛ばします。

$$
\text{平坦位置} = \sum_i (\text{インデックス}_i \times \text{ストライド}_i)
$$

**転置はデータを動かしません**。ストライドを入れ替えるだけで、テンソルは**非連続（non-contiguous）**になります
（1行分の要素がメモリ上で隣り合わなくなる）。PyTorch では非連続テンソルに `view` が失敗するので、
`reshape` を使うか `.contiguous()` を先に呼びます。

---

# 4. ブロードキャスト規則

ブロードキャストは、データをコピーせず異なる形状のテンソルを演算します。規則は単純です——
**右から揃え、各次元は「等しい」か「片方が1」なら互換**。足りない次元は左に1を補います。

$$
\begin{array}{rl}
A: & (8,\ 1,\ 6,\ 1) \\
B: & \phantom{(8,\ } (7,\ 1,\ 5) \\
\text{$B$ を補完}: & (1,\ 7,\ 1,\ 5) \\
\hline
\text{結果}: & (8,\ 7,\ 6,\ 5)
\end{array}
$$

バイアスベクトル $(D,)$ をバッチ $(B, T, D)$ に足すには、$(1, 1, D)$ へ unsqueeze します。

---

# 5. einsum — 万能のテンソル演算

アインシュタインの縮約記法は、各軸に文字を付けます。
**入力にあって出力にない軸は和を取り（縮約）、両方にある軸は残します。**

主なパターン：

| 式 | 演算 |
|---|---|
| `i,i->` | ドット積 |
| `i,j->ij` | 外積 |
| `ii->` | トレース（対角和） |
| `ij->ji` | 転置 |
| `ik,kj->ij` | 行列積（$k$ を縮約） |
| `bij,bjk->bik` | バッチ行列積 |
| `bhtd,bhsd->bhts` | 注意スコア |

縮約の計算コストは、（残す軸と縮約する軸すべての）インデックスサイズの積です。
`bij,bjk->bik` で $B{=}32, I{=}128, J{=}64, K{=}128$ なら $32\cdot128\cdot64\cdot128 \approx 3{,}355$ 万回の積和。

---

# Build It — テンソルクラスをゼロから

## ストレージとストライド

```python
from functools import reduce

class Tensor:
    def __init__(self, data, shape):
        self._data = data                      # 平坦な数のリスト
        self._shape = tuple(shape)
        self._strides = self._compute_strides(self._shape)

    @staticmethod
    def _compute_strides(shape):
        strides = [1] * len(shape)
        for i in range(len(shape) - 2, -1, -1):
            strides[i] = strides[i + 1] * shape[i + 1]   # 右の軸から積み上げる
        return tuple(strides)

t = Tensor(list(range(12)), shape=(3, 4))
print(t._strides)            # (4, 1): 1行=4要素、1列=1要素
```

## reshape・転置（ストライドだけ動かす）

```python
import numpy as np

a = np.arange(12).reshape(2, 6)
print(a.reshape(3, 4).shape)        # (3, 4) — 要素順は不変
print(a.reshape(-1, 3).shape)       # (4, 3) — -1 は自動推論

m = np.arange(6).reshape(2, 3)
print(m.T.shape, m.T.strides)       # (3, 2) — データは動かず strides が入れ替わる
# 非連続なので view は不可。reshape か .copy() / np.ascontiguousarray を使う
```

## ブロードキャストと einsum

```python
# バイアス加算（ブロードキャスト）
activations = np.random.randn(4, 3)
bias = np.array([0.1, 0.2, 0.3])
print((activations + bias).shape)          # (4, 3) — bias が各行に放送される

# einsum ギャラリー
a, b = np.array([1., 2., 3.]), np.array([4., 5., 6.])
print(np.einsum("i,i->", a, b))            # ドット積 = 32.0
print(np.einsum("i,j->ij", a, b).shape)    # 外積 (3, 3)
A = np.random.randn(3, 2); B = np.random.randn(2, 4)
print(np.einsum("ik,kj->ij", A, B).shape)  # 行列積 (3, 4)
```

## マルチヘッド注意（einsum で端から端まで）

```python
def softmax(x, axis=-1):
    e = np.exp(x - x.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)

B, H, T, D = 2, 4, 8, 16
E = H * D
X   = np.random.randn(B, T, E)
W_q = np.random.randn(E, E) * 0.02
# ... W_k, W_v, W_o も同様

Q = np.einsum("bte,ek->btk", X, W_q).reshape(B, T, H, D).transpose(0, 2, 1, 3)  # ヘッド分割
# K, V も同様に (B, H, T, D)
scores  = np.einsum("bhtd,bhsd->bhts", Q, K) / np.sqrt(D)   # 注意スコア
weights = softmax(scores, axis=-1)
out     = np.einsum("bhts,bhsd->bhtd", weights, V)          # 加重和
concat  = out.transpose(0, 2, 1, 3).reshape(B, T, E)        # ヘッド結合
```

各ステップがテンソル演算です：射影（einsum 行列積）→ ヘッド分割（reshape + transpose）→
スコア（バッチ行列積）→ 加重和（バッチ行列積）→ ヘッド結合（transpose + reshape）。

---

# Use It — NumPy / PyTorch 対応

| 操作 | 自作 Tensor | NumPy | PyTorch |
|---|---|---|---|
| reshape | `t.reshape((3,4))` | `a.reshape(3,4)` | `t.reshape(3,4)` |
| 転置 | `t.transpose(0,1)` | `a.transpose(0,1)` | `t.transpose(0,1)` |
| squeeze | `t.squeeze(0)` | `np.squeeze(a,0)` | `t.squeeze(0)` |
| sum | `t.sum(axis=0)` | `a.sum(axis=0)` | `t.sum(dim=0)` |
| einsum | — | `np.einsum(...)` | `torch.einsum(...)` |

PyTorch は autograd・GPU・最適化 BLAS を加えますが、**形状の意味は同一**です。
自作版を理解していれば、PyTorch の形状エラーが読めるようになります。

各層もすべてテンソル演算です。

| 演算 | テンソル形 | einsum |
|---|---|---|
| 線形層 | $Y = XW^\top + b$ | `"bd,od->bo"` + バイアス |
| 注意 QKV | $Q = XW_q$ | `"btd,dh->bth"` |
| 注意スコア | $QK^\top/\sqrt{d}$ | `"bhtd,bhsd->bhts"` |
| 注意出力 | $\text{softmax}(\text{scores})V$ | `"bhts,bhsd->bhtd"` |
| softmax | $e^x / \sum e^x$ | 要素ごと + 縮約 |

---

# AIとのつながり

| 概念 | どこで使われるか |
|---|---|
| 形状・ランク | あらゆるモデルの入出力、デバッグの基礎 |
| ストライド・連続性 | `view`/`reshape` の違い、性能 |
| ブロードキャスト | バイアス加算、バッチ処理、正規化 |
| einsum | 注意・バッチ行列積を1行で表現 |
| NCHW / NHWC | フレームワーク間の移植、性能 |

---

# 演習

1. **易** — 形状 $(2,3,4)$ のテンソルを $(6,4) \to (24,) \to (2,3,4)$ と reshape し、各段階で平坦データの順序が保たれることを確かめよ。
2. **中** — `Tensor` に `broadcast_to(shape)` を追加し、要素ごと演算前に自動ブロードキャストするようにせよ。$(3,1)$ と $(1,4)$ で $(3,4)$ を作れ。
3. **難** — 最小限の `einsum(subscripts, *tensors)` を実装せよ（ドット積・行列積・外積・転置）。`np.einsum` と比較せよ。
4. **難** — `batch, seq, embed, heads` を受け取り、マルチヘッド注意の各ステップの形状を表示する関数を書け。

---

# 用語集

| 用語 | よく言われる説明 | 本当の意味 |
|---|---|---|
| テンソル | 「次元が多い行列」 | 一様な型・形状・ストライド・演算を持つ多次元配列 |
| ランク | 「次元の数」 | 軸の数。行列はランク2（行列の階数とは別概念） |
| 形状 | 「テンソルの大きさ」 | 各軸のサイズを並べたタプル |
| ストライド | 「メモリの並び方」 | 各軸に1歩進むのに飛ばす要素数 |
| ブロードキャスト | 「形が違っても動く」 | 右から揃え、各次元は等しいか片方が1 |
| 連続（contiguous） | 「普通の並び」 | 要素が論理レイアウト通りメモリ上に隙間なく並ぶ |
| einsum | 「凝った行列積」 | 任意の縮約・外積・トレース・転置を1行で表す記法 |
| view | 「reshape と同じ」 | メモリを共有し形状/ストライドだけ変える。非連続では失敗 |
| 縮約 | 「インデックスで和を取る」 | 共有インデックスを掛けて和を取り、低ランクの結果を作る |
| NCHW / NHWC | 「PyTorch 対 TensorFlow 形式」 | 画像テンソルのメモリレイアウト規約 |

---

# さらに学ぶ

- [NumPy Broadcasting](https://numpy.org/doc/stable/user/basics.broadcasting.html) — 規則と視覚的な例
- [PyTorch Tensor Views](https://pytorch.org/docs/stable/tensor_view.html) — view がコピーになる条件
- [einops](https://github.com/arogozhnikov/einops) — 読みやすく安全なテンソル変形ライブラリ
- [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) — 注意を流れるテンソル形状の可視化
