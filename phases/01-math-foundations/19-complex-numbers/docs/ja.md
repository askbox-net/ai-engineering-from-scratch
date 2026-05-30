---
title: "AI のための複素数"
subtitle: "−1 の平方根は虚ではない。回転・周波数・信号処理の半分を支える鍵である"
author: "AI Engineering from Scratch — Phase 1 / Lesson 19"
lang: ja
---

# はじめに — i はどこにでもいる

フーリエ変換の論文を開くと $i$ だらけ。Transformer の位置エンコーディングを見ると、異なる周波数の $\sin$ と $\cos$——
複素指数の実部と虚部です。量子計算はすべて複素ベクトル空間で表されます。

複素数は抽象的に見えますが、トリックではありません。**回転と振動の自然な言語**です。
何かが回る・振動する・揺れるとき、複素数が正しい道具です。

複素数を理解せずには、離散フーリエ変換も FFT も、現代の言語モデルの **RoPE（回転位置埋め込み）**も、
元の Transformer の正弦波位置エンコーディングがなぜその周波数を使うのかも理解できません。

ゴールは次の4つです。

- 複素演算（加算・乗算・除算・共役）を直交形式と極形式で行う
- オイラーの公式で複素指数と三角関数を相互変換する
- 1の累乗根を使って離散フーリエ変換を実装する
- 複素回転が Transformer の RoPE と正弦波位置エンコーディングを支えることを説明する

---

# 1. 複素数と複素演算

複素数は実部と虚部を持ちます。$i$ は虚数単位で $i^2 = -1$。

$$
z = a + bi
$$

数直線を平面に拡張したものです。

- **加算**：実部・虚部をそれぞれ足す。$(3+2i)+(1+4i) = 4+6i$
- **乗算**：分配法則と $i^2=-1$。$(a+bi)(c+di) = (ac-bd) + (ad+bc)i$
- **共役**：虚部の符号を反転。$\overline{a+bi} = a-bi$。積 $(a+bi)(a-bi) = a^2+b^2$ は常に実数
- **除算**：分母の共役を分子分母に掛けて分母を実数化

---

# 2. 複素平面と極形式

複素平面は各複素数を2D の点に写します（横＝実軸、縦＝虚軸）。
複素数は**点であると同時に原点からのベクトル**——この二重性が幾何で役立ちます。

平面の点は、原点からの距離と正の実軸からの角度でも表せます（**極形式**）。

$$
z = r(\cos\theta + i\sin\theta), \qquad
r = |z| = \sqrt{a^2+b^2}, \quad
\theta = \operatorname{atan2}(b, a)
$$

```{=latex}
\begin{center}
\begin{tikzpicture}[>=Stealth, scale=1.0]
  \draw[->, gray!60] (-0.5,0) -- (4,0) node[right, font=\scriptsize]{実軸};
  \draw[->, gray!60] (0,-0.5) -- (0,3.2) node[above, font=\scriptsize]{虚軸};
  % z = 3 + 2i
  \draw[->, very thick, blue] (0,0) -- (3,2);
  \filldraw[blue] (3,2) circle (1.5pt) node[above right, font=\scriptsize]{$z = 3 + 2i$};
  \draw[gray!50, dashed] (3,0) -- (3,2);
  \draw[gray!50, dashed] (0,2) -- (3,2);
  \node[font=\scriptsize] at (3,-0.25) {$a=3$};
  \node[font=\scriptsize] at (-0.3,2) {$b=2$};
  % r と θ
  \node[blue, font=\scriptsize] at (1.3,1.25) {$r=\sqrt{13}$};
  \draw[->, red] (1,0) arc (0:33.7:1);
  \node[red, font=\scriptsize] at (1.3,0.3) {$\theta$};
\end{tikzpicture}
\end{center}
```

直交形式 $a+bi$ は**加算**に、極形式 $(r, \theta)$ は**乗算**に向きます。

$$
z_1 z_2 = (r_1 r_2)\, e^{i(\theta_1 + \theta_2)} \quad (\text{大きさは積、角度は和})
$$

だから複素数は回転に最適です。**大きさ1の複素数を掛けるのは純粋な回転**です。

---

# 3. オイラーの公式

複素指数と三角関数を結ぶ橋：

$$
e^{i\theta} = \cos\theta + i\sin\theta
$$

$\theta = \pi$ のとき $e^{i\pi} = -1$、すなわち $e^{i\pi} + 1 = 0$——5つの基本定数を1式に結びます。

**$e^{i\theta}$ は $\theta$ が変わると単位円をなぞります**：$\theta{=}0$ で $(1,0)$、$\pi/2$ で $(0,1)$、$\pi$ で $(-1,0)$、$2\pi$ で一周。
**複素指数は回転そのもの**。回転は信号処理と ML のいたる所にあります。

---

# 4. 複素乗算 = 2D 回転

複素数 $(x+yi)$ に $e^{i\theta}$ を掛けると、点 $(x,y)$ が原点まわりに角度 $\theta$ 回転します。

$$
(x+yi)(\cos\theta + i\sin\theta) = (x\cos\theta - y\sin\theta) + (x\sin\theta + y\cos\theta)i
$$

これは回転行列とまったく同じ結果です。

$$
\begin{bmatrix}\cos\theta & -\sin\theta \\ \sin\theta & \cos\theta\end{bmatrix}
\begin{bmatrix}x \\ y\end{bmatrix}
= \begin{bmatrix}x\cos\theta - y\sin\theta \\ x\sin\theta + y\cos\theta\end{bmatrix}
$$

**複素乗算は 2D 回転**であり、回転行列はそれを行列記法で書いただけです。

## i が「虚」でない理由

$i$ は **90度回転演算子**です。実数に $i$ を1回掛けると虚軸へ90度回転、もう1回掛ける（$i^2$）と
さらに90度回って負の実方向——だから $i^2 = -1$。神秘ではなく、2つの4分の1回転からなる半回転です。
回るもの（電磁波・量子状態・信号の振動・位置エンコーディング）はすべて複素数で自然に記述されます。

---

# 5. フェイザーと1の累乗根

複素指数 $e^{i\omega t}$ は、角周波数 $\omega$ で単位円を回る点です。
実部が $\cos\omega t$、虚部が $\sin\omega t$——**正弦波は回転する複素数の影**です。
くねくねした波の代わりに、滑らかに回る矢印（**フェイザー**）を追えます。位相シフトは角度のオフセットになります。

**N 次の1の累乗根**は単位円上に等間隔に並ぶ N 点です。

$$
w_k = e^{2\pi i k / N}, \quad k = 0, 1, \dots, N-1
$$

$N=4$ なら $1, i, -1, -i$（東西南北）。すべて大きさ1で、総和は0（対称で打ち消す）。
この性質が DFT を可逆にします——1の累乗根は周波数領域の直交基底をなします。

---

# 6. DFT と Transformer への接続

信号 $x[0], \dots, x[N-1]$ の**離散フーリエ変換**は、各係数が k 番目の1の累乗根（周波数 k の複素正弦波）との相関です。

$$
X[k] = \sum_{n=0}^{N-1} x[n]\, e^{-2\pi i k n / N}
$$

DFT は信号を N 個の回転フェイザーに分解し、各々の振幅と位相を教えます。

**正弦波位置エンコーディング**（元の Transformer）：

$$
\mathrm{PE}(pos, 2i) = \sin\!\frac{pos}{10000^{2i/d}}, \qquad
\mathrm{PE}(pos, 2i{+}1) = \cos\!\frac{pos}{10000^{2i/d}}
$$

$\sin/\cos$ のペアは、異なる周波数の複素指数の実部と虚部です。
低周波は粗い位置、高周波は細かい位置を符号化し、各位置に固有の「周波数指紋」を与えます。

**RoPE（回転位置埋め込み）**はさらに進み、クエリとキーのベクトルに複素回転を明示的に掛けます。
2トークン間の相対位置が回転角になり、注意が複素乗算を通して相対位置に敏感になります。

| 演算 | 代数形 | 幾何的意味 |
|---|---|---|
| 加算 | $(a+c)+(b+d)i$ | 平面でのベクトル加算 |
| 乗算 | $(ac-bd)+(ad+bc)i$ | 回転＋拡大縮小 |
| 共役 | $a-bi$ | 実軸での反射 |
| 大きさ | $\sqrt{a^2+b^2}$ | 原点からの距離 |
| 位相 | $\operatorname{atan2}(b,a)$ | 正の実軸からの角度 |
| 累乗 | $r^n e^{in\theta}$ | n 回回転、$r^n$ 倍 |

---

# Build It — 自分の手で作る

## 複素数クラス

```python
import math

class Complex:
    def __init__(self, real, imag=0.0):
        self.real, self.imag = real, imag

    def __add__(self, o):
        return Complex(self.real + o.real, self.imag + o.imag)

    def __mul__(self, o):                          # (ac-bd) + (ad+bc)i
        return Complex(self.real*o.real - self.imag*o.imag,
                       self.real*o.imag + self.imag*o.real)

    def magnitude(self):
        return math.hypot(self.real, self.imag)

    def phase(self):
        return math.atan2(self.imag, self.real)

    def conjugate(self):
        return Complex(self.real, -self.imag)

def euler(theta):                                  # e^{iθ} = cosθ + i sinθ
    return Complex(math.cos(theta), math.sin(theta))

print(euler(math.pi).real)                         # ≈ -1（e^{iπ} = -1）
print(euler(1.0).magnitude())                      # 1.0（常に単位円上）
```

## 回転・DFT・1の累乗根

```python
# 点 (3,4) を 45度回転 = 1回の複素乗算（大きさ不変、角度だけ変わる）
rotated = Complex(3, 4) * euler(math.pi / 4)

def dft(signal):                                   # O(N^2) DFT
    N = len(signal)
    out = []
    for k in range(N):
        total = Complex(0, 0)
        for n in range(N):
            total = total + Complex(signal[n]) * euler(-2*math.pi*k*n/N)
        out.append(total)
    return out

def roots_of_unity(N):                             # 単位円上の N 点
    return [euler(2*math.pi*k/N) for k in range(N)]

roots = roots_of_unity(8)
print(sum(r.real for r in roots))                  # ≈ 0（総和は0）
```

DFT → IDFT で元の信号が機械精度で完全復元されます（情報は失われません）。

---

# Use It — Python / NumPy

```python
import numpy as np

z = 3 + 2j                                          # Python は j が虚数単位
print(abs(z), np.angle(z))                          # 大きさと位相

signal = np.sin(2 * np.pi * 5 * np.linspace(0, 1, 128))
spectrum = np.fft.fft(signal)                       # 高速フーリエ変換
print(np.abs(spectrum)[:10])                        # 振幅スペクトル
```

---

# AIとのつながり

| 概念 | どこで使われるか |
|---|---|
| オイラーの公式 / 複素指数 | フーリエ変換、信号処理 |
| 複素乗算 = 回転 | RoPE、位置エンコーディング |
| 1の累乗根 | DFT/FFT の基底 |
| フェイザー | 音声・信号のスペクトル表現 |
| 共役・大きさ | コサイン類似度、信号のパワー |

---

# 演習

1. $(2+3i)(4-i)$ と $(5+2i)/(1-3i)$ を手計算しコードで検証。複素平面に描き、乗算が回転＋拡大縮小であることを確かめよ。
2. $(1,0)$ から始め $e^{i\pi/6}$ を12回掛け、$(1,0)$ に戻ること（正12角形）を確かめよ。
3. $\sin(2\pi\cdot3t) + 0.5\sin(2\pi\cdot7t)$ を32点でサンプルし DFT。周波数3と7にピーク（7は3の半分）が出ることを確かめよ。
4. 8次の1の累乗根を計算し、総和が0、原始根を掛けると次の根になることを確かめよ。
5. ランダムな角度・点で、複素乗算と $2\times2$ 回転行列が同じ結果になることを確かめよ。

---

# 用語集

| 用語 | 意味 |
|---|---|
| 複素数 | $a+bi$（$i^2=-1$）。実部 $a$・虚部 $b$ |
| 虚数単位 | $i$（$i^2=-1$）。哲学的に虚ではなく、回転演算子 |
| 複素平面 | 横＝実・縦＝虚の2D平面（アルガン平面） |
| 大きさ（絶対値） | 原点からの距離 $\sqrt{a^2+b^2}$ |
| 位相（偏角） | 正の実軸からの角度 $\operatorname{atan2}(b,a)$ |
| 共役 | 実軸での鏡映 $a-bi$ |
| 極形式 | $z = r e^{i\theta}$。乗算が容易になる |
| オイラーの公式 | $e^{i\theta}=\cos\theta + i\sin\theta$ |
| フェイザー | 正弦波信号を表す回転する複素数 $e^{i\omega t}$ |
| 1の累乗根 | $e^{2\pi i k/N}$。単位円上の N 等分点 |
| DFT | 1の累乗根で信号を複素正弦波成分に分解 |
| RoPE | 複素乗算で相対位置を符号化する回転位置埋め込み |

---

# さらに学ぶ

- [Visual Introduction to Euler's Formula (BetterExplained)](https://betterexplained.com/articles/intuitive-understanding-of-eulers-formula/) — 重い記法なしの幾何学的直感
- [Su et al.: RoFormer (2021)](https://arxiv.org/abs/2104.09864) — 複素回転を使う RoPE
- [Vaswani et al.: Attention Is All You Need (2017)](https://arxiv.org/abs/1706.03762) — 正弦波位置エンコーディング
- [Needham: Visual Complex Analysis](https://global.oup.com/academic/product/visual-complex-analysis-9780198534464) — 複素数の最良の視覚的解説
