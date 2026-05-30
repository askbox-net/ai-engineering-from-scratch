---
title: "線形代数の直感"
subtitle: "AIモデルは、おしゃれな帽子をかぶった行列計算にすぎない"
author: "AI Engineering from Scratch — Phase 1 / Lesson 01"
lang: ja
---

# はじめに — なぜ線形代数なのか

機械学習の論文を開くと、最初の1ページ目からベクトル・行列・ドット積・変換といった
記号が並びます。線形代数の「直感」がないと、これらはただの記号の羅列にしか見えません。
逆に直感があれば、ニューラルネットワークが実際に何をしているのか
——**空間の中で点を動かしているだけ**だということ——が見えてきます。

数学者になる必要はありません。必要なのは、これらの演算が
**幾何学的に何を意味するか**を見て、それを自分の手でコードに書いてみることだけです。

このレッスンのゴールは次の4つです。

- ベクトルと行列の演算（加算・ドット積・行列積）をPythonでゼロから実装できる
- ドット積・射影・グラム・シュミット法が幾何学的に何をしているか説明できる
- 行簡約を使って、線形独立性・ランク・基底を判定できる
- これらの概念がAIのどこで使われるか（埋め込み・アテンション・LoRA）をつなげられる

---

# 1. ベクトル＝空間の中の「点」であり「向き」

ベクトルとは、ただの数の並びです。しかしその数には意味があります——
**空間の中の座標**を表しているのです。

たとえば2次元ベクトル $\vect{v} = [3, 2]$ は、原点 $(0,0)$ から点 $(3, 2)$ へ向かう矢印だと
考えられます。「右に3、上に2」進んだ場所を指しています。

AIの世界では、ベクトルはあらゆるものを表現します。

- **単語** → 768個の数のベクトル（埋め込み空間における「意味」）
- **画像** → 数百万個のピクセル値からなるベクトル
- **ユーザー** → 好みを並べたベクトル

つまり「単語」も「画像」も「人」も、いったんベクトルにしてしまえば、
すべて同じ数学で扱えるようになります。これがAIの出発点です。

---

# 2. ベクトルの大きさ（ノルム）

ベクトルが「どれだけ長いか」を表すのが**大きさ（magnitude / ノルム）**です。
2次元なら、ピタゴラスの定理そのものです。

$$
\norm{\vect{v}} = \sqrt{v_1^2 + v_2^2 + \cdots + v_n^2}
$$

先ほどの $\vect{v} = [3, 2]$ なら、

$$
\norm{\vect{v}} = \sqrt{3^2 + 2^2} = \sqrt{13} \approx 3.606
$$

このベクトルは「右上の方向」を向き、長さは $\sqrt{13}$ ということになります。
**向き**と**長さ**——ベクトルが持つ情報はこの2つだと覚えておくと、あとが楽です。

---

# 3. ドット積＝「似ているか」を測る

2つのベクトルの**ドット積（内積）**は、対応する成分どうしを掛けて足し合わせたものです。

$$
\vect{a} \cdot \vect{b} = a_1 b_1 + a_2 b_2 + \cdots + a_n b_n
$$

このたった1つの数が、**2つのベクトルがどれだけ同じ方向を向いているか**を教えてくれます。

| ドット積の符号 | 幾何学的な意味 | 解釈 |
|---|---|---|
| $\vect{a}\cdot\vect{b} > 0$ | 同じような方向を向いている | 似ている |
| $\vect{a}\cdot\vect{b} = 0$ | 直交している（90度） | 無関係 |
| $\vect{a}\cdot\vect{b} < 0$ | 反対方向を向いている | 似ていない |

検索エンジン・レコメンドシステム・RAG（検索拡張生成）は、文字どおりこれで動いています。
「ドット積が大きいベクトルを探す」——それが「似ているものを探す」ということなのです。

## コサイン類似度

ドット積は長さの影響を受けるので、純粋に「向きだけ」を比べたいときは
**コサイン類似度**を使います。これはドット積を両者の長さで割ったものです。

$$
\cos\theta = \frac{\vect{a}\cdot\vect{b}}{\norm{\vect{a}}\,\norm{\vect{b}}}
$$

値は $-1$（正反対）から $+1$（完全に同じ向き）の範囲に収まります。
「意味が近い単語ほどコサイン類似度が高い」——これが埋め込み検索の心臓部です。

---

# 4. 行列＝「変換」そのもの

行列は、1つのベクトルを別のベクトルへ**変換**する装置です。
回転させたり、拡大・縮小したり、引き伸ばしたり、影を落としたり（射影）できます。

行列 $M$ にベクトル $\vect{x}$ を掛けると、新しいベクトル $\vect{x}' = M\vect{x}$ が得られます。
つまり「点 $A$、点 $B$ を、行列 $M$ という変換に通すと、点 $A'$、点 $B'$ になる」というわけです。

具体例として、**90度回転**させる行列を見てみましょう。

$$
M = \begin{bmatrix} 0 & -1 \\ 1 & 0 \end{bmatrix},
\qquad
\vect{x} = \begin{bmatrix} 3 \\ 1 \end{bmatrix}
\;\Longrightarrow\;
M\vect{x} = \begin{bmatrix} 0\cdot 3 + (-1)\cdot 1 \\ 1\cdot 3 + 0\cdot 1 \end{bmatrix}
= \begin{bmatrix} -1 \\ 3 \end{bmatrix}
$$

点 $(3, 1)$ が、原点を中心に反時計回りに90度回って $(-1, 3)$ へ移ったことが分かります。

```{=latex}
\begin{center}
\begin{tikzpicture}[>=Stealth, scale=0.9]
  \draw[->, gray!60] (-2.2,0) -- (3.5,0) node[right]{$x$};
  \draw[->, gray!60] (0,-0.5) -- (0,3.5) node[above]{$y$};
  \draw[help lines, gray!20] (-2,0) grid (3,3);
  \draw[->, thick, blue] (0,0) -- (3,1) node[right]{$\vect{x}=(3,1)$};
  \draw[->, thick, red]  (0,0) -- (-1,3) node[above left]{$M\vect{x}=(-1,3)$};
  \draw[->, gray, dashed] (2.0,0.7) arc (18:108:2.1);
  \node[gray] at (1.7,2.1) {$90^\circ$};
\end{tikzpicture}
\end{center}
```

AIにおいて、**行列こそがモデルそのもの**です。

- ニューラルネットの重み → 入力を出力へ変換する行列
- アテンションスコア → 「どこに注目するか」を決める行列
- 埋め込み → 単語をベクトルへ写す行列

---

# 5. 線形独立

あるベクトルの集合が**線形独立**であるとは、
「どのベクトルも、他のベクトルの組み合わせ（足し算と定数倍）では作れない」状態を指します。

たとえば次の3本を見てください。

$$
\vect{v_1} = [1, 0, 0],\quad
\vect{v_2} = [0, 1, 0],\quad
\vect{v_3} = [2, 1, 0]
$$

$\vect{v_1}$ と $\vect{v_2}$ は独立です（互いに作り合えません）。
ところが $\vect{v_3} = 2\vect{v_1} + \vect{v_2}$ なので、$\vect{v_3}$ は他の2本から作れてしまいます。
よって $\{\vect{v_1}, \vect{v_2}, \vect{v_3}\}$ は**線形従属**です。

この3本はすべて $xy$ 平面の上に乗っているため、どう組み合わせても $[0,0,1]$ には
届きません。**3本あるのに、自由度は2次元分しかない**のです。

## なぜAIで重要なのか

データの特徴量（feature）が線形従属だと、モデルが困ります。たとえば

$$
\text{feature}_3 = 2 \cdot \text{feature}_1 + \text{feature}_2
$$

という関係があると、$\text{feature}_3$ を加えてもモデルには**新しい情報がゼロ**です。
それどころか、回帰の正規方程式が特異（解が一意に決まらない）になり、
重みが不安定になります。これが**多重共線性**と呼ばれる問題です。

---

# 6. 基底とランク

**基底（basis）**とは、空間全体を張る（カバーする）ことができる、
線形独立なベクトルの最小セットです。基底に含まれるベクトルの本数が、
その空間の**次元**になります。

3次元空間の標準基底は $\{[1,0,0],\,[0,1,0],\,[0,0,1]\}$ ですが、
独立でさえあればどんな3本でも基底になれます。「基底を選ぶ」とは「座標系を選ぶ」ことなのです。

**ランク（rank）**は、行列の中にある線形独立な列（＝行）の本数です。
ランクが $\min(\text{行数},\,\text{列数})$ より小さいと、その行列は「ランク落ち」しています。

| 状況 | ランク | 機械学習での意味 |
|---|---|---|
| フルランク（$=\min(m,n)$） | 最大 | 最小二乗解が一意に存在。モデルは良条件。 |
| ランク落ち（$<\min(m,n)$） | 最大未満 | 特徴が冗長。重みの解が無数に存在。正則化が必要。 |
| ランク1 | 1 | 全列が1本のベクトルの定数倍。データは直線上に乗る。 |
| ほぼランク落ち（特異値が小さい） | 数値的に低い | 悪条件。わずかなノイズで出力が大きく振れる。SVD打ち切りやリッジ回帰を使う。 |

LoRA（後述）が効くのも、この「ランク」の考え方が下敷きになっています。

---

# 7. 射影（プロジェクション）

ベクトル $\vect{a}$ を $\vect{b}$ の上に**射影する**と、
「$\vect{a}$ のうち $\vect{b}$ 方向の成分」が取り出せます。

$$
\proj_{\vect{b}}(\vect{a}) = \frac{\vect{a}\cdot\vect{b}}{\vect{b}\cdot\vect{b}}\,\vect{b}
$$

残り $\vect{a} - \proj_{\vect{b}}(\vect{a})$ は、$\vect{b}$ と必ず直交します。
この「直交分解」が、最小二乗法の土台になっています。

具体例として $\vect{a} = [3, 4]$ を $\vect{b} = [1, 0]$（＝ $x$ 軸方向）に射影してみましょう。

$$
\proj_{\vect{b}}(\vect{a})
= \frac{3\cdot 1 + 4\cdot 0}{1\cdot 1 + 0\cdot 0}\,[1, 0]
= 3\,[1, 0] = [3, 0]
$$

$y$ 成分がきれいに落ちました。これは最も単純な**次元削減**——
「興味のない方向を捨てる」操作そのものです。

```{=latex}
\begin{center}
\begin{tikzpicture}[>=Stealth, scale=0.9]
  \draw[->, gray!60] (-0.5,0) -- (4.2,0) node[right]{$x$};
  \draw[->, gray!60] (0,-0.5) -- (0,4.6) node[above]{$y$};
  \draw[help lines, gray!20] (0,0) grid (4,4);
  \draw[->, thick, blue] (0,0) -- (3,4) node[above right]{$\vect{a}=(3,4)$};
  \draw[->, thick, gray] (0,0) -- (3.6,0) node[below]{$\vect{b}$方向};
  \draw[->, thick, red]  (0,0) -- (3,0) node[below=8pt]{$\proj_{\vect{b}}(\vect{a})=(3,0)$};
  \draw[dashed, gray] (3,4) -- (3,0);
  \node[gray] at (3.3,2) {残差（直交）};
\end{tikzpicture}
\end{center}
```

射影は機械学習のいたるところに現れます。

- **線形回帰**：観測値を列空間へ射影することが、まさに解になっている
- **PCA**：データを「分散が最大の方向」へ射影する
- **アテンション**：クエリをキーへ射影してスコアを作る

---

# 8. グラム・シュミット法

線形独立なベクトルの集合を、**正規直交基底**へ変換する手続きです。
正規直交とは「すべての長さが1で、どの2本も互いに直交している」状態を指します。

アルゴリズムはこうです。

1. 1本目を正規化する（長さ1にする）
2. 2本目から、1本目への射影を引き算し、残りを正規化する
3. 3本目から、これまでの全ベクトルへの射影を引き算し、正規化する
4. 残りのベクトルについても繰り返す

数式で書くと次のようになります。

$$
\begin{aligned}
\vect{u_1} &= \frac{\vect{v_1}}{\norm{\vect{v_1}}} \\[4pt]
\vect{w_2} &= \vect{v_2} - (\vect{v_2}\cdot\vect{u_1})\,\vect{u_1},
   & \vect{u_2} &= \frac{\vect{w_2}}{\norm{\vect{w_2}}} \\[4pt]
\vect{w_3} &= \vect{v_3} - (\vect{v_3}\cdot\vect{u_1})\,\vect{u_1}
                          - (\vect{v_3}\cdot\vect{u_2})\,\vect{u_2},
   & \vect{u_3} &= \frac{\vect{w_3}}{\norm{\vect{w_3}}}
\end{aligned}
$$

これは内部的に**QR分解**そのものです。$Q$ が正規直交基底、$R$ が射影の係数をまとめたものに
あたります。QR分解は、線形方程式の安定な求解・固有値計算（QRアルゴリズム）・
最小二乗回帰の標準的な数値解法として使われます。

---

# Build It — 自分の手で作る

ライブラリに頼る前に、まず**ゼロから**書いてみます。これが理解の近道です。

## ベクトルクラス（Python）

```python
class Vector:
    def __init__(self, components):
        self.components = list(components)
        self.dim = len(self.components)

    def __add__(self, other):
        return Vector([a + b for a, b in zip(self.components, other.components)])

    def __sub__(self, other):
        return Vector([a - b for a, b in zip(self.components, other.components)])

    def dot(self, other):
        return sum(a * b for a, b in zip(self.components, other.components))

    def magnitude(self):
        return sum(x**2 for x in self.components) ** 0.5

    def normalize(self):
        mag = self.magnitude()
        return Vector([x / mag for x in self.components])

    def cosine_similarity(self, other):
        return self.dot(other) / (self.magnitude() * other.magnitude())


a = Vector([1, 2, 3])
b = Vector([4, 5, 6])
print(f"a + b = {(a + b).components}")
print(f"a · b = {a.dot(b)}")
print(f"|a| = {a.magnitude():.4f}")
print(f"cosine similarity = {a.cosine_similarity(b):.4f}")
```

`dot` メソッドが、第3節で見たドット積の定義そのままになっていることに注目してください。
数式とコードが1対1で対応しています。

## 行列＝変換（90度回転）

```python
class Matrix:
    def __init__(self, rows):
        self.rows = [list(row) for row in rows]
        self.shape = (len(self.rows), len(self.rows[0]))

    def __matmul__(self, vec):
        return Vector([
            sum(self.rows[i][j] * vec.components[j] for j in range(self.shape[1]))
            for i in range(self.shape[0])
        ])


rotation_90 = Matrix([[0, -1], [1, 0]])
point = Vector([3, 1])
rotated = rotation_90 @ point
print(f"元の点: {point.components}")        # [3, 1]
print(f"90度回転後: {rotated.components}")    # [-1, 3]
```

第4節の図と同じ結果 $(3,1)\to(-1,3)$ が、コードでも再現できました。

## グラム・シュミット法

```python
def project(a, b):
    scalar = a.dot(b) / b.dot(b)
    return Vector([scalar * x for x in b.components])


def gram_schmidt(vectors):
    orthonormal = []
    for v in vectors:
        w = v
        for u in orthonormal:
            w = w - project(w, u)
        if w.magnitude() < 1e-10:
            continue
        orthonormal.append(w.normalize())
    return orthonormal


basis = gram_schmidt([Vector([1, 0, 0]), Vector([1, 1, 0]), Vector([1, 1, 1])])
for i, u in enumerate(basis):
    print(f"u{i+1} = {[round(x, 4) for x in u.components]}, |u{i+1}| = {u.magnitude():.4f}")
```

出力されるベクトルは、どれも長さ1で、互いのドット積はほぼ0になるはずです。
第8節の数式が、そのままコードとして動いていることを確かめてください。

---

# Use It — 実務ではNumPyを使う

ゼロから作って仕組みを理解したら、実務では同じことを1行で書けます。

```python
import numpy as np

a = np.array([1, 2, 3], dtype=float)
b = np.array([4, 5, 6], dtype=float)

print(f"a + b = {a + b}")
print(f"a · b = {np.dot(a, b)}")
print(f"|a| = {np.linalg.norm(a):.4f}")
print(f"cosine = {np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)):.4f}")

# ランク・射影・QR分解
A = np.array([[1, 2], [2, 4]])
print(f"ランク: {np.linalg.matrix_rank(A)}")   # 2行目は1行目の2倍 → ランク1

Q, R = np.linalg.qr(np.random.randn(3, 3))
print(f"Q は直交行列: {np.allclose(Q @ Q.T, np.eye(3))}")
```

先ほど自分で書いた処理を、NumPy は1行でこなします。
**中で何が起きているかを知った上で**ライブラリを使う——これが「ゼロから作る」ことの価値です。

---

# AIとのつながり

このレッスンで学んだ概念は、すべて現代AIの具体的な部品に直結しています。

| 概念 | どこで使われるか |
|---|---|
| ドット積 | Transformerのアテンションスコア、RAGのコサイン類似度 |
| 行列積 | すべてのニューラルネット層、あらゆる線形変換 |
| 線形独立 | 特徴選択、多重共線性の回避 |
| ランク | 解の存在判定、LoRA（低ランク適応） |
| 射影 | 線形回帰（列空間への射影）、PCA |
| グラム・シュミット / QR | 数値ソルバー、固有値計算 |
| 正規直交基底 | 安定な数値計算、白色化変換 |

特に**LoRA**は触れておく価値があります。LoRAは大規模言語モデルを微調整するとき、
重みの更新を**低ランク行列の積**に分解します。たとえば $4096\times 4096$ の重み行列
（約1600万パラメータ）をそのまま更新する代わりに、$4096\times 16$ と $16\times 4096$ の
2つの行列（約13万パラメータ）だけを更新します。「ランク16」という制約は、
重みの更新が4096次元のうち**たった16次元の部分空間**に収まる、という仮定です。
これはまさに、線形代数が実務で働いている例です。

---

# 演習

1. 2つのベクトルのなす角を度数で返す `Vector.angle_between(other)` を実装せよ。
2. $x$ を2倍、$y$ を3倍する2次元の拡大行列を作り、ベクトル $[1, 1]$ に適用せよ。
3. 50次元のランダムな「単語っぽい」ベクトルを5本作り、コサイン類似度が最も高いペアを探せ。
4. グラム・シュミットの出力が本当に正規直交か検証せよ（全ペアのドット積が0、各長さが1）。
5. ランク2の $3\times 3$ 行列を作り、`matrix_rank` で確認せよ。列が張る幾何学的対象を説明せよ。
6. $[1, 2, 3]$ を $[1, 1, 1]$ に射影せよ。結果は幾何学的に何を表すか。

---

# 用語集

| 用語 | よく言われる説明 | 本当の意味 |
|---|---|---|
| ベクトル | 「矢印」 | $n$ 次元空間の点または向きを表す数の並び |
| 行列 | 「数の表」 | ベクトルをある空間から別の空間へ写す変換 |
| ドット積 | 「掛けて足す」 | 2つのベクトルがどれだけ揃っているかの尺度。類似検索の核 |
| 埋め込み | 「AIの魔法」 | 物（単語・画像・ユーザー）の意味を表すベクトル |
| 線形独立 | 「重なっていない」 | 集合内のどのベクトルも他の組み合わせで作れない |
| ランク | 「次元の数」 | 行列の線形独立な列（行）の本数 |
| 射影 | 「影」 | あるベクトルの、別のベクトル方向の成分 |
| 基底 | 「座標軸」 | 空間を張る、独立なベクトルの最小セット |
| 正規直交 | 「直角な単位ベクトル」 | 互いに直交し、各々の長さが1のベクトル群 |
