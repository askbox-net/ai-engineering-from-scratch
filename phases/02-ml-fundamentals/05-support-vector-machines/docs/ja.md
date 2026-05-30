---
title: "サポートベクターマシン（SVM）"
subtitle: "2つのクラスの間の最も広い通りを見つける。それがすべてのアイデアだ"
author: "AI Engineering from Scratch — Phase 2 / Lesson 05"
lang: ja
---

# はじめに — 最も広い通りを見つける

2クラスのデータ点があり、それらを分ける直線（超平面）を引きたい。無限に多くの直線が機能します。どれを選ぶか？

**マージンが最大の直線**です。マージンとは、決定境界と両側の最も近い点との距離。
マージンが広いほど、分類器は自信があり、未知データへの汎化が良くなります。

この直感が**サポートベクターマシン**につながります。ML で最も数学的に美しいアルゴリズムの一つで、
深層学習以前の支配的な分類手法でした。小データ・高次元・理論的保証が必要な問題では今も最良の選択肢です。

ゴールは次の4つです。

- ヒンジ損失と勾配降下（主問題）で線形 SVM をゼロから実装する
- 最大マージン原理を説明し、学習済みモデルからサポートベクトルを特定する
- 線形・多項式・RBF カーネルを比較し、カーネルトリックが高次元写像を回避する仕組みを説明する
- C パラメータが制御する「マージン幅 vs 分類誤り」のトレードオフを評価する

---

# 1. 最大マージン分類器

ラベル $y_i \in \{-1, +1\}$ と特徴ベクトル $x_i$ の線形分離可能なデータに対し、クラスを分ける超平面 $\mathbf{w}^\top x + b = 0$ を求めます。
点 $x_i$ から超平面までの距離は $|\mathbf{w}^\top x_i + b| / \lVert \mathbf{w}\rVert$。
**マージン**は超平面から両側の最近点までの距離の2倍です。

```{=latex}
\begin{center}
\begin{tikzpicture}[>=Stealth, scale=1.0, font=\scriptsize]
  \draw[->, gray!60] (-0.3,0) -- (5,0) node[right]{$x_1$};
  \draw[->, gray!60] (0,-0.3) -- (0,5) node[above]{$x_2$};
  % 決定境界 x2 = -x1 + 4.5
  \draw[thick, black] (0.3,4.2) -- (4.2,0.3) node[below right]{境界 $\mathbf{w}^\top x+b=0$};
  % マージン境界 ±1
  \draw[dashed, gray] (1.1,4.4) -- (4.4,1.1);
  \draw[dashed, gray] (0.1,3.4) -- (3.4,0.1);
  % - クラス（左下、青四角）
  \filldraw[blue!70] (0.7,0.9) rectangle ++(0.18,0.18);
  \filldraw[blue!70] (1.3,0.5) rectangle ++(0.18,0.18);
  \draw[blue!70, very thick] (1.0,1.4) rectangle ++(0.22,0.22);   % SV
  % + クラス（右上、赤丸）
  \filldraw[red!70] (3.7,3.5) circle (1.6pt);
  \filldraw[red!70] (4.2,3.0) circle (1.6pt);
  \draw[red!70, very thick] (3.0,3.2) circle (2.4pt);             % SV
  \node[font=\tiny] at (3.0,3.6) {SV};
  \node[font=\tiny] at (1.35,1.75) {SV};
  % マージン幅矢印
  \draw[<->, red!50!black] (1.5,2.9) -- (2.55,3.95) node[midway, above left, font=\tiny]{マージン};
\end{tikzpicture}
\end{center}
```

最適化問題は、マージン幅 $2/\lVert\mathbf{w}\rVert$ を最大化（＝ $\lVert\mathbf{w}\rVert^2$ を最小化）することです。

$$
\min \tfrac{1}{2}\lVert\mathbf{w}\rVert^2 \quad \text{s.t.}\quad y_i(\mathbf{w}^\top x_i + b) \ge 1 \ \ \forall i
$$

これは凸二次計画で、唯一の大域解を持ちます（Phase 1 Lesson 18）。
マージン境界上にちょうど乗る点（$y_i(\mathbf{w}^\top x_i + b) = 1$）が**サポートベクトル**で、
**決定境界を決めるのはこれらだけ**です。他の点を動かしても境界は変わりません。

---

# 2. ソフトマージンとヒンジ損失

実データは完全には分離できません。**ソフトマージン**はスラック変数で違反を許します。

$$
\min \tfrac{1}{2}\lVert\mathbf{w}\rVert^2 + C\sum_i \xi_i \quad \text{s.t.}\quad y_i(\mathbf{w}^\top x_i + b) \ge 1 - \xi_i,\ \xi_i \ge 0
$$

$C$ がトレードオフを制御します。**大きい $C$**：違反を強く罰する→狭いマージン・過学習。
**小さい $C$**：違反を許す→広いマージン・未学習。$C$ は（反転した）正則化強度です。

ソフトマージン SVM は制約なし最適化に書き直せます。

$$
\min \tfrac{1}{2}\lVert\mathbf{w}\rVert^2 + C\sum_i \max\bigl(0,\ 1 - y_i(\mathbf{w}^\top x_i + b)\bigr)
$$

$\max(0, 1 - y\,f(x))$ が**ヒンジ損失**。正しく分類されマージン外なら0、内側や誤分類なら線形に罰します。
ロジスティック損失が滑らかで決して厳密に0にならないのに対し、ヒンジ損失は**スパース解**（サポートベクトルだけが寄与）を生みます。

---

# 3. 勾配降下による学習

制約付き QP を解かず、ヒンジ損失＋L2 正則化に勾配降下で学習できます（**主問題**）。

$$
\frac{\partial L}{\partial \mathbf{w}} =
\begin{cases}
\lambda \mathbf{w} & y_i(\mathbf{w}^\top x_i + b) \ge 1 \\
\lambda \mathbf{w} - y_i x_i & y_i(\mathbf{w}^\top x_i + b) < 1
\end{cases}
$$

1エポック $O(nd)$。大規模・スパース・高次元データ（テキスト分類）では高速です。

---

# 4. 双対形式とカーネルトリック

SVM のラグランジュ双対（Phase 1 Lesson 18 の KKT）は、**点同士のドット積 $x_i \cdot x_j$ だけ**に依存します。

$$
\max \sum_i \alpha_i - \tfrac{1}{2}\sum_{i,j}\alpha_i\alpha_j y_i y_j (x_i \cdot x_j)
\quad \text{s.t.}\quad 0 \le \alpha_i \le C,\ \sum_i \alpha_i y_i = 0
$$

これが鍵です。**すべてのドット積をカーネル関数 $K(x_i, x_j)$ に置き換える**と、
明示的な変換を計算せずに非線形境界を学べます（**カーネルトリック**）。

$$
\text{線形: } K(x,z)=x\cdot z, \quad
\text{多項式: } (x\cdot z + c)^d, \quad
\text{RBF: } \exp(-\gamma\lVert x-z\rVert^2)
$$

RBF カーネルは無限次元空間へ写し、任意の滑らかな境界を学べます。
$D$ 次元・次数 $d$ の多項式の明示的特徴空間は $O(D^d)$ 次元ですが、$K(x,z)$ は $O(D)$ で計算できます。

**SVR（回帰）**：幅 $\epsilon$ のチューブをデータの周りに当て、チューブ内は損失0、外は線形に罰します。

---

# 5. SVM が深層学習に負けた理由（と今も勝つ場面）

| 要因 | SVM | 深層学習 |
|---|---|---|
| 特徴量エンジニアリング | 必要 | 特徴を学習 |
| スケーラビリティ | カーネルで $O(n^2)$〜$O(n^3)$ | SGD で $O(n)$/エポック |
| 画像/テキスト/音声 | 手作り特徴が必要 | 生データから学習 |

**SVM が今も勝つ場面**：小データ（数百〜数千）、高次元スパースデータ（TF-IDF テキスト）、
数学的保証が必要なとき、学習時間が最小であるべきとき（線形 SVM は非常に高速）、異常検知（one-class SVM）。

---

# Build It — 自分の手で作る

## ヒンジ損失と線形 SVM

```python
def dot(a, b):
    return sum(ai*bi for ai, bi in zip(a, b))

class LinearSVM:
    def __init__(self, lr=0.001, lam=0.01, n_epochs=1000):
        self.lr, self.lam, self.n_epochs = lr, lam, n_epochs
        self.w, self.b = None, 0.0

    def fit(self, X, y):                              # y ∈ {-1, +1}
        self.w = [0.0] * len(X[0])
        for _ in range(self.n_epochs):
            for i in range(len(X)):
                margin = y[i] * (dot(self.w, X[i]) + self.b)
                if margin >= 1:                       # マージン外: 正則化のみ
                    self.w = [wj - self.lr * self.lam * wj for wj in self.w]
                else:                                 # マージン内/誤分類
                    self.w = [wj - self.lr*(self.lam*wj - y[i]*X[i][j])
                              for j, wj in enumerate(self.w)]
                    self.b -= self.lr * (-y[i])
        return self

    def predict(self, X):
        return [1 if dot(self.w, x) + self.b >= 0 else -1 for x in X]
```

## カーネル関数とサポートベクトルの特定

```python
import math

def linear_kernel(x, z):       return dot(x, z)
def poly_kernel(x, z, d=3, c=1.0): return (dot(x, z) + c) ** d
def rbf_kernel(x, z, gamma=0.5):
    diff = [xi - zi for xi, zi in zip(x, z)]
    return math.exp(-gamma * dot(diff, diff))

def support_vectors(X, y, w, b, tol=1e-3):
    # マージン境界上（y(w·x+b) ≈ 1）の点がサポートベクトル
    return [i for i in range(len(X)) if abs(y[i]*(dot(w, X[i])+b) - 1) < tol]
```

---

# Use It — scikit-learn

```python
from sklearn.svm import SVC, LinearSVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

clf = Pipeline([("scaler", StandardScaler()),          # SVM は必ず特徴をスケーリング
                ("svm", SVC(kernel="rbf", C=1.0, gamma="scale"))])
clf.fit(X_train, y_train)
print(f"精度: {clf.score(X_test, y_test):.3f}")
print(f"サポートベクトル数: {clf['svm'].n_support_}")
```

**重要**：SVM は特徴の大きさに敏感（マージンが $\lVert\mathbf{w}\rVert$ に依存）なので、必ず標準化します。
大規模データには `LinearSVC`（主問題、$O(n)$/エポック）を `SVC`（双対、$O(n^2)$〜$O(n^3)$）の代わりに使います。

---

# AIとのつながり

| 概念 | どこで使われるか |
|---|---|
| 最大マージン | 汎化の良い分類器、理論的保証 |
| ヒンジ損失 | SVM、スパースな解 |
| カーネルトリック | 非線形分類、カーネル PCA とつながる |
| サポートベクトル | メモリ効率の良い予測 |
| C パラメータ | マージン幅と誤りのトレードオフ |
| 双対形式 | カーネル化、KKT 条件 |

---

# 演習

1. 2D 線形分離データで LinearSVM を学習し、サポートベクトルが境界に最も近い点であることを確かめよ。
2. $C$ を 0.001〜1000 で変え、決定境界の広いマージン→狭いマージンへの遷移を観察せよ。
3. 円形境界のデータで線形 SVM が失敗することを示し、RBF カーネル行列で分離可能になることを示せ。
4. ヒンジ損失とロジスティック損失を比較し、各モデルの決定境界に寄与する訓練点の数を数えよ。
5. SVR（$\epsilon$ 不感損失）を実装し、$y=\sin(x)+\varepsilon$ に当てて $\epsilon$ チューブとサポートベクトルを示せ。

---

# 用語集

| 用語 | 本当の意味 |
|---|---|
| サポートベクトル | 決定境界に最も近い訓練点。超平面を決めるのはこれだけ |
| マージン | 決定境界と最近サポートベクトルの距離。SVM はこれを最大化 |
| ヒンジ損失 | $\max(0, 1-y\,f(x))$。正しく分類されマージン外なら0 |
| C パラメータ | マージン幅と分類誤りのトレードオフ。大→狭い、小→広い |
| ソフトマージン | スラック変数でマージン違反を許す定式化 |
| カーネルトリック | 高次元へ明示的に写さずドット積を計算 |
| RBF カーネル | $\exp(-\gamma\lVert x-z\rVert^2)$。無限次元へ写し任意の滑らかな境界を学ぶ |
| 双対形式 | ドット積だけに依存する再定式化。カーネルを可能にする |
| SVR | サポートベクター回帰。$\epsilon$ チューブを当てる |
| 最大マージン | 各クラスの最近点までの距離を最大化する超平面を選ぶ原理 |

---

# さらに学ぶ

- [Cortes & Vapnik: Support-vector networks (1995)](https://link.springer.com/article/10.1007/BF00994018) — SVM 原論文
- [Platt: Sequential Minimal Optimization (1998)](https://www.microsoft.com/en-us/research/publication/sequential-minimal-optimization-a-fast-algorithm-for-training-support-vector-machines/) — SVM 学習を実用化した SMO
- [scikit-learn SVM](https://scikit-learn.org/stable/modules/svm.html) — 実装の詳細つき実践ガイド
- [LIBSVM](https://www.csie.ntu.edu.tw/~cjlin/libsvm/) — 多くの SVM 実装の基盤ライブラリ
