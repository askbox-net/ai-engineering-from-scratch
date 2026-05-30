---
title: "不均衡データの扱い"
subtitle: "データの99%が「正常」なら、精度は嘘をつく"
author: "AI Engineering from Scratch — Phase 2 / Lesson 17"
lang: ja
---

# はじめに — 99.9%精度のフェイクモデル

不正検知モデルを作る。99.9%精度を達成。喜ぶ。そして気づく——**すべての取引を「不正でない」と予測している**。

バグではありません。0.1%しか不正でないとき、常に多数派を予測するのが合理的——全体誤差を最小化します。
技術的には正しく、完全に役立たず。

これは実際の分類が重要なあらゆる場所で起こります：病気診断（陽性率1%）、ネットワーク侵入（攻撃0.01%）、製造不良（0.5%）、解約予測（5%）。
**少数派クラスが重要であるほど、それは稀**になります。

精度は失敗します。正常取引を正しくラベル付けすることと、不正を捕まえることが同じ1点としてカウントされるからです。
不正を捕まえることがモデルの存在理由なのに。**稀だが重要なクラスにモデルを注目させる指標・技術・学習戦略が必要**です。

ゴールは次の4つです。

- SMOTE をゼロから実装し、合成オーバーサンプリングがランダム複製と何が違うか説明する
- 精度でなく F1・AUPRC・Matthews 相関係数で不均衡分類器を評価する
- クラス重み、しきい値調整、リサンプリングを比較し、不均衡比に応じた手法を選ぶ
- SMOTE・クラス重み・しきい値最適化を組み合わせた完全な不均衡パイプラインを作る

---

# 1. なぜ精度は失敗するか、より良い指標

1000サンプル（990陰性、10陽性）で常に陰性を予測するモデル：
精度 $(0+990)/1000 = 99\%$。**不正をゼロ捕捉、病気をゼロ検出、不良をゼロ発見。** 精度は不均衡で危険です。

**より良い指標**：

- **適合率** $TP/(TP+FP)$：陽性予測のうち実際に陽性の割合。**偽陽性が高コスト**なら重視。
- **再現率** $TP/(TP+FN)$：実際の陽性のうち捕捉した割合。**偽陰性が高コスト**なら重視。
- **F1** $= 2PR/(P+R)$：調和平均。極端な不均衡を算術平均より強く罰する。
- **F$_\beta$** $= (1+\beta^2)PR/(\beta^2 P + R)$：$\beta>1$ で再現率重視、$<1$ で適合率重視。不正検知では F2 が一般的（見逃しが偽アラームより悪い）。
- **AUPRC**（適合率-再現率曲線の下の面積）：ランダム分類器の AUPRC は陽性率と等しい（ROC のように 0.5 でない）——改善が見やすい。
- **Matthews 相関係数（MCC）** $= (TP\cdot TN - FP\cdot FN)/\sqrt{(TP+FP)(TP+FN)(TN+FP)(TN+FN)}$：$-1$〜$+1$。
  両クラスでよく動いたときだけ高い。**クラスサイズが大きく違っても均衡**。

「常に陰性予測」のモデルでは、適合率0・再現率0・F1=0・MCC=0——指標が正しく無価値と判定します。

---

# 2. SMOTE — 合成少数派オーバーサンプリング

ランダムオーバーサンプリングは既存の少数派サンプルを**複製**します。動きますが、同じ点を繰り返し見て過学習リスク。
**SMOTE は新しい合成サンプルを作ります**——もっともらしいが複製ではない：

1. 各少数派サンプル $x$ について、他の少数派から $k$ 近傍を見つける
2. 1つの近傍をランダムに選ぶ
3. $x$ と近傍の**線分上**に新サンプルを作る：$\text{new} = x + t(\text{neighbor} - x),\ t\sim U(0,1)$

```{=latex}
\begin{center}
\begin{tikzpicture}[>=Stealth, scale=0.95, font=\scriptsize]
  \draw[->, gray!60] (-0.5,0) -- (5,0) node[right]{$x_1$};
  \draw[->, gray!60] (0,-0.5) -- (0,3.5) node[above]{$x_2$};
  % 多数派クラスタ（青、左下、多数）
  \foreach \p in {(0.5,0.4),(0.8,0.7),(0.3,1.0),(1.0,0.3),(0.6,1.2),
                  (1.2,0.8),(0.9,0.5),(0.4,0.6),(1.1,1.1),(0.7,0.2)}
    \filldraw[blue!70] \p circle (1.5pt);
  \node[blue!60!black, font=\tiny] at (0.7,1.8) {多数派};
  % 既存の少数派（赤の大きな丸、4個）
  \filldraw[red!80] (3.0,2.0) circle (2.5pt);
  \filldraw[red!80] (3.6,2.4) circle (2.5pt);
  \filldraw[red!80] (4.0,1.6) circle (2.5pt);
  \filldraw[red!80] (3.3,1.2) circle (2.5pt);
  % 既存少数派を結ぶ補助線（灰色破線）
  \draw[gray!50, dashed] (3.0,2.0) -- (3.6,2.4);
  \draw[gray!50, dashed] (3.6,2.4) -- (4.0,1.6);
  \draw[gray!50, dashed] (3.0,2.0) -- (3.3,1.2);
  \draw[gray!50, dashed] (4.0,1.6) -- (3.3,1.2);
  % 合成点（緑×、線分上）
  \node[green!50!black, font=\bfseries] at (3.3,2.2) {$\times$};
  \node[green!50!black, font=\bfseries] at (3.8,2.0) {$\times$};
  \node[green!50!black, font=\bfseries] at (3.65,1.4) {$\times$};
  \node[green!50!black, font=\bfseries] at (3.15,1.6) {$\times$};
  \node[red!70!black, font=\tiny] at (4.4,2.5) {既存の少数派};
  \node[green!40!black, font=\tiny] at (4.5,1.2) {合成（$\times$）};
\end{tikzpicture}
\end{center}
```

実点の間を補間するので、複製ではなく**同じ領域に新点を生成**します。

## サンプリング戦略の比較

| 戦略 | データ変化 | リスク | 用途 |
|---|---|---|---|
| ランダムオーバーサンプリング | 少数派を複製 | 過学習 | 小データ、軽い不均衡 |
| ランダムアンダーサンプリング | 多数派を削除 | 情報損失 | 大データ、高速学習 |
| SMOTE | 合成少数派を追加 | 境界ノイズ | 中程度不均衡、k-NN に足る少数派数 |

---

# 3. クラス重み・しきい値調整・コスト感応学習

**クラス重み**：データを変えず、モデルの誤り扱いを変えます。少数派の誤分類に高い重みを。
950陰性、50陽性なら：陰性重み = $1000/(2\cdot 950) = 0.526$、陽性重み = $1000/(2\cdot 50) = 10.0$。
**陽性誤分類は陰性誤分類の19倍のコスト**——モデルは少数派に注意せざるを得なくなります。

重み付き損失（ロジスティック回帰）：

$$
L = -\sum_i w_i\,[y_i\log p_i + (1-y_i)\log(1-p_i)]
$$

数学的にはオーバーサンプリングと期待値で等価ですが、新点を作らないので速く、複製の過学習リスクなし。

**しきい値調整**：既定の 0.5 は任意です。不均衡では最適なしきい値はずっと低いことが多い。
プロセス：(1) モデル学習、(2) 検証セットで予測確率を取る、(3) しきい値を 0〜1 で掃引、(4) 各点で F1（or 目的指標）を計算、(5) 最大化点を選ぶ。

確率較正は重要でない——**ランキングさえ正しければ**（不正が非不正より高い確率を得れば）、両者を分けるしきい値が存在します。

**コスト感応学習**：クラス重みの一般化。具体的な誤分類コストを割り当てます（$C_{FN}=100, C_{FP}=1$ など）。
モデルは誤り数でなく**総コスト**を最適化。実世界コスト（医療診断、不正検知）が推定できるとき最も原理的。

---

# Build It — 自分の手で作る

## SMOTE

```python
import numpy as np

def smote(X_minority, k=5, n_synthetic=100, seed=42):
    rng = np.random.RandomState(seed)
    n = len(X_minority); k = min(k, n - 1)
    synthetic = []
    for _ in range(n_synthetic):
        i = rng.randint(0, n)
        # 他の少数派から k 近傍を見つける
        dists = [(j, np.sqrt(((X_minority[i]-X_minority[j])**2).sum()))
                 for j in range(n) if j != i]
        dists.sort(key=lambda x: x[1])
        neighbors = [j for j, _ in dists[:k]]
        j = neighbors[rng.randint(0, len(neighbors))]
        t = rng.random()
        synthetic.append(X_minority[i] + t * (X_minority[j] - X_minority[i]))  # 線分上の点
    return np.array(synthetic)
```

## クラス重み付きロジスティック回帰としきい値調整

```python
def sigmoid(z): return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))

def fit_weighted_lr(X, y, weights, lr=0.1, epochs=300):
    w, b = np.zeros(X.shape[1]), 0.0
    for _ in range(epochs):
        err = sigmoid(X @ w + b) - y
        we = err * weights                            # 重み付き誤差
        w -= lr * (X.T @ we) / len(y)
        b -= lr * we.mean()
    return w, b

def class_weights(y):
    classes, counts = np.unique(y, return_counts=True)
    weight = {c: len(y) / (len(classes) * cnt) for c, cnt in zip(classes, counts)}
    return np.array([weight[yi] for yi in y])

def best_threshold(y_true, y_probs):                  # F1 を最大化するしきい値を選ぶ
    best, best_f1 = 0.5, -1.0
    for thr in np.arange(0.05, 0.96, 0.01):
        pred = (y_probs >= thr).astype(int)
        tp = ((pred==1) & (y_true==1)).sum()
        fp = ((pred==1) & (y_true==0)).sum()
        fn = ((pred==0) & (y_true==1)).sum()
        p = tp/(tp+fp) if tp+fp else 0
        r = tp/(tp+fn) if tp+fn else 0
        f1 = 2*p*r/(p+r) if p+r else 0
        if f1 > best_f1: best_f1, best = f1, thr
    return best, best_f1

# MCC: 不均衡で頑健な指標
def mcc(y_true, y_pred):
    tp = ((y_pred==1)&(y_true==1)).sum(); tn = ((y_pred==0)&(y_true==0)).sum()
    fp = ((y_pred==1)&(y_true==0)).sum(); fn = ((y_pred==0)&(y_true==1)).sum()
    denom = np.sqrt(float((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn)))
    return (tp*tn - fp*fn) / denom if denom else 0
```

---

# Use It — scikit-learn / imbalanced-learn

```python
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline

# クラス重み（最も簡単）
LogisticRegression(class_weight="balanced").fit(X_tr, y_tr)

# SMOTE
X_res, y_res = SMOTE(random_state=42).fit_resample(X_tr, y_tr)

# パイプラインに組み込む（fold ごとに正しく適用される）
pipe = Pipeline([("smote", SMOTE()),
                 ("model", LogisticRegression(class_weight="balanced"))]).fit(X_tr, y_tr)
print(classification_report(y_te, pipe.predict(X_te)))
```

**戦略選択フロー**：
$<70/30$ は軽い不均衡（クラス重みから）、$70/30$〜$95/5$ は中程度（SMOTE＋クラス重み）、$>95/5$ は重度（複数手法を組み合わせる）。
1000未満なら SMOTE/オーバーサンプリング、1万超ならアンダーサンプリングも可。

---

# AIとのつながり

| 概念 | どこで使われるか |
|---|---|
| SMOTE | 不正検知、医療診断、製造品質 |
| クラス重み | あらゆる不均衡分類のベースライン |
| しきい値調整 | リコール重視のシステム、安全重視の判定 |
| F1 / AUPRC / MCC | 不均衡データでの公平な評価 |
| コスト感応学習 | 誤分類コストが非対称な業務問題 |
| Borderline-SMOTE | 境界近傍のみで合成、ノイズ抑制 |

---

# 演習

1. **Borderline-SMOTE**：少数派の中で、k近傍に多数派を含む点（境界近傍）にだけ合成。標準 SMOTE と比較せよ。
2. **コスト行列**：$C_{FN}:C_{FP}$ を 1:10、1:100、1:1000 で変え、最適予測の適合率-再現率トレードオフをプロット。
3. **Platt 較正**：モデルの生スコアにロジスティック回帰を当てて確率を較正。較正前後で PR 曲線（と AUC 不変）を比較せよ。
4. **バランス済みバギング**：各モデルを「全少数派＋多数派のランダム部分」で学習し平均。SMOTE 単一モデルと性能・分散を比較。
5. **不均衡比実験**：50/50 → 99/1 まで段階的に増やし、SMOTE あり/なしで F1 をプロット。SMOTE が効き始めるのは？

---

# 用語集

| 用語 | よく言われる説明 | 本当の意味 |
|---|---|---|
| クラス不均衡 | 「片方のクラスが多い」 | クラス分布が大きく偏り、モデルが多数派を好む |
| SMOTE | 「合成オーバーサンプリング」 | 既存少数派と k近傍少数派の補間で新点を作る |
| クラス重み | 「稀なクラスの誤りを高くする」 | 損失関数にクラス別重みを掛け、少数派誤分類を強く罰する |
| しきい値調整 | 「決定境界を動かす」 | 既定 0.5 でなく、目的指標を最適化するしきい値を選ぶ |
| 適合率-再現率トレードオフ | 「両方は手に入らない」 | しきい値を下げれば再現率↑だが偽陽性↑（適合率↓） |
| AUPRC | 「PR 曲線下面積」 | 不均衡データで AUC-ROC より有益 |
| Matthews 相関係数 | 「均衡な指標」 | 両クラスでよく動いたときだけ高くなる相関 |
| コスト感応学習 | 「誤り種類で違うコスト」 | 実世界の誤分類コストを学習目的に組み込む |
| ランダムオーバーサンプリング | 「少数派を複製」 | 複製で均衡化。単純だが複製点に過学習しやすい |

---

# さらに学ぶ

- [Chawla et al. (2002): SMOTE](https://arxiv.org/abs/1106.1813) — SMOTE 原論文
- [He & Garcia (2009): Learning from Imbalanced Data](https://ieeexplore.ieee.org/document/5128907) — 包括的サーベイ
- [imbalanced-learn](https://imbalanced-learn.org/stable/) — SMOTE 変種・アンダーサンプリングの Python ライブラリ
- [Saito & Rehmsmeier (2015): PR 曲線が ROC より有益](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0118432) — 不均衡で PR を選ぶ理由
