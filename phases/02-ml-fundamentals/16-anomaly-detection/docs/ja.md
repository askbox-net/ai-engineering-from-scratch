---
title: "異常検知"
subtitle: "正常は定義しやすい。異常はそれに合わない何かである"
author: "AI Engineering from Scratch — Phase 2 / Lesson 16"
lang: ja
---

# はじめに — 異常は学べない（だが正常は学べる）

クレジットカードがニューヨークで午後2時に使われ、5分後に東京で使われる。
工場のセンサーが通常80-120度のところ150度を示す。サーバーが日平均200のところ毎秒5万リクエストを送る。
これらは異常です。発見が重要です——詐欺は何十億ドル、機器故障は稼働停止、ネットワーク侵入はデータ流出を意味します。

課題：**ラベル付き異常がほとんどない**。詐欺は取引の0.1%、機器故障は年に数回。
標準分類器は学習できません——「異常」クラスにほぼ学ぶものがないのです。さらに、見たことのある異常が唯一の種類ではなく、
明日の詐欺は今日と違う形をしています。

**異常検知は問題を反転させます**——何が異常か学ぶ代わりに、**何が正常か**を学びます。
正常から逸脱したものは疑わしい。これはラベルなしで動き、新しい異常型に適応し、巨大なデータセットにスケールします。

ゴールは次の4つです。

- Z-score・IQR・Isolation Forest をゼロから実装する
- 点・文脈・集合の異常を区別し、各々に適した検出手法を選ぶ
- 異常検知が「異常分類」でなく「正常モデル化」として定式化される理由を説明する
- 教師なし異常検知と教師あり分類を比較し、新規異常への対応と精度のトレードオフを評価する

---

# 1. 異常の3種類と教師なし定式化

- **点異常**：単一の異常な値（500度の温度、$50,000 の取引）
- **文脈異常**：文脈で異常（90度の気温——夏は正常、冬は異常）
- **集合異常**：個々は正常でも系列で異常（5回のログイン失敗は正常、50回連続は総当たり攻撃）

ほとんどの手法は点異常を検出。文脈異常は時間/場所特徴が必要、集合異常は系列認識手法が必要です。

## 教師なし定式化

異常検知は3つの設定があります：(1) **完全教師なし**（ラベルなし、異常が稀と仮定）、(2) **半教師あり**（正常のみのクリーンセットでフィット）、(3) **弱教師あり**（少数の異常ラベルを評価のみに使う）。
**鍵となる洞察**：分類との根本的な違いは、**2クラス間の決定境界でなく、正常データの分布をモデル化**することです。

ラベル付き異常があれば、教師あり（既知タイプの異常を高適合率で捕捉、新規タイプを完全に取り逃す）と教師なし（任意の逸脱を捕捉、新規にも頑健だが偽陽性高い）のトレードオフ。
**実用では両者を組み合わせる**：広い網羅に教師なし、重要な既知タイプに教師あり、曖昧なケースを人が見る。

下のような2D データを考えます。中央に正常クラスタ、外れた位置に少数の異常点。

```{=latex}
\begin{center}
\begin{tikzpicture}[>=Stealth, scale=0.85, font=\scriptsize]
  \draw[->, gray!60] (-3,0) -- (3.5,0) node[right]{$x_1$};
  \draw[->, gray!60] (0,-2.5) -- (0,3) node[above]{$x_2$};
  % 正常クラスタ（青の点群）
  \foreach \p in {(0.3,0.4),(-0.2,0.6),(0.5,-0.3),(-0.4,-0.5),(0.1,0.8),
                  (-0.6,0.2),(0.7,0.5),(-0.3,-0.1),(0.2,-0.7),(0.6,0.1),
                  (-0.5,0.7),(0.4,-0.4),(-0.1,0.3),(0.8,-0.2),(-0.7,0.4)}
    \filldraw[blue!70] \p circle (1.6pt);
  % 等高線（破線）
  \draw[gray!50, dashed] (0,0) ellipse (1.4 and 1.2);
  % 異常点（赤丸）
  \draw[red!80, very thick] (2.6,2.2) circle (3pt);
  \draw[red!80, very thick] (-2.4,1.9) circle (3pt);
  \draw[red!80, very thick] (2.3,-1.8) circle (3pt);
  \node[red!70!black, font=\tiny] at (3.0,2.5) {異常};
  \node[red!70!black, font=\tiny] at (-2.0,2.3) {異常};
  \node[red!70!black, font=\tiny] at (2.7,-1.5) {異常};
  \node[blue!60!black, font=\tiny] at (0,-1.8) {正常データの分布};
\end{tikzpicture}
\end{center}
```

検出器は正常クラスタの形（密度・境界・主軸）を学び、そこから離れた点を flag します。

---

# 2. Z-score と IQR

**Z-score**：最も単純。各特徴の平均と標準偏差を計算し、$k$ 標準偏差以上離れた点を flag。

$$
z = \frac{x - \mu}{\sigma}, \quad |z| > 3 \Rightarrow \text{異常}
$$

**長所**：単純・速い・解釈可能。**短所**：正規分布を仮定、訓練データの外れ値に敏感（平均と $\sigma$ を歪める）、多峰分布で失敗。
**有効**：単一特徴の監視、ベル型に近いデータ（サーバ応答時間、製造公差）。

**IQR 法**：Z-score より頑健。四分位範囲を使う。

$$
\text{IQR} = Q_3 - Q_1, \quad x < Q_1 - 1.5\,\text{IQR}\ \text{または}\ x > Q_3 + 1.5\,\text{IQR}
$$

**長所**：外れ値に頑健（パーセンタイルは極端値の影響を受けない）、歪んだ分布で動く、正規性不要。
**短所**：単変量のみ（特徴を独立に適用）——共同空間でのみ異常な点は見逃す。

---

# 3. Isolation Forest

**鍵となる洞察**：**異常は少数で異なる**。データのランダム分割では、異常は少ない分割で隔離できる——隣人から分離するのに少ない切断で済むから。

仕組み：
1. 多数のランダム木を作る（隔離フォレスト）
2. 各ノードで、ランダムな特徴とその min-max 間のランダム値で分割
3. 各点が単独になるまで分割を続ける
4. **異常は全木で平均パス長が短い**（少ない分割で葉に到達）

異常スコア（パス長が短いほど1に近づく）：

$$
\text{score}(x) = 2^{-\overline{\text{path}}(x) / c(n)}
$$

$c(n)$ は $n$ サンプルの BST の期待パス長で正規化。スコア1付近＝異常、0.5付近＝正常。

**長所**：分布仮定なし、高次元で動く、サブサンプリングで高速、混合型を扱う。
**短所**：密な領域の異常（マスキング）、無関係特徴が多いと劣化。

**LOF（Local Outlier Factor）**：各点について k-NN を取り、**自身の局所密度を近傍の密度と比較**。
LOF $\gg 1$ は近傍より密度が低い＝異常。**局所的に異常**な点（密度が異なるクラスタにまたがる）を捉えますが、
$O(n^2)$ で遅く、高次元で苦戦します。

---

# 4. 手法比較と評価

| 手法 | 仮定 | 速度 | 高次元 | 局所異常 |
|---|---|---|---|---|
| Z-score | 正規分布 | 極速 | 特徴ごと | × |
| IQR | なし（特徴ごと） | 極速 | 特徴ごと | × |
| Isolation Forest | なし | 高速 | ○ | 部分的 |
| LOF | 距離が意味あり | 遅い | 弱い | ○ |

**評価の難しさ**：極端な不均衡で精度は無意味（全部「正常」予測で99.9%）。AUROC も誤誘導しうる。
**良い指標**：**Precision@k**（上位 $k$ 個のうち真の異常）、**AUPRC**（不均衡データで AUROC より良い）、固定偽陽性率での再現率。

---

# Build It — 自分の手で作る

## Z-score・IQR・Isolation Forest

```python
import numpy as np

def zscore_detect(X, threshold=3.0):
    mean, std = X.mean(axis=0), X.std(axis=0)
    std = np.where(std == 0, 1, std)
    z = np.abs((X - mean) / std)
    return z.max(axis=1) > threshold                  # 任意の特徴で閾値超なら flag

def iqr_detect(X, factor=1.5):
    q1, q3 = np.percentile(X, [25, 75], axis=0)
    iqr = q3 - q1
    lower, upper = q1 - factor*iqr, q3 + factor*iqr
    return ((X < lower) | (X > upper)).any(axis=1)    # 外れ値検出

class IsolationTree:
    def __init__(self, max_depth):
        self.max_depth = max_depth

    def fit(self, X, depth=0):
        n, p = X.shape
        if depth >= self.max_depth or n <= 1:
            self.is_leaf, self.size = True, n
            return self
        self.feature = np.random.randint(p)
        x_min, x_max = X[:, self.feature].min(), X[:, self.feature].max()
        if x_min == x_max:
            self.is_leaf, self.size = True, n
            return self
        self.threshold = np.random.uniform(x_min, x_max)   # ランダム分割
        left = X[:, self.feature] < self.threshold
        self.is_leaf = False
        self.left = IsolationTree(self.max_depth).fit(X[left], depth+1)
        self.right = IsolationTree(self.max_depth).fit(X[~left], depth+1)
        return self

    def path_length(self, x, depth=0):
        if self.is_leaf: return depth + self.size       # 葉のサイズで補正
        nxt = self.left if x[self.feature] < self.threshold else self.right
        return nxt.path_length(x, depth + 1)
```

`IsolationForest` は複数の木をブートストラップ標本で訓練し、平均パス長から異常スコアを計算します
（パス長が短い＝異常）。

---

# Use It — scikit-learn

```python
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM

iso = IsolationForest(n_estimators=100, contamination=0.05, random_state=42).fit(X_train)
pred = iso.predict(X_test)                            # -1=異常、+1=正常

lof = LocalOutlierFactor(n_neighbors=20, contamination=0.05, novelty=True).fit(X_train)
oc = OneClassSVM(kernel="rbf", nu=0.05).fit(X_train)
```

`contamination` は二値しきい値（連続スコアは不変）。不明なら `"auto"` にして生スコアで自分のしきい値を決めます。

**本番での考慮事項**：(1) しきい値ドリフト（分布変化で固定しきい値が古くなる→監視）、(2) アラート疲労（高めから始め信頼で下げる）、
(3) アンサンブル（複数検出器で合意点だけ flag）、(4) 説明可能性（なぜ flag したか、Z-score なら「特徴Xが4.2σ」、Isolation Forest なら「平均3.1分割で隔離」）、
(5) フィードバックループ（真陽性/偽陽性を記録）。

---

# AIとのつながり

| 概念 | どこで使われるか |
|---|---|
| Z-score / IQR | 単純な閾値、ベースライン、ダッシュボード |
| Isolation Forest | 不正検知、ログ監視、製造品質 |
| LOF | 局所異常、密度の異なるクラスタ |
| One-Class SVM | 小〜中データの異常検知 |
| オートエンコーダ | 深層学習による異常検知（Phase 3） |
| Precision@k / AUPRC | 不均衡データの評価 |

---

# 演習

1. Z-score を閾値 1.0〜5.0（0.5刻み）で実行し、適合率と再現率をプロット。最適点はどこか。
2. 各特徴は正常に見えるが組み合わせが異常な 2D データを作り、特徴ごと Z-score では見逃し Isolation Forest で捕捉できることを示せ。
3. k-NN で LOF をゼロから実装し、sklearn と比較。$k=10, 50$ で結果はどう変わるか。
4. ストリーミング Z-score（Welford のオンラインアルゴリズムで移動平均・分散を更新）を実装し、バッチ版と比較せよ。
5. Kaggle のクレジットカード不正データで4手法を評価。Precision@100, Precision@500, AUPRC で最良は？ なぜか。

---

# 用語集

| 用語 | よく言われる説明 | 本当の意味 |
|---|---|---|
| 異常 | 「外れ値・異常点」 | 正常データの期待パターンから大きく逸脱した点 |
| 点異常 | 「単一の異常値」 | 文脈に関わらず異常な観測 |
| 文脈異常 | 「文脈で異常」 | 文脈（時間・場所など）で異常、別文脈では正常 |
| Isolation Forest | 「ランダム分割で隔離」 | ランダム木のアンサンブル。異常は短いパスで隔離される |
| LOF | 「近傍と密度を比較」 | 局所密度が近傍より大幅に低い点を flag |
| Z-score | 「平均からの標準偏差」 | $(x-\mu)/\sigma$、中心からの距離を標準偏差単位で |
| IQR | 「四分位範囲」 | $Q_3 - Q_1$、中央50%の幅、頑健な外れ値検出 |
| 汚染率 | 「想定異常割合」 | 検出器に flag させる割合のハイパラ |
| Precision@k | 「上位 k 個での適合率」 | 上位 k 件のうち真の異常の割合、不均衡で有用 |
| AUPRC | 「PR 曲線下面積」 | 不均衡データで AUROC より良い指標 |

---

# さらに学ぶ

- [Liu et al. (2008): Isolation Forest](https://cs.nju.edu.cn/zhouzh/zhouzh.files/publication/icdm08b.pdf) — Isolation Forest 原論文
- [Breunig et al. (2000): LOF](https://dl.acm.org/doi/10.1145/342009.335388) — LOF 原論文
- [scikit-learn 外れ値検出](https://scikit-learn.org/stable/modules/outlier_detection.html) — 各検出器の概要
- [Chandola et al. (2009): Anomaly Detection: A Survey](https://dl.acm.org/doi/10.1145/1541880.1541882) — 包括的サーベイ
- [Goldstein & Uchida (2016): A Comparative Evaluation of Unsupervised Anomaly Detection Algorithms](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0152173) — 10手法の実証比較
