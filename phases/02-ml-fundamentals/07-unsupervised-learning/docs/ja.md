---
title: "教師なし学習"
subtitle: "ラベルなし、先生なし。アルゴリズムが自分で構造を見つける"
author: "AI Engineering from Scratch — Phase 2 / Lesson 07"
lang: ja
---

# はじめに — ラベルなしで構造を見つける

これまでの ML レッスンはラベル付きデータ（「入力、そして正しい出力」）を前提にしてきました。
現実ではラベルは高価です。病院には数百万の患者記録があるが、誰も病名を手で付けていません。
EC サイトには数百万のセッションがあるが、顧客セグメントは手作業でラベル付けされていません。

**教師なし学習は、何を探すか教えられずにパターンを見つけます**。似た点をグループ化し、隠れた構造を発見し、異常を浮かび上がらせます。
教師あり学習が解答付き教科書からの学習なら、教師なし学習は生データをじっと眺めてパターンが現れるのを待つことです。

問題：ラベルがないので「正解/不正解」を直接測れません。見つけた構造が意味あるか評価する別の道具が要ります。

ゴールは次の4つです。

- K-Means・DBSCAN・ガウス混合モデルをゼロから実装し、クラスタリング挙動を比較する
- シルエットスコアとエルボー法でクラスタ品質を評価し、最適な K を選ぶ
- DBSCAN が K-Means を上回る場面を説明し、非球状クラスタと外れ値を扱うアルゴリズムを見分ける
- クラスタリングで異常検知パイプラインを作り、正常パターンから逸脱した点を検出する

---

# 1. K-Means — クラスタリングの主役

クラスタリングは各点をグループ（クラスタ）に割り当て、同じグループ内の点が他グループより似ているようにします。
**K-Means** はデータをちょうど $K$ 個のクラスタに分割します。各クラスタは**セントロイド**（重心）を持ち、各点は最も近いセントロイドに属します。

**Lloyd のアルゴリズム**：(1) $K$ 個のランダムな点を初期セントロイドに、(2) 各点を最も近いセントロイドに割り当て、(3) 各セントロイドを割り当てられた点の平均に更新、(4) 割り当てが変わらなくなるまで 2-3 を繰り返す。

```{=latex}
\begin{center}
\begin{tikzpicture}[scale=0.85, font=\scriptsize]
  % クラスタ1（赤、左下）
  \foreach \p in {(0.4,0.6),(0.7,0.3),(0.3,0.2),(0.6,0.8),(0.2,0.5)}
    \filldraw[red!70] \p circle (1.8pt);
  \node[red!60!black] at (0.45,1.15) {$\times$};
  % クラスタ2（青、右下）
  \foreach \p in {(3.2,0.5),(3.5,0.3),(3.0,0.8),(3.6,0.7),(3.3,0.2)}
    \filldraw[blue!70] \p circle (1.8pt);
  \node[blue!60!black] at (3.32,1.05) {$\times$};
  % クラスタ3（緑、上）
  \foreach \p in {(1.8,2.6),(2.1,2.9),(1.6,2.8),(2.0,2.4),(1.9,3.1)}
    \filldraw[green!50!black] \p circle (1.8pt);
  \node[green!40!black] at (1.88,3.3) {$\times$};
  \node[font=\tiny] at (4.6,1.6) {$\times$ = セントロイド};
\end{tikzpicture}
\end{center}
```

**目的関数（イナーシャ）**は各点から割り当てセントロイドへの二乗距離の総和。K-Means はこれを最小化しますが、局所最小しか見つけません（初期化で結果が変わる）。

## K の選択

- **エルボー法**：$K=1,2,\dots$ でイナーシャをプロットし、減少が鈍る「肘」を探す。
- **シルエットスコア**：各点で、自クラスタへの類似度 $a$ と最近の他クラスタへの類似度 $b$ から $(b-a)/\max(a,b)$ を計算（$-1$〜$+1$、高いほど良い）。

---

# 2. DBSCAN — 密度ベースのクラスタリング

K-Means はクラスタが球状と仮定し $K$ を事前に選ぶ必要があります。**DBSCAN** はどちらも仮定せず、
密な領域を疎な領域で隔てられたクラスタとして見つけます。2つのパラメータ：**eps**（近傍半径）と **min_samples**（密領域の最小点数）。

3種類の点：

- **コア点**：eps 内に min_samples 個以上の点を持つ
- **境界点**：コア点の eps 内だが自身はコア点でない
- **ノイズ点**：どちらでもない＝**外れ値**

互いに eps 内のコア点を同じクラスタに連結します。**任意の形のクラスタを見つけ、クラスタ数を自動決定し、外れ値を特定**します。
弱点：密度が異なるクラスタが苦手。

---

# 3. 階層クラスタリングと GMM

**階層クラスタリング**（凝集型・ボトムアップ）：各点を1クラスタから始め、最も近い2クラスタを併合、1つになるまで繰り返し、
**樹状図（dendrogram）**を任意のレベルで切って $K$ クラスタを得ます。
クラスタ間の「近さ」は単連結・完全連結・平均連結・Ward 法で測ります。

**ガウス混合モデル（GMM）**：K-Means の**ハード割当**（各点が1クラスタ）に対し、GMM は**ソフト割当**（各点が各クラスタに属する確率）を与えます。
データが $K$ 個のガウス分布の混合から生成されると仮定し、**EM アルゴリズム**で学習します。

- **E ステップ**：各点が各ガウスに属する確率を計算
- **M ステップ**：各ガウスの平均・共分散・混合重みを更新して尤度を最大化

GMM は楕円形クラスタ（K-Means の球状でなく）を扱え、重なるクラスタを自然に扱えます。

## 使い分け

| 手法 | 得意 | 避けるべき |
|---|---|---|
| K-Means | 大データ、球状クラスタ、既知 $K$ | 不規則な形、外れ値あり |
| DBSCAN | 未知 $K$、任意形状、外れ値検出 | 密度が変動、超高次元 |
| 階層 | 小データ、樹状図、未知 $K$ | 大データ（$O(n^2)$ メモリ） |
| GMM | 重なるクラスタ、ソフト割当 | 超大データ、高次元 |

**異常検知**：K-Means ではどのセントロイドからも遠い点、DBSCAN ではノイズ点、GMM では全ガウスで低確率の点が異常です。

---

# Build It — 自分の手で作る

## K-Means とシルエットスコア

```python
import math, random

def dist(a, b):
    return math.sqrt(sum((x-y)**2 for x, y in zip(a, b)))

def kmeans(data, k, max_iter=100, seed=42):
    random.seed(seed)
    centroids = random.sample(data, k)
    for _ in range(max_iter):
        clusters = [[] for _ in range(k)]
        assign = []
        for p in data:
            nearest = min(range(k), key=lambda j: dist(p, centroids[j]))
            clusters[nearest].append(p); assign.append(nearest)
        new = [[sum(p[d] for p in c)/len(c) for d in range(len(data[0]))]
               if c else random.choice(data) for c in clusters]
        if all(dist(o, n) < 1e-6 for o, n in zip(centroids, new)):
            break
        centroids = new
    return assign, centroids

def silhouette(data, assign):
    clusters = {}
    for i, c in enumerate(assign):
        clusters.setdefault(c, []).append(i)
    if len(clusters) < 2: return 0.0
    scores = []
    for i in range(len(data)):
        own = [j for j in clusters[assign[i]] if j != i]
        if not own: scores.append(0.0); continue
        a = sum(dist(data[i], data[j]) for j in own) / len(own)
        b = min(sum(dist(data[i], data[j]) for j in m)/len(m)
                for c, m in clusters.items() if c != assign[i])
        scores.append((b - a) / max(a, b) if max(a, b) else 0.0)
    return sum(scores) / len(scores)
```

## DBSCAN（密度ベース）

```python
def dbscan(data, eps, min_samples):
    n = len(data)
    labels = [-1]*n; visited = [False]*n; cid = 0
    def neighbors(i):
        return [j for j in range(n) if dist(data[i], data[j]) <= eps]
    for i in range(n):
        if visited[i]: continue
        visited[i] = True
        nb = neighbors(i)
        if len(nb) < min_samples: continue          # ノイズ
        labels[i] = cid
        seeds = [x for x in nb if x != i]
        j = 0
        while j < len(seeds):
            q = seeds[j]
            if not visited[q]:
                visited[q] = True
                qn = neighbors(q)
                if len(qn) >= min_samples:           # q もコア点 → 拡張
                    seeds += [x for x in qn if x not in seeds]
            if labels[q] == -1: labels[q] = cid
            j += 1
        cid += 1
    return labels                                    # -1 がノイズ（外れ値）
```

月型データ（非球状）で DBSCAN は2つの三日月を正しく分離しますが、K-Means は球状を仮定するため失敗します。

---

# Use It — scikit-learn

```python
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.mixture import GaussianMixture

km  = KMeans(n_clusters=3, random_state=42).fit(data)
db  = DBSCAN(eps=1.5, min_samples=5).fit(data)
agg = AgglomerativeClustering(n_clusters=3).fit(data)
gmm = GaussianMixture(n_components=3, random_state=42).fit(data)
```

自作版はライブラリが計算する中身を正確に示します。ライブラリは数値安定性・賢い初期化（K-Means++）・高速化を加えますが、中核は同じです。

---

# AIとのつながり

| 概念 | どこで使われるか |
|---|---|
| K-Means | 顧客セグメント、ベクトル量子化、色削減 |
| DBSCAN | 異常検知、空間データ、任意形状クラスタ |
| GMM / EM | ソフトクラスタリング、密度推定、話者分離 |
| シルエット | クラスタ品質の評価、$K$ 選択 |
| 階層クラスタリング | 系統樹、遺伝子発現解析 |

---

# 演習

1. K-Means++ 初期化（最初をランダム、以降は既存セントロイドからの二乗距離に比例して選ぶ）を実装し、収束速度を比較せよ。
2. Ward 連結の凝集型階層クラスタリングを実装し、樹状図を異なるレベルで切って K-Means と比較せよ。
3. DBSCAN と GMM を同じデータに走らせ、両方が外れ値と判定する点を flag し、不一致の場面を議論せよ。

---

# 用語集

| 用語 | よく言われる説明 | 本当の意味 |
|---|---|---|
| クラスタリング | 「似たものをまとめる」 | グループ内類似度がグループ間類似度を上回るようデータを分割 |
| セントロイド | 「クラスタの中心」 | 割り当てられた点の平均。K-Means の代表点 |
| イナーシャ | 「クラスタの締まり」 | 各点から割り当てセントロイドへの二乗距離の総和 |
| シルエットスコア | 「分離の良さ」 | $(b-a)/\max(a,b)$。$a$=クラスタ内距離、$b$=最近他クラスタ距離 |
| コア点 | 「密領域の点」 | eps 内に min_samples 個以上の近傍を持つ点（DBSCAN） |
| EM アルゴリズム | 「ソフト K-Means」 | E ステップ（確率計算）と M ステップ（パラメータ更新）を交互に |
| 樹状図 | 「クラスタの木」 | 併合の順序と距離を示す木構造 |
| 異常 | 「外れ値」 | 期待パターンに従わない点。DBSCAN のノイズや GMM の低確率点 |

---

# さらに学ぶ

- [Stanford CS229 - Unsupervised Learning](https://cs229.stanford.edu/notes2022fall/main_notes.pdf) — クラスタリングと EM の講義ノート
- [scikit-learn クラスタリングガイド](https://scikit-learn.org/stable/modules/clustering.html) — 全クラスタリング手法の視覚的比較
- [DBSCAN original paper (Ester et al., 1996)](https://www.aaai.org/Papers/KDD/1996/KDD96-037.pdf) — 密度ベースクラスタリングの原論文
