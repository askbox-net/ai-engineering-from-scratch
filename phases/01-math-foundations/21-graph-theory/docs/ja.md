---
title: "機械学習のためのグラフ理論"
subtitle: "グラフは「関係」のデータ構造。データに繋がりがあるなら、グラフ理論が要る"
author: "AI Engineering from Scratch — Phase 1 / Lesson 21"
lang: ja
---

# はじめに — 関係が信号を運ぶ

ソーシャルネットワーク、分子、知識ベース、引用ネットワーク、道路地図——すべてグラフです。
従来の ML はデータを平らな表として扱います。各行が独立、各特徴が列。
しかし**繋がりの構造が重要**なとき、表は失敗します。

ソーシャルネットワークでユーザーが買う商品を予測したい。本人の購買履歴も重要ですが、**友人の履歴の方が重要**——
繋がりが信号を運びます。分子がタンパク質に結合するかも、原子だけでなく**原子の結合構造**が本質です。

**グラフニューラルネット（GNN）**は深層学習で最も成長著しい分野で、創薬・推薦・不正検知・知識グラフ推論を支えます。
すべての GNN は基本的なグラフ理論の上に成り立ちます。必要なのは4つ：行列表現・探索・ラプラシアン・メッセージパッシング。

ゴールは次の4つです。

- 隣接行列/リスト表現を持つグラフクラスを作り、BFS と DFS を実装する
- グラフラプラシアンを計算し、固有値で連結成分の検出とノードのクラスタリングを行う
- 正規化隣接行列の乗算として GNN 風のメッセージパッシングを1ラウンド実装する
- Fiedler ベクトルでグラフを分割するスペクトルクラスタリングを適用する

---

# 1. グラフと隣接行列

グラフ $G=(V, E)$ は頂点（ノード）$V$ と辺（エッジ）$E$ からなります。

- **有向 / 無向**：無向では辺 $(u,v)$ が双方向、有向（ダイグラフ）では $u \to v$ のみ
- **重み付き / 重みなし**：辺に距離・コスト・強度の数値を持つか

**隣接行列** $A$ が中心の表現です。$A_{ij} = 1$ なら $i \to j$ に辺、0 なら辺なし。無向では対称。

```{=latex}
\begin{center}
\begin{tikzpicture}[>=Stealth, scale=1.0, every node/.style={circle, draw, fill=blue!10, font=\scriptsize, minimum size=6mm}]
  \node (0) at (0,1.5) {0};
  \node (1) at (0,0) {1};
  \node (2) at (1.5,0.75) {2};
  \node (3) at (3,0.75) {3};
  \node (4) at (4.3,0.75) {4};
  \begin{scope}[every node/.style={}]
    \draw (0) -- (1);
    \draw (0) -- (2);
    \draw (1) -- (2);
    \draw (2) -- (3);
    \draw (3) -- (4);
  \end{scope}
\end{tikzpicture}
\end{center}
```

上のグラフ（辺 0-1, 0-2, 1-2, 2-3, 3-4）の隣接行列は次のとおりです。

$$
A = \begin{bmatrix}
0 & 1 & 1 & 0 & 0 \\
1 & 0 & 1 & 0 & 0 \\
1 & 1 & 0 & 1 & 0 \\
0 & 0 & 1 & 0 & 1 \\
0 & 0 & 0 & 1 & 0
\end{bmatrix}
$$

隣接行列はすべての GNN の入力です。$A$ への行列演算が、グラフへの演算に対応します。

---

# 2. 次数・次数行列

ノードの**次数**は接続する辺の数。**次数行列** $D$ は対角行列で、$D_{ii}$ がノード $i$ の次数です。
次数はノードの重要度を表します（高次数＝ハブ）。
ソーシャルネットワークはべき乗則（少数のハブ・多数の葉）、ランダムグラフはポアソン分布の次数を持ちます。

---

# 3. BFS と DFS

2つの基本的なグラフ探索です。

- **幅優先探索（BFS）**：隣接ノードを先に全部、次に隣の隣。**キュー（FIFO）**を使う。
  重みなしグラフで**最短経路**を見つける（社会ネットワークのホップ距離）。
- **深さ優先探索（DFS）**：行けるところまで深く進んでから戻る。**スタック（LIFO）**または再帰。
  連結成分・閉路検出・トポロジカルソートに有用。

両者ともノードを1回ずつ訪れ、$O(V+E)$ 時間です。

| アルゴリズム | データ構造 | 見つけるもの |
|---|---|---|
| BFS | キュー | 最短経路 |
| DFS | スタック | 連結成分・閉路 |

---

# 4. グラフラプラシアン

$$
L = D - A
$$

スペクトルグラフ理論で最も重要な行列です。注目すべき性質：

1. **半正定値**：全固有値 $\ge 0$
2. **ゼロ固有値の数 = 連結成分の数**：連結グラフはちょうど1つのゼロ固有値
3. **最小非ゼロ固有値（Fiedler 値）が連結性を測る**：大きいほどよく連結、小さいとボトルネック
4. **Fiedler 値の固有ベクトル（Fiedler ベクトル）が最良の分割を示す**：正の値のノードを一方、負の値を他方へ——これがスペクトルクラスタリング

## スペクトルクラスタリング

```
1. ラプラシアン L を計算
2. L の最小固有ベクトル k 個を求める（連結グラフでは全1の第1ベクトルを飛ばす）
3. それらを各ノードの新しい座標に使う
4. その座標で k-means を実行
```

なぜ効くか：$L$ の固有ベクトルはグラフ上の「最も滑らかな」関数を符号化します。
よく連結したノードは似た固有ベクトル値を、ボトルネックで隔てられたノードは異なる値を取り、自然にクラスタを分離します。

---

# 5. メッセージパッシング — GNN の核

各ノードが隣人からメッセージを集め、集約し、自分の状態を更新します。

$$
h_v^{(k+1)} = \mathrm{UPDATE}\Bigl(h_v^{(k)},\ \mathrm{AGGREGATE}\bigl(\{h_u^{(k)} : u \in N(v)\}\bigr)\Bigr)
$$

最も単純には、集約＝平均、更新＝線形変換＋活性化。これは**行列乗算に他なりません**。

$$
H^{(k+1)} = \sigma\bigl(A_{\text{norm}}\, H^{(k)}\, W\bigr)
$$

$A_{\text{norm}}$ は各行の和が1の正規化隣接行列。1ラウンドで各ノードは隣人を「見て」、
$K$ ラウンドで $K$ ホップ近傍の情報を得ます。

**GCN**（Kipf & Welling, 2017）は自己ループ付き $\hat{A} = A + I$ を使い、対称正規化します。

$$
H^{(l+1)} = \sigma\bigl(\hat{D}^{-1/2}\hat{A}\hat{D}^{-1/2}\, H^{(l)}\, W^{(l)}\bigr)
$$

この正規化は対称正規化ラプラシアン $L_{\text{sym}} = I - D^{-1/2}AD^{-1/2}$ に関係します。
**ラプラシアンを理解することが、GCN がなぜ効くかを理解すること**です。

---

# Build It — 自分の手で作る

## グラフクラスとラプラシアン

```python
import numpy as np

class Graph:
    def __init__(self, n_nodes, directed=False):
        self.n, self.directed = n_nodes, directed
        self.adj = {i: {} for i in range(n_nodes)}

    def add_edge(self, u, v, w=1.0):
        self.adj[u][v] = w
        if not self.directed:
            self.adj[v][u] = w

    def neighbors(self, node):
        return list(self.adj[node].keys())

    def adjacency_matrix(self):
        A = np.zeros((self.n, self.n))
        for u in range(self.n):
            for v, w in self.adj[u].items():
                A[u][v] = w
        return A

    def laplacian(self):
        A = self.adjacency_matrix()
        D = np.diag(A.sum(axis=1))
        return D - A                             # L = D - A
```

## BFS とスペクトルクラスタリング

```python
from collections import deque

def bfs(graph, start):
    visited, order = {start}, []
    queue = deque([(start, 0)])
    dist = {}
    while queue:
        node, d = queue.popleft()
        order.append(node); dist[node] = d        # BFS レベル = 最短ホップ数
        for nb in graph.neighbors(node):
            if nb not in visited:
                visited.add(nb)
                queue.append((nb, d + 1))
    return order, dist

def spectral_clustering(graph):
    L = graph.laplacian()
    eigenvalues, eigenvectors = np.linalg.eigh(L)  # 対称行列、昇順
    fiedler = eigenvectors[:, 1]                   # 第2固有ベクトル
    return (fiedler >= 0).astype(int)              # 符号で2分割

def message_passing(graph, H, W):
    A = graph.adjacency_matrix()
    A_norm = A / A.sum(axis=1, keepdims=True).clip(min=1)   # 行正規化
    return (A_norm @ H) @ W                        # 隣人平均 → 線形変換
```

固有値のゼロの個数が連結成分の数、Fiedler ベクトルの符号が最良の2分割を与えます。

---

# Use It — networkx / NumPy

```python
import networkx as nx
import numpy as np

G = nx.karate_club_graph()
L = nx.laplacian_matrix(G).toarray().astype(float)
eigenvalues = np.linalg.eigvalsh(L)
print("最小固有値:", np.round(eigenvalues[:5], 4))     # ゼロの数 = 連結成分数
print("Fiedler 値:", round(eigenvalues[1], 4))         # 連結性

pr = nx.pagerank(G)                                     # ノード重要度
print(sorted(pr.items(), key=lambda x: -x[1])[:3])
```

networkx は最適化された C バックエンドで任意サイズのグラフを扱います。自作版は仕組みの理解に。

---

# AIとのつながり

| 概念 | どこで使われるか |
|---|---|
| 隣接行列 | GCN/GAT/GraphSAGE の入力 |
| ラプラシアン | スペクトルクラスタリング、ChebNet |
| BFS/DFS | 知識グラフ探索、最短経路 |
| メッセージパッシング | あらゆる GNN 層 |
| Fiedler 値 / スペクトルギャップ | グラフ分割、ランダムウォークの混合 |
| PageRank | ノード重要度、ウェブ検索 |

---

# 演習

1. PageRank をゼロから実装せよ（$d=0.85$、収束まで反復）。小さなウェブグラフで試せ。
2. 2つの明確に分離したクラスタ（2クリークを1辺で接続）でスペクトルクラスタリングを実行し、正しい分割を確かめよ。
3. 重み付きグラフの最短経路に Dijkstra を実装し、一様重みでの BFS と比較せよ。
4. 2層のメッセージパッシングを実装し、2ラウンド後に各ノードが2ホップ近傍の情報を持つことを示せ。
5. Karate Club グラフ（34ノード）で次数分布・ラプラシアン固有値・スペクトルクラスタリングを計算し、既知の分割と比較せよ。

---

# 用語集

| 用語 | よく言われる説明 | 本当の意味 |
|---|---|---|
| グラフ | 「ノードと辺」 | 対の関係を符号化する構造 $G=(V,E)$ |
| 隣接行列 | 「接続表」 | $A_{ij}=1$ ならノード $i,j$ が連結 |
| 次数 | 「ノードの繋がり度」 | ノードに接する辺の数 |
| ラプラシアン | 「D 引く A」 | $L=D-A$。固有値がグラフ構造を明かす |
| Fiedler 値 | 「代数的連結性」 | $L$ の最小非ゼロ固有値。連結の良さを測る |
| BFS | 「レベル順探索」 | 隣を先に訪れ最短経路を見つける |
| DFS | 「深さ優先」 | 一つの経路を最後までたどってから戻る |
| メッセージパッシング | 「ノードが隣と話す」 | 隣人の情報を集約。GNN の核 |
| スペクトルクラスタリング | 「固有ベクトルでクラスタ」 | ラプラシアンの固有ベクトルでグラフを分割 |
| 連結成分 | 「別々の塊」 | 全ノードが互いに到達可能な極大部分グラフ |

---

# さらに学ぶ

- [Kipf & Welling (2017): Semi-Supervised Classification with GCN](https://arxiv.org/abs/1609.02907) — 現代 GNN を立ち上げた論文
- [Spielman: Spectral Graph Theory](http://www.cs.yale.edu/homes/spielman/561/) — ラプラシアン・スペクトルギャップの定番講義
- [Hamilton (2020): Graph Representation Learning](https://www.cs.mcgill.ca/~wlh/grl_book/) — GNN を基礎から応用まで
- [Veličković et al. (2018): Graph Attention Networks](https://arxiv.org/abs/1710.10903) — メッセージパッシングに注意機構を拡張
