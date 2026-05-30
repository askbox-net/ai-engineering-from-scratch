---
title: "SAM 3 とオープン語彙セグメンテーション"
subtitle: "テキストプロンプトと画像を与え、マッチする全物体のマスクを得る。SAM 3 はこれを単一 forward pass にした"
author: "AI Engineering from Scratch — Phase 4 / Lesson 24"
lang: ja
---

# はじめに — カスケードから単一 forward へ

2023 年の **SAM** は**視覚プロンプト専用**：点をクリックしたりボックスを描いてマスクを返す。「この写真の全オレンジを取って」には**検出器（Grounding DINO）でボックスを生成 → SAM で各々をセグメント**が必要。**Grounded SAM** がこれをパイプライン化したが、**凍結された 2 モデルのカスケード**で誤差累積が避けられなかった。

**SAM 3（Meta、2025 年 11 月、ICLR 2026）はカスケードを潰した**。短い名詞句や画像例示をプロンプトとして受け取り、**マッチする全マスクとインスタンス ID を単一 forward pass で返す**。これが **Promptable Concept Segmentation (PCS)**。2026 年 3 月の Object Multiplex 更新（SAM 3.1）と組み合わせて、**同じコンセプトの複数インスタンスを動画で効率的に追跡**。

本レッスンの主題は**この構造的シフト**。2D セグ・検出・テキスト-画像グラウンディングが**1 モデルに統合**された。本番の問いは「どのパイプラインを連鎖させるか」ではなく**「どの promptable モデルが端から端まで扱うか」**になった。

ゴールは次の4つです。

- SAM（視覚プロンプトのみ）・Grounded SAM / SAM 2（検出器 + SAM）・SAM 3（PCS によるネイティブテキストプロンプト）を区別
- SAM 3 アーキテクチャ：**共有 backbone + 画像検出器 + メモリベース動画トラッカー + presence head + 分離した検出器-トラッカー**
- Hugging Face `transformers` の SAM 3 統合でテキストプロンプト検出・セグメンテーション・動画追跡
- SAM 3 / Grounded SAM 2 / YOLO-World / SAM-MI を遅延・概念複雑さ・配備対象で選択

---

# 1. 3 世代の比較

```{=latex}
\begin{center}
\begin{tikzpicture}[scale=0.7, font=\scriptsize,
  inbox/.style={draw, rounded corners=1pt, fill=blue!10, minimum height=6mm, minimum width=18mm, font=\tiny, align=center},
  model/.style={draw, rounded corners=2pt, minimum height=10mm, minimum width=20mm, font=\tiny\bfseries, align=center},
  outbox/.style={draw, rounded corners=1pt, fill=green!15, minimum height=6mm, minimum width=18mm, font=\tiny, align=center}
]
  % ===== SAM (2023): 視覚プロンプトのみ =====
  \node[font=\bfseries, gray!60!black] at (-7, 5.5) {SAM (2023)};
  \node[font=\tiny, gray] at (-7, 5.0) {視覚プロンプトのみ};

  \node[inbox] (s1_p) at (-8.5, 3.5) {画像 +\\点 / ボックス};
  \node[model, fill=gray!20] (s1_m) at (-7, 2.0) {ViT Encoder\\Mask Decoder};
  \node[outbox] (s1_o) at (-5.5, 0.5) {1 マスク};

  \draw[->] (s1_p) -- (s1_m);
  \draw[->] (s1_m) -- (s1_o);

  \node[font=\tiny, gray, align=center] at (-7, -0.8)
    {1 プロンプト = 1 マスク\\マルチ物体には反復};

  % 区切り線
  \draw[gray!40, dashed] (-3.5, 6) -- (-3.5, -1.2);

  % ===== Grounded SAM 2 (2024): カスケード =====
  \node[font=\bfseries, orange!80!black] at (0, 5.5) {Grounded SAM 2 (2024)};
  \node[font=\tiny, gray] at (0, 5.0) {検出器 + SAM カスケード};

  \node[inbox] (g_t) at (-2, 3.8) {テキスト};
  \node[inbox] (g_i) at (-2, 3.0) {画像};

  \node[model, fill=orange!30] (g_det) at (0, 3.5) {Grounding\\DINO};
  \node[inbox, fill=orange!10] (g_b) at (2, 3.5) {ボックス};
  \node[model, fill=orange!30] (g_sam) at (0, 1.5) {SAM 2};
  \node[outbox] (g_o) at (2, 0.5) {マスク\\+ 追跡};

  \draw[->] (g_t) -- (g_det);
  \draw[->] (g_i) -- (g_det);
  \draw[->] (g_det) -- (g_b);
  \draw[->] (g_b) to[bend left=15] (g_sam);
  \draw[->] (g_i.east) -- (-1, 1.5) -- (g_sam.west);
  \draw[->] (g_sam) -- (g_o);

  \node[font=\tiny, red!70!black, align=center] at (0, -0.8)
    {2 モデルのカスケード\\誤差累積};

  % 区切り線
  \draw[gray!40, dashed] (3.5, 6) -- (3.5, -1.2);

  % ===== SAM 3 (2025): 単一 forward =====
  \node[font=\bfseries, green!50!black] at (7, 5.5) {SAM 3 (2025)};
  \node[font=\tiny, gray] at (7, 5.0) {ネイティブテキスト + 単一 forward};

  \node[inbox, fill=green!10] (s3_t) at (5, 4.0) {テキスト or\\画像例示};
  \node[inbox, fill=green!10] (s3_i) at (5, 3.0) {画像};

  \node[model, fill=green!30] (s3_back) at (7.5, 3.5) {共有\\Backbone};
  \node[model, fill=green!30, minimum width=30mm] (s3_heads) at (7.5, 1.5)
    {検出器 + メモリ\\トラッカー + Presence};
  \node[outbox, minimum width=30mm] (s3_o) at (7.5, -0.0)
    {全マスク + ID\\+ 動画追跡};

  \draw[->] (s3_t) -- (s3_back);
  \draw[->] (s3_i) -- (s3_back);
  \draw[->] (s3_back) -- (s3_heads);
  \draw[->] (s3_heads) -- (s3_o);

  \node[font=\tiny, green!50!black, align=center] at (7.5, -1.0)
    {Promptable Concept Segmentation\\1 プロンプトで全マッチ};

  % 下のキャプション
  \node[font=\tiny, gray, align=center] at (0, -2.5)
    {SAM 1：個別プロンプトが必要 \quad Grounded SAM 2：検出器 + SAM の連鎖、誤差累積\\
     SAM 3：テキスト直接受付、4M ユニーク概念で訓練、SA-CO で 75-80\% 人間性能};
\end{tikzpicture}
\end{center}
```

**読み方**（3 世代の進化）：

- **SAM 2023**（灰、左）：点/ボックスのみ。**1 プロンプト = 1 マスク**、マルチ物体には反復が必要
- **Grounded SAM 2 2024**（橙、中央）：Grounding DINO → SAM 2 のカスケード。**2 モデルの誤差累積**
- **SAM 3 2025**（緑、右）：共有 backbone + 検出器 + メモリトラッカー + presence head。**テキスト直接受付、単一 forward で全マッチ**

---

# 2. Promptable Concept Segmentation (PCS)

「概念プロンプト」= 短い名詞句（`"yellow school bus"`・`"striped red umbrella"`・`"hand holding a mug"`）または画像例示。
モデルは**画像内のマッチする全インスタンスのマスク + マッチごとの固有 ID** を返す。

古典 SAM との 3 つの違い：

1. **インスタンス別プロンプト不要**——1 テキストプロンプトで全マッチを返す
2. **オープン語彙**——自然言語で記述可能な任意の概念
3. **複数インスタンス同時返却**——プロンプトあたり 1 マスクではない

---

# 3. 主要なアーキテクチャ要素

| 要素 | 役割 |
|---|---|
| **共有 backbone** | 1 つの ViT が画像を処理。検出器ヘッドとメモリベーストラッカーが共に参照 |
| **Presence head** | 概念が画像に**存在するか**を予測。「ここにあるか?」と「どこか?」を分離、不在概念での false positive を削減 |
| **分離した検出器-トラッカー** | 画像レベル検出と動画レベル追跡に別ヘッド、相互干渉防止 |
| **メモリバンク** | 動画追跡用にフレーム間でインスタンス別特徴を格納（SAM 2 と同機構） |

---

# 4. 大規模訓練

SAM 3 は **400 万ユニーク概念**で訓練——AI + 人間レビューで反復的にアノテーション・補正するデータエンジンが生成。

新 **SA-CO ベンチマーク**は **27 万ユニーク概念**——従来オープン語彙ベンチマークの **50 倍**。SAM 3 は SA-CO で**人間性能の 75〜80% に到達**、既存システムを画像 + 動画 PCS で 2 倍上回る。

---

# 5. SAM 3.1 Object Multiplex

**2026 年 3 月の更新**：**Object Multiplex** は同じ概念の多インスタンスを同時追跡する**共有メモリ機構**を導入。

従来：N インスタンス追跡 = N 個の別メモリバンク。
Multiplex：**1 つの共有メモリ + インスタンス別クエリ**に統合。
結果：**精度を犠牲にせず、マルチ物体追跡が劇的に高速**。

---

# 6. 2026 年に Grounded SAM がまだ意味を持つ場面

- 特定のオープン語彙検出器（DINO-X・Florence-2）を差し込む必要があるとき
- SAM 3 のライセンス（HF でゲート付き）がブロッカーになるとき
- 検出器のしきい値を SAM 3 が公開する以上に制御したいとき
- 検出器コンポーネントの研究 / ablation

**モジュラーパイプラインも依然有効**。だがほとんどの本番作業では **SAM 3 が単純な答え**。

---

# 7. YOLO-World vs SAM 3

| モデル | 内容 | 用途 |
|---|---|---|
| **YOLO-World** | オープン語彙**検出のみ**（マスクなし）、実時間 | 高 fps でボックスだけ必要なとき |
| **SAM 3** | フルセグメンテーション + 追跡、より重い | マスクや追跡が必要な任意のとき |

**本番の分担**：YOLO-World は実時間検出のみパイプライン（ロボティクスナビ・高速ダッシュボード）、SAM 3 はマスク/追跡が必要なもの全て。

---

# 8. SAM-MI 効率化

**SAM-MI（2025-2026）** は SAM のデコーダボトルネックに対処：

- **疎な点プロンプト**：密プロンプトの代わりに少数の優良点、デコーダ呼び出しを **96% 削減**
- **浅いマスク集約**：荒いマスク予測 1 枚にマージ
- **分離したマスク注入**：デコーダが再実行でなく事前計算マスク特徴を受け取る

**結果**：オープン語彙ベンチマークで Grounded-SAM の**約 1.6 倍高速化**。

---

# Build It — 実装

## プロンプト構築

ユーザ文 → SAM 3 概念プロンプトリストへ変換するヘルパ：

```python
def split_concepts(sentence):
    """マルチコンセプトプロンプトのヒューリスティック分割。短い名詞句リストを返す"""
    for sep in [",", ";", "and", "or", "&"]:
        if sep in sentence:
            parts = [p.strip() for p in sentence.replace("and ", ",").split(",")]
            return [p for p in parts if p]
    return [sentence.strip()]

print(split_concepts("cats, dogs and balloons"))                          # ['cats', 'dogs', 'balloons']
```

**SAM 3 は forward 1 回につき 1 概念**——マルチ概念クエリではループまたはバッチ。

## 後処理ヘルパ

SAM 3 の生出力 → Lesson 16 パイプライン契約に合うクリーンな検出リストへ：

```python
from dataclasses import dataclass
from typing import List

@dataclass
class ConceptDetection:
    concept: str
    instance_id: int
    box: tuple                                                            # (x1, y1, x2, y2)
    score: float
    mask_rle: str                                                         # 実行長符号化

def rle_encode(binary_mask):
    flat = binary_mask.flatten().astype("uint8")
    runs = []
    prev, count = flat[0], 0
    for v in flat:
        if v == prev: count += 1
        else:
            runs.append((int(prev), count))
            prev, count = v, 1
    runs.append((int(prev), count))
    return ";".join(f"{v}x{c}" for v, c in runs)
```

**RLE で**多数の高解像度マスクでも応答ペイロードが小さい。SAM 2・SAM 3・Grounded SAM 2 で同形式が動く。

## 統一オープン語彙セグインターフェース

バックエンド（SAM 3・Grounded SAM 2・YOLO-World + SAM 2）を 1 メソッドの裏に隠す。バックエンド切替で下流コードが変わらない：

```python
from abc import ABC, abstractmethod
import numpy as np

class OpenVocabSeg(ABC):
    @abstractmethod
    def detect(self, image: np.ndarray, concept: str) -> List[ConceptDetection]:
        ...

class StubOpenVocabSeg(OpenVocabSeg):
    """実モデル未ロード時のパイプラインテスト用決定的スタブ"""
    def detect(self, image, concept):
        h, w = image.shape[:2]
        return [
            ConceptDetection(concept=concept, instance_id=0,
                box=(w*0.2, h*0.3, w*0.5, h*0.8), score=0.89,
                mask_rle="0x100;1x50;0x200"),
            ConceptDetection(concept=concept, instance_id=1,
                box=(w*0.55, h*0.25, w*0.85, h*0.75), score=0.74,
                mask_rle="0x80;1x40;0x220"),
        ]
```

実 `SAM3OpenVocabSeg` サブクラスは `transformers.Sam3Model` + `Sam3Processor` をラップ。

## Hugging Face SAM 3 利用（参考）

```python
from transformers import Sam3Processor, Sam3Model
import torch

processor = Sam3Processor.from_pretrained("facebook/sam3")
model = Sam3Model.from_pretrained("facebook/sam3").eval()

inputs = processor(images=pil_image, return_tensors="pt")
inputs = processor.set_text_prompt(inputs, "yellow school bus")

with torch.no_grad():
    outputs = model(**inputs)

masks  = processor.post_process_masks(outputs.masks, inputs.original_sizes,
                                       inputs.reshaped_input_sizes)
boxes  = outputs.boxes
scores = outputs.scores
```

**1 プロンプト、全マッチ、単一 forward**。

---

# Use It — 本番配備パターン

| パターン | 内容 |
|---|---|
| **実時間アノテーション** | SAM 3 + CVAT の label-as-text-prompt 機能。アノテータがラベル名を選択、SAM 3 が全マッチを事前ラベル付け。レビューと修正 |
| **動画解析** | SAM 3.1 Object Multiplex でマルチ物体追跡、フレームをメモリベーストラッカーへ |
| **ロボティクス** | SAM 3 でオープン語彙操作（「赤いカップを取って」）、計画プリミティブとして動作 |
| **医療画像** | 医療概念で fine-tune した SAM 3、HF でアクセス申請が必要 |

**Ultralytics** が SAM 3 をパッケージ化：

```python
from ultralytics import SAM
model = SAM("sam3.pt")
results = model(image_path, prompts="yellow school bus")
```

YOLO と SAM 2 と**同一インターフェース**。

---

# AIとのつながり

| 概念 | どこで使われるか |
|---|---|
| Promptable Concept Segmentation | ロボティクス把持・自律運転・医療画像の汎用基盤 |
| Presence Head | 不在概念での false positive 削減、安全クリティカル用途 |
| メモリベース動画追跡 | 監視カメラ・スポーツ分析・動画編集 |
| Object Multiplex | 群衆追跡、サッカー選手追跡、交通モニタリング |
| Grounded SAM 2 | 検出器スワップが必要なカスタマイズ、研究 ablation |
| SAM-MI | エッジ配備のオープン語彙セグ、リアルタイム要件 |
| YOLO-World | 検出のみで十分なケース、最速 |

---

# 演習

1. **(易)** 自分で選んだ概念プロンプトで 10 画像に SAM 3 を実行。同画像で SAM 2 + Grounding DINO 1.5 と比較。**各モデルが見落とした概念**を報告。
2. **(中)** SAM 3 の上に**「クリックで含める / クリックで除外」UI** を構築：テキストプロンプトが候補インスタンスを返し、ユーザクリックで採用を選択。最終概念集合を JSON 出力。
3. **(難)** カスタム概念集合（例：電子部品 5 種類）で SAM 3 を fine-tune（各 20 ラベル付き画像）。同テスト集合のゼロショット SAM 3 と比較、**マスク IoU の改善**を測定。

---

# 用語集

| 用語 | よく言われる説明 | 本当の意味 |
|---|---|---|
| オープン語彙セグメンテーション | 「テキストでセグメント」 | 固定ラベル集合でなく、自然言語で記述された物体のマスクを生成 |
| PCS | 「Promptable Concept Segmentation」 | SAM 3 の核タスク——名詞句または画像例示で全マッチインスタンスをセグメント |
| 概念プロンプト | 「テキスト入力」 | 短い名詞句または画像例示、完全な文ではない |
| Presence head | 「ここにあるか?」 | 局在化前に概念が画像に存在するか判定する SAM 3 モジュール |
| SA-CO | 「SAM 3 ベンチマーク」 | 27 万概念のオープン語彙セグメンテーションベンチマーク、従来の 50 倍 |
| Object Multiplex | 「SAM 3.1 の更新」 | 共有メモリ式マルチ物体追跡、同概念の多インスタンスを高速並列追跡 |
| Grounded SAM 2 | 「モジュラーパイプライン」 | 検出器 + SAM 2 のカスケード、検出器スワップが重要なときに有効 |
| SAM-MI | 「効率版 SAM」 | Mask Injection で Grounded-SAM 比 1.6 倍高速化 |

---

# さらに学ぶ

- [SAM 3: Segment Anything with Concepts (arXiv 2511.16719)](https://arxiv.org/abs/2511.16719)
- [SAM 3.1 Object Multiplex (Meta AI、2026 年 3 月)](https://ai.meta.com/blog/segment-anything-model-3/)
- [SAM 3 モデルページ (Hugging Face)](https://huggingface.co/facebook/sam3)
- [Grounded SAM 2 チュートリアル (PyImageSearch)](https://pyimagesearch.com/2026/01/19/grounded-sam-2-from-open-set-detection-to-segmentation-and-tracking/)
- [Ultralytics SAM 3 ドキュメント](https://docs.ultralytics.com/models/sam-3/)
- [SAM3-I: Instruction-aware SAM (arXiv 2512.04585)](https://arxiv.org/abs/2512.04585)
