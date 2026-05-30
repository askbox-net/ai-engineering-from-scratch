---
title: "完全な Vision パイプラインを作る — Capstone"
subtitle: "本番ビジョンシステムはモデルとルールの連鎖、データ契約で接続される。部品はこの Phase に全て揃っている。Capstone はそれらをエンドツーエンドで配線する"
author: "AI Engineering from Scratch — Phase 4 / Lesson 16"
lang: ja
---

# はじめに — モデル単体ではなく「連鎖」が製品

個々のビジョンモデルは有用、**ビジョン製品はそれらの連鎖**：

- **小売棚監査** = 検出器 + 商品分類器 + 価格 OCR
- **自動運転** = 2D 検出 + 3D 検出 + セグメンタ + トラッカー + プランナー
- **医療プレスクリーン** = セグメンタ + 領域分類器 + 臨床 UI

**連鎖の配線こそが ML プロトタイプと製品を分ける部分**。各モデル間インターフェースが新しいバグの場所。各座標変換・各正規化・各マスクリサイズが**サイレント失敗の候補**。**パイプラインは最弱インターフェースの強さしか持たない**。

この Capstone は**最小限の本番パイプライン**を組み立てます：検出 + 分類 + 構造化出力 + サービング層。Phase 4 の残り全て（Mask R-CNN を YOLOv8 に置換・OCR ヘッド追加・セグメンテーション枝追加・トラッカー追加）が**この骨組みに差し込めます**。**アーキテクチャは安定、部品は差し替え可能**。

ゴールは次の4つです。

- **本番ビジョンパイプライン**を設計：物体検出 → 分類 → 構造化 JSON 出力、全失敗パス処理込み
- 検出器（Mask R-CNN または YOLO）・分類器（ConvNeXt-Tiny）・データ契約（Pydantic）を 1 サービスに統合
- エンドツーエンドベンチマークで**最初のボトルネック**（通常は前処理、次に検出器）を特定
- 画像アップロードを受けてパイプラインを実行し検出 + 分類を返す**最小 FastAPI サービス**を出荷

---

# 1. パイプラインの 7 段階

```
HTTP request + image bytes
  → 1. Decode + preprocess
  → 2. Detector（YOLO / Mask R-CNN）
  → 3. Crop + resize each detection
  → 4. Classifier（ConvNeXt-Tiny）
  → 5. Aggregate detections + classes
  → 6. Pydantic validation
  → 7. JSON response
```

**2 つのモデル段階が高価、残り 5 段階がバグの住処**。

---

# 2. レイテンシ分布 — どこが本当のボトルネックか

```{=latex}
\begin{center}
\begin{tikzpicture}[scale=0.85, font=\scriptsize]
  % ===== タイトル =====
  \node[font=\bfseries] at (4, 6.8) {段階別レイテンシ分布（典型値）};

  % ===== CPU 側 =====
  \node[font=\bfseries, blue!70!black] at (-2.5, 5.8) {CPU 配備};

  % y 軸
  \draw[->, gray!60] (-5, 5.3) -- (-5, 0.3);
  \node[font=\tiny, rotate=90] at (-5.5, 2.8) {ms};

  % CPU バー：preprocess 3ms、detect 400ms、classify 30ms、postproc 5ms
  \def\barwd{0.8}
  \fill[orange!30] (-4.5, 0.5) rectangle (-4.5+\barwd, 0.65);
  \node[font=\tiny] at (-4.1, 0.95) {3 ms};
  \node[font=\tiny, anchor=north] at (-4.1, 0.4) {preproc};

  \fill[red!40] (-3.0, 0.5) rectangle (-3.0+\barwd, 4.5);
  \node[font=\tiny, white] at (-2.6, 2.5) {400 ms};
  \node[font=\tiny, anchor=north] at (-2.6, 0.4) {\textbf{detect}};

  \fill[blue!30] (-1.5, 0.5) rectangle (-1.5+\barwd, 0.8);
  \node[font=\tiny] at (-1.1, 1.1) {30 ms};
  \node[font=\tiny, anchor=north] at (-1.1, 0.4) {classify};

  \fill[green!30] (0, 0.5) rectangle (0+\barwd, 0.55);
  \node[font=\tiny] at (0.4, 0.85) {5 ms};
  \node[font=\tiny, anchor=north] at (0.4, 0.4) {postproc};

  \node[font=\tiny, red!70!black, align=center] at (-2, -0.3)
    {ボトルネック：\textbf{detect}（90\%）};

  % ===== GPU 側 =====
  \node[font=\bfseries, green!50!black] at (6, 5.8) {GPU 配備};

  % y 軸
  \draw[->, gray!60] (3.5, 5.3) -- (3.5, 0.3);
  \node[font=\tiny, rotate=90] at (3.0, 2.8) {ms};

  % GPU バー：preprocess 3ms、detect 30ms、classify 5ms、postproc 5ms
  \fill[orange!30] (4, 0.5) rectangle (4+\barwd, 0.8);
  \node[font=\tiny] at (4.4, 1.1) {3 ms};
  \node[font=\tiny, anchor=north] at (4.4, 0.4) {preproc};

  \fill[red!40] (5.5, 0.5) rectangle (5.5+\barwd, 3.5);
  \node[font=\tiny, white] at (5.9, 2.0) {30 ms};
  \node[font=\tiny, anchor=north] at (5.9, 0.4) {detect};

  \fill[blue!30] (7, 0.5) rectangle (7+\barwd, 1.0);
  \node[font=\tiny] at (7.4, 1.3) {5 ms};
  \node[font=\tiny, anchor=north] at (7.4, 0.4) {classify};

  \fill[green!30] (8.5, 0.5) rectangle (8.5+\barwd, 1.0);
  \node[font=\tiny] at (8.9, 1.3) {5 ms};
  \node[font=\tiny, anchor=north] at (8.9, 0.4) {postproc};

  \node[font=\tiny, red!70!black, align=center] at (6.5, -0.3)
    {ボトルネック分散：\textbf{detect + preproc} で 70\%\\preproc の相対重要度↑};

  % 中央の分離線
  \draw[gray!50, dashed] (1.5, 5.5) -- (1.5, -0.5);

  % キャプション
  \node[font=\tiny, gray, align=center] at (2, -1.5)
    {3 つの真実：(1) 前処理は意外と大きい \quad
     (2) 検出器が GPU 時間の 70--90\% を占める \quad
     (3) 後処理（NMS・RLE）は GPU で安いが CPU で高い\\
     CPU では\textbf{detect が支配的}、GPU では\textbf{preproc/postproc が相対的に重く}なる};
\end{tikzpicture}
\end{center}
```

**読み方**：

- **左（CPU 配備、青ラベル）**：detect が 400 ms で**圧倒的にボトルネック**（全体の 90%）。他は誤差レベル
- **右（GPU 配備、緑ラベル）**：detect は 30 ms に縮むが、**preprocess と postprocess の相対重要度が上がる**

**3 つの真実**：

1. 前処理は意外と大きな単一ブロック——JPEG 復号・色空間変換・リサイズが CPU 律速
2. 検出器が GPU 時間の 70-90%
3. 後処理（NMS・RLE）は GPU で安価、**CPU では高価**

**分布を知ることが、最適化を「優先順位リスト」に変える**。

---

# 3. Pydantic データ契約

**全モデル境界が型付きオブジェクトに**。サイレント失敗を loud にする：

```python
Detection(
    box: tuple[float, float, float, float],   # (x1, y1, x2, y2) 絶対ピクセル
    score: float,                              # [0, 1]
    class_id: int,                             # 検出器のラベルマップ
    mask: Optional[list[list[int]]],           # 存在すれば RLE エンコード
)

PipelineResult(
    image_id: str,
    detections: list[Detection],
    classifications: list[Classification],
    inference_ms: float,
)
```

検出器がボックスを `(x1, y1, x2, y2)` でなく `(cx, cy, w, h)` で返すと、**Pydantic の検証が境界で失敗**——下流クロップが静かに空領域を返すデバッグから即座に解放される。

---

# 4. 失敗モードと処理

| 失敗 | 処理 |
|---|---|
| 空検出 | 空リスト返却、クラッシュ禁止。ログ |
| 範囲外ボックス | クロップ前に画像サイズに clamp |
| 微小クロップ | 分類器の最小入力サイズ未満ならスキップ |
| 壊れたアップロード | 500 ではなく**特定エラーコード**で 400 |
| モデルロード失敗 | サービス起動時に失敗、初回リクエストでなく |

**本番パイプラインは各失敗を汎用 `try/except` で隠さない**。**各失敗に名前付きコードと応答**。

---

# 5. バッチング

本番サービスは複数クライアントを処理。リクエスト間で検出と分類をバッチ化すると**スループットが倍増**。トレードオフは**バッチが埋まるまでの追加レイテンシ**。

典型設定：最大 20 ms までリクエスト収集 → バッチ処理 → 応答配分。
`torchserve` と `triton` はネイティブ対応、小サービスは自前マイクロバッチャー。

---

# Build It — 実装

## データ契約

```python
from pydantic import BaseModel, Field
from typing import List, Optional, Tuple

class Detection(BaseModel):
    box:      Tuple[float, float, float, float]
    score:    float = Field(ge=0, le=1)
    class_id: int   = Field(ge=0)
    mask_rle: Optional[str] = None

class Classification(BaseModel):
    detection_index: int
    class_id:   int
    class_name: str
    score:      float = Field(ge=0, le=1)

class PipelineResult(BaseModel):
    image_id:        str
    detections:      List[Detection]
    classifications: List[Classification]
    inference_ms:    float
```

**5 秒のコードが、本格パイプラインで 1 時間のデバッグを節約**。

## 最小 Pipeline クラス

```python
import time, numpy as np, torch
from PIL import Image

class VisionPipeline:
    def __init__(self, detector, classifier, class_names,
                 device="cpu", min_crop=32):
        self.detector  = detector.to(device).eval()
        self.classifier = classifier.to(device).eval()
        self.class_names = class_names
        self.device = device
        self.min_crop = min_crop

    def preprocess(self, image):
        if isinstance(image, Image.Image):
            image = np.asarray(image.convert("RGB"))
        tensor = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        return tensor.to(self.device)

    @torch.no_grad()
    def detect(self, image_tensor):
        return self.detector([image_tensor])[0]

    @torch.no_grad()
    def classify(self, crops):
        if len(crops) == 0: return []
        batch = torch.stack(crops).to(self.device)
        logits = self.classifier(batch)
        probs = logits.softmax(-1)
        scores, cls = probs.max(-1)
        return list(zip(cls.tolist(), scores.tolist()))

    def run(self, image, image_id="anonymous"):
        t0 = time.perf_counter()
        tensor = self.preprocess(image)
        det = self.detect(tensor)

        crops, detections, valid_indices = [], [], []
        for i, (box, score, cls) in enumerate(
            zip(det["boxes"], det["scores"], det["labels"])
        ):
            x1, y1, x2, y2 = [max(0, int(b)) for b in box.tolist()]
            x2 = min(x2, tensor.shape[-1])                                # clamp
            y2 = min(y2, tensor.shape[-2])
            detections.append(Detection(
                box=(x1, y1, x2, y2), score=float(score), class_id=int(cls),
            ))
            if (x2 - x1) < self.min_crop or (y2 - y1) < self.min_crop:    # 微小スキップ
                continue
            crop = tensor[:, y1:y2, x1:x2]
            crop = torch.nn.functional.interpolate(
                crop.unsqueeze(0), size=(224, 224),
                mode="bilinear", align_corners=False,
            )[0]
            crops.append(crop)
            valid_indices.append(i)

        class_preds = self.classify(crops)
        classifications = [
            Classification(
                detection_index=vi,
                class_id=int(cls_id),
                class_name=self.class_names[cls_id],
                score=float(cls_score),
            )
            for vi, (cls_id, cls_score) in zip(valid_indices, class_preds)
        ]

        return PipelineResult(
            image_id=image_id,
            detections=detections,
            classifications=classifications,
            inference_ms=(time.perf_counter() - t0) * 1000,
        )
```

**各インターフェースが型付き、各失敗パスに固有処理**。

## 検出器と分類器を配線

```python
from torchvision.models.detection import maskrcnn_resnet50_fpn_v2
from torchvision.models import convnext_tiny

detector  = maskrcnn_resnet50_fpn_v2(weights="DEFAULT")
classifier = convnext_tiny(weights="DEFAULT")
class_names = [f"imagenet_class_{i}" for i in range(1000)]

pipe = VisionPipeline(detector, classifier, class_names)

test_image = (np.random.rand(400, 600, 3) * 255).astype(np.uint8)
result = pipe.run(test_image, image_id="demo")
print(result.model_dump_json(indent=2)[:500])
```

## FastAPI サービス

```python
from fastapi import FastAPI, UploadFile, HTTPException
from io import BytesIO

app = FastAPI()
pipe = None

@app.on_event("startup")
def load():
    global pipe
    detector  = maskrcnn_resnet50_fpn_v2(weights="DEFAULT").eval()
    classifier = convnext_tiny(weights="DEFAULT").eval()
    pipe = VisionPipeline(detector, classifier,
                          class_names=[f"c{i}" for i in range(1000)])

@app.post("/detect")
async def detect_endpoint(file: UploadFile):
    if file.content_type not in {"image/jpeg", "image/png", "image/webp"}:
        raise HTTPException(status_code=400, detail="unsupported image type")
    data = await file.read()
    try:
        img = Image.open(BytesIO(data)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="cannot decode image")
    result = pipe.run(img, image_id=file.filename or "upload")
    return result.model_dump()
```

実行：

```bash
uvicorn main:app --host 0.0.0.0 --port 8000
curl -F 'file=@dog.jpg' http://localhost:8000/detect
```

## ベンチマーク

```python
def benchmark(pipe, num_runs=20, image_size=(400, 600)):
    img = (np.random.rand(*image_size, 3) * 255).astype(np.uint8)
    pipe.run(img)                                                         # warmup
    stages = {"preprocess": [], "detect": [], "classify": [], "total": []}
    for _ in range(num_runs):
        t0 = time.perf_counter()
        tensor = pipe.preprocess(img); t1 = time.perf_counter()
        det = pipe.detect(tensor);     t2 = time.perf_counter()
        # ...crops 構築...
        pipe.classify(crops);          t3 = time.perf_counter()
        stages["preprocess"].append((t1 - t0) * 1000)
        stages["detect"].append((t2 - t1) * 1000)
        stages["classify"].append((t3 - t2) * 1000)
        stages["total"].append((t3 - t0) * 1000)
    for stage, times in stages.items():
        times.sort()
        print(f"{stage:12s}  p50={times[len(times)//2]:7.1f} ms  "
              f"p95={times[int(len(times)*0.95)]:7.1f} ms")
```

CPU の典型出力：preprocess ~3 ms、detect 300〜500 ms、classify 20〜40 ms、total 350〜550 ms。
GPU：detect 20〜40 ms、preprocess + classify の相対比重が増す。

---

# Use It — 本番テンプレート

本番テンプレートは同じ構造に収束、加えて：

- **モデルバージョニング**：応答にモデル名と重みハッシュを常時ログ
- **リクエスト別トレース ID**：各段階タイミングを全リクエストでログ、遅いリクエストを段階別に追える
- **フォールバックパス**：分類器がタイムアウトしたら検出だけ返す、リクエスト全体失敗より良い
- **安全フィルタ**：NSFW / PII フィルタを分類後・応答前に
- **バッチエンドポイント**：`/detect_batch` で複数画像 URL をまとめて処理

**本番サービング**：`torchserve`・`Triton Inference Server`・`BentoML` がバッチング・バージョニング・メトリクス・ヘルスチェックを内蔵。`FastAPI` 直は**プロトタイプと小規模製品で十分**。

---

# AIとのつながり

| 概念 | どこで使われるか |
|---|---|
| パイプライン設計 | あらゆる本番 ML 製品 |
| Pydantic データ契約 | LangChain・LlamaIndex も同パターン、LLM パイプラインで必須 |
| FastAPI サービング | ML API の事実上標準 Python フレームワーク |
| マイクロバッチング | torchserve・Triton の核心機能 |
| トレース ID | OpenTelemetry、本番デバッグの前提 |
| 段階別プロファイリング | 全パフォーマンス最適化の出発点 |
| Fallback パス | サービス信頼性の基盤 |
| バージョニング | ML 製品運用、A/B テスト、ロールバック |

---

# 演習

1. **(易)** 任意のオープンデータセットの 10 画像でパイプラインを実行。**段階別平均時間**と画像あたり検出数の分布を報告。
2. **(中)** `Detection` にマスク出力フィールドを追加し、RLE エンコード。10 物体画像でも**JSON が 1 MB 未満**を維持するか検証。
3. **(難)** 分類器の前にマイクロバッチャーを追加：最大 10 ms クロップを集めて 1 GPU 呼び出しで分類、リクエストごとに結果を返却。5 並列リクエスト/秒でのスループット改善とレイテンシ追加を測定。

---

# 用語集

| 用語 | よく言われる説明 | 本当の意味 |
|---|---|---|
| パイプライン | 「システム」 | 各ペア間に型付きインターフェースを持つ順序付き前処理・推論・後処理連鎖 |
| データ契約 | 「スキーマ」 | 各段階入出力が従う Pydantic/dataclass 定義、境界で統合バグを捕捉 |
| 前処理 | 「モデル前」 | 復号・色変換・リサイズ・正規化。通常最大の CPU 時間吸収源 |
| 後処理 | 「モデル後」 | NMS・マスクリサイズ・閾値・RLE。GPU で安価、CPU で高価 |
| マイクロバッチャー | 「集めて forward」 | 固定時間窓で複数リクエストを集約、1 つのバッチ forward |
| トレース ID | 「リクエスト ID」 | 各段階でログされるリクエスト別識別子、遅いリクエストをエンドツーエンドで追える |
| 失敗コード | 「名前付きエラー」 | 汎用 500 でなく失敗クラス別固有コード、クライアント再試行ロジックを可能に |
| ヘルスチェック | 「Readiness probe」 | サービス応答可否を報告する安価エンドポイント、ロードバランサが依存 |

---

# さらに学ぶ

- [Full Stack Deep Learning — Deploying Models](https://fullstackdeeplearning.com/course/2022/lecture-5-deployment/) — 本番 ML 配備の決定版概説
- [BentoML docs](https://docs.bentoml.com) — バッチング・バージョニング・メトリクス込みサービングフレームワーク
- [torchserve docs](https://pytorch.org/serve/) — PyTorch 公式サービングライブラリ
- [NVIDIA Triton Inference Server](https://developer.nvidia.com/triton-inference-server) — 高スループットサービング、バッチング + マルチモデル対応
