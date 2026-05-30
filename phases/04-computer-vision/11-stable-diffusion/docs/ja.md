---
title: "Stable Diffusion — アーキテクチャと Fine-Tuning"
subtitle: "Stable Diffusion は、事前学習 VAE の潜在空間で動く DDPM。テキストを cross-attention で条件付け、高速決定的 ODE ソルバでサンプリング、classifier-free guidance で操舵する"
author: "AI Engineering from Scratch — Phase 4 / Lesson 11"
lang: ja
---

# はじめに — なぜピクセルではなく潜在空間か

512×512 RGB 画像で DDPM を直接訓練するのは高価。各訓練ステップで $3 \times 512 \times 512 = 786{,}432$ 入力値を見る U-Net を backprop、サンプリングには同じ U-Net を 50+ 回 forward。**Stable Diffusion 1.5（2022 年公開）の品質を、ピクセル空間拡散でやると訓練に約 256 GPU 月、コンシューマ GPU で 1 枚 10〜30 秒**。

これを実用化したトリックが **Latent Diffusion**（Rombach ら、CVPR 2022）。

- VAE を訓練して 3×512×512 画像 ↔ **4×64×64 潜在テンソル**に圧縮
- その潜在空間で拡散を行う
- 計算量が **$(3 \cdot 512^2)/(4 \cdot 64^2) = 48$ 倍削減**
- サンプリングは数十秒 → **同 GPU で 2 秒以下**

SDXL・SD3・FLUX・HunyuanDiT・Wan-Video——**現代の画像生成モデルはすべて Latent Diffusion**。autoencoder・denoiser（U-Net または DiT）・テキスト条件付けが変奏されているだけ。Stable Diffusion を学べばテンプレートが全部分かります。

ゴールは次の4つです。

- Stable Diffusion パイプラインの 5 部品：**VAE・テキストエンコーダ・U-Net・スケジューラ・safety checker**
- なぜ 4×64×64 潜在で訓練すると 48 倍計算が減り品質を失わないか
- `diffusers` で text-to-image・img2img・inpainting・ControlNet を実行
- **LoRA** で Stable Diffusion を小規模カスタムデータセットに fine-tune

---

# 1. なぜ 48 倍速いか — 潜在空間の威力

```{=latex}
\begin{center}
\begin{tikzpicture}[scale=0.65, font=\scriptsize,
  img/.style={draw, rounded corners=2pt, minimum height=10mm, align=center, font=\scriptsize},
  op/.style={draw, rounded corners=1pt, minimum height=8mm, minimum width=14mm, font=\scriptsize, align=center}
]
  % ===== 上段：ピクセル空間 DDPM =====
  \node[font=\bfseries, red!70!black] at (-5, 4) {ピクセル空間 DDPM};
  \node[font=\tiny, gray] at (-5, 3.5) {（Lesson 10 のままを拡大）};

  \node[img, fill=red!20, minimum width=24mm] (px1) at (-1, 3.7) {$3 \times 512 \times 512$\\\tiny 786,432 値};
  \node[op, fill=yellow!20] (uneta) at (4, 3.7) {U-Net\\（巨大）};
  \node[img, fill=red!20, minimum width=24mm] (px2) at (9, 3.7) {$3 \times 512 \times 512$\\\tiny 786,432 値};

  \draw[->, thick] (px1) -- node[above, font=\tiny]{T=1000 ステップ} (uneta);
  \draw[->, thick] (uneta) -- (px2);

  \node[font=\tiny, red!70!black, align=center] at (4, 2.6)
    {訓練コスト $\propto$ 786K $\times$ U-Net サイズ\\\textbf{$\sim$ 256 GPU 月}};

  % ===== 中央：VAE =====
  \draw[gray!50, dashed] (-7, 1.5) -- (12, 1.5);

  % ===== 下段：潜在空間 DDPM（Stable Diffusion）=====
  \node[font=\bfseries, blue!70!black] at (-5, 0.5) {潜在空間 DDPM};
  \node[font=\tiny, gray] at (-5, 0) {（Stable Diffusion）};

  \node[img, fill=green!20, minimum width=18mm] (img0) at (-2.5, -0.5) {$3 \times 512 \times 512$\\\tiny 元画像};
  \node[op, fill=purple!15] (vae_e) at (0.5, -0.5) {VAE\\Encoder};
  \node[img, fill=blue!20, minimum width=18mm] (lat1) at (3.5, -0.5) {$4 \times 64 \times 64$\\\tiny 16,384 値};
  \node[op, fill=yellow!20] (unetb) at (6.5, -0.5) {U-Net\\（同じ）};
  \node[img, fill=blue!20, minimum width=18mm] (lat2) at (9.5, -0.5) {$4 \times 64 \times 64$\\\tiny 16,384 値};

  \draw[->, thick, green!50!black] (img0) -- (vae_e);
  \draw[->, thick] (vae_e) -- node[above, font=\tiny]{圧縮 48×} (lat1);
  \draw[->, thick] (lat1) -- node[above, font=\tiny]{T=1000} (unetb);
  \draw[->, thick] (unetb) -- (lat2);

  % VAE Decoder への矢印（折り返し）
  \node[op, fill=purple!15] (vae_d) at (9.5, -2.0) {VAE\\Decoder};
  \node[img, fill=green!20, minimum width=18mm] (out) at (5.5, -2.0) {$3 \times 512 \times 512$\\\tiny 生成画像};
  \draw[->, thick] (lat2) -- (vae_d);
  \draw[->, thick, green!50!black] (vae_d) -- (out);

  \node[font=\tiny, blue!70!black, align=center] at (3.5, -3.2)
    {訓練コスト $\propto$ 16K $\times$ U-Net サイズ\\\textbf{$\sim$ 5 GPU 月} = 48× 削減};

  % 比較
  \node[font=\tiny, gray, align=center] at (3.5, -4.5)
    {鍵：VAE が「意味のある潜在空間」を提供。U-Net は\textbf{画像内容}でなく\\
     潜在空間のノイズだけを学べばよい。デコードは別ネットの仕事};
\end{tikzpicture}
\end{center}
```

**読み方**：

- **上段（赤、ピクセル空間）**：3×512×512 = 786,432 値を直接拡散。U-Net がピクセル全体を見て denoise。**訓練 ~256 GPU 月**
- **下段（青、潜在空間 = Stable Diffusion）**：VAE Encoder で 4×64×64 = 16,384 値（48 倍小）に圧縮 → そこで拡散 → VAE Decoder で画像復元。**訓練 ~5 GPU 月**

**鍵**：VAE が**意味のある潜在空間**を提供するので、U-Net はピクセル詳細を学ばず**潜在空間のノイズだけ**を学べばよい。デコードは別ネットの仕事。

---

# 2. パイプラインの 5 部品

| 部品 | 役割 |
|---|---|
| **VAE** | 凍結 autoencoder。Encoder：画像 → 潜在（img2img・訓練に使用）。Decoder：潜在 → 画像 |
| **テキストエンコーダ** | CLIP テキストエンコーダ（SD 1.x/2.x）、CLIP-L + CLIP-G（SDXL）、T5-XXL（SD3/FLUX）。トークン埋め込みの系列を生成 |
| **U-Net** | デノイザ。各解像度レベルに **cross-attention** 層があり、潜在からテキスト埋め込みへ attend |
| **スケジューラ** | サンプリングアルゴリズム（DDIM・Euler・DPM-Solver++）。$\sigma$ を選び、予測ノイズを潜在に戻し込む |
| **Safety checker** | オプション。出力画像の NSFW / 違法コンテンツフィルタ |

## SDXL 以降のパラメータ規模

| モデル | パラメータ数 |
|---|---|
| SD 1.5 | ~860M |
| SDXL | ~2.6B |
| FLUX | ~12B |

増加分はほぼ attention 層。

---

# 3. Classifier-Free Guidance（CFG）

**プレーンなテキスト条件付け**は $\hat{\varepsilon}_\theta(x_t, t, c)$ を学習。CFG では同じネットを**訓練中 10% は $c$ を空埋め込みに置き換え**、条件付き・非条件付き両方のノイズを 1 つのモデルで予測できるようにします。

推論時：

$$
\hat{\varepsilon} = \hat{\varepsilon}_{\text{uncond}} + w \cdot (\hat{\varepsilon}_{\text{cond}} - \hat{\varepsilon}_{\text{uncond}})
$$

$w$ が **guidance scale**：

- `w = 0`：非条件付き
- `w = 1`：プレーン条件付き
- `w > 1`：プロンプトに「より強く」条件付け（多様性とのトレードオフ）
- **SD デフォルト：$w = 7.5$**

**CFG なしではプロンプトの効果が弱く、CFG ありで初めて支配的**になります——text-to-image が本番品質で動く核心理由。

---

# 4. 潜在空間の幾何学

VAE の 4 チャンネル潜在は単に圧縮画像ではなく、**算術がほぼ意味編集に対応する多様体**。プロンプトエンジニアリングと補間の両方がここに住む。U-Net は全モデリング予算をこの空間に費やすよう訓練されています。

ランダムな 4×64×64 を VAE Decoder に通しても**ランダム画像ではなくゴミ**——有効な画像にデコードされるのは**潜在空間の特定の部分多様体だけ**だから。

## 2 つの帰結

1. **img2img** = 画像を潜在にエンコード → 部分ノイズ追加 → デノイザ実行 → デコード。エンコーディングはほぼ可逆なので**構造が残り、内容がプロンプトに沿って変わる**
2. **Inpainting** = img2img と同じだが**デノイザはマスクされた領域のみ更新**、非マスクは固定

---

# 5. LoRA — 低ランク Fine-Tuning

Stable Diffusion の全 fine-tuning は 20+ GB VRAM・8.6 億パラメータ更新が必要。**LoRA (Low-Rank Adaptation)** はベースモデルを凍結し、attention 層に小さなランク分解行列を注入：

$$
W_q^{\text{new}} = W_q + \alpha \cdot A B, \quad A: (d_{\text{in}}, r), \quad B: (r, d_{\text{out}})
$$

$r$ は通常 4〜32。**LoRA アダプタは 10〜50 MB、消費者 GPU 1 枚で 10〜60 分で訓練、推論時に動的にロード**。CivitAI・Hugging Face にはコミュニティ製の LoRA が数百万個ホストされています。

---

# 6. スケジューラの選び方

| スケジューラ | 特性 |
|---|---|
| **DDIM** | 決定的、~50 ステップ、シンプル |
| **Euler ancestral** | 確率的、30〜50 ステップ、やや創造的 |
| **DPM-Solver++ 2M Karras** | 決定的、20〜30 ステップ、**本番デフォルト** |
| **LCM / TCD / Turbo** | 蒸留版、1〜4 ステップで品質と引き換え |

`diffusers` でスケジューラ切替は 1 行。再訓練なしでサンプル品質を変えられる。

---

# Build It — `diffusers` で全機能

## Text-to-Image

```python
import torch
from diffusers import StableDiffusionPipeline

pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    torch_dtype=torch.float16,
).to("cuda")

image = pipe(
    prompt="a dog riding a skateboard in tokyo, studio ghibli style",
    guidance_scale=7.5,
    num_inference_steps=25,
    generator=torch.Generator("cuda").manual_seed(42),
).images[0]
image.save("dog.png")
```

`float16` で VRAM が半減（視覚品質ほぼ無変化）。`num_inference_steps=25 + DPM-Solver++` = `50 + DDIM` 相当の品質。

## スケジューラを差し替え

```python
from diffusers import DPMSolverMultistepScheduler, EulerAncestralDiscreteScheduler

pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
```

スケジューラ状態は U-Net 重みと分離されている——**DDPM で訓練し任意のスケジューラでサンプル**できる。

## Image-to-Image

```python
from diffusers import StableDiffusionImg2ImgPipeline
from PIL import Image

img2img = StableDiffusionImg2ImgPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5", torch_dtype=torch.float16,
).to("cuda")

init = Image.open("dog.png").convert("RGB").resize((512, 512))
out = img2img(
    prompt="a dog riding a skateboard, oil painting",
    image=init,
    strength=0.6,                          # 0.0 = 無変化、1.0 = 完全再生成
    guidance_scale=7.5,
).images[0]
```

`strength` は事前にどれだけノイズを加えるか。スタイル転送の標準は **0.5〜0.7**。

## Inpainting

```python
from diffusers import StableDiffusionInpaintPipeline

inpaint = StableDiffusionInpaintPipeline.from_pretrained(
    "runwayml/stable-diffusion-inpainting", torch_dtype=torch.float16,
).to("cuda")

image = Image.open("dog.png").convert("RGB").resize((512, 512))
mask  = Image.open("dog_mask.png").convert("L").resize((512, 512))

out = inpaint(prompt="a cat", image=image, mask_image=mask, guidance_scale=7.5).images[0]
```

**マスクの白ピクセルが再生成領域、黒ピクセルは保持**。

## LoRA をロード

```python
pipe.load_lora_weights("sayakpaul/sd-lora-ghibli")
pipe.fuse_lora(lora_scale=0.8)             # 強度 0.0〜1.0

image = pipe(prompt="a village square in ghibli style").images[0]
```

`fuse_lora` は速度のため重みに焼き込み。別アダプタに切替前に `pipe.unfuse_lora()` を呼ぶ。

## LoRA 訓練（スケッチ）

```python
# 疑似コード
for step, batch in enumerate(dataloader):
    images, prompts = batch
    latents = vae.encode(images).latent_dist.sample() * 0.18215           # VAE scale factor

    t = torch.randint(0, num_train_timesteps, (batch_size,))
    noise = torch.randn_like(latents)
    noisy = scheduler.add_noise(latents, noise, t)
    text_emb = text_encoder(tokenizer(prompts))

    pred = unet(noisy, t, text_emb)                                       # LoRA ここに注入
    loss = F.mse_loss(pred, noise)                                        # ← MSE のみ
    loss.backward()
    optimizer.step()
```

**LoRA 行列のみ勾配を受ける**。base U-Net・VAE・テキストエンコーダは凍結。バッチサイズ 1 + gradient checkpointing で 8 GB VRAM に収まる。

---

# Use It — 実運用の判断

| 判断項目 | 選択肢 |
|---|---|
| モデル family | SD 1.5（コミュニティ fine-tune 豊富）、SDXL（高品質）、SD3/FLUX（SOTA・厳格ライセンス） |
| スケジューラ | DPM-Solver++ 2M Karras（20〜30 ステップ）、LCM-LoRA（< 1s 遅延） |
| 精度 | `float16`（4080/4090）、`bfloat16`（A100+）、`int8`（VRAM 制約時、bitsandbytes/compel） |
| 条件付け | プレーンテキスト基本、強い制御に **ControlNet**（canny・depth・pose）|

バッチ生成：`AUTO1111` / `ComfyUI`。本番 API：`diffusers + accelerate` または `optimum-nvidia + TensorRT` コンパイル。

---

# AIとのつながり

| 概念 | どこで使われるか |
|---|---|
| Latent Diffusion | SD・SDXL・SD3・FLUX・Hunyuan・Wan-Video——全現代画像生成 |
| Classifier-Free Guidance | 全条件付き拡散モデル |
| Cross-Attention | テキスト・depth・canny・どんな条件でも注入 |
| LoRA | LLM・拡散・音声——全ての fine-tuning の主流 |
| ControlNet | プロ向け画像生成、商用パイプライン |
| DPM-Solver++ | 本番拡散サンプリングの標準 |
| VAE 潜在空間 | 画像編集・補間・スタイル転送の住処 |

---

# 演習

1. **(易)** 同じプロンプトを `guidance_scale ∈ [1, 3, 5, 7.5, 10, 15]` で生成。画像がどう変わるか記述。アーティファクトが現れる guidance 値は？
2. **(中)** 実写真を `StableDiffusionImg2ImgPipeline` に通し、`strength ∈ [0.2, 0.4, 0.6, 0.8, 1.0]` で実行。構図を保ちつつスタイルを変える strength はどれ？ 1.0 で入力が完全無視される理由は？
3. **(難)** ある被写体（ペット・ロゴ・キャラクター）の画像 10〜20 枚で LoRA を訓練、新しいシーンでその被写体を生成。**入力画像への過学習なし**で同一性を保つ最良の LoRA rank と訓練ステップ数を報告。

---

# 用語集

| 用語 | よく言われる説明 | 本当の意味 |
|---|---|---|
| Latent Diffusion | 「潜在で拡散」 | VAE 潜在空間（4×64×64）で DDPM 全体を実行、ピクセル空間（3×512×512）の 48 倍速 |
| VAE scale factor | 「0.18215」 | VAE 生潜在を単位分散に再スケールする定数、全 SD パイプラインでハードコード |
| Classifier-Free Guidance | 「CFG」 | 条件付き・非条件付きノイズ予測の混合、推論時の最も影響あるツマミ |
| スケジューラ | 「サンプラ」 | ノイズ + モデル予測 → デノイズ済み潜在軌道へのアルゴリズム |
| LoRA | 「低ランクアダプタ」 | attention 層を fine-tune する小さなランク分解行列、base 重みは凍結 |
| Cross-Attention | 「テキスト-画像 attention」 | 潜在トークンからテキストトークンへの attention、各 U-Net レベルでプロンプト注入 |
| ControlNet | 「構造条件付け」 | 追加入力（canny・depth・pose・segmentation）で SD を操舵する独立学習アダプタ |
| DPM-Solver++ | 「デフォルトスケジューラ」 | 2 階決定的 ODE ソルバ、20〜30 ステップで最高品質（2026 年） |

---

# さらに学ぶ

- Rombach et al. (2022): [High-Resolution Image Synthesis with Latent Diffusion](https://arxiv.org/abs/2112.10752) — Stable Diffusion 原論文、全 ablation 込み
- Ho & Salimans (2022): [Classifier-Free Diffusion Guidance](https://arxiv.org/abs/2207.12598) — CFG 原論文
- Hu et al. (2021): [LoRA: Low-Rank Adaptation](https://arxiv.org/abs/2106.09685) — LoRA は元々 NLP、ほぼ変更なしで SD に転移
- [diffusers 公式ドキュメント](https://huggingface.co/docs/diffusers) — 全 SD/SDXL/SD3/FLUX パイプラインの参考
