# ViMo Faithful Reproduction — GUI Graphic-Prediction World Model (AndroidControl)

Faithful reproduction of **ViMo** (GUI world model: predict next screen as text-masked layout "STR",
then fill text). This package hands off the **graphic-prediction training** (InstructPix2Pix on STR
transitions) to run **model-exact on an A6000** (Ampere sm_86 — the original `torch 1.11 / cu11.3 /
pytorch-lightning 1.4.2` env only runs on pre-Hopper GPUs; it does **not** run on B200/Blackwell).

## What is model-exact vs algorithm-exact here

| Stage | ViMo original | This repro | exactness |
|---|---|---|---|
| OCR + text-mask | PaddleOCR | easyocr (paddle 3.0 PIR bug on our cluster) | algorithm-exact (same mask format) |
| static-element unmask | Gemini 2.0-flash | Qwen3-VL-8B (free-tier Gemini quota/scale) | algorithm-exact (same check_fix method) |
| **graphic prediction** | **CompVis-LDM InstructPix2Pix** | **same code, on A6000** | **model-EXACT** ✅ |
| text prediction | Gemini/GPT-4o | (optional, VLM) | algorithm-exact |

STR mask format matches ViMo `check_fix.py` exactly: white fill + black border (width 10), box ±5px,
min 30×30, 1-indexed ids. Static widgets (keyboard/numberpad/clockface/calendar-cell) are unmasked;
dynamic text stays masked.

## Data

The faithful STR **EditDataset** is on HuggingFace (original IP2P `seeds.json` layout):

```
data/vimo-str/
  seeds.json                 # [[name, ["0"]], ...]   name = "<episode>_<transition>"
  <name>/0_0.jpg             # STR(state_t)      input
  <name>/0_1.jpg             # STR(state_{t+1})  edited
  <name>/prompt.json         # {"edit": "<step instruction>"}
```

Built from AndroidControl (ViMo's official train epids, no test leakage). A held-out set (`vimo-str-heldout`,
from ViMo test epids) is provided for evaluation.

---

## Run on A6000 (model-exact IP2P training)

### 1. Clone InstructPix2Pix (the original, unmodified)
```bash
git clone https://github.com/timothybrooks/instruct-pix2pix
cd instruct-pix2pix
```

### 2. Exact env (only works on pre-Hopper GPU, e.g. A6000)
```bash
conda env create -f environment.yaml     # creates 'ip2p': python 3.8.5, torch 1.11.0, pl 1.4.2, cu11.3
conda activate ip2p
```

### 3. SD v1.5 base checkpoint (IP2P inits from it)
```bash
mkdir -p stable_diffusion/models/ldm/stable-diffusion-v1
# train.yaml expects: stable_diffusion/models/ldm/stable-diffusion-v1/v1-5-pruned-emaonly.ckpt
huggingface-cli download runwayml/stable-diffusion-v1-5 v1-5-pruned-emaonly.ckpt \
  --local-dir stable_diffusion/models/ldm/stable-diffusion-v1/
```
(If only the `.safetensors` is available, convert it to `.ckpt`, or set `ckpt_path` in the config to the
safetensors path — the loader accepts a state_dict.)

### 4. Download our faithful STR dataset
```bash
huggingface-cli download insagur/vimo-str-androidcontrol --repo-type dataset --local-dir data/vimo-str
```

### 5. Config
Copy `configs/train_vimo_str.yaml` (from this repo) into `instruct-pix2pix/configs/`. It is the original
IP2P `train.yaml` with only these changes:
- `data.*.path: data/vimo-str`
- `batch_size: 8`, `accumulate_grad_batches: 16` (eff-batch 128, fits A6000 48GB @256res)
- `flip_prob: 0.0` (GUI STR must not be horizontally flipped)
- `max_epochs: 200` (our set is ~9.6K pairs, not IP2P's huge dataset)

### 6. Train
```bash
python main.py --name vimo_str --base configs/train_vimo_str.yaml --train --gpus 0,
```
Checkpoints land in `logs/<...>vimo_str/checkpoints/`. Image-logger writes sample STR predictions every
2000 steps to `logs/<...>/images/` — watch these; stop when val STR predictions look right (usually a few
thousand steps, well before 200 epochs).

### 7. Inference / eval
Use IP2P's `edit_cli.py` with your trained ckpt on the held-out STR inputs:
```bash
python edit_cli.py --input <STR_state_t.jpg> --output pred.jpg --edit "<step instruction>" \
  --ckpt logs/<...>/checkpoints/<last>.ckpt --config configs/train_vimo_str.yaml
```
Score `pred` vs GT STR(state_{t+1}) with changed-region SSIM/MSE vs a copy-floor (mask-region only).

---

## Regenerating the STR data from scratch (optional, for full model-exact OCR/VLM)

`pipeline/` contains the STR-construction scripts. To regenerate on your machine:
1. `build_ocr_vimo_exact.py` — OCR every screenshot → `paddleocr_json` + id-masked images.
   (swap easyocr→PaddleOCR in `tool_utils.py` for model-exact OCR; on A6000 paddle installs cleanly.)
2. `build_static_str_qwen.py` (Qwen3-VL) **or** `gemini_check_fix.py` (Gemini 2.0-flash, needs a
   billing-enabled key) — the check_fix static-element step → `image_layout` (the STR).
3. `build_editdataset_ip2p.py` — STR transitions → the `seeds.json` EditDataset above.

Paths inside the scripts point at an `android_control/` layout (`images/<ep>/<img>.png` + ViMo's
`control_dic.json` / `control_train.json` / `control_test.json`). AndroidControl images:
https://github.com/google-research/google-research/tree/master/android_control
