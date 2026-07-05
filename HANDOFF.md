# HANDOFF — ViMo Faithful Reproduction (run graphic-prediction training on A6000)

> Self-contained brief for continuing on the **A6000 server**. Read top-to-bottom; everything you need
> to download, set up, train, and evaluate is here. No prior context assumed.

---

## 0. TL;DR (what you're doing on this server)

Train **InstructPix2Pix (original CompVis-LDM code)** to predict the *next GUI screen as a text-masked
layout image (STR)* from *current STR + a natural-language step instruction*, on AndroidControl data.
This is the graphic-prediction stage of **ViMo** (a GUI world model). The dataset is already built for
you (on HuggingFace). You only need to: set up the exact env, download 2 things, and run one command.

**Why this server:** the original IP2P env is `torch 1.11 / cu11.3 / pytorch-lightning 1.4.2`, which runs
**only on pre-Hopper GPUs (A6000 = Ampere sm_86 ✓)**. It does NOT run on B200/Blackwell (no sm_100
kernels in torch 1.11) — that's why the data was prepped on the B200 cluster but training moves here.

---

## 1. Background / context (what ViMo is)

ViMo predicts the next UI state as **image + text**, but crucially it does **NOT** ask a diffusion model
to draw text. It splits labor:

```
state_t (screenshot)
   │  [OCR + text-mask]                      ← detect text boxes, white them out
   ▼
STR(state_t)  (layout with dynamic text masked, static widgets kept visible)
   │  + step_instruction
   ▼  [InstructPix2Pix diffusion]            ← THIS is what you train here (layout change only)
STR(state_{t+1})   (predicted next layout, still text-masked)
   │  [VLM text-prediction]                  ← optional stage 2: a VLM fills the masked text back
   ▼
next-state image
```

Key ViMo detail — the **static-element step** (`check_fix.py`): a VLM looks at
`[original screenshot, id-masked screenshot]` and says which masked regions are *fixed widgets*
(Keyboard / Numberpad / Clockface / Calendar-cell). Those are **unmasked** (kept visible); only dynamic
text stays masked. This is what makes STR work on mobile (enumerable widgets + large transitions).

**Note (does NOT transfer to desktop / computer-use):** desktop has no such enumerable widget taxonomy,
its text is dense/fine (OCR misses it), and transitions are tiny/precise — so ViMo's recipe is
mobile-specific. This repro is the mobile case only.

---

## 2. Exactness status (what is model-exact vs algorithm-exact)

| Stage | ViMo original | This repro | note |
|---|---|---|---|
| OCR + mask | PaddleOCR | easyocr | same mask format; paddle 3.0 was PIR-broken on B200. **On A6000 you can install PaddleOCR cleanly → make this model-exact too** (see §7) |
| static unmask | Gemini 2.0-flash | Qwen3-VL-8B | same `check_fix` method; free-tier Gemini had 0 quota for 2.0-flash + 50-day throughput |
| **graphic pred** | **CompVis-LDM IP2P** | **same code (here)** | **MODEL-EXACT** ✅ |
| text pred | Gemini/GPT-4o | optional | not required to train/eval the graphic stage |

"exact" here = **algorithm/pipeline exact**; component models may differ slightly. The graphic-prediction
training you run here is the fully model-exact piece.

---

## 3. What was already done on the B200 cluster

- OCR over all **12,564 AndroidControl screenshots** (1,985 episodes) → text boxes + id-masked images.
  Mask format matches ViMo `check_fix.py` exactly (white fill + black border width 10, box ±5px, min 30×30, 1-indexed ids).
- Static-element unmask (Qwen3-VL-8B, ViMo `check_fix` method) → **STR images** (`image_layout`).
  Validated: keyboards/calendars/numberpads correctly detected & unmasked; filter/list pages correctly
  left fully masked.
- STR transitions packed into the **original IP2P `EditDataset` format** and uploaded to HuggingFace.
- Split = ViMo's official AndroidControl epids: **train 1,599 epids** (no leakage) / **test 193 epids** (held-out).

---

## 4. Downloads (exactly 3 things)

### 4a. The code — original InstructPix2Pix (unmodified)
```bash
git clone https://github.com/timothybrooks/instruct-pix2pix
cd instruct-pix2pix
```

### 4b. The faithful STR dataset (HuggingFace) — download tarballs and extract
```bash
mkdir -p data
# train set (~1–2 GB: ~9.6K STR pairs), packed as a tarball (29K small files -> 1 file)
huggingface-cli download insagur/vimo-str-androidcontrol vimo-str.tar.gz --repo-type dataset --local-dir data/
tar xzf data/vimo-str.tar.gz -C data/            # -> data/vimo-str/
# held-out set for eval (from ViMo test epids)
huggingface-cli download insagur/vimo-str-androidcontrol-heldout vimo-str-heldout.tar.gz --repo-type dataset --local-dir data/
tar xzf data/vimo-str-heldout.tar.gz -C data/    # -> data/vimo-str-heldout/
```
Layout (original IP2P `EditDataset`):
```
data/vimo-str/
  seeds.json               # [[ "<ep>_<i>", ["0"] ], ...]
  <ep>_<i>/0_0.jpg         # STR(state_t)      = model input
  <ep>_<i>/0_1.jpg         # STR(state_{t+1})  = target ("edited")
  <ep>_<i>/prompt.json     # {"edit": "<step instruction>"}
```
> ⚠️ The HF dataset URLs above are being uploaded from the B200 side now — I will confirm the exact
> repo IDs once live. If not yet up, ping me; or use §7 to regenerate locally.

### 4c. SD v1.5 base checkpoint (IP2P initializes from it)
```bash
mkdir -p stable_diffusion/models/ldm/stable-diffusion-v1
huggingface-cli download stable-diffusion-v1-5/stable-diffusion-v1-5 v1-5-pruned-emaonly.ckpt \
  --local-dir stable_diffusion/models/ldm/stable-diffusion-v1/
# (runwayml/stable-diffusion-v1-5 was removed from HF; the above mirror works. If you only get a
#  .safetensors, point ckpt_path at it or convert to .ckpt — the loader takes a state_dict.)
```
`configs/train.yaml` expects it at:
`stable_diffusion/models/ldm/stable-diffusion-v1/v1-5-pruned-emaonly.ckpt`

---

## 5. Environment (A6000 only)
```bash
conda env create -f environment.yaml     # from the instruct-pix2pix repo
conda activate ip2p                       # python 3.8.5, torch 1.11.0, torchvision 0.12, pl 1.4.2, cu11.3
```
Sanity: `python -c "import torch; print(torch.cuda.get_device_name(0))"` should print your A6000.

---

## 6. Train (the model-exact step)

Copy the provided config into the repo, then launch:
```bash
cp <this_repo>/configs/train_vimo_str.yaml configs/train_vimo_str.yaml
python main.py --name vimo_str --base configs/train_vimo_str.yaml --train --gpus 0,
```
`configs/train_vimo_str.yaml` = the original IP2P `train.yaml` with only these edits (all justified):
- `data.*.path: data/vimo-str`
- `batch_size: 8`, `accumulate_grad_batches: 16`  → eff-batch 128 (matches IP2P's 32×4), fits A6000 48GB @256res
- `flip_prob: 0.0`  → GUI STR must NOT be horizontally flipped (mirrors layout/text)
- `max_epochs: 200`  → our set is ~9.6K pairs, not IP2P's huge dataset

**Monitor:** samples auto-logged every 2000 steps → `logs/<run>/images/`. Checkpoints →
`logs/<run>/checkpoints/`. Stop when val STR predictions look right (usually a few thousand steps ≪ 200 ep).

**A6000 memory:** if OOM, drop `batch_size` to 4 and raise `accumulate_grad_batches` to 32 (keeps eff-batch 128).

---

## 7. Evaluate

Predict on held-out STR inputs, compare to GT STR (changed-region metrics vs a copy-floor):
```bash
python edit_cli.py \
  --input data/vimo-str-heldout/<name>/0_0.jpg \
  --edit "$(python -c "import json;print(json.load(open('data/vimo-str-heldout/<name>/prompt.json'))['edit'])")" \
  --output pred.jpg \
  --ckpt logs/<run>/checkpoints/trainstep_checkpoints/<last>.ckpt \
  --config configs/train_vimo_str.yaml
```
Metric: **changed-region SSIM/MSE of pred vs GT `0_1.jpg`, compared to copy-floor** (copy = input STR).
"Learned the transition" ⇔ pred beats copy in the changed region. (Whole-image SSIM favors copy — expected.)

---

## 8. (Optional) Regenerate STR from scratch — for fully model-exact OCR/VLM

The `pipeline/` folder has every step. On A6000 you can make OCR model-exact too (PaddleOCR installs
cleanly there, unlike our B200 paddle):
1. `build_ocr_vimo_exact.py` — OCR each screenshot → boxes + id-masked images.
   (in `tool_utils.py`, swap the easyocr backend for PaddleOCR to be model-exact.)
2. `build_static_str_qwen.py` (Qwen3-VL) **or** `gemini_check_fix.py` (Gemini 2.0-flash, needs a
   billing-enabled key) — ViMo `check_fix` static-element step → `image_layout` (the STR).
3. `build_editdataset_ip2p.py` — STR transitions → the `seeds.json` EditDataset in §4b.

Requires the AndroidControl images laid out as `android_control/images/<ep>/<img>.png` + ViMo's
`control_dic.json` / `control_train.json` / `control_test.json` (in ViMo repo `data/`).
- AndroidControl: https://github.com/google-research/google-research/tree/master/android_control
- ViMo repo (epids/annotations + original scripts): https://github.com/ai-agents-2030/ViMo

---

## 9. File manifest (this handoff repo)

```
HANDOFF.md                        # this file
README.md                         # shorter quick-start
configs/train_vimo_str.yaml       # IP2P train.yaml with our 4 edits
pipeline/
  tool_utils.py                   # OCR + ViMo mask helpers (easyocr; swap to PaddleOCR for model-exact)
  build_ocr_vimo_exact.py         # step 1: OCR + id-masked images
  build_static_str_qwen.py        # step 2a: Qwen3-VL check_fix (static unmask)
  gemini_check_fix.py             # step 2b: Gemini 2.0-flash check_fix (needs paid key)
  build_editdataset_ip2p.py       # step 3: STR -> IP2P EditDataset (seeds.json)
```

## 10. Gotchas
- **A6000/pre-Hopper only** for the exact env. H100/B200 will fail with "no kernel image".
- **flip_prob must be 0** for GUI STR.
- STR images are mobile aspect (tall); `EditDataset` squishes to 256² at load — expected (IP2P behavior).
- Train/test epid split is ViMo's official one; do not remix (leakage).
- SD v1.5: use the `stable-diffusion-v1-5/stable-diffusion-v1-5` mirror (runwayml repo was removed).
