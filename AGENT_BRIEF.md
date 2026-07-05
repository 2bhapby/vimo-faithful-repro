# AGENT BRIEF — run this on the A6000 server

You are a coding agent taking over on an **A6000 GPU server**. This brief is self-contained: it has the
full research context, every decision already made (do not re-litigate them), the exact task, exact
commands, and success criteria. Read it all before acting.

---

## 1. MISSION (one paragraph)

Train the **graphic-prediction stage of ViMo** (a GUI world model) **model-exactly** using the original
InstructPix2Pix (CompVis-LDM) code. Input = a text-masked layout image "STR" of the current mobile screen
+ a step instruction; output = predicted STR of the next screen. The dataset is already built (on
HuggingFace). Your job: set up the exact legacy env (only runs on this pre-Hopper A6000), train, and
evaluate. Everything upstream (OCR, static-element masking, dataset construction) was done on a separate
B200 cluster and handed to you.

## 2. WHY THIS EXISTS (research context — so you understand the point)

- Goal of the broader project: a **world model for GUI agents** (predict next screen given current screen
  + action), to improve/verify agent policies.
- We tried **pixel-generation world models** (BAGEL, cosmos/Wan video, Qwen-Image-Edit) on **desktop**
  (Ubuntu/AgentNet). They all **fail**: they blur or "white-out" the small, high-fidelity **symbolic**
  changes (terminal text, precise coordinates). Convergent finding: **diffusion can't render GUI symbolic
  content**.
- **ViMo** (arXiv; repo `ai-agents-2030/ViMo`) is a mobile GUI world model that **works** because it does
  NOT ask diffusion to draw text. It splits labor:
  ```
  screenshot -> [OCR + mask text] -> STR (layout, dynamic text masked, static widgets visible)
  STR(s_t) + step_instruction -> [InstructPix2Pix diffusion] -> STR(s_{t+1})   <-- YOU TRAIN THIS
  STR(s_{t+1}) -> [VLM fills text back] -> next-state image                     <-- optional stage 2
  ```
- The load-bearing trick is the **static-element step** (`check_fix.py`): a VLM sees
  `[original, id-masked screenshot]` and names which masked regions are fixed widgets
  (Keyboard/Numberpad/Clockface/Calendar-cell); those get **unmasked**, dynamic text stays masked.
- Our earlier mobile attempt FAILED because it masked **all** text (skipped the static-element step) →
  garbage predictions. We also once measured "changed-region MSE beats copy-floor" and wrongly called it
  success — it was an **artifact** (large mobile changes make even noise look good). Don't repeat either
  mistake. The current dataset includes the proper static-element step.
- This ViMo recipe is **mobile-specific** and does NOT transfer to desktop (no enumerable widget taxonomy,
  dense fine text, tiny transitions). That's a separate research thread; not your concern here.

## 3. DECISIONS ALREADY MADE — DO NOT CHANGE

1. **"exact" means algorithm/pipeline-exact; component models may differ slightly.** The user confirmed
   this. So upstream used easyocr (not PaddleOCR) and Qwen3-VL-8B (not Gemini-2.0-flash) — both are
   algorithm-exact substitutes forced by cluster/quota limits. **Accept the dataset as-is.**
2. **The graphic-prediction stage you train MUST be model-exact**: original `timothybrooks/instruct-pix2pix`
   CompVis-LDM code (`ldm.models.diffusion.ddpm_edit.LatentDiffusion`). **Do NOT substitute HF diffusers**
   — the whole reason you're on A6000 is to run the exact legacy code (torch 1.11 / cu11.3 / pl 1.4.2),
   which only runs on pre-Hopper GPUs.
3. **STR = single-frame static-element unmask** (uses only s_t). NOT frame-diff (comparing s_t vs s_{t+1}) —
   that earlier idea was invalid (circular, needs the future frame at inference). Already handled upstream.
4. **Train/test split is ViMo's official AndroidControl epids** (train 1,599 / test 193). Do NOT remix or
   re-split (leakage).

## 4. ARTIFACTS HANDED TO YOU

- **This repo** (GitHub `2bhapby/vimo-faithful-repro`): `HANDOFF.md`, `README.md`,
  `configs/train_vimo_str.yaml` (the config to use), `pipeline/` (STR regeneration scripts + ViMo epid
  split json under `pipeline/vimo_data/`).
- **HF dataset** `insagur/vimo-str-androidcontrol` (train) + `insagur/vimo-str-androidcontrol-heldout`
  (eval). Uploaded as tarballs (`vimo-str.tar.gz`, `vimo-str-heldout.tar.gz`). Format = original IP2P
  `EditDataset`:
  ```
  <name>/0_0.jpg (STR s_t)  <name>/0_1.jpg (STR s_{t+1})  <name>/prompt.json {"edit": "<step instr>"}
  seeds.json = [[ "<ep>_<i>", ["0"] ], ...]
  ```
  > If the tarballs aren't present yet, the B200 upload is still running (~a few hours). Either wait, or
  > regenerate locally per §8 of HANDOFF.md (you have the pipeline + AndroidControl is public).

## 5. YOUR TASK — EXACT STEPS

```bash
# a) code
git clone https://github.com/timothybrooks/instruct-pix2pix && cd instruct-pix2pix

# b) exact env (A6000/pre-Hopper ONLY; fails on H100/B200)
conda env create -f environment.yaml && conda activate ip2p   # py3.8.5, torch1.11, pl1.4.2, cu11.3

# c) SD v1.5 base ckpt (IP2P inits from it)
mkdir -p stable_diffusion/models/ldm/stable-diffusion-v1
huggingface-cli download stable-diffusion-v1-5/stable-diffusion-v1-5 v1-5-pruned-emaonly.ckpt \
  --local-dir stable_diffusion/models/ldm/stable-diffusion-v1/

# d) dataset
mkdir -p data
huggingface-cli download insagur/vimo-str-androidcontrol vimo-str.tar.gz --repo-type dataset --local-dir data/
tar xzf data/vimo-str.tar.gz -C data/          # -> data/vimo-str/
huggingface-cli download insagur/vimo-str-androidcontrol-heldout vimo-str-heldout.tar.gz --repo-type dataset --local-dir data/
tar xzf data/vimo-str-heldout.tar.gz -C data/  # -> data/vimo-str-heldout/

# e) config (from THIS repo) — already has the only 4 edits needed
cp <this_repo>/configs/train_vimo_str.yaml configs/train_vimo_str.yaml

# f) train
python main.py --name vimo_str --base configs/train_vimo_str.yaml --train --gpus 0,
```
Config edits (already applied in `train_vimo_str.yaml`; keep them): `path: data/vimo-str`;
`batch_size: 8` + `accumulate_grad_batches: 16` (eff-batch 128); **`flip_prob: 0.0`** (GUI must not be
h-flipped); `max_epochs: 200`. If OOM: `batch_size 4` + `accumulate_grad_batches 32`.

Watch `logs/<run>/images/` (samples every 2000 steps) and `logs/<run>/checkpoints/`. Stop when val STR
predictions visibly match targets (usually a few thousand steps, well before 200 epochs).

## 6. EVALUATE / SUCCESS CRITERIA

Predict on held-out (`data/vimo-str-heldout`) with `edit_cli.py` (input `0_0.jpg`, edit = prompt.json
`edit`, compare to `0_1.jpg`). Metric = **changed-region SSIM/MSE of pred vs GT, vs a copy-floor**
(copy = the input STR). Success = pred beats copy **in the changed region** AND predictions look visually
correct (do a visual check — do not trust the metric alone; that was a past mistake). Whole-image SSIM
favoring copy is expected, not failure.

## 7. GOTCHAS
- A6000/pre-Hopper only for the legacy env. `torch.cuda.get_device_name(0)` must show the A6000.
- `flip_prob` must be 0. Never remix the epid split. Never swap in HF diffusers.
- SD v1.5: use `stable-diffusion-v1-5/stable-diffusion-v1-5` (runwayml repo was removed). If you only get
  `.safetensors`, point `ckpt_path` at it or convert — the loader takes a state_dict.
- STR images are tall (mobile); `EditDataset` squishes to 256² at load — expected IP2P behavior.
- Full model-exact bonus: on A6000 you CAN install PaddleOCR cleanly and regenerate STR with PaddleOCR
  (upstream used easyocr due to a paddle-on-B200 bug). Optional; see HANDOFF.md §8.

## 8. REPORT BACK
When done, report: (1) steps trained + final val loss, (2) held-out changed-region SSIM/MSE vs copy-floor,
(3) 6–10 sample triptychs [STR s_t | pred STR | GT STR], (4) any deviations you had to make.
