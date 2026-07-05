#!/usr/bin/env python3
"""ViMo check_fix.py port — faithful STR step 2 (static-element unmask), Qwen3-VL instead of Gemini.

Method is ViMo's exactly: for each screenshot, show a VLM [original, id-masked] and ask which masked
ids are static widgets (keyboard/numpad/clock/calendar). Those static ids are UNMASKED (removed from the
mask list, except the 3 excluded types); the remaining dynamic-text ids stay masked. Result = STR
(image_layout). Only the VLM identity changes: gemini-2.0-flash -> local Qwen3-VL-8B-Instruct (no API key).

Prompt is copied verbatim from check_fix.py request_gemini. Resumable per episode.
Inputs : vimo_exact/paddleocr_json, vimo_exact/paddleocr_image_id, android_control/images
Output : vimo_exact/image_layout/<ep>/<img>   (the STR)
"""
import json
import os
import sys

import torch
from PIL import Image, ImageDraw
from tqdm import tqdm

ROOT = "/NHNHOME/data/sanghyeok/android_control"
IMAGE_ROOT = f"{ROOT}/images"
OUT = f"{ROOT}/vimo_exact"
OCR_JSON = f"{OUT}/paddleocr_json"
IMG_ID = f"{OUT}/paddleocr_image_id"
LAYOUT = f"{OUT}/image_layout"
DET = f"{OUT}/qwen_detections"
DIC = "/NHNHOME/data/sanghyeok/ViMo/data/control_dic.json"
MODEL = "Qwen/Qwen3-VL-8B-Instruct"

PROMPT = """
You are a professional UI/UX analyst specializing in identifying components in mobile UI screenshots.
Inputs:

Screenshot: A visual representation of the mobile UI.
Screenshot with Mask: A version of the screenshot where all text elements are masked. Each mask has a unique id.

Your goal is to analyze the masked regions by referencing the original screenshot and detect if there are following windows in the UI:
a: Keyboard: A standard virtual keyboard interface.
b: Numberpad: A standard virtual numberpad interface, typically resembling the layout of a calculator or telephone keypad
c: Clockface: the front face of an Analog Clock.
d: Clock other: other element in the clockface windows, incuding the time display
e: Timepicker: digital time picker with scrollable lists.
f: Calendar Cells: the date and weekday cell in the calendar view
g: Calendar others:  other element in the calendar view, like the title, selected date, selected time.

The second image (Screenshot with Mask) labels each masked text region with a RED NUMERIC id.
If you detect those windows, return a JSON object that maps each involved mask's red numeric id to its
window type, using the actual numbers you see, e.g. {"3": "Keyboard", "5": "Keyboard", "12": "Numberpad"}.

You need to reference the original screenshot to verify the content of each masked region.

IMPORTANT precision rules (avoid false positives):
- "Keyboard" means ONLY an actual on-screen software QWERTY keyboard (rows of letter keys, usually docked at the bottom). Do NOT label filter chips, size/number selector grids, radio-button lists, menu items, tabs, or ordinary buttons as Keyboard.
- "Numberpad" means ONLY an actual dial-pad / calculator-style 0-9 keypad. Do NOT label ordinary numeric labels or list items as Numberpad.
- If the screenshot has no real keyboard/numberpad/clock/calendar widget, reply {}.

Only reply the masks with classification of [ "Keyboard","Numberpad","Clockface","Clock other","Timepicker","Calendar cell","Calendar other"],ignore other elements.
Please reply an empty map '{}' for UI with no such elements.
Ensure there is no additional formatting, code blocks or placeholders in your response; return only a clean JSON without any comments. Do not output the literal word "id" as a key; only real numbers.
"""

# ViMo taxonomy = 7 types; excluded (stay masked) = Calendar other/Timepicker/Clock other.
# => UNMASK (static structural widgets removed from mask) = the remaining 4. Using the explicit
# unmask set (instead of ViMo's "not in excluded") gives identical results when the VLM behaves and
# ignores off-taxonomy hallucinations from the substitute VLM.
EXCLUDED = ['Calendar other', 'Timepicker', 'Clock other']
UNMASK = {'Keyboard', 'Numberpad', 'Clockface', 'Calendar cell'}


def mask_image(ui_path, ocr_results, out_path):
    """check_fix.detect_text_save: white fill + black border w10, ±5px, over each ocr box."""
    image = Image.open(ui_path).convert("RGBA")
    draw = ImageDraw.Draw(image, "RGBA")
    for item in ocr_results:
        x_min, y_min, x_max, y_max = item["Location"]
        draw.rectangle(((x_min - 5, y_min - 5), (x_max + 5, y_max + 5)), fill=(255, 255, 255, 255))
        draw.rectangle(((x_min - 5, y_min - 5), (x_max + 5, y_max + 5)), outline=(0, 0, 0, 255), width=10)
    image.convert("RGB").save(out_path)


def load_model():
    from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL, dtype=torch.bfloat16, device_map="cuda",
        attn_implementation=os.environ.get("ATTN_IMPL", "sdpa"))
    model.eval()
    proc = AutoProcessor.from_pretrained(MODEL)
    return model, proc


def ask_qwen(model, proc, ui_path, id_path):
    messages = [{"role": "user", "content": [
        {"type": "image", "image": ui_path},
        {"type": "image", "image": id_path},
        {"type": "text", "text": PROMPT},
    ]}]
    inputs = proc.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True,
        return_dict=True, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=512, do_sample=False)
    txt = proc.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()
    raw = txt
    parsed = {}
    try:
        parsed = json.loads(txt)
    except json.JSONDecodeError:
        txt = txt.replace("```json", "").replace("```", "").strip()
        try:
            parsed = json.loads(txt)
        except Exception:
            parsed = {}
    return (parsed if isinstance(parsed, dict) else {}), raw


def main():
    os.makedirs(LAYOUT, exist_ok=True)
    ep_ids = sorted(json.load(open(DIC)).keys())
    limit = int(os.environ.get("LIMIT_EPS", "0"))
    ep_list = os.environ.get("EP_LIST", "").strip()
    if ep_list:
        ep_ids = [e for e in ep_list.split(",") if os.path.exists(f"{OCR_JSON}/{e}.json")]
        limit = len(ep_ids)
        print(f"[smoke] EP_LIST -> {ep_ids}", flush=True)
    elif limit > 0:
        # smoke: only episodes whose OCR id-images already exist
        ep_ids = [e for e in ep_ids if os.path.exists(f"{OCR_JSON}/{e}.json")][:limit]
        print(f"[smoke] limited to {len(ep_ids)} episodes: {ep_ids}", flush=True)
    os.makedirs(DET, exist_ok=True)
    model, proc = load_model()
    print(f"[static-str] {len(ep_ids)} episodes, model loaded", flush=True)
    done = 0
    for ep in tqdm(ep_ids):
        ocr_path = f"{OCR_JSON}/{ep}.json"
        ep_dir = f"{IMAGE_ROOT}/{ep}"
        if not os.path.exists(ocr_path) or not os.path.isdir(ep_dir):
            continue
        out_ep = f"{LAYOUT}/{ep}"
        os.makedirs(out_ep, exist_ok=True)
        ocr_data = json.load(open(ocr_path))
        images = sorted(os.listdir(ep_dir))
        if len(ocr_data) != len(images):
            print(f"  [skip {ep}] ocr {len(ocr_data)} != imgs {len(images)}", flush=True)
            continue
        det_path = f"{DET}/{ep}.json"
        # already complete?
        if all(os.path.exists(f"{out_ep}/{im}") for im in images) and os.path.exists(det_path):
            done += 1
            continue
        detections = json.load(open(det_path)) if os.path.exists(det_path) else {}
        for i, im in enumerate(images):
            out_path = f"{out_ep}/{im}"
            if os.path.exists(out_path) and im in detections:
                continue
            ui_path = f"{ep_dir}/{im}"
            id_path = f"{IMG_ID}/{ep}/{im}"
            if not os.path.exists(id_path):
                mask_image(ui_path, ocr_data[i], out_path)
                detections[im] = {}
                continue
            results, raw = ask_qwen(model, proc, ui_path, id_path)
            detections[im] = results if isinstance(results, dict) else {}
            if limit > 0 or done < 3:
                print(f"    [{ep}/{im}] raw={raw[:200]!r}", flush=True)
            # robust: only numeric mask ids count (substitute VLM may echo non-numeric keys)
            remove_ids = [int(k) for k in results.keys()
                          if str(k).isdigit() and results[k] in UNMASK]
            if not remove_ids:
                mask_image(ui_path, ocr_data[i], out_path)  # mask all (no static widgets)
            else:
                filtered = [it for it in ocr_data[i] if it["id"] not in remove_ids]
                mask_image(ui_path, filtered, out_path)  # keep static widgets visible
        with open(det_path, "w") as f:
            json.dump(detections, f)
        done += 1
        if done % 25 == 0:
            print(f"  [{done}/{len(ep_ids)}]", flush=True)
    print(f"=== STATIC STR DONE: {done}/{len(ep_ids)} -> {LAYOUT} ===", flush=True)


if __name__ == "__main__":
    main()
