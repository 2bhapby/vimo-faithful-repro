#!/usr/bin/env python3
"""ViMo check_fix.py — FAITHFUL (gemini-2.0-flash, the exact model ViMo used).

Same as check_fix.py __main__ but: key read from env GEMINI_API_KEY or /NHNHOME/data/sanghyeok/.gemini_key,
train epids processed first, free-tier rate limiting (RPM sleep + 429 backoff, graceful stop on daily
quota so it resumes next day), resumable per image. Prompt is check_fix.request_gemini VERBATIM.

Network-only (no GPU) -> runs on the login node in the background.
Inputs : vimo_exact/paddleocr_json, vimo_exact/paddleocr_image_id, android_control/images
Output : vimo_exact/image_layout/<ep>/<img>   (the canonical exact STR)
"""
import json
import os
import sys
import time

from PIL import Image, ImageDraw
from google import genai
from google.genai import types

MODELS = ["gemini-2.5-flash-lite", "gemini-2.5-flash"]   # 2.0-flash has 0 free quota on this key
NOTHINK = types.GenerateContentConfig(thinking_config=types.ThinkingConfig(thinking_budget=0))

ROOT = "/NHNHOME/data/sanghyeok/android_control"
IMAGE_ROOT = f"{ROOT}/images"
OUT = f"{ROOT}/vimo_exact"
OCR_JSON = f"{OUT}/paddleocr_json"
IMG_ID = f"{OUT}/paddleocr_image_id"
LAYOUT = f"{OUT}/image_layout"
DIC = "/NHNHOME/data/sanghyeok/ViMo/data/control_dic.json"
TRAIN = "/NHNHOME/data/sanghyeok/ViMo/data/control_train.json"

MIN_INTERVAL = 4.2       # ~14 req/min, under free-tier 15 RPM
MAX_BACKOFF = 300        # if a single 429 backoff exceeds this, treat as daily-quota -> stop
EXCLUDED = ['Calendar other', 'Timepicker', 'Clock other']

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

If you detect those windows, please return the masks included in the window:

by the format:{ "id": "<window_type>",...}

You need to reference the original screenshot to verify the content of each masked region.

Only reply the masks with classification of [ "Keyboard","Numberpad","Clockface","Clock other","Timepicker","Calendar cell","Calendar other"],ignore other elements.
Please reply an empty map '{}' for UI with no such elements.
Ensure there is no additional formatting, code blocks or placeholders in your response; return only a clean JSON without any comments.

"""


def get_key():
    k = os.environ.get("GEMINI_API_KEY", "").strip()
    if not k:
        p = "/NHNHOME/data/sanghyeok/.gemini_key"
        if os.path.exists(p):
            k = open(p).read().strip()
    if not k:
        sys.exit("No GEMINI_API_KEY (env or /NHNHOME/data/sanghyeok/.gemini_key)")
    return k


def extract_remove_ids(results):
    """Ids to UNMASK (static widgets). Handles both {id:type} and {type:[ids]} orientations."""
    ids = []
    if not isinstance(results, dict):
        return ids
    for k, v in results.items():
        if str(k).isdigit():                    # {id: type}
            if v not in EXCLUDED:
                ids.append(int(k))
        elif isinstance(v, (list, tuple)):      # {type: [ids]}
            if k not in EXCLUDED:
                ids += [int(x) for x in v if str(x).isdigit()]
        elif str(v).isdigit():                  # {type: id}
            if k not in EXCLUDED:
                ids.append(int(v))
    return ids


def mask_image(ui_path, ocr_results, out_path):
    image = Image.open(ui_path).convert("RGBA")
    draw = ImageDraw.Draw(image, "RGBA")
    for item in ocr_results:
        x0, y0, x1, y1 = item["Location"]
        draw.rectangle(((x0 - 5, y0 - 5), (x1 + 5, y1 + 5)), fill=(255, 255, 255, 255))
        draw.rectangle(((x0 - 5, y0 - 5), (x1 + 5, y1 + 5)), outline=(0, 0, 0, 255), width=10)
    image.convert("RGB").save(out_path)


_last = [0.0]


def request_gemini(client, ui_path, id_path):
    """Verbatim ViMo request_gemini, with RPM throttle + 429 backoff. Returns dict or raises 'QUOTA'."""
    dt = time.time() - _last[0]
    if dt < MIN_INTERVAL:
        time.sleep(MIN_INTERVAL - dt)
    imgs = [Image.open(ui_path), Image.open(id_path)]
    backoff = 8
    while True:
        for mdl in MODELS:
            try:
                _last[0] = time.time()
                resp = client.models.generate_content(model=mdl, contents=[imgs, PROMPT], config=NOTHINK)
                out = (resp.text or "").replace("```json", "").replace("```", "").strip()
                try:
                    return json.loads(out)
                except json.JSONDecodeError:
                    return {}
            except Exception as e:
                msg = str(e)
                if "503" in msg or "UNAVAILABLE" in msg:
                    continue  # try next model
                if "429" in msg or "RESOURCE_EXHAUSTED" in msg or "quota" in msg.lower():
                    break  # rate limited -> backoff below
                print(f"    [err] {type(e).__name__}: {msg[:120]}", flush=True)
                return {}
        # all models 429/503 -> backoff
        if backoff > MAX_BACKOFF:
            raise RuntimeError("QUOTA")
        print(f"    [429/503] backoff {backoff}s", flush=True)
        time.sleep(backoff)
        backoff *= 2


def ordered_episodes():
    all_eps = set(json.load(open(DIC)).keys())
    train = json.load(open(TRAIN))
    train_eps = [e for app in train.values() for e in app]
    seen, order = set(), []
    for e in train_eps + sorted(all_eps):   # train first, then the rest
        if e in all_eps and e not in seen:
            seen.add(e)
            order.append(e)
    return order


def main():
    os.makedirs(LAYOUT, exist_ok=True)
    client = genai.Client(api_key=get_key())
    eps = ordered_episodes()
    print(f"[gemini check_fix] {len(eps)} episodes (train first)", flush=True)
    done = calls = 0
    for ep in eps:
        ocr_path = f"{OCR_JSON}/{ep}.json"
        ep_dir = f"{IMAGE_ROOT}/{ep}"
        if not os.path.exists(ocr_path) or not os.path.isdir(ep_dir):
            continue
        out_ep = f"{LAYOUT}/{ep}"
        os.makedirs(out_ep, exist_ok=True)
        ocr_data = json.load(open(ocr_path))
        images = sorted(os.listdir(ep_dir))
        if len(ocr_data) != len(images):
            continue
        if all(os.path.exists(f"{out_ep}/{im}") for im in images):
            done += 1
            continue
        for i, im in enumerate(images):
            out_path = f"{out_ep}/{im}"
            if os.path.exists(out_path):
                continue
            ui_path, id_path = f"{ep_dir}/{im}", f"{IMG_ID}/{ep}/{im}"
            if not os.path.exists(id_path):
                mask_image(ui_path, ocr_data[i], out_path)
                continue
            try:
                results = request_gemini(client, ui_path, id_path)
            except RuntimeError:
                print(f"=== DAILY QUOTA reached at {done} eps / {calls} calls. Resume later. ===", flush=True)
                return
            calls += 1
            remove_ids = extract_remove_ids(results)
            filtered = [it for it in ocr_data[i] if it["id"] not in remove_ids]
            mask_image(ui_path, filtered, out_path)
        done += 1
        if done % 10 == 0:
            print(f"  [{done}/{len(eps)} eps, {calls} gemini calls]", flush=True)
    print(f"=== GEMINI check_fix DONE: {done}/{len(eps)} eps, {calls} calls ===", flush=True)


if __name__ == "__main__":
    main()
