#!/usr/bin/env python3
"""Convert ViMo STR transitions -> original IP2P (timothybrooks) EditDataset format.

Per transition i in an episode: STR(image_i) --step_instructions[i]--> STR(image_{i+1}).
IP2P EditDataset expects:  <root>/<name>/{seed}_0.jpg (input) , {seed}_1.jpg (edited) , prompt.json {"edit":...}
                           <root>/seeds.json = [[name, [seed,...]], ...]
Builds train (control_train epids) and held-out (control_test epids) datasets. STR from vimo_exact/image_layout.
Resumable (skips existing). New folder, never overwrites.
"""
import json
import os
import sys

from PIL import Image

ROOT = "/NHNHOME/data/sanghyeok/android_control"
IMAGE_ROOT = f"{ROOT}/images"
LAYOUT = f"{ROOT}/vimo_exact/image_layout"
DIC = "/NHNHOME/data/sanghyeok/ViMo/data/control_dic.json"
TRAIN = "/NHNHOME/data/sanghyeok/ViMo/data/control_train.json"
TEST = "/NHNHOME/data/sanghyeok/ViMo/data/control_test.json"
OUT_TRAIN = f"{ROOT}/vimo_exact/ip2p_dataset"
OUT_HELD = f"{ROOT}/vimo_exact/ip2p_heldout"
MAXW = 512   # cap long side (EditDataset squishes to square at load; keep disk small)


def epids(path):
    d = json.load(open(path))
    return [e for app in d.values() for e in app]


def save_str(src, dst):
    im = Image.open(src).convert("RGB")
    if max(im.size) > MAXW:
        s = MAXW / max(im.size)
        im = im.resize((int(im.size[0] * s), int(im.size[1] * s)), Image.LANCZOS)
    im.save(dst, "JPEG", quality=92)


def build(ep_list, out_root, dic):
    os.makedirs(out_root, exist_ok=True)
    seeds = []
    n_pairs = 0
    for ep in ep_list:
        lay = f"{LAYOUT}/{ep}"
        if not os.path.isdir(lay):
            continue
        si = dic[ep].get("step_instructions", [])
        images = sorted(os.listdir(f"{IMAGE_ROOT}/{ep}"))
        if not all(os.path.exists(f"{lay}/{im}") for im in images):
            continue  # STR not complete for this episode yet
        for i in range(len(si)):
            if i + 1 >= len(images):
                break
            name = f"{ep}_{i}"
            d = f"{out_root}/{name}"
            os.makedirs(d, exist_ok=True)
            p0, p1 = f"{d}/0_0.jpg", f"{d}/0_1.jpg"
            if not (os.path.exists(p0) and os.path.exists(p1) and os.path.exists(f"{d}/prompt.json")):
                save_str(f"{lay}/{images[i]}", p0)
                save_str(f"{lay}/{images[i + 1]}", p1)
                json.dump({"edit": si[i], "input": "", "output": ""}, open(f"{d}/prompt.json", "w"))
            seeds.append([name, ["0"]])
            n_pairs += 1
    json.dump(seeds, open(f"{out_root}/seeds.json", "w"))
    print(f"  {out_root}: {n_pairs} pairs from {len(ep_list)} epids", flush=True)
    return n_pairs


def main():
    dic = json.load(open(DIC))
    train_e = epids(TRAIN)
    test_e = set(epids(TEST))
    train_e = [e for e in train_e if e not in test_e]   # no leakage
    print(f"[editdataset] train {len(train_e)} epids, held-out {len(test_e)} epids", flush=True)
    build(train_e, OUT_TRAIN, dic)
    build(sorted(test_e), OUT_HELD, dic)
    print("=== EDITDATASET BUILD DONE ===", flush=True)


if __name__ == "__main__":
    main()
