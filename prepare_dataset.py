"""
One-time step: sort the Roboflow COCO export (raw_data/roboflow/) into one folder per class.

    python prepare_dataset.py

Result (what the notebook reads in Step 2):

    data/inspection/
        broken_window/    photo.jpg  photo.txt   <- .txt = YOLO boxes for Step 20
        obstructed_door/  ...
        trash_pile/       ...
        normal/           photo.jpg              <- copied from raw_data/extra_photos/normal/ (no boxes)

Each .txt has one line per box:  class_id cx cy w h  (all between 0 and 1, YOLO style).
The notebook takes the class from the FOLDER name; it only reads the box numbers from the .txt.

Extra photos without boxes live in  raw_data/extra_photos/<class>/  (e.g. raw_data/extra_photos/normal/) and are
copied in too. Don't put photos straight into data/inspection/: this script deletes it every run.

To add a class later: add its Roboflow class names to CLASS_MAP, or make a folder
raw_data/extra_photos/<new_class>/ with its photos, then run this script and the notebook again.
"""
import json
import shutil
from pathlib import Path

COCO_DIR = Path("raw_data/roboflow")           # the Roboflow COCO export
EXTRA_DIR = Path("raw_data/extra_photos")    # one folder per class, photos only (no boxes)
OUT_DIR = Path("data/inspection")
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Roboflow class name -> our class.  Names not listed here are ignored
# (emergency exit door, furniture, pallet, tyre only appear next to a listed class).
CLASS_MAP = {
    "blocked emergency exit":         "obstructed_door",
    "boxes blocking exit":            "obstructed_door",
    "exit block violation":           "obstructed_door",
    "objects blocked emergency exit": "obstructed_door",
    "broken window":                  "broken_window",
    "dump":                           "trash_pile",
    "garbage":                        "trash_pile",
    "rubbish":                        "trash_pile",
}
CLASSES = sorted(set(CLASS_MAP.values()))


def main():
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)                                   # start clean every run
    counts = {c: 0 for c in CLASSES}
    skipped, seen = [], set()

    for split in ["train", "valid", "test"]:                     # we ignore Roboflow's split: the notebook makes its own
        coco = json.loads((COCO_DIR / split / "_annotations.coco.json").read_text(encoding="utf-8"))
        names = {c["id"]: c["name"] for c in coco["categories"]}
        boxes = {}
        for a in coco["annotations"]:
            label = CLASS_MAP.get(names[a["category_id"]])
            if label:
                boxes.setdefault(a["image_id"], []).append((label, a["bbox"]))

        for img in coco["images"]:
            found = boxes.get(img["id"], [])
            labels = {label for label, _ in found}
            if len(labels) != 1:                                 # no listed class, or two different ones
                skipped.append((img["file_name"], sorted(labels)))
                continue
            label = labels.pop()

            # Roboflow names files  <original>_jpg.rf.<code>.jpg  -> keep the readable part
            stem = img["file_name"].split(".rf.")[0]
            if stem in seen:                                     # two different photos with the same name
                stem = f"{stem}_{split}"
            seen.add(stem)

            folder = OUT_DIR / label
            folder.mkdir(parents=True, exist_ok=True)
            src = COCO_DIR / split / img["file_name"]
            shutil.copy(src, folder / f"{stem}{src.suffix.lower()}")

            W, H = img["width"], img["height"]
            lines = [f"{CLASSES.index(label)} {(x + w / 2) / W:.6f} {(y + h / 2) / H:.6f} {w / W:.6f} {h / H:.6f}"
                     for _, (x, y, w, h) in found]
            (folder / f"{stem}.txt").write_text("\n".join(lines))
            counts[label] += 1

    # Extra photos (no boxes): raw_data/extra_photos/<class>/*.jpg -> data/inspection/<class>/
    for class_dir in sorted(p for p in EXTRA_DIR.glob("*") if p.is_dir()):
        (OUT_DIR / class_dir.name).mkdir(parents=True, exist_ok=True)
        for p in sorted(class_dir.iterdir()):
            if p.suffix.lower() in IMG_EXTS:
                shutil.copy(p, OUT_DIR / class_dir.name / p.name)
                counts[class_dir.name] = counts.get(class_dir.name, 0) + 1

    for c, n in counts.items():
        print(f"{c:16s} {n} photos")
    print(f"Total: {sum(counts.values())} photos in {OUT_DIR.resolve()}")
    if skipped:
        print(f"Skipped {len(skipped)} photos:", skipped)


if __name__ == "__main__":
    main()
