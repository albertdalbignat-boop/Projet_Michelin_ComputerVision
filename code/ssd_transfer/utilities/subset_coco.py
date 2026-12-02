import json, os, math, random, shutil
from collections import defaultdict, Counter
from typing import Dict, List, Set, Tuple

GLOBAL = {
    "fraction": 0.01,
    "max_images": None,
    "min_per_class": 5,
    "seed": 42,
    "use_image_level": True,
    "cap_to_annotated": True,
    "fill_with_unannotated": False,
    "greedy_candidate_cap": None,
    "warn_low_ratio_threshold": 0.01,
    "relax_balance": True          # NEW: if True, always fill up to target image count
}

# Set to False if you do not want to output a val subset JSON
INCLUDE_VAL = True

SPLITS: List[Dict] = [
    {
        "name": "train",
        "ann": "data/coco/train_val_annotations/instances_train2014.json",
        "images_root": "data/coco/train_images_2014",
        "out_ann": "data/coco_subset/train_val_annotations/subset_instances_train2014.json",
        "copy_dir": "data/coco_subset/subset_train_images_2014",
        "fraction": 0.1,
        "max_images": None
    }
]

# Add val subset (will skip copying images if folder missing)
if INCLUDE_VAL:
    SPLITS.append(
        {
            "name": "val",
            "ann": "data/coco/train_val_annotations/instances_val2014.json",
            "images_root": "data/coco/valid_images_2014", 
            "out_ann": "data/coco_subset/train_val_annotations/subset_instances_val2014.json",
            "copy_dir": "data/coco_subset/subset_valid_images_2014",
            "fraction": 0.1,
            "max_images": None
        }
    )

# Combined (train+val) optional
COMBINED = {
    "enable": False,
    "name": "trainval",
    "sources": [
        {
            "ann": "data/coco/train_val_annotations/instances_train2014.json",
            "images_root": "data/coco/train_images_2014"
        },
        {
            "ann": "data/coco/train_val_annotations/instances_val2014.json",
            "images_root": "data/coco/valid_images_2014"
        }
    ],
    "out_ann": "data/coco_subset/train_val_annotations/subset_instances_trainval2014.json",
    "copy_dir": "data/coco_subset/trainval",
    "fraction": 0.1,
    "max_images": None
}

def load_coco(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def build_image_category_map(coco_json: Dict) -> Tuple[Dict[int, Set[int]], Counter, Counter]:
    img_to_cats: Dict[int, Set[int]] = defaultdict(set)
    ann_cat_counts = Counter()
    for ann in coco_json["annotations"]:
        img_to_cats[ann["image_id"]].add(ann["category_id"])
        ann_cat_counts[ann["category_id"]] += 1
    img_level_counts = Counter()
    for cats in img_to_cats.values():
        for c in cats:
            img_level_counts[c] += 1
    return img_to_cats, ann_cat_counts, img_level_counts

def compute_targets(cat_counts: Counter,
                    fraction: float | None,
                    max_images: int | None,
                    total_images: int,
                    min_per_class: int):
    if fraction is None and max_images is None:
        raise ValueError("Set fraction or max_images.")
    if fraction is not None and not (0 < fraction <= 1):
        raise ValueError("fraction must be in (0,1].")
    target_images = (max(1, math.floor(total_images * fraction))
                     if fraction is not None else
                     min(max_images, total_images))
    targets = {}
    for cid, img_cnt in cat_counts.items():
        if img_cnt == 0:
            continue
        proportional = img_cnt * (target_images / total_images)
        t = int(math.floor(proportional))
        if t < min_per_class:
            t = min_per_class
        if t == 0:
            t = 1
        targets[cid] = min(t, img_cnt)
    return targets, target_images

def greedy_multilabel_select(img_to_cats: Dict[int, Set[int]],
                             targets: Dict[int, int],
                             target_num_images: int,
                             seed: int,
                             candidate_cap: int | None,
                             available_ids: Set[int],
                             relax_balance: bool) -> List[int]:
    """
    Two-phase (merged) greedy:
      - While unmet targets exist: pick image maximizing coverage of unmet categories.
      - After all targets satisfied (or no gain), if relax_balance=True, keep adding images
        (preferring those adding new categories to the current selection) until target_num_images.
    """
    random.seed(seed)
    remaining = set(available_ids)
    selected: List[int] = []
    satisfied = Counter()
    present_cats = Counter()

    def unmet(c): return max(0, targets.get(c, 0) - satisfied.get(c, 0))
    def any_unmet(): return any(unmet(c) > 0 for c in targets)

    while len(selected) < target_num_images and remaining:
        pool = list(remaining)
        if candidate_cap and len(pool) > candidate_cap:
            pool = random.sample(pool, candidate_cap)

        best_img, best_gain, best_div = None, -1, -1
        unmet_phase = any_unmet()

        for img_id in pool:
            cats = img_to_cats[img_id]
            if unmet_phase:
                gain = sum(1 for c in cats if unmet(c) > 0)
                if gain > best_gain:
                    best_gain = gain
                    best_img = img_id
            else:
                # Diversity / novelty gain: count categories not yet in selection
                novelty = sum(1 for c in cats if present_cats[c] == 0)
                # Tie-breaker: fewer already heavily represented categories
                if novelty > best_div or (novelty == best_div and best_img is None):
                    best_div = novelty
                    best_img = img_id

        if best_img is None:
            break

        if unmet_phase and best_gain <= 0:
            # No improvement for unmet targets
            if not relax_balance:
                break
            # Switch to diversity phase explicitly
        elif not unmet_phase and best_div <= 0 and relax_balance:
            # No diversity gain; just random fill remainder
            need = target_num_images - len(selected)
            if need > 0:
                filler = random.sample(list(remaining), min(need, len(remaining)))
                selected.extend(filler)
            break

        # Accept chosen
        selected.append(best_img)
        remaining.remove(best_img)
        for c in img_to_cats[best_img]:
            present_cats[c] += 1
            if unmet(c) > 0:
                satisfied[c] += 1

        # If not relaxing and all targets met, stop early
        if not relax_balance and not any_unmet():
            break

    # Final safeguard fill (if relaxing)
    if relax_balance and len(selected) < target_num_images and remaining:
        need = target_num_images - len(selected)
        filler = random.sample(list(remaining), min(need, len(remaining)))
        selected.extend(filler)

    return selected

def filter_coco(coco_json: Dict, selected_ids: Set[int]) -> Dict:
    images = [im for im in coco_json["images"] if im["id"] in selected_ids]
    keep_ids = {im["id"] for im in images}
    anns = [ann for ann in coco_json["annotations"] if ann["image_id"] in keep_ids]
    return {
        "info": coco_json.get("info", {}),
        "licenses": coco_json.get("licenses", []),
        "images": images,
        "annotations": anns,
        "categories": coco_json.get("categories", [])
    }

def safe_copy_images(images: List[Dict], source_root: str, dest_root: str):
    if not source_root or not os.path.isdir(source_root):
        print(f"[Warn] images_root '{source_root}' missing. Skipping copy.")
        return
    os.makedirs(dest_root, exist_ok=True)
    for im in images:
        fn = im["file_name"]
        src = os.path.join(source_root, fn)
        dst = os.path.join(dest_root, fn)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if os.path.isfile(src):
            shutil.copy2(src, dst)

def summarize_image_level(subset_json: Dict) -> Counter:
    img_to_cats = defaultdict(set)
    for ann in subset_json["annotations"]:
        img_to_cats[ann["image_id"]].add(ann["category_id"])
    counts = Counter()
    for cats in img_to_cats.values():
        for c in cats:
            counts[c] += 1
    return counts

def create_coco_subset(annotation_path: str,
                       output_path: str,
                       fraction: float | None,
                       max_images: int | None,
                       min_per_class: int,
                       seed: int,
                       copy_dir: str | None,
                       images_root: str | None,
                       greedy_candidate_cap: int | None,
                       use_image_level: bool,
                       cap_to_annotated: bool,
                       warn_ratio: float):
    coco_json = load_coco(annotation_path)
    img_to_cats, ann_cat_counts, img_level_counts = build_image_category_map(coco_json)

    annotated_image_ids = set(img_to_cats.keys())
    total_annotated = len(annotated_image_ids)
    total_declared = len(coco_json["images"])

    base_counts = img_level_counts if use_image_level else ann_cat_counts
    targets, desired_target = compute_targets(
        base_counts,
        fraction,
        max_images,
        total_annotated if cap_to_annotated else total_declared,
        min_per_class
    )
    if cap_to_annotated and desired_target > total_annotated:
        desired_target = total_annotated

    ratio = total_annotated / max(1, total_declared)
    print(f"\n=== Subsetting {os.path.basename(annotation_path)} ===")
    print(f"Annotated images: {total_annotated} / declared {total_declared} ({ratio:.2%})")
    if ratio < warn_ratio:
        print(f"[Warn] Very low annotated ratio ({ratio:.2%}). Check annotation file.")
    print(f"Target images: {desired_target}")
    print("Per-class targets (cid: target / img-level / ann-count):")
    all_cids = sorted({*ann_cat_counts.keys(), *img_level_counts.keys()})
    for cid in all_cids:
        print(f"  {cid}: {targets.get(cid,0)} / {img_level_counts[cid]} / {ann_cat_counts[cid]}")

    selected = greedy_multilabel_select(
        img_to_cats,
        targets,
        desired_target,
        seed,
        greedy_candidate_cap,
        available_ids=annotated_image_ids,
        relax_balance=GLOBAL.get("relax_balance", True)
    )
    print(f"Selected annotated images: {len(selected)}")

    subset_json = filter_coco(coco_json, set(selected))
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(subset_json, f)
    print(f"Wrote subset JSON -> {output_path}")

    if copy_dir:
        print("Copying images...")
        safe_copy_images(subset_json["images"], images_root, copy_dir)
        print(f"Copied (attempted) {len(subset_json['images'])} images to {copy_dir}")

    final_img_level = summarize_image_level(subset_json)
    print("Final image-level counts (cid: subset / original):")
    for cid in all_cids:
        print(f"  {cid}: {final_img_level[cid]} / {img_level_counts[cid]}")
    if len(selected) < desired_target:
        print("[Info] Could not reach target (class overlap / scarcity).")

    return subset_json

def merge_coco_jsons(json_list: List[Dict]) -> Dict:
    merged = {
        "info": {},
        "licenses": [],
        "images": [],
        "annotations": [],
        "categories": json_list[0].get("categories", [])
    }
    next_img_id = 1
    next_ann_id = 1
    img_id_map = {}
    for data in json_list:
        for img in data["images"]:
            new_id = next_img_id
            next_img_id += 1
            img_id_map[(id(data), img["id"])] = new_id
            new_img = dict(img)
            new_img["id"] = new_id
            merged["images"].append(new_img)
        for ann in data["annotations"]:
            new_ann = dict(ann)
            new_ann["id"] = next_ann_id
            next_ann_id += 1
            new_ann["image_id"] = img_id_map[(id(data), ann["image_id"])]
            merged["annotations"].append(new_ann)
    return merged

def create_combined_subset(cfg: dict):
    sources_json = [load_coco(s["ann"]) for s in cfg["sources"]]
    combined = merge_coco_jsons(sources_json)
    temp_path = "_temp_combined.json"
    with open(temp_path, "w", encoding="utf-8") as f:
        json.dump(combined, f)

    subset = create_coco_subset(
        annotation_path=temp_path,
        output_path=cfg["out_ann"],
        fraction=cfg["fraction"],
        max_images=cfg["max_images"],
        min_per_class=GLOBAL["min_per_class"],
        seed=GLOBAL["seed"],
        copy_dir=cfg["copy_dir"],
        images_root=None,  # handled manually below
        greedy_candidate_cap=GLOBAL["greedy_candidate_cap"],
        use_image_level=GLOBAL["use_image_level"],
        cap_to_annotated=GLOBAL["cap_to_annotated"],
        warn_ratio=GLOBAL["warn_low_ratio_threshold"]
    )

    if cfg["copy_dir"]:
        os.makedirs(cfg["copy_dir"], exist_ok=True)
        print("Copying combined subset images...")
        # Build a map file_name -> possible roots
        file_to_root = {}
        for s in cfg["sources"]:
            root = s["images_root"]
            if not os.path.isdir(root):
                continue
            # We don't have to load JSONs again; file_name uniqueness is enough
            for img in load_coco(s["ann"])["images"]:
                file_to_root.setdefault(img["file_name"], root)
        for im in subset["images"]:
            fn = im["file_name"]
            root = file_to_root.get(fn)
            if root:
                src = os.path.join(root, fn)
                dst = os.path.join(cfg["copy_dir"], fn)
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                if os.path.isfile(src):
                    shutil.copy2(src, dst)
        print("Combined copy done.")
    os.remove(temp_path)

if __name__ == "__main__":
    for split in SPLITS:
        create_coco_subset(
            annotation_path=split["ann"],
            output_path=split["out_ann"],
            fraction=split.get("fraction", GLOBAL["fraction"]),
            max_images=split.get("max_images", GLOBAL["max_images"]),
            min_per_class=GLOBAL["min_per_class"],
            seed=GLOBAL["seed"],
            copy_dir=split.get("copy_dir"),
            images_root=split.get("images_root"),
            greedy_candidate_cap=GLOBAL["greedy_candidate_cap"],
            use_image_level=GLOBAL["use_image_level"],
            cap_to_annotated=GLOBAL["cap_to_annotated"],
            warn_ratio=GLOBAL["warn_low_ratio_threshold"]
        )

    if COMBINED["enable"]:
        create_combined_subset(COMBINED)