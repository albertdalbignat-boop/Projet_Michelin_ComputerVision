import re
from collections import Counter
from json import load
from pathlib import Path

from bs4 import BeautifulSoup
from sklearn.model_selection import StratifiedGroupKFold


def shooting_day(image_name: str) -> str:
    """
    Day the photo was taken, read from names such as 20190613_155038 or IMG_20190613_155038.
    A name without a date is its own group.
    """
    match = re.search(r"(\d{8})_\d{6}", image_name)
    return match.group(1) if match else image_name


def split_by_day(names: list[str], labels: list[str], valid_pct: float, seed: int = 42):
    """
    The same tire is photographed many times in a row, so a random split puts near-identical
    photos in both sets and inflates the validation scores. Here a given day is either entirely
    in train or entirely in val.

    Among the candidate folds, keep the one with the most classes present on both sides, then the
    one whose classes are closest to the requested validation proportion.
    """
    groups = [shooting_day(n) for n in names]
    folds = StratifiedGroupKFold(n_splits=max(2, round(100 / valid_pct)), shuffle=True, random_state=seed)
    total = Counter(labels)

    def balance(fold):
        val_count = Counter(labels[i] for i in fold[1])
        in_both = sum(0 < val_count[c] < total[c] for c in total)
        deviation = sum(abs(val_count[c] / total[c] - valid_pct / 100) for c in total)
        return in_both, -deviation

    train_idx, val_idx = max(folds.split(names, labels, groups), key=balance)
    return sorted(train_idx), sorted(val_idx)


if __name__ == "__main__":

    parameter_filename = "parameters.json"

    current_dir = Path(__file__).parent
    with open(current_dir / parameter_filename, 'r', encoding='utf-8') as f:
        params = load(f)
    root_path = Path(params["dataset_path"])    # Set your path to data in the joined json
    valid_pct = params["valid_pct"]             # Set proportion of val data in the joined json
    class_filter = params["class_filter"]       # Set classes you want to select in the joined json
    min_size_filter = params["min_size_filter"] # Set minimum size filter in the joined json

    # list all jpg and xml files
    image_names = {p.stem for p in root_path.glob("*.jpg")}
    xml_files = sorted(root_path.glob("*.xml"))
    print(f"{len(image_names)} candidate image files")
    print(f"{len(xml_files)} candidate xml files")

    # take only jpeg files with corresponding xml file, each image once,
    # and take only classes of your choice: choose your own!
    names, labels = [], []
    for xml_file in xml_files:
        if xml_file.stem not in image_names:
            continue
        soup = BeautifulSoup(xml_file.read_bytes(), 'xml')

        if min(int(soup.find('width').text), int(soup.find('height').text)) < min_size_filter:
            continue

        found = [obj.find('name', recursive=False).text.strip() for obj in soup.find_all('object')]
        found = [c for c in found if c in class_filter]
        if found:
            names.append(xml_file.stem)
            labels.append(found[0])

    print(f"{len(names)} selected images")

    train_idx, val_idx = split_by_day(names, labels, valid_pct)

    # write the names in one file per set
    for set_name, indices in (("train", train_idx), ("val", val_idx)):
        list_path = root_path.parent / f"image_names_{set_name}.txt"
        list_path.write_text("".join(f"{names[i]}\n" for i in indices), encoding='utf-8')
        count = Counter(labels[i] for i in indices)
        print(f"{len(indices)} images for {set_name}: " + ", ".join(f"{c} {count[c]}" for c in class_filter))
