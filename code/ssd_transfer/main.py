import os
os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"

import argparse
import json
import xml.etree.ElementTree as ET
from collections import defaultdict
from typing import Dict, List, Tuple

import albumentations as A
import matplotlib.pyplot as plt
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection import _utils as model_utils
from torchvision.models.detection import ssd300_vgg16
from torchvision.models.detection.ssd import SSD300_VGG16_Weights, SSDClassificationHead
from torchvision.models.vgg import VGG16_Weights
from tqdm import tqdm


IMAGE_SIZE = 300  # input size of SSD300, cannot be changed without changing the model


def build_transform() -> A.Compose:
    """
    Resize and scale the pixels to [0, 1], nothing more: the torchvision SSD applies its own
    mean/std normalization (model.transform), so the ImageNet one must not be applied here.
    """
    return A.Compose([
        A.Resize(IMAGE_SIZE, IMAGE_SIZE),
        A.Normalize(mean=(0.0, 0.0, 0.0), std=(1.0, 1.0, 1.0), max_pixel_value=255.0),
        ToTensorV2()
    ], bbox_params=A.BboxParams(format='pascal_voc', label_fields=['labels'], min_area=1, min_visibility=0.0))


# -----------------------------
# Dataset
# -----------------------------

class UsureDataset(Dataset):
    """VOC-style XML dataset returning (image_tensor, target_dict)."""
    def __init__(self, list_file: str, images_dir: str, class_names: List[str], transforms=None, min_area: float = 0.0):
        self.images_dir = images_dir
        self.transforms = transforms or build_transform()
        self.min_area = min_area
        self.class_names = class_names
        self.cls_to_idx = {c: i + 1 for i, c in enumerate(class_names)}  # 0 is background

        with open(list_file, 'r', encoding='utf-8') as f:
            names = [l.strip() for l in f if l.strip()]

        # Images without any usable box are removed once and for all here, so that each remaining
        # image is served exactly once per epoch
        self.samples = []
        for name in names:
            boxes, labels = self._parse_xml(os.path.join(images_dir, f"{name}.xml"))
            if boxes:
                self.samples.append((name, boxes, labels))
        if not self.samples:
            raise ValueError(f"No usable image in {list_file}: check that the XML classes match {class_names}")
        print(f"Usure dataset loaded: {len(self.samples)} images ({len(names) - len(self.samples)} without usable box), "
              f"{len(self.class_names)} classes")

    def __len__(self):
        return len(self.samples)

    def _parse_xml(self, xml_path: str):
        boxes, labels = [], []
        for obj in ET.parse(xml_path).getroot().findall('object'):
            name = (obj.findtext('name') or '').strip()
            bnd = obj.find('bndbox')
            if name not in self.cls_to_idx or bnd is None:
                continue
            xmin, ymin, xmax, ymax = (float(bnd.findtext(k)) for k in ('xmin', 'ymin', 'xmax', 'ymax'))
            bw, bh = xmax - xmin, ymax - ymin
            if bw < 2 or bh < 2 or bw * bh < self.min_area:
                continue
            boxes.append([xmin, ymin, xmax, ymax])
            labels.append(self.cls_to_idx[name])
        return boxes, labels

    def __getitem__(self, idx: int):
        name, raw_boxes, labels = self.samples[idx]
        image = Image.open(os.path.join(self.images_dir, f"{name}.jpg")).convert('RGB')
        w, h = image.size

        # clamp to the image
        boxes = []
        for xmin, ymin, xmax, ymax in raw_boxes:
            xmin = max(0, min(xmin, w - 1))
            ymin = max(0, min(ymin, h - 1))
            boxes.append([xmin, ymin, max(xmin + 1, min(xmax, w)), max(ymin + 1, min(ymax, h))])

        transformed = self.transforms(image=np.array(image), bboxes=boxes, labels=labels)
        target = {
            # reshape: keeps the [N, 4] shape expected by the model even if a transform removes all boxes
            'boxes': torch.tensor(np.array(transformed['bboxes']), dtype=torch.float32).reshape(-1, 4),
            'labels': torch.tensor(np.array(transformed['labels']), dtype=torch.int64),
            'image_id': torch.tensor([idx])
        }

        return transformed['image'], target


# -----------------------------
# Model utilities
# -----------------------------

def build_ssd(num_classes: int, freeze_backbone: bool = False) -> torch.nn.Module:
    # Download model when calling for the first time
    model = ssd300_vgg16(weights=SSD300_VGG16_Weights.DEFAULT, weights_backbone=VGG16_Weights.DEFAULT)
    in_channels = model_utils.retrieve_out_channels(model.backbone, (IMAGE_SIZE, IMAGE_SIZE))
    num_anchors = model.anchor_generator.num_anchors_per_location()
    model.head.classification_head = SSDClassificationHead(
        in_channels=in_channels,
        num_anchors=num_anchors,
        num_classes=num_classes,
    )

    if freeze_backbone:
        for p in model.backbone.parameters():
            p.requires_grad = False

    return model


def load_checkpoint(path: str, device: str) -> Tuple[torch.nn.Module, List[str]]:
    """Rebuild a trained model from a file saved by train_and_evaluate. Returns (model, class_names)."""
    checkpoint = torch.load(path, map_location=device)
    model = build_ssd(len(checkpoint['class_names']) + 1).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    return model, checkpoint['class_names']


# -----------------------------
# Training / Validation loops
# -----------------------------

def detection_collate(batch: List[Tuple[torch.Tensor, Dict]]):
    images, targets = list(zip(*batch))
    # Images already resized to same size, but detection model expects list[Tensor]
    return list(images), list(targets)

def train_one_epoch(model, dataloader, optimizer, device, epoch: int):
    model.train()
    total, count = 0.0, 0

    pbar = tqdm(dataloader, desc=f"Train {epoch}", unit='batch')
    for images, targets in pbar:
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        optimizer.zero_grad()

        loss_dict = model(images, targets)
        losses = sum(loss for loss in loss_dict.values())
        if not torch.isfinite(losses):
            raise RuntimeError(f"Loss is {losses.item()} at epoch {epoch}: try a lower learning rate")
        losses.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total += losses.item()
        count += 1
        pbar.set_postfix(loss=f"{losses.item():.4f}", avg=f"{(total/count):.4f}")

    return total / max(count, 1)


# ===== Metrics Helper Functions (dataset agnostic) =====

def _iou_matrix_np(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if a.size == 0 or b.size == 0:
        return np.zeros((a.shape[0], b.shape[0]), dtype=np.float32)

    ax1, ay1, ax2, ay2 = a[:,0], a[:,1], a[:,2], a[:,3]
    bx1, by1, bx2, by2 = b[:,0], b[:,1], b[:,2], b[:,3]

    inter_x1 = np.maximum(ax1[:,None], bx1[None,:])
    inter_y1 = np.maximum(ay1[:,None], by1[None,:])
    inter_x2 = np.minimum(ax2[:,None], bx2[None,:])
    inter_y2 = np.minimum(ay2[:,None], by2[None,:])

    iw = np.clip(inter_x2 - inter_x1, 0, None)
    ih = np.clip(inter_y2 - inter_y1, 0, None)

    inter = iw * ih
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union = area_a[:,None] + area_b[None,:] - inter

    return inter / np.clip(union, 1e-8, None)

def _integrate_pr(recalls: np.ndarray, precisions: np.ndarray) -> float:
    if recalls.size == 0:
        return 0.0

    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))

    for i in range(mpre.size - 1, 0, -1):
        mpre[i-1] = max(mpre[i-1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]

    return float(np.sum((mrec[idx+1] - mrec[idx]) * mpre[idx+1]))

def _compute_coco_ap(gt_boxes, preds_per_class):
    """
    gt_boxes: dict[(img_id, cls)] -> list[np.array(4)]
    preds_per_class: dict[cls] -> list{score, img_id, box}
    Returns: overall_map, map_per_iou(dict), ap50, ap75
    """
    iou_thresholds = [round(x/100, 2) for x in range(50, 100, 5)]
    class_ids = sorted({cls for (_im, cls) in gt_boxes.keys()})
    gt_count_per_class = {cls: 0 for cls in class_ids}
    for (img_id, cls), lst in gt_boxes.items():
        gt_count_per_class[cls] += len(lst)

    ap_per_iou = {thr: [] for thr in iou_thresholds}

    for thr in iou_thresholds:
        for cls in class_ids:
            n_gt = gt_count_per_class[cls]
            if n_gt == 0:
                continue

            preds = preds_per_class.get(cls, [])
            preds_sorted = sorted(preds, key=lambda d: d["score"], reverse=True)

            # fresh matched flags per (img, cls)
            matched_flags = {}
            for (img_id, c), lst in gt_boxes.items():
                if c == cls:
                    matched_flags[(img_id, c)] = [False]*len(lst)

            tp, fp = [], []
            for pred in preds_sorted:
                img_id = pred["img_id"]
                key = (img_id, cls)
                matched = False
                if key in gt_boxes:
                    g = np.vstack(gt_boxes[key])
                    ious = _iou_matrix_np(pred["box"][None,:], g)[0]
                    best = np.argmax(ious) if ious.size else -1
                    if best >= 0 and ious[best] >= thr and not matched_flags[key][best]:
                        matched_flags[key][best] = True
                        matched = True
                tp.append(1 if matched else 0)
                fp.append(0 if matched else 1)

            if tp:
                tp_cum = np.cumsum(tp)
                fp_cum = np.cumsum(fp)
                recalls = tp_cum / max(1, n_gt)
                precisions = tp_cum / np.maximum(1, tp_cum + fp_cum)
                ap = _integrate_pr(recalls, precisions)
            else:
                ap = 0.0
            ap_per_iou[thr].append(ap)

    map_per_iou = {thr: (float(np.mean(v)) if v else 0.0) for thr, v in ap_per_iou.items()}
    overall_map = float(np.mean(list(map_per_iou.values()))) if map_per_iou else 0.0
    ap50 = map_per_iou.get(0.5, 0.0)
    ap75 = map_per_iou.get(0.75, 0.0)

    return overall_map, map_per_iou, ap50, ap75, gt_count_per_class, class_ids

def _compute_micro_auprc(gt_boxes, preds_per_class, gt_count_per_class, iou_thr=0.5):
    """
    Micro-averaged AUPRC (area under precision-recall curve) across all classes at a single IoU
    threshold.
    """
    total_gt = sum(gt_count_per_class.values())
    if total_gt == 0:
        return 0.0

    # Flatten predictions
    flat = []
    for cls, plist in preds_per_class.items():
        for p in plist:
            flat.append((p["score"], cls, p["img_id"], p["box"]))
    flat.sort(key=lambda x: x[0], reverse=True)

    matched_flags = {}
    for k, lst in gt_boxes.items():
        matched_flags[k] = [False]*len(lst)

    tp_run = 0
    fp_run = 0
    precisions = []
    recalls = []
    for sc, cls, img_id, box in flat:
        key = (img_id, cls)
        matched = False
        if key in gt_boxes:
            g = np.vstack(gt_boxes[key])
            ious = _iou_matrix_np(box[None,:], g)[0]
            best = np.argmax(ious) if ious.size else -1
            if best >= 0 and ious[best] >= iou_thr and not matched_flags[key][best]:
                matched_flags[key][best] = True
                matched = True
        if matched:
            tp_run += 1
        else:
            fp_run += 1
        precisions.append(tp_run / max(1, tp_run + fp_run))
        recalls.append(tp_run / total_gt)

    return _integrate_pr(np.array(recalls), np.array(precisions))

def _forward_and_collect(model, images, targets, device, gt_boxes, preds_per_class):
    images = [img.to(device) for img in images]
    targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

    # loss (train mode)
    loss_dict = model(images, targets)
    losses = sum(v for v in loss_dict.values())

    # predictions (eval mode)
    model.eval()
    det_outs = model(images)
    model.train()

    for det, tgt in zip(det_outs, targets):
        img_id = int(tgt['image_id'].item()) if tgt['image_id'].numel() == 1 else int(tgt['image_id'][0].item())

        # GT
        gboxes = tgt['boxes'].detach().cpu().numpy()
        glabels = tgt['labels'].detach().cpu().numpy()
        for gbox, glab in zip(gboxes, glabels):
            if glab == 0:
                continue
            gt_boxes[(img_id, int(glab))].append(gbox.astype(np.float32))

        # Preds
        pboxes = det['boxes'].detach().cpu().numpy()
        pscores = det['scores'].detach().cpu().numpy()
        plabels = det['labels'].detach().cpu().numpy()
        for box, sc, lab in zip(pboxes, pscores, plabels):
            if lab == 0:
                continue
            preds_per_class[int(lab)].append({
                "score": float(sc),
                "img_id": img_id,
                "box": box.astype(np.float32)
            })

    return losses

def validate(model, dataloader, device, epoch : int | None = None) -> Dict[str, float]:
    # Need model in training mode for it to return loss dict (torchvision detection API)
    was_training = model.training
    model.train()
    total_loss = 0.0
    count = 0

    gt_boxes = defaultdict(list)       # (img_id, cls) -> list[box]
    preds_per_class = defaultdict(list)
    
    if epoch is not None:
        pbar = tqdm(dataloader, desc=f"Val   {epoch}", unit="batch")
    else:
        pbar = tqdm(dataloader, desc="Val", unit="batch")

    with torch.no_grad():
        for images, targets in pbar:
            losses = _forward_and_collect(model, images, targets, device, gt_boxes, preds_per_class)
            total_loss += losses.item()
            count += 1
            pbar.set_postfix(val_loss=f"{losses.item():.4f}", avg=f"{(total_loss/count):.4f}")

    # Metrics
    overall_map, map_per_iou, ap50, ap75, gt_count_per_class, class_ids = _compute_coco_ap(gt_boxes, preds_per_class)
    auprc = _compute_micro_auprc(gt_boxes, preds_per_class, gt_count_per_class, iou_thr=0.5)

    if epoch is not None:
        print(f"[Epoch {epoch}] COCO mAP(0.50:0.95) {overall_map:.4f} | AP50 {ap50:.4f} | AP75 {ap75:.4f} | Micro AUPRC@0.5 {auprc:.4f}")
    else:
        print(f"COCO mAP(0.50:0.95) {overall_map:.4f} | AP50 {ap50:.4f} | AP75 {ap75:.4f} | Micro AUPRC@0.5 {auprc:.4f}")

    if not was_training:
        model.eval()

    return {'loss': total_loss / max(count, 1), 'map': overall_map, 'ap50': ap50, 'ap75': ap75, 'auprc': auprc}


# -----------------------------
# Prediction & Visualization
# -----------------------------

def plot_curves(history: List[Dict[str, float]], out_path: str):
    epochs = [h['epoch'] for h in history]
    plt.figure(figsize=(12,5))
    plt.subplot(1,2,1)
    plt.plot(epochs, [h['train_loss'] for h in history], marker='o', label='Train')
    plt.plot(epochs, [h['loss'] for h in history], marker='o', label='Val')
    plt.xlabel('Epoch'); plt.ylabel('Loss'); plt.title('Loss Curves'); plt.grid(True); plt.legend()
    plt.subplot(1,2,2)
    plt.plot(epochs, [h['map'] for h in history], marker='o', label='mAP(0.50:0.95)')
    plt.plot(epochs, [h['ap50'] for h in history], marker='o', label='AP50')
    plt.xlabel('Epoch'); plt.ylabel('Score'); plt.title('Validation metrics'); plt.ylim(0, 1); plt.grid(True); plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved curves to {out_path}")

# ----- Clean predict_image & visualize -----
def predict_image(model,
                  image_path: str,
                  device: str,
                  transform=None,
                  conf_thresh: float = 0.5):
    model.eval()
    pil_image = Image.open(image_path).convert('RGB')
    orig_w, orig_h = pil_image.size

    transform = transform or build_transform()
    img_tensor = transform(image=np.array(pil_image), bboxes=[], labels=[])['image']

    resized_h, resized_w = img_tensor.shape[1], img_tensor.shape[2]
    with torch.no_grad():
        out = model([img_tensor.to(device)])[0]

    scores = out['scores'].cpu().numpy()
    boxes = out['boxes'].cpu().numpy()
    labels = out['labels'].cpu().numpy()
    keep = scores >= conf_thresh
    scores, boxes, labels = scores[keep], boxes[keep], labels[keep]

    if (orig_w, orig_h) != (resized_w, resized_h):
        sx = orig_w / resized_w
        sy = orig_h / resized_h
        boxes[:, [0, 2]] *= sx
        boxes[:, [1, 3]] *= sy

    return {
        'scores': scores,
        'boxes': boxes,
        'labels': labels,
        'orig_size': (orig_w, orig_h),
        'proc_size': (resized_w, resized_h)
    }


def visualize_predictions(image_path: str, predictions: Dict, class_names: List[str], save_path: str | None = None):
    image = Image.open(image_path).convert('RGB')
    draw = ImageDraw.Draw(image)

    try:
        font = ImageFont.truetype("arial.ttf", 16)
    except Exception:
        font = ImageFont.load_default()
    colors = ['red','blue','green','orange','purple','yellow','cyan','magenta','lime','pink']

    for box, label, score in zip(predictions['boxes'], predictions['labels'], predictions['scores']):
        x1, y1, x2, y2 = box
        cname = class_names[label - 1] if 0 < label <= len(class_names) else f"cls_{label}"
        color = colors[label % len(colors)]
        # outline
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)

        text = f"{cname}:{score:.2f}"
        # Proper bbox for text
        tx1, ty1, tx2, ty2 = draw.textbbox((x1, y1), text, font=font)
        # Shift label above box if space, else draw inside
        label_bottom = y1
        label_top = label_bottom - (ty2 - ty1)
        if label_top < 0:
            label_top = y1
            label_bottom = y1 + (ty2 - ty1)
        draw.rectangle([tx1, label_top, tx2, label_bottom], fill=color)
        draw.text((tx1, label_top), text, fill='white', font=font)

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        image.save(save_path)
        print(f"Saved prediction image -> {save_path}")
    return image


# -----------------------------
# Wrapper combining training & validation with curve saving
# -----------------------------

def train_and_evaluate(model: torch.nn.Module,
                       train_loader: DataLoader,
                       val_loader: DataLoader,
                       optimizer: torch.optim.Optimizer,
                       scheduler: torch.optim.lr_scheduler.LRScheduler | None,
                       device: str,
                       epochs: int,
                       output_dir: str,
                       prefix: str,
                       class_names: List[str]) -> List[Dict[str, float]]:
    """
    Saves in output_dir: the model with the best validation mAP, the model of the last epoch, the
    metrics of each epoch (json) and the curves.
    """
    os.makedirs(output_dir, exist_ok=True)
    history: List[Dict[str, float]] = []
    best_map = -1.0

    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, device, epoch)
        metrics = validate(model, val_loader, device, epoch)
        if scheduler:
            scheduler.step()
        history.append({'epoch': epoch, 'train_loss': train_loss, **metrics})

        checkpoint = {'model_state_dict': model.state_dict(), 'class_names': class_names, 'metrics': history[-1]}
        if metrics['map'] > best_map:
            best_map = metrics['map']
            torch.save(checkpoint, os.path.join(output_dir, f'{prefix}_best.pth'))
            print(f"New best model (mAP {best_map:.4f})")
        if epoch == epochs:
            torch.save(checkpoint, os.path.join(output_dir, f'{prefix}_final.pth'))

        # Written at each epoch so that nothing is lost if the training is interrupted
        with open(os.path.join(output_dir, f'{prefix}_history.json'), 'w', encoding='utf-8') as f:
            json.dump(history, f, indent=2)

    plot_curves(history, os.path.join(output_dir, f'{prefix}_curves.png'))

    return history


# -----------------------------
# Main pipeline
# -----------------------------

def main():
    parser = argparse.ArgumentParser(description="Train the SSD300 tire wear detector")
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--output-dir', default='outputs')
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be at least 1")

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    torch.manual_seed(42)

    train_list  = 'data/tire_wear/image_names_train.txt'
    val_list    = 'data/tire_wear/image_names_val.txt'
    images_dir  = 'data/tire_wear/image_base'
    prefix      = 'ssd300_usure'

    parameters_path = os.path.join(os.path.dirname(__file__), 'utilities', 'parameters.json')
    with open(parameters_path, 'r', encoding='utf-8') as f:
        class_names = json.load(f)['class_filter']

    # Datasets / loaders. Data augmentation, if any, goes in train_transform only
    train_transform = build_transform()
    val_transform = build_transform()
    train_set = UsureDataset(train_list, images_dir, class_names, transforms=train_transform, min_area=32*32)
    val_set   = UsureDataset(val_list,   images_dir, class_names, transforms=val_transform,   min_area=32*32)
    print(f"Usure classes ({len(class_names)}): {class_names}")

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,  collate_fn=detection_collate, num_workers=0)
    val_loader   = DataLoader(val_set,   batch_size=args.batch_size, shuffle=False, collate_fn=detection_collate, num_workers=0)

    # Transfer learning: the torchvision weights are already trained on COCO
    model = build_ssd(len(class_names) + 1, freeze_backbone=False).to(device)  # + background
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[10, 15], gamma=0.1)

    train_and_evaluate(model, train_loader, val_loader, optimizer, scheduler, device, args.epochs, args.output_dir, prefix, class_names)

    # Single prediction on the first validation sample, with the best model
    model, class_names = load_checkpoint(os.path.join(args.output_dir, f'{prefix}_best.pth'), device)
    name, _, true_labels = val_set.samples[0]
    image_path = os.path.join(images_dir, f"{name}.jpg")
    preds = predict_image(model, image_path, device, conf_thresh=0.2)
    visualize_predictions(image_path, preds, class_names, save_path=os.path.join(args.output_dir, 'prediction_usure.jpg'))
    print(f"Prediction on {name} (truth: {[class_names[l - 1] for l in true_labels]}): {len(preds['labels'])} detections")
    for l, sc in zip(preds['labels'], preds['scores']):
        print(f"  {class_names[l - 1]}: {sc:.3f}")


if __name__ == '__main__':
    main()
