"""Pre-label ảnh test bằng model trong C:\\Users\\ducha\\day08\\models.

Chạy:
    python tools/prelabel.py            # chỉ lô test
    python tools/prelabel.py round0     # lô do selections/<batch>.txt chỉ định

Đầu ra:
    prelabels/<batch>.xml   gợi ý box (CVAT for images 1.1)
    out/prelabel/<batch>/*.jpg  ảnh có vẽ box để kiểm nhanh

Quy tắc lọc theo docs/GUIDELINE.md:
    - chỉ giữ lớp car / truck / pedestrian
    - bỏ box cao dưới 16 px trên ảnh gốc 480x300
    - bỏ xe buýt, xe đạp, xe máy, đèn giao thông, biển báo, rơ-moóc
    - bỏ người đang đạp xe máy / đi xe máy (người chồng lên xe 2 bánh)
"""
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from core import (CLASSES, HEIGHT, ROOT, WIDTH, LabError, box_errors,  # noqa: E402
                  image_path, load_frames, read_ids, split_names)

MODELS = Path(r"C:\Users\ducha\day08\models")
YOLO_COCO = MODELS / "yolo26s.pt"
YOLOE_SEG = MODELS / "yoloe-26s-seg.pt"

MIN_HEIGHT = 16
# Ngưỡng thấp để người duyệt thấy cả vật sát ngưỡng 16 px; box thừa thì xoá tay.
# Xe ở mép ảnh thường có conf thấp (~0,10) nên không thể để quá cao.
MIN_CONF = 0.05
# Lớp COCO dùng cho pre-label.
COCO_MAP = {2: "car", 7: "truck", 0: "pedestrian"}
# Lớp COCO bị loại nhưng vẫn cần để loại người đang đi xe 2 bánh.
TWO_WHEEL = {1: "bicycle", 3: "motorcycle"}
MIN_IOU_CLUSTER = 0.45
# Xe 2 bánh bị YOLOE gán nhầm thành "car" khi ở mép ảnh -> bo sung theo overlap.
TWO_WHEEL_IOU = 0.3


def load_models():
    from ultralytics import YOLO, YOLOE
    print(f"[1/4] Nạp {YOLO_COCO.name} ...")
    coco = YOLO(str(YOLO_COCO))
    print(f"[2/4] Nạp {YOLOE_SEG.name} (open-vocab) ...")
    cwd = os.getcwd()
    os.chdir(MODELS)  # YOLOE đọc bộ mã hoá chữ mobileclip2_b.ts trong models/
    try:
        yoloe = YOLOE(str(YOLOE_SEG))
        prompts = ["car", "truck", "pedestrian"]
        yoloe.set_classes(prompts, yoloe.get_text_pe(prompts))
    finally:
        os.chdir(cwd)
    return coco, yoloe


def coco_detections(model, path):
    result = model(str(path), device="cpu", imgsz=640, conf=MIN_CONF, verbose=False)[0]
    out = []
    if result.boxes is None:
        return out
    for box in result.boxes:
        cls = int(box.cls.item())
        label = COCO_MAP.get(cls)
        conf = float(box.conf.item())
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        out.append({"label": label, "conf": conf, "xyxy": [x1, y1, x2, y2],
                    "kind": "two_wheel" if cls in TWO_WHEEL else "target"})
    return out


def yoloe_detections(model, path):
    result = model(str(path), device="cpu", imgsz=640, conf=MIN_CONF, verbose=False)[0]
    out = []
    if result.boxes is None:
        return out
    for box in result.boxes:
        label = CLASSES[int(box.cls.item())]
        conf = float(box.conf.item())
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        out.append({"label": label, "conf": conf, "xyxy": [x1, y1, x2, y2], "kind": "target"})
    return out


def as_tuple(xyxy):
    x1, y1, x2, y2 = xyxy
    return (x1, y1, x2, y2)


def overlap(a, b):
    """IoU giữa hai box dạng (x1, y1, x2, y2)."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter)


def cluster(boxes):
    """Gộp box trùng nhau giữa các model thành cụm."""
    groups = []
    for index, box in enumerate(boxes):
        placed = False
        for group in groups:
            if any(overlap(as_tuple(box["xyxy"]), as_tuple(other["xyxy"])) >= MIN_IOU_CLUSTER
                   for other in group):
                group.append(box)
                placed = True
                break
        if not placed:
            groups.append([box])
    return groups


def merge(group):
    """Chọn nhãn và box đại diện cho một cụm."""
    votes = {}
    for box in group:
        votes[box["label"]] = votes.get(box["label"], 0.0) + box["conf"]
    label = max(votes, key=lambda key: votes[key])
    # Box đại diện: box của model có conf cao nhất trong cụm.
    best = max(group, key=lambda box: box["conf"])
    return label, best["xyxy"], best["conf"]


def is_hood(box):
    """Nắp capo của xe đang ghi hình: dải sát đáy ảnh, rộng, trải về mép trái.

    docs/GUIDELINE.md mục 1: bỏ hẳn nắp capo của xe đang ghi hình.
    """
    x1, y1, x2, y2 = box["xyxy"]
    wide = (x2 - x1) >= 120
    at_bottom = y1 >= HEIGHT - 30
    from_left = x1 <= 8
    return wide and at_bottom and from_left


def keep_candidates(dets, two_wheels):
    """Loại box thấp hơn ngưỡng 16 px, nắp capo và người đang đi xe 2 bánh.

    `two_wheels` là các box xe đạp / xe máy do YOLO COCO nhận ra. Khi YOLOE gán
    nhầm xe 2 bánh thành "car" (hay gặp khi xe ở mép ảnh), box "car" đó sẽ bị
    loại nếu nó trùng với box xe 2 bánh.
    """
    kept = []
    for det in dets:
        if det["label"] not in CLASSES:
            continue  # COCO class khác (xe buýt, đèn giao thông, biển báo, rơ-moóc...)
        if is_hood(det):
            continue
        x1, y1, x2, y2 = det["xyxy"]
        if (y2 - y1) < MIN_HEIGHT - 1e-6:
            continue
        if det["label"] == "pedestrian" and any(
                overlap(as_tuple(det["xyxy"]), as_tuple(wheel)) >= 0.4 for wheel in two_wheels):
            continue
        # YOLOE hay gán nhầm xe 2 bánh thành "car" -> bo theo box xe 2 bánh của COCO.
        if det["label"] == "car" and any(
                overlap(as_tuple(det["xyxy"]), as_tuple(wheel)) >= TWO_WHEEL_IOU
                for wheel in two_wheels):
            continue
        kept.append(det)
    return kept


def predict(coco, yoloe, path):
    coco_dets = coco_detections(coco, path)
    two_wheels = [d["xyxy"] for d in coco_dets if d["kind"] == "two_wheel"]
    yoloe_dets = yoloe_detections(yoloe, path)
    dets = keep_candidates(coco_dets + yoloe_dets, two_wheels)
    boxes = []
    for group in cluster(dets):
        label, xyxy, conf = merge(group)
        x1, y1, x2, y2 = xyxy
        box = {"label": label, "x1": max(0.0, x1), "y1": max(0.0, y1),
               "x2": min(float(WIDTH), x2), "y2": min(float(HEIGHT), y2), "conf": conf}
        if box["x2"] - box["x1"] < 1 or box["y2"] - box["y1"] < MIN_HEIGHT - 1e-6:
            continue
        boxes.append(box)
    boxes.sort(key=lambda b: (b["y1"], b["x1"]))
    return boxes


def write_xml(path, labels):
    root = ET.Element("annotations")
    ET.SubElement(root, "version").text = "1.1"
    meta = ET.SubElement(root, "meta")
    task = ET.SubElement(meta, "task")
    ET.SubElement(task, "name").text = path.stem
    ET.SubElement(task, "size").text = str(len(labels))
    ET.SubElement(task, "mode").text = "annotation"
    node = ET.SubElement(task, "labels")
    for label in CLASSES:
        item = ET.SubElement(node, "label")
        ET.SubElement(item, "name").text = label
        ET.SubElement(item, "type").text = "rectangle"
        ET.SubElement(item, "attributes")
    for index, name in enumerate(sorted(labels)):
        image = ET.SubElement(root, "image", id=str(index), name=name,
                              width=str(WIDTH), height=str(HEIGHT))
        for box in labels[name]:
            ET.SubElement(image, "box", label=box["label"],
                          xtl=f"{box['x1']:.2f}", ytl=f"{box['y1']:.2f}",
                          xbr=f"{box['x2']:.2f}", ybr=f"{box['y2']:.2f}",
                          occluded="0", z_order="0")
    ET.indent(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((ET.tostring(root, encoding="unicode") + "\n").encode("utf-8"))


def draw_preview(path, boxes, out_path):
    from PIL import Image, ImageDraw
    colors = {"car": "#35d6a4", "truck": "#ffb03a", "pedestrian": "#7fb8ff"}
    image = Image.open(path).convert("RGB")
    draw = ImageDraw.Draw(image)
    for box in boxes:
        draw.rectangle([box["x1"], box["y1"], box["x2"], box["y2"]],
                       outline=colors[box["label"]], width=2)
        draw.text((box["x1"] + 2, max(0, box["y1"] - 11)), box["label"],
                  fill=colors[box["label"]])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(out_path, quality=88)


def main():
    batch = sys.argv[1] if len(sys.argv) > 1 else "test"
    if batch == "test":
        names = split_names("test")
    else:
        path = ROOT / "selections" / f"{batch}.txt"
        if not path.is_file():
            raise SystemExit(f"Thiếu {path}. Chạy: python tools/al.py init --seed 42")
        names = sorted(read_ids(path))

    coco, yoloe = load_models()
    print(f"[3/4] Dự đoán {len(names)} ảnh của lô '{batch}' ...")
    labels = {}
    preview_dir = ROOT / "out" / "prelabel" / batch
    for index, name in enumerate(names, 1):
        source = image_path(name)
        boxes = predict(coco, yoloe, source)
        labels[name] = boxes
        draw_preview(source, boxes, preview_dir / name)
        print(f"  {index:>3}/{len(names)} {name}: {len(boxes)} box")
    write_xml(ROOT / "prelabels" / f"{batch}.xml", labels)

    total = sum(len(v) for v in labels.values())
    counts = {c: sum(b["label"] == c for v in labels.values() for b in v) for c in CLASSES}
    print(f"[4/4] Đã ghi prelabels/{batch}.xml: {total} box "
          f"({', '.join(f'{k} {v}' for k, v in counts.items())})")
    print("Kiểm nhanh ảnh có vẽ box tại out/prelabel/%s/." % batch)
    print("Chạy: python tools/al.py batch %s" % batch)


if __name__ == "__main__":
    main()
