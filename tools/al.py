"""Lệnh chạy trên laptop: tạo lô gán nhãn, nhập nhãn, nhận kết quả Colab, tổng hợp, kiểm bài."""
import argparse
import base64
import json
import random
import shutil
import sys
import zipfile
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

from core import (BUDGET, CLASSES, HEIGHT, ROOT, ROUNDS, TEST_SIZE, WIDTH, LabError, box_errors,
                  file_sha256, frozen_test, image_path, iou, load_frames, load_labels, read_ids,
                  read_xml, split_names, too_close, write_text, xml_text)
from results import (EVALUATION_FILES, check_model, check_predictions, check_preview,
                     check_training_labels, read_metrics, read_scores)

BATCHES = ("test", *ROUNDS)
SLOT = "/*__DAY19_DATA__*/null"


def batch_names(batch):
    if batch == "test":
        return split_names("test")
    path = ROOT / "selections" / f"{batch}.txt"
    if not path.is_file():
        hint = "al.py init" if batch == "round0" else "al.py unpack <ZIP từ Colab>"
        raise LabError(f"Chưa có selections/{batch}.txt. Chạy {hint} trước.")
    names = read_ids(path)
    if not names:
        raise LabError(f"{batch}: không có ảnh được chọn. Có thể nộp đến vòng vừa hoàn thành.")
    check_selection(batch, names)
    return sorted(names)


def check_selection(batch, names):
    frames = load_frames()
    bad = [n for n in names if n not in frames or frames[n][2] != "pool"]
    if bad:
        raise LabError(f"{batch}: ảnh không thuộc pool: {', '.join(bad[:5])}")
    seen = []
    for earlier in ROUNDS[:ROUNDS.index(batch)]:
        path = ROOT / "selections" / f"{earlier}.txt"
        if path.is_file():
            previous = read_ids(path)
            if any(n not in frames or frames[n][2] != "pool" for n in previous):
                raise LabError(f"{earlier}: ảnh không thuộc pool trong {path.name}.")
            seen.extend(previous)
    for name in names:
        if name in seen or too_close(frames, name, seen):
            raise LabError(f"{batch}: {name} trùng hoặc cách ảnh đã chọn dưới 3 giây trong cùng đoạn ghi.")
        seen.append(name)


def init_round0(n, seed, force):
    path = ROOT / "selections/round0.txt"
    if path.exists() and not force:
        raise LabError("Đã có selections/round0.txt. Sửa trực tiếp, hoặc thêm --force để tạo lại.")
    frames = load_frames()
    groups = {}
    for name in split_names("pool"):
        groups.setdefault(frames[name][0], []).append(name)
    rng = random.Random(seed)
    for names in groups.values():
        rng.shuffle(names)
    picked = []
    while len(picked) < n and any(groups.values()):
        for recording in sorted(groups):
            while groups[recording] and len(picked) < n:
                name = groups[recording].pop()
                if not too_close(frames, name, picked):
                    picked.append(name)
                    break
    write_text(path, "".join(f"{x}\n" for x in sorted(picked)))
    print(f"Đã gợi ý {len(picked)} ảnh, trải đều các đoạn ghi (seed {seed}).")
    print("Xem ảnh trong data/pool/images. Được đổi ảnh trong selections/round0.txt, ghi lý do vào REPORT.md.")


def load_prelabels(batch, names):
    filename = f"prelabels/{batch}.xml"
    path = ROOT / filename
    recovery = "Chạy lại al.py unpack với ZIP kết quả của vòng trước."
    if not path.is_file():
        raise LabError(f"Thiếu {filename}. {recovery}")
    try:
        labels = load_labels(path)
    except LabError:
        raise LabError(f"{filename} không phải XML hợp lệ. {recovery}") from None
    if set(labels) != set(names):
        raise LabError(f"{filename} không khớp danh sách ảnh trong selections/{batch}.txt. {recovery}")
    return labels


def make_batch(batch):
    names = batch_names(batch)
    saved = ROOT / "labels" / f"{batch}.xml"
    boxes = {}
    # Dùng nhãn gợi ý nếu có (prelabels/<batch>.xml). Với test và round0, nếu chưa có
    # file này thì trang gán nhãn vẫn mở bình thường, chỉ không có box gợi ý.
    if (ROOT / "prelabels" / f"{batch}.xml").is_file():
        boxes = load_prelabels(batch, names)
    imported = read_xml(saved) if saved.is_file() else {}
    boxes.update({name: saved_boxes for name, (_, saved_boxes) in imported.items()})
    reviewed = {name for name, (done, _) in imported.items() if done}

    payload = []
    for name in names:
        frame = {
            "name": name, "width": WIDTH, "height": HEIGHT,
            "image": "data:image/jpeg;base64," + base64.b64encode(image_path(name).read_bytes()).decode(),
            "boxes": [dict(zip(("label", "x1", "y1", "x2", "y2"), box[:5])) for box in boxes.get(name, [])],
        }
        if name in reviewed:
            frame["reviewed"] = True
        payload.append(frame)
    template = (ROOT / "tools/editor.html").read_text(encoding="utf-8")
    data = json.dumps({"batch": batch, "classes": CLASSES, "frames": payload}).replace("</", "<\\/")
    out = ROOT / "out/label" / f"{batch}.html"
    write_text(out, template.replace(SLOT, data))
    print(f"Mở {out.relative_to(ROOT)} bằng trình duyệt ({len(names)} ảnh).")
    print("Gán xong bấm 'Tải XML', rồi chạy: al.py import", batch, "<đường dẫn XML>")


def import_labels(batch, source, partial):
    names = batch_names(batch)
    if batch == "test" and any((ROOT / "results").glob("*/metrics.json")):
        raise LabError("Đã có kết quả model nên không được sửa test nữa.")
    images = read_xml(source)
    if set(images) - set(names):
        raise LabError("XML có ảnh ngoài lô. Chọn đúng tệp của lô này.")
    done = [n for n in names if n in images and images[n][0]]
    missing = [n for n in names if n not in done]
    if missing and (batch == "test" or not partial):
        extra = "" if batch == "test" else " Hết giờ thì thêm --partial."
        raise LabError(f"Còn {len(missing)} ảnh chưa đánh dấu Đã duyệt, đầu tiên là {missing[0]}.{extra}")
    if not done:
        raise LabError("Chưa có ảnh nào được đánh dấu Đã duyệt.")
    errors = [f"{n}: {e}" for n in done for e in box_errors(images[n][1])]
    if errors:
        raise LabError("Sửa các lỗi sau rồi tải lại XML:\n  " + "\n  ".join(errors))
    labels = {n: images[n][1] for n in done}
    if batch == "test" and not any(labels.values()):
        raise LabError("Bộ test cần ít nhất một box hợp lệ trong 30 ảnh. Kiểm tra lại nhãn.")
    label_name = f"labels/{batch}.xml"
    outputs = {label_name: xml_text(labels)}
    stats = None
    if batch not in ("test", "round0"):
        stats = edit_stats(load_prelabels(batch, names), labels)
        outputs[f"labels/{batch}.edits.json"] = json.dumps(stats, indent=2) + "\n"

    out = ROOT / "out"
    out.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=out, prefix="import-") as temp:
        stage = Path(temp)
        for name, content in outputs.items():
            write_text(stage / name, content)
        names_to_install = list(outputs)
        if batch == "test":
            seal = "labels/test.sha256"
            write_text(stage / seal, file_sha256(stage / label_name) + "\n")
            names_to_install.append(seal)
        install_staged_files(stage, names_to_install)

    counts = {c: sum(b.label == c for bs in labels.values() for b in bs) for c in CLASSES}
    print(f"Đã lưu labels/{batch}.xml: {len(done)} ảnh, " + ", ".join(f"{k} {v}" for k, v in counts.items()))
    if batch == "test":
        print("Test đã chốt. Commit labels/test.xml và labels/test.sha256 NGAY, trước khi train.")
    if stats is not None:
        print("So với pre-label: giữ nguyên {kept}, chỉnh {adjusted}, đổi lớp {relabeled}, "
              "thêm {added}, xóa {deleted}.".format(**stats))


def edit_stats(before, after):
    stats = dict.fromkeys(("kept", "adjusted", "relabeled", "added", "deleted"), 0)
    for name, boxes in after.items():
        old = list(before.get(name, []))
        for box in boxes:
            best = max(old, key=lambda o: iou(box, o), default=None)
            if best is None or iou(box, best) < 0.5:
                stats["added"] += 1
                continue
            old.remove(best)
            if box.label != best.label:
                stats["relabeled"] += 1
            elif max(abs(a - b) for a, b in zip(box[1:5], best[1:5])) <= 1:
                stats["kept"] += 1
            else:
                stats["adjusted"] += 1
        stats["deleted"] += len(old)
    return stats


def unpack(source, expected_round=None):
    with zipfile.ZipFile(source) as archive:
        entries = [item.filename for item in archive.infolist() if not item.is_dir()]
        phases = {PurePosixPath(name).parts[1] for name in entries
                  if name.startswith("results/") and len(PurePosixPath(name).parts) >= 3}
        rounds = phases & set(ROUNDS)
        if len(rounds) != 1:
            raise LabError("ZIP cần chứa kết quả của đúng một vòng train.")
        round_name = rounds.pop()
        if expected_round and round_name != expected_round:
            raise LabError(f"ZIP thuộc {round_name}. Bạn đang cần ZIP của {expected_round}.")

        next_round = ROUNDS[ROUNDS.index(round_name) + 1] if round_name != ROUNDS[-1] else None
        evaluated = ("baseline", round_name) if round_name == "round0" else (round_name,)
        required = [f"results/{phase}/{name}" for phase in evaluated for name in EVALUATION_FILES]
        required.append(f"results/{round_name}/model.pt")
        if next_round:
            required += [f"results/{round_name}/scores.csv", f"selections/{next_round}.txt",
                         f"prelabels/{next_round}.xml"]
        missing = sorted(set(required) - set(entries))
        if missing:
            raise LabError("ZIP thiếu tệp: " + ", ".join(missing))
        if len(entries) != len(required) or set(entries) != set(required):
            raise LabError("ZIP chứa tệp ngoài cấu trúc kết quả hoặc có tên tệp trùng.")

        out = ROOT / "out"
        out.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=out, prefix="unpack-") as temp:
            stage = Path(temp)
            for name in required:
                path = stage / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(archive.read(name))
            validate_archive(stage, evaluated, round_name, next_round)
            install_staged_files(stage, required)
    print(f"Đã giải nén {len(required)} tệp của {round_name} vào results/, selections/, prelabels/.")


def validate_archive(stage, evaluated, round_name, next_round):
    test_names = set(split_names("test"))
    digest = frozen_test()[1] if (ROOT / "labels/test.sha256").exists() else None
    for phase in evaluated:
        folder = stage / "results" / phase
        metrics_path = folder / "metrics.json"
        metrics = read_metrics(metrics_path, len(test_names), digest)
        check_training_labels(metrics_path, metrics, ROOT / "labels")
        digest = metrics["test_sha256"]
        check_predictions(folder / "test_predictions.csv", test_names)
        check_preview(folder / "preview.jpg")
    model = stage / "results" / round_name / "model.pt"
    check_model(model)
    check_model_digest(model, metrics)
    if next_round:
        selection = read_ids(stage / "selections" / f"{next_round}.txt")
        scores = stage / "results" / round_name / "scores.csv"
        _, picked = read_scores(scores, set(split_names("pool")), next_round)
        prelabels = load_labels(stage / "prelabels" / f"{next_round}.xml")
        if len(selection) != len(picked) or set(selection) != picked or set(prelabels) != picked:
            raise LabError(f"ZIP: điểm bất định, danh sách chọn và pre-label của {next_round} không khớp.")
        check_selection(next_round, selection)


def install_staged_files(stage, names):
    targets = [ROOT / name for name in names]
    for target in targets:
        if target.resolve() != target or (target.exists() and not target.is_file()):
            raise LabError(f"Không thể ghi {target.relative_to(ROOT).as_posix()}.")
        target.parent.mkdir(parents=True, exist_ok=True)
    previous = stage / "previous"
    previous.mkdir()
    installed = []
    try:
        for index, (name, target) in enumerate(zip(names, targets)):
            backup = previous / str(index)
            if target.exists():
                shutil.copy2(target, backup)
            (stage / name).replace(target)
            installed.append((target, backup))
    except OSError:
        for target, backup in reversed(installed):
            if backup.exists():
                backup.replace(target)
            else:
                target.unlink()
        raise


def check_model_digest(model, metrics):
    expected = metrics.get("model_sha256")
    if expected is not None and file_sha256(model) != expected:
        raise LabError(f"{model.name}: không khớp model được ghi trong metrics.json.")


def fmt(value):
    return "–" if value is None else f"{value:.3f}"


def summary_table(rows):
    lines = ["| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, m in rows:
        values = [m["map50"], m["precision"], m["recall"], m["f1"], *(m["classes"][c]["ap50"] for c in CLASSES)]
        lines.append(f"| {name} | {m['train_images']} | " + " | ".join(map(fmt, values)) + " |")
    return "\n".join(lines) + "\n"


def summary():
    rows = []
    for name in ("baseline", *ROUNDS):
        path = ROOT / "results" / name / "metrics.json"
        if path.is_file():
            rows.append((name, read_metrics(path, TEST_SIZE)))
    if not rows:
        raise LabError("Chưa có kết quả trong results/.")
    table = summary_table(rows)
    write_text(ROOT / "results/summary.md", table)
    print(table)


def check_edits(batch, done):
    stats_path = ROOT / "labels" / f"{batch}.edits.json"
    try:
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise LabError(f"{stats_path.name}: thiếu tệp hoặc JSON không hợp lệ.") from None
    before = load_labels(ROOT / "prelabels" / f"{batch}.xml")
    if (not isinstance(stats, dict) or any(type(value) is not int for value in stats.values())
            or stats != edit_stats(before, done)):
        raise LabError(f"{stats_path.name}: số liệu không khớp nhãn trước và sau khi sửa.")


def check_data_files(test_names, pool):
    reference = "tools/frame_hashes.json"
    try:
        hashes = json.loads((ROOT / reference).read_text(encoding="utf-8"))
        if not isinstance(hashes, dict):
            raise ValueError("Expected a checksum mapping")
    except (OSError, ValueError):
        raise LabError(f"{reference} không đọc được. Khôi phục tệp từ repo gốc.") from None

    images = {f"data/{split}/images/{name}" for split, names in (("test", test_names), ("pool", pool))
              for name in names}
    if images != hashes.keys():
        yield f"data/frames.csv và {reference} không khớp danh sách ảnh. Khôi phục cả hai tệp từ repo gốc."
    for name in sorted(images & hashes.keys()):
        path = ROOT / name
        if not path.is_file():
            yield f"Thiếu {name}. Khôi phục tệp từ repo gốc."
        elif file_sha256(path) != hashes[name]:
            yield f"{name} không khớp ảnh gốc. Khôi phục tệp từ repo gốc."

    for name in ("data/ATTRIBUTION.md", "data/LICENSE-UDACITY.txt"):
        path = ROOT / name
        if not path.is_file():
            yield f"Thiếu {name}. Khôi phục tệp từ repo gốc."
        elif not path.read_text(encoding="utf-8-sig").strip():
            yield f"{name} đang trống. Khôi phục tệp từ repo gốc."


def check():
    problems = []

    def verify(action, *args):
        try:
            return action(*args)
        except LabError as error:
            problems.append(str(error))
            return None

    frames = load_frames()
    test_names = {name for name, (_, _, split) in frames.items() if split == "test"}
    pool = set(frames) - test_names
    problems.extend(check_data_files(test_names, pool))
    test = verify(frozen_test)
    digest = test[1] if test else None

    all_labels = set()
    labels_by_phase = {"baseline": set()}
    phases = ["baseline"]
    for batch in ROUNDS:
        labels = ROOT / "labels" / f"{batch}.xml"
        metrics_path = ROOT / "results" / batch / "metrics.json"
        if batch == ROUNDS[-1] and not labels.exists() and not metrics_path.exists():
            continue
        phases.append(batch)
        if not labels.is_file():
            problems.append(f"Thiếu labels/{batch}.xml.")
            continue
        selection = verify(batch_names, batch)
        done = verify(load_labels, labels)
        if selection is None or done is None:
            continue
        if len(selection) > BUDGET[batch] or (batch == "round0" and len(selection) != BUDGET[batch]):
            target = f"đúng {BUDGET[batch]}" if batch == "round0" else f"tối đa {BUDGET[batch]}"
            problems.append(f"selections/{batch}.txt cần {target} ảnh.")
        if set(done) - set(selection):
            problems.append(f"labels/{batch}.xml có ảnh ngoài danh sách đã chọn.")
        if not done:
            problems.append(f"labels/{batch}.xml chưa có ảnh đã duyệt.")
        if len(done) < len(selection):
            print(f"Lưu ý: {batch} đã gán {len(done)}/{len(selection)} ảnh được chọn. Ghi lý do vào REPORT.md.")
        for name, boxes in done.items():
            problems.extend(f"labels/{batch}.xml · {name}: {e}" for e in box_errors(boxes))
        if batch != "round0":
            verify(check_edits, batch, done)
        all_labels.update(done)
        labels_by_phase[batch] = set(all_labels)

    last_metrics = None
    summary_rows = []
    for phase in phases:
        folder = ROOT / "results" / phase
        if not folder.is_dir():
            problems.append(f"Thiếu results/{phase}/.")
            continue
        metrics_path = folder / "metrics.json"
        metrics = verify(read_metrics, metrics_path, len(test_names), digest)
        if metrics is not None:
            summary_rows.append((phase, metrics))
            verify(check_training_labels, metrics_path, metrics, ROOT / "labels")
        phase_labels = labels_by_phase.get(phase)
        if metrics is not None and phase_labels is not None and metrics["train_images"] != len(phase_labels):
            problems.append(f"results/{phase}/metrics.json: số ảnh train không khớp nhãn đã nộp.")
        verify(check_predictions, folder / "test_predictions.csv", test_names)
        verify(check_preview, folder / "preview.jpg")
        if phase != "baseline" and phase != ROUNDS[-1]:
            next_round = ROUNDS[ROUNDS.index(phase) + 1]
            scores = verify(read_scores, folder / "scores.csv", pool, next_round)
            if scores is not None and phase_labels is not None and scores[0] != pool - phase_labels:
                problems.append(f"results/{phase}/scores.csv: danh sách ảnh chưa gán không khớp.")
            selection_path = ROOT / "selections" / f"{next_round}.txt"
            prelabel_path = ROOT / "prelabels" / f"{next_round}.xml"
            if selection_path.is_file() and prelabel_path.is_file():
                selection = set(read_ids(selection_path))
                prelabels = verify(load_labels, prelabel_path)
                if (scores and scores[1] != selection) or (prelabels is not None and set(prelabels) != selection):
                    problems.append(f"{phase}: scores.csv không khớp danh sách chọn hoặc pre-label của {next_round}.")
            else:
                problems.append(f"{phase}: thiếu danh sách chọn hoặc pre-label của {next_round}.")
        if phase == phases[-1]:
            last_metrics = metrics

    for name in ("REPORT.md", "results/summary.md"):
        path = ROOT / name
        content = path.read_text(encoding="utf-8-sig").strip() if path.is_file() else ""
        if not content:
            problems.append(f"Thiếu {name} hoặc tệp đang trống.")
        elif name == "REPORT.md" and ("…" in content or not all(
            any(line.startswith(f"## {i}.") for line in content.splitlines()) for i in range(1, 6)
        )):
            problems.append("REPORT.md cần giữ đủ 5 đề mục và thay các dấu … bằng nội dung.")
        elif name == "results/summary.md" and len(summary_rows) == len(phases):
            if content != summary_table(summary_rows).strip():
                problems.append("results/summary.md chưa khớp kết quả hiện tại. Chạy lại tools/al.py summary.")
    model = ROOT / "models/final.pt"
    verify(check_model, model)
    if last_metrics and model.is_file():
        verify(check_model_digest, model, last_metrics)
    if problems:
        raise LabError("Còn thiếu hoặc sai:\n  - " + "\n  - ".join(problems))
    print("Đạt. Commit, push, rồi nộp URL repo theo SUBMISSION.md.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    init = sub.add_parser("init", help="Gợi ý ảnh cho vòng 0")
    init.add_argument("--n", type=int, default=BUDGET["round0"])
    init.add_argument("--seed", type=int, required=True, help="Số bất kỳ do bạn chọn")
    init.add_argument("--force", action="store_true")
    sub.add_parser("batch", help="Tạo trang gán nhãn").add_argument("name", choices=BATCHES)
    load = sub.add_parser("import", help="Nhập XML đã gán")
    load.add_argument("name", choices=BATCHES)
    load.add_argument("xml", type=Path)
    load.add_argument("--partial", action="store_true")
    receive = sub.add_parser("unpack", help="Nhận ZIP kết quả từ Colab")
    receive.add_argument("zip", type=Path)
    receive.add_argument("--round", choices=ROUNDS, help="Vòng bạn muốn nhận kết quả")
    sub.add_parser("summary", help="Bảng so sánh các vòng")
    sub.add_parser("check", help="Kiểm trước khi nộp")
    args = parser.parse_args()
    try:
        if args.command == "init":
            init_round0(args.n, args.seed, args.force)
        elif args.command == "batch":
            make_batch(args.name)
        elif args.command == "import":
            import_labels(args.name, args.xml.expanduser(), args.partial)
        elif args.command == "unpack":
            unpack(args.zip.expanduser(), args.round)
        elif args.command == "summary":
            summary()
        else:
            check()
    except LabError as error:
        sys.exit(f"Lỗi. {error}")
    except (OSError, UnicodeError, zipfile.BadZipFile) as error:
        sys.exit(f"Lỗi. Không đọc được tệp: {error}")


if __name__ == "__main__":
    main()
