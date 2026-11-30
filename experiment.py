"""Mine candidate images first, then verify the locked lists with COCO labels."""
import argparse
from collections import defaultdict
import csv
from hashlib import sha256
from html import escape
import json
import platform
from pathlib import Path
import random

from PIL import Image
import torch
import torchvision
from torchvision.models.detection import SSDLite320_MobileNet_V3_Large_Weights, ssdlite320_mobilenet_v3_large
from torchvision.ops import box_iou, nms

from prepare import MANIFEST, ROOT, SEED, coco_json

EVIDENCE = ROOT / "evidence"
K = 20
SMALL_PX = 32
FULL_SCORE = 0.30
TILE_SCORE = 0.20
IOU = 0.50
TILE_FRACTION = 0.625
WEIGHTS = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
PERSON = WEIGHTS.meta["categories"].index("person")


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def manifest_rows():
    with MANIFEST.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def image_path(data, sample_id):
    return data / "images" / f"{int(sample_id):012}.jpg"


def save_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def tile_bounds(width, height):
    tile_width, tile_height = round(TILE_FRACTION * width), round(TILE_FRACTION * height)
    return [(x, y, x + tile_width, y + tile_height)
            for y in (0, height - tile_height) for x in (0, width - tile_width)]


def predict(model, image):
    bounds = tile_bounds(*image.size)
    tiles = [image.crop(box) for box in bounds]
    offsets = [(x, y) for x, y, _, _ in bounds]
    transform = WEIGHTS.transforms()
    results = model([transform(view) for view in [image, *tiles]])
    full, tile_boxes, tile_scores = None, [], []
    for index, (result, (x, y)) in enumerate(zip(results, [(0, 0), *offsets])):
        threshold = FULL_SCORE if index == 0 else TILE_SCORE
        keep = (result["labels"] == PERSON) & (result["scores"] >= threshold)
        boxes = result["boxes"][keep] + torch.tensor([x, y, x, y])
        scores = result["scores"][keep]
        if index == 0:
            full = boxes, scores
        else:
            tile_boxes.append(boxes)
            tile_scores.append(scores)
    boxes, scores = torch.cat(tile_boxes), torch.cat(tile_scores)
    keep = nms(boxes, scores, IOU)
    boxes, scores = boxes[keep], scores[keep]
    full_boxes, full_scores = full
    overlap = box_iou(boxes, full_boxes).amax(dim=1) if len(full_boxes) else torch.zeros(len(boxes))
    candidates = ((boxes[:, 3] - boxes[:, 1]) < SMALL_PX) & (overlap < IOU)
    suspects = boxes[candidates]
    confidence = scores[candidates]
    return {
        "full_boxes": full_boxes.tolist(),
        "full_scores": full_scores.tolist(),
        "suspects": suspects.tolist(),
        "suspect_scores": confidence.tolist(),
        "score": max(confidence.tolist(), default=0.0),
    }


def rank(data):
    torch.set_num_threads(4)
    torch.hub.set_dir(str(data.resolve() / "torch"))
    model = ssdlite320_mobilenet_v3_large(weights=WEIGHTS).eval()
    rows = manifest_rows()
    pool = sorted(row["sample_id"] for row in rows if row["role"] == "pool")
    if len(pool) < K or len(set(pool)) != len(pool):
        raise ValueError("Pool must contain at least K distinct image IDs")
    predictions = {}
    for index, row in enumerate(rows, 1):
        sample_id = row["sample_id"]
        path = image_path(data, sample_id)
        if sha256(path.read_bytes()).hexdigest() != row["checksum"]:
            raise ValueError(f"Checksum mismatch for image {sample_id}")
        with Image.open(path) as image, torch.inference_mode():
            predictions[sample_id] = predict(model, image.convert("RGB"))
        if index % 20 == 0:
            print(f"Inference {index}/{len(rows)}", flush=True)

    # Use the same fixed random permutation to break equal scores, including zero scores.
    order = random.Random(SEED).sample(pool, len(pool))
    proposed = sorted(order, key=lambda sample_id: -predictions[sample_id]["score"])
    selection = {"baseline": order[:K], "proposed": proposed[:K]}
    write_json(data / "predictions.json", predictions)
    write_json(EVIDENCE / "locked_selection.json", selection)
    print(f"Locked {K} images per method before verification.", flush=True)


def verify_image(labels, prediction):
    boxes, heights = [], []
    for item in labels:
        x, y, width, height = item["bbox"]
        if width > 0 and height > 0:
            boxes.append([x, y, x + width, y + height])
            heights.append(height)
    truth = torch.tensor(boxes).reshape(-1, 4)
    detected = torch.tensor(prediction["full_boxes"]).reshape(-1, 4)
    overlap = box_iou(detected, truth)
    matched = set()
    for index in sorted(range(len(detected)), key=lambda index: -prediction["full_scores"][index]):
        available = [j for j in range(len(truth)) if j not in matched and overlap[index, j] >= IOU]
        if available:
            matched.add(max(available, key=lambda j: overlap[index, j].item()))
    return {
        "small_count": sum(height < SMALL_PX for height in heights),
        "missed_boxes": [box for j, (box, height) in enumerate(zip(boxes, heights))
                         if height < SMALL_PX and j not in matched],
    }


def case_svg(description, view, background, layers):
    x, y, width, height = view
    rectangles = []
    for boxes, css_class in layers:
        for x1, y1, x2, y2 in boxes:
            rectangles.append(
                f'<rect x="{x1:.2f}" y="{y1:.2f}" width="{x2-x1:.2f}" height="{y2-y1:.2f}" '
                f'class="{css_class}" vector-effect="non-scaling-stroke"/>'
            )
    return (
        f'<svg viewBox="{x} {y} {width} {height}" role="img" aria-label="{description}">'
        + background + "".join(rectangles) + "</svg>"
    )


def image_background(width, height, uri):
    if uri:
        return f'<image href="{escape(uri, quote=True)}" width="{width}" height="{height}"/>'
    return f'<rect width="{width}" height="{height}" fill="#e8edf3"/>'


def case_card(key, rank, image, row, result, prediction, uri=None, walkthrough=False):
    width, height = image["width"], image["height"]
    view = (0, 0, width, height)
    background = image_background(width, height, uri)
    missed = result["missed_boxes"]
    suspects = prediction["suspects"]
    full = prediction["full_boxes"]
    if rank and missed:
        verdict, badge = "Chọn đúng ảnh có lỗi", "hit"
    elif rank:
        verdict, badge = "Chọn ảnh nhưng COCO không xác nhận lỗi", "false-hit"
    else:
        verdict, badge = "Có lỗi và nằm ngoài top 20" if missed else "Nằm ngoài top 20", "skipped"
    place = f"Hạng {rank}/{K} trong danh sách đề xuất" if rank else "Ngoài danh sách đề xuất"
    if suspects:
        score = f'{prediction["score"]:.3f}'.replace(".", ",")
        signal = f"{len(suspects)} dự đoán người nhỏ từ vùng cắt. Điểm ưu tiên cao nhất {score}."
    else:
        signal = "Không có dự đoán từ vùng cắt đủ điều kiện. Điểm ưu tiên bằng 0."
    originals = f"{len(full)} dự đoán người đạt ngưỡng trên ảnh nguyên."
    check = (
        f"Đối chiếu COCO xác nhận {len(missed)} người nhỏ bị bỏ sót."
        if missed else "Đối chiếu COCO không xác nhận ca bỏ sót người nhỏ nào."
    )
    left = case_svg("Các dự đoán dùng để ưu tiên ảnh", view, background, [(suspects, "signal")])
    right = case_svg("Những người nhỏ bị bỏ sót theo nhãn COCO", view, background,
                     [(full, "detected"), (missed, "missed")])
    zooms = []
    for box in missed[:3]:
        x1, y1, x2, y2 = box
        span = min(width, height, max(52, 2.3 * max(x2 - x1, y2 - y1)))
        left_edge = max(0, min((x1 + x2 - span) / 2, width - span))
        top_edge = max(0, min((y1 + y2 - span) / 2, height - span))
        enlarged = case_svg("Vùng phóng to quanh nhãn COCO", (left_edge, top_edge, span, span),
                            background, [([box], "missed")])
        zooms.append(f"<figure>{enlarged}<figcaption>{y2-y1:.1f} px</figcaption></figure>")
    zoom_panel = ""
    if zooms:
        zoom_panel = '<div class="zoom"><span>Phóng to khung đỏ</span>' + "".join(zooms) + "</div>"
    source = escape(row["source_url"], quote=True)
    heading = f'<h2 class="{badge}">{verdict}</h2>'
    explanation = ""
    if walkthrough:
        heading = f'<h2>4. Mở nhãn COCO sau khi chọn ảnh</h2><p class="{badge}"><strong>{verdict}</strong></p>'
    if walkthrough and key == "176037":
        explanation = (
            '<p class="case-note">Nét xanh trên quảng cáo xe buýt là ví dụ mô hình đoán nhầm. '
            'Tấm ảnh vẫn được tính là chọn đúng vì hai khung đỏ bên phải xe xác nhận '
            'có người nhỏ mà SSDlite bỏ sót khi chạy trên ảnh nguyên.</p>'
        )
    return f"""
<section class="case" id="ca-{key}">
  {heading}
  <p class="meta">COCO {key} · {place} · <a href="{source}">Ảnh nguồn trên Flickr</a></p>
  <div class="comparison">
    <figure>
      <figcaption>
        <h3>Vì sao ảnh được chọn?</h3>
        <p><span class="key signal-key">Nét đứt xanh</span> là dự đoán từ vùng cắt.</p>
        <p>{signal}</p>
      </figcaption>
      {left}
    </figure>
    <figure>
      <figcaption>
        <h3>Ảnh có lỗi thật theo nhãn COCO?</h3>
        <p><span class="key missed-key">Khung đỏ</span> là người nhỏ bị bỏ sót.</p>
        <p>{check} {originals}</p>
      </figcaption>
      {right}
      {zoom_panel}
    </figure>
  </div>
  {explanation}
</section>"""


def walkthrough_start(key, image, prediction, uri):
    width, height = image["width"], image["height"]
    background = image_background(width, height, uri)
    original = case_svg("Ảnh COCO gốc, chưa vẽ khung", (0, 0, width, height), background, [])
    tiles = []
    positions = ("Trên trái", "Trên phải", "Dưới trái", "Dưới phải")
    for position, (x1, y1, x2, y2) in zip(positions, tile_bounds(width, height)):
        crop = case_svg(f"Vùng cắt {position.lower()} của ảnh gốc",
                        (x1, y1, x2 - x1, y2 - y1), background, [])
        tiles.append(f"<figure>{crop}<figcaption>{position}</figcaption></figure>")
    title = "Ví dụ với ảnh xe buýt" if key == "176037" else "Ví dụ với một ảnh ứng viên"
    return f"""
<section class="case walkthrough" id="vi-du">
  <h2>{title}</h2>
  <div class="comparison walkthrough-grid">
    <div>
      <h3>1. Bắt đầu từ ảnh gốc</h3>
      <p>Đây là ảnh COCO {key}, trước khi vẽ bất kỳ khung nào.</p>
      <figure>{original}</figure>
      <h3>2. Chạy SSDlite trên cả ảnh</h3>
      <p>Mô hình trả về <strong>{len(prediction["full_boxes"])} dự đoán người đạt ngưỡng</strong>.
      Đầu ra này chưa cho biết mô hình đã bỏ sót ai.</p>
    </div>
    <div>
      <h3>3. Chạy cùng mô hình trên bốn vùng cắt</h3>
      <p>Bốn vùng lấy từ ảnh gốc ở bước 1 và có phần chồng lên nhau.
      Những dự đoán người nhỏ mới xuất hiện sẽ được quy về vị trí trên ảnh gốc.</p>
      <div class="tiles">{"".join(tiles)}</div>
      <p><strong>{len(prediction["suspects"])} dự đoán</strong> đủ điều kiện làm tín hiệu.
      Chương trình dùng tín hiệu này để ưu tiên ảnh. Nét đứt xanh ở bước 4 cho thấy vị trí của chúng.</p>
    </div>
  </div>
</section>"""


def demo_outcome(summary):
    baseline, proposed = summary["baseline"], summary["proposed"]
    difference = summary["difference_percentage_points"]
    return f"""
<section class="case outcome" id="ket-qua">
  <h2>Trả lời câu hỏi đề A</h2>
  <p>Chọn từ cùng kho {summary["pool_images"]} ảnh, mỗi cách lấy {baseline["k"]} ảnh để kiểm tra.
  Hai danh sách được chốt trước khi đối chiếu nhãn COCO.</p>
  <div class="comparison">
    <div class="metric baseline">
      <span>Chọn ngẫu nhiên</span>
      <strong>{baseline["hits"]}/{baseline["k"]} ảnh có lỗi</strong>
      <div class="meter" aria-hidden="true"><span style="width:{baseline["precision_at_k"]:.0%}"></span></div>
      <span>{baseline["precision_at_k"]:.0%} ảnh kiểm tra</span>
    </div>
    <div class="metric proposed">
      <span>Ưu tiên bằng tín hiệu từ vùng cắt</span>
      <strong>{proposed["hits"]}/{proposed["k"]} ảnh có lỗi</strong>
      <div class="meter" aria-hidden="true"><span style="width:{proposed["precision_at_k"]:.0%}"></span></div>
      <span>{proposed["precision_at_k"]:.0%} ảnh kiểm tra</span>
    </div>
  </div>
  <p>Chênh {difference:+g} điểm phần trăm. Kết quả đo hiệu quả chọn ảnh cần kiểm tra trên lần thử này.</p>
</section>"""


def write_case_pages(data, images, manifest, results, predictions, proposed, cases, summary):
    header = """<!doctype html>
<html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Đề A – Ảnh minh họa</title>
<style>
:root {
  color-scheme: light;
  --ink: #172a38;
  --muted: #435b67;
  --line: #dce8e8;
  --teal: #086356;
  --blue: #1553a0;
  --red: #a32a32;
  --paper: #fff;
  --radius: 18px;
}
* {box-sizing: border-box}
html {scroll-behavior: smooth}
body {
  margin: 0;
  color: var(--ink);
  background: radial-gradient(ellipse at top left,#def8ee 0%,transparent 32rem),
              linear-gradient(145deg,#f7fffc,#f6fbff 62%,#fffdf4);
  font: 16px/1.55 system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;
}
main {max-width: 1190px; margin: auto; padding: clamp(16px,4vw,42px)}
h1,h2,h3,p,figure {margin: 0}
h1 {max-width: 33ch; font-size: clamp(1.55rem,3.2vw,2.5rem); line-height: 1.18}
h2 {font-size: clamp(1.18rem,2.1vw,1.42rem); line-height: 1.3}
h3 {font-size: 1rem; line-height: 1.35}
header {
  background: linear-gradient(122deg,#fff 12%,#effbf6 65%,#e5f4ff);
  border: 1px solid #d3ebe6;
  border-radius: 24px;
  padding: clamp(20px,4.3vw,42px);
  box-shadow: 0 14px 40px #15564b14;
}
header p {max-width: 76ch; margin-top: 9px; color: var(--muted)}
header h2 {color: var(--teal); margin-top: 18px}
nav {display: flex; gap: 9px; flex-wrap: wrap; margin-top: 18px}
nav a {
  border: 1px solid #b1d7cc;
  border-radius: 999px;
  padding: 8px 14px;
  background: white;
  color: var(--teal);
  font-size: .92rem;
  font-weight: 700;
  text-decoration: none;
  transition: background .18s ease,box-shadow .18s ease,transform .18s ease;
}
nav a:first-child {background: var(--teal); color: white; border-color: var(--teal)}
nav a:hover {box-shadow: 0 4px 14px #0b5f4930; transform: translateY(-2px)}
a {color: var(--blue); text-underline-offset: 3px}
a:focus-visible {outline: 2px solid var(--blue); outline-offset: 4px}
.case {
  margin: 21px 0;
  padding: clamp(15px,2.6vw,26px);
  background: var(--paper);
  border: 1px solid var(--line);
  border-radius: var(--radius);
  box-shadow: 0 8px 26px #24424c0a;
}
.case:target {border-color: #57ae96; box-shadow: 0 8px 28px #087a5324}
.walkthrough-grid {margin-top: 14px}
.walkthrough h3 {margin-bottom: 4px; color: var(--teal)}
.walkthrough p {margin-bottom: 9px; color: var(--muted)}
.walkthrough figure {margin-bottom: 12px; border: 1px solid var(--line); border-radius: 11px; overflow: hidden}
.tiles {display: grid; grid-template-columns: repeat(2,minmax(0,1fr)); gap: 9px}
.tiles figcaption {padding: 3px 9px; font-size: .85rem}
.case-note {
  margin-top: 13px;
  border-left: 3px solid #e4ad43;
  border-radius: 6px;
  padding: 9px 13px;
  background: #fff8e7;
}
.outcome {background: linear-gradient(140deg,#fff,#f2fff8)}
.outcome p {margin-top: 8px}
.outcome .comparison {margin-top: 14px}
.metric {
  --tint: #edf5ff;
  --bar: #3676bd;
  padding: 15px;
  border-radius: 13px;
  color: #245282;
  background: var(--tint);
}
.metric.proposed {--tint: #def8eb; --bar: #1a9a70; color: #165c47}
.metric strong {display: block; font-size: clamp(1.13rem,2vw,1.42rem)}
.metric span:last-child {font-size: .88rem}
.meter {height: 8px; margin: 7px 0 4px; border-radius: 12px; background: #fff; overflow: hidden}
.meter span {display: block; height: 100%; border-radius: inherit; background: var(--bar)}
.hit {color: var(--teal)}
.false-hit {color: var(--red)}
.skipped {color: #69497f}
.meta {color: var(--muted); font-size: .88rem; margin: 5px 0 15px}
.comparison {display: grid; grid-template-columns: repeat(2,minmax(0,1fr)); gap: 16px; align-items: start}
figure {min-width: 0}
.comparison>figure {
  display: grid;
  grid-template-rows: subgrid;
  grid-row: span 3;
  border: 1px solid var(--line);
  border-radius: 12px;
  overflow: hidden;
}
figcaption {padding: 10px 12px; background: #f2f8ff}
.comparison>figure:nth-of-type(2)>figcaption {background: #fff2f0}
figcaption h3 {margin-bottom: 4px}
figcaption p {font-size: .91rem}
figcaption p+p {margin-top: 3px}
svg {display: block; width: 100%; height: auto; fill: none}
.signal {stroke: #2687ff; stroke-width: 2.5; stroke-dasharray: 5 3}
.detected {stroke: #32cd82; stroke-width: 2.5}
.missed {stroke: #ff4338; stroke-width: 3}
.key {font-weight: 750}
.signal-key {color: var(--blue)}
.missed-key {color: var(--red)}
.zoom {display: flex; align-items: center; gap: 8px; flex-wrap: wrap; padding: 8px 12px}
.zoom span,.zoom figcaption {font-size: .86rem}
.zoom figure {width: clamp(60px,8vw,96px); transition: transform .18s ease}
.zoom figure:hover {transform: scale(1.08)}
.zoom figcaption {text-align: center; padding: 2px}
footer {font-size: .86rem; color: var(--muted)}
@media (max-width: 740px) {
  .comparison {grid-template-columns: 1fr}
  .comparison>figure {display: block}
}
@media (prefers-reduced-motion: reduce) {
  html {scroll-behavior: auto}
  nav a,.zoom figure {transition: none}
  nav a:hover,.zoom figure:hover {transform: none}
}
</style></head><body><main>
<header>
<h1>Làm thế nào tìm ảnh có người nhỏ mà mô hình bỏ sót trong kho chưa gán nhãn?</h1>
<p>Đây là câu hỏi của đề A, slide 42. Ta có thể kiểm tra 20 ảnh trong kho. PoC giấu nhãn COCO khi
chọn ảnh để mô phỏng một kho chưa gán nhãn. Một ảnh có lỗi nếu SSDlite bỏ sót ít nhất một người có khung COCO cao dưới 32 px trên ảnh nguyên.</p>
<h2>Vì sao thử cắt ảnh?</h2>
<p>SSDlite đưa cả ảnh và từng vùng cắt về cùng kích thước đầu vào 320 × 320. Khi đưa vùng cắt vào,
người nhỏ chiếm nhiều pixel hơn và mô hình có thể nhận ra họ. PoC dùng tín hiệu mới này để ưu tiên
ảnh cần kiểm tra. <a href="https://arxiv.org/abs/2202.06934">Ý tưởng cắt ảnh trong nghiên cứu SAHI</a></p>
<nav aria-label="Đi nhanh"><a href="#vi-du">Xem ví dụ từng bước</a><a href="#ket-qua">Xem kết quả 20 ảnh</a></nav>
</header>
"""
    footer = """<footer>Xanh lá, nếu có, là dự đoán người trên ảnh nguyên.
Nhãn gốc của COCO Consortium, <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>.
Khung đỏ dùng nhãn đã lọc và chuyển sang tọa độ góc.</footer></main></body></html>"""
    if cases:
        first_case = next(iter(cases.values()))
        check_link = f'<a href="#ca-{first_case}">Xem bước kiểm chứng</a>'
        header = header.replace('<a href="#ket-qua">', check_link + '<a href="#ket-qua">')
    ranks = {key: rank for rank, key in enumerate(proposed, 1)}
    for page, local in ((EVIDENCE / "cases.html", False), (data / "local_preview.html", True)):
        cards = []
        for index, key in enumerate(cases.values()):
            uri = image_path(data, key).resolve().as_uri() if local else None
            if index == 0:
                cards.append(walkthrough_start(key, images[key], predictions[key], uri))
            cards.append(case_card(key, ranks.get(key), images[key], manifest[key], results[key],
                                   predictions[key], uri, walkthrough=index == 0))
            if index == 0:
                cards.append(demo_outcome(summary))
                cards.append("<h2>Hai ca để thấy giới hạn của cách chọn</h2>")
        note = "" if local else "<p>Bản sơ đồ. Chạy bước verify để xem trình tự trên ảnh cục bộ.</p>"
        html = header + note + "".join(cards) + footer
        page.write_text("\n".join(line.rstrip() for line in html.splitlines()) + "\n",
                        encoding="utf-8")


def verify(data):
    selection = json.loads((EVIDENCE / "locked_selection.json").read_text())
    predictions = json.loads((data / "predictions.json").read_text())
    manifest = {row["sample_id"]: row for row in manifest_rows()}
    pool = {key for key, row in manifest.items() if row["role"] == "pool"}
    if set(selection) != {"baseline", "proposed"} or any(
        len(ids) != K or len(set(ids)) != K or not set(ids) <= pool for ids in selection.values()
    ):
        raise ValueError("Invalid locked selection")
    coco = coco_json(data / "annotations.zip")
    person = next(category["id"] for category in coco["categories"] if category["name"] == "person")
    labels = defaultdict(list)
    for item in coco["annotations"]:
        if item["category_id"] == person and not item["iscrowd"]:
            labels[str(item["image_id"])].append(item)
    results = {key: verify_image(labels[key], predictions[key]) for key in manifest}
    summary = {}
    rows = []
    for method, ids in selection.items():
        count = sum(bool(results[key]["missed_boxes"]) for key in ids)
        summary[method] = {"hits": count, "k": K, "precision_at_k": count / K}
        for index, key in enumerate(ids, 1):
            rows.append({
                "method": method, "rank": index, "sample_id": key,
                "verified": str(bool(results[key]["missed_boxes"])).lower(),
                "reference": f"evidence/verification.json · {key}",
            })
    baseline, proposed = selection["baseline"], selection["proposed"]
    selected = dict.fromkeys([*proposed, *baseline])
    dev = [key for key, row in manifest.items() if row["role"] == "dev"]
    summary.update({
        "difference_percentage_points": (summary["proposed"]["hits"] - summary["baseline"]["hits"]) * 100 / K,
        "unique_reviewed_images": len(selected),
        "overlap_images": len(set(proposed) & set(baseline)),
        "dev_images": len(dev),
        "dev_target_images": sum(bool(results[key]["missed_boxes"]) for key in dev),
        "pool_images": len(pool),
        "pool_target_images": sum(bool(results[key]["missed_boxes"]) for key in pool),
        "pool_images_with_tile_signal": sum(predictions[key]["score"] > 0 for key in pool),
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "torchvision": torchvision.__version__, "device": "cpu"},
    })
    save_csv(EVIDENCE / "selected.csv", ["method", "rank", "sample_id", "verified", "reference"], rows)
    write_json(EVIDENCE / "results.json", summary)
    write_json(EVIDENCE / "verification.json", {
        key: {**results[key], **predictions[key]} for key in selected
    })
    images = {str(item["id"]): item for item in coco["images"]}
    cases = {}
    for name, ids in (
        ("Tìm đúng trong phương pháp đề xuất", [key for key in proposed if results[key]["missed_boxes"]]),
        ("Chọn nhầm trong phương pháp đề xuất", [key for key in proposed if not results[key]["missed_boxes"]]),
        ("Ca có lỗi nhưng nằm ngoài top 20 đề xuất",
         [key for key in sorted(pool - set(proposed)) if results[key]["missed_boxes"]]),
    ):
        if ids:
            cases[name] = ids[0]
    if len(cases) < 3:
        for key in selected:
            if key not in cases.values():
                cases[f"Ảnh đối chiếu {key}"] = key
            if len(cases) == 3:
                break
    write_case_pages(data, images, manifest, results, predictions, proposed, cases, summary)
    write_json(EVIDENCE / "cases.json", {title: {"sample_id": key, **results[key], **predictions[key]}
                                       for title, key in cases.items()})
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["rank", "verify"])
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    (rank if args.stage == "rank" else verify)(args.data)
