"""Prepare a COCO subset using image metadata and pixels only."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import random
from urllib.request import urlopen
from zipfile import ZipFile

from PIL import Image

ROOT = Path(__file__).resolve().parent
COCO = "https://s3.amazonaws.com/images.cocodataset.org"
VAL_JSON = "https://huggingface.co/datasets/merve/coco/resolve/main/annotations/instances_val2017.json"
LICENSE = "https://creativecommons.org/licenses/by/2.0/"
SEED = 16
N_DEV = 30
N_POOL = 110
MANIFEST = ROOT / "data_manifest.csv"


VAL_SHA256 = "e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f"


def coco_json(path):
    extracted = path.with_name("instances_val2017.json")
    if extracted.exists():
        content = extracted.read_bytes()
    else:
        with ZipFile(path) as archive:
            content = archive.read("annotations/instances_val2017.json")
    if sha256(content).hexdigest() != VAL_SHA256:
        raise ValueError("Unexpected COCO validation annotation checksum")
    return json.loads(content)


def download(url):
    with urlopen(url, timeout=45) as response:
        return response.read()


def image_hash(image):
    pixels = list(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS).getdata())
    bits = [pixels[y * 9 + x] > pixels[y * 9 + x + 1] for y in range(8) for x in range(8)]
    return int("".join(str(int(bit)) for bit in bits), 2)


def prepare(data_dir):
    data_dir.mkdir(parents=True, exist_ok=True)
    archive = data_dir / "annotations.zip"
    extracted = data_dir / "instances_val2017.json"
    if not archive.exists() and not extracted.exists():
        content = download(VAL_JSON)
        if sha256(content).hexdigest() != VAL_SHA256:
            raise ValueError("Mirror differs from original COCO validation annotations")
        staged = extracted.with_suffix(".part")
        staged.write_bytes(content)
        staged.replace(extracted)
    metadata = coco_json(archive)
    license_ids = {
        item["id"]
        for item in metadata["licenses"]
        if item["url"].replace("http:", "https:").rstrip("/") == LICENSE.rstrip("/")
    }
    candidates = [
        item for item in sorted(metadata["images"], key=lambda item: item["id"])
        if item["license"] in license_ids and item.get("flickr_url")
    ]
    random.Random(SEED).shuffle(candidates)
    image_dir = data_dir / "images"
    image_dir.mkdir(exist_ok=True)

    def load_image(item):
        path = image_dir / item["file_name"]
        if not path.exists():
            path.write_bytes(download(f"{COCO}/val2017/{path.name}"))
        content = path.read_bytes()
        with Image.open(BytesIO(content)) as image:
            if image.size != (item["width"], item["height"]):
                raise ValueError(f"Unexpected dimensions for {path.name}")
            fingerprint = image_hash(image)
        return item, sha256(content).hexdigest(), fingerprint

    samples, checksums, fingerprints = [], set(), []
    with ThreadPoolExecutor(max_workers=10) as executor:
        for offset in range(0, len(candidates), 20):
            batch = candidates[offset:offset + 20]
            for item, checksum, fingerprint in executor.map(load_image, batch):
                if checksum in checksums or any((fingerprint ^ other).bit_count() <= 4 for other in fingerprints):
                    continue
                checksums.add(checksum)
                fingerprints.append(fingerprint)
                samples.append((item, checksum))
                if len(samples) == N_DEV + N_POOL:
                    break
            if len(samples) == N_DEV + N_POOL:
                break
    if len(samples) != N_DEV + N_POOL:
        raise RuntimeError(f"Only {len(samples)} eligible distinct images")
    with MANIFEST.open(encoding="utf-8", newline="") as file:
        columns = next(csv.reader(file))
    today = date.today().isoformat()
    with MANIFEST.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        for index, (item, checksum) in enumerate(samples):
            writer.writerow([
                item["id"], "MS COCO", item["flickr_url"], "2017 val", item["id"], today,
                LICENSE, "allowed", "Phân tích nội bộ cho lab", today, "Codex (metadata COCO)",
                "review", "RGB/resize khi suy luận", checksum,
                "dev" if index < N_DEV else "pool", "unknown",
            ])
    print(f"Manifest: {N_DEV} dev, {N_POOL} pool. Images: {image_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    prepare(parser.parse_args().data)
