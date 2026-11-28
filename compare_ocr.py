"""Compare OCR engines on a fixed, labeled set of ingredient-label photos."""
import argparse
import csv
import json
import re
import time
from pathlib import Path

import cv2

from ingredient_text import extract_ingredient_section
from ocr_infer import read_lines


def _edit_distance(left, right):
    previous = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        current = [i]
        for j, b in enumerate(right, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (a != b)))
        previous = current
    return previous[-1]


def _normalize(text):
    return re.sub(r"\s+", " ", text.lower()).strip()


def compare(csv_path):
    csv_path = Path(csv_path).resolve()
    with csv_path.open(newline="", encoding="utf-8-sig") as source:
        rows = list(csv.DictReader(source))
    if not rows or not {"image_path", "ground_truth"}.issubset(rows[0]):
        raise ValueError("Benchmark CSV must contain image_path and ground_truth columns with at least one row.")

    totals = {
        engine: {"char_errors": 0, "chars": 0, "word_errors": 0, "words": 0,
                 "exact": 0, "seconds": 0.0, "images": 0}
        for engine in ("custom", "easyocr")
    }
    for row in rows:
        image_path = Path(row["image_path"])
        if not image_path.is_absolute():
            image_path = csv_path.parent / image_path
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Unable to read benchmark image: {image_path}")
        expected = _normalize(row["ground_truth"])
        for engine, metrics in totals.items():
            started = time.perf_counter()
            recognized = extract_ingredient_section(read_lines(image, engine))
            metrics["seconds"] += time.perf_counter() - started
            actual = _normalize(recognized)
            expected_words, actual_words = expected.split(), actual.split()
            metrics["char_errors"] += _edit_distance(expected, actual)
            metrics["chars"] += len(expected)
            metrics["word_errors"] += _edit_distance(expected_words, actual_words)
            metrics["words"] += len(expected_words)
            metrics["exact"] += actual == expected
            metrics["images"] += 1

    report = {}
    for engine, metrics in totals.items():
        report[engine] = {
            "images": metrics["images"],
            "character_error_rate": metrics["char_errors"] / max(1, metrics["chars"]),
            "word_error_rate": metrics["word_errors"] / max(1, metrics["words"]),
            "exact_match_rate": metrics["exact"] / metrics["images"],
            "mean_seconds_per_image": metrics["seconds"] / metrics["images"],
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels_csv", help="CSV with image_path and ground_truth columns")
    args = parser.parse_args()
    print(json.dumps(compare(args.labels_csv), indent=2))


if __name__ == "__main__":
    main()
