from io import BytesIO
import unittest
from unittest.mock import patch

import numpy as np
from app import app
from ingredient_text import extract_ingredient_section
from ocr_infer import _group_easyocr_detections, _read_easyocr_lines
from predictor import analyze, parse_ingredients


class IngredientSectionTests(unittest.TestCase):
    def test_extracts_only_the_ingredient_section(self):
        lines = [
            "Hydrating face cream",
            "Ingredients: Aqua, Glycerin",
            "Sodium hyaluronate",
            "Directions: Apply to clean skin",
            "www.example.com",
        ]
        self.assertEqual(
            extract_ingredient_section(lines),
            "Aqua, Glycerin, Sodium hyaluronate",
        )

    def test_requires_an_ingredient_heading_for_ocr_text(self):
        self.assertEqual(extract_ingredient_section(["Hydrating face cream", "Aqua, Glycerin"]), "")

    def test_groups_easyocr_words_into_reading_lines(self):
        detections = [
            ([[0, 0], [30, 0], [30, 10], [0, 10]], "INGREDIENTS", 0.9),
            ([[34, 0], [60, 0], [60, 10], [34, 10]], "Aqua", 0.9),
            ([[0, 22], [45, 22], [45, 32], [0, 32]], "Glycerin", 0.9),
        ]
        self.assertEqual(_group_easyocr_detections(detections), ["INGREDIENTS Aqua", "Glycerin"])

    def test_easyocr_rereads_only_the_detected_ingredient_region(self):
        class FakeReader:
            crop_height = None
            calls = 0

            def readtext(self, image, detail, paragraph):
                self.calls += 1
                if self.calls == 1:
                    return [
                        ([[0, 20], [60, 20], [60, 30], [0, 30]], "Ingredients", 0.9),
                        ([[0, 38], [30, 38], [30, 48], [0, 48]], "Aqua,", 0.9),
                        ([[35, 38], [90, 38], [90, 48], [35, 48]], "Glycerin", 0.9),
                        ([[0, 70], [60, 70], [60, 80], [0, 80]], "Warnings:", 0.9),
                    ]
                self.crop_height = image.shape[0]
                return [
                    ([[0, 5], [60, 5], [60, 15], [0, 15]], "Ingredients", 0.9),
                    ([[0, 22], [30, 22], [30, 32], [0, 32]], "Aqua,", 0.9),
                    ([[35, 22], [90, 22], [90, 32], [35, 32]], "Glycerin", 0.9),
                ]

        reader = FakeReader()
        with patch("ocr_infer._easy_reader_instance", return_value=reader):
            lines = _read_easyocr_lines(np.zeros((100, 200, 3), dtype=np.uint8))
        self.assertEqual(reader.crop_height, 65)
        self.assertEqual(extract_ingredient_section(lines), "Aqua, Glycerin")


class IngredientValidationTests(unittest.TestCase):
    def test_filters_urls_codes_and_unmatched_text(self):
        self.assertEqual(
            parse_ingredients("Aqua, Glycerine, https://example.com, batch: AB123456, qzxvplm"),
            ["aqua", "glycerine"],
        )

    def test_removes_ocr_noise_and_rejects_nearby_unmatched_names(self):
        self.assertEqual(
            parse_ingredients("dimethicone o, sodium chloride o, myristic acid o, qzxvplm"),
            ["dimethicone"],
        )

    def test_inci_heading_and_database_aliases_are_supported(self):
        self.assertEqual(parse_ingredients("INCI: Water, Sodium hyaluronate"), ["water", "sodium hyaluronate"])
        self.assertEqual(parse_ingredients("Ingredient list: Aqua, Glycerin"), ["aqua", "glycerin"])

    def test_unmatched_text_does_not_create_an_ingredient(self):
        self.assertEqual(parse_ingredients("www.example.com, XJ-778932, qzxvplm"), [])

    def test_analysis_exposes_the_full_demo_concern_taxonomy(self):
        categories = analyze(["aqua"])["concern_categories"]
        category_ids = {category["id"] for category in categories}
        self.assertIn("acne_clogged_pores", category_ids)
        self.assertIn("carcinogenic_concern", category_ids)
        self.assertIn("endocrine_disruption", category_ids)
        self.assertEqual(len(categories), 9)

    def test_api_returns_clear_error_for_unrecognized_text(self):
        response = app.test_client().post("/api/analyze", json={"text": "https://example.com qzxvplm"})
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json["code"], "no_ingredients")
        self.assertEqual(response.json["error"], "Unable to identify the ingredient list")

    def test_scan_returns_requested_message_when_no_ingredient_matches(self):
        image = (BytesIO(b"test image"), "label.png")
        with patch("app.ocr", return_value="Ingredients: https://example.com, qzxvplm"):
            response = app.test_client().post("/api/scan", data={"image": image})
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json["message"], (
            "We detected text on the product label, but it did not appear to contain "
            "recognizable cosmetic ingredients. Please upload a clear image of the ingredient section."
        ))


if __name__ == "__main__":
    unittest.main()
