"""Unit tests for transforms.py."""

from __future__ import annotations

import unittest

import numpy as np
from PIL import Image

from transforms import (
    DEFICIENCY_TYPES,
    MAX_IMAGE_SIZE,
    analyze_transform,
    compute_confusion_pair,
    get_transform_matrix,
    linear_to_srgb,
    simulate_image,
    srgb_to_linear,
)


class TestLinearAlgebraProperties(unittest.TestCase):
    """Verify Rank-Nullity, null-space, and projection properties of T."""

    def test_rank_is_two_and_nullity_is_one(self) -> None:
        for name in DEFICIENCY_TYPES:
            with self.subTest(deficiency=name):
                info = analyze_transform(name, tol=1e-10)
                self.assertEqual(info["rank"], 2)
                self.assertEqual(info["nullity"], 1)
                self.assertTrue(info["rank_nullity_holds"])
                self.assertEqual(info["rank"] + info["nullity"], 3)

    def test_null_vector_maps_to_zero(self) -> None:
        for name in DEFICIENCY_TYPES:
            with self.subTest(deficiency=name):
                info = analyze_transform(name, tol=1e-10)
                matrix = info["matrix"]
                null_vec = info["null_vector"]
                self.assertTrue(np.allclose(matrix @ null_vec, np.zeros(3), atol=1e-10))

    def test_transform_is_idempotent(self) -> None:
        for name in DEFICIENCY_TYPES:
            with self.subTest(deficiency=name):
                matrix = get_transform_matrix(name)
                self.assertTrue(np.allclose(matrix @ matrix, matrix, atol=1e-10))

    def test_confusion_pair_validity_and_collapse(self) -> None:
        for name in DEFICIENCY_TYPES:
            with self.subTest(deficiency=name):
                pair = compute_confusion_pair(name)
                c_vec = pair["c"]
                c_shifted = pair["c_plus_tn"]
                t_val = pair["t"]

                self.assertGreater(t_val, 0.0)
                self.assertTrue(np.all(c_vec >= 0.0) and np.all(c_vec <= 1.0))
                self.assertTrue(np.all(c_shifted >= 0.0) and np.all(c_shifted <= 1.0))
                self.assertGreater(pair["original_diff"], 0.1)
                self.assertLess(pair["simulated_diff_raw"], 1e-10)
                self.assertLess(pair["simulated_diff_clipped"], 1e-10)

    def test_srgb_round_trip(self) -> None:
        values = np.linspace(0.0, 1.0, 256)
        recovered = linear_to_srgb(srgb_to_linear(values))
        self.assertTrue(np.allclose(values, recovered, atol=1e-10))

    def test_invalid_deficiency_raises(self) -> None:
        with self.assertRaises(ValueError):
            get_transform_matrix("Monochromacy")


class TestImageHandling(unittest.TestCase):
    """Verify image edge cases: None, grayscale, transparency, and resizing."""

    def test_none_image_returns_none(self) -> None:
        orig, sim = simulate_image(None, "Protanopia")
        self.assertIsNone(orig)
        self.assertIsNone(sim)

    def test_grayscale_image(self) -> None:
        gray = Image.fromarray(np.tile(np.arange(0, 256, dtype=np.uint8), (32, 1)))
        orig, sim = simulate_image(gray, "Deuteranopia")
        self.assertIsNotNone(orig)
        self.assertIsNotNone(sim)
        self.assertEqual(orig.mode, "RGB")
        self.assertEqual(sim.mode, "RGB")
        self.assertEqual(sim.size, gray.size)

    def test_transparent_png_preserves_alpha(self) -> None:
        arr = np.zeros((20, 20, 4), dtype=np.uint8)
        arr[:, :, 0] = 220
        arr[:, :, 1] = 80
        arr[:, :, 2] = 40
        arr[:, :10, 3] = 0
        arr[:, 10:, 3] = 180
        rgba = Image.fromarray(arr)

        orig, sim = simulate_image(rgba, "Tritanopia")
        self.assertEqual(orig.mode, "RGBA")
        self.assertEqual(sim.mode, "RGBA")
        np.testing.assert_array_equal(
            np.asarray(sim.getchannel("A")),
            arr[:, :, 3],
        )

    def test_large_image_is_resized(self) -> None:
        large = Image.new("RGB", (2400, 1200), color=(200, 100, 50))
        orig, sim = simulate_image(large, "Protanopia")
        self.assertEqual(max(orig.size), MAX_IMAGE_SIZE)
        self.assertEqual(orig.size, sim.size)
        self.assertEqual(orig.size, (1600, 800))

    def test_rgb_confusion_pair_looks_similar_after_simulation(self) -> None:
        pair = compute_confusion_pair("Protanopia")
        img = Image.new("RGB", (2, 1))
        img.putpixel((0, 0), pair["c_srgb_255"])
        img.putpixel((1, 0), pair["c_plus_tn_srgb_255"])

        _, sim = simulate_image(img, "Protanopia")
        px0 = np.asarray(sim.getpixel((0, 0)), dtype=int)
        px1 = np.asarray(sim.getpixel((1, 0)), dtype=int)
        # Allow minor 8-bit rounding differences.
        self.assertLessEqual(np.max(np.abs(px0 - px1)), 3)


if __name__ == "__main__":
    unittest.main()
