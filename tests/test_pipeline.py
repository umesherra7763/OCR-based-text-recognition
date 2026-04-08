"""
test_pipeline.py
----------------
Unit tests for the OCR pipeline.

Run with: python -m pytest tests/test_pipeline.py -v

Author: [Your Name]
"""

import sys
import os
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'backend'))
from pipeline import (
    get_confidence_color,
    get_confidence_label,
    compute_stats,
    image_to_base64,
    _words_to_text,
    CONF_HIGH,
    CONF_MEDIUM
)


# ── Confidence color tests ─────────────────────────────────────────────────────

class TestConfidenceColor:
    def test_high_confidence_is_green(self):
        r, g, b = get_confidence_color(90)
        assert g > r and g > b, "High confidence should be green"

    def test_medium_confidence_is_yellow(self):
        r, g, b = get_confidence_color(65)
        assert r > 200 and g > 150 and b < 50, "Medium confidence should be yellowish"

    def test_low_confidence_is_red(self):
        r, g, b = get_confidence_color(20)
        assert r > g and r > b, "Low confidence should be red"

    def test_boundary_high(self):
        assert get_confidence_label(CONF_HIGH)     == 'high'
        assert get_confidence_label(CONF_HIGH - 1) == 'medium'

    def test_boundary_medium(self):
        assert get_confidence_label(CONF_MEDIUM)     == 'medium'
        assert get_confidence_label(CONF_MEDIUM - 1) == 'low'

    def test_zero_confidence(self):
        label = get_confidence_label(0)
        assert label == 'low'

    def test_perfect_confidence(self):
        label = get_confidence_label(100)
        assert label == 'high'


# ── Stats tests ────────────────────────────────────────────────────────────────

class TestComputeStats:
    def _make_words(self, confidences):
        return [
            {'word': f'word{i}', 'confidence': c,
             'x': 0, 'y': 0, 'w': 10, 'h': 10,
             'line_num': 1, 'word_num': i}
            for i, c in enumerate(confidences)
        ]

    def test_empty_input(self):
        stats = compute_stats([])
        assert stats['total_words'] == 0
        assert stats['avg_confidence'] == 0

    def test_all_high(self):
        words = self._make_words([85, 90, 95])
        stats = compute_stats(words)
        assert stats['high_count'] == 3
        assert stats['medium_count'] == 0
        assert stats['low_count'] == 0
        assert stats['high_pct'] == 100.0

    def test_all_low(self):
        words = self._make_words([10, 20, 30])
        stats = compute_stats(words)
        assert stats['low_count'] == 3
        assert stats['high_count'] == 0

    def test_mixed(self):
        words = self._make_words([90, 60, 30])
        stats = compute_stats(words)
        assert stats['high_count'] == 1
        assert stats['medium_count'] == 1
        assert stats['low_count'] == 1
        assert stats['total_words'] == 3
        assert abs(stats['avg_confidence'] - 60.0) < 0.1

    def test_percentages_sum_to_100(self):
        words = self._make_words([90, 70, 50, 30, 10])
        stats = compute_stats(words)
        total_pct = stats['high_pct'] + stats['medium_pct'] + stats['low_pct']
        assert abs(total_pct - 100.0) < 0.5


# ── Text reconstruction ────────────────────────────────────────────────────────

class TestWordsToText:
    def _w(self, word, line):
        return {'word': word, 'confidence': 90,
                'x': 0, 'y': 0, 'w': 10, 'h': 10,
                'line_num': line, 'word_num': 1}

    def test_empty(self):
        assert _words_to_text([]) == ""

    def test_single_word(self):
        assert _words_to_text([self._w("Hello", 1)]) == "Hello"

    def test_two_words_same_line(self):
        words = [self._w("Hello", 1), self._w("World", 1)]
        result = _words_to_text(words)
        assert "Hello" in result and "World" in result

    def test_two_lines(self):
        words = [self._w("Line1", 1), self._w("Line2", 2)]
        result = _words_to_text(words)
        assert "\n" in result


# ── Base64 encoding ────────────────────────────────────────────────────────────

class TestImageToBase64:
    def test_returns_string(self):
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        result = image_to_base64(img)
        assert isinstance(result, str)
        assert len(result) > 0

    def test_valid_base64(self):
        import base64
        img = np.zeros((50, 50, 3), dtype=np.uint8)
        result = image_to_base64(img)
        decoded = base64.b64decode(result)
        assert len(decoded) > 0

    def test_grayscale_image(self):
        img = np.zeros((100, 100), dtype=np.uint8)
        result = image_to_base64(img)
        assert isinstance(result, str) and len(result) > 0


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
