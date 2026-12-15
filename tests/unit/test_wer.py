import numpy as np
import pytest
from speech_data import mix_at_snr
from wer import Errors, bootstrap_interval, count_errors, normalise, wer


def errors(reference: str, hypothesis: str) -> Errors:
    return count_errors(reference.split(), hypothesis.split())


def test_each_kind_of_error_is_counted():
    assert errors("a b c", "a b c") == Errors(0, 0, 0, 3)
    assert errors("a b c", "a x c") == Errors(1, 0, 0, 3)
    assert errors("a b c", "a c") == Errors(0, 1, 0, 3)
    assert errors("a b c", "a b b c") == Errors(0, 0, 1, 3)
    assert errors("a b c", "") == Errors(0, 3, 0, 3)


def test_set_rate_is_weighted_by_words():
    assert wer([Errors(1, 0, 0, 1), Errors(0, 0, 0, 9)]) == pytest.approx(10.0)


def test_normalisation_ignores_case_punctuation_number_style_and_fillers():
    assert normalise("Um, it's FIFTEEN percent!") == normalise("it is 15%")


def test_bootstrap_interval_contains_the_rate_and_is_zero_for_equal_models():
    speakers = [str(i % 10) for i in range(50)]
    items = [Errors(i % 3, 0, 0, 10) for i in range(50)]
    low, high = bootstrap_interval(speakers, items)
    assert low <= wer(items) <= high
    assert bootstrap_interval(speakers, items, minus=items) == (0.0, 0.0)


@pytest.mark.parametrize("snr", [20, 0])
def test_noise_is_mixed_at_the_requested_level(snr):
    rng = np.random.default_rng(0)
    speech = (0.05 * rng.standard_normal(16_000)).astype(np.float32)
    noise = (0.01 * rng.standard_normal(16_000)).astype(np.float32)
    added = mix_at_snr(speech, noise, snr) - speech
    measured = 10 * np.log10(np.mean(speech**2) / np.mean(added**2))
    assert measured == pytest.approx(snr, abs=0.1)
