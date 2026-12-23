"""The phone line, the noise level and the clean-up filters."""
import numpy as np
import pytest

from p01_phoneline.stft import stft
from p13_telephony import PHONE_RATE_HZ, STORE_DIR
from p13_telephony import enhance, telephony
from p13_telephony.telephony import Line, active_power, make_telephony, mix, to_phone_band

RATE_HZ = 16000


@pytest.fixture
def voice_like():
    """Bursts of wideband sound with silence between them."""
    rng = np.random.default_rng(0)
    return rng.normal(size=RATE_HZ * 3) * 0.1 * np.repeat([1, 0, 1, 1, 0, 1], RATE_HZ // 2)


@pytest.fixture
def fake_noise(monkeypatch):
    noise = np.random.default_rng(1).normal(size=PHONE_RATE_HZ * 20) * 0.03
    monkeypatch.setattr(telephony, "noise_scene", lambda scene: noise)


def test_nothing_is_left_above_the_phone_band(voice_like):
    heard = to_phone_band(voice_like, RATE_HZ)
    power = (np.abs(stft(heard, 512, 128)) ** 2).mean(axis=1)
    hz = np.fft.rfftfreq(512, 1 / PHONE_RATE_HZ)
    inside = power[(hz > 500) & (hz < 3200)].mean()
    assert power[hz > 3600].mean() < inside * 1e-4
    assert power[hz < 150].mean() < inside * 1e-2


def test_upsampling_brings_nothing_back(voice_like):
    again = telephony.for_engine(make_telephony(voice_like, RATE_HZ))
    power = np.abs(np.fft.rfft(again)) ** 2
    hz = np.fft.rfftfreq(len(again), 1 / RATE_HZ)
    assert power[hz > 4200].sum() / power.sum() < 1e-4


@pytest.mark.parametrize("snr_db", [20, 10, 5, 0])
def test_noise_level_is_what_was_asked(voice_like, snr_db):
    speech = to_phone_band(voice_like, RATE_HZ)
    noise = np.random.default_rng(2).normal(size=len(speech))
    added = mix(speech, noise, snr_db) - speech
    measured = 10 * np.log10(active_power(speech, PHONE_RATE_HZ) / np.mean(added ** 2))
    assert measured == pytest.approx(snr_db, abs=0.1)


def test_peak_level_is_the_wrong_ruler(voice_like):
    speech = to_phone_band(voice_like, RATE_HZ)
    noise = np.random.default_rng(2).normal(size=len(speech))
    assert not np.allclose(mix(speech, noise, 10), mix(speech, noise, 10, by="peak"))


def test_same_clip_same_noise(voice_like, fake_noise):
    line = Line(snr_db=5)
    assert np.array_equal(make_telephony(voice_like, RATE_HZ, line, "a"), make_telephony(voice_like, RATE_HZ, line, "a"))
    assert not np.array_equal(make_telephony(voice_like, RATE_HZ, line, "a"), make_telephony(voice_like, RATE_HZ, line, "b"))


def test_lost_packets_are_silent(voice_like):
    heard = make_telephony(voice_like, RATE_HZ, Line(loss=0.3), "a")
    packets = heard[:len(heard) // 160 * 160].reshape(-1, 160)
    whole = make_telephony(voice_like, RATE_HZ, Line(), "a")[:packets.size].reshape(-1, 160)
    lost = (np.abs(packets).max(axis=1) == 0) & (np.abs(whole).max(axis=1) > 0)
    assert 0.1 < lost.mean() < 0.5


def test_filter_bank_frames_give_the_sound_back():
    x = np.random.default_rng(3).normal(size=48000) * 0.1
    assert np.allclose(enhance.from_frames(enhance.to_frames(x), len(x)), x, atol=1e-9)


@pytest.mark.skipif(not (STORE_DIR / "models/rnnoise_sh.rnnn").exists(), reason="model not downloaded")
def test_rnnoise_output_is_lined_up(voice_like):
    x8 = to_phone_band(voice_like, RATE_HZ)
    out = enhance.rnnoise(x8)
    assert len(out) == len(x8)


@pytest.mark.skipif(not (STORE_DIR / "models/rnnoise_mp.rnnn").exists(), reason="model not downloaded")
def test_rnnoise_does_not_mute_a_noisy_call():
    """The "sh" model file does: trained on hiss, it takes speech in street noise for noise."""
    from p13_telephony.calls import analytics
    from p13_telephony.calls.scripts import load_calls

    try:
        noisy = analytics.phone_audio(load_calls("dev")[0], 10.0)
    except FileNotFoundError:
        pytest.skip("calls not built")
    level = lambda x: np.sqrt(np.mean(x ** 2))
    heard = np.asarray(noisy, dtype=float)[::2]
    assert level(enhance.rnnoise(heard)) > 0.5 * level(heard)
