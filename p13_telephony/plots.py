"""Pictures for the README and the deck. Numbers come from results.json only."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from p13_telephony import OUTPUT_DIR, PHONE_RATE_HZ, SETS, STORE_DIR
from p13_telephony.engines import ENGINES
from p13_telephony.report import SPOKEN_CONDITIONS, read_results

COLOURS = dict(zip(ENGINES, ("#2563eb", "#0d9488", "#d97706", "#dc2626", "#7c3aed", "#64748b")))
SET_TITLES = {"read": "Read speech", "accent": "Accented conversation", "alnum": "Numbers, emails, codes"}
WINDOW_MS, HOP_MS, FLOOR_DB = 32, 8, -80


def shown(path: Path) -> str:
    """The path as printed: from the repo folder, never from the home folder."""
    root = OUTPUT_DIR.parents[1]
    return str(path.resolve().relative_to(root)) if path.resolve().is_relative_to(root) else path.name


def _pyplot():
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot
    return pyplot


def _picture(x: np.ndarray, rate_hz: int) -> np.ndarray:
    """Spectrogram in dB with P1's STFT."""
    from p01_phoneline.stft import stft

    size, hop = rate_hz * WINDOW_MS // 1000, rate_hz * HOP_MS // 1000
    spectrum = np.abs(np.asarray(stft(x, size, hop)))
    if spectrum.shape[0] != size // 2 + 1:
        spectrum = spectrum.T
    return np.maximum(20 * np.log10(spectrum / spectrum.max() + 1e-9), FLOOR_DB)


def plot_line(x: np.ndarray, rate_hz: int, band: np.ndarray, heard: np.ndarray, name: str = "line.png", folder: Path | None = None) -> Path:
    plt = _pyplot()
    figure, axes = plt.subplots(1, 3, figsize=(12, 3.4), sharey=True, layout="constrained")
    for axis, (title, signal, rate) in zip(axes, (("as recorded", x, rate_hz), ("300 to 3400 Hz, 8 kHz", band, PHONE_RATE_HZ), ("what the engine gets", heard, PHONE_RATE_HZ))):
        axis.imshow(_picture(signal, rate), origin="lower", aspect="auto", cmap="magma", extent=(0, len(signal) / rate, 0, rate / 2000), vmin=FLOOR_DB, vmax=0)
        axis.axhline(4, color="white", lw=0.8, ls="--")
        axis.set(title=title, xlabel="seconds", ylim=(0, 8))
        axis.set_facecolor("black")
    axes[0].set_ylabel("kHz")
    path = (folder or STORE_DIR / "made") / name
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=130)
    plt.close(figure)
    return path


def plot_grid() -> Path:
    plt, grid = _pyplot(), read_results()["grid"]
    figure, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for axis, set_name in zip(axes, SETS):
        for engine, entry in ENGINES.items():
            cells = [grid[engine][set_name][c]["wer"] for c in SPOKEN_CONDITIONS]
            axis.plot(SPOKEN_CONDITIONS, [100 * c["rate"] for c in cells], marker="o", color=COLOURS[engine], label=entry.label)
            axis.fill_between(range(len(cells)), [100 * c["low"] for c in cells], [100 * c["high"] for c in cells], color=COLOURS[engine], alpha=0.08)
        axis.set(title=SET_TITLES[set_name], xlabel="noise on the line", ylim=(0, None))
        axis.grid(alpha=0.25)
    axes[0].set_ylabel("word error rate, %")
    axes[0].legend(fontsize=8)
    path = OUTPUT_DIR / "wer_by_noise.png"
    figure.savefig(path, dpi=130)
    plt.close(figure)
    return path


def plot_numbers_against_words() -> Path:
    """Word errors on read speech do not say who gets a phone number right."""
    plt, results = _pyplot(), read_results()
    figure, axis = plt.subplots(figsize=(6.5, 4.5), layout="constrained")
    for engine, entry in ENGINES.items():
        wer = 100 * results["grid"][engine]["read"]["clean"]["wer"]["rate"]
        exact = 100 * results["entities"][engine]["clean"]["human-spliced phone"]["exact"]["rate"]
        axis.scatter(wer, exact, s=70, color=COLOURS[engine])
        axis.annotate(entry.label, (wer, exact), xytext=(7, 4), textcoords="offset points", fontsize=9)
    axis.set(xlabel="word error rate on read speech, % (clean line)", ylabel="human phone numbers fully right, %", ylim=(0, 102))
    axis.grid(alpha=0.25)
    path = OUTPUT_DIR / "numbers_against_words.png"
    figure.savefig(path, dpi=130)
    plt.close(figure)
    return path


def run_plots(args) -> None:
    from p13_telephony import MODEL_RATE_HZ
    from p13_telephony.calls.analytics import CALL_DIR
    from p13_telephony.calls.scripts import load_calls
    from p13_telephony.telephony import Line, make_telephony, to_phone_band
    from p01_phoneline.io import load_audio

    call = load_calls("test")[0]
    x = load_audio(CALL_DIR / f"{call['id']}.wav")[0][:int(8 * MODEL_RATE_HZ)]
    heard = make_telephony(x, MODEL_RATE_HZ, Line(snr_db=10), call["id"])
    print(shown(plot_line(x, MODEL_RATE_HZ, to_phone_band(x, MODEL_RATE_HZ), heard, folder=OUTPUT_DIR)))
    print(shown(plot_grid()))
    print(shown(plot_numbers_against_words()))
