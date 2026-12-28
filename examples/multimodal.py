"""Generate a small, entirely synthetic multimodal viewer fixture."""

import gzip
import json
from pathlib import Path

import numpy as np
import SimpleITK as sitk


def edf(path, kind, seconds=30):
    """Continuous EDF with deterministic waveforms. No real identifiers."""

    def field(value, width):
        return str(value).ljust(width).encode("ascii")

    rate = 256
    labels = ["Fp1", "Fp2", "C3", "C4", "O1", "O2"] if kind == "eeg" else ["Left", "Right"]
    channels = len(labels)
    with path.open("wb") as stream:
        for value, width in [
            ("0", 8),
            ("Synthetic", 80),
            ("Demo", 80),
            ("01.01.25", 8),
            ("12.00.00", 8),
            (256 * (channels + 1), 8),
            ("", 44),
            (seconds, 8),
            (1, 8),
            (channels, 4),
        ]:
            stream.write(field(value, width))
        for name in labels:
            stream.write(field(name, 16))
        for value, width in [
            ("", 80),
            ("uV", 8),
            (-500, 8),
            (500, 8),
            (-32768, 8),
            (32767, 8),
            ("", 80),
            (rate, 8),
            ("", 32),
        ]:
            stream.write(field(value, width) * channels)
        rng = np.random.default_rng(42)
        for second in range(seconds):
            t = second + np.arange(rate) / rate
            for i in range(channels):
                noise = rng.normal(size=rate)
                signal = 1000 * np.sin(2 * np.pi * (6 + i) * t) + 300 * noise
                if kind == "emg":
                    signal = (200 + 3500 * (np.sin(t * 1.5 + i) > 0.5)) * noise
                stream.write(signal.astype("<i2").tobytes())


def generate(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    (root / "dataset_description.json").write_text(
        json.dumps({"Name": "Pulse", "BIDSVersion": "1.11.0"})
    )
    sub = Path("sub-01/ses-A")
    prefix = "sub-01_ses-A"
    run = prefix + "_task-focus"
    for folder in ("anat", "func", "eeg", "emg"):
        (root / sub / folder).mkdir(parents=True)
    z, y, x = np.mgrid[-1:1:32j, -1:1:80j, -1:1:80j]
    radius = x * x + y * y + z * z
    phantom = (60 * (radius < 0.8) + 100 * ((radius > 0.69) & (radius < 0.75))).astype("int16")
    labels = np.zeros(phantom.shape, dtype="uint8")
    for i in range(5):
        angle = 2 * np.pi * i / 5
        roi = (x - 0.45 * np.cos(angle)) ** 2 + (y - 0.45 * np.sin(angle)) ** 2 + z * z < 0.035
        labels[roi] = i + 1
        phantom[roi] = 90 + 20 * i

    def image(array):
        volume = sitk.GetImageFromArray(array)
        volume.SetSpacing((1, 1, 2.5))
        return volume

    sitk.WriteImage(image(phantom), str(root / sub / "anat" / (prefix + "_T1w.nii.gz")))
    derivative = root / "derivatives/demo" / sub / "anat"
    derivative.mkdir(parents=True)
    sitk.WriteImage(image(labels), str(derivative / (prefix + "_desc-focus_dseg.nii.gz")))
    frames = sitk.JoinSeries(
        [image(phantom + 80 * (labels == 1 + i % 5).astype("int16")) for i in range(30)]
    )
    func = root / sub / "func"
    sitk.WriteImage(frames, str(func / (run + "_bold.nii.gz")))
    (func / (run + "_bold.json")).write_text('{"RepetitionTime":1,"TaskName":"focus"}')
    (func / (run + "_events.tsv")).write_text(
        "onset\tduration\ttrial_type\n"
        + "".join(f"{i}\t2\t{'focus' if i % 2 else 'rest'}\n" for i in range(1, 30, 3))
    )
    (func / (run + "_physio.json")).write_text(
        json.dumps(
            {
                "Columns": ["cardiac", "respiratory"],
                "SamplingFrequency": 100,
                "StartTime": -1,
                "cardiac": {"Units": "mV"},
                "respiratory": {"Units": "a.u."},
            }
        )
    )
    with gzip.open(func / (run + "_physio.tsv.gz"), "wt") as stream:
        t = np.arange(-100, 3000) / 100
        pulse = np.exp(-(((t % 0.85 - 0.2) / 0.025) ** 2)) + 0.08 * np.sin(t * 19)
        np.savetxt(
            stream,
            np.column_stack([pulse, np.sin(t * 1.55) + 0.2 * np.sin(t * 3.1)]),
            delimiter="\t",
            fmt="%.5f",
        )
    for kind in ("eeg", "emg"):
        path = root / sub / kind / (run + "_" + kind + ".edf")
        edf(path, kind)
        path.with_suffix(".json").write_text(
            json.dumps(
                {
                    "SamplingFrequency": 256,
                    "TaskName": "focus",
                    "LazyBIDSStartTime": 0,
                    "PowerLineFrequency": 50,
                }
            )
        )
    return root


if __name__ == "__main__":
    generate("pulse")
