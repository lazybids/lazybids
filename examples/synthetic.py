"""Generate two tiny, deterministic, wholly synthetic BIDS examples."""

import json
from pathlib import Path

import numpy as np
import SimpleITK as sitk


def generate(root: Path, longitudinal: bool):
    root.mkdir(parents=True, exist_ok=False)
    description = {"Name": root.name, "BIDSVersion": "1.9.0", "DatasetType": "raw"}
    (root / "dataset_description.json").write_text(json.dumps(description))
    if longitudinal:
        (root / "participants.tsv").write_text("participant_id\tage\nsub-01\t35\nsub-02\t42\n")
        (root / "participants.json").write_text(
            '{"age":{"Description":"Synthetic age","Units":"years"}}'
        )
    for subject in ("sub-01", "sub-02"):
        for session in ("ses-A", "ses-B") if longitudinal else ("",):
            prefix = "_".join(filter(None, (subject, session)))
            folder = root / subject / session
            (folder / "anat").mkdir(parents=True)
            stem = folder / "anat" / (prefix + "_T1w")
            pixels = np.arange(60, dtype=np.int16).reshape(3, 4, 5)
            if session == "ses-B":
                pixels += 100
            image = sitk.GetImageFromArray(pixels)
            image.SetSpacing((1, 1, 2))
            sitk.WriteImage(image, str(stem.with_suffix(".nii.gz")))
            stem.with_suffix(".json").write_text('{"MagneticFieldStrength":3}')
            if longitudinal:
                (folder / "func").mkdir()
                task = folder / "func" / (prefix + "_task-demo")
                sitk.WriteImage(sitk.JoinSeries([image, image]), str(task) + "_bold.nii.gz")
                Path(str(task) + "_bold.json").write_text('{"TaskName":"demo","RepetitionTime":1}')
                Path(str(task) + "_events.tsv").write_text("onset\tduration\n0\t0.5\n1\t0.25\n")
    return root


if __name__ == "__main__":
    generate(Path("single"), False)
    generate(Path("longitudinal"), True)
