import json
from pathlib import Path

import numpy as np
import pytest
from examples.synthetic import generate
from hypothesis import given
from hypothesis import strategies as st
from lazybids.connection import Connection
from lazybids.datatypes import read_image, read_image_meta_data
from lazybids.utils import camel_to_snake, get_basename_extension, get_vars_from_path
from requests import HTTPError

from lazybids import Dataset, Scan


@pytest.fixture
def study(tmp_path):
    return generate(tmp_path / "study", True)


@pytest.mark.parametrize("eager", [False, True])
def test_longitudinal(study, eager):
    ds = Dataset.from_folder(study, load_scans_in_memory=eager)
    assert ds.bids_version == "1.9.0"
    assert ds.subject_variables_metadata[0]["Units"] == "years"
    assert set(ds.subjects) == {"sub-01", "sub-02"}
    assert "subjects" not in ds.all_meta_data
    sub = ds.subjects["sub-01"]
    assert sub.all_meta_data["age"] == 35
    assert sub.n_sessions == 2 and sub.n_scans == 0
    ses = sub.sessions["ses-B"]
    assert ses.participant_id == "sub-01"
    assert ses.n_scans == 3
    assert "scans" not in ses.all_meta_data
    events = ses.scans["sub-01_ses-B_task-demo_events"]
    assert events.table.duration.tolist() == [0.5, 0.25]
    assert events.n_files == 0
    bold = ses.scans["sub-01_ses-B_task-demo_bold"]
    assert bold._loaded == eager
    assert bold.numpy.shape == (2, 3, 4, 5)
    assert bold.numpy.min() == 100


def test_lazy_cache_and_export(tmp_path):
    ds = Dataset.from_folder(generate(tmp_path / "flat", False))
    scan = ds.subjects["sub-02"].scans["sub-02_T1w"]
    assert not scan._loaded and scan.n_files == 1
    assert scan.all_meta_data["MagneticFieldStrength"] == 3
    assert scan.fields["modality"] == "anat"
    image = scan.data
    assert image.GetSpacing() == (1, 1, 2)
    assert scan.data is image
    scan.unload()
    assert scan.data is not image
    np.testing.assert_array_equal(scan.numpy.ravel(), np.arange(60))
    scan.write(tmp_path)
    assert not (tmp_path / "sub-02_T1w.tsv").exists()
    np.testing.assert_array_equal(
        Scan().from_file(tmp_path / "sub-02_T1w.nii.gz").numpy, scan.numpy
    )


def test_missing_subject_and_unknown_file(study):
    with (study / "participants.tsv").open("a") as f:
        f.write("sub-03\t20\n")
    (study / "sub-01/ses-A/anat/note.txt").touch()
    assert len(Dataset.from_folder(study).subjects) == 2


def test_invalid_inputs(tmp_path):
    with pytest.raises(FileNotFoundError):
        Dataset.from_folder(tmp_path)
    with pytest.raises(ValueError, match="No files"):
        read_image([])
    with pytest.raises(FileNotFoundError):
        read_image_meta_data(tmp_path / "missing.nii")
    bad = tmp_path / "dataset_description.json"
    bad.write_text("{")
    with pytest.raises(json.JSONDecodeError):
        Dataset.from_folder(tmp_path)
    bad.write_text('{"Name":"empty"}')
    (tmp_path / "participants.tsv").write_text("id\n01\n")
    with pytest.raises(ValueError, match="participant_id"):
        Dataset.from_folder(tmp_path)


@pytest.mark.parametrize(
    "key,expected",
    [("BIDSVersion", "bids_version"), ("DatasetDOI", "dataset_doi"), ("Name", "name")],
)
def test_keys(key, expected):
    assert camel_to_snake(key) == expected


label = st.from_regex("[A-Za-z0-9]{1,15}", fullmatch=True)


@given(label, label, label, st.sampled_from([".nii.gz", ".nii", ".json", ".tsv.gz"]))
def test_entities(subject, session, task, extension):
    base = f"sub-{subject}_ses-{session}_task-{task}_bold"
    path = Path("folder") / (base + extension)
    assert get_basename_extension(path) == (base, extension.removesuffix(".gz"))
    assert get_vars_from_path(path) == dict(
        participant_id=f"sub-{subject}", session_id=f"ses-{session}", task=task, suffix="bold"
    )


@given(label)
def test_suffix_alone(value):
    assert get_vars_from_path(Path(value + ".nii.gz")) == {"suffix": value}


@pytest.mark.parametrize("value", ["sub-", "sub-a-b", "a_b", "sub-x_sub-y", "_"])
def test_malformed(value):
    with pytest.raises(ValueError):
        get_vars_from_path(Path(value))


def test_client_errors(monkeypatch):
    client = Connection("http://localhost", token="fake")
    assert client.session.headers["Authorization"] == "Bearer fake"
    with pytest.raises(ValueError, match="Either"):
        client.get_dataset()
    monkeypatch.setattr(Connection, "list_datasets", lambda self: [])
    with pytest.raises(ValueError, match="not found"):
        client.get_dataset(ds_name="missing")

    def fail(*args, **kwargs):
        raise HTTPError("offline")

    monkeypatch.setattr(client.session, "get", fail)
    with pytest.raises(HTTPError, match="offline"):
        client.get_subject(1, "sub-01")


def test_remote_metadata(monkeypatch):
    subject_url = "/api/dataset/7/subjects/sub-A"
    visit_url = subject_url + "/sessions/ses-B"
    responses = {
        "/api/datasets": [{"name": "demo", "id": 7}],
        "/api/dataset/7": {"name": "demo", "folder": "/remote"},
        "/api/dataset/7/subjects": {"sub-A": {"participant_id": "sub-A"}},
        subject_url: {"participant_id": "sub-A"},
        subject_url + "/sessions": {"ses-B": {"session_id": "ses-B"}},
        subject_url + "/scans": {},
        visit_url: {"session_id": "ses-B"},
        visit_url + "/scans": {"events": {"name": "events", "_table_tsv": "onset\n2\n"}},
    }
    monkeypatch.setattr(Connection, "get", lambda self, endpoint: responses[endpoint].copy())
    client = Connection("https://example.invalid", token="placeholder")
    ds = client.get_dataset(ds_name="demo")
    assert "placeholder" not in repr(ds)
    assert "connection" not in ds.all_meta_data
    assert client.get_subject(7, "sub-A").n_sessions == 1
    assert client.get_session(7, "sub-A", "ses-B").scans["events"].table.onset.tolist() == [2]


def test_empty_dataset(tmp_path):
    (tmp_path / "dataset_description.json").write_text('{"Name":"empty"}')
    (tmp_path / "sub-note.txt").touch()
    assert Dataset.from_folder(tmp_path).subjects == {}


def test_bad_scan_input(tmp_path):
    file = tmp_path / "sub-01_T1w.nii"
    file.write_text("invalid")
    with pytest.raises(Exception, match="Error reading image metadata"):
        Scan().from_file(file)
    with pytest.raises(Exception, match="No files"):
        Scan().load()


def test_sidecar_conflict(tmp_path):
    file = tmp_path / "scan.json"
    file.write_text('{"EchoTime": 0.1}')
    scan = Scan().from_json(file)
    file.write_text('{"EchoTime": 0.2}')
    with pytest.raises(ValueError, match="EchoTime"):
        scan.from_json(file)


@given(st.lists(st.integers(0, 100000), min_size=1, max_size=30))
def test_event_table_roundtrip(values):
    import pandas as pd

    scan = Scan(name="events", table=pd.DataFrame({"onset": values}))
    remote = Scan.from_api(
        Connection("https://example.invalid"),
        1,
        "sub-A",
        "events",
        scan_data={"name": scan.name, "_table_tsv": scan._table_tsv},
    )
    assert remote.table.onset.tolist() == values


@pytest.mark.parametrize("participant", ["missing-prefix", "sub-01", "sub-!", "n/a"])
def test_invalid_or_duplicate_participants(study, participant):
    with (study / "participants.tsv").open("a") as f:
        f.write(f"{participant}\t35\n")
    with pytest.raises(ValueError, match="participant_id"):
        Dataset.from_folder(study)


def test_dicom_series(tmp_path):
    import SimpleITK as sitk

    for index in range(3):
        image = sitk.GetImageFromArray(np.full((6, 8), index, dtype=np.int16))
        image.SetMetaData("0008|0060", "CT")
        image.SetMetaData("0020|000e", "1.2.826.0.1.3680043.2.1125.1")
        image.SetMetaData("0020|0032", f"0\\0\\{index}")
        writer = sitk.ImageFileWriter()
        writer.KeepOriginalImageUIDOn()
        writer.SetFileName(str(tmp_path / f"{index}.dcm"))
        writer.Execute(image)
    scan = Scan().from_file(tmp_path)
    assert scan.numpy.shape == (3, 6, 8)
    np.testing.assert_array_equal(scan.numpy[:, 0, 0], np.arange(3))


def test_catalogue_defers_payload_and_keeps_paths(study):
    folder = study / "sub-01/ses-A"
    (folder / "emg").mkdir()
    edf = folder / "emg/sub-01_ses-A_task-demo_emg.edf"
    edf.write_bytes(b"synthetic placeholder")
    physio = folder / "func/sub-01_ses-A_task-demo_physio.tsv.gz"
    physio.write_bytes(b"never decompress while indexing")
    ds = Dataset.from_folder(study, table_limit=1, load_scans_in_memory=True)
    scans = ds.subjects["sub-01"].sessions["ses-A"].scans
    assert scans[edf.stem].files == [edf]
    assert physio in map(Path, scans["sub-01_ses-A_task-demo_physio"].metadata_files)
    assert scans["sub-01_ses-A_task-demo_events"].table.empty
    normal = Dataset.from_folder(study).subjects["sub-01"].sessions["ses-A"]
    assert not normal.scans["sub-01_ses-A_task-demo_events"].table.empty
