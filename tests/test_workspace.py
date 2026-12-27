from unittest.mock import Mock

import pytest
import requests
from lazybids.provenance import manifest, validate

from lazybids import connect, login


def test_inventory(tmp_path):
    assert validate(tmp_path)
    (tmp_path / "sub-A").mkdir()
    file = tmp_path / "dataset_description.json"
    file.write_text('{"Name":"Demo", "BIDSVersion":"1.9.0"}')
    assert not validate(tmp_path)
    first = manifest(tmp_path)
    assert first == manifest(tmp_path)
    assert first["files"][0]["path"] == file.name
    file.write_text("{}")
    assert manifest(tmp_path) != first
    (tmp_path / "alias").symlink_to(file)
    with pytest.raises(ValueError):
        manifest(tmp_path)


def test_device(monkeypatch, capsys):
    issuer = "https://id.example"
    config = dict(
        issuer=issuer,
        device_authorization_endpoint=issuer + "/device",
        token_endpoint=issuer + "/token",
    )
    monkeypatch.setattr(requests, "get", Mock(return_value=Mock(json=lambda: config)))
    device = dict(verification_uri=issuer, user_code="test", device_code="private", expires_in=100)
    replies = [
        device,
        {"error": "authorization_pending"},
        {"error": "slow_down"},
        {"access_token": "sample"},
    ]
    monkeypatch.setattr(
        requests, "post", Mock(side_effect=[Mock(json=Mock(return_value=r)) for r in replies])
    )
    sleep = Mock()
    monkeypatch.setattr(login.time, "sleep", sleep)
    client = connect("https://data.example").login(issuer, method="device")
    assert sleep.call_args.args == (10,)
    assert client.session.headers["Authorization"] == "Bearer sample"
    assert "private" not in capsys.readouterr().out
    assert "sample" not in client.model_dump_json()


def test_reject_insecure_issuer():
    with pytest.raises(ValueError):
        connect("https://data.example").login("http://id.example")


def test_page(monkeypatch):
    client = connect("https://data.example")
    get = Mock()
    monkeypatch.setattr(client.session, "get", get)
    client.subjects(4, limit=2)
    get.assert_called_once_with(
        "https://data.example/api/v1/datasets/4/subjects?offset=0&limit=2", timeout=30
    )


def test_token_stays_on_origin():
    with pytest.raises(ValueError):
        connect("http://insecure.example", token="synthetic")
    client = connect("https://data.example", token="synthetic")
    with pytest.raises(ValueError):
        client.get("https://other.invalid/")
    assert "synthetic" not in repr(client)


def test_device_denial(monkeypatch):
    device = {
        "device_code": "test",
        "verification_uri": "https://id.example",
        "user_code": "test",
        "expires_in": 30,
    }
    first = Mock(json=Mock(return_value=device))
    denied = Mock(json=Mock(return_value={"error": "access_denied"}))
    denied.raise_for_status.side_effect = requests.HTTPError()
    monkeypatch.setattr(requests, "post", Mock(side_effect=[first, denied]))
    monkeypatch.setattr(login.time, "sleep", Mock())
    with pytest.raises(requests.HTTPError):
        login.device_login(
            {
                "device_authorization_endpoint": "https://id.example/device",
                "token_endpoint": "https://id.example/token",
            },
            "cli",
        )


def test_versions_never_fall_back_to_live_data(monkeypatch):
    from lazybids import Dataset

    client = connect("https://data.example")
    rows = [dict(id=1, label="demo", preserved_id=None)]
    monkeypatch.setattr(connect, "snapshots", lambda self, ds_id: rows)
    load = Mock()
    monkeypatch.setattr(Dataset, "from_api", load)
    with pytest.raises(ValueError, match="No preserved"):
        client.get_dataset(ds_id=3, version="demo")
    load.assert_not_called()
    rows.append(dict(id=2, label="demo", preserved_id=5))
    client.get_dataset(ds_id=3, version="demo")
    load.assert_called_with(client, 5)
    rows.append(dict(id=3, label="demo", preserved_id=6))
    with pytest.raises(ValueError, match="Ambiguous"):
        client.get_dataset(ds_id=3, version="demo")
    client.get_dataset(ds_id=3, version=3)
    load.assert_called_with(client, 6)
