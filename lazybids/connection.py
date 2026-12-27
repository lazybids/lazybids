from typing import Dict, List, Optional
from urllib.parse import urljoin, urlsplit

import requests
from pydantic import BaseModel, ConfigDict, Field
from pydantic.json_schema import SkipJsonSchema

from .datatypes import Dataset, Scan, Session, Subject


def _secure_endpoint(value):
    url = urlsplit(value)
    if (
        not url.hostname
        or url.username
        or not (
            url.scheme == "https"
            or (url.scheme == "http" and url.hostname in ("localhost", "127.0.0.1", "::1"))
        )
    ):
        raise ValueError("Authentication requires HTTPS outside loopback")


class Connection(BaseModel):
    base_url: str
    token: Optional[str] = Field(default=None, exclude=True, repr=False)
    session: SkipJsonSchema[requests.Session] = Field(
        default_factory=requests.Session, exclude=True, repr=False
    )

    model_config = ConfigDict(arbitrary_types_allowed=True)

    def __init__(self, base_url: str, token: Optional[str] = None, **data):
        super().__init__(base_url=base_url, token=token, **data)
        if self.token:
            _secure_endpoint(self.base_url)
            self.session.headers.update({"Authorization": f"Bearer {self.token}"})

    def get(self, endpoint: str) -> Dict:
        url = urljoin(self.base_url, endpoint)
        if urlsplit(url)[:2] != urlsplit(self.base_url)[:2]:
            raise ValueError("Unexpected server origin")
        response = self.session.get(url, timeout=30)
        response.raise_for_status()
        return response.json()

    def list_datasets(self) -> List[Dict]:
        return self.get("/api/datasets")

    def get_dataset(self, ds_id: Optional[int] = None, ds_name: Optional[str] = None) -> Dataset:
        if ds_id:
            return Dataset.from_api(self, ds_id)
        elif ds_name:
            datasets = self.list_datasets()
            ds_id = next((ds["id"] for ds in datasets if ds["name"] == ds_name), None)
            if ds_id is None:
                raise ValueError(f"Dataset with name {ds_name} not found")
            return Dataset.from_api(self, ds_id)
        else:
            raise ValueError("Either ds_id or ds_name must be provided")

    def get_subject(self, ds_id: int, sub_id: str) -> Subject:
        return Subject.from_api(self, ds_id, sub_id)

    def get_session(self, ds_id: int, sub_id: str, ses_id: str) -> Session:
        return Session.from_api(self, ds_id, sub_id, ses_id)

    def get_scan(self, ds_id: int, sub_id: str, ses_id: str, scan_id: str) -> Scan:
        return Scan.from_api(self, ds_id, sub_id, scan_id=scan_id, ses_id=ses_id)

    def dataset(self, ds_id: int) -> Dataset:
        return Dataset.from_api(self, ds_id)

    def login(self, issuer: str, client_id="lazybids-cli", method="browser"):
        """Authenticate with the organisation's trusted issuer."""
        from .login import browser_login, device_login

        issuer = issuer.rstrip("/")
        _secure_endpoint(self.base_url)
        _secure_endpoint(issuer)
        if method not in ("browser", "device"):
            raise ValueError("Use browser or device login")
        response = requests.get(issuer + "/.well-known/openid-configuration", timeout=15)
        response.raise_for_status()
        config = response.json()
        if config["issuer"] != issuer:
            raise ValueError("Issuer mismatch")
        _secure_endpoint(config["token_endpoint"])
        _secure_endpoint(
            config[
                "authorization_endpoint" if method == "browser" else "device_authorization_endpoint"
            ]
        )
        flow = browser_login if method == "browser" else device_login
        self.token = flow(config, client_id)
        self.session.headers.update({"Authorization": f"Bearer {self.token}"})
        return self

    def subjects(self, ds_id: int, offset=0, limit=50):
        """One metadata-only page. Use get_session to fetch a selected visit."""
        return self.get(f"/api/v1/datasets/{ds_id}/subjects?offset={offset}&limit={limit}")

    def snapshots(self, ds_id: int):
        return self.get(f"/api/v1/datasets/{ds_id}/snapshots")

    def verify_snapshot(self, ds_id: int, snapshot_id: int):
        return self.get(f"/api/v1/datasets/{ds_id}/snapshots/{snapshot_id}/verify")
