# Research workspace preview

[![Watch the Python preview](media/cover.jpg)](media/trailer.mp4)

The workspace adds explicit metadata pages to the existing full-tree API. Ask for
a page first and use a subject ID and visit from the result. The subject query
makes one HTTP request. The server still indexes the underlying study on a cold
cache. Existing get_dataset calls still reconstruct the entire metadata tree.

```python
from lazybids import connect

server = connect("https://data.example.org")
server.login("https://identity.example.org/realms/research")
page = server.subjects(1, limit=20)
print(page["items"])
scan = server.get_scan(1, "sub-01", "ses-B", "sub-01_ses-B_T1w")
print(scan.numpy.shape)
```

The example requires a matching workspace server and a public client named
`lazybids-cli`. Use a trusted issuer configured for authorization code with S256
PKCE, a dynamic IPv4 loopback callback on /callback and the server API audience.
Use `method="device"` on a headless host when supported by the provider.
The device prompt is intended for the operator's private terminal.
Reauthenticate on expiry. Tokens are held in process memory.

For scheduled analyses use a short-lived access token issued to a service
account by your provider and call `connect(url, token=token)`. Grant the
service subject only the project role it needs. Keep tokens out of notebooks,
logs and source control.

## Reproducibility

```python
from lazybids.provenance import manifest, validate

issues = validate(folder)
baseline = manifest(folder)
print(server.snapshots(1))
print(server.verify_snapshot(1, snapshot_id=1))
```

Basic checks cover the description and presence of subjects. Use the official
BIDS validator separately for compliance. The inventory reads every file
and records relative paths, lengths and SHA-256 digests. It may contain
identifiers. Treat it as sensitive and capture on a quiescent filesystem.
A manifest detects drift. Restore file contents from versioned storage.
