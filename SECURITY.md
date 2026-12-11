# Security policy

## Supported versions

Security fixes go into the latest published release of `train-station`.

## Reporting a vulnerability

Report it privately through
[GitHub security advisories](https://github.com/ewhinery8/train-station/security/advisories/new),
not in a public issue. Include the version, a reproduction and the impact you expect. You will get
an acknowledgement, and the fix and the advisory are published together.

Loading untrusted files is the main attack surface: read them with explicit
[limits](docs/file-formats.md), as the `io` documentation shows.
