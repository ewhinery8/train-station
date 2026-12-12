# Security policy

## Supported versions

Security fixes go into the latest published release of `train-station`.

## Reporting a vulnerability

Report it privately through
[GitHub security advisories](https://github.com/ewhinery8/train-station/security/advisories/new),
not in a public issue. Include the version, a reproduction and the impact you expect. You will get
an acknowledgement, and the fix and the advisory are published together.

Loading untrusted files is the main attack surface. The default read limits are designed for it:
a file cannot make the reader allocate more than a small multiple of its own length, and header
structures (rank, entry count, names, metadata, nesting) are bounded. A file is still as large as
its sender chooses, so cap what one load may use with explicit
[limits](docs/file-formats.md#default-limits) in a `LoadContext` (for example `encoded_bytes` and
`selected_bytes`), as the `io` documentation shows. A file never loads code.
