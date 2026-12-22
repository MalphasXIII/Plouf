# Security

Report vulnerabilities privately to the maintainer of this fork. Include the
Plouf version (`plouf --version`), macOS version and reproduction steps.
Remove secrets, prompts and personal paths before sharing diagnostics.

Plouf serves on `127.0.0.1`, and authentication is off by default. Before
exposing the server beyond the local machine, set a key with `PLOUF_API_KEY`
or `plouf serve --api-key`; API requests then need it as a bearer token or
`x-api-key`. `--allowed-origin '*'` lets every web page open in a browser that
reaches the server use it, so set a key with it. Crash traces, which Plouf
records only with `PLOUF_CRASH_TRACE=1`, can contain private conversation
data. Exposing the server without a key or a proxy is outside the threat model.
