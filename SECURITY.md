# Security Policy

VERITAS is a research and demonstration prototype. It is not a carrier-side
telephony security product, and the repository does not claim a security
certification or a formal security-support lifecycle.

## Supported Versions

The project does not publish a formal version support matrix or response-time
service-level agreement. Include the affected release or commit when reporting
a vulnerability. The current release information is available from the
[GitHub Releases page](https://github.com/ADITYAojha767/VERITAS-1/releases).

## Reporting a Vulnerability

Please report suspected vulnerabilities privately through GitHub's
[repository security advisories](https://github.com/ADITYAojha767/VERITAS-1/security/advisories/new)
when private vulnerability reporting is available for this repository. Do not
open a public issue with details that could enable exploitation. If private
reporting is unavailable, contact the repository maintainers through GitHub
and request a private reporting channel.

Include, when possible:

- The affected release, commit, file, or component.
- A concise description of the security impact and conditions required.
- Reproduction steps or a minimal proof of concept that does not expose real
  users or systems to harm.
- Any known mitigations or relevant logs with secrets and personal data removed.

Do not include credentials, private audio recordings, personal data, or other
sensitive material in a report.

## Response and Disclosure

There is no guaranteed response or remediation timeframe. Maintainers will
review reports as capacity allows and may request additional information.
Please allow time for investigation and coordinated remediation before
publicly disclosing a suspected vulnerability.

## Deployment Note

The application includes input validation, sandboxed file handling, rate
limiting, CORS restrictions, and response security headers. These controls do
not replace a deployment-specific security review, secure configuration, or
operational monitoring. See the [README security section](README.md#security--production-hardening)
for implementation details.
