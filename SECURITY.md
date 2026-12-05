# BrainKoala Security Policy

BrainKoala is designed to execute AI inference on
voluntarily contributed consumer computing resources.

Contributor safety, user privacy, protocol security
and accounting integrity are fundamental requirements.

## Development status

BrainKoala is currently under active development.

The current source code is not approved for public
worker enrollment or production Internet exposure.

## Vulnerability reporting

Please do not publish exploitable vulnerabilities,
credentials, private model data or personal information
in public GitHub issues.

Report security vulnerabilities privately using
GitHub private vulnerability reporting:

https://github.com/nabid-anzum/brainkoala/security/advisories/new

Do not disclose exploitable vulnerabilities
through public issues or pull requests.

## Security requirements

- Explicit contributor consent.
- No arbitrary remote command execution.
- No unauthorized resource consumption.
- No unnecessary administrative privileges.
- Authenticated and encrypted communication.
- Strict protocol message validation.
- Bounded memory and computation allocations.
- Verified model and software integrity.
- Secure software release and update mechanisms.
- Revocable device identities.
- Auditable credit accounting.
- Protection against duplicate and fabricated work.
- No secrets committed to source control.
- No public enrollment before security acceptance.

## Privacy limitations

Encryption in transit does not prevent an untrusted
worker from inspecting tensors processed locally.

Sensitive workloads require trusted execution pools
or additional validated privacy safeguards.

## Reporting scope

Security issues include worker compromise, controller
compromise, unauthorized resource usage, model
tampering, protocol vulnerabilities, privacy failures
and fraudulent credit settlement.

## Supported versions

No production release is currently supported.
