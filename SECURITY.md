# Security policy

## Reporting a problem in this code

To report a security problem in omnicaptcha itself (for example in checkpoint loading, the command-line interface or a generator's Dockerfile), use GitHub's [private vulnerability reporting](https://github.com/PabloAlaniz/omnicaptcha/security/advisories/new) rather than a public issue. Only the latest commit on `main` is supported.

## What is not a vulnerability report

The recognition rates in the [README](README.md#results) are measurements of open-source CAPTCHA libraries in the configurations described there. They are published results, not undisclosed vulnerabilities, and they are consistent with prior work on text CAPTCHAs cited in the README. Questions about a specific library belong with that library's maintainers.

## Scope of the project

The project generates its images locally from open-source libraries and does not interact with third-party services. Its scope and limitations are described in the [README](README.md#scope-and-limitations).
