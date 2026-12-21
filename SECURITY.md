# Security policy

## Supported versions

| Version | Supported |
|---|---|
| 2.0.x (including 2.0.0-rc) | Yes |
| 1.x and older | No |

## Reporting a vulnerability

Please do **not** open a public issue for a security problem.

Use GitHub's private vulnerability reporting for this repository:

1. Go to the [Security tab](https://github.com/3Dlineart/Core-Repo/security).
2. Click **Report a vulnerability**.
3. Describe the problem and the steps to reproduce it.

If private reporting is not available to you, open a minimal issue that asks a
maintainer to contact you privately. Do not include exploit details in the
public issue.

## What to include

- A description of the vulnerability and its impact.
- The LineForge version and Windows version you tested.
- Step-by-step reproduction instructions or a proof of concept.
- Any relevant log lines from `%APPDATA%\LineForge\lineforge.log`.
- Whether the problem needs a crafted image, a project file, or a model file.

## What to expect

- We aim to acknowledge a report within 7 days.
- We investigate, ask for details when needed, and confirm the impact.
- We prepare a fix and a security advisory, and credit the reporter unless they
  prefer to stay anonymous.
- Please give us a reasonable time to release a fix before public disclosure.

## Scope

LineForge runs fully local and has no server, account, or cloud API. Security
areas that matter include: untrusted image files, untrusted `.lforge` project
files, model downloads from Hugging Face, and the installer's download and
unpack steps.

The third-party models and packages keep their own security policies (see
[CREDITS.md](CREDITS.md)).
