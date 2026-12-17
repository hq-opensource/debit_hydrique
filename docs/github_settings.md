# GitHub settings

Local hooks cannot be enforced from the repository. The maintainers apply the settings below on GitHub when they
create the public repository, before the first push of content, and check them after every change of maintainer.

## Repository

| Setting | Value |
|---|---|
| Visibility | Public, only after the publication approval |
| Description and topics | Title of the manuscript; `hydrology`, `swot`, `graph-neural-network`, `lstm`, `streamflow` |
| Wiki | Disabled |
| Issues | Enabled, for questions about the code and the data |
| Pull requests | Contributions are not accepted (see `README.md`); pull requests from forks need maintainer approval |
| Archive | Archive the repository when the manuscript is published and no further release is planned |

## Default branch ruleset (`main`)

| Rule | Value |
|---|---|
| Require a pull request before merging | Yes, 1 approval, review from code owners (`.github/CODEOWNERS`) |
| Dismiss stale approvals on new commits | Yes |
| Require conversation resolution | Yes |
| Required status checks | `quality-and-security`, `fresh-install` (workflow `checks`) |
| Require branches to be up to date | Yes |
| Require linear history | Yes |
| Block force pushes and deletion | Yes |
| Require signed commits | Recommended |

## Tag ruleset (`v*`)

| Rule | Value |
|---|---|
| Creation, update and deletion | Maintainers only |
| Tag format | `vMAJOR.MINOR.PATCH`, equal to `version` in `pyproject.toml` |

## Security

| Setting | Value |
|---|---|
| Secret scanning | Enabled |
| Push protection | Enabled |
| Dependabot alerts | Enabled |
| Dependabot security updates | Enabled (`.github/dependabot.yml`: security updates only) |
| Private vulnerability reporting | Enabled |
| Code scanning (CodeQL default setup) | Recommended |

## GitHub Actions

| Setting | Value |
|---|---|
| Default `GITHUB_TOKEN` permissions | Read repository contents only |
| Allowed actions | GitHub-owned actions and actions pinned to a full commit SHA |
| Fork pull request workflows | Require approval for all outside collaborators |
| Artifact and log retention | 7 days |

## Accounts

| Setting | Value |
|---|---|
| Publishing accounts | Hydro-Québec maintainers listed in `.github/CODEOWNERS` |
| E-mail privacy | "Keep my email addresses private" and "Block command line pushes that expose my email" enabled |
| Commit identity | GitHub no-reply address or an approved functional address |
| Two-factor authentication | Required by the organization |
