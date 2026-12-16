# CLAUDE.md

Guidance for working in this repository.

## What this is

`cvxmarkowitz` builds [Markowitz](https://en.wikipedia.org/wiki/Harry_Markowitz)
portfolio-construction problems on top of [cvxpy](https://www.cvxpy.org). The
design goal is stated in `README.md` and shapes everything else: a problem is
**compiled once and re-solved many times** with fresh data. That requires every
assembled problem to be
[DPP](https://www.cvxpy.org/tutorial/advanced/index.html#disciplined-parametrized-programming)-compliant,
so cvxpy can cache its canonicalization across solves.

Two consequences that are easy to violate by accident:

- **`Problem.update` mutates in place and returns `None`.** There is only ever
  one problem; a second `update` overwrites the first. `Problem` is
  `frozen=True`, which stops attribute rebinding but deliberately not mutation
  of the cvxpy Parameters it holds. Do not change this to copy semantics.
- **`Builder.build` raises `CvxBuildError` on a non-DPP problem — a `raise`, not
  an `assert`.** `assert` is stripped under `python -O`, and DPP compliance is
  the invariant the whole caching story rests on.
  `tests/test_markowitz/test_builder.py` pins this by running the check in a
  real `python -O` subprocess.

## Repository layout and ownership

This repo is **rhiza-managed**: `.rhiza/template.yml` points at
`jebel-quant/rhiza` (currently `v1.8.0`) and a large part of the development
infrastructure is synced from there. Knowing which half you are editing matters,
because a change to a template-owned file is reverted by the next
`/rhiza:update`.

**Locally owned — edit freely:**

| Path | What |
| --- | --- |
| `src/cvxmarkowitz/` | the library |
| `tests/` | the test suite (except `tests/test_rhiza_packaging.py`) |
| `experiments/` | standalone research scripts, not part of the package |
| `pyproject.toml` | manifest, tool config, dependency groups, `[tool.rhiza-task]` |
| `README.md`, `mkdocs.yml` | project docs and site nav |
| `.rhiza/template.yml` | which template ref this repo tracks, and its `exclude:` list |
| `SECURITY.md`, `.github/rulesets/*.json` | excluded from the sync in `.rhiza/template.yml`, maintained here |
| `.github/ISSUE_TEMPLATE/`, `.github/DISCUSSION_TEMPLATE/` | not delivered by the template |
| `copyright.txt`, `portfolio.png` | local extras |

**Template-owned — fix upstream, not here:** `Makefile`, `ruff.toml`,
`pytest.ini`, `.pre-commit-config.yaml`, `.bandit`, `.editorconfig`,
`.gitignore`, `.python-version`, `cliff.toml`, `LICENSE`, the `rhiza_*.yml`
workflows and the other synced files under `.github/`, `.rhiza/` apart from
`template.yml`, `docs/index.md`, `docs/mkdocs-base.yml`,
`docs/development/rhiza.md` and `tests/test_rhiza_packaging.py`.

The authoritative list is the `files:` block of `.rhiza/template.lock` — 29
paths, machine-generated, do not hand-edit.

**The extension points** are where repo-specific behaviour goes instead:

- `[tool.rhiza-task]` in `pyproject.toml` — settings that differ from the task
  runner's defaults. This is where `coverage-fail-under = 100` lives, raising the
  default of 90; `typechecker = "both"`, which keeps `mypy --strict` running
  alongside `ty`; and the CI OS matrix. Each entry carries a comment saying why.
- `local.mk` — repo-specific make targets, picked up by the `Makefile`'s
  `-include`. Not gitignored; none exists today.
- a `rhiza_task.tasks` entry point — repo-specific tasks for the runner.

The `Makefile` itself is a template-owned shim that forwards every target to a
pinned `rhiza-task` release; nothing appended to it survives a sync.

## Commands

Always go through `make`, which runs each target as a task of the pinned
`rhiza-task` release; the flags, thresholds and exclusions live in those tasks
and in `[tool.rhiza-task]`, so invoking the tools directly measures something
else.

| Command | What it runs |
| --- | --- |
| `make install` | create `.venv` from `uv.lock`, install pre-commit hooks |
| `make test` | pytest with the 100% coverage gate |
| `make fmt` | the full pre-commit suite (ruff, markdownlint, bandit, actionlint, …) |
| `make typecheck` | `ty` **and** `mypy --strict` over `src/` |
| `make docs-coverage` | interrogate, at a 100% minimum |
| `make deps` | deptry |
| `make security` | bandit |
| `make rhiza-test` | the template's structural checks (pyproject, README, docstrings), via `pytest-rhiza` |
| `make all` | everything CI runs |
| `make help` | the full target list |

## Conventions

**Both type checkers matter.** `pyproject.toml` treats cvxpy as untyped for
mypy, because its functional atoms are exported dynamically and `mypy --strict`
reports spurious errors at every call site. The cost is that every cvxpy symbol
is `Any` to mypy — so mypy's "no issues found" covers the dataclass plumbing and
the numpy edges, *not* the optimisation semantics. `ty` covers those. Do not
drop `typechecker = "both"` from `[tool.rhiza-task]` on the grounds that mypy
passes; without it the runner falls back to `ty` alone.

**Use the constants in `names.py`.** `DataNames`, `ModelName`, `ConstraintName`
and `ParameterName` exist so that a key is spelled once. Indexing `data`,
`parameter` or `kwargs` with a string literal that has a constant is a bug even
when the strings happen to agree today: presence checks iterate the constants,
so a later rename splits the two paths silently.

**A model must declare every keyword its `update` consumes.** `Problem.update`
guards inputs by walking `Model.keywords`, which defaults to the keys of
`data`. If a model reads a keyword backed by `parameter` instead — as
`ExpectedReturns` does for `mu_uncertainty` — it **must** override `keywords`,
or a caller who omits that keyword gets a bare `KeyError` rather than a
`CvxDataError`.

**A model must also declare the dimensions its data implies.**
`Model.dimensions` is abstract for the same reason `keywords` exists: `update`
zero-pads short input up to the compiled size, so a payload that describes two
assets to the risk model and four to the bounds does not fail on its own -- it
leaves the padded tail riskless and unbounded and the solver empties the
portfolio into it. `Problem.update` collects the `(variable, size)` claims of
every model and rejects the payload before writing a single value. A model that
consumes a keyword without declaring its size reopens that hole silently.

**Everything raised derives from `CvxError`.** `CvxDataError`, `CvxBuildError`
and `CvxSolverError` split the failure modes by whether retrying helps; the
table in `README.md` is the contract. `tests/test_markowitz/test_public_api.py`
enforces that no exported exception escapes the tree.

**The risk package owns its own defaults.** `Builder` calls
`cvxmarkowitz.risk.default_risk_model` rather than naming `FactorModel` or
`SampleCovariance` itself, so adding a default is a change to `risk/`, not to
the abstract base class. `Bounds` is still imported directly by `builder.py` on
purpose — it is unconditional structure, not a choice among alternatives.

**Both gates are at 100% and should stay there.** Test coverage
(`coverage-fail-under = 100` in `[tool.rhiza-task]`) and docstring coverage (interrogate). New code
needs tests and docstrings in the same change.

**Tests are grouped by behaviour, not mirrored onto modules.** `tests/` does not
follow the one-test-file-per-source-module convention; the opt-out is recorded
in `[tool.check_test_layout]` in `pyproject.toml`, with per-module coverage
guaranteed by the 100% gate instead. The suite uses no mocks — keep it that way,
and assert behaviour rather than implementation.

**`experiments/` is scratch work.** It sits outside every gate except `make fmt`
(`typecheck`, `deps` and `security` scope to `src/`, `docs-coverage` to `src/`
and `tests/`). If
something there earns a stability guarantee it belongs in `src/cvxmarkowitz/`.

## Release

The version is not written down anywhere. `[project]` declares
`dynamic = ["version"]` and hatch-vcs (`[tool.hatch.version] source = "vcs"`)
derives it from the newest git tag, so a checkout that cannot see the tags
builds a dev version — any job that builds a distribution needs
`fetch-depth: 0`. `bump-my-version` reads the same tag via `git describe` to
propose the next one; `[tool.bumpversion]` carries no `current_version` and no
files to rewrite. The release workflow commits and tags itself, so `commit` and
`tag` are both `false` there.

A pushed tag `vX.Y.Z` runs `.github/workflows/release.yml`, which is owned here (the
template's `rhiza_release.yml` is excluded in `.rhiza/template.yml`). It checks the tag
is on `main` and newer than every earlier one, runs `make dist-check`, checks the
distributions carry the tag's version, attests an SBOM and build provenance, and
publishes the GitHub release with git-cliff notes and those files.

The package is **not published to PyPI**: `release.yml` has no PyPI job. Publishing
would need a trusted publisher registered on PyPI for `release.yml` and the `release`
environment, then a job like the one in cvxgrp/cvxcla's `release.yml`.
