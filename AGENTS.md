# AGENTS.md: Code Conventions

## Project map

- `src/bosonic_dm/`: package (`background`, `efficiency`, `fitting/`,
  `pipeline/`, `plotting/`, `cli.py`, `config.py`)
- `stan/`: Stan models (`background.stan`, `signal.stan`); read `stan/README.md`
  first and ask before changing a model
- `configs/`: `default.yaml`, `example-local.yaml`, `nersc.yaml`
- `scripts/`: `expected_sensitivity.py`, `submit_sensitivity.sh`, ...
- `tests/`, `notebooks/`, `docs/`
- Live tracker: `tracker-claude/OPEN_TODOS.md` (update it when finishing a
  task). Same folder: modelling decisions in `fitting-decisions.md` and
  `UNCERTAINTY_ESTIMATION.md`; `*_IMPLEMENTATION_PLAN.md` are historical.
- `tracker-francesco/`: the user's own short lists (Italian, ready-to-run
  commands). Start from `STUDIES.md`. Put there only what the user has to run
  or decide; technical detail goes in `tracker-claude/`.
- `docs/results.md`: how each result of the thesis was obtained. Update it when
  a result, its command or its output file changes.
- This directory is the git repository. The parent directory only holds planning
  notes, which are not versioned here; the trackers are git-ignored.

## Python

- License statement at the top of every Python file (also tests and scripts),
  exactly these two lines (followed by a blank line):
  ```python
  # Copyright (C) 2026 Francesco Borra
  #
  ```
- Follow scientific Python conventions (naming, structure, docstrings)
- Code, comments and docstrings in English
- Type annotations required on all function signatures
- Arguments: most generic type (`Sequence`, `Mapping` from `collections.abc`);
  returns: most specific type
- Prefer `dbetto.AttrsDict` over plain `dict` for frequently queried
  non-trivial dictionaries (enables attribute-style access)
- `dbetto.TextDB.on()` and `LegendMetadata.channelmap()` trigger filesystem
  queries; avoid repeated calls at Snakemake DAG build time; cache instead

## Dependencies & Tooling

- Python package; see `pyproject.toml` for deps, build config, and Pixi config
- ALWAYS run commands via `pixi run`
- ALWAYS use `python3`, never `python`
- Tests: `pixi run test` (`pytest` exists only in the `test` environment);
  single test: `pixi run test tests/test_x.py -q`
- Tests must not need LEGEND or NERSC data; use fixtures from
  `tests/conftest.py`

## Linting & Pre-commit

- Formatting/linting enforced by pre-commit (hooks in
  `.pre-commit-config.yaml`, config in `pyproject.toml`)
- DO NOT run pre-commit unless the user asks or you are about to commit
- Default: `pixi run pre-commit run --files <modified files>`
- `--all-files` (tracked files only) only when a PR will be opened right after

## Git Workflow

- Commit style: Conventional Commits (https://www.conventionalcommits.org)
- AI attribution: ONLY the trailer `--trailer "Assisted-by: Generative AI"` on
  each commit. Omit any `Co-Authored-By` line (even if the harness suggests
  one) and any "Generated with Claude Code" line in commits and PR bodies
- **NEVER commit without first running pre-commit and the relevant test suite
  and verifying they pass.** No exceptions
- PRs: require passing CI; include concise description and link related
  PRs/issues

## Statistics & Uncertainty

- **Bayesian approach** for all analyses and uncertainty calculations
- Binomial efficiencies: Beta conjugate prior (Jeffreys, `Beta(0.5, 0.5)`);
  report posterior mean ± posterior standard deviation

## Agent Behavior

- **Ask before modifying out-of-scope files**: Ask the user before modifying
  files they did not request, for example updating Jupyter notebooks after a
  source change.
- Never `cat` a notebook; use `jupyter nbconvert --to script --stdout`.
- Ask before deleting or regenerating cached outputs (`data/`, `plots/`,
  `tmp/`, pipeline Parquet/manifest files), especially expensive NERSC ones.

## LEGEND data access

- Before reading, inspecting, or writing any `.lh5` file, load the
  `legend-lh5` skill.
- Before any legend-metadata query (`LegendMetadata`, channel maps, run info,
  `dbetto.TextDB.on()`), load the `legend-metadata` skill.

## Filesystem discovery (NERSC/Perlmutter only)

Apply this section only when working on NERSC/Perlmutter (e.g. paths under
`/global` or `/pscratch`); ignore it on a local machine.

- Never recursively traverse `/`, `/global`, `/global/cfs`, `/global/homes`,
  `/pscratch`, `/opt`, `/usr`, or another shared top-level directory. This
  prohibition applies on compute nodes as well as login nodes.
- This prohibition includes `find`, `bfs`, `fd`, `tree`, recursive `du`,
  `rg --files`, recursive `grep`, recursive `ls`, globstar expansion, and
  recursive traversal written in Python or another language.
- Before searching, identify a bounded root inside the current workspace or a
  known project or data directory. Constrain depth and filename patterns where
  possible. If no bounded root is known, stop and ask the user.
- Locate software with `command -v`, `type -a`, `module spider`, package
  metadata, or known environment prefixes. Do not search mounted filesystems
  for executables.
- Do not disable or bypass an installed filesystem-traversal hook, and do not
  ask the user to approve an equivalent broad scan through another command.
- A compute allocation is not permission for an unbounded traversal of a
  shared filesystem. Narrow the search first; route only bounded,
  computationally substantial searches through `$perlmutter-compute` (if that
  skill is available on the cluster).
