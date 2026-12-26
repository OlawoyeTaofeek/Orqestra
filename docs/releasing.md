# Releasing Orqestra

Orqestra is published to PyPI by `.github/workflows/release.yml`, using PyPI Trusted Publishing: GitHub proves which
repository and workflow is publishing, so no API token is created or stored. Once a version is on PyPI, every Python
installer can install it: `pip install orqestra`, `uv add orqestra`, `poetry add orqestra`, `pipx install orqestra`
(for the `orqestra` command), `pdm add orqestra`.

Status (checked 2026-12-19): the name `orqestra` is free on pypi.org and test.pypi.org. Nothing has been published yet.

## One-time setup (the repository owner does this)

1. Create accounts on [pypi.org](https://pypi.org) and [test.pypi.org](https://test.pypi.org) (two separate accounts),
   and turn on two-factor authentication.
2. On each site, open *Your account > Publishing > Add a new pending publisher* and enter:
   - PyPI project name: `orqestra`
   - Owner: `OlawoyeTaofeek`, repository: `Orqestra`
   - Workflow name: `release.yml`
   - Environment: `pypi` on pypi.org, `testpypi` on test.pypi.org
3. On GitHub, open *Settings > Environments* and create `pypi` and `testpypi`. Requiring your approval on `pypi` is a
   good idea: then nothing reaches PyPI without a click from you.

## Each release

1. Make sure CI is green on `main`.
2. Set the version in `src/orqestra/__init__.py` (`__version__ = "0.1.0"`), and move the `[Unreleased]` notes in
   `CHANGELOG.md` under that version. Commit and push.
3. Try it on TestPyPI first: *Actions > Release > Run workflow*. Then, in a fresh environment:

   ```bash
   pip install --index-url https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ orqestra
   python -c "import orqestra; print(orqestra.__version__)"
   ```

   TestPyPI, like PyPI, refuses a version it already has: change the version (for example `0.1.0rc1`) to try again.
4. Publish a GitHub release with the tag `v` + the version (`v0.1.0`). The workflow runs the tests, checks that the tag
   matches the version, builds the wheel and source archive, installs the wheel alone to make sure it works, and
   publishes both files to PyPI.
5. Change the README's install line to `pip install orqestra`.

## Other channels, after the first PyPI release

- **conda-forge**: a recipe in a pull request to `conda-forge/staged-recipes`, built from the PyPI source archive. After
  it is merged, `conda install -c conda-forge orqestra` works and a bot opens an update for each new PyPI release.
- **Docker image** for `orqestra ui`: only if people ask for it; `pipx install orqestra` already gives the command.
