# Initial GitHub release checklist (0.4.0)

Proposed destination: `https://github.com/yamenetoo/deepstatguard`.
The GitHub repository and any release tags must be created by an authorized maintainer. The source archive itself does not create a repository, execute cloud services or publish to PyPI.

## Before publishing

- Review the proposed MIT license and author/citation metadata; confirm your right to distribute all included material.
- Confirm the account and repository name. Review the archived examples; only synthetic and educational dataset-derived aggregate outputs are intended for inclusion.
- Inspect staged files and ensure no tokens, personal datasets, model credentials or local SQLite journals are included.
- Check the current package-name availability separately before publishing on PyPI.
- Use GitHub Actions to validate the supported Python versions, optional TensorFlow/PyTorch backends and source/wheel packaging. Local validation is not a substitute for CI or a real cloud/GPU test.

## First push from PowerShell

Run in the extracted `deepstatguard` folder containing `pyproject.toml`:

```powershell
gh auth status
gh api user --jq .login
git --version
git init -b main
git add .
git status --short
git commit -m "Initial research software release v0.4.0"
gh repo create yamenetoo/deepstatguard --public --source=. --remote=origin --push --description "Statistical auditing, mathematical diagnostics, and anytime risk monitoring for machine learning researchers."
```

Only run the creation command once, after reviewing the staged files, owner and license. If the repository already exists, stop and inspect its contents before configuring a remote; do not force-push. If Git needs an identity, configure your actual `user.name` and `user.email` locally. If GitHub CLI cannot authenticate Git operations, run `gh auth setup-git` first. Do not share device codes or credentials.

```powershell
gh repo edit yamenetoo/deepstatguard --add-topic "deep-learning,machine-learning,statistics,statistical-inference,model-validation,uncertainty-quantification,conformal-prediction,confidence-sequences,e-processes,production-monitoring,mlops,data-drift,pytorch,research-software,python"
```

## After CI succeeds

Review CI logs, check the rendered README and citation metadata, and run a real Colab/TensorFlow and cloud integration smoke test when possible. A pre-release can then be created with an annotated `v0.4.0` tag and the tested wheel attached. Do not claim production certification or a Google affiliation. No automatic release or PyPI publishing workflow is included.
