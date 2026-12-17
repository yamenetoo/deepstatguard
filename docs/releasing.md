# Release checklist

The repository is published. For v0.5.0, review the current CI run, validate the wheel and inspect the rendered documentation. Build with `python -m build` and check with `python -m twine check dist/*`. Test in an isolated environment. After approval, create an annotated `v0.5.0` tag and GitHub pre-release with the verified distribution artifacts. PyPI publication requires separate package-name, ownership and authentication checks. Do not claim production certification, Google affiliation, or validation that has not been performed.

See [validation](validation-v5.md) and [contributing](../CONTRIBUTING.md).
