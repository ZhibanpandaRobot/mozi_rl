# Contributing

[中文](docs/zh/贡献指南.md)

Original contributions use the [MIT License](LICENSE). Credit upstream code, models and data in the [third-party notices](docs/en/licenses.md).

- Describe the purpose of a change, its scope and how you tested it. Keep credentials, personal paths, training weights, logs and generated artifacts local.
- Document the source, version and contract tests for changes to robot geometry, motor parameters, joint limits, actions and observations. Identify simulation results explicitly.
- Give reproducible test commands and list any checks that require unavailable GPUs, hardware or dependencies.
- Preserve upstream copyright and licensing terms. Verify redistribution permissions for assets. Place documentation images and videos in `docs/media/` and record their source, author and license; keep personal footage and generated outputs local.
- Keep device credentials and sensitive device details out of public issue reports.

## Development checks

Different parts of `mozi_rl` require different environments. Run the highest tier available to you and note any skipped tiers in your pull request:

| Tier | Required environment | Command(s) | Purpose |
| --- | --- | --- | --- |
| **1. Static & docs** | Python 3.12 + `ruff` | `python -m compileall -q rl tools`<br>`ruff check rl tools` | Syntax, undefined names, relative Markdown links (runs in GitHub Actions CI). |
| **2. CPU unit tests** | Python 3.12 + `numpy`, `mujoco`, `pytest` | `python -m pytest -q rl/core/tests/test_urdf_builder.py rl/tasks/walk/tests/test_contract.py` | URDF/MJCF contract and walk/standup joint-limit contract checks (runs in CI). |
| **3. Environment preflight** | Conda `mozi_train` (CPU or GPU) | `python -m rl.scripts.doctor` | Verifies MOZI V1.0 MJCF audit, mass/DoF, and installed BAM/CUDA versions. |
| **4. SuperMimic, walk & standup tests** | Conda `mozi_train` + pinned BAM (`62bd8ce1`) | `python -m rl.scripts.test` | Export contract, ONNX/PyTorch parity (`max err < 1e-4`), Sim2Real DR & stress checks. |
| **5. Sibling runtime contract** | `mozi_train` + sibling `../mozi_runtime/` | `python -m pytest -q ../mozi_runtime/tests/test_policy_publication.py` | Verifies `policy.json` (`mozi.policy/v2`), ONNX hashes, observation/action layout, and deployment packaging. |
| **6. Real-hardware verification** | Physical MOZI V1.0 + UNO Q | Follow [docs/en/safety.md](docs/en/safety.md) & `mozi_runtime/docs/en/deployment.md` | Supervised stand/gantry bring-up with hardware power cutoff (never automated in CI). |

Use the Python 3.12 training environment described in the [installation guide](docs/en/tools.md); the uv base environment alone does not include the full test dependencies. From the repository root run:

```bash
python -m rl.scripts.test
```

For SuperMimic observation, action or ONNX metadata changes, additionally compare exported ONNX and PyTorch outputs (maximum error below `1e-4`) and run `tests/test_supermimic_policy.py` in the sibling runtime checkout. Record any checks that could not be run.

## Rights and provenance of contributions

By submitting an original contribution for inclusion, you represent that you have the right to submit it under the repository's MIT terms and agree that it may be distributed under those terms. If your employer or another party owns the work, obtain any necessary permission first. This policy does not replace or relicense existing third-party material.

For third-party code or assets, identify the exact source and version, rights holder, license or permission, local files, modifications, and required notices. Submit them only when redistribution is permitted and their terms are compatible with the intended distribution; retain applicable license texts, copyright statements and notices. Do not submit proprietary material, personal footage, datasets, weights, CAD or calibration data without the necessary rights. Do not include secrets or sensitive personal information. Maintainers may ask for evidence of permission or decline a contribution when provenance is unclear. Do not publish license-restricted material merely to demonstrate a problem; coordinate privately with the maintainers instead.

For vulnerability reporting, see [SECURITY.md](SECURITY.md). The lightweight GitHub CI checks syntax only; it does not replace the tests above or GPU, export, runtime and hardware verification.
