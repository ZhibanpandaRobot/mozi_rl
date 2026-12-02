# Versioning and compatibility

[中文](../zh/版本策略.md) · [Documentation index](index.md)

The project version in `pyproject.toml` is package metadata; it does not by itself imply a published release. During 0.x, training interfaces, configurations and policy contracts may change. Describe breaking changes and migration steps in release notes. Before 1.0, define stable public interfaces; thereafter use major, minor and patch versions for incompatible changes, compatible features and compatible fixes respectively.

Package, robot model, actuator configuration and runtime policy formats have separate compatibility requirements. Record the source revision, Python and dependency versions, task and robot configuration, relevant model hashes, tests and known limitations for a release. Never silently change a policy contract or claim simulation results as hardware validation. Review code, model and data redistribution rights separately.

Record user-visible changes in release notes when publishing a version. Do not invent historical releases.
