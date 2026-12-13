# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [1.0.0] - 2026-12-12

- Study configs (`config/v2`) and data moved to naturenet-marine-studies (directory symlink kept).
- Unused one-off scripts and superseded experiments moved to naturenet-archive.
- `read_yaml` from `naturenet.config_io` (no SIT-FUSE import needed); launcher imports from `local_launcher`; `naturenet.misc.launcher_progress` forwards to `local_launcher.progress`.
- Kept: gather_{shark,whale}_env_input_fnames, build_ocean_mask, jitter_*, augment_via_jitter, merge_whale_years, all IRL modules that plan_jobs emits or config/v2 names.
