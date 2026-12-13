# NatureNet
Connecting learned remote-sensing- and inSitu-based features to dynamic inverse reinforcement learning for interpretable cognition and movement modeling at scales ranging from individual animals to a given ecosystem. Aiming to provide a basis for modeling in marine and terrestrial environmnents.

Currently linking with https://github.com/nlahaye/SIT_FUSE for Remote-Sensing-based representation learning, but is built to be somewhat source agnostic.

Plans to add connections to https://github.com/SimonDedman/MarSpatAuto for marine insitu-based feature incorporation as a subsequent step.

## Terrestrial pilot (telemetry, choice models, forward simulation)

New packages for the wolf / caribou, lion / zebra and Washington choice-set studies; the study configs and
local-launcher plans live in `naturenet-terrestrial-studies`:

* `naturenet.telemetry` - ingest with dataset manifests and capability flags, audit, cross-species overlap,
  environment coverage (reads the eo-data-pull product manifest CSV), pack / herd-grouped folds.
* `naturenet.models.ssf` - choice sets, conditional logit, iSSF candidate steps, grouped-CV choice benchmark.
* `naturenet.environment.terrestrial_env` - DEM / MODIS / LC100 rasters to past-only scenes + SIT-FUSE data block;
  human-footprint stages: `epochs` (GHSL / LC100 built-up), `disturbance` (CanLaD, past-only windows), `roads`
  (vector roads -> distance and density);
  `scene_stack` (time-aware sampling) and `reptax_export` (Rep_Taxonomy inputs).
* `naturenet.sim` - lattice forward simulation of SWIRL fits and baselines, scenarios and evaluation.

`pip install -e .[terrestrial]`; tests: `python -m pytest src/naturenet/telemetry src/naturenet/models/ssf
src/naturenet/environment/terrestrial_env src/naturenet/sim` (run from `src`).
