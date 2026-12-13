# Migration: NatureNet repository split (2026-12)

Nothing you run has to change; keep using SIT_FUSE's pixi environment (`/home/nlahaye/SIT_FUSE/.pixi/envs/default`)
with `naturenet/config/v2/...` paths.

* `src/naturenet/config/v2` is a directory symlink to `../naturenet-marine-studies/config/v2` (check out
  naturenet-marine-studies next to this repository).
* `Bmu_2015CA.augmented.land_jittered.csv`, `Whales_Summary`, `Sharks_Summary` -> naturenet-marine-studies `data/`.
* `naturenet.misc.launcher_progress` -> `local_launcher.progress` (forwarder kept); drivers use `local_launcher`.
* `from sit_fuse.utils import read_yaml` -> `from naturenet.config_io import read_yaml` (same loader).
* Archived (naturenet-archive, original paths): see `migration_map.csv`.
