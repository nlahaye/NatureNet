# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- `telemetry.weighed_condition`: links a published table of weights of elephant seals to tracked trips (order of deployment, trip length, age,
  pup), and tests drift rate, condition at the start, route, pups, movement states and rewards against weight gained in kilograms.
- `telemetry.body_condition`: what drift rate at sea goes with (the turn for home, keeping to one's own route, condition at the start,
  giving birth afterwards, warm years), with chance levels from trips shuffled within trip type.
- `models.irl.trip_phases`: whether the hidden modes of finished `destination_reward` models stand for phases of a trip and for a change in
  body condition, whether animals fatten where the reward is high, and the directions that free action values add.
- `models.irl.trip_goals`: aims `course_day<D>` (the course taken again on day D), `aim --kinds`, and joined windows such as `30-inf`.
- `models.irl.destination_reward`: `use_models`, `block_deg` per model (360: free directions without place), and deadline terms beside a
  planned reward.
- `models.irl.trip_goals`: aims `course` (constant compass course, a rhumb line) and `course_reset` (taken again some days after departure),
  chosen with `trip_goals.kinds`. The earlier rival `heading` held the starting bearing of the shortest line, which passes a far place on
  its poleward side; comparisons of `goal` with `heading` on long trips should be read again with `course`.
- `models.irl.trip_goals`: terms `deadline:date` and `deadline:length` for `destination_reward` (days late for the usual return if the animal
  goes home from a cell), stage `aim` (each trip keeps a hidden aim on top of a finished model, steered to as a place or as a compass
  course, with equal numbers of weights) and stage `summary` (date against length of trips, gains by window, type and region, simulated trips).
- `models.irl.departure`: `depart:coast@<colonies>`, what some colonies do differently (`departure.colonies`).
- `models.irl.cell_views`: `from_day` beside `until_day`, so a view can have its own weights in a window of days.
- `models.irl.destination_reward`: simulated trips also report `home_error_km`, the error of the distance to home.
- `models.irl.departure`: terms of the first days of a trip for `destination_reward` (`depart:heading` one shared compass course,
  `depart:coast` following a coast line, `depart:offshore` only away from it, `start_own` / `goal_own` the animal's own earlier trips, `_other` those of other animals) and
  stage `summary`, which reads the miss, course and score of the first days and the simulated trips by trip type.
- `models.irl.cell_views`: `average` (the same season of other years instead of the actual date) and `until_day` (a view that acts only
  in the first days of a trip).
- `models.irl.destination_reward`: `reuse` takes a list of earlier runs; `states` in a model limits it to some numbers of states.
- `models.irl.map_swirl`: `new_uids: <pattern>` (animals of one table, for example one study area, are scored and the others fitted) and
  `pool: <manifest>` (two kinds of animals fitted together, columns `kind_a` / `kind_b`, movement terms `<term>_by` of the second kind's own).
- `models.irl.lenses`: a run may be a list of configs read as one (both directions of a transfer).
- `models.irl.animal_readings`: finished fits read against age and other traits, time on the collar, unusual years, species, human-influence
  weights of single animals, fate, and whether modes mean the same in two species.
- `models.ssf.class_columns`: SIT-FUSE, k-means and shuffled classes beside choice tables (`layers_classes.parquet`).
- `models.ssf.snow_predators`: nested and mixture choice models of published snow and predator step tables without coordinates.
- `telemetry.route_memory`: what migrating land animals keep of earlier years: own route against the routes of others and a mirrored
  route (`route`), keeping to one line against reordered moves (`line`), own dates against the calendar (`dates`), each first tried on
  simulated animals (`known`), whose result decides how `summary` reads the tests.
- `models.ssf.track_memory`: terms of memory by age beside step-selection choice tables (`layers_memory.parquet`, map_swirl
  `own_join`): own places of the last weeks, of this season in earlier years and of other seasons, earlier years of other animals,
  regularly used sites, conditions about a month ago and usual ones, and the average year. Only fixes before the step are used.
- `models.irl.lenses`: optional `only: <column>` of a question, to read it on the steps where that column is above 0.
- `telemetry.course_correction`: what a travelling animal knows about its position. Reaction to past sideways pushes of the currents
  (`push`: aims at home anew, keeps its heading, returns to its line; checked by swapped pushes, other years and simulated animals in
  `gate`), precision of the course against distance to home (`aim`), and the pull of its own earlier route against routes of others
  (`route`).
- `models.ssf.step_views`: continuous views of the environment and of the decision context beside step-selection choice tables
  (`layers_views.parquet`, joined with map_swirl `own_join`), as the marine `cell_views` on drawn cells: mean along the straight
  path (`pa_`), front size (`fr_`), gradient along the move (`up_`), closeness to the decayed mean of recent start conditions
  (`mf_`), the same date in another year as a control (`wy_`, `wypa_`), more day-of-year harmonics (`sm_`), change since a lag
  (`pk_<c>_d`) and the phase of the animal's own migration from `telemetry.migration_timing` segments (`mg_`, retrospective).
  Past-only scenes; channels not in the scenes warn and are left out; kept unless `--force`.
- `environment_views read`: optional `views.out_dir`, so a reading can sit beside an earlier one in the folder of the fits.
- `models.irl.cell_views` and `destination_reward` views: descriptions of the environment as one-step terms at the candidate
  cells, from the scene of the step's date (value in the cell, mean along the path, fronts and the gradient along the move,
  memory of recent conditions, each also from the wrong year); stages `views` and `views_summary` read them together
  (preferences in named variables, share explained, agreement between views, the same modes or not, weights); `cells` adds
  cell files without changing the steps; `extends` takes a list.
- `environment.point_cells`: SIT-FUSE continuous features (encoder output, input window, cluster probabilities) averaged onto
  coarse map cells from `export_point_features` at a few pixels per cell, in the layout of `cell_stack`.
- `models.irl.destination_reward`: `forward` settings of the move between cells, all off by default: maps as density
  (`map_density`), landing points from the movement kernel (`landing: kernel`), a look-ahead with headings
  (`lookahead_headings`), hiql directions from the true position (`directions: true_bearing`); `reuse` of unchanged fits,
  `extends` for settings files, `compare_with` tables beside an earlier run (`forward_check_*.csv`), saved state for long fits.
- `map_swirl` look-ahead (`plan`) weighs each next move among the drawn cells by the mode's own distance, turn (heading into the
  cell) and time terms, as in the marine grid check; `plan.kernel: false` keeps the older flat look-ahead without heading.
- `telemetry.migration_timing`: when animals shift range (migrant or resident per animal-year, departure and arrival in spring and
  autumn, from displacement and from elevation), Daymet snow-off and first snow and NDVI green-up at the ranges and along the route,
  timing models (calendar, snow, green-up, both) left out one animal at a time, tracking of snow across years, partial migration,
  and wolves beside caribou. `known` is a gate on simulated animals with known dates.
- `models.ssf.line_paths`: seismic lines along the straight path of each used and drawn step (near, along, crossing), the same with
  dated lines only and with lines moved north (placebo); `--speed`: speed on and off lines per mode and season.
  `layer_features --group paths` writes them beside the choice tables.
- `models.irl.map_swirl`: model terms for reading model types as lenses: `constant_switching` (HMM step selection), `start_from`
  (two modes from a one-mode fit, each with its own reward), `plan` (value of the next moves among the drawn cells), `actions`
  (map-free values per direction, place and season), `net` (small network on the measured variables), and `switching` per model.
  Stored fits stay valid. `models.irl.lenses`: questions stated in advance, each lens against a simpler one, on fitted and new animals,
  where each lens sees more, and whether lenses with modes group the same steps. `added_layers`: optional `prefix`.
- `models.irl.destination_reward refine`: continues fits that did not converge (saving their state as they go) and tries more
  planning discounts; `simulate` redoes only models whose fit changed; `summary --suffix`. First fits are kept in `first/`.
- `models.irl.destination_reward`: why simulated trips drift. A one-step reward, a seasonal destination learned from other animals,
  planning through the season, one reward per movement state (map-based SWIRL) and free action values (HIQL-style), all on the same
  steps, cells and movement states; scored on the next step and on where animals are after set numbers of days.
- `models.irl.layered_reward`: `--states K` for the rewards, simulated trips and summary (not only the HMM); `by_states` compares the
  rewards on several numbers of states. `run_cell_reward.hmm`: finished folds are kept and folds can run side by side (`hmm --fold`).
- `telemetry.navigation moon_check`: is a bend toward the moon tied to a visible moon (clear, overcast, dim, below the horizon)?
  Bends that come with clear or overcast weather, moon or not, are controlled for; chance shifts move only the moon.
- `models.irl.mode_levels`: fits with different numbers of modes read together as levels of detail (nesting, readable modes, responses that
  hold at every level). Reads `map_swirl` fits and, with `levels: {source: hmm}`, the HMM states of `layered_reward`.
- `models.irl.environment_views`: rewards built on different descriptions of the environment (measured variables, sensor inputs, encoder
  output, SIT-FUSE classes, k-means) read together: what each prefers, where they agree, what each adds and where it helps.
- `models.ssf.layer_features`: forest (SCANFI, map of a year before the step), seismic-line and snow columns beside ring choice tables,
  with a displaced placebo. `models.irl.added_layers`: which added groups stay, chosen on fitted and checked on new animals.
- `models.irl.map_swirl`: `own_join`, `added_groups`, several `reuse_from` folders, `--fold`. Stored fits stay valid.
- `models.irl.layered_reward`: marine rewards on top of an HMM (own route and style, ocean, navigation cues) and the number of
  movement states, chosen with `map_swirl.choose_k`. `telemetry.navigation`, `telemetry.magnetic_field`, `telemetry.daily_light`.
- `telemetry.rhythms`: `load_animals` is a function again; `daily_light`, `navigation` and `layered_reward` import it.
- `drivers.collect_results`: `explode` also takes a list of records (the rhythm cycles table was empty).
- `models.irl.map_swirl`: one habitat reward for all modes (`share_reward`), more than two modes (`grow`, `max_iter_more`, choice of
  their number), `k_of`, `reuse_from`, scoring on the animals of a second table (`new_animals`), `--model`. Stored fits stay valid.
- `models.irl.mode_count_known`: known-answer tests for these. `models.ssf.ring_candidates`: optional `exclude_animals_of`.
- `telemetry.rhythm_timing`: windows of long tracks for `telemetry.rhythms`, peak hours in solar time, light and moonlight,
  whether peak hours repeat within an animal, and synchrony of pairs. `telemetry.rhythms`: same file as in the marine set.
- `models.ssf.social_features`: partner position at the step start, the same on other days as a control, own home, solar time
  and moonlight for ring choice tables. `ring_candidates`: optional `uids`.
- `models.irl.map_swirl`: `clock` movement term, `slow_days` (lasting modes), `order_by`, `fold_by`, `switching` per model.
  Results and stored fits of existing configs are unchanged.
- `models.irl.mode_profiles`: when and in whom each mode occurs. `models.irl.social_known`: known-answer tests for these models.
- `models.ssf.ring_candidates`: choice sets over map cells (stay, or distance ring x compass sector) for a subset of animals.
- `models.irl.map_swirl`: SWIRL with one reward per hidden mode, linear in measured variables and / or class values, on those
  choice sets, scored on held-out animals; class-state SWIRL (`swirl_ext`) on the same steps for reference.
- `models.irl.map_swirl_known`: known-reward tests of that code on simulated animals.
- `telemetry.cell_size`: compare grid cell sizes on a set of tracks (steps that stay or move, GPS error, terrain detail,
  held-out choice).
- `environment.terrestrial_env`: optional `mask` keeps only cells near the tracks, so fine grids stay affordable.
- `models.ssf.choice_features`: `fine_terrain`, terrain at the exact end points averaged over any square size, and
  `fine_terrain.summary`, 30 m terrain summarised per scene cell (mean slope, steep share, north-facing share, relief).
- `models.ssf.choice_features`: extra reward features on an existing iSSF table (squares, terrain position, climb, darkness,
  season, familiarity, all scene channels, scene and grid cell of each end point).
- `models.ssf.run_choice_benchmark`: parquet tables, `join` for extra feature tables, and named feature `groups`.
- `environment.state_cube`, `environment.state_diagnostics`, `models.ssf.cluster_levels`: what the SIT-FUSE states follow in
  space and time, and how much of each variable survives by number of clusters, clustered inputs and an extra layer (k-means splits or labels of
  trained SIT-FUSE child heads).
- `naturenet.environment.fix_coverage`: share of animal fixes per month whose pixel can get a SIT-FUSE state, with the
  channels that block it. Read-only; run after `assemble` and before training.

### Fixed
- `models.irl.destination_reward simulate`: terms of single animals (`route_own` and others) act in every mode when modes have their own
  rewards; before, only the weight of the first mode was used. Runs so far had no such model.
- `telemetry.audit`: `export.method: chain` follows each fix by the next one at the timestep (+- tolerance). Fixed slots
- `models.irl.destination_reward`: `simulate` stopped at the first SWIRL model with a memory view (two variables shared a name). It now also
  saves after every model, so a stopped run goes on with the models that are missing.
  (still the default) alias with collars on a nearby schedule, e.g. 7 h or 9 h collars in an 8 h export.
- `env_data_format`: the merged state maps appear only when complete.
- `terrestrial_env`: with `gap_fill`, `ndvi_anomaly` uses the climatology of the date each value was observed. It used
  the scene date's, which is undefined where winter is never clear, so the channel stayed empty after NDVI was filled.
  `<tag>_channel_coverage.csv` adds the mean age of gap-filled values.
- `env_data_format`: with `env_meta_json`, SIT-FUSE label rasters that end before the grid's last row / column are padded
  with invalid cells (they were stretched over the full extent when states were looked up). The "No scene files found"
  error names the pattern and points to the `.no_heir` rasters when only those exist.
- `telemetry.ingest` / `telemetry.schema`: the marine telemetry changes (location errors, dive records, marine readers,
  `species` filter, `config_sha`) are back; whole-file copies of the terrestrial versions had replaced them.
- `terrestrial_env`: empty or unreadable cached rasters are rebuilt, a channel that comes out empty everywhere is an error,
  and the new `check` stage reports where one NDVI and one snow date lose their valid cells.
- `scene_stack`: clear error when no scene is complete (was an IndexError in the composite step).
- `aggregate_raster`: rasters coarser than 0.75 of a grid cell returned an all-NaN `count`, so `terrestrial_env` cached
  NDVI and snow as entirely empty on the ~250 m Washington grid (Canada's 0.01 deg grid is unaffected). Delete
  `work/cache/{ndvi,snow}` and rerun after updating.
- `terrestrial_env` writes `<tag>_channel_coverage.csv`, warns about channels that are empty in every scene and marks
  those scenes incomplete; `dynamic.<ch>.gap_fill` fills cloud gaps with the newest earlier value within `max_age_days`.
- `step_hmm` drops covariates missing at every fix with a warning (they were fitted as constants) and records the
  missing share; `run_choice_benchmark` names the missing features when no choice set is complete.
- `terrestrial_env` roads: a set may list several `sources` (paths, layer_pattern, where each), e.g. TIGER + BC Digital
  Road Atlas; the bbox filter now works for files in projected CRSs (BC Albers) and Z geometries are dropped to 2-D.
  `roads.npz` stores a signature of the road config and files and is rebuilt when either changes (first run after
  this update rebuilds it once).
- `aggregate_raster`: rasters that are both projected and about as coarse as the grid no longer fail ("WarpedVRT does not
  permit boundless reads"); this stopped the Washington roads layer.
- `collect_results`: name lists of up to 40 entries are printed instead of only counted.
- `env_data_format` creates its `out_dir`; a fresh `env_clusters/` folder stopped the first run.
- `telemetry.steps rdata`: accepts `mdData_smr` / `crwOut_MD_smr` table names, `scale()` matrix columns and POSIXct
  seconds (read as 1970 before); fails when no table matches; `rdata` declared in the `terrestrial` extra.

### Added
- `naturenet.environment.preprocess_summary`: summary and go / no-go checks of movement preprocessing runs.
- `naturenet.sim.movebench_eval`: MoveBench (release 1.0.0) as a secondary evaluation. `protocol` matches MoveBench
  animals to ours and writes a training CSV without MoveBench test data (test-individual animals and their packmates
  held out; fixes after each temporal-test cutoff dropped); `folds` writes a one-held-out-fold file; `score` runs
  the 2 h models as multi-step rollouts for the 12 h / 1 d / 7 d horizons, scores them with MoveBench's own scorer
  (discrete ensembles) and ranks them against the release baselines, with a no-move check of the scoring path.
  Optional extra `movebench`.
- `naturenet.telemetry`: telemetry ingest (Movebank / CSV) with dataset manifests, capability flags and provenance;
  audit (QC, timestep feasibility, grid-step diagnostics, coverage); cross-species overlap / encounters;
  environment-product coverage with future-information flags (reads the eo-data-pull product manifest CSV);
  pack / herd-grouped fold files in the `get_folds` format.
- `naturenet.models.ssf`: choice-set tables, conditional logit (L2, offsets, SEs), iSSF candidate steps, lion
  encounter context, grouped-CV choice benchmark with grouped bootstrap; `choice_sets` CLI for pre-built tables.
- `naturenet.environment.terrestrial_env`: `epochs` (continuous multi-year layers, latest-before selection, gap
  channels), `disturbance` (annual categorical rasters -> past-only window fractions and years-since), `roads`
  (vector roads -> metric distance transform, distance / road-fraction channels; snapshot flag) stages; scenes are
  rewritten when the channel list or cached inputs change; `env_coverage` `snapshot` kind, `select: latest_before`
  and `future_information` override.
- `naturenet.environment.terrestrial_env`: local rasters (DEM, MODIS NDVI / snow, LC100) -> past-only scenes on a
  regular grid, scene index, env_meta and SIT-FUSE data block; stages gridded by channel x year.
- `naturenet.environment.scene_stack` (historical_replay / past_only / issuance sampling) and `reptax_export`
  (used / available patches and SIT-FUSE embeddings in the Rep_Taxonomy layout).
- `naturenet.sim`: lattice forward simulator, numpy soft value iteration, SWIRL bundle loading with train-only
  transitions, persistence / abstract / planned / clogit policies, scenarios, energy score / coverage / KS / occupancy
  evaluation with grouped bootstrap, synthetic end-to-end test data.

## [1.0.0] - 2026-12-12

- Study configs (`config/v2`) and data moved to naturenet-marine-studies (directory symlink kept).
- Unused one-off scripts and superseded experiments moved to naturenet-archive.
- `read_yaml` from `naturenet.config_io` (no SIT-FUSE import needed); launcher imports from `local_launcher`; `naturenet.misc.launcher_progress` forwards to `local_launcher.progress`.
- Kept: gather_{shark,whale}_env_input_fnames, build_ocean_mask, jitter_*, augment_via_jitter, merge_whale_years, all IRL modules that plan_jobs emits or config/v2 names.
