"""
Telemetry ingestion, quality control, coverage / overlap audits and split manifests.

    python -m naturenet.telemetry.ingest       -y <dataset>.yaml     # source CSV -> canonical tracks + manifest
    python -m naturenet.telemetry.audit        -y <audit>.yaml       # QC, sampling, timestep feasibility, coverage
    python -m naturenet.telemetry.overlap      -y <overlap>.yaml     # cross-dataset spatial / temporal overlap
    python -m naturenet.telemetry.env_coverage -y <coverage>.yaml    # product manifest vs telemetry periods / extent
    python -m naturenet.telemetry.splits       -y <splits>.yaml      # grouped / temporal folds (SWIRL fold format)

Canonical track columns follow the NatureNet movement CSV (uid, timestamp, latitude, longitude), so the cleaned
tables feed naturenet.environment.movement_preprocess_pipeline directly. Dataset capabilities (choice sets,
ordered trajectories, georeferencing, ...) are declared in a manifest and checked by every workflow
(naturenet.telemetry.schema.require).
"""
