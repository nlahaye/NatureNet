"""
Dataset manifests, capabilities and the canonical track schema.

A dataset manifest (JSON, written by ingest / choice-set loaders) records where the data came from and what it can
support. Workflows call ``require(manifest, "<workflow>")`` so an unsupported analysis fails with a clear message
instead of producing a silently invalid result (e.g. spatial rollouts on choice sets without coordinates).
"""
from __future__ import annotations

import dataclasses
import json
import os
from typing import Iterable

SCHEMA_VERSION = "0.1"

# Canonical track table (NatureNet movement CSV names + provenance / grouping columns).
TRACK_COLUMNS = ["dataset_id", "species", "uid", "deployment_id", "group_id", "timestamp", "latitude",
                 "longitude", "sensor_type", "source_row"]
REQUIRED_TRACK_COLUMNS = ["uid", "timestamp", "latitude", "longitude"]
# Per-fix location error (naturenet.telemetry.location_error), kept when ingest has a `location_error:` block.
LOCATION_ERROR_COLUMNS = ["lc", "semi_major", "semi_minor", "err_orient", "err_source", "sd_east_m", "sd_north_m"]

CAPABILITIES = ("choice_sets", "georeferenced_locations", "timestamps", "ordered_trajectories",
                "observed_encounters", "joint_species_tracks", "group_ids", "step_metrics",
                "location_error", "dive_records")

# What each workflow needs. Keep in sync with the study plans (naturenet-terrestrial-studies/config/plans).
WORKFLOW_REQUIREMENTS = {
    "fit_choice_model": ("choice_sets",),
    "fit_trajectory_irl": ("ordered_trajectories", "georeferenced_locations", "timestamps"),
    "annotate_environment": ("georeferenced_locations", "timestamps"),
    "build_candidate_steps": ("ordered_trajectories", "georeferenced_locations", "timestamps"),
    "evaluate_spatial_rollouts": ("ordered_trajectories", "georeferenced_locations", "timestamps"),
    "encounter_conditioned_choice": ("choice_sets", "observed_encounters"),
    "interaction_analysis": ("joint_species_tracks", "georeferenced_locations", "timestamps"),
    "telemetry_audit": ("georeferenced_locations", "timestamps"),
    # regular-interval step lengths / turning angles (with or without coordinates, e.g. the coordinate-free
    # Washington Predator-Prey Project HMM tables): naturenet.models.hmm.step_hmm
    "fit_step_hmm": ("step_metrics", "ordered_trajectories", "timestamps"),
    "augment_location_error": ("georeferenced_locations", "timestamps", "location_error"),
    "dive_analysis": ("dive_records", "timestamps"),
}


class CapabilityError(RuntimeError):
    """Raised when a dataset does not support the requested workflow."""


@dataclasses.dataclass
class Capabilities:
    choice_sets: bool = False
    georeferenced_locations: bool = False
    timestamps: bool = False
    ordered_trajectories: bool = False
    observed_encounters: bool = False
    joint_species_tracks: bool = False
    group_ids: bool = False
    step_metrics: bool = False
    location_error: bool = False     # per-fix error ellipse (Argos / GPS / SSM standard errors)
    dive_records: bool = False       # per-dive table (naturenet.telemetry.dives)

    @classmethod
    def from_dict(cls, d):
        d = dict(d or {})
        unknown = set(d) - set(CAPABILITIES)
        if unknown:
            raise ValueError(f"unknown capabilities {sorted(unknown)}; known: {CAPABILITIES}")
        return cls(**{k: bool(v) for k, v in d.items()})

    def to_dict(self):
        return dataclasses.asdict(self)


def capabilities_of(manifest_or_caps) -> Capabilities:
    if isinstance(manifest_or_caps, Capabilities):
        return manifest_or_caps
    if isinstance(manifest_or_caps, (str, os.PathLike)):
        manifest_or_caps = read_manifest(manifest_or_caps)
    caps = manifest_or_caps.get("capabilities", manifest_or_caps)
    return Capabilities.from_dict(caps)


def require(manifest_or_caps, workflow: str | None = None, needs: Iterable[str] = ()):
    """Raise CapabilityError unless every capability ``workflow`` (and ``needs``) requires is present."""
    caps = capabilities_of(manifest_or_caps)
    req = list(WORKFLOW_REQUIREMENTS.get(workflow, ())) if workflow else []
    if workflow and workflow not in WORKFLOW_REQUIREMENTS:
        raise ValueError(f"unknown workflow {workflow!r}; known: {sorted(WORKFLOW_REQUIREMENTS)}")
    req += list(needs)
    missing = [c for c in req if not getattr(caps, c)]
    if missing:
        did = manifest_or_caps.get("dataset_id", "?") if isinstance(manifest_or_caps, dict) else "?"
        raise CapabilityError(f"dataset {did!r} cannot run {workflow or 'this step'}: missing {missing}. "
                              f"Declared capabilities: {caps.to_dict()}")
    return caps


def infer_track_capabilities(df, declared=None) -> Capabilities:
    """Capabilities supported by a canonical track table; declared values can only be lowered, never raised."""
    import numpy as np
    have_xy = {"latitude", "longitude"} <= set(df.columns) and bool(
        np.isfinite(df["latitude"]).any() and np.isfinite(df["longitude"]).any())
    have_t = "timestamp" in df.columns and bool(df["timestamp"].notna().any())
    ordered = have_xy and have_t and bool((df.groupby("uid").size() >= 2).any()) if "uid" in df else False
    have_grp = "group_id" in df.columns and bool(df["group_id"].notna().any())
    have_err = "semi_major" in df.columns and bool(np.isfinite(df["semi_major"].astype(float)).any())
    inferred = Capabilities(georeferenced_locations=have_xy, timestamps=have_t, ordered_trajectories=ordered,
                            group_ids=have_grp, location_error=have_err)
    if declared is None:
        return inferred
    dec = Capabilities.from_dict(declared)
    out = {}
    for k in CAPABILITIES:
        inf_v = getattr(inferred, k)
        dec_v = getattr(dec, k)
        # data-derived capabilities: the data must support a declared True; others (encounters, joint tracks,
        # choice sets) are only known from documentation, so the declaration stands.
        if k == "location_error" and k not in (declared or {}):
            dec_v = inf_v                          # data-derived; no declaration needed
        out[k] = (dec_v and inf_v) if k in ("georeferenced_locations", "timestamps", "ordered_trajectories",
                                             "group_ids", "location_error") else dec_v
        if dec_v and not out[k]:
            print(f"WARNING: declared capability {k}=True is not supported by the data; set to False")
    return Capabilities(**out)


def write_manifest(path, manifest: dict):
    manifest = dict(manifest)
    manifest.setdefault("schema_version", SCHEMA_VERSION)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(manifest, f, indent=1, default=str)
    return path


def read_manifest(path) -> dict:
    with open(path) as f:
        return json.load(f)


def read_manifest_or_warn(path, step: str = ""):
    """The manifest, or None after a warning when it does not exist yet (upstream ingest skipped because its raw
    inputs are missing). Callers return without writing anything, so the launcher's `creates` check marks the job
    incomplete and retries it later instead of treating it as done."""
    if path and os.path.exists(path):
        return read_manifest(path)
    print(f"WARNING: {step + ': ' if step else ''}manifest not found, skipping: {path} "
          "(run the ingest step once the raw data are in place)")
    return None


def describe_missing(pattern, limit=10) -> str:
    """Hint for a path / glob that matched nothing: what the folder holds instead (catches renamed downloads)."""
    import glob as _glob
    d = os.path.dirname(os.path.expanduser(str(pattern)))
    if not os.path.isdir(d):
        return f"folder {d} does not exist"
    names = sorted(os.listdir(d))
    if not names:
        return f"folder {d} is empty"
    pat = os.path.basename(str(pattern))
    if _glob.has_magic(pat) is False and any(n.lower() == pat.lower() for n in names):
        return f"folder {d} has the file with different letter case"
    more = f" (+{len(names) - limit} more)" if len(names) > limit else ""
    return f"folder {d} holds: {', '.join(names[:limit])}{more}"
