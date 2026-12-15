"""
Terrestrial environment scenes (DEM terrain, MODIS NDVI / snow, CLMS land cover) for SIT-FUSE and NatureNet.

Mirrors naturenet.environment.cmems_env: same Grid, same zarr scene store, same ``<tag>_scene_index.csv``,
``<tag>_env_meta.json`` and ``<tag>_sitfuse_data_block.yaml`` outputs, so env_data_format, SceneStack and the
SIT-FUSE configs treat marine and terrestrial scenes identically. Inputs are local files pulled by eo-data-pull
(earthaccess / AppEEARS / CLMS HTTP); nothing here downloads.
"""
