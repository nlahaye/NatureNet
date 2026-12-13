"""YAML config reading for NatureNet (same behaviour as sit_fuse.utils.read_yaml, without importing SIT-FUSE)."""
import yaml


def read_yaml(fpath_yaml):
    with open(fpath_yaml) as f_yaml:
        return yaml.load(f_yaml, Loader=yaml.FullLoader)
