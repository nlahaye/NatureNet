"""Synthetic check of naturenet.environment.level_counts (fine -> parent -> coarse counts, scenes and tracks)."""
import json
import os
import tempfile
import unittest

import numpy as np
import pandas as pd

from naturenet.environment import level_counts as LC


class TestLevelCounts(unittest.TestCase):
    def test_counts(self):
        fine = [0, 1, 4, 5, 6, 12, 13, 24]                     # parents 0, 1, 2, 4 (num_child 5)
        with tempfile.TemporaryDirectory() as d:
            fj, pj, hj, sd = (os.path.join(d, x) for x in ("fine.json", "par.json", "h.json", "series"))
            json.dump(dict(level="fine", n_clusters=len(fine), level_ids=fine), open(fj, "w"))
            json.dump(dict(level="parent", n_clusters=4, level_ids=[0, 1, 2, 4]), open(pj, "w"))
            json.dump(dict(parents=[0, 1, 2, 4], parent_pixels=[500, 300, 50, 900], core_parents=[0, 1, 4],
                           min_parent_pixels=200, num_child=5,
                           cuts={"2": {"0": 1, "1": 1, "2": 2, "4": 2}}), open(hj, "w"))
            os.makedirs(sd)
            pd.DataFrame(dict(uid=["a"] * 5, env=[0, 1, 3, 3, 8])).to_csv(os.path.join(sd, "a_time_series_pd.csv"))
            t, table, info = LC.counts(fj, {"parent": pj}, hj, [sd])
        g = {(r.level, r.source): r.n_classes for r in t.itertuples()}
        self.assertEqual(g[("fine", "scenes (fine class mapper)")], 8)
        self.assertEqual(g[("parent", "scenes (fine ids // num_child)")], 4)
        self.assertEqual(g[("parent", "scenes (parent class mapper)")], 4)
        self.assertEqual(g[("parent", "hierarchy build scenes")], 4)
        self.assertEqual(g[("fine", "tracks")], 3)                # env 0, 1, 3 -> fine 0, 1, 5; env 8 = absorbing
        self.assertEqual(g[("parent", "tracks")], 2)              # parents 0, 1
        self.assertEqual(g[("k2", "tracks")], 1)
        self.assertEqual(info["track_fixes_outside_mapper"], 1)
        self.assertEqual(int(t[t.source == "hierarchy build scenes"].n_core.iloc[0]), 3)
        self.assertEqual(table.set_index("parent").loc[0, "n_children"], 3)
        self.assertEqual(table.set_index("parent").loc[1, "track_fixes"], 2)


if __name__ == "__main__":
    unittest.main()
