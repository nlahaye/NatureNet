"""Rule masks in habitat_tests: compound conditions, pooled used + available percentiles, scene threshold reuse."""
import os
import tempfile
import unittest

import numpy as np
import pandas as pd

from naturenet.drivers import habitat_tests as H


class TestHabitatRules(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.names = ["ekman_pumping", "sst_anom30d", "sos_0m", "dist_coast_km"]
        self.U = rng.normal(size=(300, 4))
        self.A = rng.normal(size=(300, 10, 4))
        self.spec = {"features": {"threshold_source": "scene", "masks": {
            "ekman_upwelling": {"channel": "ekman_pumping", "op": ">", "value": 0.0},          # legacy form
            "upwelling": {"all": [{"var": "ekman_pumping", "op": ">", "value": 0},
                                  {"var": "sst_anom30d", "op": "<", "value": 0}]},
            "low_sss": {"var": "sos_0m", "op": "<", "percentile": 10},
            "warm_trap": {"var": "bottomT", "op": ">", "value": 25}}}}                    # not sampled

    def _masks(self, spec):
        thr = H._thresholds(spec, None, self.U, self.A, self.names)
        thr["_rules_pool"] = np.concatenate([self.U, self.A.reshape(-1, 4)])
        E, fn = H.feature_masks(spec, self.U, self.names, thr)
        X, _ = H.feature_masks(spec, self.A, self.names, thr)
        return E, X, fn, thr

    def test_masks(self):
        E, X, fn, thr = self._masks(self.spec)
        self.assertEqual(fn, ["ekman_upwelling", "upwelling", "low_sss"])
        np.testing.assert_array_equal(E[:, 0], (self.U[:, 0] > 0).astype(float))
        np.testing.assert_array_equal(E[:, 1], ((self.U[:, 0] > 0) & (self.U[:, 1] < 0)).astype(float))
        pooled = np.concatenate([self.U[:, 2], self.A[:, :, 2].ravel()])
        self.assertAlmostEqual(thr["_rules_fixed"]["low_sss"], np.percentile(pooled, 10), 9)
        self.assertAlmostEqual(np.mean(np.concatenate([E[:, 2], X[:, :, 2].ravel()])), 0.1, delta=0.002)
        self.assertIn("bottomT", H.feature_channels(self.spec))

    def test_scene_thresholds_csv(self):
        with tempfile.TemporaryDirectory() as d:
            csv = os.path.join(d, "external_feature_thresholds.csv")
            pd.DataFrame([dict(feature="low_sss", path="low_sss", source="pooled", threshold=-2.0),
                          dict(feature="low_sss", path="low_sss", source="scene", threshold=9.0)]).to_csv(csv)
            spec = {"features": dict(self.spec["features"], rules_thresholds_csv=csv)}
            E, _, fn, _ = self._masks(spec)
        np.testing.assert_array_equal(E[:, fn.index("low_sss")], (self.U[:, 2] < -2.0).astype(float))


if __name__ == "__main__":
    unittest.main()
