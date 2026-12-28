"""
Earth's main magnetic field from the IGRF coefficient table (IAGA, igrf14coeffs.txt), without extra packages.

    f = Field("igrf14coeffs.txt")
    f.elements(lat, lon, year)   ->  declination, inclination (degrees), intensity (nT), north, east, down (nT)

Geodetic latitude, height 0 unless given, decimal years; linear between the 5-year epochs. The field of the crust (local
anomalies) and storms are not part of it. Opening a table checks the synthesis against published values of the World Magnetic
Model 2020 and stops when they do not agree.
"""
from __future__ import annotations

import os

import numpy as np

# WMM2020 test values, 2020.0, height 0: latitude, longitude, north, east, down (nT)
CHECK = np.array([[80, 0, 6570.4, -146.3, 54606.0], [0, 120, 39624.3, 109.9, -10932.5], [-80, 240, 5940.6, 15772.1, -52480.8]])


class Field:
    def __init__(self, path, check=True):
        if not os.path.exists(path):
            raise SystemExit(f"STOP: no field coefficients: {path} (plan 08b, job field_files)")
        rows, years = {}, None
        with open(path) as f:
            for line in f:
                p = line.split()
                if len(p) > 4 and p[0] == "g/h":
                    years = [float(x) for x in p[3:-1]]           # the last column is the change per year
                elif len(p) > 4 and p[0] in ("g", "h") and years:
                    v = [float(x) for x in p[3:]]
                    v = v + [0.0] * (len(years) + 1 - len(v))
                    rows[p[0], int(p[1]), int(p[2])] = v[:-1] + [v[-2] + 5 * v[-1]]
        if not rows:
            raise SystemExit(f"STOP: {path} is not an IGRF coefficient table")
        self.years = np.array(years + [years[-1] + 5])
        self.nmax = max(k[1] for k in rows)
        zero = np.zeros(len(self.years))
        self.c = {(n, m): (np.array(rows["g", n, m]), np.array(rows.get(("h", n, m), zero)))
                  for n in range(1, self.nmax + 1) for m in range(n + 1) if ("g", n, m) in rows}
        if check:
            e = self.elements(CHECK[:, 0], CHECK[:, 1], np.full(len(CHECK), 2020.0))
            off = np.abs(np.column_stack([e["north"], e["east"], e["down"]]) - CHECK[:, 2:]).max()
            if off > 150:
                raise SystemExit(f"STOP: the field differs by {off:.0f} nT from the published test values")

    def elements(self, lat, lon, year, height_km=0.0):
        lat, lon, year = np.broadcast_arrays(*(np.asarray(v, float) for v in (lat, lon, year)))
        if year.size and (year.min() < self.years[0] or year.max() > self.years[-1]):
            raise ValueError(f"years outside {self.years[0]:.0f}-{self.years[-1]:.0f}")
        k = np.clip(np.searchsorted(self.years, year, side="right") - 1, 0, len(self.years) - 2)
        f = (year - self.years[k]) / (self.years[k + 1] - self.years[k])
        # geodetic -> geocentric (WGS84)
        A, B, a = 6378.137, 6356.7523142, 6371.2
        phi, e2 = np.radians(lat), 1 - (B / A) ** 2
        N = A / np.sqrt(1 - e2 * np.sin(phi) ** 2)
        p, z = (N + height_km) * np.cos(phi), (N * (1 - e2) + height_km) * np.sin(phi)
        r = np.hypot(p, z)
        ct, st = z / r, np.maximum(p / r, 1e-10)
        psi, lam = np.arctan2(z, p) - phi, np.radians(lon)
        P, dP = {(0, 0): np.ones_like(r)}, {(0, 0): np.zeros_like(r)}       # Schmidt semi-normalised, by colatitude
        br, bt, bp = np.zeros_like(r), np.zeros_like(r), np.zeros_like(r)
        zero = np.zeros_like(r)
        for n in range(1, self.nmax + 1):
            q = (a / r) ** (n + 2)
            for m in range(n + 1):
                if m == n:
                    c = 1.0 if n == 1 else np.sqrt((2 * n - 1) / (2 * n))
                    P[n, m] = c * st * P[n - 1, m - 1]
                    dP[n, m] = c * (st * dP[n - 1, m - 1] + ct * P[n - 1, m - 1])
                else:
                    d = np.sqrt(n * n - m * m)
                    c1, c2 = (2 * n - 1) / d, np.sqrt((n - 1) ** 2 - m * m) / d
                    P[n, m] = c1 * ct * P[n - 1, m] - c2 * P.get((n - 2, m), zero)
                    dP[n, m] = c1 * (ct * dP[n - 1, m] - st * P[n - 1, m]) - c2 * dP.get((n - 2, m), zero)
                if (n, m) not in self.c:
                    continue
                g, h = (v[k] * (1 - f) + v[k + 1] * f for v in self.c[n, m])
                cm, sm = np.cos(m * lam), np.sin(m * lam)
                u = g * cm + h * sm
                br += (n + 1) * q * u * P[n, m]
                bt -= q * u * dP[n, m]
                bp -= q * m * (h * cm - g * sm) * P[n, m] / st
        x1, y, z1 = -bt, bp, -br
        x, z = x1 * np.cos(psi) - z1 * np.sin(psi), x1 * np.sin(psi) + z1 * np.cos(psi)
        flat = np.hypot(x, y)
        return dict(north=x, east=y, down=z, declination=np.degrees(np.arctan2(y, x)), inclination=np.degrees(np.arctan2(z, flat)),
                    intensity=np.hypot(flat, z))
