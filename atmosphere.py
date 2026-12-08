import numpy as np
from dynamics_helper_functions import GM, RE
from transformation_functions import ECI_to_PEF, PEF_to_LLA, JD_to_datetime, approx_GMST

SOLAR_ACTIVITY_PRESETS = {
    "low":    {"f107": 70.0,  "f107a": 70.0,  "ap": 5.0},
    "medium": {"f107": 140.0, "f107a": 140.0, "ap": 15.0},
    "high":   {"f107": 220.0, "f107a": 220.0, "ap": 30.0},
}


class AtmosphereModel:
    """Unified atmospheric density model supporting constant, exponential, and cached NRLMSISE-00."""

    def __init__(self, mode: str = "nrlmsise00", solar_level: str = "low",
                 rho_ref: float = 1e-12, alt_ref_m: float = 450e3, scale_height_m: float = 63e3):
        self.mode = mode.lower()
        self.rho_ref = float(rho_ref)
        self.alt_ref_m = float(alt_ref_m)
        self.scale_height_m = float(scale_height_m)
        self.set_solar_activity(solar_level)

        self._cache_t = None
        self._cache_rho = None

    def set_solar_activity(self, level: str = "medium", f107=None, f107a=None, ap=None):
        preset = SOLAR_ACTIVITY_PRESETS[level.lower()]
        self.f107 = preset["f107"] if f107 is None else float(f107)
        self.f107a = preset["f107a"] if f107a is None else float(f107a)
        self.ap = preset["ap"] if ap is None else float(ap)

    def _fallback_density(self, alt_km: float) -> float:
        """Solar-activity-scaled exponential fallback when pymsis DLLs are blocked by Windows."""
        if self.f107 <= 100.0:      # low solar
            rho_400, H_km = 1.6e-12, 52.0
        elif self.f107 <= 180.0:    # medium solar
            rho_400, H_km = 3.8e-12, 60.0
        else:                       # high solar
            rho_400, H_km = 7.5e-12, 70.0
        return float(rho_400 * np.exp(-(alt_km - 400.0) / H_km))

    def precompute_circular_orbit(self, alt_km: float, inc_deg: float,
                                  duration_s: float, n_samples: int = 120,
                                  t0_utc: str = "2025-03-20T12:00:00"):
        """Vectorized NRLMSISE-00 density profile along a custom (alt_km, inc_deg) circular orbit."""
        r_m = RE + alt_km * 1e3
        n_orb = np.sqrt(GM / r_m**3)
        t_grid = np.linspace(0.0, duration_s, n_samples)
        u = n_orb * t_grid

        try:
            import pymsis
            inc = np.deg2rad(inc_deg)
            lats = np.rad2deg(np.arcsin(np.sin(inc) * np.sin(u)))

            # True right ascension for circular orbit (RAAN = 0) minus GMST(t)
            ra = np.arctan2(np.cos(inc) * np.sin(u), np.cos(u))
            t0 = np.datetime64(t0_utc)
            jd0 = 2451545.0 + float((t0 - np.datetime64("2000-01-01T12:00:00")) / np.timedelta64(1, "D"))
            gmst = approx_GMST(jd0 + t_grid / 86400.0)
            lons = (np.rad2deg(ra - gmst) + 180.0) % 360.0 - 180.0

            times = np.array([t0 + np.timedelta64(int(dt_s), "s") for dt_s in t_grid])
            out = pymsis.calculate(
                times, lons, lats, np.full(n_samples, alt_km),
                f107s=np.full(n_samples, self.f107),
                f107as=np.full(n_samples, self.f107a),
                aps=np.full((n_samples, 7), self.ap),
                version=0,  # 0 = NRLMSISE-00 (default in pymsis is MSIS 2.x)
            )
            self._cache_rho = np.asarray(out[:, 0], dtype=float)
        except (ImportError, OSError) as e:
            print(f"[WARNING] pymsis blocked ({e}). Using solar-scaled exponential fallback.")
            rho_base = self._fallback_density(alt_km)
            self._cache_rho = rho_base * (1.0 + 0.25 * np.cos(u))

        self._cache_t = t_grid
        return self._cache_t, self._cache_rho

    def get_density(self, t_s: float, eci_pos: np.ndarray, jd_now: float,
                    use_cache: bool = True) -> float:
        if self.mode == "constant":
            return self.rho_ref
        if use_cache and self._cache_t is not None:
            return float(np.interp(t_s, self._cache_t, self._cache_rho))

        lat, lon, alt_m = PEF_to_LLA(ECI_to_PEF(eci_pos, jd_now))
        if self.mode == "exponential":
            return float(self.rho_ref * np.exp(-(alt_m - self.alt_ref_m) / self.scale_height_m))

        try:
            import pymsis
            dt_now = np.datetime64(JD_to_datetime(jd_now))
            out = pymsis.calculate(
                dt_now, np.rad2deg(lon), np.rad2deg(lat), max(alt_m / 1000.0, 0.0),
                f107s=self.f107, f107as=self.f107a, aps=[[self.ap] * 7],
                version=0,
            )
            return float(np.squeeze(out)[0])
        except (ImportError, OSError):
            return self._fallback_density(max(alt_m / 1000.0, 0.0))