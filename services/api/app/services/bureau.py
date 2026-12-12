"""Credit bureau adapter (mock).

In production this calls the bureaus (CIBIL, Experian, Equifax, CRIF) and
normalises their scores to [0, 1] as EXT_SOURCE_1..3. The mock returns
deterministic scores derived from the PAN so the same applicant always gets the
same file, and leaves some scores missing to mimic thin-file customers.
"""

from __future__ import annotations

import hashlib
import math


def _u(seed: str, k: int) -> float:
    h = hashlib.sha256(f"{seed}:{k}".encode()).digest()
    return int.from_bytes(h[:8], "big") / 2**64


def pull(pan: str, age_years: float) -> dict:
    pan = pan.strip().upper()
    q = math.sqrt(-2 * math.log(max(_u(pan, 0), 1e-12))) * math.cos(2 * math.pi * _u(pan, 1))  # N(0,1)
    age_z = (age_years - 41.5) / 11.5

    def sig(x: float) -> float:
        return 1 / (1 + math.exp(-x))

    noise = lambda k: (_u(pan, k) - 0.5) * 1.6  # noqa: E731
    scores = {
        "ext_source_1": round(sig(0.9 * q + 0.35 * age_z + noise(2)), 4),
        "ext_source_2": round(sig(0.25 + q + noise(3)), 4),
        "ext_source_3": round(sig(-0.1 + 0.95 * q + 0.2 * age_z + noise(4)), 4),
    }
    young = age_years < 26
    if _u(pan, 5) < (0.7 if young else 0.55):
        scores["ext_source_1"] = None
    if _u(pan, 6) < (0.3 if young else 0.19):
        scores["ext_source_3"] = None
    available = sum(v is not None for v in scores.values())
    return {**scores, "bureaus_responded": available, "thin_file": available <= 1}


def region_rating(pincode: str) -> int:
    """Mock region risk rating from the first PIN digit (1 = lowest risk)."""
    d = pincode.strip()[:1]
    return {"1": 1, "4": 1, "5": 2, "6": 2, "3": 2, "2": 3, "7": 3, "8": 3}.get(d, 2)
