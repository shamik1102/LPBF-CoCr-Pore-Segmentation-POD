"""Phase-0 tooling check for the CT simulation pipeline (#185): read-only, writes nothing.

Tube spectrum from SpekPy (tungsten anode, 155 and 160 kV as in NIST mds2-2162), mass attenuation from xraydb,
for the four metals the author chose (#185). Prints the spectrum-weighted linear attenuation after 0, 1 and 2.5 mm of
the metal itself (beam hardening) and the transmission through a 5 mm cylinder diameter.
The NIST source filter is only named "HE6" (no material/thickness given), so no extra filter is applied here.
"""
import numpy as np
import spekpy
import xraydb

METALS = {  # nominal compositions (wt fraction) and densities (g/cm^3)
    "CoCr (F75)": ({"Co": 0.64, "Cr": 0.28, "Mo": 0.06, "Si": 0.01, "Mn": 0.01}, 8.30),
    "IN625": ({"Ni": 0.61, "Cr": 0.215, "Mo": 0.09, "Nb": 0.0365, "Fe": 0.0485}, 8.44),
    "Ti-6Al-4V": ({"Ti": 0.90, "Al": 0.06, "V": 0.04}, 4.43),
    "316L": ({"Fe": 0.655, "Cr": 0.17, "Ni": 0.12, "Mo": 0.025, "Mn": 0.02, "Si": 0.01}, 8.00),
}


def mu_lin(comp, rho, e_kev):
    """Linear attenuation (1/cm) of a mixture at energies e_kev."""
    e_ev = np.asarray(e_kev) * 1000.0
    return rho * sum(w * xraydb.mu_elam(el, e_ev, kind="total") for el, w in comp.items())


for kv in (155, 160):
    s = spekpy.Spek(kvp=kv, th=12)  # W anode, 12 deg take-off (generic)
    e, phi = s.get_spectrum()
    keep = e >= 10
    e, phi = e[keep], phi[keep]
    print(f"\n{kv} kV tungsten spectrum, mean energy {np.sum(e * phi) / np.sum(phi):.1f} keV")
    for name, (comp, rho) in METALS.items():
        mu = mu_lin(comp, rho, e)
        row = []
        for t_mm in (0.0, 1.0, 2.5):
            w = phi * np.exp(-mu * t_mm / 10)
            row.append(np.sum(w * mu) / np.sum(w))
        trans = np.sum(phi * np.exp(-mu * 0.5)) / np.sum(phi)
        print(f"  {name:11s} mu_eff (1/mm) at 0 / 1 / 2.5 mm depth: "
              + " / ".join(f"{m / 10:.3f}" for m in row)
              + f"   transmission through 5 mm: {trans:.2e}")
