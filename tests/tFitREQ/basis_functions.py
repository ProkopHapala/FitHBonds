"""Pure math basis functions for linear fitting of Morse / epair potentials.
No Qt, no pyqtgraph — just numpy. Importable from any context."""
import numpy as np

COULOMB_CONST = 332.06371  # kcal/mol * Å / e^2
ev2kcal = 23.0605


# ── Cutoff / envelope functions ──
def smoothstep_up(r, rmin, rmax):
    x = np.clip((r - rmin) / (rmax - rmin), 0, 1)
    return x * x * (3 - 2 * x)


def smoothstep_down(r, rmin, rmax):
    if rmax == rmin:
        return np.zeros_like(r) if hasattr(r, '__len__') else 0.0
    x = np.clip((r - rmin) / (rmax - rmin), 0, 1)
    return 1.0 - x * x * (3 - 2 * x)


def R4blob(r, rc):
    u = np.clip(r / rc, 0, 1)
    return (1 - u * u) ** 2


def R4blob_pow(r, rc, p):
    u = np.clip(r / rc, 0, 1)
    return (1 - u * u) ** p


def smoothstep_down_pow(r, rmin, rmax, p):
    return smoothstep_down(r, rmin, rmax) ** p


def lorentzian(r, w):
    return 1.0 / (w * w + r * r)


# ── Soft clamp (matches C++ soft_clamp from FireCore-fitREQH) ──
def soft_clamp(y, y1, y2):
    """Rational saturating clamp: y free below y1, asymptotes to y2 above y1.
    z=(y-y1)/(y2-y1), return y1+(y2-y1)*z/(1+z)"""
    y12 = y2 - y1
    z = (y - y1) / y12
    return np.where(y > y1, y1 + y12 * z / (1.0 + z), y)


def damp_coulomb(r, y1=1.0, y2=2.0, rc=10.0):
    """C/r with soft-clamp on 1/r value (matches dampCoulomb_SoftClamp from C++).
    y1: threshold where clamping starts (in units of 1/Å)
    y2: asymptotic maximum (in units of 1/Å)
    rc: long-range cutoff distance.
    Long-range cutoff via smoothstep_down(r, 1/y1, rc)."""
    y = 1.0 / r
    y_clamped = soft_clamp(y, y1, y2)
    r_clamp = 1.0 / y1
    fc = smoothstep_down(r, r_clamp, rc)
    return y_clamped * fc


# ── Atom-atom basis functions ──
def morse_repulsive(r, alpha):
    return np.exp(-2 * alpha * r)


def morse_attractive(r, alpha):
    return np.exp(-alpha * r)


def morse_full(r, alpha, R0, E0, H=0.0):
    e = np.exp(-alpha * (r - R0))
    return E0 * ((1 + H) * e * e - 2 * e)


# ── Epair basis functions ──
def epair_gauss(r, w):
    return np.exp(-(r / w) ** 2)


def epair_r4blob_pow(r, rc, p):
    return R4blob_pow(r, rc, p)


def epair_r4blob_lorentz(r, rc, w):
    return R4blob(r, rc) * lorentzian(r, w)


def epair_poly_exp(r, rc, npow):
    """Polynomial approximation of exponential: (1-r/rc)^npow, vanishes at r>=rc."""
    u = np.clip(r / rc, 0, 1)
    return np.where(u < 1.0, (1.0 - u) ** npow, 0.0)


def epair_poly_gauss(r, rc, npow):
    """Polynomial approximation of gaussian: (1-(r/rc)^2)^npow, vanishes at r>=rc."""
    u = np.clip(r / rc, 0, 1)
    return np.where(u < 1.0, (1.0 - u * u) ** npow, 0.0)


def epair_smoothstep_pow(r, rc, npow):
    """Smoothstep down (0..rc) raised to power npow, vanishes at r>=rc."""
    return smoothstep_down(r, 0, rc) ** npow


def epair_fc_lorentz(r, rc, npow, w):
    """fc envelope (1-(r/rc)^2)^npow times Lorentzian 1/(w^2+r^2)."""
    u = np.clip(r / rc, 0, 1)
    fc = np.where(u < 1.0, (1.0 - u * u) ** npow, 0.0)
    return fc * lorentzian(r, w)


# ── Helper ──
def normalize(y):
    ymax = np.max(np.abs(y))
    return y / ymax if ymax > 0 else y
