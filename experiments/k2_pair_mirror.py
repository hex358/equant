"""Line-by-line mirror of emit_k2_arcs for one pair (src/screening/stages/k2_emit.cu), in FP64.
Validated only if it reproduces the arc the shipped K2 emitted for the pair.

    bin/implementation_census data/omm_16k.bin 1440 5 0 <dir> pair 40024 58111
    python experiments/k2_pair_mirror.py <dir>

<dir> then holds pair.txt and pair_arcs.txt from the census and k2_mirror.dat from this script,
which paper/figures/approach_k2.dat is a copy of. For 40024/58111 the mirror and the shipped K2
both emit [488.56, 865.44] min."""
import math, sys
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "paper" / "figures"))
import make_figures as mf

d = sys.argv[1]
mf.OUT = Path(d)
import shutil
shutil.copy(d + "/pair.txt", d + "/approach_pair.txt")
pair = mf._read_pair()
A, B = pair["objects"]
H, rho = pair["horizon_min"], pair["rho_km"]
h = H / 2
PAD, TWO_PI = 0.5, 2 * math.pi

infl = rho + A["margins"][0] + B["margins"][0] + A["margins"][1] + B["margins"][1]
off_a, off_b = math.hypot(*A["perifocal"]), math.hypot(*B["perifocal"])
tight_thr_sq = (off_a + off_b + infl) ** 2
rel_rate = abs(A["rates"][0] - B["rates"][0]) + abs(A["rates"][1] - B["rates"][1])
span = rel_rate * H
interp = min(2.0, span ** 3 / 124.7)
sA, sB = A["energy"][2], B["energy"][2]
fa = math.sqrt(max(A["energy"][0] + sA, 0)); fb = math.sqrt(max(B["energy"][0] + sB, 0))
disc_lb = (fa - fb) ** 2 - 2 * (sA + sB) - tight_thr_sq

base, thr, cra, crb, psi_amp, sig_amp, psi_ph = [], [], [], [], [], [], []
for k in range(3):
    oa, ca, sa = A["anchors"][k]; ob, cb, sb = B["anchors"][k]
    dof = oa - ob
    base.append(A["energy"][1] + B["energy"][1] - 2 * oa @ ob)
    thr.append(infl * infl)
    cra.append(math.hypot(2 * dof @ ca, 2 * dof @ sa))
    crb.append(math.hypot(-2 * dof @ cb, -2 * dof @ sb))
    cc, ss, sc, cs = ca @ cb, sa @ sb, sa @ cb, ca @ sb
    psi_amp.append(math.hypot(cc + ss, sc - cs))
    sig_amp.append(math.hypot(cc - ss, sc + cs))
    psi_ph.append(math.atan2(sc - cs, cc + ss))
    if k == 0: sig_start = math.atan2(cs + sc, cc - ss)
    if k == 2: sig_end = math.atan2(cs + sc, cc - ss)
for k in (1, 2):
    step = psi_ph[k] - psi_ph[k - 1]
    step -= TWO_PI * round(step / TWO_PI)
    psi_ph[k] = psi_ph[k - 1] + step
step = sig_end - sig_start
step -= TWO_PI * round(step / TWO_PI)
sig_end = sig_start + step

par = lambda v: (v[1], 0.5 * (v[2] - v[0]), 0.5 * (v[2] + v[0]) - v[1])  # centre, linear, quadratic
bc, bl, bq = par(base); tc, tl, tq = par(thr); ac, al, aq = par(cra); bcc, bcl, bcq = par(crb)
pc, pl, pq = par(psi_amp); gc, gl, gq = par(sig_amp); phc, phl, phq = par(psi_ph)

qd = (A["drag"][0] - B["drag"][0]) * h * h
phc -= qd; phl -= 2 * qd; phq -= qd
kc = (A["drag"][1] - B["drag"][1]) * h ** 3
phq -= 3 * kc; phl += kc; phc += 3 * kc
mq = (A["drag"][2] - B["drag"][2]) * h ** 4
nq = (A["drag"][3] - B["drag"][3]) * h ** 5
phq -= 6 * mq; phl += 4 * mq; phc += 7 * mq
phq -= 10 * nq; phl += 11 * nq; phc += 15 * nq

def min_ratio(nq_, nl_, nc_, guard):
    s = 1 - guard
    dq, dl, dc = pq * s, pl * s, pc * s
    xs = [-1.0, 1.0]
    a2 = nq_ * dl - nl_ * dq; a1 = 2 * (nq_ * dc - nc_ * dq); a0 = nl_ * dc - nc_ * dl
    disc = math.sqrt(max(a1 * a1 - 4 * a2 * a0, 0))
    inv = 0.5 / (a2 if abs(a2) > 1e-30 else 1e-30)
    xs += [min(max((-a1 + disc) * inv, -1), 1), min(max((-a1 - disc) * inv, -1), 1),
           min(max(-a0 / (a1 if abs(a1) > 1e-30 else 1e-30), -1), 1)]
    vert = min(max(-0.5 * dl / (dq if abs(dq) > 1e-30 else 1e-30), -1), 1)
    mind = min(dc - dl + dq, dc + dl + dq, dc + vert * (dl + vert * dq))
    r = min((nc_ + x * (nl_ + x * nq_)) / max(dc + x * (dl + x * dq), 1e-9) for x in xs)
    return -1.0 if mind <= 1e-6 else r

loose = min_ratio(bq - gq - aq - bcq - tq, bl - gl - al - bcl - tl,
                  bc - gc - ac - bcc - tc - sA - sB, 0.0)
tight = min_ratio(-gq - interp * (gq + pq), -gl - interp * (gl + pl),
                  disc_lb + pc - interp * (gc + pc), min(interp, 0.99))
mincos = max(loose, tight)

rate_psi = (A["phase"][2] - B["phase"][2]) + (A["phase"][3] - B["phase"][3])
init_psi = (A["phase"][0] - B["phase"][0]) + (A["phase"][1] - B["phase"][1])
rate_sig = (A["phase"][2] + B["phase"][2]) + (A["phase"][3] + B["phase"][3])
init_sig = (A["phase"][0] + B["phase"][0]) + (A["phase"][1] + B["phase"][1])
s_start = init_sig - sig_start
s_end = init_sig + rate_sig * H + (A["drag"][0] + B["drag"][0]) * H * H - sig_end
eff = (s_end - s_start) / H
first_idx = math.floor(min(s_start, s_end) / TWO_PI) - 1
last_idx = math.ceil(max(s_start, s_end) / TWO_PI) + 1
ncyc = last_idx - first_idx + 1
period = TWO_PI / eff
t_first = (TWO_PI * first_idx - s_start) / eff
def psi_of(t):
    x = (t - h) / h
    return init_psi + rate_psi * t - (phc + x * (phl + x * phq))
p_first = psi_of(t_first)
t_last = t_first + (ncyc - 1) * period
p_step = (psi_of(t_last) - p_first) / (ncyc - 1)
p_first -= TWO_PI * round(p_first / TWO_PI)
p_step -= TWO_PI * round(p_step / TWO_PI)
first_live = max(math.ceil(-t_first / period) - 1, 0)
last_live = min(math.floor((H - t_first) / period) + 1, ncyc - 1)
nlive = last_live - first_live + 1
p_live = p_first + first_live * p_step
p_live -= TWO_PI * round(p_live / TWO_PI)
half = math.acos(max(-1, min(mincos, 1 - 1e-7)))
w = half / abs(p_step) + PAD
quadc = phq * (period / h) ** 2
place = abs(quadc) * (ncyc - 1) ** 2 * 0.25
xs0 = (t_first + first_live * period - h) / h; xs1 = (t_first + last_live * period - h) / h
xm = max(abs(xs0), abs(xs1))
place += abs(kc) * xm ** 3 + abs(mq) * (xm ** 4 + 4 * xm ** 3) + abs(nq) * (xm ** 5 + 5 * xm ** 4 + 10 * xm ** 3)
w += place / abs(p_step)
ce = 1.41421356 * interp
w += (math.asin(ce) if ce < 0.999 else math.pi) / abs(p_step)
p_lastlive = p_live + (nlive - 1) * p_step
fa_i = math.floor((min(p_live, p_lastlive) - half) / TWO_PI)
la_i = math.ceil((max(p_live, p_lastlive) + half) / TWO_PI)
arcs = []
prev = -1
for seg in range(la_i - fa_i + 1):
    ai = fa_i + seg if p_step > 0 else la_i - seg
    centre = (ai * TWO_PI - p_live) / p_step
    f, l = math.ceil(centre - w), math.floor(centre + w)
    f, l = max(f, 0), min(l, nlive - 1)
    if f <= prev: f = prev + 1
    if l < f: continue
    prev = l
    arcs.append((t_first + (first_live + f) * period, t_first + (first_live + l) * period))
print(f"loose {loose:.7f} tight {tight:.7f} -> threshold {mincos:.7f}; half-angle {half:.5f} rad")
print(f"psi step/cycle {p_step:.6f} rad; half-width {w:.2f} cycles (pad {PAD}, placement {place / abs(p_step):.2f})")
print("mirror arcs:", [(round(a, 2), round(b, 2)) for a, b in arcs])
print("shipped   :", open(d + "/pair_arcs.txt").read().strip())
t = np.linspace(0, H, 2881)
np.savetxt(d + "/k2_mirror.dat", np.column_stack([t, np.cos(psi_of(t))]), fmt="%.8g",
           header=f"threshold {mincos:.9g} period {period:.9g} t_first {t_first:.9g} "
                  f"arc {arcs[0][0]:.6f} {arcs[0][1]:.6f}\nt_min cos_psi")
