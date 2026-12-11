"""Nonlinear dynamics and linearization of the SimEngine SO-101 arm.

1. Read link geometry, masses, armature and damping from the MJCF scene.
2. Build M(q), C(q, qd), g(q) symbolically with SymPy (Lagrangian method).
3. Linearize about an equilibrium: dx/dt = A x + B u.
4. Verify every quantity against MuJoCo.

Run in the roboArm env:   python derive_dynamics.py
Writes results.tex, which report.tex includes.
"""

import os
import time
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import sympy as sp

HERE = os.path.dirname(os.path.abspath(__file__))
SCENE = os.path.join(HERE, "..", "sim-engine", "assets", "so101_scene.xml")
Q0 = np.array([0.0, 0.0, -0.3, -0.3, 0.0])  # operating point: SimEngine home pose (config.HOME_QPOS_RAD)
G0 = 9.81

# ---------------------------------------------------------------- 1. parameters from the MJCF
root = ET.parse(SCENE).getroot()
vec = lambda s: np.array([float(x) for x in s.split()])
ARMATURE = float(root.find("default/joint").get("armature"))
DAMPING = float(root.find("default/joint").get("damping"))


def collect_geoms(body, offset, out):
    """Append the body's geoms, expressed in the link frame (body origin shifted by offset)."""
    for g in body.findall("geom"):
        fromto = g.get("fromto")
        out.append(dict(type=g.get("type", "sphere"), size=vec(g.get("size")), mass=float(g.get("mass")),
                        pos=offset + vec(g.get("pos", "0 0 0")),
                        fromto=None if fromto is None else vec(fromto) + np.tile(offset, 2)))


base = root.find("worldbody/body[@name='base_link']")
BASE_POS = vec(base.get("pos"))
links, body = [], base.find("body")
while body is not None:
    geoms, nxt = [], None
    collect_geoms(body, np.zeros(3), geoms)
    for child in body.findall("body"):
        if child.find("joint").get("type") == "slide":  # gripper finger: welded in the closed position
            collect_geoms(child, vec(child.get("pos")), geoms)
        else:
            nxt = child
    j = body.find("joint")
    links.append(dict(name=body.get("name"), joint=j.get("name"), axis=vec(j.get("axis")),
                      pos=vec(body.get("pos")), geoms=geoms))
    body = nxt
N = len(links)


def geom_inertia(g):
    """Mass, centre of mass and inertia about its own COM (link frame) of one geom."""
    m, s = g["mass"], g["size"]
    if g["type"] == "box":
        a, b, c = s
        return m, g["pos"], np.diag([m * (b*b + c*c) / 3, m * (a*a + c*c) / 3, m * (a*a + b*b) / 3])
    if g["type"] == "cylinder":
        r, h, d, com = s[0], 2 * s[1], np.array([0, 0, 1.0]), g["pos"]
        ia, it = m * r * r / 2, m * (3 * r * r + h * h) / 12
    elif g["type"] == "capsule":  # cylinder + two hemispheres, mass split by volume
        p1, p2 = g["fromto"][:3], g["fromto"][3:]
        r, h, d, com = s[0], np.linalg.norm(p2 - p1), (p2 - p1) / np.linalg.norm(p2 - p1), (p1 + p2) / 2
        vc, vs = np.pi * r * r * h, 4 / 3 * np.pi * r ** 3
        mc, ms = m * vc / (vc + vs), m * vs / (vc + vs)
        ia = mc * r * r / 2 + ms * 2 * r * r / 5
        it = mc * (3 * r * r + h * h) / 12 + ms * (83 / 320 * r * r + (h / 2 + 3 * r / 8) ** 2)
    else:
        raise ValueError(g["type"])
    return m, com, it * np.eye(3) + (ia - it) * np.outer(d, d)  # axisymmetric about d


for L in links:  # composite link: sum masses, mass-weighted COM, parallel-axis theorem
    parts = [geom_inertia(g) for g in L["geoms"]]
    m = sum(p[0] for p in parts)
    com = sum(p[0] * p[1] for p in parts) / m
    I = sum(Ig + mg * ((pg - com) @ (pg - com) * np.eye(3) - np.outer(pg - com, pg - com)) for mg, pg, Ig in parts)
    L.update(mass=m, com=com, inertia=I)

# ---------------------------------------------------------------- 2. symbolic dynamics
t0 = time.time()
q = sp.Matrix(sp.symbols("q1:%d" % (N + 1)))
qd = sp.Matrix(sp.symbols("qd1:%d" % (N + 1)))


def rot(axis, angle):  # Rodrigues' formula
    a = sp.Matrix(axis)
    K = sp.Matrix([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return sp.eye(3) + sp.sin(angle) * K + (1 - sp.cos(angle)) * K * K


R, o = sp.eye(3), sp.Matrix(BASE_POS)
M, P, z_axes, coms = sp.zeros(N, N), 0, [], []
for i, L in enumerate(links):
    o = o + R * sp.Matrix(L["pos"])                 # joint i sits at the body origin
    z_axes.append(R * sp.Matrix(L["axis"]))         # joint axis in world frame
    R = R * rot(L["axis"], q[i])
    p_com = o + R * sp.Matrix(L["com"])
    Jv = p_com.jacobian(q)
    Jw = sp.zeros(3, N)
    for j in range(i + 1):
        Jw[:, j] = z_axes[j]
    Ic = sp.Matrix(L["inertia"])
    M += L["mass"] * Jv.T * Jv + Jw.T * (R * Ic * R.T) * Jw
    P += L["mass"] * G0 * p_com[2]
    coms.append(p_com)
M += ARMATURE * sp.eye(N)
g = sp.Matrix([P]).jacobian(q).T
dgdq = g.jacobian(q)
b = DAMPING * sp.eye(N)

dM = [M.diff(q[k]) for k in range(N)]  # Christoffel symbols -> C(q, qd)
C = sp.zeros(N, N)
for i in range(N):
    for j in range(N):
        C[i, j] = sum(sp.Rational(1, 2) * (dM[k][i, j] + dM[j][i, k] - dM[i][j, k]) * qd[k] for k in range(N))
print(f"symbolic model built in {time.time() - t0:.1f} s")

f_M, f_g, f_dg = (sp.lambdify([list(q)], e, "numpy") for e in (M, g, dgdq))
f_C = sp.lambdify([list(q), list(qd)], C, "numpy")
num = lambda f, *a: np.array(f(*a), dtype=float)
g2_simplified = sp.simplify(g[1])  # shoulder-lift gravity torque, shown in the report
g2_simplified = g2_simplified.xreplace({c: 0 for c in g2_simplified.atoms(sp.Float) if abs(c) < 1e-12})

# ---------------------------------------------------------------- 3. linearization at (q0, 0)
M0, g0, dg0 = num(f_M, Q0), num(f_g, Q0).ravel(), num(f_dg, Q0)
Minv = np.linalg.inv(M0)
A = np.block([[np.zeros((N, N)), np.eye(N)], [-Minv @ dg0, -Minv * DAMPING]])
B = np.vstack([np.zeros((N, N)), Minv])
eig = np.linalg.eigvals(A)
# [B, AB] already has rank 2N here (B = [0; M^-1], AB = [M^-1; .]); higher powers of A (|eig| ~ 75)
# only add round-off, so the rank test uses the first two blocks of the Kalman matrix.
ctrb = np.hstack([B, A @ B])
rank = np.linalg.matrix_rank(ctrb)

# ---------------------------------------------------------------- 4. verification against MuJoCo
# Same arm as the SymPy model: finger joints removed (fingers welded closed), box removed,
# contacts off, torque motors.
tree = ET.parse(SCENE)
r = tree.getroot()
r.find("option/flag").set("contact", "disable")
wb = r.find("worldbody")
wb.remove(wb.find("body[@name='box']"))
for fb in r.iter("body"):
    jt = fb.find("joint")
    if jt is not None and jt.get("type") == "slide":
        fb.remove(jt)
for tag in ("equality", "sensor"):
    r.remove(r.find(tag))
act = r.find("actuator")
for a in list(act):
    act.remove(a)
for L in links:
    ET.SubElement(act, "motor", name=L["joint"], joint=L["joint"], gear="1")
mm = mujoco.MjModel.from_xml_string(ET.tostring(r, encoding="unicode"))
md = mujoco.MjData(mm)
assert mm.nv == N and mm.nu == N


def mj_terms(qv, vv):
    md.qpos[:], md.qvel[:] = qv, vv
    mujoco.mj_forward(mm, md)
    Mf = np.zeros((N, N))
    mujoco.mj_fullM(mm, Mf, md.qM)
    return Mf, md.qfrc_bias.copy()


def mj_f(x, u):  # continuous-time f(x, u) evaluated by MuJoCo
    md.qpos[:], md.qvel[:], md.ctrl[:] = x[:N], x[N:], u
    mujoco.mj_forward(mm, md)
    return np.concatenate([x[N:], md.qacc])


rel = lambda a, b: np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-12)
rng = np.random.default_rng(0)
q_rand, qd_rand = rng.uniform(-1, 1, N), rng.uniform(-2, 2, N)
checks = []
for label, qv, vv in (("q_0", Q0, rng.uniform(-2, 2, N)), ("random q", q_rand, qd_rand)):
    Mmj, bias_v = mj_terms(qv, vv)
    _, g_mj = mj_terms(qv, np.zeros(N))
    checks += [(f"$M(q)$ at ${label}$" if label == "q_0" else f"$M(q)$ at {label}", rel(num(f_M, qv), Mmj)),
               (f"$g(q)$ at ${label}$" if label == "q_0" else f"$g(q)$ at {label}", rel(num(f_g, qv).ravel(), g_mj)),
               (f"$C(q,\\dot q)\\dot q$ at ${label}$" if label == "q_0" else f"$C(q,\\dot q)\\dot q$ at {label}",
                rel(num(f_C, qv, vv) @ vv, bias_v - g_mj))]

x0, u0, eps = np.concatenate([Q0, np.zeros(N)]), g0, 1e-6
A_mj = np.column_stack([(mj_f(x0 + eps * e, u0) - mj_f(x0 - eps * e, u0)) / (2 * eps) for e in np.eye(2 * N)])
B_mj = np.column_stack([(mj_f(x0, u0 + eps * e) - mj_f(x0, u0 - eps * e)) / (2 * eps) for e in np.eye(N)])
checks += [("$f(x_0,u_0)$ (equilibrium, absolute)", np.linalg.norm(mj_f(x0, u0))),
           ("$A$ vs.\\ MuJoCo finite differences", rel(A, A_mj)),
           ("$B$ vs.\\ MuJoCo finite differences", rel(B, B_mj))]
link_checks = []
for L in links:  # combine the MuJoCo body with its welded finger bodies (all frames unrotated)
    bid = mm.body(L["name"]).id
    ids = [bid] + [c for c in range(mm.nbody) if mm.body_parentid[c] == bid and mm.body_jntnum[c] == 0]
    parts = []
    for c in ids:
        Rb = np.zeros(9)
        mujoco.mju_quat2Mat(Rb, mm.body_iquat[c])
        Rb = Rb.reshape(3, 3)
        off = np.zeros(3) if c == bid else mm.body_pos[c]
        parts.append((mm.body_mass[c], off + mm.body_ipos[c], Rb @ np.diag(mm.body_inertia[c]) @ Rb.T))
    m_mj = sum(p[0] for p in parts)
    c_mj = sum(p[0] * p[1] for p in parts) / m_mj
    I_mj = sum(Ic + mc * ((pc - c_mj) @ (pc - c_mj) * np.eye(3) - np.outer(pc - c_mj, pc - c_mj)) for mc, pc, Ic in parts)
    link_checks.append((abs(L["mass"] - m_mj), np.abs(L["com"] - c_mj).max(),
                        np.abs(L["inertia"] - I_mj).max() / np.abs(I_mj).max()))

# ---------------------------------------------------------------- 5. write results.tex
terms = [sp.latex(t) for t in sp.N(g2_simplified, 4).as_ordered_terms()]
g2_latex = "\\begin{aligned}[t]&" + " \\\\ &".join(
    " + ".join(terms[k:k + 3]) for k in range(0, len(terms), 3)).replace("+ -", "- ") + ".\\end{aligned}"
def fmt(x, sig=4):
    return "0" if abs(x) < 1e-12 else f"{x:.{sig}g}".replace("e-0", "e-").replace("e+0", "e")


def sci(x):
    m, e = f"{x:.1e}".split("e")
    return f"${m}\\times10^{{{int(e)}}}$"


def bmat(Mx, sig=4):
    rows = [" & ".join(fmt(v, sig) for v in row) for row in np.atleast_2d(Mx)]
    return "\\begin{bmatrix}" + " \\\\ ".join(rows) + "\\end{bmatrix}"


tex = lambda s: s.replace("_", "\\_")
out = ["% Generated by derive_dynamics.py -- do not edit by hand."]
out.append("\\newcommand{\\linktable}{%\n\\begin{tabular}{llrrrrrr}\n\\toprule\n"
           "Link & Joint (axis) & $m_i$ [kg] & $c_{x}$ & $c_{y}$ & $c_{z}$ [m] & "
           "$I_{xx},I_{yy},I_{zz}$ [$10^{-5}$ kg\\,m$^2$] & Geoms \\\\\n\\midrule")
for L in links:
    ax = "xyz"[int(np.argmax(np.abs(L["axis"])))]
    out.append(f"{tex(L['name'])} & {tex(L['joint'])} ({ax}) & {L['mass']:.3f} & "
               + " & ".join(f"{c:.4f}" for c in L["com"]) + " & "
               + ", ".join(f"{v * 1e5:.2f}" for v in np.diag(L["inertia"])) + f" & {len(L['geoms'])} \\\\")
out.append("\\bottomrule\n\\end{tabular}}")
out.append("\\newcommand{\\linkcheck}{%\n\\begin{tabular}{lccc}\n\\toprule\n"
           "Link & $|m_i - m_i^{\\mathrm{MJ}}|$ [kg] & $\\max|c_i - c_i^{\\mathrm{MJ}}|$ [m] & "
           "relative inertia error \\\\\n\\midrule")
for L, (dm, dc, dI) in zip(links, link_checks):
    out.append(f"{tex(L['name'])} & {sci(dm)} & {sci(dc)} & {sci(dI)} \\\\")
out.append("\\bottomrule\n\\end{tabular}}")
out.append("\\newcommand{\\checktable}{%\n\\begin{tabular}{lc}\n\\toprule\n"
           "Quantity & Relative error (SymPy vs.\\ MuJoCo) \\\\\n\\midrule")
out += [f"{name} & {sci(v)} \\\\" for name, v in checks]
out.append("\\bottomrule\n\\end{tabular}}")
out += [
    f"\\newcommand{{\\qzero}}{{{bmat(Q0[None].T, 3)}}}",
    f"\\newcommand{{\\Mzero}}{{{bmat(M0)}}}",
    f"\\newcommand{{\\gzero}}{{{bmat(g0[None].T)}}}",
    f"\\newcommand{{\\dgzero}}{{{bmat(dg0)}}}",
    f"\\newcommand{{\\Minvzero}}{{{bmat(Minv)}}}",
    f"\\newcommand{{\\Atwoone}}{{{bmat(-Minv @ dg0)}}}",
    f"\\newcommand{{\\Atwotwo}}{{{bmat(-Minv * DAMPING)}}}",
    f"\\newcommand{{\\eigA}}{{" + ",\\; ".join(
        fmt(e.real) if abs(e.imag) < 1e-9 else f"{fmt(e.real)} {'+' if e.imag > 0 else '-'} {fmt(abs(e.imag))}j"
        for e in sorted(eig, key=lambda e: (e.real, e.imag))) + "}",
    f"\\newcommand{{\\ctrbrank}}{{{rank}}}",
    f"\\newcommand{{\\armature}}{{{ARMATURE}}}",
    f"\\newcommand{{\\damping}}{{{DAMPING}}}",
    f"\\newcommand{{\\basepos}}{{({', '.join(fmt(v) for v in BASE_POS)})}}",
    "\\newcommand{\\gtwo}{" + g2_latex + "}",
]
with open(os.path.join(HERE, "results.tex"), "w") as fh:
    fh.write("\n".join(out) + "\n")

np.set_printoptions(precision=4, suppress=True)
print("links:", [(L["name"], round(L["mass"], 3)) for L in links])
print("M(q0)=\n", M0, "\ng(q0)=", g0, "\neig(A)=", np.sort_complex(eig), "\nctrb rank =", rank)
for name, v in checks:
    print(f"  {name:45s} {v:.2e}")
print("link checks (dm, dcom, dI_rel):", [tuple(f"{x:.1e}" for x in c) for c in link_checks])
print("g2 =", g2_simplified)
