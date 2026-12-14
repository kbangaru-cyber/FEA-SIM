"""Turn one SimJEB OptiStruct deck (.fem) into a Code_Aster run: mesh, command file, export file.

Same mesh, material, supports and loads as the dataset:
  - RBE2 bolts whose master node is fully fixed  -> every bolt-hole node fixed (identical in linear statics)
  - RBE3 load spreader                            -> its nodal forces applied directly (identical in linear statics)

Usage:  python -I prepare_aster.py 148 [--flip] [--load ver]
        --flip reverses the tet node order, in case Code_Aster reports negative Jacobians.
        --load solves one load case only (ver, hor, dia or tor), in its own folder simjeb_<id>_<load>, and
               computes displacement and nodal stress only: the run used to time Code_Aster.
"""
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "SimJEB")
OUT = os.path.join(HERE, "..", "solver_check")
CASES = {"vertical": "ver", "horizontal": "hor", "diagonal": "dia", "torsion": "tor"}


def nfloat(s):
    """Nastran real: '4.43-9' means 4.43e-9."""
    s = s.strip()
    if not re.search(r"[eEdD]", s):
        s = re.sub(r"(?<=[0-9.])([+-])", r"e\1", s)
    return float(s.replace("d", "e").replace("D", "e"))


def fields(line, start, stop):
    return [line[i:i + 8] for i in range(start, stop, 8)]


def parse_fem(path):
    grid, tets, rbe2, rbe3, spc, loads, subcase = {}, [], [], [], [], {}, {}
    mat, cur, label = None, None, None
    for line in open(path, encoding="latin-1"):  # some decks carry non-ASCII bytes in comments
        line = line.rstrip("\n").ljust(80)
        key = line[:8].strip()
        if key == "GRID":
            grid[int(line[8:16])] = [nfloat(x) for x in fields(line, 24, 48)]
        elif key == "CTETRA":
            tets.append([int(x) for x in fields(line, 24, 56)])
        elif key in ("RBE2", "RBE3"):
            if key == "RBE2":
                cur = {"type": key, "master": int(line[16:24]), "cm": line[24:32].strip(), "nodes": []}
                rest = fields(line, 32, 72)
            else:
                cur = {"type": key, "master": int(line[24:32]), "refc": line[32:40].strip(),
                       "weight": nfloat(line[40:48]), "c": line[48:56].strip(), "nodes": []}
                rest = fields(line, 56, 72)
            (rbe2 if key == "RBE2" else rbe3).append(cur)
            cur["nodes"] += [int(x) for x in rest if x.strip()]
        elif line.startswith("+") and cur is not None:
            for x in fields(line, 8, 72):
                if x.strip():
                    if not re.fullmatch(r"\s*\d+\s*", x):
                        raise ValueError(f"unexpected continuation field {x!r} (extra weight groups?)")
                    cur["nodes"].append(int(x))
        else:
            cur = None
            if key == "MAT1":
                mat = (nfloat(line[16:24]), nfloat(line[32:40]))
            elif key == "SPC":
                spc.append((int(line[16:24]), line[24:32].strip(), nfloat(line[32:40])))
            elif key in ("FORCE", "MOMENT"):
                sid, node, scale = int(line[8:16]), int(line[16:24]), nfloat(line[32:40])
                vec = scale * np.array([nfloat(x) for x in fields(line, 40, 64)])
                assert int(line[24:32] or 0) == 0, "only the basic coordinate system is handled"
                loads.setdefault(sid, {"node": node, "F": np.zeros(3), "M": np.zeros(3)})
                loads[sid]["F" if key == "FORCE" else "M"] += vec
            elif line.strip().startswith("LABEL"):
                label = line.split()[1]
            elif line.strip().startswith("LOAD ="):
                subcase[label] = int(line.split("=")[1])
    return grid, np.array(tets), rbe2, rbe3, spc, loads, subcase, mat


def rbe3_forces(X, xr, F, M, w):
    """Nodal forces of an RBE3 (translational dependents): same total force, same moment about xr."""
    W = w.sum()
    c = (w[:, None] * X).sum(0) / W
    r = X - c
    Mc = M + np.cross(xr - c, F)
    I = sum(wi * (ri @ ri * np.eye(3) - np.outer(ri, ri)) for wi, ri in zip(w, r))
    alpha = np.linalg.solve(I, Mc)
    f = w[:, None] * (F / W + np.cross(alpha, r))
    assert np.allclose(f.sum(0), F, atol=1e-6 * max(1, abs(F).max()))
    assert np.allclose(np.cross(X - xr, f).sum(0), M, atol=1e-6 * max(1, abs(M).max(), abs(F).max() * 100))
    return f


COMM = '''import numpy as np
DEBUT(LANG="EN")
mesh = LIRE_MAILLAGE(UNITE=20, FORMAT="ASTER")
model = AFFE_MODELE(MAILLAGE=mesh, AFFE=_F(TOUT="OUI", PHENOMENE="MECANIQUE", MODELISATION="3D"))
mat = DEFI_MATERIAU(ELAS=_F(E={E}, NU={nu}))
chmat = AFFE_MATERIAU(MAILLAGE=mesh, AFFE=_F(TOUT="OUI", MATER=mat))
fix = AFFE_CHAR_MECA(MODELE=model, DDL_IMPO=_F(GROUP_NO="BOLTS", DX=0.0, DY=0.0, DZ=0.0))
LOADS = {loads}
out = {{}}
for case, forces in LOADS.items():
    load = AFFE_CHAR_MECA(MODELE=model, FORCE_NODALE=[
        _F(GROUP_NO="L%d" % (i + 1), FX=f[0], FY=f[1], FZ=f[2]) for i, f in enumerate(forces)])
    res = MECA_STATIQUE(MODELE=model, CHAM_MATER=chmat, EXCIT=(_F(CHARGE=fix), _F(CHARGE=load)),
                        SOLVEUR=_F(METHODE="MUMPS"))
    res = CALC_CHAMP(reuse=res, RESULTAT=res, CONTRAINTE="SIGM_NOEU", CRITERES="SIEQ_NOEU")
    for cham, cmps in (("DEPL", ("DX", "DY", "DZ")), ("SIEQ_NOEU", ("VMIS",)),
                       ("SIGM_NOEU", ("SIXX", "SIYY", "SIZZ", "SIXY", "SIXZ", "SIYZ"))):
        tab = CREA_TABLE(RESU=_F(RESULTAT=res, NOM_CHAM=cham, NOM_CMP=cmps, TOUT="OUI"))
        vals = tab.EXTR_TABLE().values()
        out[case + "_node"] = np.array([int(str(n).strip().lstrip("N")) for n in vals["NOEUD"]])
        for c in cmps:
            out[case + "_" + c] = np.array(vals[c], dtype=float)
    np.savez(r"{result}", **out)
FIN()
'''

EXPORT = """P actions make_etude
P memory_limit 12000
P time_limit 3600
P mpi_nbcpu 1
P ncpus 8
F comm {d}/case.comm D 1
F mail {d}/mesh.mail D 20
F mess {d}/message R 6
"""


def wsl(path):
    p = os.path.abspath(path).replace("\\", "/")
    return "/mnt/" + p[0].lower() + p[2:]


def main(design, flip, only=None):
    grid, tets, rbe2, rbe3, spc, loads, subcase, (E, nu) = parse_fem(os.path.join(DATA, "fea_fem", f"{design}.fem"))
    d = os.path.join(OUT, f"simjeb_{design}" + (f"_{only}" if only else ""))
    os.makedirs(d, exist_ok=True)

    # supports: every RBE2 master must be fully fixed, then its dependents are fixed too
    fixed = {n for n, comp, val in spc if comp == "123456" and val == 0.0}
    assert all(r["cm"] == "123456" and r["master"] in fixed for r in rbe2), "RBE2 masters not fully fixed"
    bolts = sorted({n for r in rbe2 for n in r["nodes"]})
    assert len(rbe3) == 1 and rbe3[0]["c"] == "123", "expected one RBE3 on translations"
    lug = rbe3[0]["nodes"]

    # loads: RBE3 nodal forces per load case
    X = np.array([grid[n] for n in lug])
    w = np.full(len(lug), rbe3[0]["weight"])
    forces = {}
    for label, short in CASES.items():
        if only and short != only:
            continue
        L = loads[subcase[label]]
        assert L["node"] == rbe3[0]["master"], "load not on the RBE3 reference node"
        forces[short] = rbe3_forces(X, np.array(grid[L["node"]]), L["F"], L["M"], w)
        print(f"{short}: F={L['F'].round(2)}, M={L['M'].round(1)} -> {len(lug)} nodal forces")

    # mesh in Code_Aster's native text format
    solid = sorted(set(tets.ravel()))
    if flip:
        tets = tets[:, [0, 2, 1, 3]]
    G = np.zeros((max(grid) + 1, 3))
    for n, xyz in grid.items():
        G[n] = xyz
    P, C = G[solid], G[tets]
    vol = np.einsum("ij,ij->i", np.cross(C[:, 1] - C[:, 0], C[:, 2] - C[:, 0]), C[:, 3] - C[:, 0])
    print(f"tets: {len(tets)}, signed volume >0: {(vol > 0).sum()}, <0: {(vol < 0).sum()}")
    with open(os.path.join(d, "mesh.mail"), "w", newline="\n") as fh:
        fh.write(f"TITRE\nSimJEB design {design}\nFINSF\nCOOR_3D\n")
        fh.writelines(f"N{n} {x:.8f} {y:.8f} {z:.8f}\n" for n, (x, y, z) in zip(solid, P))  # no exponents
        fh.write("FINSF\nTETRA4\n")
        fh.writelines(f"M{i + 1} N{a} N{b} N{c} N{e}\n" for i, (a, b, c, e) in enumerate(tets))
        fh.write("FINSF\nGROUP_NO\nBOLTS\n")
        fh.writelines(f"N{n}\n" for n in bolts)
        fh.write("FINSF\n")
        for i, n in enumerate(lug):
            fh.write(f"GROUP_NO\nL{i + 1}\nN{n}\nFINSF\n")
        fh.write("FIN\n")

    as_list = {k: [list(map(float, row)) for row in v] for k, v in forces.items()}
    with open(os.path.join(d, "case.comm"), "w", newline="\n") as fh:
        comm = COMM.format(E=E, nu=nu, loads=repr(as_list), result=wsl(os.path.join(d, "aster_results.npz")))
        if only:
            comm = comm.replace(', CRITERES="SIEQ_NOEU"', "").replace('("SIEQ_NOEU", ("VMIS",)),', "")
        fh.write(comm)
    with open(os.path.join(d, "case.export"), "w", newline="\n") as fh:
        fh.write(EXPORT.format(d=wsl(d)))
    np.savez(os.path.join(d, "setup.npz"), bolts=bolts, lug=lug, **{k + "_f": v for k, v in forces.items()})
    print(f"E={E}, nu={nu}, bolt nodes {len(bolts)}, load nodes {len(lug)}, solid nodes {len(solid)} -> {d}")


if __name__ == "__main__":
    main(sys.argv[1], "--flip" in sys.argv, sys.argv[sys.argv.index("--load") + 1] if "--load" in sys.argv else None)
