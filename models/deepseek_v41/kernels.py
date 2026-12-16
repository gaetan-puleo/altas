#!/usr/bin/env python3
"""ds41 : noyaux GPU écrits en assembleur généré (gfx1151), à côté des noyaux HIP compilés (qui restent la référence).
   python3 gen.py <sortie.s> <sortie.h>
Bibliothèque : asm.py (copie de halo/engine/q4asm/asm.py).

k_p8_<K>_t<NT> : expert MXFP4 « canonique », mêmes opérations dans le même ordre que mxfp4s_canon_p8_k (hip/kernels.hip),
donc mêmes bits. Une wave = 8 lignes ; voie = (ligne rs = voie >> 2, sous-bloc sub = voie & 3) ; une voie lit un dword
(8 quartets) par bloc de 32 poids et tient 8 accumulateurs par token : acc[j] = fma(poids, x, acc[j]) bloc après bloc ;
puis l'arbre : (sub, sub + 2), (sub, sub + 1), j et j + 4, 0 et 2, 1 et 3, 0 et 1.
Décodage : table LDS de 256 entrées (un octet de poids -> ses deux valeurs e2m1_raw en f32), une lecture par octet au
lieu d'une conversion par quartet ; poids = e2m1_raw * 2^(échelle + 14 - 127) comme le noyau HIP (DEC = 1)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "kernels"))
import asm
from asm import Kernel

def p8(name, K, NT, BS=8, WPB=4, PIPE=0, knobs=(), me=False):
    nblk = K // 32
    assert K % 32 == 0 and nblk % BS == 0 and BS % 4 == 0 and WPB in (1, 2, 4, 8)
    threads = WPB * 32
    if me:
        args = [("w_ptrs", "p"), ("s_ptrs", "p"), ("x_ptrs", "p"), ("y_ptrs", "p"), ("tok_arr", "p"), ("xs", "u"), ("ys", "u"), ("rows", "u")]
    else:
        args = [("w", "p"), ("s", "p"), ("x", "p"), ("y", "p"), ("xs", "u"), ("ys", "u"), ("rows", "u")] + [(f"tok{t}", "u") for t in range(NT)]
    k = Kernel(name, args, threads=threads, knobs=knobs, wgid=2 if me else 1, doc=f"expert MXFP4 canonique, k = {K}, {NT} token(s), me={me}")
    A = k.arg
    end = k.label("end")
    # table de decodage : entree e (un octet) = les deux valeurs e2m1_raw(e & 15) et e2m1_raw(e >> 4).
    # f16tab : deux f16 dans un dword (4 octets par entree, 1 Ko de LDS au lieu de 2) : la lecture de table est le
    # goulot du noyau (8 octets de LDS par 2 poids, 8x le debit des poids) et la moitie suffit.
    FT = k.knob("f16tab")
    TAB = k.lds(1024 if FT else 2048, 4 if FT else 8)
    with k.phase():
        e = k.v(); c = k.v(); t1 = k.v(); t2 = k.v(); f = k.v(2); ta = k.v()
        for ei in range(256 // threads):
            if ei == 0: k.i("v_mov_b32", e, k.tid)
            else: k.i("v_add_nc_u32", e, ei * threads, k.tid)
            for h in range(2):
                if h == 0: k.i("v_and_b32", c, 15, e)
                else: k.i("v_lshrrev_b32", c, 4, e)
                k.i("v_and_b32", t1, 7, c); k.i("v_lshlrev_b32", t1, 9, t1)
                k.i("v_and_b32", t2, 8, c); k.i("v_lshlrev_b32", t2, 12, t2)
                k.i("v_or_b32", t1, t1, t2)
                if FT: k.i("v_mov_b32", f[h], t1)
                else: k.i("v_cvt_f32_f16", f[h], t1)
            if FT:
                k.i("v_lshlrev_b32", t2, 16, f[1]); k.i("v_or_b32", f[0], f[0], t2)
                k.i("v_lshlrev_b32", ta, 2, e)
                k.dstore(32, ta, f[0], TAB)
            else:
                k.i("v_lshlrev_b32", ta, 3, e)
                k.dstore(64, ta, f, TAB)
    k.barrier()
    # ---- la wave : première ligne, sortie si elle est hors de la matrice
    srow = k.s(); st = k.s()
    k.wave_id(srow)
    k.i("s_mul_i32", st, k.wgx, WPB); k.i("s_add_u32", srow, st, srow); k.i("s_lshl_b32", srow, srow, 3)
    k.i("s_cmp_ge_u32", srow, A["rows"]); k.br("scc1", end)
    if k.knob("empty"): k.br("", end)
    if me:
        w_ptr, s_ptr, x_ptr, y_ptr = k.s(2), k.s(2), k.s(2), k.s(2)
        tok_s = [k.s() for _ in range(NT)]
        with k.phase():
            e8 = k.v(); k.i("v_lshlrev_b32", e8, 3, k.wgy)
            vp = [k.v(2, align=2) for _ in range(4)]
            k.gload(64, vp[0], e8, A["w_ptrs"], 0)
            k.gload(64, vp[1], e8, A["s_ptrs"], 0)
            k.gload(64, vp[2], e8, A["x_ptrs"], 0)
            k.gload(64, vp[3], e8, A["y_ptrs"], 0)
            st_e = k.s(); k.i("s_mul_i32", st_e, k.wgy, NT * 4)
            et = k.v(); k.i("v_mov_b32", et, st_e)
            vt = [k.v() for _ in range(NT)]
            for tk in range(NT):
                k.gload(32, vt[tk], et, A["tok_arr"], tk * 4)
            k.need(*vp, *vt)
            for dst_s, src_v in ((w_ptr, vp[0]), (s_ptr, vp[1]), (x_ptr, vp[2]), (y_ptr, vp[3])):
                k.i("v_readfirstlane_b32", dst_s[0], src_v[0])
                k.i("v_readfirstlane_b32", dst_s[1], src_v[1])
            for tk in range(NT):
                k.i("v_readfirstlane_b32", tok_s[tk], vt[tk])
            k.free(st_e)
    else:
        w_ptr, s_ptr, x_ptr, y_ptr = A["w"], A["s"], A["x"], A["y"]
        tok_s = [A[f"tok{tk}"] for tk in range(NT)]
    lane = k.v(); sub = k.v(); vrow = k.v(); vw = k.v(); vs = k.v(); t = k.v()
    vx = [k.v() for _ in range(NT)]
    k.i("v_and_b32", lane, 31, k.tid)
    k.i("v_and_b32", sub, 3, lane)
    k.i("v_lshrrev_b32", t, 2, lane); k.i("v_add_nc_u32", vrow, srow, t)
    k.i("s_sub_u32", st, A["rows"], 1); k.i("v_min_u32", t, st, vrow)                 # ligne bornée (lecture seulement)
    k.i("s_mov_b32", st, nblk * 16); k.i("v_mul_lo_u32", vw, t, st)
    k.i("v_lshlrev_b32", vs, 4 if k.knob("wq") else 2, sub); k.i("v_add_nc_u32", vw, vw, vs)   # poids : ligne * nblk * 16 + sub * 4 (wq : sub * 16)
    k.i("s_mov_b32", st, nblk); k.i("v_mul_lo_u32", vs, t, st)                        # échelles : ligne * nblk
    for tk in range(NT):
        k.i("s_mul_i32", st, tok_s[tk], A["xs"]); k.i("s_lshl_b32", st, st, 2)
        k.i("v_lshlrev_b32", vx[tk], 5, sub); k.i("v_add_nc_u32", vx[tk], st, vx[tk])  # x : tok * xs * 4 + sub * 32
    k.free(lane)
    acc = [[k.v() for _ in range(8)] for _ in range(NT)]
    for tk in range(NT):
        for j in range(8): k.i("v_mov_b32", acc[tk][j], 0)
    nset = 2 if PIPE else 1
    D = [[k.v() for _ in range(BS)] for _ in range(nset)]
    SC = [[k.v() for _ in range(BS // 4)] for _ in range(nset)]
    if k.knob("nox"):                                   # variante de mesure sans x : un seul bloc de registres, partagé
        x1 = k.v(8, align=4)
        X = [[[x1 for _ in range(BS)] for _ in range(NT)] for _ in range(nset)]
    else:
        X = [[[k.v(8, align=4) for _ in range(BS)] for _ in range(NT)] for _ in range(nset)]
    sf = k.v(); ti = k.v(); W2 = [k.v() if k.knob("f16tab") else k.v(2) for _ in range(4)]; wq = k.v(); WT = k.v(2)

    WQ = k.knob("wq")
    if WQ: LQ = [[k.v(4, align=4) for _ in range(BS // 4)] for _ in range(nset)]
    def load(z):
        if WQ:
            # voie (ligne, sub) : bloc 4q + sub en entier (16 octets) -> le quad lit 64 octets contigus = une ligne de cache
            for q in range(BS // 4): k.gload(128, LQ[z][q], vw, w_ptr, q * 64)
        elif not k.knob("now"):
            for u in range(BS): k.gload(32, D[z][u], vw, w_ptr, u * 16)
        if not k.knob("nos"):
            for q in range(BS // 4): k.gload(32, SC[z][q], vs, s_ptr, q * 4)
        if not k.knob("nox"):
            for tk in range(NT):
                for u in range(BS):
                    k.gload(128, X[z][tk][u][0:4], vx[tk], x_ptr, u * 128)
                    k.gload(128, X[z][tk][u][4:8], vx[tk], x_ptr, u * 128 + 16)
        k.i("v_add_nc_u32", vw, BS * 16, vw); k.i("v_add_nc_u32", vs, BS, vs)
        for tk in range(NT): k.i("v_add_nc_u32", vx[tk], BS * 128, vx[tk])

    def comp(z):
        for u in range(BS):
            k.i("v_bfe_u32", sf, SC[z][u >> 2], 8 * (u & 3), 8)
            k.i("v_add_nc_u32", sf, 14, sf); k.i("v_lshlrev_b32", sf, 23, sf)       # 2^(échelle + 14 - 127)
            if FT:
                for b in range(4):                                                  # les 4 lectures de table d'abord
                    if b == 0: k.i("v_lshlrev_b32", ti, 2, D[z][u])
                    else: k.i("v_lshrrev_b32", ti, 8 * b - 2, D[z][u])
                    k.i("v_and_b32", ti, 0x3fc, ti)
                    if not k.knob("nodec"): k.dload(32, W2[b], ti, TAB)
                for b in range(4):
                    k.i("v_cvt_f32_f16", WT[0], W2[b])                              # quartet bas
                    k.i("v_lshrrev_b32", ti, 16, W2[b])
                    k.i("v_cvt_f32_f16", WT[1], ti)                                 # quartet haut
                    for h in range(2):
                        j = 2 * b + h
                        if not k.knob("noarith"):
                            k.i("v_mul_f32", wq, WT[h], sf)
                            for tk in range(NT): k.i("v_fmac_f32", acc[tk][j], wq, X[z][tk][u][j])
            else:
                for b in range(4):                                                  # les 4 lectures de table d'abord
                    if b == 0: k.i("v_lshlrev_b32", ti, 3, D[z][u])
                    else: k.i("v_lshrrev_b32", ti, 8 * b - 3, D[z][u])
                    k.i("v_and_b32", ti, 0x7f8, ti)
                    if not k.knob("nodec"): k.dload(64, W2[b], ti, TAB)
                for b in range(4):
                    for h in range(2):
                        j = 2 * b + h
                        if not k.knob("noarith"):
                            k.i("v_mul_f32", wq, W2[b][h], sf)
                            for tk in range(NT): k.i("v_fmac_f32", acc[tk][j], wq, X[z][tk][u][j])
        # variantes de mesure : les chargements du jeu z non utilisés sont quand même attendus ici (sans effet sur le vrai noyau)
        if WQ: k.need(*LQ[z])
        k.need(*D[z], *SC[z], *W2, *([] if k.knob("nox") else [X[z][tk][u] for tk in range(NT) for u in range(BS)]))

    turns = nblk // BS
    ctr = k.s()
    if not PIPE:
        k.i("s_mov_b32", ctr, turns)
        with k.loop(ctr):
            load(0); comp(0)
    else:
        # tours 0 .. turns-1 ; les chargements du tour suivant partent avant le calcul du tour courant
        load(0)
        pairs = (turns - 1) // 2                      # boucles de deux tours : charge B, calcule A, charge A, calcule B
        if pairs:
            k.i("s_mov_b32", ctr, pairs)
            with k.loop(ctr, carry=True):
                load(1); comp(0); load(0); comp(1)
        if turns % 2 == 0:
            load(1); comp(0); comp(1)
        else:
            comp(0)
    # ---- arbre et sorties
    for tk in range(NT):
        a = acc[tk]
        for perm in ("[2,3,0,1]", "[1,0,3,2]"):
            for j in range(8):
                k.i("v_mov_b32_dpp", t, a[j], mod=f"quad_perm:{perm} row_mask:0xf bank_mask:0xf")
                k.i("v_add_f32", a[j], a[j], t)
        for j in range(4): k.i("v_add_f32", a[j], a[j], a[j + 4])
        k.i("v_add_f32", a[0], a[0], a[2]); k.i("v_add_f32", a[1], a[1], a[3])
        k.i("v_add_f32", a[0], a[0], a[1])
    k.drain()
    k.i("v_cmp_gt_u32", "vcc_lo", A["rows"], vrow)
    k.i("s_and_b32", "exec_lo", "vcc_lo", 0x11111111)                                 # voies sub == 0 des lignes réelles
    k.i("v_lshlrev_b32", vw, 2, vrow)
    for tk in range(NT):
        if tk == 0: k.gstore(32, vw, acc[0][0], y_ptr)
        else:
            k.i("s_mul_i32", st, A["ys"], 4 * tk); k.i("v_add_nc_u32", t, st, vw)
            k.gstore(32, t, acc[tk][0], y_ptr)
    k.i("s_mov_b32", "exec_lo", -1)
    k.place(end)
    k.end()

def r32(name, K, NT, G=8, WPB=1, XP=1, knobs=()):
    """k_r32_<K>_t<NT> : expert MXFP4 canonique, une VOIE = une LIGNE (une wave = 32 lignes). Chaque voie lit sa ligne
    d'un seul trait (16 octets = un bloc de 32 poids par chargement : un flux contigu par voie), tient les 32
    accumulateurs de la ligne par token (acc[i] = fma(poids, x, acc[i]) bloc après bloc, i = position dans le bloc)
    et fait l'arbre dans ses registres (i et i + 16, 8, 4, 2, 1) : mêmes opérations dans le même ordre que
    mxfp4s_canon_p8_k et que le noyau CPU, donc mêmes bits. x est le même pour toutes les voies (adresses uniformes).
    G : blocs par tour (les chargements du tour suivant partent avant le calcul du tour courant) ;
    XP = 1 : les x de l'étape suivante (bloc, token) sont chargés avant le calcul de l'étape courante."""
    nblk = K // 32
    assert K % 32 == 0 and nblk % G == 0 and G % 4 == 0
    threads = WPB * 32
    k = Kernel(name, [("w", "p"), ("s", "p"), ("x", "p"), ("y", "p"), ("xs", "u"), ("ys", "u"), ("rows", "u")] +
               [(f"tok{t}", "u") for t in range(NT)], threads=threads, knobs=knobs, wgid=1, doc=f"expert MXFP4 canonique, voie = ligne, k = {K}, {NT} token(s)")
    A = k.arg
    end = k.label("end")
    TAB = k.lds(2048, 8)
    with k.phase():
        e = k.v(); c = k.v(); t1 = k.v(); t2 = k.v(); f = k.v(2); ta = k.v()
        for ei in range(256 // threads):
            if ei == 0: k.i("v_mov_b32", e, k.tid)
            else: k.i("v_add_nc_u32", e, ei * threads, k.tid)
            for h in range(2):
                if h == 0: k.i("v_and_b32", c, 15, e)
                else: k.i("v_lshrrev_b32", c, 4, e)
                k.i("v_and_b32", t1, 7, c); k.i("v_lshlrev_b32", t1, 9, t1)
                k.i("v_and_b32", t2, 8, c); k.i("v_lshlrev_b32", t2, 12, t2)
                k.i("v_or_b32", t1, t1, t2)
                k.i("v_cvt_f32_f16", f[h], t1)
            k.i("v_lshlrev_b32", ta, 3, e)
            k.dstore(64, ta, f, TAB)
    k.barrier()
    srow = k.s(); st = k.s()
    k.wave_id(srow)
    k.i("s_mul_i32", st, k.wgx, WPB); k.i("s_add_u32", srow, st, srow); k.i("s_lshl_b32", srow, srow, 5)
    k.i("s_cmp_ge_u32", srow, A["rows"]); k.br("scc1", end)
    if k.knob("empty"): k.br("", end)
    vrow = k.v(); vw = k.v(); vs = k.v(); t = k.v()
    vx = [k.v() for _ in range(NT)]
    k.i("v_and_b32", t, 31, k.tid); k.i("v_add_nc_u32", vrow, srow, t)
    k.i("s_sub_u32", st, A["rows"], 1); k.i("v_min_u32", t, st, vrow)
    k.i("s_mov_b32", st, nblk * 16); k.i("v_mul_lo_u32", vw, t, st)
    k.i("s_mov_b32", st, nblk); k.i("v_mul_lo_u32", vs, t, st)
    for tk in range(NT):
        k.i("s_mul_i32", st, A[f"tok{tk}"], A["xs"]); k.i("s_lshl_b32", st, st, 2); k.i("v_mov_b32", vx[tk], st)
    acc = [k.v(32) for _ in range(NT)]
    for tk in range(NT):
        for j in range(32): k.i("v_mov_b32", acc[tk][j], 0)
    Wd = [[k.v(4, align=4) for _ in range(G)] for _ in range(2)]
    SC = [[k.v() for _ in range(G // 4)] for _ in range(2)]
    X = [[k.v(32, align=4) for _ in range(G)] for _ in range(NT)]
    WQ = k.v(32)
    sf = k.v(); ti = k.v(); W2 = [k.v(2) for _ in range(4)]
    state = {"par": 0}

    def load(z):
        if not k.knob("now"):
            for u in range(G): k.gload(128, Wd[z][u], vw, A["w"], u * 16)
        if not k.knob("nos"):
            for q in range(G // 4): k.gload(32, SC[z][q], vs, A["s"], q * 4)
        k.i("v_add_nc_u32", vw, G * 16, vw); k.i("v_add_nc_u32", vs, G, vs)

    def xall():
        if not k.knob("nox"):
            for tk in range(NT):
                for u in range(G):
                    for q in range(8): k.gload(128, X[tk][u][4 * q: 4 * q + 4], vx[tk], A["x"], u * 128 + 16 * q)
        for tk in range(NT): k.i("v_add_nc_u32", vx[tk], G * 128, vx[tk])

    def comp(z, last):
        for u in range(G):
            k.i("v_bfe_u32", sf, SC[z][u >> 2], 8 * (u & 3), 8)
            k.i("v_add_nc_u32", sf, 14, sf); k.i("v_lshlrev_b32", sf, 23, sf)
            for q in range(4):
                for b in range(4):
                    if b == 0: k.i("v_lshlrev_b32", ti, 3, Wd[z][u][q])
                    else: k.i("v_lshrrev_b32", ti, 8 * b - 3, Wd[z][u][q])
                    k.i("v_and_b32", ti, 0x7f8, ti)
                    if not k.knob("nodec"): k.dload(64, W2[b], ti, TAB)
                for b in range(4):
                    for h in range(2):
                        if not k.knob("noarith"): k.i("v_mul_f32", WQ[8 * q + 2 * b + h], W2[b][h], sf)
                k.need(*W2)
            for tk in range(NT):
                if not k.knob("noarith"):
                    for j in range(32): k.i("v_fmac_f32", acc[tk][j], WQ[j], X[tk][u][j])
                k.need(X[tk][u])
        k.need(*[r for w4 in Wd[z] for r in [w4]], *SC[z])

    turns = nblk // G
    ctr = k.s()
    load(0)
    pairs = (turns - 1) // 2
    if pairs:
        k.i("s_mov_b32", ctr, pairs)
        with k.loop(ctr, carry=True):
            xall(); load(1); comp(0, False); xall(); load(0); comp(1, False)
    if turns % 2 == 0:
        xall(); load(1); comp(0, False); xall(); comp(1, True)
    else:
        xall(); comp(0, True)
    for tk in range(NT):
        a = acc[tk]
        for h in (16, 8, 4, 2, 1):
            for i in range(h): k.i("v_add_f32", a[i], a[i], a[i + h])
    k.drain()
    k.i("v_cmp_gt_u32", "vcc_lo", A["rows"], vrow)
    k.i("s_mov_b32", "exec_lo", "vcc_lo")
    k.i("v_lshlrev_b32", vw, 2, vrow)
    for tk in range(NT):
        if tk == 0: k.gstore(32, vw, acc[0][0], A["y"])
        else:
            k.i("s_mul_i32", st, A["ys"], 4 * tk); k.i("v_add_nc_u32", t, st, vw)
            k.gstore(32, t, acc[tk][0], A["y"])
    k.i("s_mov_b32", "exec_lo", -1)
    k.place(end)
    k.end()

def fp8k(name, K, NR=1, NT=1, GRP=1, RR=16, DEPTH=2, knobs=()):
    """k_f8_<K>_n<NR>t<NT>r<RR> : projection FP8 (MXFP8 : e4m3 + une echelle E8M0 par bloc de 32 colonnes), NT tokens.
    Une vague par bloc de 512 colonnes (SEG = ceil(K/512) vagues par bloc) ; le bloc traite RR lignes.
      - les R lignes d un TOUR sont calculees d affilee (aucun barrage entre elles), puis les SEG vagues reduisent
        les R x NT sommes EN PARALLELE (une tache = une ligne et un token) ;
      - les poids des lignes suivantes sont charges AVANT le calcul de la ligne courante (DEPTH lignes en vol) ;
      - x (16 flottants par voie et par token) est lu UNE fois par bloc pour ses RR lignes ; les poids sont decodes
        une fois par ligne pour les NT tokens.
    Meme arithmetique, meme ordre (j croissants, arbre shfl_down 16,8,4,2,1) : bit a bit identique.
    Contrat arithmetique EXACT du moteur (fp8s_cpu variante 23, verifie 0 ecart sur les poids reels) :
      par groupe de 4 : pB = w1*x1 (mul arrondie), t = fma(w0,x0,pB), t = fma(w2,x2,t), t = fma(w3,x3,t), sb += t ;
      acc = acc + sb*2^(s+8-127) (mul arrondie + add, jamais de fma)."""
    assert NR == 1 and 1 <= NT <= 8
    J = (K + 511) // 512
    SEG = J
    threads = SEG * 32
    TB8 = "tab8" in knobs
    TBH = "tab16" in knobs
    tabsz = 1028 if TB8 else 516 if TBH else 0
    # lignes par tour : R divise RR. LDS = R * SEG * 128 * (NT + 1) + table. Limite : 64 Ko quand les registres
    # n autorisent de toute facon qu un bloc par CU (SEG >= 16, ou x de plusieurs tokens en registres : NT >= 3 et
    # SEG >= 10), 32 Ko sinon (2 blocs par CU).
    lim = 65536 if (SEG >= 16 or (NT >= 3 and SEG >= 10)) else 32768
    for kn in knobs:
        if kn.startswith("ldslim"): lim = int(kn[6:]) * 1024
    # PR (defaut ; knob "nopr" : ancien rangement somme + echelle) : la phase 1 range le PRODUIT sb * 2^(s+8-127) (la
    # meme multiplication arrondie, memes operandes) ; la phase 2 n a plus qu a additionner dans l ordre : moitie moins
    # de lectures LDS, plus de multiplication dans la chaine, plus de zone d echelles.
    PR = "nopr" not in knobs
    R = 1
    for cand in (16, 8, 4, 2, 1):
        if cand <= RR and RR % cand == 0 and cand * SEG * 128 * (NT + (0 if PR else 1)) + tabsz <= lim:
            R = cand
            break
    if NT == 1 and R == 16 and SEG < 16: R = 8            # reglage historique a un token (inchange)
    NROUND = RR // R
    args = [("w", "p"), ("x", "p"), ("y", "p"), ("rows", "u"), ("ws", "u"), ("xs", "u"), ("ys", "u")] + \
           [(f"tok{t}", "u") for t in range(NT)]
    k = Kernel(name, args, threads=threads, knobs=knobs, wgid=1,
               doc=f"projection FP8 exacte, k = {K}, {SEG} vagues, {RR} lignes par bloc ({R} par tour), {NT} token(s)")
    A = k.arg
    end = k.label("end")
    TAB8 = k.lds(1028, 4) if TB8 else 0                       # 256 entrees de 4 octets + 1 emplacement perdu
    TABH = k.lds(516, 4) if TBH else 0                        # 256 entrees f16 + rebut
    SB = k.lds(R * NT * SEG * 128, 4)                         # sommes : (ligne du tour, token, vague, voie)
    SC = 0 if PR else k.lds(R * SEG * 128, 4)                 # echelles : (ligne du tour, vague, voie)
    srow0 = k.s(); sw = k.s(); st = k.s(); st2 = k.s(); sy = k.s()
    k.wave_id(sw)
    k.i("s_mul_i32", srow0, k.wgx, RR)
    out = k.label("fin")
    k.i("s_cmp_ge_u32", srow0, A["rows"]); k.br("scc1", out)
    lane = k.v(); wave = k.v(); VC = k.v(); SV = k.v(); tmp = k.v(); tmp2 = k.v()
    k.i("v_and_b32", lane, 31, k.tid)
    k.i("v_lshrrev_b32", wave, 5, k.tid)
    k.i("v_lshlrev_b32", VC, 4, lane); k.i("v_lshlrev_b32", tmp, 9, wave)
    k.i("v_add_nc_u32", VC, VC, tmp)                                     # 16*lane + 512*vague
    k.i("v_lshlrev_b32", SV, 7, wave); k.i("v_lshlrev_b32", tmp, 2, lane)
    k.i("v_add_nc_u32", SV, SV, tmp)                                     # 128*vague + 4*lane (LDS)
    msk = (K % 512) != 0
    xb = k.v()
    # colonne de la voie, bornee a K-16 : la queue (k non multiple de 512) est masquee a zero, mais ses adresses
    # doivent rester DANS la ligne (sinon le dernier bloc lit l octet d echelle et le x du debut du tampon suivant)
    VCC = VC
    if msk:
        VCC = k.v(); KB = k.v()
        k.i("v_mov_b32", KB, K - 16); k.i("v_min_u32", VCC, VC, KB)
    k.i("v_lshlrev_b32", tmp, 2, VCC)                                     # colonne -> octet de x
    if GRP > 1:                                                          # projection groupee (RR divise GRP)
        k.i("v_lshrrev_b32", tmp2, GRP.bit_length() - 1, srow0)
        k.i("v_mul_lo_u32", tmp2, tmp2, K * 4); k.i("v_add_nc_u32", tmp, tmp, tmp2)
    if TB8 or TBH:
        # table de decodage : l octet e4m3 -> sa valeur (le decodage ALU coute 6 instructions par poids, la table 1)
        with k.phase():
            te = k.v(); tc = k.v(); th = k.v(); tf = k.v(); tq = k.v(); ti8 = k.v()
            for ei in range((256 + threads - 1) // threads):
                if ei == 0: k.i("v_mov_b32", te, k.tid)
                else: k.i("v_add_nc_u32", te, ei * threads, k.tid)
                k.i("v_cmp_lt_u32", "vcc_lo", te, 256)
                k.i("v_cndmask_b32", ti8, 256, te, "vcc_lo")    # hors 0..255 : emplacement perdu (jamais lu)
                k.i("v_and_b32", th, 0x80, te); k.i("v_lshlrev_b32", th, 8, th)
                k.i("v_and_b32", tf, 0x7f, te); k.i("v_lshlrev_b32", tf, 7, tf)
                k.i("v_or_b32", tq, th, tf)
                if TBH:
                    k.i("v_lshlrev_b32", ti8, 1, ti8)
                    k.dstore16(ti8, tq, TABH)
                else:
                    k.i("v_cvt_f32_f16", tq, tq)
                    k.i("v_lshlrev_b32", ti8, 2, ti8)
                    k.dstore(32, ti8, tq, TAB8)
        k.barrier()
    # x ne depend ni de la ligne ni du tour : une seule lecture par token pour tout le bloc
    XS = [k.v(16, align=4) for _ in range(NT)]
    for t in range(NT):
        k.i("s_mul_i32", st, A[f"tok{t}"], A["xs"]); k.i("s_lshl_b32", st, st, 2)
        k.i("v_add_nc_u32", xb, st, tmp)
        for q in range(4):
            if k.knob("nox"):                         # variante de mesure : x non lu
                for c in range(4): k.i("v_mov_b32", XS[t][4 * q + c], 1.0)
            else: k.gload(128, XS[t][4 * q:4 * q + 4], xb, A["x"], 16 * q)
    k.need(*XS)
    NS = DEPTH + 1                                        # jeux de registres de poids en vol (profondeur + celui
                                                          # qu on calcule) ; l adresse d un chargement est lue a
                                                          # l emission, donc une seule paire WR/SR suffit
    WR = k.v(); SR = k.v()
    W1 = [k.v(4, align=4) for _ in range(NS)]
    SW = [k.v() for _ in range(NS)]
    WQ = [k.v(16) for _ in range(2 if NT == 1 else 1)]
    sb = k.v(); t0 = k.v(); ti = k.v(); hh = k.v(); ff = k.v(); SCV = k.v()
    ZR = k.v(); KV = k.v()
    IL = not k.knob("noil")
    # ROT (defaut des que NT >= 2 ; knob "norot") : temporaires TOURNANTS (4 pour le decodage, 2 jeux somme + 4 produits
    # pour deux tokens voisins) : sans cela chaque reutilisation du meme registre enchaine les instructions en serie,
    # et une chaine dependante ne tourne qu a 1 instruction pour 3 cycles (asm.schedule). L ordonnanceur entrelace.
    ROT = IL and not k.knob("norot") and (NT >= 2 or k.knob("rot"))
    TG = [t0] + [k.v() for _ in range(3)] if IL else None
    if ROT:
        TIS = [ti] + [k.v() for _ in range(3)]
        SBS = [sb, k.v()]
        TGS = [TG, [k.v() for _ in range(4)]]
    else:
        TIS = [ti] * 4; SBS = [sb, sb]; TGS = [TG, TG]
    if msk:
        k.i("v_mov_b32", ZR, 0); k.i("v_mov_b32", KV, K)
    k.i("s_mul_i32", st2, A["rows"], A["ws"])
    k.permsel()                                                          # selecteurs de permlanex16 : initialises une
                                                                         # fois, dans le chemin COMMUN (les vagues 1..SEG-1
                                                                         # les utilisaient non initialises)

    def rowaddr(z, row):
        """WR / SR = offsets poids / echelle de la ligne srow0 + row (bornee pour la lecture)"""
        k.i("v_add_nc_u32", tmp, sbase, row)                              # sbase = premiere ligne du tour courant
        k.i("v_sub_nc_u32", WR, A["rows"], 1); k.i("v_min_u32", tmp, WR, tmp)
        k.i("v_mul_lo_u32", WR, tmp, A["ws"]); k.i("v_add_nc_u32", WR, WR, VCC)
        k.i("v_mul_lo_u32", tmp, tmp, K // 32)
        k.i("v_add_nc_u32", SR, st2, tmp)
        k.i("v_lshrrev_b32", tmp2, 5, VCC); k.i("v_add_nc_u32", SR, SR, tmp2)   # octet d echelle = VCC / 32

    def preload(z, row):
        if k.knob("now"):
            k.i("v_mov_b32", W1[z][0], 0); k.i("v_mov_b32", W1[z][1], 0)
            k.i("v_mov_b32", W1[z][2], 0); k.i("v_mov_b32", W1[z][3], 0); k.i("v_mov_b32", SW[z], 120)
            return
        rowaddr(z, row)
        k.gload(128, W1[z], WR, A["w"], 0, mod="slc")
        k.gload(8, SW[z], SR, A["w"], 0, mod="slc")

    def dorow(z, row, slot):
        nonlocal sb, TG
        k.need(W1[z], SW[z])
        k.i("v_add_nc_u32", SCV, 8, SW[z]); k.i("v_lshlrev_b32", SCV, 23, SCV)
        wq = WQ[z % len(WQ)]
        if TB8 or TBH:
            for p in range(16):
                q = p & 3
                sh = 2 if TB8 else 1
                tr = TIS[p & 3]
                if q == 0: k.i("v_lshlrev_b32", tr, sh, W1[z][p >> 2])
                else: k.i("v_lshrrev_b32", tr, 8 * q - sh, W1[z][p >> 2])
                k.i("v_and_b32", tr, (0x3fc if TB8 else 0x1fe), tr)
                if k.knob("nodec"): k.i("v_mov_b32", wq[p], tr)
                elif TB8: k.dload(32, wq[p], tr, TAB8)
                else: k.dload16(wq[p], tr, TABH)
            k.need(*wq)                              # une seule attente pour les 16 lectures de table
            if TBH:
                for p in range(16): k.i("v_cvt_f32_f16", wq[p], wq[p])
        else:
            for p in range(16):
                k.i("v_bfe_u32", ti, W1[z][p >> 2], (p & 3) * 8, 8)
                k.i("v_and_b32", hh, 0x80, ti); k.i("v_lshlrev_b32", hh, 8, hh)
                k.i("v_and_b32", ff, 0x7f, ti); k.i("v_lshlrev_b32", ff, 7, ff)
                k.i("v_or_b32", hh, hh, ff); k.i("v_cvt_f32_f16", wq[p], hh)
        if msk:
            k.i("v_cmp_lt_u32", "vcc_lo", VC, KV)
            if PR: k.i("v_cndmask_b32", SCV, ZR, SCV, "vcc_lo")          # voies hors bornes : echelle a zero
        sb0 = sb
        for t in range(NT):
            X = XS[t]
            sb = SBS[t & 1]; TG = TGS[t & 1]; tia = TIS[t & 3]
            k.i("v_mov_b32", sb, 0)
            if k.knob("noarith"):
                k.i("v_add_f32", sb, sb, wq[0])
            elif IL:
                # memes operations, memes operandes, meme ordre PAR VALEUR ; seules les 4 chaines independantes
                # (une par groupe de 4 colonnes) sont entrelacees au lieu d etre mises bout a bout sur un registre
                for gg in range(4): k.i("v_mul_f32", TG[gg], wq[4 * gg + 1], X[4 * gg + 1])
                for gg in range(4): k.i("v_fmac_f32", TG[gg], wq[4 * gg], X[4 * gg])
                for gg in range(4): k.i("v_fmac_f32", TG[gg], wq[4 * gg + 2], X[4 * gg + 2])
                for gg in range(4): k.i("v_fmac_f32", TG[gg], wq[4 * gg + 3], X[4 * gg + 3])
                for gg in range(4): k.i("v_add_f32", sb, sb, TG[gg])
            else:
                for gg in range(4):
                    o = 4 * gg
                    k.i("v_mul_f32", t0, wq[o + 1], X[o + 1])
                    k.i("v_fmac_f32", t0, wq[o], X[o])
                    k.i("v_fmac_f32", t0, wq[o + 2], X[o + 2])
                    k.i("v_fmac_f32", t0, wq[o + 3], X[o + 3])
                    k.i("v_add_f32", sb, sb, t0)
            if msk: k.i("v_cndmask_b32", sb, ZR, sb, "vcc_lo")           # voies hors bornes : contribution a zero
            if PR: k.i("v_mul_f32", sb, sb, SCV)                         # le terme de la chaine : sb * 2^(s+8-127)
            k.i("v_add_nc_u32", tia, SV, ((slot * NT + t) * SEG) * 128)
            if not k.knob("nost"): k.dstore(32, tia, sb, SB)
        sb = sb0
        if not PR:
            if msk: k.i("v_cndmask_b32", SCV, ZR, SCV, "vcc_lo")         # ... et echelle a zero
            k.i("v_add_nc_u32", ti, SV, (slot * SEG) * 128)
            k.dstore(32, ti, SCV, SC)

    # Les NROUND tours sont une BOUCLE a l execution (un seul exemplaire du code d un tour), plus un deroulage : deroule
    # sur 16 lignes le noyau a 6 tokens pese ~30 Ko d instructions, et dans le moteur chaque noyau ne revient qu apres
    # d autres : son code n est plus en cache et il paie ~15 us par lancement (banc f8c, BENCH_FLUSH=2 : 143 -> 158 us).
    # knob "unroll" : ancien deroulage (A/B).
    sbase = k.s()
    k.i("s_mov_b32", sbase, srow0)
    NTASK = R * NT                                         # taches de reduction d un tour : (ligne, token)
    LOOPR = NROUND > 1 and not k.knob("unroll")
    def one_round():
        for d in range(min(DEPTH, R)): preload(d % NS, d)                 # DEPTH lignes de poids en vol
        for r in range(R):
            if r + DEPTH < R: preload((r + DEPTH) % NS, r + DEPTH)
            dorow(r % NS, r, r)                # slot LDS = ligne DANS le tour (les sommes du tour tiennent en R)
        k.barrier()
        # ---- phase 2 : les SEG vagues reduisent les R x NT sommes du tour en parallele
        if PR and not k.knob("oldp2"):
            # La tache q = ligne * NT + token est a l adresse LDS SB + q * SEG * 128 : la vague sw prend les taches
            # (m * G + g) * SEG + sw, g < G, calculees par l arithmetique scalaire (plus de cascade de 2 x NTASK
            # comparaisons / sauts par vague et par tour). Les G chaines d additions (inevitablement en serie, j
            # croissant) et les G arbres sont entrelaces par l ordonnanceur.
            P = (NTASK + SEG - 1) // SEG
            G = min(4, P)
            Mq = (65536 + NT - 1) // NT
            assert all((q * Mq) >> 16 == q // NT for q in range(NTASK))
            for m in range(0 if k.knob("nop2") else (P + G - 1) // G):
                with k.phase():
                    ng = min(G, P - m * G)
                    AS = [k.v(SEG) for _ in range(ng)]; SBG = [k.v() for _ in range(ng)]; TQ = [k.v() for _ in range(ng)]
                    BA = [k.v() for _ in range(ng)]
                    sq = [k.s() for _ in range(ng)]; sa = k.s()
                    k.i("v_lshlrev_b32", tmp, 2, lane)
                    for g in range(ng):
                        k.i("s_add_u32", sq[g], sw, (m * G + g) * SEG)
                        k.i("s_min_u32", sa, sq[g], NTASK - 1)                    # lecture bornee (tache absente : non rangee)
                        k.i("s_mul_i32", sa, sa, SEG * 128)
                        k.i("v_add_nc_u32", BA[g], sa, tmp)
                    for j in range(SEG):
                        for g in range(ng): k.dload(32, AS[g][j], BA[g], SB + j * 128)
                    k.need(*AS)
                    for g in range(ng): k.i("v_mov_b32", SBG[g], 0)
                    for j in range(SEG):
                        for g in range(ng): k.i("v_add_f32", SBG[g], SBG[g], AS[g][j])
                    for g in range(ng): k.wave_sum_down(SBG[g], TQ[g])
                    k.drain()
                    k.i("v_cmp_eq_u32", "vcc_lo", 0, lane)
                    k.i("s_and_b32", "exec_lo", "exec_lo", "vcc_lo")
                    for g in range(ng):
                        skip = k.label("c")
                        k.i("s_cmp_ge_u32", sq[g], NTASK); k.br("scc1", skip)
                        if NT > 1:
                            k.i("s_mul_i32", sa, sq[g], Mq); k.i("s_lshr_b32", sa, sa, 16)      # ligne du tour = q / NT
                            k.i("s_mul_i32", st, sa, NT); k.i("s_sub_u32", sq[g], sq[g], st)    # token = q % NT
                        else:
                            k.i("s_mov_b32", sa, sq[g]); k.i("s_mov_b32", sq[g], 0)
                        k.i("s_add_u32", sa, sa, sbase)
                        k.i("s_cmp_ge_u32", sa, A["rows"]); k.br("scc1", skip)
                        k.i("s_mul_i32", sy, A["ys"], sq[g]); k.i("s_add_u32", sa, sa, sy)      # y[token * ys + ligne]
                        k.i("s_lshl_b32", sy, sa, 2); k.i("v_mov_b32", tmp2, sy)
                        k.gstore(32, tmp2, SBG[g], A["y"])
                        k.place(skip)
                    k.i("s_mov_b32", "exec_lo", -1)
        else:
          for m in range(0 if k.knob("nop2") else (NTASK + SEG - 1) // SEG):
            for q in range(NTASK):
                if q // SEG != m: continue
                ci, t = q // NT, q % NT
                skip = k.label("c")
                k.i("s_cmp_eq_u32", sw, q - m * SEG)
                k.br("scc0", skip)
                with k.phase():
                    AS = k.v(SEG); BS = None if PR else k.v(SEG)
                    k.i("v_lshlrev_b32", tmp, 2, lane)
                    for j in range(SEG):
                        k.dload(32, AS[j], tmp, SB + ((ci * NT + t) * SEG + j) * 128)
                        if not PR: k.dload(32, BS[j], tmp, SC + (ci * SEG + j) * 128)
                    k.need(AS) if PR else k.need(AS, BS)
                    k.i("v_mov_b32", sb, 0)
                    for j in range(SEG):
                        if PR: k.i("v_add_f32", sb, sb, AS[j])
                        else:
                            k.i("v_mul_f32", t0, AS[j], BS[j])
                            k.i("v_add_f32", sb, sb, t0)
                k.wave_sum_down(sb, t0)
                k.i("v_cmp_eq_u32", "vcc_lo", 0, lane)
                k.i("s_and_b32", "exec_lo", "exec_lo", "vcc_lo")
                k.i("s_add_u32", st, sbase, ci)
                k.i("s_cmp_ge_u32", st, A["rows"])
                skip2 = k.label("r")
                k.br("scc1", skip2)
                if t:                                                    # y[t * ys + ligne]
                    k.i("s_mul_i32", sy, A["ys"], t); k.i("s_add_u32", st, st, sy)
                k.i("s_lshl_b32", sy, st, 2); k.i("v_mov_b32", tmp, sy)
                k.gstore(32, tmp, sb, A["y"])
                k.place(skip2)
                k.i("s_mov_b32", "exec_lo", -1)
                k.place(skip)
        k.barrier()
        k.i("s_add_u32", sbase, sbase, R)
    if LOOPR:
        rctr = k.s()
        k.i("s_mov_b32", rctr, NROUND)
        with k.loop(rctr): one_round()
    else:
        for rd in range(NROUND): one_round()
    k.place(out)
    k.place(end)
    k.end()


REG = {}
for K in (5120, 2304):
    for NT in (1, 2, 3, 4):
        REG[f"k_p8_{K}_t{NT}"] = dict(K=K, NT=NT, BS=8 if NT == 1 else 4, WPB=4, PIPE=1 if NT <= 2 else 0)
    for NT in (2, 3, 4):
        REG[f"k_p8_{K}_t{NT}_me"] = dict(K=K, NT=NT, BS=4, WPB=4, PIPE=1 if NT <= 2 else 0, me=True)
# Projections FP8 : pipeline de 3 lignes en vol + table de decodage en LDS (le decodage ALU coutait 6
# instructions par poids, une lecture de table en coute 1). Mesure : 246-427 Go/s selon la forme.
for K in (1152, 1280, 2304, 4096, 5120, 6144, 8192):
    GRP = 1024 if K == 4096 else 1
    REG[f"k_f8_{K}_n1t1r16" + ("g1024" if GRP > 1 else "")] = dict(
        fn="f8", K=K, NR=1, NT=1, GRP=GRP, RR=16, DEPTH=3, knobs=("tab16",))
# Projections FP8 a plusieurs tokens (verification speculative, 2 a 6 lignes).
for K in (1152, 1280, 2304, 4096, 5120, 6144, 8192):
    for NT in (2, 3, 4, 5, 6):
        GRP = 1024 if K == 4096 else 1
        REG[f"k_f8_{K}_n1t{NT}r16" + ("g1024" if GRP > 1 else "")] = dict(
            fn="f8", K=K, NR=1, NT=NT, GRP=GRP, RR=16, DEPTH=2, knobs=("tab16", "sched"))
def tsum(name, knobs=()):
    """micro-test : etapes de l arbre shfl_down (16 puis 8,4,2,1) ecrites dans y : 5 etages de 32 valeurs."""
    k = Kernel(name, [("x", "p"), ("y", "p")], threads=32, knobs=knobs, wgid=1, doc="test de l arbre")
    A = k.arg
    v = k.v(); t = k.v(); idx = k.v(); off = k.v()
    k.i("v_and_b32", idx, 31, k.tid)
    k.i("v_lshlrev_b32", v, 2, idx)
    k.gload(32, v, v, A["x"], 0)
    k.need(v)
    k.i("v_lshlrev_b32", off, 2, idx)
    sel = k.permsel()

    def dump(stage):
        k.i("v_add_nc_u32", t, stage * 128, off)
        k.gstore(32, t, v, A["y"])

    k.i("v_permlanex16_b32", t, v, sel[0], sel[1]); k.i("v_add_f32", v, v, t); dump(0)
    st = 1
    for m in (8, 4, 2, 1):
        k.i("v_mov_b32_dpp", t, v, mod=f"row_shl:{m} row_mask:0xf bank_mask:0xf")
        k.i("v_add_f32", v, v, t); dump(st); st += 1
    # 6e etage : semantique des comparaisons masquees (y[160..191]) - 1.0 si la voie est < 16, 0.0 sinon
    f1 = k.v(); f0 = k.v()
    k.i("v_mov_b32", f1, 1.0); k.i("v_mov_b32", f0, 0.0)
    kv1 = k.v(); k.i("v_mov_b32", kv1, 16)
    k.i("v_cmp_lt_u32", "vcc_lo", idx, kv1)
    k.i("v_cndmask_b32", t, f0, f1, "vcc_lo")
    k.i("v_add_nc_u32", t, t, 0) if False else None
    k.i("v_lshlrev_b32", f1, 2, idx); k.i("v_add_nc_u32", f1, f1, 640)
    k.gstore(32, f1, t, A["y"])
    k.end()

REG["k_f8_4096_n1t1r16"] = dict(fn="f8", K=4096, NR=1, NT=1, GRP=1, RR=16, DEPTH=3, knobs=("tab16",))
for _nt in (2, 3, 4, 5, 6):
    REG[f"k_f8_4096_n1t{_nt}r16"] = dict(fn="f8", K=4096, NR=1, NT=_nt, GRP=1, RR=16, DEPTH=2, knobs=("tab16", "sched"))
REG["k_f8_1152_n1t1r8"] = dict(fn="f8", K=1152, NR=1, NT=1, GRP=1, RR=8, DEPTH=3, knobs=("tab8",))
REG["k_tsum"] = dict(fn="tsum")
if os.environ.get("DS_PROBES"):                    # sondes de mesure : jamais dans le module embarqué
    for NCH in (1, 2, 4, 8, 16):
        for OP in ("fmac", "add", "mul", "iadd"):
            REG[f"k_fm_{OP}_c{NCH}"] = dict(fn="fm", NCH=NCH, OP=OP)
    for PAD in (80, 150):
        REG[f"k_fm_fmac_c8_p{PAD}"] = dict(fn="fm", NCH=8, OP="fmac", PAD=PAD)
    REG["k_fm_fmac_c8_p150_l50"] = dict(fn="fm", NCH=8, OP="fmac", PAD=150, knobs=("lds=50000",))
    for THR in (256, 512):
        for PAD in (0, 70, 150):
            for L in (0, 25, 50):
                REG[f"k_fm_w{THR}_p{PAD}_l{L}"] = dict(fn="fm", NCH=8, OP="fmac", PAD=PAD, THR=THR, knobs=((f"lds={L * 1000}",) if L else ()))
    REG["k_fm_fmac_c8_l50"] = dict(fn="fm", NCH=8, OP="fmac", knobs=("lds=50000",))
    for OP in ("fmac", "add", "mul", "iadd"):
        for NCH in (1, 2, 3, 4, 8):
            REG[f"k_fs_{OP}_c{NCH}"] = dict(fn="fm", NCH=NCH, OP=OP, STEPS=96 // NCH)     # 96 instr par tour, boucle negligeable
    for K in (5120, 2304):
        for NF in ((1, 2, 4, 5, 8) if K == 5120 else (1, 2, 3, 6, 9)):
            REG[f"k_rd_{K}_f{NF}"] = dict(fn="rd", K=K, NF=NF)

def rd(name, K, NF=8, WPB=4, RPW=8, knobs=()):
    """SONDE : lecteur contigu pur, mêmes arguments et même grille que k_p8 (banc xc). Une wave lit d'un trait les octets
    de ses RPW lignes (RPW * K / 2 octets contigus), 512 octets par instruction (b128 par voie), NF instructions en vol.
    Étalon du débit de lecture à froid dans les conditions du moteur (un lancement par matrice de 6,27 Mo)."""
    threads = WPB * 32
    k = Kernel(name, [("w", "p"), ("s", "p"), ("x", "p"), ("y", "p"), ("xs", "u"), ("ys", "u"), ("rows", "u"), ("tok0", "u"), ("tok1", "u")],
               threads=threads, knobs=knobs, wgid=1, doc=f"sonde de lecture contigue, k = {K}")
    A = k.arg
    end = k.label("end")
    srow = k.s(); st = k.s()
    k.wave_id(srow)
    k.i("s_mul_i32", st, k.wgx, WPB); k.i("s_add_u32", srow, st, srow); k.i("s_mul_i32", srow, srow, RPW)
    k.i("s_cmp_ge_u32", srow, A["rows"]); k.br("scc1", end)
    lane = k.v(); va = k.v(); acc = k.v()
    k.i("v_and_b32", lane, 31, k.tid)
    k.i("s_mul_i32", st, srow, K // 2)
    k.i("v_lshlrev_b32", va, 4, lane); k.i("v_add_nc_u32", va, st, va); k.i("v_add_nc_u32", va, 2048, va)
    k.i("v_mov_b32", acc, 0)
    nbytes = RPW * K // 2
    assert nbytes % (512 * NF) == 0, (nbytes, NF)
    L = [k.v(4, align=4) for _ in range(NF)]
    ctr = k.s()
    k.i("s_mov_b32", ctr, nbytes // (512 * NF))
    with k.loop(ctr):
        for u in range(NF): k.gload(128, L[u], va, A["w"], u * 512 - 2048)
        k.i("v_add_nc_u32", va, NF * 512, va)
        for u in range(NF): k.i("v_xor_b32", acc, acc, L[u][0])
    k.drain()
    k.place(end)
    k.end()

def fm(name, NCH=1, PAD=0, OP="fmac", THR=128, STEPS=4, knobs=()):
    """SONDE : debit d instructions vectorielles, registres seuls. n tours de 4 pas x NCH chaines independantes
    (pas entrelaces : chaine 0..NCH-1 au pas 0, puis au pas 1...). PAD : registres en plus (occupation)."""
    k = Kernel(name, [("w", "p"), ("n", "u")], threads=THR, knobs=knobs, wgid=1, doc=f"sonde VALU, {NCH} chaines")
    A = k.arg
    a = [k.v() for _ in range(NCH)]; b = k.v(); c = k.v()
    for r in a: k.i("v_cvt_f32_u32", r, k.tid)
    k.i("v_mov_b32", b, 1.0000001); k.i("v_mov_b32", c, 1e-9)
    if PAD:
        pad = k.v(PAD)
        k.i("v_mov_b32", pad[PAD - 1], 0)
    ctr = k.s()
    k.i("s_mov_b32", ctr, A["n"])
    with k.loop(ctr):
        for step in range(STEPS):
            for r in a:
                if OP == "fmac": k.i("v_fmac_f32", r, b, c)
                elif OP == "add": k.i("v_add_f32", r, r, c)
                elif OP == "mul": k.i("v_mul_f32", r, r, b)
                else: k.i("v_add_nc_u32", r, r, 1)
    k.end()

FN = {"fm": fm, "rd": rd, "p8": p8, "r32": r32, "f8": fp8k, "tsum": tsum}
def build(name, kw, knobs=()):
    kw = dict(kw); fn = FN[kw.pop("fn", "p8")]
    knobs = tuple(knobs) + tuple(kw.pop("knobs", ()))
    if "alu" in knobs: knobs = tuple(x for x in knobs if x not in ("tab16", "tab8"))
    fn(name, knobs=knobs, **kw)

def main():
    # DS_PARAMS="k_p8_5120_t1:BS=4,PIPE=1;..." : paramètres d'un noyau ; DS_VARS="k_p8_5120_t1:x1:BS=16,noarith" : variante en plus
    for v in [x for x in os.environ.get("DS_PARAMS", "").split(";") if x]:
        base, ps = v.split(":")
        for x in ps.split(","): REG[base][x.split("=")[0]] = int(x.split("=")[1])
    for name, kw in REG.items(): build(name, kw)
    for v in [x for x in os.environ.get("DS_VARS", "").split(";") if x]:
        base, tag, knobs = v.split(":")
        kw = dict(REG[base]); kn = []
        for x in knobs.split(","):
            if "=" in x: kw[x.split("=")[0]] = int(x.split("=")[1])
            elif x: kn.append(x)
        build(f"{base}_{tag}", kw, tuple(kn))
    import ops_asm, wmma_asm, head_asm, wmma_v2; ops_asm.build_all(); wmma_asm.build_all(); head_asm.emit_all(); wmma_v2.emit_all()
    asm.emit(sys.argv[1], sys.argv[2])
    if os.environ.get("DS_LIST"):
        for k in asm.ALL: print(f"{k.name:20s} threads {k.threads:4d} LDS {k.lds_size:6d} VGPR {k.nv:3d} SGPR {k.ns:3d}")

if __name__ == "__main__": main()
