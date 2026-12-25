"""Stuffed panels: two equal pieces worked flat in turned rows, sewn together round the edge and stuffed.

Opt-in: a part whose `rounds` start with "panel N" instead of "mr N" / "ch N":

    {"id": "body", "rounds": ["panel 12", "B+1 x4", "even 6", "L-1 R-1 x5"], "colour": "main"}

    "panel 12"        row 1: 12 sc on a chain of 13
    "even 6"          6 plain rows
    "L+1"             one row with one stitch more at the left edge (seen from the front of the toy); R: at the right
                      edge, B: at both edges, E: spread along the row; "-" takes stitches away
    "L+1 R-1 x3"      three such rows (a slanted neck: as wide as before, shifted to the left)
    "B-1 x4 every 2"  such a row, then a plain one, repeated
    1-2 st at an edge are increases / decreases in the edge stitches; 3 or more are chained on / left unworked (a head
    that starts over the back, the top of a leg).
    "even 1 pop 6 from 2"  one even row (worked back, 2, 4, 6 ...) with a popcorn every 6 stitches, starting 2 later:
                      a lamb's fleece
    `end: open`       the last row is not sewn together (the top of a leg that is sewn on open)

The outline comes from the rows, a stitch wide and a round high each. The two layers bulge between their seams as a
stuffed cushion does: the height of a membrane held along the outline, and the section narrows by what the bulge
takes, so no stitch is stretched. A PanelDef is a PieceDef whose round i runs over row i of the front (az -90..90) and
row i of the back; its flat sides look to az 0 and 180, the seams lie at az +-90. `seam_front: true` turns
it a quarter: the right edge at az 0, the flat sides at az +-90 (an animal seen from the side whose head looks to the
front: its two halves mirror each other, so what is sewn on it can be mirrored too). `gusset: 8` is a strip 8 stitches
wide sewn between the halves all round: the piece is that much thicker.
"""
from __future__ import annotations
import re

import numpy as np
from scipy.interpolate import PchipInterpolator, RegularGridInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

PUFF = {"firm": 0.64, "medium": 0.54, "light": 0.42, "none": 0.12}  # (2 / pi: a strip sewn into a round tube)
CHAIN_FROM = 3                 # so many stitches at an edge are chained on / left, not increased / decreased
SOFT_ROWS = 0.8                # how far (rows) stuffing smooths the outline
CORNER_ROWS = 2.5              # the corners of the first and the last row are round over so many rows,
CORNER_SHARE = 0.3             # and take at most this share of the width at each side
SEAM = 0.45                    # half the thickness of a seam, in fabric thicknesses
_EDGE = re.compile(r"([lrbe])([+-]\d+)")


def is_panel(steps):
    return bool(steps) and str(steps[0]).strip().lower().startswith("panel")


def _edge_ops(k):
    """Operations that change an edge by k stitches, in the order they are worked. -> (ops, stitches used below)"""
    if k == 0:
        return [], 0
    if k >= CHAIN_FROM:
        return ["add"] * k, 0
    if k > 0:
        return ["inc" if k == 1 else "inc3"], 1
    if -k >= CHAIN_FROM:
        return ["leave"] * -k, -k
    return ["dec"] * -k, -2 * k


def row_ops(prev, left, right, spread, first_right):
    """The operations of one row over `prev` stitches, in working order."""
    a, b = (right, left) if first_right else (left, right)
    oa, ua = _edge_ops(a)
    ob, ub = _edge_ops(b)
    mid = prev - ua - ub
    if mid < 0 or (spread < 0 and mid < -2 * spread) or (spread > 0 and mid < spread):
        raise ValueError(f"a row of {prev} st is too short for these changes")
    if spread:
        k = abs(spread)
        n = mid if spread > 0 else mid - k
        ops = ["sc"] * n
        for i in range(k):
            ops[int((i + 0.5) * n / k)] = "inc" if spread > 0 else "dec"
    else:
        ops = ["sc"] * mid
    return oa + ops + ob


def with_popcorns(ops, every, start):
    """A row with a popcorn every so many stitches, two stitches or more from its edges, on plain stitches only."""
    n = sum({"inc": 2, "inc3": 3, "leave": 0}.get(o, 1) for o in ops)
    out, i = [], 0
    for o in ops:
        hit = o == "sc" and 2 <= i < n - 2 and (i - start) % every == every - 1
        out.append("pop" if hit else o)
        i += {"inc": 2, "inc3": 3, "leave": 0}.get(o, 1)
    return out


def expand_rows(steps):
    """-> list of {"n", "left", "right", "ops"}: the rows of one panel."""
    rows = []

    def add(left=0, right=0, spread=0):
        prev = rows[-1]["n"]
        n = prev + left + right + spread
        if n < 1:
            raise ValueError(f"row {len(rows) + 1} has no stitches left")
        # (row 1 is worked from the right to the left, row 2 back)
        ops = row_ops(prev, left, right, spread, first_right=len(rows) % 2 == 0)
        rows.append({"n": n, "left": left + spread / 2, "right": right + spread / 2, "ops": ops})

    for i, step in enumerate(steps):
        s = str(step).strip().lower()
        m = re.fullmatch(r"(.+?)\s+pop\s+(\d+)(?:\s+from\s+(\d+))?", s)
        pop = None
        if m:
            s, pop = m.group(1), (int(m.group(2)), int(m.group(3) or 0))
            if pop[0] < 2:
                raise ValueError("popcorns need at least one sc between them (every >= 2)")
        first = len(rows)
        m = re.fullmatch(r"panel\s+(\d+)", s)
        if m:
            if i:
                raise ValueError("'panel' only as the first step")
            if int(m.group(1)) < 1:
                raise ValueError("a panel needs at least 1 stitch")
            rows.append({"n": int(m.group(1)), "left": 0, "right": 0, "ops": ["sc"] * int(m.group(1))})
            continue
        m = re.fullmatch(r"even\s+(\d+)", s)
        if m:
            for _ in range(int(m.group(1))):
                add()
            _pop_row(rows, first, pop, step)
            continue
        m = re.fullmatch(r"((?:[lrbe][+-]\d+\s*)+)(?:x\s*(\d+))?(?:\s*every\s+(\d+))?", s)
        if not m:
            raise ValueError(f"cannot read panel row {step!r}")
        ch = {"left": 0, "right": 0, "spread": 0}
        for e, k in _EDGE.findall(m.group(1)):
            for key in {"l": ("left",), "r": ("right",), "b": ("left", "right"), "e": ("spread",)}[e]:
                ch[key] += int(k)
        times = int(m.group(2) or 1)
        for t in range(times):
            add(**ch)
            if t < times - 1:
                for _ in range(int(m.group(3) or 1) - 1):
                    add()
        _pop_row(rows, first, pop, step)
    return rows


def _pop_row(rows, first, pop, step):
    if pop is None:
        return
    if len(rows) != first + 1 or len(rows) % 2:
        raise ValueError(f"{step!r}: popcorns are worked in one even row at a time")
    rows[-1]["ops"] = with_popcorns(rows[-1]["ops"], *pop)


def expand(steps):
    """Rounds of the sewn piece: round i = row i of the front and row i of the back."""
    from .rounds import Round, RoundError
    try:
        rows = expand_rows(steps)
    except ValueError as err:
        raise RoundError(str(err)) from None
    return [Round(n=2 * r["n"], ops=r["ops"] + (r["ops"][::-1] if "pop" in r["ops"] else r["ops"]),
                  start="panel" if i == 0 else None, chain=r["n"] + 1 if i == 0 else 0,
                  loop="popcorn" if "pop" in r["ops"] else "both")
            for i, r in enumerate(rows)]


# ---- shape ----------------------------------------------------------------------------------------------------------

def _membrane(y0, y1, z, s, free_end):
    """Height of a membrane under even pressure over the outline y0(z)..y1(z), held along it (free at the end when
    `free_end`): nodes (i, j) at height z[i], share s[j] of the row. -> u[i, j]"""
    nz, ns = len(z), len(s)
    Y = y0[:, None] + (y1 - y0)[:, None] * s[None]
    Z = np.repeat(z[:, None], ns, axis=1)
    ii = np.arange(nz * ns).reshape(nz, ns)
    a, b, c, d = ii[:-1, :-1].ravel(), ii[1:, :-1].ravel(), ii[1:, 1:].ravel(), ii[:-1, 1:].ravel()
    # (both diagonals, half each: neither side of the outline is favoured)
    tri = np.concatenate([np.stack(q, 1) for q in ((a, b, c), (a, c, d), (a, b, d), (b, c, d))])
    P = np.stack([Y.ravel(), Z.ravel()], 1)
    p = P[tri]
    e = np.stack([p[:, 2] - p[:, 1], p[:, 0] - p[:, 2], p[:, 1] - p[:, 0]], 1)
    area = 0.5 * np.abs(e[:, 0, 0] * e[:, 1, 1] - e[:, 0, 1] * e[:, 1, 0])
    area = np.maximum(area, 1e-9)
    K = np.einsum("tia,tja->tij", e, e) / (4 * area)[:, None, None] * 0.5
    I = np.repeat(tri, 3, axis=1).ravel()
    J = np.tile(tri, (1, 3)).ravel()
    A = coo_matrix((K.ravel(), (I, J)), shape=(nz * ns,) * 2).tocsr()
    f = np.bincount(tri.ravel(), np.repeat(area / 6, 3), minlength=nz * ns)
    held = np.zeros((nz, ns), bool)
    held[:, 0] = held[:, -1] = held[0] = True
    if not free_end:
        held[-1] = True
    ok = np.flatnonzero(~held.ravel())
    u = np.zeros(nz * ns)
    u[ok] = spsolve(A[ok][:, ok].tocsc(), f[ok])
    return np.maximum(u.reshape(nz, ns), 0.0)


class PanelShape:
    """The stuffed cushion of two panels: centre line, half width and bulge along the rows."""

    def __init__(self, rows, w, h, stuffing, closed, thick, seam_front=False, gusset=0):
        self.seam_front = seam_front
        N = len(rows)
        self.N, self.closed = N, closed
        L, R = [0.0], [rows[0]["n"] * w]
        for i, r in enumerate(rows):
            if i:
                L.append(L[-1] - r["left"] * w); R.append(R[-1] + r["right"] * w)
        L, R = np.array([L[0]] + L), np.array([R[0]] + R)            # (boundary 0: the foundation chain)
        mid0 = float(np.average((L + R) / 2, weights=R - L))         # the piece's axis: the middle of its area
        L, R = L - mid0, R - mid0
        self.size = (float(R.max() - L.min()), float(N * h))
        # (stuffing rounds the small steps of the rows off; a corner between long rows stays)
        L, R = (gaussian_filter1d(q, SOFT_ROWS, mode="nearest") if N > 4 else q for q in (L, R))
        tb = np.arange(N + 1, dtype=float)
        fl, fr = PchipInterpolator(tb, L), PchipInterpolator(tb, R)
        near = np.array([0.04, 0.12, 0.25, 0.42, 0.62, 0.8])
        inner = np.arange(1.0, N, 0.5) if N > 2 else np.array([N / 2])
        t = np.unique(np.concatenate([[0.0], near[near < N / 2], inner[(inner > 0.8) & (inner < N - 0.8)],
                                      N - near[near < N / 2], [float(N)]]))
        th = np.linspace(-np.pi / 2, np.pi / 2, 33)
        s = 0.5 + 0.5 * np.sin(th)
        y0, y1 = fl(t), fr(t)
        # (the corners of a wide first or last row are not filled to the point: they come out round)
        for end, there in ((0.0, True), (float(N), closed)):
            if there:
                turn = min(CORNER_ROWS, N / 4)
                far = np.clip(1 - np.abs(t - end) / turn, 0, 1)
                cut = (1 - np.sqrt(1 - far ** 2)) * np.minimum(turn * h, CORNER_SHARE * (y1 - y0))
                y0, y1 = y0 + cut, y1 - cut
        u = _membrane(y0, y1, t * h, s, free_end=not closed)
        k = PUFF.get(str(stuffing).partition(":")[0], 0.5) if isinstance(stuffing, str) else \
            float(np.clip(12.0 * float(stuffing), 0.1, 0.64))
        seam = SEAM * thick
        depth = np.sqrt((k * np.sqrt(2 * u)) ** 2 + seam ** 2 * np.cos(th)[None] ** 2)
        if gusset:                                                    # (the strip's flat width, its folds rounded)
            depth = depth + 0.5 * gusset * w * (1 - (1 - np.clip(np.cos(th) / 0.4, 0, 1)) ** 2)[None] * (t > 0)[:, None]
        # each row keeps its stitches: the section narrows until its girth is that of the flat row
        half = (y1 - y0) / 2
        q = np.ones(len(t))
        sin = np.sin(th)
        flat = 2 * half + gusset * w
        for i in range(len(t)):
            lo, hi = 0.45, 1.0
            for _ in range(24):
                m = (lo + hi) / 2
                g = np.hypot(np.diff(sin) * half[i] * m, np.diff(depth[i])).sum()
                lo, hi = (m, hi) if g < flat[i] else (lo, m)
            q[i] = (lo + hi) / 2
        even = np.arange(0.0, N + 0.01, 0.5)                          # (neighbouring rows narrow alike)
        q = np.interp(t, even, gaussian_filter1d(np.interp(even, t, q), 2.0, mode="nearest"))
        # ... and its columns: the rows draw together where the bulge rises
        top = depth.max(axis=1) - 0.5 * gusset * w * (t > 0)
        self.around = int(round(2 * (np.hypot(np.diff(L), h).sum() + np.hypot(np.diff(R), h).sum()
                                     + (R[0] - L[0]) + (R[-1] - L[-1])) / (2 * h)))       # rows of a strip all round
        dt = np.diff(t) * h
        dz = np.sqrt(np.maximum(dt ** 2 - np.diff(top) ** 2, (0.45 * dt) ** 2))
        z = np.concatenate([[0.0], np.cumsum(dz)])
        if closed:                                                    # the last row is sewn to that of the other panel
            t = np.append(t, N + 1.0); z = np.append(z, z[-1] + 0.35 * h)
            depth = np.vstack([depth, 0.02 * depth[-1:]])
            q = np.append(q, q[-1]); half = np.append(half, half[-1] * 0.97)
            y0, y1 = np.append(y0, y0[-1]), np.append(y1, y1[-1])
        self.t = t
        self.half = PchipInterpolator(t, half * q)
        self.mid = PchipInterpolator(t, (y0 + y1) / 2)
        self.z = PchipInterpolator(t, z)
        self.top = PchipInterpolator(t, depth.max(axis=1))
        self.depth = RegularGridInterpolator((t, th), depth, method="linear")
        self.M = float(t[-1])

    def points(self, t, th):
        t = np.clip(np.asarray(t, float), 0.0, self.M)
        th = np.asarray(th, float) + (np.pi / 2 if self.seam_front else 0.0)
        c, s = np.cos(th), np.sin(th)
        a = np.arcsin(np.clip(s, -1.0, 1.0))
        d = self.depth(np.stack([t.ravel(), a.ravel()], 1)).reshape(t.shape)
        x, y = np.sign(c) * d, self.mid(t) + self.half(t) * s
        return (y, -x, self.z(t)) if self.seam_front else (x, y, self.z(t))


# ---- words ----------------------------------------------------------------------------------------------------------
WORDS = {"en": {"sc": "{k} sc", "inc": "inc", "inc3": "3 sc in one st", "dec": "dec"},
         "ru": {"sc": "{k} сбн", "inc": "пр", "inc3": "3 сбн в одну п.", "dec": "уб"}}


def row_text(ops, lang):
    """One row in words."""
    ru = lang == "ru"
    n = sum({"inc": 2, "inc3": 3, "leave": 0}.get(o, 1) for o in ops)
    runs = []
    for o in ops:
        if runs and runs[-1][0] == o:
            runs[-1][1] += 1
        else:
            runs.append([o, 1])
    out = []
    pops = []
    for i, (o, k) in enumerate(runs):               # "5 sc, popcorn, 5 sc, popcorn" -> (5 sc, popcorn) x2
        if o == "pop" and runs[i - 1][0] == "sc":
            before = runs[i - 1][1]
            if pops and pops[-1][0] == before and pops[-1][2] == i - 2:
                pops[-1][1:] = [pops[-1][1] + 1, i]
            else:
                pops.append([before, 1, i])
    ends = {i: (b, times) for b, times, i in pops}
    inside = {j for b, times, i in pops for j in range(i - 2 * times + 1, i)}
    for i, (o, k) in enumerate(runs):
        if i in inside:
            continue
        if o == "pop" and i not in ends:
            out.append("попкорн" if ru else "popcorn")
        elif o == "pop":
            b, times = ends[i]
            word = f"{WORDS[lang]['sc'].format(k=b)}, {'попкорн' if ru else 'popcorn'}"
            out.append(f"({word}) ×{times}" if times > 1 else word)
        elif o == "add" and i == 0:
            out.append(f"наберите {k + 1} цеп. п., {k} сбн по цепочке, начиная со 2-й п. от крючка" if ru else
                       f"ch {k + 1}, {k} sc along the chain from the 2nd ch from hook")
        elif o == "add":
            out.append(f"{k} сбн без цепочки (каждый в основание предыдущего)" if ru else f"{k} foundation sc")
        elif o == "leave":
            out.append((f"{k} сс (в счёт не входят)" if ru else f"sl st across {k} st (not counted)") if i == 0 else
                       (f"последние {k} п. не вяжите" if ru else f"leave the last {k} st unworked"))
        elif o == "sc":
            out.append(WORDS[lang]["sc"].format(k=k))
        else:
            out.append(WORDS[lang][o] + (f" ×{k}" if k > 1 else ""))
    return f"{', '.join(out)} ({n})"


_ITEM = [(re.compile(r"ch \d+, (\d+) sc along the chain from the 2nd ch from hook"), "add"),
         (re.compile(r"(\d+) foundation sc"), "add"),
         (re.compile(r"sl st across (\d+) st \(not counted\)"), "leave"),
         (re.compile(r"leave the last (\d+) st unworked"), "leave"),
         (re.compile(r"3 sc in one st(?: [×x](\d+))?"), "inc3"),
         (re.compile(r"popcorn"), "pop"),
         (re.compile(r"(\d+) sc"), "sc"),
         (re.compile(r"inc(?: [×x](\d+))?"), "inc"),
         (re.compile(r"dec(?: [×x](\d+))?"), "dec")]


def parse_row(text):
    """The operations of a row written by row_text (English), or None."""
    s = re.sub(r"\s*\(\d+\)\s*$", "", text.strip())
    ops = []
    while s:
        m = re.match(r"\((\d+) sc, popcorn\) [×x](\d+)", s)
        if m:
            ops += (["sc"] * int(m.group(1)) + ["pop"]) * int(m.group(2))
            s = s[m.end():].lstrip(" ,")
            continue
        for rx, op in _ITEM:
            m = rx.match(s)
            if m:
                ops += [op] * int((m.group(1) if rx.groups else None) or 1)
                s = s[m.end():].lstrip(" ,")
                break
        else:
            return None
    return ops


def check_rows(rounds):
    """Every written row read again: it works all the stitches of the row before it and makes the stated number."""
    from .rounds import op_cp
    errs = []
    for a, b in zip(rounds, rounds[1:]):
        ops = parse_row(b["text_en"]) or []
        used, made = (sum(op_cp(o)[k] for o in ops) for k in (0, 1))
        stated = int(re.search(r"\((\d+)\)$", b["text_en"]).group(1))
        if (used, made) != (a["n"] // 2, b["n"] // 2) or stated != made:
            errs.append(f"R{b['round']}: text makes {made} from {used}, expected {b['n'] // 2} from {a['n'] // 2}")
    return errs


def steps_of(rows_ops):
    """Rows of operations -> panel steps (equal neighbours joined)."""
    steps = [f"panel {len(rows_ops[0])}"]
    prev = len(rows_ops[0])
    run = None

    def put():
        if run:
            steps.append(f"even {run[1]}" if run[0] == "" else run[0] + (f" x{run[1]}" if run[1] > 1 else ""))
    d = {"inc": 1, "inc3": 2, "dec": -1, "add": 1, "leave": -1}
    for i, ops in enumerate(rows_ops[1:], 1):
        pop, at = "", 0
        if "pop" in ops:
            where = []
            for o in ops:
                if o == "pop":
                    where.append(at)
                at += {"inc": 2, "inc3": 3, "leave": 0}.get(o, 1)
            every = where[1] - where[0] if len(where) > 1 else at
            pop = f" pop {every} from {(where[0] + 1) % every}"
            ops = ["sc" if o == "pop" else o for o in ops]
        lead = [o for o in ops[:next((j for j, o in enumerate(ops) if o == "sc"), len(ops))]]
        tail = [o for o in ops[len(ops) - next((j for j, o in enumerate(ops[::-1]) if o == "sc"), 0):]]
        a, b = sum(d[o] for o in lead), sum(d[o] for o in tail)
        e = sum(d.get(o, 0) for o in ops) - a - b
        if "sc" not in ops and len(ops) > 1:                       # (no plain stitch between the two edges)
            half = len(ops) // 2
            a, b, e = sum(d[o] for o in ops[:half]), sum(d[o] for o in ops[half:]), 0
        first_right = i % 2 == 0
        left, right = (b, a) if first_right else (a, b)
        key = " ".join(f"{n}{v:+d}" for n, v in (("L", left), ("R", right), ("E", e)) if v)
        prev += a + b + e
        if pop:
            put()
            run = None
            steps.append((key or "even 1") + pop)
        elif run and run[0] == key:
            run[1] += 1
        else:
            put(); run = [key, 1]
    put()
    return steps


def half_colours(chart):
    """The colour of every row of the front and of the back half, as runs [colour, first row, last row]. A row of one
    half has one colour: the one most of its stitches have."""
    out = {"front": [], "back": []}
    for i, row in enumerate(chart, 1):
        n = len(row) // 2
        a = n - n // 2                              # (stitches are counted from the front's middle)
        for side, cs in (("front", list(row[:a]) + list(row[a + n:])), ("back", list(row[a:a + n]))):
            c = max(sorted(set(cs)), key=cs.count) if cs else row[0]
            runs = out[side]
            if runs and runs[-1][0] == c:
                runs[-1][2] = i
            else:
                runs.append([c, i, i])
    return out


def part_of(piece, log):
    """A panel read back from its section of the pattern (reverse.py): the spec part without its finishing, or None."""
    pre = " ".join(piece.get("pre", []))
    rows, colour, zones = [], None, []
    changes = [(ln, m.group(1).strip().replace(" ", "_")) for ln, s in piece.get("events", [])
               if (m := re.match(r"Change to ([a-z][\w ]*?) \(", s))]
    for a, b, rest, line in piece["rounds"]:
        while changes and changes[0][0] < line:
            zones.append([a, changes.pop(0)[1]])
        m = re.match(r"(?:with (.+?): )?ch \d+; starting in the 2nd ch from hook: (\d+) sc", rest)
        if m and not rows:
            colour = (m.group(1) or "").strip().replace(" ", "_") or None
            rows.append(["sc"] * int(m.group(2)))
            continue
        ops = parse_row(re.sub(r"\s+-\s+\d+ rows\s*$", "", rest))
        if ops is None or not rows:
            log.append(f"{piece['name']} row {a}: {rest} - not read")
            return None
        rows += [ops] * (b - a + 1)
    N = len(rows)
    part = {"id": piece["id"], "rounds": steps_of(rows)}
    cols = [{"rounds": [a, zones[i + 1][0] - 1 if i + 1 < len(zones) else N], "colour": c}
            for i, (a, c) in enumerate(zones)]
    halves = {}
    for side in ("Front", "Back"):
        m = re.search(side + r" half: ((?:rows \d+-\d+ in [a-z][\w ]*(?:, )?)+)\.", pre)
        if m:
            halves[side] = [(int(a), int(b), c.strip().replace(" ", "_"))
                            for a, b, c in re.findall(r"rows (\d+)-(\d+) in ([a-z][\w ]*)", m.group(1))]
    if halves:
        colour = halves["Back"][0][2]
        cols = [{"rounds": [a, b], "colour": c, "az": [90, 270]} for a, b, c in halves["Back"][1:]] + \
               [{"rounds": [a, b], "colour": c, "az": [-90, 90]} for a, b, c in halves["Front"]]
    part["colour"] = colour or "main"
    if cols:
        part["colours"] = cols
    notes = " ".join(piece.get("notes", []))
    m = re.search(r"Gusset: .*?(\d+) sc in every row", notes)
    if m:
        part["gusset"] = int(m.group(1))
    if "seams run down the middle of its front and its back" in pre:
        part["seam_front"] = True
    part["end"] = "open" if "leave the last row open" in notes else "closed"
    m = re.search(r"stuff the piece \((firmly|moderately|lightly)\)", notes)
    if m:
        part["stuff"] = {"firmly": "firm", "moderately": "medium", "lightly": "light"}[m.group(1)]
    elif "This piece is not stuffed" in notes:
        part["stuff"] = "none"
    return part
