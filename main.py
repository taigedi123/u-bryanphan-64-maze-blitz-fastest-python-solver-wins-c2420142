#!/usr/bin/env python3
"""Whole-grid bitset bidirectional BFS, with a cell-mode hybrid for
long thin corridors.

Layout: the R rows joined by '\n' form one string of length L=R*C+R-1;
bit L-1-k is string char k. The '\n' separators translate to '0' wall
bits, so a shift by 1 can never wrap across a row edge and a shift by
W=C+1 moves one row: no row masks, no mask building. Parse is one join +
one translate + one int() per maze; S/E come from two finds on the blob.

Search: bidirectional BFS over the whole grid as one Python int; one
level is a handful of bigint ops in C. The side with the smaller
frontier (by bit_length) expands. When both frontiers stay tiny (<=5
bits) at two probes 32 levels apart and the grid is big enough for
bigint levels to cost more than cell levels (L>=2500), the search
switches to a cell-mode BFS over bytearrays (walls pre-marked visited,
built from open_mask via bin() -- no per-bit iteration). Cell mode costs
~1 us per 1-bit level versus ~2.4 us (and up to ~3.5 us on 120x120) for
a bigint level, so serpentine/spiral/braided corridors run several
times faster. If a frontier ever grows past 24 cells in cell mode (the
corridor opened into a room), the cell-phase visits are folded back into
the bigint visited sets and bigint mode resumes. Exact BFS throughout:
no approximations, no diagonal moves, no wrapping."""

import os
import sys

# '.' 'S' 'E' -> '1', everything else ('#', '\n', digits, space) -> '0'
_TBL = bytes(49 if i in (46, 83, 69) else 48 for i in range(256))
# '0' -> 0, '1' -> 1 (for bin() strings)
_TO01B = bytes(0 if i == 48 else (1 if i == 49 else i) for i in range(256))


def _pack(lst, W, L):
    """int with bits set at (i - W) for padded indices i in lst."""
    raw = bytearray((L + 7) // 8)
    for i in lst:
        v = i - W
        raw[v >> 3] |= 1 << (v & 7)
    return int.from_bytes(raw, 'little')


def _bits_list(x, W):
    """Padded indices of the set bits of int x."""
    out = []
    ap = out.append
    while x:
        b = x & -x
        ap(b.bit_length() - 1 + W)
        x ^= b
    return out


def solve_maze(open_mask, sbit, ebit, W, L):
    vf = sbit
    vb = ebit
    ff = sbit
    fb = ebit
    df = 0
    db = 0
    all1 = (1 << L) - 1
    blocked = all1 ^ open_mask
    probe_at = 32 if L >= 2500 else -1
    tiny_seen = False
    cell = False
    frf = frb = None
    visf = visb = None
    seen_f = seen_b = None
    while True:
        if cell:
            while frf and frb:
                if len(frf) <= len(frb):
                    df += 1
                    nf = []
                    ap = nf.append
                    for u in frf:
                        v = u - 1
                        if not visf[v]:
                            if visb[v]:
                                return df + db
                            visf[v] = 1
                            ap(v)
                        v = u + 1
                        if not visf[v]:
                            if visb[v]:
                                return df + db
                            visf[v] = 1
                            ap(v)
                        v = u - W
                        if not visf[v]:
                            if visb[v]:
                                return df + db
                            visf[v] = 1
                            ap(v)
                        v = u + W
                        if not visf[v]:
                            if visb[v]:
                                return df + db
                            visf[v] = 1
                            ap(v)
                    seen_f.extend(nf)
                    if len(nf) > 24:
                        ff = _pack(nf, W, L)
                        fb = _pack(frb, W, L)
                        vf |= _pack(seen_f, W, L)
                        vb |= _pack(seen_b, W, L)
                        cell = False
                        tiny_seen = False
                        probe_at = df + db + 32
                        break
                    frf = nf
                else:
                    db += 1
                    nb = []
                    ap = nb.append
                    for u in frb:
                        v = u - 1
                        if not visb[v]:
                            if visf[v]:
                                return df + db
                            visb[v] = 1
                            ap(v)
                        v = u + 1
                        if not visb[v]:
                            if visf[v]:
                                return df + db
                            visb[v] = 1
                            ap(v)
                        v = u - W
                        if not visb[v]:
                            if visf[v]:
                                return df + db
                            visb[v] = 1
                            ap(v)
                        v = u + W
                        if not visb[v]:
                            if visf[v]:
                                return df + db
                            visb[v] = 1
                            ap(v)
                    seen_b.extend(nb)
                    if len(nb) > 24:
                        ff = _pack(frf, W, L)
                        fb = _pack(nb, W, L)
                        vf |= _pack(seen_f, W, L)
                        vb |= _pack(seen_b, W, L)
                        cell = False
                        tiny_seen = False
                        probe_at = df + db + 32
                        break
                    frb = nb
            if cell:
                return -1
        else:
            while ff and fb:
                n = probe_at - (df + db) if probe_at >= 0 else 1 << 30
                for _ in range(n):
                    if ff.bit_length() <= fb.bit_length():
                        df += 1
                        nf = (((ff << 1) | (ff >> 1) |
                               (ff << W) | (ff >> W)) & open_mask & ~vf)
                        if nf & vb:
                            return df + db
                        vf |= nf
                        ff = nf
                        if not nf:
                            return -1
                    else:
                        db += 1
                        nb = (((fb << 1) | (fb >> 1) |
                               (fb << W) | (fb >> W)) & open_mask & ~vb)
                        if nb & vf:
                            return df + db
                        vb |= nb
                        fb = nb
                        if not nb:
                            return -1
                if probe_at < 0:
                    return -1
                if ff.bit_count() <= 5 and fb.bit_count() <= 5:
                    if tiny_seen:
                        # switch to cell mode
                        visf = bytearray(b'\x01' * (L + 2 * W))
                        visf[W:W + L] = (bin(blocked | vf)[2:]
                                         .zfill(L)[::-1].encode()
                                         .translate(_TO01B))
                        visb = bytearray(b'\x01' * (L + 2 * W))
                        visb[W:W + L] = (bin(blocked | vb)[2:]
                                         .zfill(L)[::-1].encode()
                                         .translate(_TO01B))
                        frf = _bits_list(ff, W)
                        frb = _bits_list(fb, W)
                        seen_f = []
                        seen_b = []
                        cell = True
                        break
                    tiny_seen = True
                    probe_at = df + db + 32
                else:
                    tiny_seen = False
                    probe_at = df + db + 128
            if not cell:
                return -1


def solve_all(data):
    lines = data.split(b'\n')
    t = int(lines[0])
    i = 1
    out = []
    for _ in range(t):
        rc = lines[i].split()
        r = int(rc[0])
        c = int(rc[1])
        i += 1
        rows = lines[i:i + r]
        i += r
        W = c + 1
        L = r * c + r - 1
        blob = b'\n'.join(rows)
        open_mask = int(blob.translate(_TBL), 2)
        ks = blob.find(b'S')
        ke = blob.find(b'E')
        sbit = 1 << (L - 1 - ks)
        ebit = 1 << (L - 1 - ke)
        out.append(str(solve_maze(open_mask, sbit, ebit, W, L)))
    return ('\n'.join(out) + '\n').encode('ascii')


def main(argv):
    in_dir = argv[1] if len(argv) > 1 else '/input'
    out_dir = argv[2] if len(argv) > 2 else '/output'
    names = sorted(os.listdir(in_dir))
    name = next((x for x in names if x.endswith('.in')), names[0])
    case_id = name[:-3] if name.endswith('.in') else name
    with open(os.path.join(in_dir, name), 'rb') as f:
        data = f.read()
    result = solve_all(data)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, case_id + '.out'), 'wb') as f:
        f.write(result)


if __name__ == '__main__':
    main(sys.argv)
