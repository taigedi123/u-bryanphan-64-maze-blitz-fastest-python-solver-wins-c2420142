#!/usr/bin/env python3
"""Whole-grid bitset bidirectional BFS (candidate entry).

The entire maze is ONE Python int: bit r*C+c = cell (r, c), 1 = open.
One BFS level is a handful of bigint ops executed in C over the whole
grid at once: left/right neighbours are shifts by 1 (masked so bits
cannot wrap across a row edge), up/down are shifts by C. Visited and
frontier are ints too. Bidirectional: always expand the side with the
smaller frontier (int.bit_count()); first meeting is exact by the same
level argument as a cell BFS. Cost per level scales with grid size in
machine words, not with frontier size, so open grids are nearly free
and long thin corridors cost O(answer) cheap bigint steps.
"""

import os
import sys

# '.' 'S' 'E' -> '1', everything else ('#') -> '0'
_TBL = bytes(49 if i in (46, 83, 69) else 48 for i in range(256))

_masks = {}  # (R, C) -> (mask_right, mask_left)


def _get_masks(R, C):
    key = (R, C)
    m = _masks.get(key)
    if m is None:
        # bits with c > 0 (a <<1 move may land here) and c < C-1 (>>1 may land)
        row_right = ((1 << C) - 2) if C > 1 else 0
        row_left = ((1 << (C - 1)) - 1) if C > 1 else 0
        mr = ml = 0
        for r in range(R):
            mr |= row_right << (r * C)
            ml |= row_left << (r * C)
        m = (mr, ml)
        _masks[key] = m
    return m


def solve_maze(open_mask, sbit, ebit, C, mr, ml):
    vf = sbit
    vb = ebit
    ff = sbit
    fb = ebit
    df = 0
    db = 0
    while ff and fb:
        if ff.bit_length() <= fb.bit_length():
            df += 1
            nf = (((ff << 1) & mr) | ((ff >> 1) & ml) |
                  (ff << C) | (ff >> C)) & open_mask & ~vf
            if nf & vb:
                return df + db
            vf |= nf
            ff = nf
        else:
            db += 1
            nb = (((fb << 1) & mr) | ((fb >> 1) & ml) |
                  (fb << C) | (fb >> C)) & open_mask & ~vb
            if nb & vf:
                return df + db
            vb |= nb
            fb = nb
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
        open_mask = 0
        sr = sc = er = ec = -1
        for ri, row in enumerate(rows):
            open_mask |= int(row.translate(_TBL)[::-1], 2) << (ri * c)
            j = row.find(b'S')
            if j >= 0:
                sr, sc = ri, j
            j = row.find(b'E')
            if j >= 0:
                er, ec = ri, j
        mr, ml = _get_masks(r, c)
        sbit = 1 << (sr * c + sc)
        ebit = 1 << (er * c + ec)
        out.append(str(solve_maze(open_mask, sbit, ebit, c, mr, ml)))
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
