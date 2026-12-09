"""Generates 256-dimensional Sobol direction matrices (uint32_t[256][32]) using verified primitive polynomials over GF(2) and greedy 2D t-value optimization."""

from pathlib import Path


def gf2_mul_mod(a: int, b: int, mod: int, deg: int) -> int:
    res = 0
    while b:
        if b & 1:
            res ^= a
        b >>= 1
        a <<= 1
        if a & (1 << deg):
            a ^= mod
    return res


def gf2_pow_mod_x(exp: int, mod: int, deg: int) -> int:
    res = 1
    base = 2
    while exp:
        if exp & 1:
            res = gf2_mul_mod(res, base, mod, deg)
        exp >>= 1
        base = gf2_mul_mod(base, base, mod, deg)
    return res


def is_primitive_poly(poly: int, deg: int) -> bool:
    order = (1 << deg) - 1
    if gf2_pow_mod_x(order, poly, deg) != 1:
        return False
    n = order
    d = 2
    while d * d <= n:
        if n % d == 0:
            if gf2_pow_mod_x(order // d, poly, deg) == 1:
                return False
            while n % d == 0:
                n //= d
        d += 1
    if n > 1 and n != order:
        if gf2_pow_mod_x(order // n, poly, deg) == 1:
            return False
    return True


def find_primitive_polys(count: int):
    polys = []
    deg = 1
    while len(polys) < count:
        for mid in range(0, 1 << (deg - 1)):
            poly = (1 << deg) | (mid << 1) | 1
            if is_primitive_poly(poly, deg):
                polys.append((deg, mid, poly))
                if len(polys) >= count:
                    break
        deg += 1
    return polys


def build_dirs_from_init(s: int, a: int, init_m: list[int]) -> list[int]:
    m = [0] * 32
    for k in range(1, s + 1):
        m[k - 1] = init_m[k - 1]
    for k in range(s + 1, 33):
        v = m[k - s - 1] ^ (m[k - s - 1] << s)
        for j in range(1, s):
            if (a >> (s - 1 - j)) & 1:
                v ^= m[k - j - 1] << j
        m[k - 1] = v & ((1 << k) - 1)
    return [((m[i] << (31 - i)) & 0xFFFFFFFF) for i in range(32)]


def gf2_rank(rows: list[int]) -> int:
    pivots = {}
    for r in rows:
        cur = r
        while cur:
            msb = cur.bit_length() - 1
            if msb in pivots:
                cur ^= pivots[msb]
            else:
                pivots[msb] = cur
                break
    return len(pivots)


def extract_msb_rows(dirs: list[int], n_rows: int, n_cols: int) -> list[int]:
    rows = []
    for bit_idx in range(n_rows):
        bit_mask = 1 << (31 - bit_idx)
        row = 0
        for col in range(n_cols):
            if dirs[col] & bit_mask:
                row |= 1 << col
        rows.append(row)
    return rows


def pair_t_value_score(dirs_x: list[int], dirs_y: list[int], max_m: int = 8) -> tuple[int, int, int]:
    """Computes exact 2D t-value over m=1..max_m MSBs along with deficiency sum."""
    worst_t = 0
    total_def = 0
    weighted_def = 0
    # Cache extracted rows for m = max_m
    rows_x_all = extract_msb_rows(dirs_x, max_m, max_m)
    rows_y_all = extract_msb_rows(dirs_y, max_m, max_m)
    for m in range(1, max_m + 1):
        col_mask = (1 << m) - 1
        rx = [r & col_mask for r in rows_x_all[:m]]
        ry = [r & col_mask for r in rows_y_all[:m]]
        # A (t, m, 2)-net satisfies rank(a MSBs of x, b MSBs of y) == a + b for all a + b = m - t.
        # Equivalently, worst_t >= max_{a+b=k} (k - rank) over k <= m; check a + b = m directly.
        for a_bits in range(m + 1):
            b_bits = m - a_bits
            sub_rows = rx[:a_bits] + ry[:b_bits]
            rk = gf2_rank(sub_rows)
            d_val = m - rk
            if d_val > worst_t:
                worst_t = d_val
            total_def += d_val
            weighted_def += d_val * (max_m + 2 - m)
    return (worst_t, weighted_def, total_def)


def build_sobol_256():
    dims = []
    # Dim 0: Van der Corput base-2
    vdc = [1 << (31 - i) for i in range(32)]
    dims.append(vdc)

    polys = find_primitive_polys(255)
    state = 0x9E3779B9
    worst_pair_t = 0

    for d_idx, (s, a, _poly) in enumerate(polys, start=1):
        best_dirs = None
        best_score = None
        n_cands = 1 if s == 1 else (1 << (s * (s - 1) // 2) if s <= 4 else 64)
        partner_dirs = dims[d_idx - 1] if (d_idx & 1) == 1 else vdc

        for cand in range(n_cands):
            init_m = [1] * s
            if s <= 4 and cand > 0:
                bit_off = 0
                for k in range(2, s + 1):
                    w = k - 1
                    sub = (cand >> bit_off) & ((1 << w) - 1)
                    init_m[k - 1] = (sub << 1) | 1
                    bit_off += w
            elif s > 4:
                if cand == 0:
                    init_m = [1] * s
                else:
                    for k in range(1, s + 1):
                        state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
                        init_m[k - 1] = ((state ^ (d_idx * 0x85EBCA6B + cand * 0x9E3779B9)) % (1 << k)) | 1
            cand_dirs = build_dirs_from_init(s, a, init_m)
            score = pair_t_value_score(partner_dirs, cand_dirs, 8)
            if best_score is None or score < best_score:
                best_score = score
                best_dirs = cand_dirs
                if score == (0, 0, 0):
                    break

        dims.append(best_dirs)
        if (d_idx & 1) == 1 and best_score is not None:
            worst_pair_t = max(worst_pair_t, best_score[0])

    return dims, worst_pair_t


def main():
    dims, worst_pair_t = build_sobol_256()
    out_path = Path(__file__).resolve().parent.parent / "src" / "sampling" / "sobol_tables.cuh"
    lines = [
        "#pragma once",
        "",
        "// Auto-generated 256-dimensional Sobol direction matrices (uint32_t[256][32]).",
        "// Regenerate with: python scripts/gen_sobol_table.py",
        "",
        "#define PBRT_SOBOL_DIRS256_INIT \\",
        "    { \\",
    ]
    for d_idx, dirs in enumerate(dims):
        row = ", ".join(f"0x{v:08x}u" for v in dirs)
        comma = "," if d_idx + 1 < len(dims) else ""
        lines.append(f"        {{{row}}}{comma} \\")
    lines.append("    }")
    lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {len(dims)}x32 Sobol matrix to {out_path} (worst 2D pair t<= {worst_pair_t} for m<=8)")


if __name__ == "__main__":
    main()
