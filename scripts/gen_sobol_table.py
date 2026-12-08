"""Generates 64-dimensional Sobol direction matrices (uint32_t[64][32]) using verified primitive polynomials over GF(2)."""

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
    # Check proper prime divisors of (2^deg - 1)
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


def build_sobol_64():
    dims = []
    # Dim 0: Van der Corput base-2
    dims.append([1 << (31 - i) for i in range(32)])

    # Seeded deterministic odd initial directions (Joe-Kuo style Halton-shuffled m_k < 2^k)
    polys = find_primitive_polys(63)
    state = 0x9E3779B9
    for d_idx, (s, a, _poly) in enumerate(polys, start=1):
        m = [0] * 32
        for k in range(1, s + 1):
            state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
            max_odd = 1 << k
            val = ((state ^ (d_idx * 0x85EBCA6B)) % max_odd) | 1
            m[k - 1] = val
        for k in range(s + 1, 33):
            v = m[k - s - 1] ^ (m[k - s - 1] << s)
            # Polynomial bits (s - 1) middle bits of `a`
            for j in range(1, s):
                bit = (a >> (s - 1 - j)) & 1
                if bit:
                    v ^= m[k - j - 1] << j
            m[k - 1] = v & ((1 << k) - 1)
        dirs = [((m[i] << (31 - i)) & 0xFFFFFFFF) for i in range(32)]
        dims.append(dirs)
    return dims


def main():
    dims = build_sobol_64()
    out_path = Path(__file__).resolve().parent.parent / "src" / "sampling" / "sobol_tables.cuh"
    lines = [
        "#pragma once",
        "",
        "// Auto-generated 64-dimensional Sobol direction matrices (uint32_t[64][32]).",
        "// Regenerate with: python scripts/gen_sobol_table.py",
        "",
        "#define PBRT_SOBOL_DIRS64_INIT \\",
        "    { \\",
    ]
    for d_idx, dirs in enumerate(dims):
        row = ", ".join(f"0x{v:08x}u" for v in dirs)
        comma = "," if d_idx + 1 < len(dims) else ""
        lines.append(f"        {{{row}}}{comma} \\")
    lines.append("    }")
    lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {len(dims)}x32 Sobol matrix to {out_path}")


if __name__ == "__main__":
    main()
