#pragma once

#include "core/cuda_check.cuh"
#include "core/math.cuh"

#include <cmath>
#include <cstdint>

namespace pbrt {

PBRT_HD float AddRoundUp(float a, float b) {
#if defined(__CUDA_ARCH__)
    return __fadd_ru(a, b);
#else
    return NextFloatUp(a + b);
#endif
}

PBRT_HD float AddRoundDown(float a, float b) {
#if defined(__CUDA_ARCH__)
    return __fadd_rd(a, b);
#else
    return NextFloatDown(a + b);
#endif
}

PBRT_HD float SubRoundUp(float a, float b) {
#if defined(__CUDA_ARCH__)
    return __fsub_ru(a, b);
#else
    return NextFloatUp(a - b);
#endif
}

PBRT_HD float SubRoundDown(float a, float b) {
#if defined(__CUDA_ARCH__)
    return __fsub_rd(a, b);
#else
    return NextFloatDown(a - b);
#endif
}

PBRT_HD float MulRoundUp(float a, float b) {
#if defined(__CUDA_ARCH__)
    return __fmul_ru(a, b);
#else
    return NextFloatUp(a * b);
#endif
}

PBRT_HD float MulRoundDown(float a, float b) {
#if defined(__CUDA_ARCH__)
    return __fmul_rd(a, b);
#else
    return NextFloatDown(a * b);
#endif
}

PBRT_HD float DivRoundUp(float a, float b) {
#if defined(__CUDA_ARCH__)
    return __fdiv_ru(a, b);
#else
    return NextFloatUp(a / b);
#endif
}

PBRT_HD float DivRoundDown(float a, float b) {
#if defined(__CUDA_ARCH__)
    return __fdiv_rd(a, b);
#else
    return NextFloatDown(a / b);
#endif
}

PBRT_HD float SqrtRoundUp(float a) {
    if (a <= 0.0f) return 0.0f;
#if defined(__CUDA_ARCH__)
    return __fsqrt_ru(a);
#else
    return NextFloatUp(sqrtf(a));
#endif
}

PBRT_HD float SqrtRoundDown(float a) {
    if (a <= 0.0f) return 0.0f;
#if defined(__CUDA_ARCH__)
    return __fsqrt_rd(a);
#else
    return fmaxf(0.0f, NextFloatDown(sqrtf(a)));
#endif
}

struct Interval {
    float low = 0.0f;
    float high = 0.0f;

    Interval() = default;
    PBRT_HD constexpr Interval(float v) : low(v), high(v) {}
    PBRT_HD Interval(float lo, float hi)
        : low((isnan(lo) || isnan(hi)) ? lo : fminf(lo, hi)),
          high((isnan(lo) || isnan(hi)) ? hi : fmaxf(lo, hi)) {}

    PBRT_HD static Interval FromValueAndError(float v, float err) {
        Interval i;
        if (err == 0.0f) {
            i.low = v;
            i.high = v;
        } else {
            float e = fabsf(err);
            i.low = SubRoundDown(v, e);
            i.high = AddRoundUp(v, e);
        }
        return i;
    }

    PBRT_HD float LowerBound() const { return low; }
    PBRT_HD float UpperBound() const { return high; }
    PBRT_HD float Midpoint() const { return 0.5f * (low + high); }
    PBRT_HD float Width() const { return high - low; }
    PBRT_HD float AbsoluteError() const { return 0.5f * (high - low); }
    PBRT_HD explicit operator float() const { return Midpoint(); }

    PBRT_HD bool InRange(float v) const { return v >= low && v <= high; }
    PBRT_HD bool Exactly(float v) const { return low == v && high == v; }

    PBRT_HD Interval operator-() const { return Interval(-high, -low); }

    PBRT_HD Interval& operator+=(const Interval& o) {
        low = AddRoundDown(low, o.low);
        high = AddRoundUp(high, o.high);
        return *this;
    }
    PBRT_HD Interval& operator-=(const Interval& o) {
        float newLo = SubRoundDown(low, o.high);
        float newHi = SubRoundUp(high, o.low);
        low = newLo;
        high = newHi;
        return *this;
    }
    PBRT_HD Interval& operator*=(const Interval& o);
    PBRT_HD Interval& operator/=(const Interval& o);

    PBRT_HD bool operator==(const Interval& o) const { return low == o.low && high == o.high; }
    PBRT_HD bool operator!=(const Interval& o) const { return !(*this == o); }
    PBRT_HD bool operator==(float v) const { return Exactly(v); }
    PBRT_HD bool operator!=(float v) const { return !Exactly(v); }
};

PBRT_HD Interval operator+(const Interval& a, const Interval& b) {
    return Interval(AddRoundDown(a.low, b.low), AddRoundUp(a.high, b.high));
}

PBRT_HD Interval operator-(const Interval& a, const Interval& b) {
    return Interval(SubRoundDown(a.low, b.high), SubRoundUp(a.high, b.low));
}

PBRT_HD Interval operator*(const Interval& a, const Interval& b) {
    float lp0 = MulRoundDown(a.low, b.low);
    float lp1 = MulRoundDown(a.high, b.low);
    float lp2 = MulRoundDown(a.low, b.high);
    float lp3 = MulRoundDown(a.high, b.high);
    float hp0 = MulRoundUp(a.low, b.low);
    float hp1 = MulRoundUp(a.high, b.low);
    float hp2 = MulRoundUp(a.low, b.high);
    float hp3 = MulRoundUp(a.high, b.high);
    return Interval(fminf(fminf(lp0, lp1), fminf(lp2, lp3)),
                    fmaxf(fmaxf(hp0, hp1), fmaxf(hp2, hp3)));
}

PBRT_HD Interval operator/(const Interval& a, const Interval& b) {
    if (b.InRange(0.0f)) {
        return Interval(-kInfinity, kInfinity);
    }
    float lq0 = DivRoundDown(a.low, b.low);
    float lq1 = DivRoundDown(a.high, b.low);
    float lq2 = DivRoundDown(a.low, b.high);
    float lq3 = DivRoundDown(a.high, b.high);
    float hq0 = DivRoundUp(a.low, b.low);
    float hq1 = DivRoundUp(a.high, b.low);
    float hq2 = DivRoundUp(a.low, b.high);
    float hq3 = DivRoundUp(a.high, b.high);
    return Interval(fminf(fminf(lq0, lq1), fminf(lq2, lq3)),
                    fmaxf(fmaxf(hq0, hq1), fmaxf(hq2, hq3)));
}

PBRT_HD Interval& Interval::operator*=(const Interval& o) {
    *this = *this * o;
    return *this;
}

PBRT_HD Interval& Interval::operator/=(const Interval& o) {
    *this = *this / o;
    return *this;
}

PBRT_HD bool InRange(float v, const Interval& i) {
    return i.InRange(v);
}

PBRT_HD Interval Sqr(const Interval& i) {
    float alow = fabsf(i.low);
    float ahigh = fabsf(i.high);
    if (alow > ahigh) {
        float tmp = alow;
        alow = ahigh;
        ahigh = tmp;
    }
    if (i.InRange(0.0f)) {
        return Interval(0.0f, MulRoundUp(ahigh, ahigh));
    }
    return Interval(MulRoundDown(alow, alow), MulRoundUp(ahigh, ahigh));
}

PBRT_HD Interval Sqrt(const Interval& i) {
    float lo = isnan(i.low) ? i.low : SqrtRoundDown(fmaxf(0.0f, i.low));
    float hi = isnan(i.high) ? i.high : SqrtRoundUp(fmaxf(0.0f, i.high));
    return Interval(lo, hi);
}

PBRT_HD Interval Abs(const Interval& i) {
    if (i.low >= 0.0f) return i;
    if (i.high <= 0.0f) return Interval(-i.high, -i.low);
    return Interval(0.0f, fmaxf(-i.low, i.high));
}

PBRT_HD Interval Min(const Interval& a, const Interval& b) {
    return Interval(fminf(a.low, b.low), fminf(a.high, b.high));
}

PBRT_HD Interval Max(const Interval& a, const Interval& b) {
    return Interval(fmaxf(a.low, b.low), fmaxf(a.high, b.high));
}

PBRT_HD Interval FMA(const Interval& a, const Interval& b, const Interval& c) {
    return a * b + c;
}

PBRT_HD bool Quadratic(const Interval& a, const Interval& b, const Interval& c, Interval* t0,
                       Interval* t1) {
    if (isnan(a.low) || isnan(a.high) || isnan(b.low) || isnan(b.high) || isnan(c.low) ||
        isnan(c.high)) {
        return false;
    }
    if (a.Exactly(0.0f)) {
        if (b.InRange(0.0f)) return false;
        Interval t = -c / b;
        *t0 = t;
        *t1 = t;
        return true;
    }
    Interval discrim = Sqr(b) - Interval(4.0f) * a * c;
    if (!(discrim.high >= 0.0f)) return false;
    Interval rootDiscrim = Sqrt(discrim);
    Interval q = (b.Midpoint() < 0.0f) ? (Interval(-0.5f) * (b - rootDiscrim))
                                       : (Interval(-0.5f) * (b + rootDiscrim));
    Interval r0;
    Interval r1;
    if (q.InRange(0.0f)) {
        Interval twoA = Interval(2.0f) * a;
        r0 = (-b - rootDiscrim) / twoA;
        r1 = (-b + rootDiscrim) / twoA;
    } else {
        r0 = q / a;
        r1 = c / q;
    }
    if (r0.Midpoint() > r1.Midpoint()) {
        Interval tmp = r0;
        r0 = r1;
        r1 = tmp;
    }
    *t0 = r0;
    *t1 = r1;
    return true;
}

struct EFloat {
    float v = 0.0f;
    float low = 0.0f;
    float high = 0.0f;

    EFloat() = default;
    PBRT_HD EFloat(float val, float err = 0.0f) : v(val) {
        if (err == 0.0f) {
            low = val;
            high = val;
        } else {
            float e = fabsf(err);
            low = SubRoundDown(val, e);
            high = AddRoundUp(val, e);
        }
    }
    PBRT_HD EFloat(float val, float lo, float hi)
        : v(val), low(fminf(lo, val)), high(fmaxf(hi, val)) {}

    PBRT_HD explicit operator float() const { return v; }
    PBRT_HD float GetAbsoluteError() const {
        return NextFloatUp(fmaxf(fabsf(high - v), fabsf(v - low)));
    }
    PBRT_HD float LowerBound() const { return low; }
    PBRT_HD float UpperBound() const { return high; }
    PBRT_HD Interval ToInterval() const { return Interval(low, high); }

    PBRT_HD EFloat operator-() const { return EFloat(-v, -high, -low); }

    PBRT_HD EFloat& operator+=(const EFloat& o);
    PBRT_HD EFloat& operator-=(const EFloat& o);
    PBRT_HD EFloat& operator*=(const EFloat& o);
    PBRT_HD EFloat& operator/=(const EFloat& o);

    PBRT_HD bool operator==(const EFloat& o) const {
        return v == o.v && low == o.low && high == o.high;
    }
    PBRT_HD bool operator!=(const EFloat& o) const { return !(*this == o); }
};

PBRT_HD EFloat operator+(const EFloat& a, const EFloat& b) {
    return EFloat(a.v + b.v, AddRoundDown(a.low, b.low), AddRoundUp(a.high, b.high));
}

PBRT_HD EFloat operator-(const EFloat& a, const EFloat& b) {
    return EFloat(a.v - b.v, SubRoundDown(a.low, b.high), SubRoundUp(a.high, b.low));
}

PBRT_HD EFloat operator*(const EFloat& a, const EFloat& b) {
    float lp0 = MulRoundDown(a.low, b.low);
    float lp1 = MulRoundDown(a.high, b.low);
    float lp2 = MulRoundDown(a.low, b.high);
    float lp3 = MulRoundDown(a.high, b.high);
    float hp0 = MulRoundUp(a.low, b.low);
    float hp1 = MulRoundUp(a.high, b.low);
    float hp2 = MulRoundUp(a.low, b.high);
    float hp3 = MulRoundUp(a.high, b.high);
    return EFloat(a.v * b.v, fminf(fminf(lp0, lp1), fminf(lp2, lp3)),
                  fmaxf(fmaxf(hp0, hp1), fmaxf(hp2, hp3)));
}

PBRT_HD EFloat operator/(const EFloat& a, const EFloat& b) {
    if (b.low <= 0.0f && b.high >= 0.0f) {
        return EFloat((b.v != 0.0f) ? (a.v / b.v) : 0.0f, -kInfinity, kInfinity);
    }
    float lq0 = DivRoundDown(a.low, b.low);
    float lq1 = DivRoundDown(a.high, b.low);
    float lq2 = DivRoundDown(a.low, b.high);
    float lq3 = DivRoundDown(a.high, b.high);
    float hq0 = DivRoundUp(a.low, b.low);
    float hq1 = DivRoundUp(a.high, b.low);
    float hq2 = DivRoundUp(a.low, b.high);
    float hq3 = DivRoundUp(a.high, b.high);
    return EFloat(a.v / b.v, fminf(fminf(lq0, lq1), fminf(lq2, lq3)),
                  fmaxf(fmaxf(hq0, hq1), fmaxf(hq2, hq3)));
}

PBRT_HD EFloat& EFloat::operator+=(const EFloat& o) {
    *this = *this + o;
    return *this;
}

PBRT_HD EFloat& EFloat::operator-=(const EFloat& o) {
    *this = *this - o;
    return *this;
}

PBRT_HD EFloat& EFloat::operator*=(const EFloat& o) {
    *this = *this * o;
    return *this;
}

PBRT_HD EFloat& EFloat::operator/=(const EFloat& o) {
    *this = *this / o;
    return *this;
}

PBRT_HD EFloat Abs(const EFloat& ef) {
    if (ef.low >= 0.0f) return ef;
    if (ef.high <= 0.0f) return EFloat(-ef.v, -ef.high, -ef.low);
    return EFloat(fabsf(ef.v), 0.0f, fmaxf(-ef.low, ef.high));
}

PBRT_HD EFloat Sqrt(const EFloat& ef) {
    float v = isnan(ef.v) ? ef.v : sqrtf(fmaxf(0.0f, ef.v));
    float lo = isnan(ef.low) ? ef.low : SqrtRoundDown(fmaxf(0.0f, ef.low));
    float hi = isnan(ef.high) ? ef.high : SqrtRoundUp(fmaxf(0.0f, ef.high));
    return EFloat(v, lo, hi);
}

PBRT_HD bool Quadratic(const EFloat& a, const EFloat& b, const EFloat& c, EFloat* t0, EFloat* t1) {
    if (isnan(a.v) || isnan(a.low) || isnan(a.high) || isnan(b.v) || isnan(b.low) ||
        isnan(b.high) || isnan(c.v) || isnan(c.low) || isnan(c.high)) {
        return false;
    }
    if (a.v == 0.0f && a.low == 0.0f && a.high == 0.0f) {
        if (b.low <= 0.0f && b.high >= 0.0f) return false;
        EFloat t = -c / b;
        *t0 = t;
        *t1 = t;
        return true;
    }
    EFloat discrimEf = b * b - EFloat(4.0f) * a * c;
    double av = static_cast<double>(a.v);                         // gpu-lint: allow-fp64
    double bv = static_cast<double>(b.v);                         // gpu-lint: allow-fp64
    double cv = static_cast<double>(c.v);                         // gpu-lint: allow-fp64
    double discrimD = DifferenceOfProducts(bv, bv, 4.0 * av, cv); // gpu-lint: allow-fp64
    if (!(discrimD >= 0.0)) return false;                         // gpu-lint: allow-fp64
    double rootDiscrimD = sqrt(discrimD);                         // gpu-lint: allow-fp64
    float rootVal = static_cast<float>(rootDiscrimD);
    float rootErr = kMachineEpsilon * rootVal;
    float rootLo = fminf(SqrtRoundDown(fmaxf(0.0f, discrimEf.low)), SubRoundDown(rootVal, rootErr));
    float rootHi = fmaxf(SqrtRoundUp(fmaxf(0.0f, discrimEf.high)), AddRoundUp(rootVal, rootErr));
    EFloat rootDiscrim(rootVal, fmaxf(0.0f, rootLo), rootHi);
    EFloat q =
        (b.v < 0.0f) ? (EFloat(-0.5f) * (b - rootDiscrim)) : (EFloat(-0.5f) * (b + rootDiscrim));
    EFloat r0;
    EFloat r1;
    if (q.low <= 0.0f && q.high >= 0.0f) {
        EFloat twoA = EFloat(2.0f) * a;
        r0 = (-b - rootDiscrim) / twoA;
        r1 = (-b + rootDiscrim) / twoA;
    } else {
        r0 = q / a;
        r1 = c / q;
    }
    if (r0.v > r1.v) {
        EFloat tmp = r0;
        r0 = r1;
        r1 = tmp;
    }
    *t0 = r0;
    *t1 = r1;
    return true;
}

} // namespace pbrt
