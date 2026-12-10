#pragma once

#include "core/math.cuh"

#include <cstdint>

namespace pbrt {

enum class PhaseFunctionType : uint32_t {
    kHenyeyGreenstein = 0u,
    kDualHenyeyGreenstein = 1u,
    kRayleigh = 2u,
    kMie = 3u,
    kHgDraine = 4u,
};

struct PhaseParams {
    uint32_t type = 0u;
    float g = 0.0f;
    float g2 = -0.3f;
    float blend = 0.5f;
    float alpha = 10.0f; // Draine alpha (kHgDraine) or droplet diameter in microns (kMie)
};

// All phase functions follow the Momonga / PBRT v3 convention:
//   wo = -ray.d (points toward viewer / previous vertex)
//   wi = outgoing scattered direction
//   mu = -Dot(wo, wi) is the physical forward-scattering cosine (+1 = forward, -1 = backward).

PBRT_HD float EvalHenyeyGreensteinMu(float mu, float g) {
    float gc = Clamp(g, -0.99f, 0.99f);
    float om = 1.0f - fabsf(gc);
    float dMu = (gc >= 0.0f) ? (1.0f - mu) : (1.0f + mu);
    float denom = om * om + 2.0f * fabsf(gc) * dMu;
    return (1.0f - gc * gc) / (4.0f * kPi * denom * sqrtf(fmaxf(1e-7f, denom)));
}

PBRT_HD float SampleHenyeyGreensteinMu(float g, float u) {
    float gc = Clamp(g, -0.99f, 0.99f);
    float uc = Clamp(u, 0.0f, 1.0f);
    if (fabsf(gc) < 1e-3f) {
        return 2.0f * uc - 1.0f;
    }
    float sqrTerm = (1.0f - gc * gc) / (1.0f - gc + 2.0f * gc * uc);
    return Clamp((1.0f + gc * gc - sqrTerm * sqrTerm) / (2.0f * gc), -1.0f, 1.0f);
}

PBRT_HD float EvalRayleighMu(float mu) {
    constexpr float kRayNorm = 3.0f / (16.0f * kPi);
    return kRayNorm * (1.0f + mu * mu);
}

// Exact analytic cubic CDF inversion for Rayleigh phase function:
//   (3/8) * integral_{-1}^{mu} (1 + x^2) dx = (1/8) * (mu^3 + 3*mu + 4) = u
//   => mu^3 + 3*mu = 2*y, y = 4*u - 2 => mu = w - 1/w, w = cbrt(y + sqrt(y^2 + 1)).
PBRT_HD float SampleRayleighMu(float u) {
    float uc = Clamp(u, 0.0f, 1.0f);
    float y = 4.0f * uc - 2.0f;
    float s = sqrtf(y * y + 1.0f);
    float w = cbrtf(fmaxf(1e-12f, y + s));
    return Clamp(w - 1.0f / w, -1.0f, 1.0f);
}

// Draine (2003) / Jendersie & d'Eon (2023) phase function:
//   p_D(mu; g, alpha) = p_HG(mu; g) * (1 + alpha * mu^2) / (1 + alpha * (1 + 2*g^2) / 3)
PBRT_HD float EvalDraineMu(float mu, float g, float alpha) {
    float gc = Clamp(g, -0.99f, 0.99f);
    float a = fmaxf(0.0f, alpha);
    float om = 1.0f - fabsf(gc);
    float dMu = (gc >= 0.0f) ? (1.0f - mu) : (1.0f + mu);
    float denom = om * om + 2.0f * fabsf(gc) * dMu;
    float norm = 1.0f + a * (1.0f + 2.0f * gc * gc) * (1.0f / 3.0f);
    return ((1.0f - gc * gc) * (1.0f + a * mu * mu)) /
           (4.0f * kPi * norm * denom * sqrtf(fmaxf(1e-7f, denom)));
}

// Cancellation-free exact CDF inversion for Draine(g, alpha) parameterized by
// t = (1 + g - s) / (2*g) in [0, 1], where s = sqrt(1 + g^2 - 2*g*mu) = 1 + g - 2*g*t
// and mu(t) = 2*t - 1 + 2*g*t*(1 - t). Works smoothly across all g in (-1, 1) and alpha >= 0.
PBRT_HD float SampleDraineMu(float g, float alpha, float u) {
    float gc = Clamp(g, -0.99f, 0.99f);
    float a = fmaxf(0.0f, alpha);
    float uc = Clamp(u, 0.0f, 1.0f);
    if (a <= 1e-5f) {
        return SampleHenyeyGreensteinMu(gc, uc);
    }

    float signG = (gc < 0.0f) ? -1.0f : 1.0f;
    float gp = fabsf(gc);
    float uEff = (signG < 0.0f) ? (1.0f - uc) : uc;

    if (gp < 1e-4f) {
        // Exact depressed cubic for g = 0: mu^3 + (3/a)*mu = (2*u - 1)*(1 + 3/a)
        float invA = 1.0f / a;
        float p = invA;
        float y = (uEff - 0.5f) * (1.0f + 3.0f * invA);
        float w = cbrtf(fmaxf(1e-12f, y + sqrtf(y * y + p * p * p)));
        float mu0 = Clamp(w - p / w, -1.0f, 1.0f);
        return signG * mu0;
    }

    float s1 = 1.0f + gp;
    float oneMinusG2 = 1.0f - gp * gp;
    float norm = 1.0f + a * (1.0f + 2.0f * gp * gp) * (1.0f / 3.0f);
    float invNorm = 1.0f / norm;
    float aThird = a * (1.0f / 3.0f);

    // Analytic HG inverse gives a tight initial guess on [0, 1]
    float t = Clamp((s1 * uEff) / fmaxf(1e-6f, 1.0f - gp + 2.0f * gp * uEff), 0.0f, 1.0f);
    float lo = 0.0f;
    float hi = 1.0f;

    for (int iter = 0; iter < 8; ++iter) {
        float s = fmaxf(1e-6f, s1 - 2.0f * gp * t);
        float s1t = s1 * t;
        float poly = 3.0f - 6.0f * s1t + 4.0f * s1t * s1t - 2.0f * gp * s1t * t * t;
        float cdf = (oneMinusG2 * invNorm * t * (1.0f + aThird * poly)) / (s1 * s);
        float err = cdf - uEff;
        if (fabsf(err) < 1e-6f) break;
        if (err < 0.0f) {
            lo = t;
        } else {
            hi = t;
        }
        float mu = 2.0f * t - 1.0f + 2.0f * gp * t * (1.0f - t);
        float dCdf = (oneMinusG2 * invNorm * (1.0f + a * mu * mu)) / (s * s);
        float nextT = (dCdf > 1e-8f) ? (t - err / dCdf) : (0.5f * (lo + hi));
        if (nextT <= lo || nextT >= hi) {
            nextT = 0.5f * (lo + hi);
        }
        t = nextT;
    }

    float muPos = Clamp(2.0f * t - 1.0f + 2.0f * gp * t * (1.0f - t), -1.0f, 1.0f);
    return signG * muPos;
}

// Jendersie & d'Eon (2023) Eq. (17)-(20) approximate Mie HG+Draine fit for water droplets
// parameterized by droplet diameter d in microns (clamped safely to [2.0, 50.0] um).
PBRT_HD PhaseParams ResolveMieHgDraineParams(float dropletDiameterUm) {
    float d = Clamp(dropletDiameterUm, 2.0f, 50.0f);
    PhaseParams out{};
    out.type = static_cast<uint32_t>(PhaseFunctionType::kHgDraine);
    out.g = Clamp(expf(-0.0990567f / (d - 1.67154f)), -0.99f, 0.99f);
    out.g2 = Clamp(expf(-2.20679f / (d + 3.91029f) - 0.428934f), -0.99f, 0.99f);
    out.alpha = fmaxf(0.0f, expf(3.62489f - 8.29288f / (d + 5.52825f)));
    out.blend = Clamp(expf(-0.599085f / (d - 0.641583f) - 0.665888f), 0.0f, 1.0f);
    return out;
}

PBRT_HD float EvalPhaseMu(const PhaseParams& p, float mu) {
    auto pType = static_cast<PhaseFunctionType>(p.type);
    if (pType == PhaseFunctionType::kRayleigh) {
        return EvalRayleighMu(mu);
    }
    if (pType == PhaseFunctionType::kDualHenyeyGreenstein) {
        float b = Clamp(p.blend, 0.0f, 1.0f);
        return (1.0f - b) * EvalHenyeyGreensteinMu(mu, p.g) + b * EvalHenyeyGreensteinMu(mu, p.g2);
    }
    if (pType == PhaseFunctionType::kMie) {
        PhaseParams mp = ResolveMieHgDraineParams(p.alpha);
        float b = Clamp(mp.blend, 0.0f, 1.0f);
        return (1.0f - b) * EvalHenyeyGreensteinMu(mu, mp.g) +
               b * EvalDraineMu(mu, mp.g2, mp.alpha);
    }
    if (pType == PhaseFunctionType::kHgDraine) {
        float b = Clamp(p.blend, 0.0f, 1.0f);
        return (1.0f - b) * EvalHenyeyGreensteinMu(mu, p.g) + b * EvalDraineMu(mu, p.g2, p.alpha);
    }
    return EvalHenyeyGreensteinMu(mu, p.g);
}

PBRT_HD float EvalPhase(const PhaseParams& p, const Vec3f& wo, const Vec3f& wi) {
    float mu = Clamp(-Dot(wo, wi), -1.0f, 1.0f);
    return EvalPhaseMu(p, mu);
}

PBRT_HD Vec3f SamplePhase(const PhaseParams& p, const Vec3f& wo, const Vec2f& u, Vec3f* wiOut,
                          float* pdfOut) {
    float mu = 0.0f;
    auto pType = static_cast<PhaseFunctionType>(p.type);
    if (pType == PhaseFunctionType::kRayleigh) {
        mu = SampleRayleighMu(u.x);
    } else if (pType == PhaseFunctionType::kDualHenyeyGreenstein) {
        float b = Clamp(p.blend, 0.0f, 1.0f);
        float w0 = 1.0f - b;
        if (u.x < w0 && w0 > 1e-6f) {
            mu = SampleHenyeyGreensteinMu(p.g, u.x / w0);
        } else if (b > 1e-6f) {
            mu = SampleHenyeyGreensteinMu(p.g2, (u.x - w0) / b);
        } else {
            mu = SampleHenyeyGreensteinMu(p.g, u.x);
        }
    } else if (pType == PhaseFunctionType::kMie || pType == PhaseFunctionType::kHgDraine) {
        PhaseParams eff =
            (pType == PhaseFunctionType::kMie) ? ResolveMieHgDraineParams(p.alpha) : p;
        float b = Clamp(eff.blend, 0.0f, 1.0f);
        float w0 = 1.0f - b;
        if (u.x < w0 && w0 > 1e-6f) {
            mu = SampleHenyeyGreensteinMu(eff.g, u.x / w0);
        } else if (b > 1e-6f) {
            mu = SampleDraineMu(eff.g2, eff.alpha, (u.x - w0) / b);
        } else {
            mu = SampleHenyeyGreensteinMu(eff.g, u.x);
        }
    } else {
        mu = SampleHenyeyGreensteinMu(p.g, u.x);
    }

    float cosTheta = Clamp(-mu, -1.0f, 1.0f);
    float sinTheta = sqrtf(fmaxf(0.0f, (1.0f - cosTheta) * (1.0f + cosTheta)));
    float phi = 2.0f * kPi * u.y;
    Frame f = Frame::FromZ(wo);
    Vec3f wi = Normalize(f.ToWorld(Vec3f(sinTheta * cosf(phi), sinTheta * sinf(phi), cosTheta)));
    if (wiOut != nullptr) {
        *wiOut = wi;
    }
    if (pdfOut != nullptr) {
        *pdfOut = EvalPhase(p, wo, wi);
    }
    return wi;
}

} // namespace pbrt
