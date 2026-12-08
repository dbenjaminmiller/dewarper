#pragma once
#include <algorithm>
#include <cmath>
#include <limits>

extern "C" {
double cr_exp(double);
double cr_tanh(double);
}

namespace dewarper::fit_math {
inline double hypot(double x, double y) {
    double a = std::abs(x), b = std::abs(y);
    if (std::isinf(a) || std::isinf(b))
        return std::numeric_limits<double>::infinity();
    if (std::isnan(a) || std::isnan(b))
        return std::numeric_limits<double>::quiet_NaN();
    if (a < b)
        std::swap(a, b);
    if (b == 0.)
        return a;
    if (a >= 0x1p-511 && a < 0x1p511)
        return std::sqrt(std::fma(b, b, a * a));
    int exponent;
    a = std::frexp(a, &exponent);
    b = std::ldexp(b, -exponent);
    return std::ldexp(std::sqrt(std::fma(b, b, a * a)), exponent);
}

namespace detail {
struct Pair {
    double hi, lo;
};
inline Pair add(Pair a, Pair b) {
    double s = a.hi + b.hi, v = s - a.hi;
    double e = (a.hi - (s - v)) + (b.hi - v);
    e += (a.lo + b.lo);
    double h = s + e;
    return {h, e - (h - s)};
}
inline Pair mul(Pair a, Pair b) {
    double p = a.hi * b.hi;
    double e = std::fma(a.hi, b.hi, -p);
    e = std::fma(a.hi, b.lo, e);
    e = std::fma(a.lo, b.hi, e);
    double h = p + e;
    return {h, e - (h - p)};
}
// 1/n! as double-doubles
inline constexpr Pair reciprocalFactorials[] = {{0x1.0000000000000p+0, 0x0.0p+0},
                                                {0x1.0000000000000p+0, 0x0.0p+0},
                                                {0x1.0000000000000p-1, 0x0.0p+0},
                                                {0x1.5555555555555p-3, 0x1.5555555555555p-57},
                                                {0x1.5555555555555p-5, 0x1.5555555555555p-59},
                                                {0x1.1111111111111p-7, 0x1.1111111111111p-63},
                                                {0x1.6c16c16c16c17p-10, -0x1.f49f49f49f49fp-65},
                                                {0x1.a01a01a01a01ap-13, 0x1.a01a01a01a01ap-73},
                                                {0x1.a01a01a01a01ap-16, 0x1.a01a01a01a01ap-76},
                                                {0x1.71de3a556c734p-19, -0x1.c154f8ddc6c00p-73},
                                                {0x1.27e4fb7789f5cp-22, 0x1.cbbc05b4fa99ap-76},
                                                {0x1.ae64567f544e4p-26, -0x1.c062e06d1f209p-80},
                                                {0x1.1eed8eff8d898p-29, -0x1.2aec959e14c06p-83},
                                                {0x1.6124613a86d09p-33, 0x1.f28e0cc748ebep-87},
                                                {0x1.93974a8c07c9dp-37, 0x1.05d6f8a2efd1fp-92},
                                                {0x1.ae7f3e733b81fp-41, 0x1.1d8656b0ee8cbp-97},
                                                {0x1.ae7f3e733b81fp-45, 0x1.1d8656b0ee8cbp-101},
                                                {0x1.952c77030ad4ap-49, 0x1.ac981465ddc6cp-103},
                                                {0x1.6827863b97d97p-53, 0x1.eec01221a8b0bp-107},
                                                {0x1.2f49b46814157p-57, 0x1.2650f61dbdcb4p-112},
                                                {0x1.e542ba4020225p-62, 0x1.ea72b4afe3c2fp-120},
                                                {0x1.71b8ef6dcf572p-66, -0x1.d043ae40c4647p-120},
                                                {0x1.0ce396db7f853p-70, -0x1.aebcdbd20331cp-124},
                                                {0x1.761b41316381ap-75, -0x1.3423c7d91404fp-130},
                                                {0x1.f2cf01972f578p-80, -0x1.9ada5fcc1ab14p-135},
                                                {0x1.3f3ccdd165fa9p-84, -0x1.58ddadf344487p-139},
                                                {0x1.88e85fc6a4e5ap-89, -0x1.71c37ebd16540p-143},
                                                {0x1.d1ab1c2dccea3p-94, 0x1.054d0c78aea14p-149},
                                                {0x1.0a18a2635085dp-98, 0x1.b9e2e28e1aa54p-153},
                                                {0x1.259f98b4358adp-103, 0x1.eaf8c39dd9bc5p-157},
                                                {0x1.3932c5047d60ep-108, 0x1.832b7b530a627p-162},
                                                {0x1.434d2e783f5bcp-113, 0x1.0b87b91be9affp-167},
                                                {0x1.434d2e783f5bcp-118, 0x1.0b87b91be9affp-172}};
inline Pair polynomial(Pair square, int parity, bool alternating) {
    constexpr int last = 15;
    Pair value = reciprocalFactorials[2 * last + parity];
    if (alternating)
        value = {-value.hi, -value.lo};
    for (int i = last - 1; i >= 0; --i) {
        Pair coefficient = reciprocalFactorials[2 * i + parity];
        if (alternating && (i & 1))
            coefficient = {-coefficient.hi, -coefficient.lo};
        value = add(coefficient, mul(square, value));
    }
    return value;
}
} // namespace detail

inline double exp(double x) { return std::isnan(x) ? x : cr_exp(x); }

struct SineCosine {
    double sine, cosine;
};

inline SineCosine sineCosine(double x) {
    using namespace detail;
    if (!(std::abs(x) <= 16.))
        return {std::sin(x), std::cos(x)};
    if (x == 0.)
        return {x, 1.};
    constexpr Pair halfPi{0x1.921fb54442d18p+0, 0x1.1a62633145c07p-54};
    const int quadrant = int(std::floor(std::fma(x, 0x1.45f306dc9c883p-1, .5)));
    const Pair turns{-double(quadrant), 0.};
    Pair r = add({x, 0.}, mul(turns, {halfPi.hi, 0.}));
    r = add(r, mul(turns, {halfPi.lo, 0.}));
    r = add(r, mul(turns, {-0x1.f1976b7ed8fbcp-110, 0.}));
    const Pair square = mul(r, r);
    const double sine = mul(r, polynomial(square, 1, true)).hi;
    const double cosine = polynomial(square, 0, true).hi;
    switch ((quadrant % 4 + 4) % 4) {
    case 0:
        return {sine, cosine};
    case 1:
        return {cosine, -sine};
    case 2:
        return {-sine, -cosine};
    default:
        return {-cosine, sine};
    }
}
inline double sin(double x) { return sineCosine(x).sine; }
inline double cos(double x) { return sineCosine(x).cosine; }

inline SineCosine hyperbolicSineCosine(double x) {
    using namespace detail;
    if (!(std::abs(x) <= 16.))
        return {std::sinh(x), std::cosh(x)};
    if (x == 0.)
        return {x, 1.};
    double a = std::abs(x);
    int halves = 0;
    while (a > .125) {
        a *= .5;
        ++halves;
    }
    const Pair square = mul({a, 0.}, {a, 0.});
    Pair sine = mul({a, 0.}, polynomial(square, 1, false));
    Pair cosine = polynomial(square, 0, false);
    for (int i = 0; i < halves; ++i) {
        Pair product = mul(sine, cosine);
        Pair squared = mul(sine, sine);
        sine = {2 * product.hi, 2 * product.lo};
        cosine = add({1., 0.}, {2 * squared.hi, 2 * squared.lo});
    }
    return {std::copysign(sine.hi, x), cosine.hi};
}
inline double sinh(double x) { return hyperbolicSineCosine(x).sine; }
inline double cosh(double x) { return hyperbolicSineCosine(x).cosine; }

inline double tanh(double x) { return std::isnan(x) ? x : cr_tanh(x); }
} // namespace dewarper::fit_math
