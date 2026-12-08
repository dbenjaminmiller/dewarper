#include "../src/fit_math.hpp"
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <utility>
#include <vector>

namespace {
namespace reference {
using dewarper::fit_math::detail::add;
using dewarper::fit_math::detail::mul;
using dewarper::fit_math::detail::Pair;
using dewarper::fit_math::detail::reciprocalFactorials;
Pair div(Pair a, Pair b) {
    double q = a.hi / b.hi;
    Pair p = mul(b, {q, 0.});
    Pair r = add(a, {-p.hi, -p.lo});
    double e = (r.hi + r.lo) / b.hi;
    double h = q + e;
    return {h, e - (h - q)};
}
double exp(double x) {
    if (std::isnan(x))
        return x;
    if (x > 0x1.62e42fefa39efp+9)
        return std::numeric_limits<double>::infinity();
    if (x < -746.)
        return 0.;
    static constexpr Pair ln2 = {0x1.62e42fefa39efp-1, 0x1.abc9e3b39803fp-56};
    const int exponent = int(std::floor(std::fma(x, 0x1.71547652b82fep+0, .5)));
    const Pair reduced = add({x, 0.}, mul({-double(exponent), 0.}, ln2));
    Pair value = reciprocalFactorials[24];
    for (int i = 23; i >= 0; --i)
        value = add(reciprocalFactorials[i], mul(reduced, value));
    if (exponent <= -1022) {
        const Pair units{std::ldexp(value.hi, exponent + 1074),
                         std::ldexp(value.lo, exponent + 1074)};
        double integral = std::floor(units.hi);
        const Pair fraction = add(units, {-integral, 0.});
        const bool odd = integral - 2 * std::floor(integral * .5) != 0.;
        if (fraction.hi > .5 ||
            (fraction.hi == .5 && (fraction.lo > 0. || (fraction.lo == 0. && odd))))
            integral += 1.;
        else if (fraction.hi < -.5 ||
                 (fraction.hi == -.5 && (fraction.lo < 0. || (fraction.lo == 0. && odd))))
            integral -= 1.;
        return std::ldexp(integral, -1074);
    }
    return std::ldexp(value.hi, exponent);
}
double tanh(double x) {
    if (std::isnan(x))
        return x;
    if (std::abs(x) >= 20.)
        return std::copysign(1., x);
    if (x == 0.)
        return x;
    double a = std::abs(x);
    int halves = 0;
    while (a > .125) {
        a *= .5;
        ++halves;
    }
    Pair square = mul({a, 0.}, {a, 0.});
    Pair denominator{21., 0.};
    for (int odd = 19; odd >= 1; odd -= 2)
        denominator = add({double(odd), 0.}, div(square, denominator));
    Pair t = div({a, 0.}, denominator);
    for (int i = 0; i < halves; ++i)
        t = div({2 * t.hi, 2 * t.lo}, add({1., 0.}, mul(t, t)));
    return std::copysign(t.hi, x);
}
} // namespace reference

struct UnaryCase {
    double input, expected;
};
struct PairCase {
    double input, sine, cosine;
};
constexpr UnaryCase expCases[] = {
    {-0x1.0000000000000p+4, 0x1.e355bbaee85cbp-24},
    {-0x1.0000000000000p+3, 0x1.5fc21041027adp-12},
    {-0x1.0000000000000p+0, 0x1.78b56362cef38p-2},
    {-0x1.0000000000000p-2, 0x1.8ebef9eac820bp-1},
    {0x0.0p+0, 0x1.0000000000000p+0},
    {0x1.0000000000000p-2, 0x1.48b5e3c3e8186p+0},
    {0x1.0000000000000p+0, 0x1.5bf0a8b145769p+1},
    {0x1.0000000000000p+3, 0x1.749ea7d470c6ep+11},
    {0x1.0000000000000p+4, 0x1.0f2ebd0a80020p+23},
    {-0x1.628483c78f95fp+9, 0x0.87244b1e29bc1p-1022},
    {-0x1.627bb2667916ap+9, 0x0.90c7a288f64ffp-1022},
    {-0x1.632dafbfcba22p+9, 0x0.240a9d5866f8dp-1022},
    {-0x1.7480000000000p+9, 0x0.0000000000001p-1022},
    {-0x1.7500000000000p+9, 0x0.0p+0},
    {0x1.6280000000000p+9, 0x1.d422d2be5dc9bp+1022},
    {0x1.62e42fefa39efp+9, 0x1.fffffffffff2ap+1023},
    {-0x1.6232bdd7abcd3p+9, 0x0.ffffffffffe7cp-1022},
    {-0x1.6232bdd7abcd2p+9, 0x1.000000000007cp-1022},
    {-0x1.6232bdd7abcd1p+9, 0x1.000000000027cp-1022},
    {-0x1.74910d52d3053p+9, 0x0.0p+0},
    {-0x1.74910d52d3052p+9, 0x0.0p+0},
    {-0x1.74910d52d3051p+9, 0x0.0000000000001p-1022},
};

constexpr UnaryCase tanhCases[] = {
    {-0x1.4000000000000p+4, -0x1.0000000000000p+0},
    {-0x1.0000000000000p+4, -0x1.fffffffffff1cp-1},
    {-0x1.0000000000000p+0, -0x1.85efab514f394p-1},
    {-0x1.0000000000000p-3, -0x1.fd5992bc4b835p-4},
    {-0x0.0p+0, -0x0.0p+0},
    {0x0.0p+0, 0x0.0p+0},
    {0x1.0000000000000p-3, 0x1.fd5992bc4b835p-4},
    {0x1.0000000000000p+0, 0x1.85efab514f394p-1},
    {0x1.0000000000000p+4, 0x1.fffffffffff1cp-1},
    {0x1.4000000000000p+4, 0x1.0000000000000p+0},
    {0x1.0000000000000p-40, 0x1.0000000000000p-40},
    {-0x1.0000000000000p-40, -0x1.0000000000000p-40},
    {0x1.fffffffffffffp-4, 0x1.fd5992bc4b834p-4},
    {0x1.0000000000001p-3, 0x1.fd5992bc4b837p-4},
    {-0x1.2b77484621680p-7, -0x1.2b7525e77ad6fp-7},
    {-0x1.3b4ff29bde300p-7, -0x1.3b4d74d63d2b0p-7},
    {-0x1.3b4ff25c9a5c0p-7, -0x1.3b4d7496fad6fp-7},
    {0x1.593bd8ced3778p-4, 0x1.586b2796d5859p-4},
    {0x1.4afc6918e38d8p-4, 0x1.4a447670e695dp-4},
    {0x1.4afc7429e3680p-4, 0x1.4a44816f7b424p-4},
};

constexpr UnaryCase hardExpCases[] = {
    {0x1.0000000000000p-53, 0x1.0000000000001p+0},  {-0x1.8f80e06f3a04cp+4, 0x1.f80aafa92b498p-37},
    {-0x1.daf3afee51991p+2, 0x1.39c6240f78d70p-11}, {-0x1.07e05e6e03b83p-2, 0x1.8bb0d03b36f1cp-1},
    {-0x1.daf693d64fadap-4, 0x1.c7f14af0a08ebp-1},  {-0x1.a8f783d749a8fp-4, 0x1.cd8abd4de5c33p-1},
    {-0x1.40a990279c2c0p-6, 0x1.f613a44b93cdcp-1},  {-0x1.a2fefefd580dfp-13, 0x1.ffe5d0bb7eabfp-1},
    {-0x1.664716b68a409p-14, 0x1.fff4cde6a0bfbp-1}, {-0x1.0401ae48409b5p-28, 0x1.ffffffdf7fca3p-1},
    {-0x1.ff171507f8ba5p-30, 0x1.fffffff007475p-1}, {-0x1.85e60704a3a9cp-30, 0x1.fffffff3d0cfdp-1},
    {-0x1.4bd46601ae1efp-31, 0x1.fffffffad0ae7p-1}, {0x1.ffff7fffe0001p-36, 0x1.000000001ffffp+0},
    {0x1.8cd99fffb319cp-34, 0x1.0000000063367p+0},  {0x1.413f33fe6ce07p-31, 0x1.00000002827e7p+0},
    {0x1.f8e165f8388f7p-30, 0x1.00000007e3859p+0},  {0x1.282aae3169ee7p-20, 0x1.00001282ab8e7p+0},
    {0x1.e5ba92aa9b1efp-20, 0x1.00001e5baaf77p+0},  {0x1.6a4d1af9cc989p-8, 0x1.016b4df3299d7p+0},
    {0x1.aca7ae8da5a7bp+0, 0x1.557d4acd7e557p+2},
};
constexpr UnaryCase hardTanhCases[] = {
    {0x1.d12ed0af1a27fp-27, 0x1.d12ed0af1a27fp-27},
    {-0x1.d12ed0af1a27fp-27, -0x1.d12ed0af1a27fp-27},
    {0x1.ac343b179fec4p-3, 0x1.a612499c53078p-3},
    {-0x1.ac343b179fec4p-3, -0x1.a612499c53078p-3},
    {0x1.00764a988bf73p-2, 0x1.f676484c0703bp-3},
    {-0x1.00764a988bf73p-2, -0x1.f676484c0703bp-3},
    {0x1.17d1e8a63711fp-2, 0x1.110e96a6c2d96p-2},
    {-0x1.17d1e8a63711fp-2, -0x1.110e96a6c2d96p-2},
    {0x1.291c601a05276p-2, 0x1.210b7d0c03743p-2},
    {-0x1.291c601a05276p-2, -0x1.210b7d0c03743p-2},
    {0x1.36f33d51c264dp-2, 0x1.2dbb7b1c91363p-2},
    {-0x1.36f33d51c264dp-2, -0x1.2dbb7b1c91363p-2},
    {0x1.43eaea23649c3p-2, 0x1.39877ed028640p-2},
    {-0x1.43eaea23649c3p-2, -0x1.39877ed028640p-2},
    {0x1.d88d7550b2826p-2, 0x1.b9a3637366afdp-2},
    {-0x1.d88d7550b2826p-2, -0x1.b9a3637366afdp-2},
    {0x1.e611aa58ab608p-2, 0x1.c493dc899e4a5p-2},
    {-0x1.e611aa58ab608p-2, -0x1.c493dc899e4a5p-2},
    {0x1.01efe7ac8c15dp-1, 0x1.dc3fe1b524821p-2},
    {-0x1.01efe7ac8c15dp-1, -0x1.dc3fe1b524821p-2},
    {0x1.1005ec0bccabbp-1, 0x1.f20b1c8557decp-2},
    {-0x1.1005ec0bccabbp-1, -0x1.f20b1c8557decp-2},
    {0x1.33dfeb0fa4bfep-1, 0x1.1372f9ee76e99p-1},
    {-0x1.33dfeb0fa4bfep-1, -0x1.1372f9ee76e99p-1},
    {0x1.49f24ac5cac35p-1, 0x1.22c495ff06104p-1},
    {-0x1.49f24ac5cac35p-1, -0x1.22c495ff06104p-1},
};

constexpr PairCase trigCases[] = {
    {-0x1.0000000000000p+4, 0x1.26d02085f20f8p-2, -0x1.ea5257e962f74p-1},
    {-0x1.8000000000000p+2, 0x1.1e1f18ab0a2c0p-2, 0x1.eb9b7097822f5p-1},
    {-0x1.8000000000000p+0, -0x1.feb7a9b2c6d8bp-1, 0x1.21bd54fc5f9a7p-4},
    {-0x1.0000000000000p-3, -0x1.feaaeee86ee36p-4, 0x1.fc015527d5bd3p-1},
    {-0x0.0p+0, -0x0.0p+0, 0x1.0000000000000p+0},
    {0x0.0p+0, 0x0.0p+0, 0x1.0000000000000p+0},
    {0x1.0000000000000p-40, 0x1.0000000000000p-40, 0x1.0000000000000p+0},
    {0x1.0000000000000p-3, 0x1.feaaeee86ee36p-4, 0x1.fc015527d5bd3p-1},
    {0x1.3333333333333p-2, 0x1.2e9cd95baba33p-2, 0x1.e921dd42f09bap-1},
    {0x1.8000000000000p+0, 0x1.feb7a9b2c6d8bp-1, 0x1.21bd54fc5f9a7p-4},
    {0x1.8000000000000p+2, -0x1.1e1f18ab0a2c0p-2, 0x1.eb9b7097822f5p-1},
    {0x1.0000000000000p+4, -0x1.26d02085f20f8p-2, -0x1.ea5257e962f74p-1},
    {0x1.921fb54442d17p-1, 0x1.6a09e667f3bccp-1, 0x1.6a09e667f3bcdp-1},
    {0x1.921fb54442d18p-1, 0x1.6a09e667f3bccp-1, 0x1.6a09e667f3bcdp-1},
    {0x1.921fb54442d19p-1, 0x1.6a09e667f3bcdp-1, 0x1.6a09e667f3bccp-1},
    {0x1.921fb54442d17p+0, 0x1.0000000000000p+0, 0x1.469898cc51702p-52},
    {0x1.921fb54442d18p+0, 0x1.0000000000000p+0, 0x1.1a62633145c07p-54},
    {0x1.921fb54442d19p+0, 0x1.0000000000000p+0, -0x1.72cece675d1fdp-53},
    {0x1.921fb54442d17p+1, 0x1.469898cc51702p-51, -0x1.0000000000000p+0},
    {0x1.921fb54442d18p+1, 0x1.1a62633145c07p-53, -0x1.0000000000000p+0},
    {0x1.921fb54442d19p+1, -0x1.72cece675d1fdp-52, -0x1.0000000000000p+0},
    {0x1.2d97c7f3321d1p+2, -0x1.0000000000000p+0, -0x1.34f272993d141p-50},
    {0x1.2d97c7f3321d2p+2, -0x1.0000000000000p+0, -0x1.a79394c9e8a0ap-53},
    {0x1.2d97c7f3321d3p+2, -0x1.0000000000000p+0, 0x1.961b1acd85d7dp-51},
};

constexpr PairCase hyperbolicCases[] = {
    {-0x1.0000000000000p+4, -0x1.0f2ebd0a7ffe4p+22, 0x1.0f2ebd0a8005dp+22},
    {-0x1.8000000000000p+2, -0x1.936d22f67c805p+7, 0x1.936e67db9b919p+7},
    {-0x1.0000000000000p+0, -0x1.2cd9fc44eb982p+0, 0x1.8b07551d9f550p+0},
    {-0x1.0000000000000p-3, -0x1.00aaccd00d2f1p-3, 0x1.0200aac16db6fp+0},
    {-0x1.999999999999ap-5, -0x1.99c54bcf10dfbp-5, 0x1.0051efe3b1bc3p+0},
    {-0x0.0p+0, -0x0.0p+0, 0x1.0000000000000p+0},
    {0x0.0p+0, 0x0.0p+0, 0x1.0000000000000p+0},
    {0x1.0000000000000p-40, 0x1.0000000000000p-40, 0x1.0000000000000p+0},
    {0x1.999999999999ap-5, 0x1.99c54bcf10dfbp-5, 0x1.0051efe3b1bc3p+0},
    {0x1.0000000000000p-3, 0x1.00aaccd00d2f1p-3, 0x1.0200aac16db6fp+0},
    {0x1.0000000000000p+0, 0x1.2cd9fc44eb982p+0, 0x1.8b07551d9f550p+0},
    {0x1.8000000000000p+2, 0x1.936d22f67c805p+7, 0x1.936e67db9b919p+7},
    {0x1.0000000000000p+4, 0x1.0f2ebd0a7ffe4p+22, 0x1.0f2ebd0a8005dp+22},
    {0x1.fffffffffffffp-4, 0x1.00aaccd00d2f0p-3, 0x1.0200aac16db6fp+0},
    {0x1.0000000000001p-3, 0x1.00aaccd00d2f2p-3, 0x1.0200aac16db6fp+0},
};

std::uint64_t bits(double value) {
    std::uint64_t result;
    std::memcpy(&result, &value, sizeof(result));
    return result;
}
int checked = 0, failed = 0;
void check(const char *name, double input, double actual, double expected) {
    ++checked;
    if (bits(actual) == bits(expected))
        return;
    ++failed;
    std::cerr << name << '(' << std::hexfloat << input << "): got " << actual << ", expected "
              << expected << '\n';
}
void checkNaN(const char *name, double actual) {
    ++checked;
    if (std::isnan(actual))
        return;
    ++failed;
    std::cerr << name << ": expected NaN, got " << actual << '\n';
}

std::vector<double> aroundEdges(const std::vector<double> &edges) {
    const double inf = std::numeric_limits<double>::infinity(),
                 tiny = std::numeric_limits<double>::denorm_min();
    std::vector<double> result = {0., -0., inf, -inf, tiny, -tiny, 1e-300, -1e-300};
    for (const double edge : edges)
        for (const double sign : {1., -1.}) {
            result.push_back(sign * edge);
            result.push_back(std::nextafter(sign * edge, inf));
            result.push_back(std::nextafter(sign * edge, -inf));
        }
    return result;
}
const std::vector<double> expEdges = {0x1p-54,
                                      0x1p-52,
                                      0x1.62e42fefa39efp+9,
                                      0x1.62e42fefa39f0p+9,
                                      709.78,
                                      709.79,
                                      -0x1.6232bdd7abcd2p+9,
                                      -0x1.74910d52d3052p+9,
                                      -745.1,
                                      -745.2,
                                      -746.,
                                      -800.,
                                      1e10,
                                      0x1.71547652b82fep-1,
                                      0x1.62e42fefa39efp-2};
const std::vector<double> tanhEdges = {0x1p-26,
                                       0x1p-3,
                                       0x1p-2,
                                       0x1.d76c8b4395810p+1,
                                       0x1.30fc1931f09cap+4,
                                       19.,
                                       19.1,
                                       20.,
                                       20.5,
                                       1e10,
                                       0x1.27a0e7f47f0fap-4,
                                       0x1.a0112a16e9318p+1,
                                       0x1.a0bd10af4ac2bp+1,
                                       0x1.09cc2de69e78cp+2};

constexpr long randomArguments = 200000;
template <class Compare>
void compareUniform(std::mt19937_64 &random, double low, double high, Compare compare) {
    for (long i = 0; i < randomArguments; ++i)
        compare(low + (high - low) * (double(random() >> 11) * 0x1p-53));
}
template <class Compare>
void compareExponents(std::mt19937_64 &random, int lowest, int highest, Compare compare) {
    for (long i = 0; i < randomArguments; ++i) {
        const auto word = random();
        const int exponent = lowest + int((word >> 1) % std::uint64_t(highest - lowest + 1));
        const double mantissa = 1. + double(random() >> 12) * 0x1p-52;
        compare(std::ldexp(word & 1 ? -mantissa : mantissa, exponent));
    }
}
} // namespace

int main() {
    namespace fm = dewarper::fit_math;
    for (const auto &c : expCases) {
        check("exp", c.input, fm::exp(c.input), c.expected);
        check("reference exp", c.input, reference::exp(c.input), c.expected);
    }
    for (const auto &c : tanhCases) {
        check("tanh", c.input, fm::tanh(c.input), c.expected);
        check("reference tanh", c.input, reference::tanh(c.input), c.expected);
    }
    for (const auto &c : hardExpCases)
        check("exp, hard to round", c.input, fm::exp(c.input), c.expected);
    for (const auto &c : hardTanhCases)
        check("tanh, hard to round", c.input, fm::tanh(c.input), c.expected);
    const double quiet = std::numeric_limits<double>::quiet_NaN();
    for (const double x : aroundEdges(expEdges))
        check("exp against the reference", x, fm::exp(x), reference::exp(x));
    for (const double x : aroundEdges(tanhEdges))
        check("tanh against the reference", x, fm::tanh(x), reference::tanh(x));
    for (const double nan : {quiet, -quiet, std::numeric_limits<double>::signaling_NaN()}) {
        check("exp of a NaN", nan, fm::exp(nan), nan);
        check("tanh of a NaN", nan, fm::tanh(nan), nan);
    }
    {
        long compared = 0, differing = 0;
        const auto compare = [&](const char *name, double (*actual)(double),
                                 double (*expected)(double)) {
            return [=, &compared, &differing](double x) {
                ++compared;
                const double a = actual(x), b = expected(x);
                if (bits(a) == bits(b))
                    return;
                if (++differing <= 10)
                    std::cerr << name << '(' << std::hexfloat << x << "): got " << a
                              << ", the reference " << b << '\n';
            };
        };
        const auto compareExp = compare("exp", fm::exp, reference::exp);
        const auto compareTanh = compare("tanh", fm::tanh, reference::tanh);
        std::mt19937_64 random(20261020);
        for (const auto &[low, high] : std::vector<std::pair<double, double>>{
                 {-1e-6, 1e-6}, {-.7, .7}, {-10., 10.}, {-745.2, 710.}, {-745.2, -708.}})
            compareUniform(random, low, high, compareExp);
        compareExponents(random, -1074, 9, compareExp);
        for (const auto &[low, high] : std::vector<std::pair<double, double>>{
                 {-1e-6, 1e-6}, {-.125, .125}, {-.25, .25}, {-.6, .6}, {-4., 4.}, {-25., 25.}})
            compareUniform(random, low, high, compareTanh);
        compareExponents(random, -1074, 5, compareTanh);
        checked += compared;
        failed += differing;
        std::cout << compared << " random arguments compared with the reference, " << differing
                  << " differing\n";
    }
    for (const auto &c : trigCases) {
        const auto result = fm::sineCosine(c.input);
        check("sin", c.input, result.sine, c.sine);
        check("cos", c.input, result.cosine, c.cosine);
        check("sin wrapper", c.input, fm::sin(c.input), result.sine);
        check("cos wrapper", c.input, fm::cos(c.input), result.cosine);
    }
    for (const auto &c : hyperbolicCases) {
        const auto result = fm::hyperbolicSineCosine(c.input);
        check("sinh", c.input, result.sine, c.sine);
        check("cosh", c.input, result.cosine, c.cosine);
        check("sinh wrapper", c.input, fm::sinh(c.input), result.sine);
        check("cosh wrapper", c.input, fm::cosh(c.input), result.cosine);
    }
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double tiny = std::numeric_limits<double>::denorm_min();
    const double largest = std::numeric_limits<double>::max();
    check("exp", inf, fm::exp(inf), inf);
    check("exp", -inf, fm::exp(-inf), 0.);
    check("exp", -0., fm::exp(-0.), 1.);
    checkNaN("exp(NaN)", fm::exp(nan));
    check("tanh", inf, fm::tanh(inf), 1.);
    check("tanh", -inf, fm::tanh(-inf), -1.);
    checkNaN("tanh(NaN)", fm::tanh(nan));
    checkNaN("sin(inf)", fm::sin(inf));
    checkNaN("cos(inf)", fm::cos(inf));
    checkNaN("sin(NaN)", fm::sin(nan));
    checkNaN("cos(NaN)", fm::cos(nan));
    check("sinh", inf, fm::sinh(inf), inf);
    check("sinh", -inf, fm::sinh(-inf), -inf);
    check("cosh", inf, fm::cosh(inf), inf);
    check("cosh", -inf, fm::cosh(-inf), inf);
    checkNaN("sinh(NaN)", fm::sinh(nan));
    checkNaN("cosh(NaN)", fm::cosh(nan));
    check("hypot(3,y)", 4., fm::hypot(3., 4.), 5.);
    check("hypot(-0,y)", -0., fm::hypot(-0., -0.), 0.);
    check("hypot(tiny,y)", tiny, fm::hypot(tiny, tiny), tiny);
    check("hypot(largest,y)", 0., fm::hypot(largest, 0.), largest);
    check("hypot(largest,y)", largest, fm::hypot(largest, largest), inf);
    check("hypot(inf,y)", nan, fm::hypot(inf, nan), inf);
    checkNaN("hypot(NaN,1)", fm::hypot(nan, 1.));
    std::cout << (checked - failed) << '/' << checked << " fit-math checks passed\n";
    return failed ? 1 : 0;
}
