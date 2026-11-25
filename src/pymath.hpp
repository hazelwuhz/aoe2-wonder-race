#pragma once
// CPython 3.13 random.Random (MT19937) and math.hypot / round.
// random() is genrand_res53, not getrandbits(53)/2**53.
// math.hypot is CPython's vector_norm (fma-based), not std::hypot.

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace aoe {

inline double py_pi() { return 0x1.921fb54442d18p+1; }

inline int py_trunc(double v) { return static_cast<int>(v); }

inline int py_floordiv(int a, int b) {
    int q = a / b;
    int r = a % b;
    if (r != 0 && ((a < 0) != (b < 0))) --q;
    return q;
}

inline int py_cell(double v, int grid) { return py_floordiv(py_trunc(v), grid); }

// Python round() half to even (float.__round__ with no ndigits).
inline double py_round_half_even(double x) {
    double rounded = std::round(x);  // half away from zero
    if (std::fabs(x - rounded) == 0.5) rounded = 2.0 * std::round(x / 2.0);
    return rounded;
}

inline long long py_round_int(double x) { return static_cast<long long>(py_round_half_even(x)); }

inline double py_mod(double x, double y) { return x - y * std::floor(x / y); }

struct DL {
    double hi, lo;
};

inline DL dl_fast_sum(double a, double b) {
    double x = a + b;
    double y = (a - x) + b;
    return {x, y};
}

inline DL dl_mul(double x, double y) {
    double z = x * y;
    double zz = std::fma(x, y, -z);
    return {z, zz};
}

// CPython Modules/mathmodule.c vector_norm (math.hypot).
inline double vector_norm(int n, double* vec, double maxv, int found_nan) {
    if (std::isinf(maxv)) return maxv;
    if (found_nan) return std::numeric_limits<double>::quiet_NaN();
    if (maxv == 0.0 || n <= 1) return maxv;
    int max_e = 0;
    std::frexp(maxv, &max_e);
    if (max_e < -1023) {
        for (int i = 0; i < n; ++i) vec[i] /= std::numeric_limits<double>::min();
        return std::numeric_limits<double>::min() *
               vector_norm(n, vec, maxv / std::numeric_limits<double>::min(), found_nan);
    }
    double scale = std::ldexp(1.0, -max_e);
    double csum = 1.0, frac1 = 0.0, frac2 = 0.0;
    for (int i = 0; i < n; ++i) {
        double x = vec[i] * scale;
        DL pr = dl_mul(x, x);
        DL sm = dl_fast_sum(csum, pr.hi);
        csum = sm.hi;
        frac1 += pr.lo;
        frac2 += sm.lo;
    }
    double h = std::sqrt(csum - 1.0 + (frac1 + frac2));
    DL pr = dl_mul(-h, h);
    DL sm = dl_fast_sum(csum, pr.hi);
    csum = sm.hi;
    frac1 += pr.lo;
    frac2 += sm.lo;
    double x = csum - 1.0 + (frac1 + frac2);
    h += x / (2.0 * h);
    return h / scale;
}

inline double py_hypot(double dx, double dy) {
    double c[2] = {std::fabs(dx), std::fabs(dy)};
    double m = c[0] > c[1] ? c[0] : c[1];
    return vector_norm(2, c, m, 0);
}

inline double py_sqrt_sumsq(double dx, double dy) { return std::sqrt(dx * dx + dy * dy); }

class PyRandom {
public:
    PyRandom() { seed(0); }
    explicit PyRandom(long long s) { seed(s); }

    void seed(long long s) {
        has_gauss_ = false;
        unsigned long long n;
        if (s < 0) {
            if (s == LLONG_MIN) n = 1ull << 63;
            else n = static_cast<unsigned long long>(-s);
        } else {
            n = static_cast<unsigned long long>(s);
        }
        if (n == 0) {
            uint32_t key = 0;
            init_by_array(&key, 1);
            return;
        }
        int bits = 64 - __builtin_clzll(n);
        size_t keyused = static_cast<size_t>((bits - 1) / 32 + 1);
        uint32_t key[3] = {0, 0, 0};
        key[0] = static_cast<uint32_t>(n & 0xffffffffu);
        if (keyused > 1) key[1] = static_cast<uint32_t>(n >> 32);
        init_by_array(key, keyused);
    }

    uint32_t genrand_uint32() {
        uint32_t y;
        static const uint32_t mag01[2] = {0x0u, 0x9908b0dfu};
        if (index_ >= N) {
            int kk;
            for (kk = 0; kk < N - M; ++kk) {
                y = (mt_[kk] & 0x80000000u) | (mt_[kk + 1] & 0x7fffffffu);
                mt_[kk] = mt_[kk + M] ^ (y >> 1) ^ mag01[y & 1u];
            }
            for (; kk < N - 1; ++kk) {
                y = (mt_[kk] & 0x80000000u) | (mt_[kk + 1] & 0x7fffffffu);
                mt_[kk] = mt_[kk + (M - N)] ^ (y >> 1) ^ mag01[y & 1u];
            }
            y = (mt_[N - 1] & 0x80000000u) | (mt_[0] & 0x7fffffffu);
            mt_[N - 1] = mt_[M - 1] ^ (y >> 1) ^ mag01[y & 1u];
            index_ = 0;
        }
        y = mt_[index_++];
        y ^= (y >> 11);
        y ^= (y << 7) & 0x9d2c5680u;
        y ^= (y << 15) & 0xefc60000u;
        y ^= (y >> 18);
        return y;
    }

    // genrand_res53
    double random() {
        uint32_t a = genrand_uint32() >> 5;
        uint32_t b = genrand_uint32() >> 6;
        return (a * 67108864.0 + b) * (1.0 / 9007199254740992.0);
    }

    uint64_t getrandbits(int k) {
        if (k < 0) throw std::invalid_argument("getrandbits");
        if (k == 0) return 0;
        if (k <= 32) return genrand_uint32() >> (32 - k);
        if (k > 64) throw std::invalid_argument("getrandbits>64");
        uint32_t lo = genrand_uint32();
        int k2 = k - 32;
        uint32_t hi = genrand_uint32();
        if (k2 < 32) hi >>= (32 - k2);
        return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
    }

    uint64_t randbelow(uint64_t n) {
        if (n == 0) throw std::invalid_argument("randbelow");
        int k = 64 - __builtin_clzll(n);
        uint64_t r = getrandbits(k);
        while (r >= n) r = getrandbits(k);
        return r;
    }

    long long randrange(long long start, long long stop) {
        long long width = stop - start;
        if (width <= 0) throw std::invalid_argument("randrange");
        return start + static_cast<long long>(randbelow(static_cast<uint64_t>(width)));
    }

    long long randint(long long a, long long b) { return randrange(a, b + 1); }

    double uniform(double a, double b) { return a + (b - a) * random(); }

    // CPython random.Random.gauss: Box-Muller, second sample cached.
    // TWOPI is math.tau, which is 2 * math.pi on this build.
    double gauss(double mu, double sigma) {
        double z;
        if (has_gauss_) {
            z = gauss_next_;
            has_gauss_ = false;
        } else {
            double x2pi = random() * (py_pi() * 2.0);
            double g2rad = std::sqrt(-2.0 * std::log(1.0 - random()));
            z = std::cos(x2pi) * g2rad;
            gauss_next_ = std::sin(x2pi) * g2rad;
            has_gauss_ = true;
        }
        return mu + z * sigma;
    }

    template <class T>
    void shuffle(std::vector<T>& x) {
        for (int i = static_cast<int>(x.size()) - 1; i >= 1; --i) {
            int j = static_cast<int>(randbelow(static_cast<uint64_t>(i + 1)));
            std::swap(x[i], x[j]);
        }
    }

private:
    static constexpr int N = 624;
    static constexpr int M = 397;
    uint32_t mt_[N]{};
    int index_ = N;
    bool has_gauss_ = false;
    double gauss_next_ = 0;

    void init_genrand(uint32_t s) {
        mt_[0] = s;
        for (int mti = 1; mti < N; ++mti) {
            mt_[mti] = 1812433253u * (mt_[mti - 1] ^ (mt_[mti - 1] >> 30)) + static_cast<uint32_t>(mti);
        }
        index_ = N;
    }

    void init_by_array(uint32_t* init_key, size_t key_length) {
        init_genrand(19650218u);
        size_t i = 1, j = 0;
        size_t k = (N > key_length ? N : key_length);
        for (; k; --k) {
            mt_[i] = (mt_[i] ^ ((mt_[i - 1] ^ (mt_[i - 1] >> 30)) * 1664525u)) + init_key[j] +
                     static_cast<uint32_t>(j);
            ++i;
            ++j;
            if (i >= N) {
                mt_[0] = mt_[N - 1];
                i = 1;
            }
            if (j >= key_length) j = 0;
        }
        for (k = N - 1; k; --k) {
            mt_[i] = (mt_[i] ^ ((mt_[i - 1] ^ (mt_[i - 1] >> 30)) * 1566083941u)) - static_cast<uint32_t>(i);
            ++i;
            if (i >= N) {
                mt_[0] = mt_[N - 1];
                i = 1;
            }
        }
        mt_[0] = 0x80000000u;
    }
};

}  // namespace aoe
