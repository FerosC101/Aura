// Port of FFTTests.swift.
#include <cmath>
#include <random>
#include <vector>

#include "aura/fft.hpp"
#include "check.hpp"

using aura::RealFFT;

// The FFT must agree with a textbook DFT, or every feature ported from NumPy
// silently means something different.
TEST(fft_matches_naive_dft) {
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> u(-1, 1);
    for (int n : {64, 960, 1920, 400}) {
        RealFFT fft(n);
        std::vector<float> x(n), re(fft.bins()), im(fft.bins());
        for (auto &v : x) v = u(rng);
        fft.forward(x.data(), re.data(), im.data());
        for (int k : {0, 1, 7, n / 4, n / 2}) {
            double sr = 0, si = 0;
            for (int t = 0; t < n; ++t) {
                const double a = -2.0 * M_PI * double(k) * double(t) / double(n);
                sr += x[t] * std::cos(a);
                si += x[t] * std::sin(a);
            }
            const double tol = 1e-2 * std::sqrt(double(n));
            CHECK_NEAR(re[k], sr, tol);
            CHECK_NEAR(im[k], si, tol);
        }
    }
}

TEST(fft_round_trip) {
    RealFFT fft(960);
    std::vector<float> x(960), re(fft.bins()), im(fft.bins()), y(960);
    for (int i = 0; i < 960; ++i) x[i] = float(std::sin(i * 0.37)) + 0.3f;
    fft.forward(x.data(), re.data(), im.data());
    fft.inverse(re.data(), im.data(), y.data());
    float worst = 0;
    for (int i = 0; i < 960; ++i) worst = std::max(worst, std::abs(x[i] - y[i]));
    CHECK(worst < 1e-4f);
}

TEST(fft_supported_lengths) {
    CHECK(RealFFT::supportedLength(1920) == 1920);
    CHECK(RealFFT::supportedLength(1921) == 2048);
    CHECK(RealFFT::supportedLength(400) == 480);
}
