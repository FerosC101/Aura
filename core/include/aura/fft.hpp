// Real FFT with NumPy semantics. Port of FFT.swift.
//
// forward() returns the same n/2 + 1 complex bins as np.fft.rfft, and
// inverse() is its exact inverse (np.fft.irfft). Built on pocketfft -- the
// library NumPy itself uses -- so the engine agrees with the Python reference
// by construction rather than by tolerance.
#pragma once

#include <memory>
#include <vector>

namespace aura {

class RealFFT {
public:
    explicit RealFFT(int n);
    ~RealFFT();
    RealFFT(const RealFFT &) = delete;
    RealFFT &operator=(const RealFFT &) = delete;

    int n() const { return n_; }
    int bins() const { return n_ / 2 + 1; }

    /// x (length n) -> re/im (length bins).
    void forward(const float *x, float *re, float *im);
    /// re/im (length bins) -> y (length n).
    void inverse(const float *re, const float *im, float *y);

    /// Smallest length >= minimum of the form {1,3,5,15} * 2^k.
    ///
    /// pocketfft takes any length, but the Swift engine had to use these
    /// (vDSP's constraint) and chose its frame sizes through this function.
    /// Keeping it means the C++ engine uses identical frame sizes, so its
    /// output can be compared with the Swift engine's one for one.
    static int supportedLength(int minimum);

private:
    int n_;
    std::vector<float> work_;   // halfcomplex scratch, allocated once
    struct Plan;
    std::unique_ptr<Plan> plan_;
};

}  // namespace aura
