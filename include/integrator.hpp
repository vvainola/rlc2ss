// MIT License
//
// Copyright (c) 2022 vvainola
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

// Implicit integration using backward euler / Tustin. Backward euler from
// boost odeint was used as an example

#pragma once

#include <Eigen/Core>
#include <Eigen/LU>
#include <cstdint>
#include <queue>
#include <unordered_map>

template <class state_vector_t,
          class jacobian_matrix_t,
          class input_matrix_t>
class Integrator {
  public:
    template <class InputVector>
    state_vector_t stepLinearBackwardEuler(state_vector_t const& x0, InputVector const& u, double dt);
    template <class InputVector>
    state_vector_t stepLinearTustin(state_vector_t const& x0, InputVector const& u, double dt);

    void updateSystem(jacobian_matrix_t const& jacobian, input_matrix_t const& B) {
        m_jacobian = jacobian;
        m_input_matrix = B;
        uint64_t hash = matrixHash(jacobian);
        uint64_t input_hash = matrixHash(B);
        hash ^= input_hash + 0x9e3779b97f4a7c15ULL + (hash << 6) + (hash >> 2);
        m_hash_low = static_cast<uint32_t>(hash);
        m_hash_high = static_cast<uint32_t>(hash >> 32);
        m_initialized = true;
    }

    void enableInverseMatrixCaching(bool enable) {
        m_caching_enabled = enable;
    }

    bool initialized() const {
        return m_initialized;
    }

  private:
    using MatrixHash = uint64_t;
    struct LinearStepCoefficients {
        jacobian_matrix_t state;
        input_matrix_t input;
    };

    template <class Matrix>
    MatrixHash matrixHash(Matrix const& matrix);

    jacobian_matrix_t m_jacobian;
    input_matrix_t m_input_matrix;

    std::unordered_map<MatrixHash, std::unordered_map<double, LinearStepCoefficients>> m_linear_euler_caches;
    std::unordered_map<MatrixHash, std::unordered_map<double, LinearStepCoefficients>> m_linear_tustin_caches;

    // DbgGui snapshots skip heap pointers and store numbers as doubles.
    // Split the active cache key so all 64 bits survive a restore.
    uint32_t m_hash_low = 0;
    uint32_t m_hash_high = 0;
    MatrixHash systemHash() const {
        return (MatrixHash{m_hash_high} << 32) | m_hash_low;
    }

    bool m_initialized = false;
    bool m_caching_enabled = false;
};

template <class state_vector_t,
          class jacobian_matrix_t,
          class input_matrix_t>
template <class InputVector>
inline state_vector_t Integrator<state_vector_t, jacobian_matrix_t, input_matrix_t>::stepLinearBackwardEuler(
    state_vector_t const& x0, InputVector const& u, double dt) {
    // Cache the complete discrete input matrix
    //
    //     Bd = inv(I - dt*A) * dt * B
    //
    // so each step only evaluates Ad*x + Bd*u.
    auto& cache = m_linear_euler_caches[systemHash()];
    if (!m_caching_enabled) {
        cache.clear();
    }

    auto it = cache.find(dt);
    if (it == cache.end()) {
        jacobian_matrix_t lhs_inv = (jacobian_matrix_t::Identity() - dt * m_jacobian).inverse();
        LinearStepCoefficients coeffs{
            .state = lhs_inv,
            .input = lhs_inv * (dt * m_input_matrix),
        };
        it = cache.emplace(dt, std::move(coeffs)).first;
    }

    LinearStepCoefficients const& coeffs = it->second;
    return coeffs.state * x0 + coeffs.input * u;
}

template <class state_vector_t,
          class jacobian_matrix_t,
          class input_matrix_t>
template <class InputVector>
inline state_vector_t Integrator<state_vector_t, jacobian_matrix_t, input_matrix_t>::stepLinearTustin(
    state_vector_t const& x0, InputVector const& u, double dt) {
    // Cache the complete discrete input matrix
    //
    //     Bd = inv(I - 0.5*dt*A) * dt * B
    //
    // so each step only evaluates Ad*x + Bd*u.
    auto& cache = m_linear_tustin_caches[systemHash()];
    if (!m_caching_enabled) {
        cache.clear();
    }

    auto it = cache.find(dt);
    if (it == cache.end()) {
        jacobian_matrix_t lhs_inv = (jacobian_matrix_t::Identity() - 0.5 * dt * m_jacobian).inverse();
        LinearStepCoefficients coeffs{
            .state = lhs_inv * (jacobian_matrix_t::Identity() + 0.5 * dt * m_jacobian),
            .input = lhs_inv * (dt * m_input_matrix),
        };
        it = cache.emplace(dt, std::move(coeffs)).first;
    }

    LinearStepCoefficients const& coeffs = it->second;
    return coeffs.state * x0 + coeffs.input * u;
}

template <class state_vector_t, class jacobian_matrix_t, class input_matrix_t>
template <class Matrix>
inline uint64_t Integrator<state_vector_t, jacobian_matrix_t, input_matrix_t>::matrixHash(Matrix const& matrix) {
    // Hash function for Eigen matrix and vector.
    // The code is from `hash_combine` function of the Boost library. See
    // http://www.boost.org/doc/libs/1_55_0/doc/html/hash/reference.html#boost.hash_combine .
    // https://wjngkoh.wordpress.com/2015/03/04/c-hash-function-for-eigen-matrix-and-vector/
    // Note that it is oblivious to the storage order of Eigen matrix (column- or
    // row-major). It will give you the same hash value for two different matrices if they
    // are the transpose of each other in different storage order.
    uint64_t seed = 0;
    for (int i = 0; i < matrix.size(); ++i) {
        auto elem = *(matrix.data() + i);
        seed ^= std::hash<typename Matrix::Scalar>()(elem) + 0x9e3779b9 + (seed << 6) + (seed >> 2);
    }
    return seed;
}
