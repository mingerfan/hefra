#pragma once
#include <poseidon/poseidon_context.h>

#include <bit>
#include <cstdint>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace poseidon_bridge {

inline void require(bool ok, const char *why) {
    if (!ok) throw std::invalid_argument(why);
}

// Use the same literal on both sides. The literal's default scale is not
// substituted for the binary64 scales carried by the individual ports.
inline poseidon::ParametersLiteral profile(uint32_t n, const uint32_t *q, uint32_t nq,
                                            const uint32_t *p, uint32_t np) {
    require(std::has_single_bit(n) && n >= 4096 && n <= 65536, "unsupported ring degree");
    require(q && nq && nq <= 64 && (!np || (p && np >= 2 && np < nq && np <= 32)),
            "expected Q, and either no P or a HYBRID profile");
    std::set<uint32_t> seen;
    auto moduli = [&](const uint32_t *base, uint32_t count) {
        std::vector<poseidon::Modulus> result;
        for (uint32_t i = 0; i < count; ++i) {
            auto value = base[i];
            require(value > 2 && value % (2 * n) == 1 && seen.insert(value).second,
                    "invalid or duplicate modulus");
            result.emplace_back(value);
            require(result.back().is_prime(), "nonprime modulus");
        }
        return result;
    };
    const uint32_t log_n = std::countr_zero(n);
    return {CKKS, log_n, log_n - 1, 40, 64, 0, 0, moduli(q, nq), moduli(p, np),
            poseidon::sec_level_type::none};
}

// Reject a different context BEFORE invoking the native key deserializer.
// Poseidon's key_parms_id hashes Q concatenated with P, not the split point.
inline std::string key_prefix(const poseidon::ParametersLiteral &literal, bool relin = false) {
    std::string header = relin ? "HFR-POSEIDON-RELIN-STANDARD-1 " : "HFR-POSEIDON-GALOIS-STANDARD-1 ";
    header += std::to_string(literal.degree());
    for (const auto *base : {&literal.q(), &literal.p()}) {
        header += " /";
        for (const auto &prime : *base) header += " " + std::to_string(prime.value());
    }
    return header + "\n";
}

} // namespace poseidon_bridge
