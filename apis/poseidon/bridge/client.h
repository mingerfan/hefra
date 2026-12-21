#pragma once
// Only for trusted offline preparation and the in-process test client. Never
// include this header in a service implementation.
#include "profile.h"
#include <poseidon/keygenerator.h>
#include <istream>

namespace poseidon_bridge {
inline poseidon::SecretKey read_secret(const poseidon::PoseidonContext &ctx, std::istream &input) {
    // Signed bytes in coefficient order, not native EVK bytes or an RNG seed.
    const auto n = ctx.parameters_literal()->degree();
    const auto crt = ctx.crt_context();
    const auto &moduli = crt->key_context_data()->coeff_modulus();
    poseidon::SecretKey sk;
    sk.data().resize(ctx, crt->key_parms_id(), n * moduli.size());
    auto *words = sk.data().data();
    bool nonzero = false;
    for (size_t i = 0; i < n; ++i) {
        const int x = input.get();
        require(x == 0 || x == 1 || x == 255, "expected N ternary int8 coefficients on stdin");
        nonzero |= x != 0;
        for (size_t j = 0; j < moduli.size(); ++j)
            words[j * n + i] = x == 255 ? moduli[j].value() - 1 : x;
    }
    require(nonzero && input.peek() == std::char_traits<char>::eof(), "empty secret or trailing data");
    for (size_t j = 0; j < moduli.size(); ++j)
        poseidon::util::ntt_negacyclic_harvey(words + j * n, crt->small_ntt_tables()[j]);
    sk.parms_id() = crt->key_parms_id();
    return sk;
}
} // namespace poseidon_bridge
