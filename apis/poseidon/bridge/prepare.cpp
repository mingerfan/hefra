// Trusted client only; this translation unit is not linked into the service.
#include "client.h"

#include <charconv>
#include <fstream>
#include <iostream>
#include <string_view>

namespace {
using namespace poseidon_bridge;

template <class T> std::vector<T> parse_csv(std::string_view input) {
    std::vector<T> result;
    for (;;) {
        T number;
        auto [end, ec] = std::from_chars(input.begin(), input.end(), number);
        require(ec == std::errc{}, "invalid number");
        result.push_back(number);
        if (end == input.end()) return result;
        require(*end == ',', "expected comma");
        input.remove_prefix(end + 1 - input.begin());
    }
}

} // namespace

int main(int argc, char **argv) try {
    require(argc == 6, "usage: prepare N Q_csv P_csv signed_steps_csv|relin OUTPUT < secret.i8");
    const auto ns = parse_csv<uint32_t>(argv[1]);
    const auto q = parse_csv<uint32_t>(argv[2]), p = parse_csv<uint32_t>(argv[3]);
    const bool relin = std::string_view(argv[4]) == "relin";
    const auto steps = relin ? std::vector<int>{} : parse_csv<int>(argv[4]);
    require(ns.size() == 1 && q.size() <= 64 && p.size() <= 32, "invalid profile");
    const auto n = ns.front();
    const poseidon::PoseidonContext ctx(profile(n, q.data(), q.size(), p.data(), p.size()));
    for (int step : steps)
        require(step && step > -int(n / 2) && step < int(n / 2), "invalid signed rotation step");
    poseidon::KeyGenerator generator(ctx, read_secret(ctx, std::cin));
    poseidon::GaloisKeys keys;
    poseidon::RelinKeys relin_keys;
    if (relin) generator.create_relin_keys(relin_keys);
    else generator.create_galois_keys(steps, keys);
    std::ofstream out;
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.open(argv[5], std::ios::binary);
    out << key_prefix(*ctx.parameters_literal(), relin);
    if (relin) relin_keys.save(out, poseidon::compr_mode_type::none);
    else keys.save(out, poseidon::compr_mode_type::none);
    out.close();
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
