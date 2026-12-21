#include "network.h"
#ifndef CAPTURE_ONLY
#include "session.h"
#endif

namespace {
void check_logits(const BaselineSession &s, const CT &out, const ApplicationNetworkFixture &image, int id) {
    const auto &plain = image.reference_logits;
    auto slots = s.replay.decoded_after_timing(out);
    ensure(plain.size() == 10 && slots.size() >= 10, "wrong output size");
    int pred = 0;
    double worst = 0, imag = 0;
    std::cout << "LOGITS image=" << id;
    for (int i = 0; i < 10; ++i) {
        const auto z = slots[i];
        ensure(std::isfinite(z.real()) && std::isfinite(z.imag()) && std::isfinite(plain[i]), "non-finite logit");
        std::cout << ' ' << z.real();
        if (z.real() > slots[pred].real()) pred = i;
        worst = std::max(worst, std::abs(z.real()-plain[i]));
        imag = std::max(imag, std::abs(z.imag()));
    }
    auto best = std::max_element(plain.begin(), plain.end()) - plain.begin();
    std::cout << "\nPLAIN image=" << id;
    for (auto p : plain) std::cout << ' ' << p;
    std::cout << "\nCHECK image=" << id << " label=" << image.true_label << " prediction=" << pred
              << " plain_prediction=" << best << " max_logit_error=" << worst << " max_imag=" << imag << std::endl;
    ensure(worst <= .1 && imag <= .1 && pred == best, "ResNet20 failed the ten-logit check");
}

void print_profile(const Network &net) {
    auto port = [](const GpuCiphertextMeta &m) {
        ensure(m.degree == degree && m.component_count == 2 && m.is_ntt_form && m.p_count == 0,
               "unexpected ciphertext type");
        std::cout << ' ' << m.q_count << ':' << std::hexfloat << m.scale << std::defaultfloat;
    };
    for (auto &layer : net.layers) {
        std::cout << "PORTS " << layer.kind << ' ' << layer.index;
        for (auto &m : layer.inputs) port(m);
        std::cout << " ->";
        port(layer.output);
        std::cout << '\n';
    }
}
} // namespace

int main(int argc, char **argv) try {
    const auto start = Clock::now();
    ensure(argc >= 3 && std::string(argv[1]) == "--research", "usage: run --research FIXTURE MODEL PLAN ORDINAL SHA256 REPEATS");
    std::string mode = "--unsafe-performance-only", profile = "q50-fixed45", dataset = "grid";
#ifdef HEFRA_R20_SUPEROPT
    // Our runner controls graph capture, not the application's whole-net switch.
    setenv("POSEIDON_S2C_CUDA_GRAPH", "0", 1);
    poseidon::benchmark::s2c_first::apply_default_optimizations();
    poseidon::gpu::reload_opt_flags();
#endif
    configure_resnet20_levels(mode);
    ReluFixture relu(argv[2]);
#ifdef HEFRA_R20_SUPEROPT
    ensure(entry_q == 24 && chain_total_q == 43 && relu.p.size() == 22 && conv_merged_masks,
           "expected the Q43/P22 Superopt fixture");
#else
    ensure(entry_q == 30 && removed_q_prime == 8 && conv_merged_masks, "expected the Q49 merged-mask chain");
#endif
    const auto image = load_application_network_fixture(0);
    std::cout << "SETUP load_weights_input_reference_ms=" << elapsed(start) << std::endl;
    auto phase = Clock::now();
    char *args[]{argv[0], mode.data(), profile.data(), dataset.data(), argv[2]};
    return run_bootstrap_baseline(5, args, [&](const BaselineMetadata &m) {
        check_continuation_metadata(m, relu);
        std::cout << "SETUP cpu_context_ms=" << elapsed(phase) << std::endl;
        phase = Clock::now();
    }, {}, nullptr, true, [&](const BaselineSession &s) {
        sync_gpu();
        std::cout << "SETUP pool_initial_keys_upload_ms=" << elapsed(phase) << std::endl;
        Network net(s, relu, image);
        sync_gpu();
        std::cout << "SETUP context_keys_plans_ms=" << elapsed(start) << std::endl;
        const auto capture = Clock::now();
        auto warm = net.forward({}, true);
        sync_gpu();
        std::cout << "SETUP capture_and_first_forward_ms=" << elapsed(capture) << std::endl;
        print_profile(net);
        check_logits(s, warm, image, 0);
        warm = CT{};
#ifndef CAPTURE_ONLY
        // For a new fixture the client can export and approve a matching
        // model after seeing PORTS, without regenerating the test keys.
        if (argc == 4 && std::string(argv[3]) == "--approval-stdin") {
            std::cout << "Waiting for trusted MODEL PLAN ORDINAL SHA256 REPEATS" << std::endl;
            std::array<std::string, 5> spec;
            for (auto &field : spec) ensure(bool(std::cin >> field), "expected approved test arguments");
            char *live[]{argv[0], argv[1], argv[2], spec[0].data(), spec[1].data(), spec[2].data(),
                         spec[3].data(), spec[4].data()};
            run_comparison(net, s, image, std::size(live), live);
        } else {
            run_comparison(net, s, image, argc, argv);
        }
#endif
        return 0;
    });
} catch (const std::exception &e) {
    std::cerr << "FAIL " << e.what() << '\n';
    return 1;
}
