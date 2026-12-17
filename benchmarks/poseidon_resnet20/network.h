#pragma once
// Reuse the upstream S2C-first application primitives and its per-level key
// setup (Poseidon b3754929 or FHE_GPU_Agent be4bc9f/gpu_api).
// We do NOT call ContinuousNetwork::run or use its trace/RuntimePlan path.
#define POSEIDON_S2C_FIRST_RESNET20_LIBRARY
#define POSEIDON_S2C_FIRST_ENABLE_TIMING
#include <bootstrap_network_precision.cpp>
#ifdef HEFRA_R20_SUPEROPT
#include <default_optimizations.h>
#endif
#include <bit>
#include <chrono>
#include <iomanip>

namespace {
namespace np = network_probe;
namespace app = poseidon::benchmark::resnet20_gpu::core;
using Clock = std::chrono::steady_clock;
using Patches = std::vector<std::shared_ptr<CT>>;
using Conv = np::Runtime;
constexpr unsigned degree = 65536;
constexpr unsigned input_count = 27;
static_assert(sizeof(GpuWord) == 4);

void ensure(bool ok, const char *what) {
    if (!ok) throw std::runtime_error(what);
}
double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
void sync_gpu() { gpu_check_cuda(cudaDeviceSynchronize(), "finish research benchmark work"); }

struct Shape { int h, c, k; };
Shape shape(int group) { return {32 >> group, 16 << group, 1 << group}; }

struct Layer {
    std::string kind;
    int index;
    std::vector<GpuCiphertextMeta> inputs;
    GpuCiphertextMeta output;
};

// Single-device Q49 or Q43, degree-22 S2C-first Boot. Each layer consumes and
// produces actual ciphertexts. Plaintexts/keys are prepared once, not the
// activations. Only the trusted test client below encrypts and decrypts.
class Network {
    const BaselineSession &s;
    const ReluFixture &relu;
    const ApplicationNetworkFixture &model;
    np::FixedDnum2ApplicationKeys keys;
    std::unique_ptr<np::ContinuousBootstrap> boot;
    GpuGaloisKeysData empty;
    Conv stem, add, head;
    std::array<std::unique_ptr<Conv>, 18> conv;
    std::array<std::unique_ptr<Conv>, 9> shortcut;

    np::Tensor tensor(CT x, Shape a) {
        return np::tensor_from_device(s.metadata, std::move(x), a.h, a.h, a.c, a.k, empty, s.eval);
    }
    static CT take(np::Tensor tensor) {
        ensure(tensor.packs.size() == 1 && tensor.packs[0].gpu, "expected a single encrypted activation");
        return std::move(*tensor.packs[0].gpu);
    }
    template<class F> CT prepared(Conv &runtime, bool capture, F fn) {
        if (capture) runtime.begin_prepared_capture(); else runtime.begin_prepared_replay();
        auto y = fn();
        if (capture) runtime.finish_prepared_capture(); else runtime.finish_prepared_replay();
        return y;
    }
    CT initial(Conv &runtime, const ApplicationNetworkFixture &image, bool capture) {
        return prepared(runtime, capture, [&] {
            const auto &layer = model.stem;
            return take(app::encrypted_stem_conv2d_bn(image.image, 32, 32, 3, 16, 1, 3, 3,
                        layer.weights, layer.bn_scale, layer.bn_bias, runtime));
        });
    }

public:
    std::vector<Layer> layers;
    Patches first_input;
    Network(const BaselineSession &session, const ReluFixture &r, const ApplicationNetworkFixture &f)
        : s(session), relu(r), model(f), keys(s), stem(s.metadata, &s.eval, &empty, s.encrypt_application_input),
          add(s.metadata, &s.eval, &empty), head(s.metadata, &s.eval, &empty, Conv::InputEncryptor{},
              [this](size_t q) { return keys.rotation_backend(q); }) {
        auto start = Clock::now();
        np::ContinuousGraphPlans plans(s.metadata, f);
        ensure(plans.steps().size() == 109 && f.blocks.size() == 9, "wrong rotation plan or topology");
        std::cout << "SETUP graph_planning_ms=" << elapsed(start) << std::endl;
        start = Clock::now();
        keys.prepare(plans.rotations, r);
        sync_gpu();
        std::cout << "SETUP application_keys_upload_ms=" << elapsed(start) << std::endl;
        start = Clock::now();
        boot = std::make_unique<np::ContinuousBootstrap>(s);
        sync_gpu();
        std::cout << "SETUP bootstrap_profile_keys_upload_ms=" << elapsed(start) << std::endl;
        ensure(boot->library_boot() && boot->implementation() == "library_degree22_k12_h32", "wrong Boot profile");
        auto resolve = [this](size_t q) { return keys.rotation_backend(q); };
        for (auto &c : conv) {
            c = std::make_unique<Conv>(s.metadata, &s.eval, &empty, Conv::InputEncryptor{}, resolve);
            c->plain_batch_enabled = true;
        }
        for (int i = 0; i < 9; ++i) {
            ensure(f.blocks[i].option_a_shortcut == (i == 3 || i == 6), "wrong ResNet transition");
            if (f.blocks[i].option_a_shortcut)
                shortcut[i] = std::make_unique<Conv>(s.metadata, &s.eval, &empty, Conv::InputEncryptor{}, resolve);
        }
        auto relin = [this](const CT &x, CT &out) { keys.relinearize(x, out); };
#ifdef HEFRA_R20_SUPEROPT
        stem.plain_batch_enabled = head.plain_batch_enabled = true;
        for (auto &c : shortcut) if (c) c->plain_batch_enabled = true;
        s.replay.set_relinearize_callback(relin,
            [this](const CT &x, CT &out) { keys.relinearize_rescale_x2(x, out); },
            [this](const CT &x, CT &out, bool twice) { keys.relinearize_rescale_x1(x, out, twice); },
            [this](const CT &x, const CT &y, uint32_t drop, CT &a, CT &b) {
                return keys.relinearize_rescale_pair(x, y, drop, a, b);
            });
#else
        s.replay.set_relinearize_callback(relin);
#endif
    }
    ~Network() { s.replay.clear_relinearize_callback(); }
    const auto &context() const { return s.metadata.ctx; }

    // Capture another image independently. The only reusable inputs are the
    // 27 encrypted patches. Never substitute an image index for a VM edge.
    Patches encrypt(const ApplicationNetworkFixture &image) {
        Conv extra(s.metadata, &s.eval, &empty, s.encrypt_application_input);
        auto unused = initial(extra, image, true);
        sync_gpu();
        ensure(extra.prepared_inputs.size() == input_count, "wrong patch count");
        return std::move(extra.prepared_inputs);
    }
    CT run_stem(const Patches &patches) {
        ensure(stem.prepared_inputs.empty() && patches.size() == input_count, "stale or incomplete stem");
        stem.prepared_inputs = patches;
        struct Clear { Conv &stem; ~Clear() { stem.prepared_inputs.clear(); } } clear{stem};
        return initial(stem, model, false); // replay obtains every patch from prepared_inputs
    }
    CT evaluate(const std::string &kind, int i, CT x, CT skip = {}, bool capture = false) {
        if (kind == "boot") return boot->run(x, nullptr);
        if (kind == "relu") {
            auto &replay = s.replay;
            replay.release_scratch();
            if (capture && !i) replay.begin_plaintext_capture(); else replay.begin_plaintext_replay();
            auto y = np::evaluate_relu_no_observer(replay, relu, x);
            if (capture && !i) replay.finish_plaintext_capture(); else replay.finish_plaintext_replay();
            replay.release_scratch();
            return y;
        }
        if (kind == "conv") {
            const auto &block = model.blocks.at(i/2);
            const auto &layer = i % 2 ? block.conv2 : block.conv1;
            const int group = i / 6 - (i == 6 || i == 12);
            auto &c = *conv.at(i);
            return prepared(c, capture, [&] {
                return take(np::apply_conv(c, tensor(std::move(x), shape(group)), layer));
            });
        }
        if (kind == "residual") {
            auto a = shape(i/3);
            if (shortcut.at(i)) {
                auto &c = *shortcut[i];
                skip = prepared(c, capture, [&] {
                    return take(app::downsample_shortcut(tensor(std::move(skip), shape(i/3 - 1)), c));
                });
            }
            auto left = tensor(std::move(x), a), right = tensor(std::move(skip), a);
            return take(app::residual_add(left, right, add));
        }
        ensure(kind == "head", "unrecognized ResNet layer");
        return prepared(head, capture, [&] {
            auto pooled = app::global_average_pool(tensor(std::move(x), shape(2)), 40, head);
            auto logits = app::fully_connected(pooled, 64, model.linear_weight, model.linear_bias, 10, head);
            return std::move(*logits.gpu);
        });
    }

    // Direct GPU baseline and capture of exact port metadata, independent of
    // the Hefra SSA graph. The latter supplies both residual operands itself.
    // An optional observer copies encrypted layer inputs for graph preparation
    // outside a Session. It is never called during a measured forward.
    using Observer = std::function<void(size_t, const CT &, const CT &)>;
    CT forward(const Patches &patches, bool capture = false, const Observer &observe = {}) {
        s.replay.reset_moddrop_stats();
        s.replay.set_basis_preparation_checks(capture);
        auto x = capture ? initial(stem, model, true) : run_stem(patches);
        if (capture) {
            first_input = std::move(stem.prepared_inputs);
            stem.prepared_inputs.clear();
            stem.input_encryptor = {};
            ensure(first_input.size() == input_count && layers.empty(), "invalid capture");
            Layer first{"stem", 0, {}, x.meta};
            for (auto &ct : first_input) first.inputs.push_back(ct->meta);
            layers.push_back(std::move(first));
        }
        size_t site = 1;
        auto step = [&](const std::string &kind, int i, CT skip = {}) {
            if (observe) observe(site++, x, skip);
            Layer l{kind, i, {x.meta}, {}};
            if (!skip.empty()) l.inputs.push_back(skip.meta);
            x = evaluate(kind, i, std::move(x), std::move(skip), capture);
            if (capture) { l.output = x.meta; layers.push_back(std::move(l)); }
        };
        step("relu", 0);
        for (int b = 0; b < 9; ++b) {
            CT skip;
            s.eval.drop_modulus(x, skip, x.meta.parms_id);
            step("conv", 2*b);
            step("boot", 2*b);
            step("relu", 2*b+1);
            step("conv", 2*b+1);
            step("residual", b, std::move(skip));
            step("boot", 2*b+1);
            step("relu", 2*b+2);
        }
        step("head", 0);
        s.replay.set_basis_preparation_checks(false);
        ensure(layers.size() == 66 && x.meta.q_count == 3 && s.replay.plaintext_cache_size() == 46,
               "incomplete 9-block network");
        return x;
    }
};
} // namespace
