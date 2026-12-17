// Trusted, in-process research client. This is NOT an offline Boot package.
#include "boot.h"
#include "client.h"
#include <hefra_rt/bundle.h>
#include <hefra_rt/vm.h>
#include <poseidon/ckks_encoder.h>
#include <poseidon/decryptor.h>
#include <poseidon/encryptor.h>
#include <poseidon/gpu/gpu_uploader.h>
#include <poseidon/keygenerator.h>
#include <rmm/mr/device/statistics_resource_adaptor.hpp>
#include <cuda.h>
#include <array>
#include <cmath>
#include <complex>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <unordered_map>

namespace {
using namespace poseidon;
using namespace poseidon::gpu;
constexpr size_t n = 65536;
using Slots = std::vector<std::complex<double>>;
void check(bool valid, const char *message) { if (!valid) throw std::runtime_error(message); }
void check(HefraStatus status) { check(status.code == HEFRA_STATUS_OK, status.message); }

PoseidonContext make_context(const char *fixture) {
    std::ifstream file(fixture);
    std::string header;
    unsigned nq, np;
    check(bool(file >> header >> nq >> np) && header == "RELU_PRECISION_V1" && nq == 50 && np == 25,
          "expected manual Q50/P25 fixture");
    std::vector<Modulus> q, p;
    for (unsigned j = 0; j < nq + np; ++j) {
        uint32_t prime;
        check(bool(file >> prime), "truncated fixture");
        (j < nq ? q : p).emplace_back(prime);
    }
    return PoseidonContext(ParametersLiteral(CKKS, 16, 15, 40, 192, 1, Modulus(0), q, p, sec_level_type::none));
}

// Independent CPU join by actual evaluation point, not by the bridge's exponent formula.
uint64_t power(uint64_t x, uint64_t e, uint64_t q) {
    uint64_t r = 1;
    for (; e; e >>= 1, x = x*x % q) if (e & 1) r = r*x % q;
    return r;
}
unsigned reverse16(unsigned v) {
    unsigned result = 0;
    for (int i = 0; i < 16; ++i) { result = 2*result + (v & 1); v >>= 1; }
    return result;
}
struct Coordinates {
    std::vector<std::vector<unsigned>> map;
    explicit Coordinates(const PoseidonContext &ctx) {
        for (size_t limb = 0; limb < 31; ++limb) {
            uint64_t q = ctx.parameters_literal()->q()[limb].value();
            uint64_t g = 2;
            while (power(g, (q-1)/2, q) != q-1) ++g;
            auto points = [&](uint64_t root, auto visit) {
                uint64_t x = root, step = x*x % q;
                for (unsigned k = 0; k < n; ++k, x = x*step % q) visit(x, reverse16(k));
            };
            std::unordered_map<uint64_t, unsigned> poseidon;
            points(ctx.crt_context()->small_ntt_tables()[limb].get_root(),
                   [&](auto x, auto j) { poseidon[x] = j; });
            auto &row = map.emplace_back(n);
            points(power(g, (q-1)/(2*n), q), [&](auto x, auto j) { row[j] = poseidon.at(x); });
        }
    }
    void copy(Ciphertext &ct, uint32_t *words, bool to_hefra) const {
        const size_t count = ct.coeff_modulus_size();
        check(ct.size() == 2 && ct.is_ntt_form() && count <= map.size(), "wrong CPU layout");
        for (unsigned c = 0; c < 2; ++c)
            for (size_t limb = 0; limb < count; ++limb)
                for (unsigned i = 0; i < n; ++i) {
                    auto &src = ct.data(c)[n*limb + map[limb][i]];
                    if (to_hefra) *words = src;
                    else src = *words;
                    ++words;
                }
    }
};

// Real projection and sine map of the manual profile, not identity.
double reference(const PoseidonContext &ctx, double x) {
    const double q0 = ctx.crt_context()->q0();
    double log_scale = 40 + 3*45;
    for (size_t j = 2; j < 6; ++j) log_scale -= std::log2(ctx.parameters_literal()->q()[j].value());
    const double scale = std::exp2(log_scale), target = std::exp2(std::round(std::log2(q0/32)));
    const double prepared = scale * std::round(target/scale), period = 2*std::acos(-1.0);
    return 32 * (q0/std::exp2(std::round(std::log2(q0)))) / period * std::sin(period*x*prepared/q0);
}

unsigned calls = 0;
void counted(const HefraHostCallContext *c, const HefraHostCallArgs *a, void *user, HefraStatus *s) {
    ++calls;
    ext_poseidon_manual_boot(c, a, user, s);
}

void run(const char *model, unsigned plan, unsigned ordinal, const std::string &digest, unsigned index,
         char **bindings, const PoseidonContext &ctx, GpuBootstrapProfile &&profile, Encryptor &enc, Decryptor &dec) {
    const char *allow[] = {"ext_poseidon_manual_boot", "hal.upload_rank", "hal.download_results", "hal.fence_join",
                           "hal.fence_await", "hal.dispatch_async", "hal.dispatch_range_async", "hal.copy_rank",
                           "hal.fill_rank", "param.load_slot_async", "param.load_slot_async_on"};
    std::ifstream file(model, std::ios::binary);
    std::vector<uint8_t> bundle(std::istreambuf_iterator<char>(file), {});
    check(!bundle.empty() && digest.size() == 64, "missing model or digest");
    std::array<uint8_t, 32> approved;
    for (unsigned i = 0; i < 32; ++i) approved[i] = std::stoul(digest.substr(2*i, 2), nullptr, 16);
    HefraStatus status{};
    void *engine = ext_poseidon_adopt_manual(ctx, std::move(profile), &status);
    check(status);
    if (auto *err = hefra_register_buffer_fn_v3(allow[0], counted, HEFRA_DTYPE_U32, engine))
        throw std::runtime_error(err);
    HefraPlanDeployment deployment{};
    deployment.plan_id = plan;
    // The caller pins the entire HFR0 separately. Its PARAM_INDEX is the
    // immutable catalog, and the trusted test mounts are in requirement order.
    std::vector<std::string> paths;
    std::vector<HefraSessionMount> mounts;
    for (; *bindings; ++bindings) {
        std::string binding = *bindings;
        auto split = binding.find(':');
        check(split != std::string::npos, "expected format:scope/digest.bin");
        paths.push_back(std::filesystem::path(model).parent_path()/"store"/binding.substr(split+1));
        mounts.push_back({nullptr, uint32_t(mounts.size()), uint32_t(std::stoul(binding.substr(0, split)))});
    }
    for (size_t i = 0; i < paths.size(); ++i) mounts[i].immutable_path = paths[i].c_str();
    deployment.manifest_bytes = bundle.data();
    deployment.manifest_size = bundle.size();
    deployment.manifest_id = index;
    deployment.mount_count = mounts.size();
    deployment.mounts = mounts.data();
    CUuuid uuid;
    check(cuDeviceGetUuid(&uuid, 0) == CUDA_SUCCESS, "cannot obtain UUID");
    std::memcpy(deployment.cuda_uuid, uuid.bytes, sizeof uuid.bytes);
    HefraSessionOptions options{};
    options.abi_version = HEFRA_RUNTIME_ABI_VERSION;
    options.struct_size = sizeof(options);
    options.enabled_features = HEFRA_FEATURE_ROUTE_B_DUAL_PRIME | HEFRA_FEATURE_OPAQUE_CALL_RESEARCH;
    options.allow_count = std::size(allow);
    options.allowlist = allow;
    options.bundle_sha256 = approved.data();
    options.force_plan_id = plan;
    options.deployment_count = 1;
    options.deployments = &deployment;
    HefraSession *session = nullptr;
    check(hefra_session_open(bundle.data(), bundle.size(), &options, &session));
    Coordinates coords(ctx);
    CKKSEncoder encoder(ctx);
    for (unsigned pass = 0; pass < 2; ++pass) {
        Slots want(n/2);
        for (size_t i = 0; i < want.size(); ++i) want[i] = (pass ? .065 : .1) * std::sin(.013*i + pass);
        Plaintext plain;
        Ciphertext x;
        encoder.encode(want, ctx.crt_context()->parms_id_map().at(6), 0x1p40, plain);
        enc.encrypt(plain, x);
        int64_t shape = 2*7*n;
        HefraHostBufferView view{};
        auto *input = hefra_vm_alloc_host_view(HEFRA_DTYPE_U32, 1, &shape, &view);
        check(input && view.is_writable && x.coeff_modulus_size() == 7 && view.byte_length == uint64_t(shape)*4,
              "bad Q7 input");
        coords.copy(x, static_cast<uint32_t *>(view.data), true);
        HefraVmRef *outs[2]{};
        HefraHostCallArgs args{nullptr, 0, &input, 1, nullptr, 0, outs, 2};
        check(hefra_session_invoke(session, ordinal, &args));
        hefra_vm_ref_release(input);
        for (size_t site = 0; site < 2; ++site) {
            auto *ref = outs[site];
            check(hefra_vm_inspect_host_view(ref, &view) && view.dtype == HEFRA_DTYPE_U32 &&
                  view.byte_length == 2*31*n*4, "bad Q31 result");
            Ciphertext y;
            y.resize(ctx, ctx.crt_context()->parms_id_map().at(30), 2);
            y.is_ntt_form() = true;
            y.scale() = 0x1p40;
            coords.copy(y, static_cast<uint32_t *>(view.data), false);
            hefra_vm_ref_release(ref);
            dec.decrypt(y, plain);
            Slots actual;
            encoder.decode(plain, actual);
            check(actual.size() == want.size(), "wrong slot count");
            double worst = 0;
            const Slots before = want;
            for (size_t i = 0; i < want.size(); ++i) {
                want[i] = reference(ctx, site ? -.75*before[(i+1)%before.size()].real() : -before[i].real());
                double error = std::abs(actual[i]-want[i]);
                check(std::isfinite(error), "non-finite Boot output");
                worst = std::max(error, worst);
            }
            std::cout << "pass=" << pass << " Q31/scale40 max slot error vs manual map=" << worst << std::endl;
            check(worst < 2e-3, "manual Boot precision regression");
        }
    }
    check(hefra_session_close(session));
    hefra_session_destroy(session);
    ext_poseidon_destroy_manual(engine, &status);
    check(status);
    check(calls == 4, "wrong Boot call count");
    std::cout << "PASS two invokes, " << calls << " Boot callbacks" << std::endl;
}
} // namespace

int main(int argc, char **argv) try {
    check(argc >= 8, "usage: boot_check fixture model plan ordinal SHA256 index mounts... < public-test-key");
    gpu_check_cuda(cudaSetDevice(0), "cudaSetDevice");
    rmm::mr::statistics_resource_adaptor<rmm::mr::device_memory_resource> stats(rmm::mr::get_current_device_resource());
    ScopedGpuMemoryResource scope(&stats);
    auto ctx = make_context(argv[1]);
    KeyGenerator generator(ctx, poseidon_bridge::read_secret(ctx, std::cin));
    PublicKey pk;
    generator.create_public_key(pk);
    Encryptor enc(ctx, pk);
    Decryptor dec(ctx, generator.secret_key());
    GpuResNet20ManualOptions options;
    options.level_special_modulus = GpuResNet20ManualOptions::LevelSpecialModulus::Performance;
    auto profile = GpuBootstrapProfileBuilder::build_resnet20_manual(ctx, generator, 0, options);
    gpu_check_cuda(cudaDeviceSynchronize(), "finish trusted setup");
    check(!profile.level_parameters.empty(), "expected variable P");
    std::cout << "prepared " << profile.level_parameters.size() << " matching variable-P levels" << std::endl;
    run(argv[2], std::stoul(argv[3]), std::stoul(argv[4]), argv[5], std::stoul(argv[6]), argv+7,
        ctx, std::move(profile), enc, dec);
    std::cout << "Poseidon/RMM tracked peak bytes (including setup): " << stats.get_bytes_counter().peak << '\n';
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
