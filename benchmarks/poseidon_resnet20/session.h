#pragma once
#include <hefra/ExtFunc.h>
#include <hefra_rt/bundle.h>
#include <hefra_rt/vm.h>
#include <coordinates.h>
#include <cuda.h>
#include <charconv>
#include <cstring>
#include <string_view>
#ifdef HEFRA_R20_SUPEROPT
#include "graphs.h"
#endif

namespace {
void check_status(const HefraStatus &s) { ensure(s.code == HEFRA_STATUS_OK, s.message); }
using Words = std::vector<uint32_t>;
constexpr char symbol[] = "bench_poseidon_resnet20_layer";

// For each limb find a such that Poseidon's primitive root = Hefra's root^a.
// The shared adapter's permutation accounts for the bit-reversed odd indices.
uint32_t exponent(uint64_t q, uint64_t target) {
    auto power = [q](uint64_t x, uint64_t e) {
        uint64_t y = 1;
        for (; e; e >>= 1, x = x*x % q) if (e & 1) y = y*x % q;
        return y;
    };
    uint64_t g = 2;
    while (power(g, (q-1)/2) != q-1) ++g;
    auto root = power(g, (q-1)/(2*degree));
    const auto square = root*root % q;
    for (unsigned i = 1; i < 2*degree; i += 2, root = root*square % q)
        if (root == target) return i;
    throw std::runtime_error("incompatible NTT roots");
}

struct Adapter {
    Network &net;
    CUcontext primary{};
    DeviceVector<uint32_t> powers;
    size_t calls = 0, launches = 0;
    std::map<std::string, double> ms;
#ifdef HEFRA_R20_SUPEROPT
    LayerGraphs *graphs = nullptr;
#endif

    explicit Adapter(Network &n) : net(n) {
        ensure(cuCtxGetCurrent(&primary) == CUDA_SUCCESS && primary, "no primary CUDA context");
        const auto &context = net.context();
        auto *tables = context.crt_context()->small_ntt_tables();
        Words exponents(n.layers.front().inputs.front().q_count);
        for (size_t j = 0; j < exponents.size(); ++j)
            exponents[j] = exponent(context.parameters_literal()->q().at(j).value(), tables[j].get_root());
        powers.allocate(exponents.size(), 0);
        powers.copy_from_host(exponents.data(), exponents.size());
        sync_gpu();
    }

    // Plan checks protect the caller; these checks enforce the Poseidon side
    // including its *actual* per-layer scales, not just rounded log2 values.
    HefraBufferShard port(const HefraBufferCallContextV3 &ctx, const HefraHostCallArgs &args,
                          bool output, unsigned i, const GpuCiphertextMeta &meta) const {
        const auto &p = (output ? ctx.outputs : ctx.inputs)[i];
        ensure(p.ncomp == 2 && p.basis && p.moduli && p.basis_count == meta.q_count &&
               p.scale_bits == std::bit_cast<uint64_t>(meta.scale), "wrong Q or exact scale");
        HefraBufferShard b{};
        ensure(ctx.get_shard(&ctx.base, args.ref_args[output], i, 0, &b) && b.buffer && b.data &&
               b.context == primary && b.device_kind == HEFRA_BUFFER_CUDA && b.device_ordinal == 0 &&
               b.is_writable == unsigned(output) && b.limb_indices && b.limb_count == p.basis_count &&
               b.limb_stride_bytes == degree*4 && b.component_stride_bytes == degree*4*p.basis_count &&
               b.span_bytes >= 2*b.component_stride_bytes && !(uintptr_t(b.data) % 4), "bad full GPU shard");
        const auto &q = net.context().parameters_literal()->q();
        for (size_t j = 0; j < p.basis_count; ++j)
            ensure(b.limb_indices[j] == j && p.basis[j] == p.moduli[j] && p.moduli[j] == q.at(j).value(),
                   "wrong ordered Q prefix");
        return b;
    }
    void convert(uint32_t *to, const uint32_t *from, unsigned limbs, bool into_poseidon) const {
        ensure(limbs && limbs <= powers.size(), "unsupported limb count");
        gpu_check_cuda(poseidon_bridge::convert(to, from, limbs*degree, limbs*degree, 16, limbs,
                       powers.data(), into_poseidon, gpu_execution_stream()), "convert NTT coordinates");
    }
    static void check_ct(const CT &ct, const GpuCiphertextMeta &m) {
        ensure(ct.meta.parms_id == m.parms_id && ct.meta.scale == m.scale && ct.meta.q_count == m.q_count &&
               ct.meta.degree == degree && !ct.meta.p_count && ct.meta.component_count == 2 && ct.meta.is_ntt_form &&
               ct.fields_.size() == 1 && ct.fields_[0].device_id == 0 && ct.fields_[0].size() == 2*m.q_count*degree,
               "unexpected Poseidon result metadata or layout");
    }
    void layer(const Layer &l, const HefraBufferCallContextV3 &ctx, const HefraHostCallArgs &args) {
        const auto config = "{\"index\":" + std::to_string(l.index) + ",\"kind\":\"" + l.kind + "\"}";
        ensure(ctx.params && ctx.params_size == config.size() && std::string_view(ctx.params, ctx.params_size) == config &&
               ctx.inputs && ctx.outputs && ctx.input_count == l.inputs.size() && ctx.output_count == 1 &&
               ctx.ring_degree == degree && ctx.rank_count == 1 && ctx.dtype == HEFRA_DTYPE_U32 && ctx.get_shard,
               "unexpected layer, target or arity");
        auto dst = port(ctx, args, true, 0, l.output);
        // The boundary kernels run on the replay stream but outside capture.
        // Even when two invocations happen to reuse an arena address, import
        // every operand anew; in particular the residual uses both VM edges.
        auto store = [&](const CT &y) {
            check_ct(y, l.output);
            convert(static_cast<uint32_t *>(dst.data), y.fields_[0].data(), l.output.q_count, false);
        };
        Patches in;
        for (unsigned i = 0; i < ctx.input_count; ++i) {
            const auto &m = l.inputs[i];
            auto src = port(ctx, args, false, i, m);
            auto a = uintptr_t(src.data), b = uintptr_t(dst.data);
            ensure(a < b ? b-a >= 2*src.component_stride_bytes : a-b >= 2*dst.component_stride_bytes,
                   "overlapping imported buffers");
#ifdef HEFRA_R20_SUPEROPT
            if (graphs) {
                auto &x = *graphs->at(calls).inputs.at(i);
                check_ct(x, m);
                convert(x.fields_[0].data(), static_cast<const uint32_t *>(src.data), m.q_count, true);
                continue;
            }
#endif
            auto x = std::make_shared<CT>(CT::allocate_single_device(degree, m.q_count, 2, 0));
            x->meta = m;
            convert(x->fields_[0].data(), static_cast<const uint32_t *>(src.data), m.q_count, true);
            in.push_back(std::move(x));
        }
#ifdef HEFRA_R20_SUPEROPT
        if (graphs) {
            store(graphs->at(calls).replay.launch());
            ++launches;
            return;
        }
#endif
        store(l.kind == "stem" ? net.run_stem(in) : net.evaluate(l.kind, l.index, std::move(*in[0]),
                                                       in.size() == 2 ? std::move(*in[1]) : CT{}));
    }
    // Single test Session, one non-concurrent caller. Restore the calling
    // thread's context and drain all borrowed-buffer work even on failure.
    static void invoke(const HefraHostCallContext *base, const HefraHostCallArgs *args, void *user,
                       HefraStatus *status) noexcept {
        if (!status) return;
        *status = {HEFRA_STATUS_INTERNAL, "ResNet callback failed"};
        try {
            const auto start = Clock::now();
            ensure(base && base->abi_version == HEFRA_BUFFER_CALL_ABI_VERSION_V3 &&
                   base->struct_size == sizeof(HefraBufferCallContextV3) && user && args && args->ref_args &&
                   args->num_ref_args == 2 && args->ref_args[0] && args->ref_args[1] && !args->num_i64_args &&
                   !args->num_i64_rets && !args->num_ref_rets, "expected v3 buffer arguments");
            auto &a = *static_cast<Adapter *>(user);
            auto &l = a.net.layers.at(a.calls);
            ensure(cuCtxPushCurrent(a.primary) == CUDA_SUCCESS, "cuCtxPushCurrent");
            try {
                a.layer(l, *reinterpret_cast<const HefraBufferCallContextV3 *>(base), *args);
                gpu_check_cuda(cudaStreamSynchronize(gpu_execution_stream()), "finish layer");
            } catch (...) {
                cudaStreamSynchronize(gpu_execution_stream());
                cuCtxPopCurrent(nullptr);
                throw;
            }
            ensure(cuCtxPopCurrent(nullptr) == CUDA_SUCCESS, "cuCtxPopCurrent");
            ++a.calls;
            a.ms[l.kind] += elapsed(start);
            *status = {HEFRA_STATUS_OK, {}};
        } catch (const std::exception &e) {
            std::snprintf(status->message, sizeof status->message, "%s", e.what());
        } catch (...) {}
    }
    // Test-client preparation only. Input and independent direct output use
    // canonical Hefra NTT coordinates. No secret key enters the v3 arguments.
    void download(const CT &ct, void *dst) const {
        check_ct(ct, ct.meta);
        DeviceVector<uint32_t> scratch;
        const size_t count = ct.fields_[0].size();
        scratch.allocate(count, 0);
        convert(scratch.data(), ct.fields_[0].data(), ct.meta.q_count, false);
        gpu_check_cuda(cudaMemcpyAsync(dst, scratch.data(), count*4, cudaMemcpyDeviceToHost, gpu_execution_stream()),
                       "prepare client data");
        gpu_check_cuda(cudaStreamSynchronize(gpu_execution_stream()), "finish client download");
    }
};

struct Views {
    // The single-result VM ABI takes one extra shape template when the
    // result is smaller than every input. This is not a 28th ciphertext.
    std::array<HefraVmRef *, input_count + 1> inputs{};
    ~Views() { for (auto *ref : inputs) if (ref) hefra_vm_ref_release(ref); }
    void prepare(Adapter &a, const Patches &patches) {
        for (unsigned i = 0; i < input_count; ++i) {
            int64_t shape = 2 * a.net.layers.front().inputs.at(i).q_count * degree;
            HefraHostBufferView view{};
            inputs[i] = hefra_vm_alloc_host_view(HEFRA_DTYPE_U32, 1, &shape, &view);
            ensure(inputs[i] && view.is_writable && view.byte_length == 4*uint64_t(shape), "bad input allocation");
            Adapter::check_ct(*patches.at(i), a.net.layers.front().inputs.at(i));
            a.download(*patches.at(i), view.data);
        }
        int64_t shape = 2*3*degree;
        HefraHostBufferView view{};
        inputs.back() = hefra_vm_alloc_host_view(HEFRA_DTYPE_U32, 1, &shape, &view);
        ensure(inputs.back(), "bad result template");
    }
};

void check_logits(const BaselineSession &, const CT &, const ApplicationNetworkFixture &, int);
void run_comparison(Network &net, const BaselineSession &s, const ApplicationNetworkFixture &image, int argc, char **argv) {
    ensure(argc == 8, "expected model, plan, ordinal, SHA-256, repeats");
    std::ifstream file(argv[3], std::ios::binary);
    std::vector<uint8_t> bytes(std::istreambuf_iterator<char>(file), {});
    const auto plan = std::stoul(argv[4]), ordinal = std::stoul(argv[5]);
    std::string_view hex(argv[6]);
    int repeats = std::stoi(argv[7]);
    ensure(!bytes.empty() && hex.size() == 64 && repeats >= 1 && repeats <= 100, "invalid model/digest/repeats");
    std::array<uint8_t, 32> digest;
    for (auto &v : digest) {
        auto r = std::from_chars(hex.data(), hex.data()+2, v, 16);
        ensure(r.ec == std::errc{} && r.ptr == hex.data()+2, "invalid approved digest");
        hex.remove_prefix(2);
    }
#ifdef HEFRA_R20_SUPEROPT
    LayerGraphs bank;
    bank.prepare(net, s);
    constexpr int modes = 2, warmups = 2;
#else
    constexpr int modes = 1, warmups = 1;
#endif
    Adapter adapter(net);
    if (auto *error = hefra_register_buffer_fn_v3(symbol, Adapter::invoke, HEFRA_DTYPE_U32, &adapter))
        throw std::runtime_error(error);
    const char *allow[] = {symbol, "hal.upload_rank", "hal.download_like_rank"};
    HefraPlanDeployment deploy{};
    deploy.plan_id = plan;
    CUuuid uuid;
    ensure(cuDeviceGetUuid(&uuid, 0) == CUDA_SUCCESS, "cannot obtain UUID");
    std::memcpy(deploy.cuda_uuid, uuid.bytes, sizeof uuid.bytes);
    HefraSessionOptions opts{};
    opts.abi_version = HEFRA_RUNTIME_ABI_VERSION;
    opts.struct_size = sizeof(opts);
    opts.enabled_features = HEFRA_FEATURE_ROUTE_B_DUAL_PRIME | HEFRA_FEATURE_OPAQUE_CALL_RESEARCH;
    opts.allow_count = std::size(allow);
    opts.allowlist = allow;
    opts.bundle_sha256 = digest.data();
    opts.force_plan_id = plan;
    opts.deployment_count = 1;
    opts.deployments = &deploy;
    HefraSession *session{};
    auto start = Clock::now();
    check_status(hefra_session_open(bytes.data(), bytes.size(), &opts, &session));
    std::unique_ptr<HefraSession, decltype(&hefra_session_destroy)> owner(session, hefra_session_destroy);
    std::cout << "SETUP session_open_ms=" << elapsed(start) << std::endl;
    for (int id = 0; id < 2; ++id) {
        start = Clock::now();
        auto other = id ? load_application_network_fixture(id) : ApplicationNetworkFixture{};
        auto patches = id ? net.encrypt(other) : net.first_input;
        Views refs;
        refs.prepare(adapter, patches);
        std::cout << "SETUP image=" << id << " prepare_inputs_ms=" << elapsed(start) << std::endl;
        for (int pass = -warmups; pass < repeats; ++pass) {
            sync_gpu();
            auto t = Clock::now();
            auto direct = net.forward(patches);
            sync_gpu();
            const double direct_ms = elapsed(t);
            Adapter::check_ct(direct, net.layers.back().output);
            Words expected(2*3*degree);
            adapter.download(direct, expected.data());
            // Alternate AB/BA with the same model, Session, keys and host views.
            for (int r = 0; r < modes; ++r) {
                const bool graph = modes == 2 && ((pass + warmups + r + id) % 2);
#ifdef HEFRA_R20_SUPEROPT
                adapter.graphs = graph ? &bank : nullptr;
#endif
                adapter.calls = adapter.launches = 0;
                adapter.ms.clear();
                HefraVmRef *result{};
                HefraHostCallArgs args{nullptr, 0, refs.inputs.data(), input_count + 1, nullptr, 0, &result, 1};
                t = Clock::now();
                auto status = hefra_session_invoke(session, ordinal, &args);
                const double invoke_ms = elapsed(t);
                std::unique_ptr<HefraVmRef, decltype(&hefra_vm_ref_release)> out(result, hefra_vm_ref_release);
                if (status.code != HEFRA_STATUS_OK) std::cerr << "completed calls=" << adapter.calls << '\n';
                check_status(status);
                HefraHostBufferView v{};
                ensure(adapter.calls == 66 && adapter.launches == (graph ? 66u : 0u) &&
                       hefra_vm_inspect_host_view(result, &v) && v.dtype == HEFRA_DTYPE_U32 &&
                       v.byte_length == expected.size()*4 && !std::memcmp(v.data, expected.data(), v.byte_length),
                       "Hefra output differs from direct Poseidon ciphertext");
                std::cout << (pass < 0 ? "WARMUP" : "SAMPLE") << " image=" << id << " pass=" << pass
                          << " direct_ms=" << direct_ms << " hefra_ms=" << invoke_ms << " calls=" << adapter.calls
                          << " graphs=" << adapter.launches;
                for (auto &[kind, ms] : adapter.ms) std::cout << ' ' << kind << "_ms=" << ms;
                std::cout << " exact_rns=true" << std::endl;
            }
            // All outputs were byte-identical. Decrypt once outside both timers.
            check_logits(s, direct, id ? other : image, id);
        }
    }
    HefraSessionInspection inspection{};
    check_status(hefra_session_inspect_full(session, &inspection));
    const uint64_t invokes = 2 * modes * (repeats + warmups);
    ensure(inspection.stats.invocations_completed == invokes &&
           inspection.h2d_bytes == invokes*input_count*2*degree*4*net.layers.front().inputs.front().q_count &&
           inspection.d2h_bytes == invokes*2*degree*4*net.layers.back().output.q_count,
           "unexpected invocation or transfer count");
    std::cout << "TOTAL invocations=" << inspection.stats.invocations_completed
              << " h2d_bytes=" << inspection.h2d_bytes << " d2h_bytes=" << inspection.d2h_bytes
              << " arena_bytes=" << inspection.stats.arena_bytes << std::endl;
    check_status(hefra_session_close(session));
}
} // namespace
