#include "service.h"
#include "boot.h"
#include "coordinates.h"
#include "profile.h"

#include <cuda.h>
#include <openssl/sha.h>
#include <poseidon/gpu/gpu_elementwise_handler.h>
#include <poseidon/gpu/gpu_evaluator.h>
#include <poseidon/gpu/gpu_uploader.h>
#include <poseidon/key/galoiskeys.h>
#include <poseidon/key/relinkeys.h>
#include <rmm/mr/device/statistics_resource_adaptor.hpp>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <exception>
#include <memory>
#include <mutex>
#include <string_view>

namespace {
using namespace poseidon::gpu;
using namespace poseidon_bridge;
static_assert(std::is_same_v<GpuWord, uint32_t>);

void driver(CUresult result, const char *operation) {
    if (result != CUDA_SUCCESS) throw std::runtime_error(operation);
}

struct Current {
    explicit Current(CUcontext ctx) { driver(cuCtxPushCurrent(ctx), "cuCtxPushCurrent"); }
    ~Current() { if (active) cuCtxPopCurrent(nullptr); }
    void restore() {
        active = false;
        driver(cuCtxPopCurrent(nullptr), "cuCtxPopCurrent");
    }
    bool active = true;
};

uint64_t power(uint64_t x, uint64_t e, uint64_t q) {
    uint64_t y = 1;
    for (; e; e >>= 1, x = x * x % q)
        if (e & 1) y = y * x % q;
    return y;
}

// Hefra uses the first quadratic non-residue, Poseidon the minimal primitive
// root. Find the odd exponent relating them once per prime, not per call.
uint32_t root_power(uint32_t n, uint64_t q, uint64_t poseidon_root) {
    uint64_t g = 2;
    while (power(g, (q - 1) / 2, q) != q - 1) ++g;
    const auto h = power(g, (q - 1) / (2 * n), q);
    const auto square = h * h % q;
    uint64_t value = h;
    for (uint32_t a = 1; a < 2 * n; a += 2, value = value * square % q)
        if (value == poseidon_root) return a;
    throw std::invalid_argument("incompatible NTT roots");
}

void initialize_powers(DeviceVector<uint32_t> &powers, int device, const poseidon::PoseidonContext &context,
                       size_t nq) {
    std::vector<uint32_t> exponents;
    const auto *tables = context.crt_context()->small_ntt_tables();
    const auto params = context.parameters_literal();
    for (size_t i = 0; i < nq; ++i)
        exponents.push_back(root_power(params->degree(), params->q()[i].value(), tables[i].get_root()));
    powers.allocate(nq, device);
    powers.copy_from_host(exponents.data(), nq);
}

struct State {
    const int device;
    const poseidon::PoseidonContext context;
    const GpuParameterData parameters;
    const GpuLevelInfo &level;
    GpuElementwiseHandler elementwise;
    GpuEvaluator evaluator;
    GpuDoubleHoistWorkspace workspace;
    GpuGaloisKeysData keys;
    GpuRelinKeysData relin_keys;
    const GpuLevelInfo *reduced = nullptr;
    DeviceVector<uint32_t> powers;

    static std::vector<size_t> levels(size_t nq, bool relin) {
        if (!relin) return {nq};
        require(nq >= 3, "relin_x2 requires at least three Q primes");
        return {nq, nq - 1, nq - 2};
    }

    State(int ordinal, const poseidon::ParametersLiteral &literal, bool relin)
        : device(ordinal), context(literal), parameters(context, device, levels(literal.q().size(), relin)),
          level(parameters.get_level(context.crt_context()->first_parms_id())),
          elementwise(parameters), evaluator(parameters) {
        require(level.degree == literal.degree() && level.q_count == literal.q().size() &&
                !level.p_count && level.shards.size() == 1, "expected an exact Q-only level");
        const auto &shard = level.shards.front();
        require(shard.device_id == device && !shard.limb_begin && shard.limb_count >= level.q_count &&
                shard.q_primes.size() == level.q_count, "unsupported parameter shard");
        if (relin) {
            const auto &middle = parameters.get_next_level(level.parms_id);
            reduced = &parameters.get_next_level(middle.parms_id);
            require(reduced->q_count + 2 == level.q_count && !reduced->p_count &&
                    reduced->degree == level.degree, "wrong fused destination level");
        }
    }

    template <class Key> void load_keys(const uint8_t *bytes, size_t size) {
        const auto nq = level.q_count, np = context.parameters_literal()->p().size();
        const auto &shard = level.shards.front();
        require(np >= 2 && context.key_switch_variant() == HYBRID && shard.hybrid_base_q_count == nq &&
                shard.hybrid_base_p_count == np, "expected matching HYBRID parameter tables");
        Key host;
        auto used = host.load(context, reinterpret_cast<const poseidon::poseidon_byte *>(bytes), size);
        const auto &id = context.crt_context()->key_parms_id();
        const auto digits = (nq + np - 1) / np;
        require(used > 0 && size_t(used) == size && host.parms_id() == id && host.size() &&
                host.data().size() <= level.degree, "wrong evaluation key context or size");
        for (const auto &entry : host.data()) {
            require(entry.empty() || entry.size() == digits, "wrong HYBRID digit count");
            for (const auto &digit : entry) {
                const auto &ct = digit.data();
                require(ct.parms_id() == id && ct.is_ntt_form() && ct.size() == 2 &&
                        ct.poly_modulus_degree() == level.degree && ct.coeff_modulus_size() == nq + np,
                        "incompatible evaluation key ciphertext");
            }
        }
        if constexpr (std::is_same_v<Key, poseidon::RelinKeys>) {
            require(reduced && host.data().size() == 1 && host.has_key(2), "expected only s^2 -> s");
            relin_keys = GpuUploader::upload_relin_keys(host, device);
        } else {
            keys = GpuUploader::upload_double_hoist_galois_keys(host, device);
            require(keys.meta.galois_format == GpuGaloisKeyFormat::InversePreRotated, "wrong Galois format");
        }
        const auto &m = reduced ? relin_keys.meta : keys.meta;
        require(m.key_parms_id == id && m.degree == level.degree && m.q_count == nq &&
                m.p_count == np && m.component_count == 2 && m.decomposition_count == digits,
                "wrong GPU key layout");
        initialize_powers(powers, device, context, nq);
    }
};

// Primary context only: Poseidon calls cudaSetDevice internally. Hold our own
// reference, not the borrowed shard's context, for the engine's lifetime.
struct Primary {
    explicit Primary(int ordinal) {
        driver(cuInit(0), "cuInit");
        driver(cuDeviceGet(&device, ordinal), "cuDeviceGet");
        driver(cuDevicePrimaryCtxRetain(&ctx, device), "cuDevicePrimaryCtxRetain");
    }
    ~Primary() { cuDevicePrimaryCtxRelease(device); }
    CUdevice device;
    CUcontext ctx;
};

template <class Resources> struct Execution : Primary {
    using Primary::Primary;
    using Tracker = rmm::mr::statistics_resource_adaptor<rmm::mr::device_memory_resource>;
    std::mutex mutex;
    std::unique_ptr<Tracker> allocation;
    std::unique_ptr<Resources> state;

    template <class Fn> void run(Fn fn) {
        std::lock_guard lock(mutex);
        Current current(ctx);
        if (!allocation) allocation = std::make_unique<Tracker>(rmm::mr::get_current_device_resource());
        ScopedGpuMemoryResource resource(allocation.get());
        cudaStream_t stream;
        gpu_check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create Poseidon stream");
        ScopedGpuExecutionStream scope(stream);
        std::exception_ptr failure;
        try {
            fn();
        } catch (...) {
            failure = std::current_exception();
        }
        const auto sync = cudaStreamSynchronize(stream);
        const auto destroy = cudaStreamDestroy(stream);
        current.restore();
        gpu_check_cuda(sync, "synchronize Poseidon stream");
        gpu_check_cuda(destroy, "destroy Poseidon stream");
        if (failure) std::rethrow_exception(failure);
    }
};

using Engine = Execution<State>;

struct Port {
    GpuCiphertextMeta meta;
    GpuWord *data;
    uint64_t stride; // component stride in words, not bytes
    uintptr_t begin, end;
    int device;

    template <typename View> View view() const {
        View result{meta, {}};
        for (size_t c = 0; c < meta.component_count; ++c)
            result.polys.push_back({c, {{device, data + c * stride, 0, meta.q_count, 0, meta.degree}}});
        return result;
    }
    GpuConstCiphertextView read() const { return view<GpuConstCiphertextView>(); }
    GpuCiphertextView write() const { return view<GpuCiphertextView>(); }
};

template <class Resources>
Port borrow(const Execution<Resources> &engine, const HefraBufferCallContextV3 &ctx,
            const HefraHostCallArgs &args, bool output, unsigned index, const GpuLevelInfo &level) {
    const auto &s = *engine.state;
    const auto &p = (output ? ctx.outputs : ctx.inputs)[index];
    const auto &q = s.context.parameters_literal()->q();
    require(p.basis && p.moduli && p.basis_count == level.q_count && p.ncomp >= 1 && p.ncomp <= 3,
            "unsupported buffer port");
    const double scale = std::bit_cast<double>(p.scale_bits);
    require(std::isfinite(scale) && scale > 0, "invalid scale");
    HefraBufferShard b{};
    require(ctx.get_shard(&ctx.base, args.ref_args[output], index, 0, &b) && b.buffer && b.data &&
            b.device_kind == HEFRA_BUFFER_CUDA && b.device_ordinal == s.device && b.context == engine.ctx &&
            b.is_writable == unsigned(output) && b.limb_count == level.q_count && b.limb_indices,
            "expected a full CUDA shard in the service primary context");
    for (size_t j = 0; j < level.q_count; ++j)
        require(b.limb_indices[j] == j && p.moduli[j] == q[j].value() &&
                p.basis[j] == p.moduli[j], "ordered Q, basis or limb mapping mismatch");
    const uint64_t row = uint64_t(ctx.ring_degree) * sizeof(GpuWord), plane = row * level.q_count;
    const auto start = reinterpret_cast<uintptr_t>(b.data);
    const auto stride = b.component_stride_bytes;
    require(start % alignof(GpuWord) == 0 && b.limb_stride_bytes == row && b.span_bytes >= plane &&
            (p.ncomp == 1 || (stride % sizeof(GpuWord) == 0 && stride >= plane &&
                              stride <= (b.span_bytes - plane) / (p.ncomp - 1))),
            "invalid alignment, strides or span");
    const uint64_t length = plane + (p.ncomp - 1) * stride;
    require(length <= UINTPTR_MAX - start, "buffer address overflow");
    return {{level.parms_id, scale, 1, true, level.degree, level.q_count, 0, p.ncomp},
            static_cast<GpuWord *>(b.data), stride / sizeof(GpuWord), start, start + length, s.device};
}

using Ports = std::vector<Port>;
void pointwise(State &s, const Ports &in, const Ports &out, bool multiply) {
    require(in.size() == (multiply ? 3 : 4) && out.size() == 2 &&
            out[0].meta.component_count + out[1].meta.component_count <= kernel::kMaxElementwisePairPtrs,
            "wrong pair arity");
    for (size_t i = 0; i < 2; ++i) {
        const auto &a = in[multiply ? i : 2*i].meta, &b = in[multiply ? 2 : 2*i+1].meta;
        const auto &dst = out[i].meta;
        require(a.component_count >= 2 && dst.component_count == a.component_count &&
                (multiply ? b.component_count == 1 && dst.scale == a.scale * b.scale
                          : b.component_count == a.component_count && b.scale == a.scale && dst.scale == a.scale),
                "pair component count or scale mismatch");
    }
    auto x = out[0].write(), y = out[1].write();
    if (multiply) {
        const auto &pt = in[2];
        GpuConstRNSPolyView poly{0, {{s.device, pt.data, 0, s.level.q_count, 0, s.level.degree}}};
        s.elementwise.multiply_plain_pair(x, y, in[0].read(), in[1].read(), poly, s.level);
    } else {
        s.elementwise.add_or_sub_ciphertext_pair(x, y, in[0].read(), in[1].read(),
                                                in[2].read(), in[3].read(), false, s.level);
    }
}

// Only the canonical JSON encodings {"step":int} and {"steps":[int,...]}.
std::vector<int> parse_steps(std::string_view params, bool batch, const State &s) {
    constexpr auto message = "expected canonical signed rotation step(s)";
    std::string_view prefix = batch ? "{\"steps\":[" : "{\"step\":";
    std::string_view suffix = batch ? "]}" : "}";
    require(params.starts_with(prefix) && params.ends_with(suffix), message);
    params.remove_prefix(prefix.size());
    params.remove_suffix(suffix.size());
    std::vector<int> result;
    const int slots = int(s.level.degree / 2);
    for (;;) {
        int step;
        auto [end, ec] = std::from_chars(params.begin(), params.end(), step);
        require(ec == std::errc{} && step && -slots < step && step < slots && result.size() < 256 &&
                !params.starts_with('0') && !params.starts_with("-0"), message);
        const auto elt = s.context.crt_context()->galois_tool()->get_elt_from_step(step);
        const auto &available = s.keys.galois_elts_by_key_index;
        require((elt >> 1) < available.size() && available[elt >> 1] == elt, "missing direct Galois key");
        result.push_back(step);
        if (end == params.end()) return result;
        require(batch && *end == ',', message);
        params.remove_prefix(end + 1 - params.begin());
    }
}

template <class Resources> GpuCiphertextData import_ct(Resources &s, const Port &src) {
    auto ct = GpuCiphertextData::allocate_single_device(
        src.meta.degree, src.meta.q_count, src.meta.component_count, s.device);
    ct.meta = src.meta;
    gpu_check_cuda(convert(ct.fields_.front().data(), src.data, src.meta.degree * src.meta.q_count, src.stride,
                           s.context.parameters_literal()->log_n(), src.meta.q_count, s.powers.data(), true,
                           gpu_execution_stream(), src.meta.component_count), "import NTT");
    return ct;
}

template <class Resources> void export_ct(Resources &s, const Port &dst, const GpuCiphertextData &ct) {
    const auto plane = dst.meta.degree * dst.meta.q_count;
    require(ct.meta.parms_id == dst.meta.parms_id && ct.meta.scale == dst.meta.scale &&
            ct.meta.is_ntt_form && ct.meta.component_count == 2 && ct.meta.degree == dst.meta.degree &&
            ct.meta.q_count == dst.meta.q_count && !ct.meta.p_count && ct.fields_.size() == 1 &&
            ct.fields_[0].device_id == s.device && ct.fields_[0].size() == 2 * plane,
            "unexpected evaluation result layout or scale");
    gpu_check_cuda(convert(dst.data, ct.fields_[0].data(), dst.stride, plane, s.context.parameters_literal()->log_n(),
                           ct.meta.q_count, s.powers.data(), false, gpu_execution_stream()), "export NTT");
}

void relin_x2(State &s, const Ports &in, const Ports &out) {
    require(in.size() == 1 && out.size() == 1 && in[0].meta.component_count == 3 &&
            out[0].meta.component_count == 2 && !s.relin_keys.empty(), "expected keyed C3 -> C2");
    const auto &q = s.context.parameters_literal()->q();
    const auto divisor = q.back().value() * q[q.size() - 2].value();
    require(out[0].meta.scale == in[0].meta.scale / double(divisor), "wrong fused scale");
    auto src = import_ct(s, in[0]);
    GpuCiphertextData dst;
    s.evaluator.relinearize_rescale_x2_hybrid(src, s.relin_keys, dst);
    export_ct(s, out[0], dst);
}

void rotate(State &s, const Ports &in, const Ports &out, std::string_view params, bool batch) {
    const auto steps = parse_steps(params, batch, s);
    require(in.size() <= (batch ? 8 : 1) && out.size() == steps.size() * in.size(), "wrong rotation arity");
    for (size_t i = 0; i < out.size(); ++i) {
        const auto &src = in[i / steps.size()].meta;
        require(src.component_count == 2 && out[i].meta.component_count == 2 && out[i].meta.scale == src.scale,
                "rotation requires same-type C2");
    }
    std::vector<GpuCiphertextData> inputs;
    std::vector<const GpuCiphertextData *> sources;
    inputs.reserve(in.size());
    for (const auto &src : in) {
        sources.push_back(&inputs.emplace_back(import_ct(s, src)));
    }
    std::vector<std::vector<GpuCiphertextData>> result;
    if (batch) {
        s.evaluator.rotate_many_hoisted_batch(sources, steps, s.keys, s.workspace, result);
    } else {
        auto &dst = result.emplace_back().emplace_back();
        s.evaluator.rotate(inputs[0], steps[0], s.keys, dst);
    }
    for (size_t i = 0; i < out.size(); ++i) {
        const auto &ct = result.at(i / steps.size()).at(i % steps.size());
        export_ct(s, out[i], ct);
    }
}

template <class Fn> void boundary(HefraStatus *status, Fn fn) noexcept {
    if (!status) return;
    *status = {HEFRA_STATUS_INTERNAL, "unexpected Poseidon exception"};
    try {
        fn();
        *status = {HEFRA_STATUS_OK, {}};
    } catch (const std::invalid_argument &e) {
        status->code = HEFRA_STATUS_INVALID_ARGUMENT;
        std::snprintf(status->message, sizeof status->message, "%s", e.what());
    } catch (const std::exception &e) {
        std::snprintf(status->message, sizeof status->message, "%s", e.what());
    } catch (...) {}
}

enum class Op { Add, Multiply, Rotate, Hoist, RelinX2 };
void invoke(Op op, const HefraHostCallContext *base, const HefraHostCallArgs *args, void *user,
            HefraStatus *status) noexcept {
    boundary(status, [&] {
        require(base && base->abi_version == HEFRA_BUFFER_CALL_ABI_VERSION_V3 &&
                base->struct_size == sizeof(HefraBufferCallContextV3) && user && args &&
                !args->num_i64_args && args->num_ref_args == 2 && args->ref_args &&
                args->ref_args[0] && args->ref_args[1] && !args->num_i64_rets && !args->num_ref_rets,
                "expected v3 buffer call");
        const auto &ctx = *reinterpret_cast<const HefraBufferCallContextV3 *>(base);
        auto &engine = *static_cast<Engine *>(user);
        require(ctx.dtype == HEFRA_DTYPE_U32 && ctx.rank_count == 1 && ctx.get_shard &&
                ctx.ring_degree == engine.state->level.degree && ctx.inputs && ctx.outputs &&
                ctx.input_count && ctx.input_count <= 8 && ctx.output_count && ctx.output_count <= 256 &&
                ctx.params && ctx.params_size <= 65536 && !ctx.params[ctx.params_size], "unsupported v3 call");
        std::string_view params(ctx.params, ctx.params_size);
        Ports in, out;
        const auto &level = engine.state->level;
        const auto *result = op == Op::RelinX2 ? engine.state->reduced : &level;
        require(result, "missing relin_x2 profile");
        for (unsigned i = 0; i < ctx.input_count; ++i) in.push_back(borrow(engine, ctx, *args, false, i, level));
        for (unsigned i = 0; i < ctx.output_count; ++i) {
            auto dst = borrow(engine, ctx, *args, true, i, *result);
            auto overlaps = [&](const Port &p) { return dst.begin < p.end && p.begin < dst.end; };
            require(std::none_of(in.begin(), in.end(), overlaps) && std::none_of(out.begin(), out.end(), overlaps),
                    "overlapping destination");
            out.push_back(dst);
        }
        engine.run([&] {
            if (op == Op::RelinX2) {
                require(params == "{}", "relin_x2 takes no parameters");
                relin_x2(*engine.state, in, out);
            } else if (op == Op::Add || op == Op::Multiply) {
                require(params == "{}", "pointwise call takes no parameters");
                pointwise(*engine.state, in, out, op == Op::Multiply);
            } else {
                rotate(*engine.state, in, out, params, op == Op::Hoist);
            }
        });
    });
}

// Setup and all level-dependent keys belong to Poseidon. No secret key or
// key generator is needed to adopt or evaluate this in-memory profile.
struct Manual {
    const int device;
    const poseidon::PoseidonContext context;
    GpuBootstrapProfile profile;
    GpuParameterData parameters;
    GpuEvaluator evaluator;
    GpuBootstrapWorkspace workspace;
    DeviceVector<uint32_t> powers;
    std::string params;

    Manual(const poseidon::PoseidonContext &ctx, GpuBootstrapProfile &&ready)
        : device(ready.cuda_device_id), context(ctx), profile(std::move(ready)),
          parameters(context, device), evaluator(parameters) {
        const auto literal = context.parameters_literal();
        const auto &d = profile.bootstrap_data;
        require(literal->degree() == 65536 && literal->q().size() == 50 && literal->p().size() == 25 &&
                literal->q0_level() == 1 && profile.profile_id == "poseidon-resnet20-manual-q50-scale40" &&
                profile.relin_keys && profile.galois_keys && d.slot_to_coeff_first && d.project_real &&
                !d.allow_environment_linear_transform_override && d.input_q_count == 6 && d.input_scale == 0x1p40 &&
                profile.input_level_min == 5 && profile.input_level_max == 5 && profile.input_scale_log2 == 40 &&
                profile.output_level == 30 && profile.output_scale_log2 == 40 && profile.input_components == 2 &&
                profile.output_components == 2, "expected an approved manual real Q6 -> Q31 profile");
        for (auto &level : profile.level_parameters) parameters.adopt_level(std::move(level));
        initialize_powers(powers, device, context, 31);
        std::vector<uint32_t> primes;
        for (const auto *basis : {&literal->q(), &literal->p()}) {
            for (auto q : *basis) {
                require(q.value() <= UINT32_MAX, "expected u32 bootstrap primes");
                primes.push_back(q.value());
            }
        }
        static_assert(std::endian::native == std::endian::little);
        uint8_t hash[32];
        require(SHA256(reinterpret_cast<const uint8_t *>(primes.data()), primes.size()*4, hash), "SHA256");
        params = "{\"profile\":\"";
        for (auto byte : hash) {
            constexpr auto hex = "0123456789abcdef";
            params += hex[byte >> 4];
            params += hex[byte & 15];
        }
        params += "\"}";
    }
};
using ManualEngine = Execution<Manual>;
} // namespace

extern "C" void *ext_poseidon_adopt_manual(const poseidon::PoseidonContext &context,
                                           GpuBootstrapProfile &&profile, HefraStatus *status) {
    void *result = nullptr;
    boundary(status, [&] {
        auto engine = std::make_unique<ManualEngine>(profile.cuda_device_id);
        engine->run([&] { engine->state = std::make_unique<Manual>(context, std::move(profile)); });
        result = engine.release();
    });
    return result;
}

extern "C" void ext_poseidon_manual_boot(const HefraHostCallContext *base, const HefraHostCallArgs *args,
                                         void *user, HefraStatus *status) {
    boundary(status, [&] {
        require(base && base->abi_version == HEFRA_BUFFER_CALL_ABI_VERSION_V3 &&
                base->struct_size == sizeof(HefraBufferCallContextV3) && user && args && args->ref_args &&
                args->num_ref_args == 2 && args->ref_args[0] && args->ref_args[1] && !args->num_i64_args &&
                !args->num_i64_rets && !args->num_ref_rets, "expected v3 manual Boot");
        const auto &ctx = *reinterpret_cast<const HefraBufferCallContextV3 *>(base);
        auto &engine = *static_cast<ManualEngine *>(user);
        auto &s = *engine.state;
        require(ctx.dtype == HEFRA_DTYPE_U32 && ctx.rank_count == 1 && ctx.get_shard && ctx.ring_degree == 65536 &&
                ctx.inputs && ctx.outputs && ctx.input_count == 1 && ctx.output_count == 1 && ctx.params &&
                ctx.params_size == s.params.size() && std::string_view(ctx.params, ctx.params_size) == s.params,
                "wrong manual Boot signature or profile");
        const auto &ids = s.context.crt_context()->parms_id_map();
        auto src = borrow(engine, ctx, *args, false, 0, s.parameters.get_level(ids.at(5)));
        auto dst = borrow(engine, ctx, *args, true, 0, s.parameters.get_level(ids.at(30)));
        require(src.meta.component_count == 2 && dst.meta.component_count == 2 && src.meta.scale == 0x1p40 &&
                dst.meta.scale == 0x1p40 && (dst.end <= src.begin || src.end <= dst.begin), "bad Boot buffers");
        engine.run([&] {
            auto x = import_ct(s, src);
            GpuCiphertextData y;
            s.evaluator.bootstrap(x, s.profile.bootstrap_data, *s.profile.relin_keys, *s.profile.galois_keys,
                                  s.workspace, y);
            export_ct(s, dst, y);
        });
    });
}

extern "C" void ext_poseidon_destroy_manual(void *user, HefraStatus *status) {
    boundary(status, [&] {
        std::unique_ptr<ManualEngine> engine(static_cast<ManualEngine *>(user));
        if (engine) engine->run([&] { engine->state.reset(); });
    });
}

extern "C" void *ext_poseidon_create(int device, uint32_t degree, const uint32_t *q, uint32_t nq,
                                     const uint32_t *p, uint32_t np, const uint8_t *package, size_t size,
                                     const uint8_t *approved, HefraStatus *status) {
    void *result = nullptr;
    boundary(status, [&] {
        const auto literal = profile(degree, q, nq, p, np);
        bool relin = false;
        if (package || size || approved) {
            uint8_t digest[SHA256_DIGEST_LENGTH];
            require(package && approved && size && SHA256(package, size, digest) &&
                    std::equal(std::begin(digest), std::end(digest), approved), "unapproved key package SHA-256");
            std::string_view data(reinterpret_cast<const char *>(package), size);
            relin = data.starts_with(key_prefix(literal, true));
            const auto prefix = key_prefix(literal, relin);
            require(data.starts_with(prefix) && size > prefix.size(), "wrong key version, format or context");
            package += prefix.size();
            size -= prefix.size();
        }
        auto engine = std::make_unique<Engine>(device);
        engine->run([&] {
            auto state = std::make_unique<State>(device, literal, relin);
            if (relin) state->load_keys<poseidon::RelinKeys>(package, size);
            else if (package) state->load_keys<poseidon::GaloisKeys>(package, size);
            engine->state = std::move(state);
        });
        result = engine.release();
    });
    return result;
}

extern "C" uint64_t ext_poseidon_peak_bytes(void *user) {
    return user ? static_cast<Engine *>(user)->allocation->get_bytes_counter().peak : 0;
}

extern "C" void ext_poseidon_destroy(void *user, HefraStatus *status) {
    boundary(status, [&] {
        std::unique_ptr<Engine> engine(static_cast<Engine *>(user));
        if (engine) engine->run([&] { engine->state.reset(); });
    });
}

extern "C" void ext_poseidon_add_pair(const HefraHostCallContext *b, const HefraHostCallArgs *a,
                                      void *user, HefraStatus *s) { invoke(Op::Add, b, a, user, s); }
extern "C" void ext_poseidon_multiply_plain_pair(const HefraHostCallContext *b, const HefraHostCallArgs *a,
                                                 void *user, HefraStatus *s) { invoke(Op::Multiply, b, a, user, s); }
extern "C" void ext_poseidon_rotate(const HefraHostCallContext *b, const HefraHostCallArgs *a,
                                    void *user, HefraStatus *s) { invoke(Op::Rotate, b, a, user, s); }
extern "C" void ext_poseidon_relin_x2(const HefraHostCallContext *b, const HefraHostCallArgs *a,
                                      void *user, HefraStatus *s) { invoke(Op::RelinX2, b, a, user, s); }
extern "C" void ext_poseidon_hoisted_batch(const HefraHostCallContext *b, const HefraHostCallArgs *a,
                                           void *user, HefraStatus *s) { invoke(Op::Hoist, b, a, user, s); }
