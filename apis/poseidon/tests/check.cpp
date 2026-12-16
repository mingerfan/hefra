// Test client for check.py. One visible device, logical rank zero; no HAL internals.
#include "service.h"
#include <cuda.h>
#include <cuda_runtime.h>
#ifdef TEST_SESSION
#include <hefra_rt/bundle.h>
#include <hefra_rt/vm.h>
#endif

#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
using Words = std::vector<uint32_t>;
using Path = std::filesystem::path;
constexpr uint32_t n = 4096, limbs = 4, plane = n * limbs, words = 2 * plane;
constexpr uint32_t q[] = {4255252481, 4255645697, 4258922497, 4260364289}, p[] = {4261675009, 4264427521};

void check(bool ok, const char *msg) { if (!ok) throw std::runtime_error(msg); }
void check(HefraStatus s) { check(s.code == HEFRA_STATUS_OK, s.message); }
#ifndef TEST_SESSION
void cuda(cudaError_t status) { check(status == cudaSuccess, cudaGetErrorString(status)); }
#endif

std::array<uint8_t, 32> digest(const std::string &hex) {
    std::array<uint8_t, 32> result;
    check(hex.size() == 64, "expected SHA-256");
    for (size_t i = 0; i < result.size(); ++i) result[i] = std::stoul(hex.substr(2*i, 2), nullptr, 16);
    return result;
}
std::vector<uint8_t> bytes(const Path &path) {
    std::ifstream file(path, std::ios::binary);
    check(file.good(), "missing file");
    return {std::istreambuf_iterator<char>(file), {}};
}

#ifdef TEST_SESSION
// Actual hefra_session path. Count entries, not kernels or returned buffers.
unsigned calls[3]{};
template <unsigned I, HefraHostFn Fn>
void count(const HefraHostCallContext *ctx, const HefraHostCallArgs *args, void *user, HefraStatus *s) {
    ++calls[I];
    Fn(ctx, args, user, s);
}

void run(void *engine, const Path &test, const Path &model) {
    const char *allow[] = {"ext_poseidon_add_pair", "ext_poseidon_rotate", "ext_poseidon_hoisted_batch",
                           "hal.upload_rank", "hal.download_results", "hal.fence_join", "hal.fence_await",
                           "hal.dispatch_async", "hal.dispatch_range_async", "hal.fill_rank", "hal.copy_rank"};
    const HefraHostFn functions[] = {count<0, ext_poseidon_add_pair>, count<1, ext_poseidon_rotate>,
                                     count<2, ext_poseidon_hoisted_batch>};
    for (int i = 0; i < 3; ++i) {
        const auto *error = hefra_register_buffer_fn_v3(allow[i], functions[i], HEFRA_DTYPE_U32, engine);
        if (error) throw std::runtime_error(error);
    }
    unsigned plan, ordinal;
    std::string hex;
    std::ifstream(model / "approval.txt") >> plan >> ordinal >> hex;
    auto approved = digest(hex);
    auto data = bytes(model / "model.hefra");
    HefraPlanDeployment deployment{};
    deployment.plan_id = plan;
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
    check(hefra_session_open(data.data(), data.size(), &options, &session));
    for (int pass = 0; pass < 2; ++pass) {
        std::ifstream input(test / ("in" + std::to_string(pass)), std::ios::binary);
        std::ofstream output(test / ("out" + std::to_string(pass)), std::ios::binary);
        HefraVmRef *ins[2]{}, *outs[12]{};
        for (auto &ref : ins) {
            int64_t shape = words;
            HefraHostBufferView view{};
            ref = hefra_vm_alloc_host_view(HEFRA_DTYPE_U32, 1, &shape, &view);
            check(ref && view.is_writable && view.byte_length == words*4, "bad input view");
            input.read(static_cast<char *>(view.data), words*4);
            check(input.good(), "bad input");
        }
        HefraHostCallArgs args{nullptr, 0, ins, 2, nullptr, 0, outs, 12};
        check(hefra_session_invoke(session, ordinal, &args));
        for (auto *ref : outs) {
            HefraHostBufferView view{};
            check(hefra_vm_inspect_host_view(ref, &view) && view.dtype == HEFRA_DTYPE_U32 &&
                  view.byte_length == words*4, "bad result view");
            output.write(static_cast<const char *>(view.data), words*4);
            hefra_vm_ref_release(ref);
        }
        for (auto *ref : ins) hefra_vm_ref_release(ref);
    }
    check(hefra_session_close(session));
    hefra_session_destroy(session);
    check(calls[0] == 2 && calls[1] == 4 && calls[2] == 2, "wrong callback counts");
    std::cout << "Session: 2 invokes, 2 add_pair / 4 rotate / 2 hoisted_batch calls\n";
}
#else
// Direct callback exercise only: list stand-ins for the public get_shard function.
// The real registry, VM, arena and dependency graph are tested separately above.
constexpr uint32_t stride = plane + 13;
constexpr uint64_t moduli[] = {q[0], q[1], q[2], q[3]};
constexpr uint32_t indices[] = {0, 1, 2, 3};
struct Buffer {
    uint32_t *base;
    Buffer() {
        cuda(cudaMalloc(&base, (stride*2+1)*4));
        cuda(cudaMemset(base, 0xa5, (stride*2+1)*4));
    }
    ~Buffer() { cudaFree(base); }
    void put(const Words &x) {
        cuda(cudaMemcpy2D(base+1, stride*4, x.data(), plane*4, plane*4, 2, cudaMemcpyHostToDevice));
        // Pageable H2D may return after staging. Model the runtime's producer
        // fence before a callback starts reading on a non-blocking stream.
        cuda(cudaStreamSynchronize(nullptr));
    }
    Words get() const {
        Words x(stride*2+1);
        cuda(cudaMemcpy(x.data(), base, x.size()*4, cudaMemcpyDeviceToHost));
        check(x[0] == 0xa5a5a5a5, "wrote before subspan");
        for (auto i = plane; i < stride; ++i)
            check(x[1+i] == 0xa5a5a5a5 && x[1+stride+i] == 0xa5a5a5a5, "wrote padding");
        Words result(x.begin()+1, x.begin()+1+plane);
        result.insert(result.end(), x.begin()+1+stride, x.begin()+1+stride+plane);
        return result;
    }
};
using List = std::vector<HefraBufferShard>;
int32_t shard(const HefraHostCallContext *, const HefraVmRef *ref, unsigned i, unsigned r, HefraBufferShard *out) {
    const auto &list = *reinterpret_cast<const List *>(ref);
    if (r || i >= list.size()) return 0;
    *out = list[i];
    return 1;
}
void invoke(void *engine, HefraHostFn fn, std::vector<Buffer *> in, std::vector<Buffer *> out,
            const char *params = "{}", bool reject = false) {
    CUcontext context;
    check(cuCtxGetCurrent(&context) == CUDA_SUCCESS && context, "no current context");
    List lists[2];
    std::vector<HefraBufferPort> ports[2];
    double scale = std::sqrt(double(q[2])*q[3]*std::ldexp(1., 40));
    for (unsigned dir = 0; dir < 2; ++dir) {
        for (Buffer *buf : dir ? out : in) {
            const bool pt = fn == ext_poseidon_multiply_plain_pair && !dir && ports[dir].size() == 2;
            ports[dir].push_back({pt ? 1u : 2u, limbs, std::bit_cast<uint64_t>(pt ? 1. : scale), moduli, moduli});
            lists[dir].push_back({reinterpret_cast<HefraVmRef *>(buf), buf->base+1, context, 0, 7,
                                  HEFRA_BUFFER_CUDA, dir, limbs, indices, (stride+plane)*4, stride*4, n*4});
        }
    }
    HefraVmRef *refs[] = {reinterpret_cast<HefraVmRef *>(&lists[0]), reinterpret_cast<HefraVmRef *>(&lists[1])};
    HefraHostCallArgs args{nullptr, 0, refs, 2, nullptr, 0, nullptr, 0};
    HefraBufferCallContextV3 ctx{};
    ctx.base.abi_version = HEFRA_BUFFER_CALL_ABI_VERSION_V3;
    ctx.base.struct_size = sizeof(ctx);
    ctx.ring_degree = n; ctx.dtype = HEFRA_DTYPE_U32; ctx.rank_count = 1;
    ctx.input_count = in.size(); ctx.output_count = out.size();
    ctx.inputs = ports[0].data(); ctx.outputs = ports[1].data();
    ctx.params = params; ctx.params_size = std::strlen(params); ctx.get_shard = shard;
    HefraStatus status;
    fn(&ctx.base, &args, engine, &status);
    if (reject) check(status.code != HEFRA_STATUS_OK && status.message[0], "expected rejection");
    else check(status);
    CUcontext after;
    check(cuCtxGetCurrent(&after) == CUDA_SUCCESS && after == context, "context not restored");
}
Words combine(Words x, const Words &y, bool subtract = false) {
    for (unsigned i = 0; i < words; ++i) {
        uint64_t m = q[(i / n) % limbs];
        x[i] = (x[i] + (subtract ? m-y[i] : uint64_t(y[i]))) % m;
    }
    return x;
}
void run(void *engine, const Path &test) {
    Buffer x, y, z, a, b, c, d, e, batch[6];
    invoke(engine, ext_poseidon_add_pair, {&x,&y,&x,&y}, {&a,&a}, "{}", true);
    invoke(engine, ext_poseidon_rotate, {&x}, {&d}, "{\"step\":2}", true); // no direct key
    invoke(engine, ext_poseidon_rotate, {&x}, {&d}, "{\"step\":0}", true);
    for (int pass = 0; pass < 2; ++pass) {
        std::ifstream input(test / ("in" + std::to_string(pass)), std::ios::binary);
        std::ofstream output(test / ("out" + std::to_string(pass)), std::ios::binary);
        Words u(words), v(words);
        input.read(reinterpret_cast<char *>(u.data()), words*4);
        input.read(reinterpret_cast<char *>(v.data()), words*4);
        check(input.good(), "bad input");
        x.put(u); y.put(v); z.put(combine(u, v));
        invoke(engine, ext_poseidon_multiply_plain_pair, {&x,&y,&z}, {&a,&b});
        auto ax = a.get(), by = b.get(), pt = z.get();
        for (unsigned i = 0; i < words; ++i) {
            uint64_t factor = pt[i % plane], m = q[(i / n) % limbs];
            check(ax[i] == u[i]*factor % m && by[i] == v[i]*factor % m, "shared PT mismatch");
        }
        invoke(engine, ext_poseidon_add_pair, {&z,&x,&y,&y}, {&a,&b});
        c.put(combine(a.get(), b.get(), true));
        invoke(engine, ext_poseidon_rotate, {&c}, {&d}, "{\"step\":1}");
        invoke(engine, ext_poseidon_rotate, {&c}, {&e}, "{\"step\":-2}");
        invoke(engine, ext_poseidon_hoisted_batch, {&a,&b},
               {batch,batch+1,batch+2,batch+3,batch+4,batch+5}, "{\"steps\":[1,-2,3]}");
        check(x.get() == u && y.get() == v && z.get() == combine(u, v), "input mutation");
        auto emit = [&](const Words &w) { output.write(reinterpret_cast<const char *>(w.data()), words*4); };
        for (auto *buf : {&a,&b,&c,&d,&e}) emit(buf->get());
        for (auto &buf : batch) emit(buf.get());
        emit(combine(d.get(), e.get(), true));
    }
    std::cout << "Direct v3: padded subspans, repeated reads, shared PT, rejected alias and missing/zero steps\n";
}
#endif
} // namespace

int main(int argc, char **argv) try {
    check(argc >= 3, "use check.py");
    const Path root = argv[1];
    const auto package = bytes(root / "galois");
    auto sha = digest(argv[2]);
    HefraStatus status;
#ifndef TEST_SESSION
    void *pointwise = ext_poseidon_create(0, n, q, limbs, nullptr, 0, nullptr, 0, nullptr, &status);
    check(status);
    ext_poseidon_destroy(pointwise, &status);
    check(status);
#endif
    auto create = [&] { return ext_poseidon_create(0, n, q, limbs, p, 2, package.data(), package.size(),
                                                    sha.data(), &status); };
    sha[0] ^= 1;
    check(!create() && status.code != HEFRA_STATUS_OK, "unapproved package accepted");
    sha[0] ^= 1;
    const uint32_t wrong_p[] = {p[1], p[0]};
    check(!ext_poseidon_create(0, n, q, limbs, wrong_p, 2, package.data(), package.size(), sha.data(), &status)
          && status.code != HEFRA_STATUS_OK, "wrong context accepted");
    void *engine = create();
    check(status);
#ifdef TEST_SESSION
    check(argc == 4, "expected approved export");
    run(engine, root, argv[3]);
#else
    run(engine, root);
#endif
    const auto peak = ext_poseidon_peak_bytes(engine);
    check(peak > 0, "missing RMM statistics");
    std::cout << "Poseidon RMM peak live bytes: " << peak << '\n';
    ext_poseidon_destroy(engine, &status);
    check(status);
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
