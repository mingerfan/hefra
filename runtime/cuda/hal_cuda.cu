// Driver-only HAL. In particular there is no runtime compiler, PTX fallback,
// default-stream submission or implicit change to the caller's current device.
#include "hefra_rt/hal.h"
#include "hefra_rt/bundle.h"

#include <cuda.h>
#include <elf.h>

#include <algorithm>
#include <cstring>
#include <exception>
#include <map>
#include <new>
#include <set>
#include <string_view>

namespace hefra::rt {
namespace {
HefraStatus invalid(const char *message) { return status(HEFRA_STATUS_INVALID_ARGUMENT, message); }
HefraStatus malformed(const char *message) { return status(HEFRA_STATUS_VERIFICATION_FAILED, message); }
HefraStatus unsupported(const char *message) { return status(HEFRA_STATUS_UNSUPPORTED, message); }

HefraStatus driver(CUresult r, const char *op) noexcept {
  if (r == CUDA_SUCCESS) return status();
  const char *name = nullptr;
  cuGetErrorName(r, &name);
  auto code = HEFRA_STATUS_DEVICE_ERROR;
  if (r == CUDA_ERROR_OUT_OF_MEMORY) code = HEFRA_STATUS_OUT_OF_MEMORY;
  if (r == CUDA_ERROR_NOT_FOUND || r == CUDA_ERROR_NO_DEVICE) code = HEFRA_STATUS_NOT_FOUND;
  if (r == CUDA_ERROR_INVALID_DEVICE) code = HEFRA_STATUS_INVALID_ARGUMENT;
  auto s = status(code);
  std::snprintf(s.message, sizeof(s.message), "%s: %s (%d)", op, name ? name : "CUDA error", int(r));
  return s;
}
#define CU_TRY(expr) do { CUresult r_ = (expr); if (r_ != CUDA_SUCCESS) return driver(r_, #expr); } while (false)
#define HAL_TRY(expr) do { auto s_ = (expr); if (s_.code != HEFRA_STATUS_OK) return s_; } while (false)

// Destructors and Backend::free have no status channel.
void cleanup(HefraStatus s) noexcept {
  if (s.code != HEFRA_STATUS_OK) std::fprintf(stderr, "hefra CUDA cleanup: %s\n", s.message);
}

template<class F> HefraStatus checked(F &&f) noexcept {
  try { return f(); }
  catch (const std::bad_alloc &) { return status(HEFRA_STATUS_OUT_OF_MEMORY, "CUDA HAL host allocation"); }
  catch (const std::exception &e) { return status(HEFRA_STATUS_INTERNAL, e.what()); }
  catch (...) { return status(HEFRA_STATUS_INTERNAL, "exception in CUDA HAL callback"); }
}

struct Context {
  CUdevice dev{};
  CUcontext ctx{}; // one retained primary-context reference, never a borrowed current context
  int sm{}, max_threads{}, max_shared{};
  Dim3 max_block{}, max_grid{};

  ~Context() {
    if (ctx) cleanup(driver(cuDevicePrimaryCtxRelease(dev), "cuDevicePrimaryCtxRelease"));
  }
  template<class F> HefraStatus current(F &&f) const noexcept {
    CU_TRY(cuCtxPushCurrent(ctx));
    auto s = checked(std::forward<F>(f));
    CUcontext popped{};
    auto pop = driver(cuCtxPopCurrent(&popped), "cuCtxPopCurrent");
    if (pop.code == HEFRA_STATUS_OK && popped != ctx)
      pop = status(HEFRA_STATUS_INTERNAL, "CUDA current context stack unbalanced");
    return s.code == HEFRA_STATUS_OK ? pop : s;
  }
  template<class F> HefraStatus on_stream(void *raw, F &&f) const {
    if (!raw) return invalid("explicit CUDA stream required");
    return current([&] {
      auto stream = static_cast<CUstream>(raw);
      CUcontext owner{};
      CU_TRY(cuStreamGetCtx(stream, &owner));
      if (owner != ctx) return invalid("stream belongs to a different CUDA context");
      return f(stream);
    });
  }
  HefraStatus probe(int ordinal) {
    if (ordinal < 0) return invalid("negative CUDA device ordinal");
    CU_TRY(cuInit(0));
    CU_TRY(cuDeviceGet(&dev, ordinal));
    int major, minor;
    CU_TRY(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev));
    CU_TRY(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev));
    sm = major * 10 + minor;
    CU_TRY(cuDeviceGetAttribute(&max_threads, CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK, dev));
    int optin;
    CU_TRY(cuDeviceGetAttribute(&max_shared, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK, dev));
    CU_TRY(cuDeviceGetAttribute(&optin, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, dev));
    max_shared = std::max(max_shared, optin);
    constexpr CUdevice_attribute grid[] = {CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X, CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y,
                                          CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z};
    constexpr CUdevice_attribute block[] = {CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X, CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y,
                                           CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z};
    for (int i = 0; i < 3; ++i) {
      int g, b;
      CU_TRY(cuDeviceGetAttribute(&g, grid[i], dev));
      CU_TRY(cuDeviceGetAttribute(&b, block[i], dev));
      max_grid[i] = g; max_block[i] = b;
    }
    return driver(cuDevicePrimaryCtxRetain(&ctx, dev), "cuDevicePrimaryCtxRetain");
  }
};
using Ctx = std::shared_ptr<Context>;

struct Event final : detail::NativeEvent {
  explicit Event(Ctx c) : c(std::move(c)) {}
  Ctx c;
  CUevent handle{};
  ~Event() override {
    if (handle) cleanup(c->current([&] { return driver(cuEventDestroy(handle), "cuEventDestroy"); }));
  }
  HefraStatus query(bool &ready) override {
    ready = false;
    return c->current([&] {
      auto r = cuEventQuery(handle);
      ready = r == CUDA_SUCCESS;
      return r == CUDA_ERROR_NOT_READY ? status() : driver(r, "cuEventQuery");
    });
  }
  HefraStatus synchronize() override {
    return c->current([&] { return driver(cuEventSynchronize(handle), "cuEventSynchronize"); });
  }
};

struct Stream final : detail::NativeStream {
  explicit Stream(Ctx c) : c(std::move(c)) {}
  Ctx c;
  CUstream handle{};
  ~Stream() override {
    if (handle) cleanup(c->current([&] { return driver(cuStreamDestroy(handle), "cuStreamDestroy"); }));
  }
  HefraStatus wait(detail::NativeEvent &e) override {
    auto *event = dynamic_cast<Event *>(&e);
    if (!event) return invalid("CUDA stream cannot wait on a non-CUDA event");
    // CUDA permits a stream to wait on an event from a different context.
    return c->current([&] { return driver(cuStreamWaitEvent(handle, event->handle, 0), "cuStreamWaitEvent"); });
  }
  HefraStatus enqueue(const QueueCallback &cb) override {
    if (!cb) return invalid("empty CUDA queue callback");
    return c->current([&] { return cb(handle); });
  }
  HefraStatus record(detail::NativeEvent &e) override {
    auto *event = dynamic_cast<Event *>(&e);
    if (!event || event->c->ctx != c->ctx) return invalid("event/stream context mismatch");
    return c->current([&] { return driver(cuEventRecord(event->handle, handle), "cuEventRecord"); });
  }
  HefraStatus synchronize() override {
    return c->current([&] { return driver(cuStreamSynchronize(handle), "cuStreamSynchronize"); });
  }
};

static_assert(sizeof(CUdeviceptr) == sizeof(uint64_t));
CUdeviceptr address(const void *p) { return reinterpret_cast<uintptr_t>(p); }

class CudaBackend final : public detail::Backend {
  // Map by published (aligned) base, not cuMemAlloc's possibly padded range.
  struct Allocation { CUdeviceptr raw; uint64_t length; };
  std::map<CUdeviceptr, Allocation> allocations_;
  std::mutex mutex_;
  bool contains(CUdeviceptr p, uint64_t bytes) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = allocations_.upper_bound(p);
    if (it == allocations_.begin()) return false;
    --it;
    auto offset = p - it->first;
    return offset <= it->second.length && bytes <= it->second.length - offset;
  }
public:
  explicit CudaBackend(Ctx c) : c(std::move(c)) {}
  const Ctx c;
  ~CudaBackend() override {
    if (!allocations_.empty()) cleanup(c->current([&] {
      for (const auto &a : allocations_) cleanup(driver(cuMemFree(a.second.raw), "cuMemFree"));
      return status();
    }));
  }
  bool cuda() const noexcept override { return true; }
  void *cuda_context() const noexcept override { return c->ctx; }
  HefraStatus allocate(uint64_t bytes, uint32_t align, void *&out) override {
    if (!bytes || !align || (align & (align - 1))) return invalid("invalid CUDA size or alignment");
    const uint64_t mask = align - 1;
    const uint64_t pad = align > 256 ? mask : 0; // cuMemAlloc guarantees 256-byte alignment
    if (bytes > SIZE_MAX - pad) return invalid("CUDA allocation size overflow");
    void *result{};
    auto s = c->current([&] {
      CUdeviceptr raw;
      CU_TRY(cuMemAlloc(&raw, bytes + pad));
      struct Rollback {
        CUdeviceptr raw;
        ~Rollback() { if (raw) cleanup(driver(cuMemFree(raw), "cuMemFree")); }
      } rollback{raw};
      auto delta = (-raw) & mask;
      if (delta > pad || raw > UINT64_MAX - delta || raw + delta > UINT64_MAX - bytes)
        return invalid("CUDA allocation address overflow or misalignment");
      auto base = raw + delta;
      std::lock_guard<std::mutex> lock(mutex_);
      if (!allocations_.emplace(base, Allocation{raw, bytes}).second)
        return status(HEFRA_STATUS_INTERNAL, "duplicate live CUDA address");
      rollback.raw = 0;
      result = reinterpret_cast<void *>(static_cast<uintptr_t>(base));
      return status();
    });
    if (s.code == HEFRA_STATUS_OK) out = result;
    else if (result) free(result);
    return s;
  }
  void free(void *p) noexcept override {
    if (!p) return;
    cleanup(c->current([&] {
      CUdeviceptr raw;
      {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = allocations_.find(address(p));
        if (it == allocations_.end()) return invalid("free of unknown CUDA allocation");
        raw = it->second.raw;
        allocations_.erase(it);
      }
      return driver(cuMemFree(raw), "cuMemFree");
    }));
  }
  HefraStatus copy(void *stream, void *dst, const void *src, uint64_t bytes) override {
    auto d = address(dst), s = address(src);
    return c->on_stream(stream, [&](CUstream st) {
      if (!contains(d, bytes) || !contains(s, bytes)) return invalid("CUDA copy outside allocation");
      if (!bytes || d == s) return status();
      if ((d < s ? s-d : d-s) < bytes) return invalid("overlapping CUDA buffer copy");
      return driver(cuMemcpyDtoDAsync(d, s, bytes, st), "cuMemcpyDtoDAsync");
    });
  }
  HefraStatus fill(void *stream, void *dst, uint64_t bytes, uint64_t pattern) override {
    auto d = address(dst);
    return c->on_stream(stream, [&](CUstream st) {
      if (!contains(d, bytes)) return invalid("CUDA fill outside allocation");
      if (!bytes) return status();
      auto low = static_cast<unsigned char>(pattern);
      if (pattern == low * UINT64_C(0x0101010101010101))
        return driver(cuMemsetD8Async(d, low, bytes, st), "cuMemsetD8Async");
      // Seed at the start of this span, then grow using disjoint ordered D2D
      // copies. No unaligned word stores, temporary pinned buffers or JIT kernel.
      uint64_t done = std::min<uint64_t>(bytes, 8);
      for (uint64_t i = 0; i < done; ++i)
        CU_TRY(cuMemsetD8Async(d + i, static_cast<unsigned char>(pattern >> (8*i)), 1, st));
      while (done < bytes) {
        auto n = std::min(done, bytes - done);
        CU_TRY(cuMemcpyDtoDAsync(d + done, d, n, st));
        done += n;
      }
      return status();
    });
  }
  HefraStatus stream(std::unique_ptr<detail::NativeStream> &out) override {
    return checked([&] {
      auto s = std::make_unique<Stream>(c);
      HAL_TRY(c->current([&] { return driver(cuStreamCreate(&s->handle, CU_STREAM_NON_BLOCKING), "cuStreamCreate"); }));
      out = std::move(s);
      return status();
    });
  }
  HefraStatus event(std::unique_ptr<detail::NativeEvent> &out) override {
    return checked([&] {
      auto e = std::make_unique<Event>(c);
      HAL_TRY(c->current([&] { return driver(cuEventCreate(&e->handle, CU_EVENT_DISABLE_TIMING), "cuEventCreate"); }));
      out = std::move(e);
      return status();
    });
  }
};

// The caller's image (including its ELF tables) need not be aligned.
template<class T> T read_word(const uint8_t *p) {
  T value;
  std::memcpy(&value, p, sizeof(value));
  return value;
}
struct Bytes { const uint8_t *p{}; size_t n{}; };
struct Cubin {
  uint32_t features{};
#if CUDA_VERSION < 12040
  std::map<std::string_view, Bytes> info; // borrowed until load_cuda_cubin returns
#endif
};

// Both .nv.compat and .nv.info use four-byte attribute headers. Only
// EIFMT_SVAL has trailing bytes; its inline halfword is their byte count.
template<class F> HefraStatus attributes(Bytes b, F visit) {
  while (b.n) {
    if (b.n < 4) return malformed("truncated CUDA attribute header");
    unsigned fmt = b.p[0], tag = b.p[1], value = read_word<uint16_t>(b.p + 2);
    if (fmt < 1 || fmt > 4) return unsupported("unknown CUDA attribute format");
    size_t extra = fmt == 4 ? value : 0;
    if (extra > b.n - 4) return malformed("truncated CUDA attribute value");
    HAL_TRY(visit(fmt, tag, value, b.p + 4));
    b.p += 4 + extra;
    b.n -= 4 + extra;
  }
  return status();
}

// CUDA 13.x ptxas emits identical e_flags for sm_90 and sm_90a. It is
// CUDA_ACCELERATOR_TARGET (BVAL 9), NOT ISA_CLASS (1 in both), that differs.
HefraStatus compat_features(Bytes b, bool old_layout, uint32_t &features) {
  bool seen[15]{};
  HAL_TRY(attributes(b, [&](unsigned fmt, unsigned tag, unsigned value, const uint8_t *) {
    if (tag >= 15 || seen[tag]) return unsupported("unknown or duplicate CUDA compatibility attribute");
    seen[tag] = true;
    switch (tag) {
    case 9: // CUDA_ACCELERATOR_TARGET
      if (fmt != 2 || value > 1 || old_layout) return unsupported("unknown CUDA accelerator target");
      features = value;
      break;
    case 12: // CUDA_INTERNAL_TARGET; not a public dispatch target
      if (fmt != 2 || value != 0) return unsupported("internal CUDA target");
      break;
    // Known ISA/instruction/finalizer properties, not target suffixes. The
    // driver still has to accept the actual binary on this exact device.
    case 2: case 3: case 5: case 6:
      if (fmt != 2) return malformed("expected CUDA byte attribute");
      break;
    case 7: case 13: case 14:
      if (fmt != 3) return malformed("expected CUDA halfword attribute");
      break;
    case 11:
      if (fmt != 4 || value != 8) return malformed("invalid CUDA finalizer attribute");
      break;
    default: return unsupported("unverified CUDA compatibility attribute");
    }
    return status();
  }));
  // Only the cuver v1 layout uses the already-checked header flag instead.
  if (old_layout ? !(seen[2] && seen[6]) : !seen[9]) return malformed("missing CUDA target metadata");
  return status();
}

// cuFuncGetParamInfo first appeared in the 12.4 driver headers. 11.8 and
// 12.2 both need the per-ordinal .nv.info checks (not just total area size).
#if CUDA_VERSION < 12040
HefraStatus check_params(const Cubin &cubin, const KernelContract &k) {
  auto it = cubin.info.find(k.name);
  if (it == cubin.info.end() || !it->second.n) return malformed("missing CUDA entry parameter metadata");
  size_t count = k.access.size() + k.constants, found = 0;
  std::vector<bool> seen(count);
  bool have_size = false;
  HAL_TRY(attributes(it->second, [&](unsigned fmt, unsigned tag, unsigned value, const uint8_t *p) {
    if (tag == 0x19) { // EIATTR_CBANK_PARAM_SIZE
      if (have_size || fmt != 3 || value != count * 8) return malformed("unexpected CUDA parameter area size");
      have_size = true;
    } else if (tag == 0x0a) { // EIATTR_PARAM_CBANK: symbol index, base and size
      if (fmt != 4 || value != 8 || read_word<uint16_t>(p + 6) != count * 8)
        return malformed("unexpected CUDA parameter bank");
    } else if (tag == 0x17) { // EIATTR_KPARAM_INFO: index, ordinal, offset, packed size/flags
      if (fmt != 4 || value != 12) return malformed("invalid CUDA KPARAM_INFO");
      unsigned i = read_word<uint16_t>(p + 4), off = read_word<uint16_t>(p + 6);
      if (i >= count || seen[i] || off != i * 8 || (read_word<uint32_t>(p + 8) >> 18) != 8)
        return malformed("expected distinct packed 64-bit CUBIN parameters");
      seen[i] = true;
      ++found;
    }
    return status();
  }));
  if (found != count || (count && !have_size)) return malformed("incomplete CUBIN parameter metadata");
  return status();
}
#endif

// cuModuleLoadData auto-detects PTX/fatbins and takes NO length. Only pass it
// a final CUDA executable ELF whose file-backed extents fit in the supplied
// span. The native code itself must come from a trusted, digest-checked bundle.
HefraStatus check_cubin(const void *image, size_t bytes, int sm, Cubin &out) {
  if (!image || bytes < sizeof(Elf64_Ehdr)) return malformed("expected an ELF64 CUBIN");
  auto *data = static_cast<const uint8_t *>(image);
  auto h = read_word<Elf64_Ehdr>(data);
  if (std::memcmp(h.e_ident, ELFMAG, SELFMAG) || h.e_ident[EI_CLASS] != ELFCLASS64 ||
      h.e_ident[EI_DATA] != ELFDATA2LSB || h.e_ident[EI_VERSION] != EV_CURRENT ||
      h.e_type != ET_EXEC || h.e_machine != EM_CUDA || h.e_ehsize != sizeof(h))
    return malformed("only final little-endian ELF64 CUDA CUBINs are accepted");

  bool legacy = h.e_ident[EI_OSABI] == 0x33 && h.e_ident[EI_ABIVERSION] == 7;
  bool modern = h.e_ident[EI_OSABI] == 0x41 && h.e_ident[EI_ABIVERSION] == 8;
  if (!legacy && !modern) return unsupported("unknown CUDA ELF target encoding");
  int binary_sm = (h.e_flags >> (legacy ? 0 : 8)) & 0xff;
  if (binary_sm != sm) return unsupported("CUBIN does not target the exact device SM");

  auto fits = [bytes](uint64_t offset, uint64_t n) { return offset <= bytes && n <= bytes - offset; };
  if (!h.e_shnum || h.e_shstrndx == SHN_UNDEF || h.e_shstrndx >= h.e_shnum ||
      h.e_shoff < sizeof(h) || h.e_shentsize != sizeof(Elf64_Shdr) ||
      !fits(h.e_shoff, uint64_t(h.e_shnum) * sizeof(Elf64_Shdr)) ||
      !h.e_phnum || h.e_phnum == PN_XNUM || h.e_phoff < sizeof(h) || h.e_phentsize != sizeof(Elf64_Phdr) ||
      !fits(h.e_phoff, uint64_t(h.e_phnum) * sizeof(Elf64_Phdr)))
    return malformed("invalid CUBIN header tables");
  auto section = [&](unsigned i) { return read_word<Elf64_Shdr>(data + h.e_shoff + i*sizeof(Elf64_Shdr)); };
  auto str = section(h.e_shstrndx);
  if (str.sh_type != SHT_STRTAB || (str.sh_flags & SHF_COMPRESSED) || !str.sh_size || !fits(str.sh_offset, str.sh_size) ||
      data[str.sh_offset + str.sh_size - 1] != 0) return malformed("invalid CUBIN section names");
  auto names = reinterpret_cast<const char *>(data + str.sh_offset);
  Bytes compat{};
  unsigned compat_index = 0, cuver_link = 0;
  for (unsigned i = 0; i < h.e_shnum; ++i) {
    auto sh = section(i);
    if (sh.sh_type != SHT_NOBITS && !fits(sh.sh_offset, sh.sh_size)) return malformed("truncated CUBIN section");
    if (sh.sh_name >= str.sh_size) return malformed("invalid CUBIN section name");
    std::string_view name(names + sh.sh_name);
    if (name == ".nv.compat" || sh.sh_type == 0x70000086) {
      if (compat.p || name != ".nv.compat" || sh.sh_type != 0x70000086 || (sh.sh_flags & SHF_COMPRESSED))
        return malformed("invalid CUDA compatibility section");
      compat = {data + sh.sh_offset, size_t(sh.sh_size)};
      compat_index = i;
    } else if (modern && name == ".note.nv.cuver") {
      if (sm < 100 || cuver_link || !sh.sh_info || sh.sh_type != SHT_NOTE || sh.sh_size != 36)
        return malformed("invalid CUDA version note");
      const auto *p = data + sh.sh_offset;
      auto note = read_word<Elf64_Nhdr>(p);
      if (note.n_namesz != 12 || note.n_descsz != 12 || note.n_type != 1000 ||
          std::memcmp(p + 12, "NVIDIA Corp", 12) || read_word<uint16_t>(p + 24) != 1)
        return unsupported("unknown CUDA version note");
      cuver_link = sh.sh_info;
    }
#if CUDA_VERSION < 12040
    if (name.substr(0, 9) == ".nv.info.") {
      if (sh.sh_type != 0x70000000 || (sh.sh_flags & SHF_COMPRESSED) || sh.sh_info >= h.e_shnum)
        return malformed("invalid CUDA entry metadata section");
      auto text = section(sh.sh_info);
      if (text.sh_type != SHT_PROGBITS || !(text.sh_flags & SHF_EXECINSTR) || text.sh_name >= str.sh_size)
        return malformed("invalid CUDA entry code section");
      std::string_view code(names + text.sh_name), symbol = name.substr(9);
      if (code.substr(0, 6) != ".text." || code.substr(6) != symbol ||
          !out.info.emplace(symbol, Bytes{data + sh.sh_offset, size_t(sh.sh_size)}).second)
        return malformed("ambiguous CUDA entry metadata");
    }
#endif
  }
  for (unsigned i = 0; i < h.e_phnum; ++i) {
    auto ph = read_word<Elf64_Phdr>(data + h.e_phoff + i*sizeof(Elf64_Phdr));
    if (!fits(ph.p_offset, ph.p_filesz)) return malformed("truncated CUBIN segment");
  }
  if (legacy) {
    if (compat.p || (h.e_flags & ~0x00ff1fffu)) return unsupported("unknown legacy CUDA target flags");
    out.features = (h.e_flags & 0x800) != 0; // EF_CUDA_ACCELERATORS in ABI 7
  } else {
    // Known final ABI 8 flag words, excluding the real SM. In particular
    // reject bit 3: 12.8/12.9 use it for Blackwell 'a', not Hopper 'a'.
    uint32_t format = h.e_flags & ~0xff00u;
    if (format != 0x06000004 && format != 0x06000002) return unsupported("unknown CUDA ELF flags");
    if (cuver_link && cuver_link != compat_index) return malformed("invalid CUDA compatibility link");
    if (sm >= 90) HAL_TRY(compat_features(compat, cuver_link != 0, out.features));
    else if (compat.p) return unsupported("unexpected CUDA compatibility section");
  }
  if (out.features && sm != 90) return unsupported("only the sm_90a accelerator target is supported");
  return status();
}

struct Module {
  explicit Module(Ctx c) : c(std::move(c)) {}
  Ctx c;
  CUmodule handle{};
  ~Module() {
    if (handle) cleanup(c->current([&] { return driver(cuModuleUnload(handle), "cuModuleUnload"); }));
  }
};
struct Function { CUfunction handle{}; int max_threads{}; };

HefraStatus check_block(const Context &c, const Function &fn, const Dim3 &block) {
  // Divide the remaining budget: three caller-supplied uint32s need not
  // have a representable product, even in uint64_t.
  unsigned budget = std::min(c.max_threads, fn.max_threads);
  for (int i = 0; i < 3; ++i) {
    if (!block[i] || block[i] > c.max_block[i] || block[i] > budget) return invalid("CUDA block limit exceeded");
    budget /= block[i];
  }
  return status();
}

HefraStatus prepare_function(const Module &module, const KernelContract &k, Function &fn) {
  CU_TRY(cuModuleGetFunction(&fn.handle, module.handle, k.name.c_str()));
#if CUDA_VERSION >= 12040
  CU_TRY(cuFuncLoad(fn.handle));
#endif
  CU_TRY(cuFuncGetAttribute(&fn.max_threads, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, fn.handle));
  int binary, stat, dynamic;
  CU_TRY(cuFuncGetAttribute(&binary, CU_FUNC_ATTRIBUTE_BINARY_VERSION, fn.handle));
  if (binary != module.c->sm) return unsupported("function binary version mismatch");
  if (k.fixed_block != Dim3{}) HAL_TRY(check_block(*module.c, fn, k.fixed_block));
  if (module.c->sm >= 90) {
    int explicit_cluster, cluster_width;
    CU_TRY(cuFuncGetAttribute(&explicit_cluster, CU_FUNC_ATTRIBUTE_CLUSTER_SIZE_MUST_BE_SET, fn.handle));
    CU_TRY(cuFuncGetAttribute(&cluster_width, CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_WIDTH, fn.handle));
    if (explicit_cluster || cluster_width) return unsupported("cluster launches not in dispatch ABI v1");
  }
  CU_TRY(cuFuncGetAttribute(&stat, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, fn.handle));
  CU_TRY(cuFuncGetAttribute(&dynamic, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, fn.handle));
  if (stat < 0 || dynamic < 0 || uint64_t(stat) + k.max_shared > uint64_t(module.c->max_shared))
    return malformed("CUBIN shared-memory contract exceeds device limit");
  if (k.max_shared > static_cast<unsigned>(dynamic))
    CU_TRY(cuFuncSetAttribute(fn.handle, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, k.max_shared));

#if CUDA_VERSION >= 12040
  size_t count = k.access.size() + k.constants;
#if CUDA_VERSION >= 13020
  size_t actual;
  CU_TRY(cuFuncGetParamCount(fn.handle, &actual));
  if (actual != count) return malformed("CUBIN parameter count does not match sidecar");
#else
  // CUDA 12.4+ exposes offsets and sizes but older drivers have no count query.
  size_t off, size;
  auto r = cuFuncGetParamInfo(fn.handle, count, &off, &size);
  if (r == CUDA_SUCCESS) return malformed("extra CUBIN parameter");
  if (r != CUDA_ERROR_INVALID_VALUE) return driver(r, "cuFuncGetParamInfo");
#endif
  for (size_t i = 0; i < count; ++i) {
    size_t off, size;
    CU_TRY(cuFuncGetParamInfo(fn.handle, i, &off, &size));
    if (off != 8*i || size != 8) return malformed("expected packed 64-bit CUBIN parameters");
  }
#endif
  return status();
}

class CudaExecutable final : public HefraExecutable {
  std::unique_ptr<Module> module_;
  std::vector<Function> functions_;
public:
  CudaExecutable(Device d, std::vector<KernelContract> ks, std::unique_ptr<Module> m, std::vector<Function> fs)
    : HefraExecutable(std::move(d), std::move(ks)), module_(std::move(m)), functions_(std::move(fs)) {}
  HefraStatus validate_geometry(uint32_t ordinal, const Launch &l) const override {
    if (ordinal >= functions_.size()) return invalid("CUDA kernel ordinal out of bounds");
    const auto &k = kernels[ordinal];
    for (int i = 0; i < 3; ++i)
      if (!l.grid[i] || l.grid[i] > module_->c->max_grid[i]) return invalid("CUDA grid limit exceeded");
    if (k.fixed_block != Dim3{} && l.block != k.fixed_block) return invalid("CUDA fixed block mismatch");
    if (l.shared > k.max_shared) return invalid("CUDA dynamic shared-memory limit exceeded");
    return check_block(*module_->c, functions_[ordinal], l.block);
  }
  HefraStatus launch(void *stream, uint32_t ordinal, const Launch &l) const override {
    HAL_TRY(validate_geometry(ordinal, l));
    const auto &k = kernels[ordinal];
    if (l.pointers.size() != k.access.size() || l.lengths.size() != k.access.size() || l.constants.size() != k.constants)
      return invalid("CUDA launch parameter count mismatch");
    return module_->c->on_stream(stream, [&](CUstream st) {
      // launch consumes the host-side slots synchronously. The scheduler
      // separately owns their pointees (and this module) to GPU completion.
      std::vector<uint64_t> slots;
      slots.reserve(l.pointers.size() + l.constants.size());
      for (auto p : l.pointers) slots.push_back(address(p));
      slots.insert(slots.end(), l.constants.begin(), l.constants.end());
      std::vector<void *> params;
      params.reserve(slots.size());
      for (auto &v : slots) params.push_back(&v);
      return driver(cuLaunchKernel(functions_[ordinal].handle, l.grid[0], l.grid[1], l.grid[2],
                                   l.block[0], l.block[1], l.block[2], l.shared, st,
                                   params.empty() ? nullptr : params.data(), nullptr), "cuLaunchKernel");
    });
  }
};
} // namespace

HefraStatus detail::make_cuda_backend(int ordinal, std::shared_ptr<Backend> &out) {
  return checked([&] {
    auto c = std::make_shared<Context>();
    HAL_TRY(c->probe(ordinal));
    out = std::make_shared<CudaBackend>(std::move(c));
    return status();
  });
}

static HefraStatus link_cuda_cubin(Device d, const void *image, size_t bytes, const HefraCudaKernelMeta *entries,
                                   uint32_t entry_count, const LengthRules *rules, Executable &out) {
  auto *backend = d ? dynamic_cast<CudaBackend *>(d->backend().get()) : nullptr;
  if (!backend || !entries || !entry_count || (rules ? rules->size() != entry_count : entry_count > 16384))
    return invalid("invalid CUDA loader arguments");
  const auto &c = backend->c;
  return checked([&] {
    Cubin cubin;
    HAL_TRY(check_cubin(image, bytes, c->sm, cubin));
    std::vector<KernelContract> ks(entry_count);
    std::set<std::string> names;
    for (uint32_t i = 0; i < entry_count; ++i) {
      const auto &m = entries[i];
      if (m.abi_version != HEFRA_DISPATCH_ABI_VERSION || m.struct_size != sizeof(m))
        return malformed("invalid CUDA metadata version/size");
      if (m.target_sm != unsigned(c->sm) || m.target_feature_flags != cubin.features)
        return unsupported("CUDA sidecar must match the exact device SM and CUBIN target suffix");
      // Volta+ expands the argument area to 32764 bytes with CUDA >= 12.1.
      unsigned limit = c->sm >= 70 ? 32764 : 4096;
      if (uint64_t(m.binding_count) + m.constant_count > limit / 8) return malformed("CUDA parameter area too large");
      if (!rules && (m.binding_count > 4096 || m.constant_count > 64 || m.in_place_pair_count > 4096))
        return malformed("CUDA export exceeds HCK1 arity bounds");
      HAL_TRY(detail::read_contract(m, rules ? &(*rules)[i] : nullptr, ks[i]));
#if CUDA_VERSION < 12040
      HAL_TRY(check_params(cubin, ks[i]));
#endif
      if (!names.insert(ks[i].name).second) return malformed("duplicate CUDA entry name");
    }
    auto m = std::make_unique<Module>(c);
    std::vector<Function> fs(entry_count);
    HAL_TRY(c->current([&] {
      // No device attribute reports the 'a' suffix. Require driver acceptance
      // of this exact binary in the probed device's context, never a PTX JIT.
      CU_TRY(cuModuleLoadData(&m->handle, image));
      for (uint32_t i = 0; i < entry_count; ++i) HAL_TRY(prepare_function(*m, ks[i], fs[i]));
      return status();
    }));
    out = std::make_shared<CudaExecutable>(std::move(d), std::move(ks), std::move(m), std::move(fs));
    return status();
  });
}
HefraStatus load_cuda_cubin(Device d, const void *image, size_t bytes, const HefraCudaKernelMeta *entries,
                            uint32_t count, const LengthRules &rules, Executable &out) {
  return link_cuda_cubin(std::move(d), image, bytes, entries, count, &rules, out);
}
HefraStatus load_scheduled_cuda_cubin(Device d, const void *image, size_t bytes, const HefraCudaKernelMeta *entries,
                                      uint32_t count, Executable &out) {
  return link_cuda_cubin(std::move(d), image, bytes, entries, count, nullptr, out);
}
#undef CU_TRY
#undef HAL_TRY
} // namespace hefra::rt
