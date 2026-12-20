#include "Batch.h"
#include "llvm/Support/Endian.h"
#include "llvm/Support/SHA256.h"
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <fcntl.h>
#include <cstring>
#include <map>
#include <semaphore.h>
#include <set>
#include <sys/stat.h>
#include <unistd.h>

namespace hefra::compiler {
// F0 supplies makeThreadPool, not a parallel-for. Keep only one long-lived
// job per worker in its queue, so plan state never crosses worker boundaries.
template <class Fn> static void runBoundedPool(CompileLimits limits, Fn worker) {
  auto pool = makeThreadPool(limits);
  if (!pool)
    return worker();
  std::vector<std::shared_future<void>> futures;
  for (unsigned i = 0; i < pool->getMaxConcurrency(); ++i)
    futures.push_back(pool->async(worker));
  pool->wait();
  for (auto &future : futures)
    future.get();
}

namespace offline {
namespace {
// Only borrowed-file syscalls consume I/O credits. In particular a low
// io_depth does not serialize FFT, replay or SHA on a large spooled batch.
class IoCredits {
  sem_t permits;
  bool enabled = false;

public:
  bool init(unsigned depth) { return enabled = sem_init(&permits, 0, depth) == 0; }
  ~IoCredits() {
    if (enabled)
      sem_destroy(&permits);
  }
  template <class Fn> bool transfer(Fn fn) {
    if (!enabled)
      return fn();
    while (sem_wait(&permits))
      if (errno != EINTR)
        return false;
    bool ok = fn();
    sem_post(&permits);
    return ok;
  }
};

bool readAt(int fd, uint64_t offset, void *dst, size_t size) {
  auto *p = static_cast<uint8_t *>(dst);
  while (size) {
    ssize_t n = pread(fd, p, size, offset);
    if (n < 0 && errno == EINTR)
      continue;
    if (n <= 0)
      return false;
    size -= n;
    offset += n;
    p += n;
  }
  return true;
}

using namespace llvm::support::endian;
using llvm::StringRef;
constexpr size_t Header = 16, Record = 40, Result = 48;
constexpr uint32_t MaxLimbs = 1024;

BatchResult invalid(StringRef message) {
  return BatchResult::failure(HEFRA_COMPILER_INVALID_ARGUMENT, message);
}
BatchResult failure(uint32_t i, const char *error, HefraCompilerStatus code = HEFRA_COMPILER_INVALID_ARGUMENT) {
  return BatchResult::failure(code, "Offline ordinal " + std::to_string(i) + ": " + error);
}
BatchResult memory(uint64_t needed) {
  return BatchResult::failure(HEFRA_COMPILER_MEMORY_LIMIT,
                              "Offline batch needs at least " + std::to_string(needed) + " working bytes");
}

bool writeRange(const Buffer &b, llvm::ArrayRef<uint8_t> data) {
  size_t done = 0;
  while (done < data.size()) {
    ssize_t n = pwrite(b.fd, data.data() + done, data.size() - done, b.offset + done);
    if (n < 0 && errno == EINTR)
      continue;
    if (n <= 0)
      return false;
    done += n;
  }
  return true;
}

// An fd is only an authorization for its declared range. Check aliases by
// inode (dup and hard links), and reject O_APPEND even for positional writes.
class Ranges {
  using File = std::pair<dev_t, ino_t>;
  std::set<File> inputs;
  std::map<File, std::map<uint64_t, uint64_t>> outputs;

public:
  bool check(const Buffer &b) {
    if (b.kind == HEFRA_COMPILER_BYTES)
      return true;
    struct stat st;
    int flags = fcntl(b.fd, F_GETFL);
    if (flags < 0 || fstat(b.fd, &st) || !S_ISREG(st.st_mode))
      return false;
    File id{st.st_dev, st.st_ino};
    uint64_t end = b.offset + b.size; // checked by Driver.cpp
    if (b.kind == HEFRA_COMPILER_READ_FD) {
      inputs.insert(id);
      return (flags & O_ACCMODE) != O_WRONLY && st.st_size >= 0 && end <= uint64_t(st.st_size) && !outputs.count(id);
    }
    if ((flags & O_ACCMODE) == O_RDONLY || (flags & O_APPEND) || inputs.count(id))
      return false;
    auto &ranges = outputs[id];
    auto pos = ranges.lower_bound(b.offset);
    if ((pos != ranges.end() && pos->first < end) || (pos != ranges.begin() && std::prev(pos)->second > b.offset))
      return false;
    ranges.emplace_hint(pos, b.offset, end);
    return true;
  }
};

bool inputDigest(const Buffer &b, Digest &digest) {
  if (b.kind == HEFRA_COMPILER_BYTES) {
    digest = llvm::SHA256::hash({static_cast<const uint8_t *>(b.data), size_t(b.size)});
    return true;
  }
  llvm::SHA256 hash;
  uint8_t chunk[4096];
  for (uint64_t offset = 0; offset < b.size;) {
    size_t n = std::min<uint64_t>(sizeof(chunk), b.size - offset);
    if (!readAt(b.fd, b.offset + offset, chunk, n))
      return false;
    hash.update({chunk, n});
    offset += n;
  }
  digest = hash.final();
  return true;
}

// The offsets/counts are canonical, not arbitrary subviews. These bounds
// also prove every product and sum below fits u64 (<=2^19 tasks, N<=2^16,
// L<=2^10, max 2^29 output bytes/task). No wire POD is dereferenced in situ.
const char *parse(StringRef row, StringRef basis, uint32_t &cursor, uint32_t i, const Buffer &src,
                  const Buffer &dst, Task &t) {
  auto field = [&](size_t j) { return read32le(row.data() + 4 * j); };
  t.kind = field(1);
  t.n = field(2);
  t.width = field(3);
  t.qCount = field(4);
  uint32_t p = field(5);
  t.flags = field(6);
  t.scaleBits = read64le(row.data() + 32);
  if (field(0) != i || field(7) != cursor)
    return "invalid ordinal or basis offset";
  if (!t.qCount || t.qCount > MaxLimbs || p > MaxLimbs - t.qCount || t.qCount + p > basis.size() / 8 - cursor)
    return "invalid ordered basis length";
  if (t.n < 2 || t.n > 65536 || (t.n & (t.n - 1)) || (t.width != 4 && t.width != 8) ||
      !t.scaleBits || t.scaleBits >= (uint64_t(2047) << 52))
    return "invalid ring, width or scale";
  switch (t.kind) {
  case Wide:
    if (t.flags & ~(Complex | Replay) || src.size != t.n * (t.flags & Complex ? 8 : 4))
      return "invalid wide flags or slot length";
    break;
  case Coeff:
    if (t.flags || p || t.qCount != 1 || !src.size || src.size % 8 || src.size > 4 * t.n)
      return "expected compact f64 slots and one scratch modulus";
    break;
  case Scalar:
    if (t.flags || p || src.size != 16)
      return "expected one complex monomial and a Q basis";
    break;
  default:
    return "unknown task kind";
  }
  t.size = t.kind == Coeff ? 8 * t.n : t.width * t.n * (t.qCount + p);
  if (dst.size != (dst.kind == HEFRA_COMPILER_BYTES ? 0 : t.size))
    return "invalid output size";
  t.primes.reserve(t.qCount + p);
  for (uint32_t j = 0; j < t.qCount + p; ++j) {
    auto q = read64le(basis.data() + 8ULL * cursor++);
    if (q <= 2 || q >= (1ULL << (t.width == 4 ? 32 : 60)) || q % (2 * t.n) != 1)
      return "invalid modulus for ring or width";
    t.primes.push_back(q);
  }
  return nullptr;
}
} // namespace

BatchResult run(const BatchInput &input) {
  StringRef control = input.control;
  if (!control.starts_with("HOFF"))
    return BatchResult::failure(HEFRA_COMPILER_UNSUPPORTED, "Offline: unrecognized control format");
  if (control.size() < Header || read32le(control.data() + 4) != 1)
    return invalid("truncated Offline header or unknown version");
  if (!llvm::sys::IsLittleEndianHost)
    return invalid("Offline requires a little-endian CPU runtime");
  uint32_t count = read32le(control.data() + 8), words = read32le(control.data() + 12);
  if (!count || count != input.inputs.size() || count != input.outputs.size() || words > uint64_t(count) * MaxLimbs ||
      control.size() != Header + uint64_t(count) * Record + uint64_t(words) * 8)
    return invalid("invalid Offline task, buffer or basis table length");
  StringRef basis = control.take_back(uint64_t(words) * 8);
  auto limits = input.limits;
  // Includes borrowed byte spans, parsed tables, single-flight index, report,
  // fd interval nodes, and BOTH the CAPI payload and nanobind's copy.
  uint64_t fixed = 8192 + 2 * control.size() + uint64_t(count) * 1024;
  if (fixed > limits.memoryBytes)
    return memory(fixed);
  uint64_t peak = 0, retained = 0;
  std::vector<Task> tasks(count);
  Ranges ranges;
  bool fileInputs = false, fileOutputs = false;
  uint32_t cursor = 0;
  for (uint32_t i = 0; i < count; ++i) {
    Task &t = tasks[i];
    const auto &src = input.inputs[i], &dst = input.outputs[i];
    auto row = control.substr(Header + i * Record, Record);
    if (auto *error = parse(row, basis, cursor, i, src, dst, t))
      return failure(i, error);
    if (!ranges.check(src) || !ranges.check(dst))
      return failure(i, "invalid or overlapping offline file range");
    if (src.kind == HEFRA_COMPILER_BYTES)
      fixed += src.size;
    if (dst.kind == HEFRA_COMPILER_BYTES) {
      t.offset = retained;
      retained += t.size;
    }
    fileInputs |= src.kind == HEFRA_COMPILER_READ_FD;
    fileOutputs |= dst.kind == HEFRA_COMPILER_WRITE_FD;
    // Runtime: 16NL twiddles, 36N roots/permutation, 40N FFT + coeff.
    // Also budget raw FD snapshot, planar slots, signed scratch, NTT + replay.
    uint64_t limbs = t.primes.size();
    peak = std::max(peak, 32768 + limbs * 32 + t.n * (128 + limbs * (16 + 2 * t.width)));
  }
  if (cursor != words)
    return invalid("unused Offline basis words");
  fixed += 2 * retained;
  if (fixed + peak > limits.memoryBytes)
    return memory(fixed + peak);

  // Exclude ordinal, basis offset and physical input/output location from
  // semantic identity. Only traverse leaders in deterministic first-use order.
  using Key = std::tuple<StringRef, uint64_t, StringRef, StringRef, Digest>;
  std::map<Key, uint32_t> first;
  std::vector<uint32_t> leaders;
  for (uint32_t i = 0; i < count; ++i) {
    Task &t = tasks[i];
    const auto &src = input.inputs[i];
    Digest digest{};
    StringRef literal;
    if (fileInputs) {
      if (!inputDigest(src, digest))
        return failure(i, "cannot read offline input range");
    } else {
      literal = StringRef(static_cast<const char *>(src.data), src.size);
    }
    StringRef fields = control.substr(Header + i * Record + 4, 24);
    StringRef primes(reinterpret_cast<const char *>(t.primes.data()), 8 * t.primes.size());
    auto [pos, inserted] = first.emplace(Key{fields, t.scaleBits, primes, literal, digest}, i);
    t.first = pos->second;
    if (inserted)
      leaders.push_back(i);
    else {
      t.next = tasks[t.first].next;
      tasks[t.first].next = i;
    }
  }
  limits.jobs = std::min<uint64_t>({limits.jobs, leaders.size(), (limits.memoryBytes - fixed) / peak});
  IoCredits io;
  if ((fileInputs || fileOutputs) && limits.jobs > limits.ioDepth && !io.init(limits.ioDepth))
    limits.jobs = limits.ioDepth;
  BatchResult result;
  result.requests.resize(retained);
  char *data = result.requests.data();
  std::atomic<size_t> next{0};
  runBoundedPool(limits, [&] {
    Encoder encoder;
    for (;;) {
      size_t index = next.fetch_add(1, std::memory_order_relaxed);
      if (index >= leaders.size())
        break;
      uint32_t i = leaders[index];
      Task &t = tasks[i];
      try {
        const auto &src = input.inputs[i];
        std::vector<uint8_t> file;
        const auto *raw = static_cast<const uint8_t *>(src.data);
        if (src.kind == HEFRA_COMPILER_READ_FD) {
          file.resize(src.size);
          if (!io.transfer([&] { return readAt(src.fd, src.offset, file.data(), file.size()); })) {
            t.error = "cannot read offline input range";
            continue;
          }
          raw = file.data();
        }
        t.error = encoder.encode(t, {raw, size_t(src.size)}, t.status);
        if (t.error)
          continue;
        auto bytes = encoder.bytes();
        t.digest = llvm::SHA256::hash(bytes);
        t.zero = std::all_of(bytes.begin(), bytes.end(), [](uint8_t v) { return !v; });
        for (uint32_t j = i; j != UINT32_MAX; j = tasks[j].next) {
          const auto &dst = input.outputs[j];
          if (dst.kind == HEFRA_COMPILER_BYTES)
            std::memcpy(data + tasks[j].offset, bytes.data(), bytes.size());
          else if (!io.transfer([&] { return writeRange(dst, bytes); }))
            tasks[j].error = "cannot write private offline output";
        }
      } catch (const std::bad_alloc &) {
        t.status = HEFRA_COMPILER_MEMORY_LIMIT;
        t.error = "cannot allocate encoding scratch";
      } catch (...) {
        t.status = HEFRA_COMPILER_INTERNAL_ERROR;
        t.error = "unexpected encoder failure";
      }
    }
  });

  size_t bitmap = (count + 7) / 8;
  result.report.resize(Header + bitmap + count * Result);
  char *report = result.report.data();
  std::memcpy(report, "HORP", 4);
  write32le(report + 4, 1);
  write32le(report + 8, count);
  write32le(report + 12, leaders.size());
  for (uint32_t i = 0; i < count; ++i) {
    const Task &t = tasks[i], &leader = tasks[t.first];
    if (t.error)
      return failure(i, t.error, t.status);
    if (leader.zero)
      report[Header + i / 8] |= 1u << (i % 8);
    char *row = report + Header + bitmap + i * Result;
    write32le(row, i);
    write32le(row + 4, t.first);
    write64le(row + 8, t.size);
    std::memcpy(row + 16, leader.digest.data(), 32);
  }
  return result;
}
} // namespace offline
} // namespace hefra::compiler
