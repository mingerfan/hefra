#include "Plan.h"
#include <algorithm>
#include <numeric>
#include <queue>
#include <tuple>

namespace hefra::compiler::physical {
namespace {
// AVL keyed by byte offset. `largest` lets first-fit discard a whole subtree
// without changing the address order (a best-fit tree would change the ABI).
struct Hole {
  using Ptr = std::unique_ptr<Hole>;
  uint64_t offset, size, largest;
  unsigned height = 1;
  Ptr child[2];

  Hole(uint64_t off, uint64_t n) : offset(off), size(n), largest(n) {}
  unsigned depth(int side) const {
    return child[side] ? child[side]->height : 0;
  }
  void update() {
    height = 1 + std::max(depth(0), depth(1));
    largest = size;
    for (const auto &p : child)
      if (p)
        largest = std::max(largest, p->largest);
  }
  static void rotate(Ptr &p, int side) {
    auto top = std::move(p->child[side]);
    p->child[side] = std::move(top->child[!side]);
    p->update();
    top->child[!side] = std::move(p);
    top->update();
    p = std::move(top);
  }
  // n == 0 removes a hole. Only ancestors of the changed key need repair.
  static void set(Ptr &p, uint64_t off, uint64_t n) {
    if (!p) {
      assert(n);
      p = std::make_unique<Hole>(off, n);
      return;
    }
    if (off != p->offset) {
      set(p->child[off > p->offset], off, n);
    } else if (n) {
      p->size = n;
    } else if (!p->child[0] || !p->child[1]) {
      auto keep = std::move(p->child[!p->child[0]]);
      p = std::move(keep);
      return;
    } else {
      auto *next = p->child[1].get();
      while (next->child[0])
        next = next->child[0].get();
      p->offset = next->offset;
      p->size = next->size;
      set(p->child[1], p->offset, 0);
    }
    p->update();
    int side = p->depth(1) > p->depth(0);
    if (p->depth(side) > p->depth(!side) + 1) {
      auto &heavy = p->child[side];
      if (heavy->depth(!side) > heavy->depth(side))
        rotate(heavy, !side);
      rotate(p, side);
    }
  }
};

struct FreeList {
  Hole::Ptr root;
  void release(uint64_t off, uint64_t size) {
    Hole *left = nullptr, *right = nullptr;
    for (auto *p = root.get(); p;) {
      (p->offset < off ? left : right) = p;
      p = p->child[p->offset < off].get();
    }
    // Save both endpoints before removal: AVL deletion may replace a key.
    auto begin = left && left->offset + left->size == off ? left->offset : off;
    if (right && off + size == right->offset) {
      size += right->size;
      Hole::set(root, right->offset, 0);
    }
    Hole::set(root, begin, off - begin + size);
  }
  uint64_t take(uint64_t size) {
    auto *p = root.get();
    for (;;) {
      if (p->child[0] && p->child[0]->largest >= size)
        p = p->child[0].get();
      else if (p->size >= size)
        break;
      else
        p = p->child[1].get();
    }
    auto off = p->offset, rest = p->size - size;
    Hole::set(root, off, 0);
    if (rest)
      Hole::set(root, off + size, rest);
    return off;
  }
};
} // namespace

llvm::Expected<uint64_t> pack(std::vector<Interval> &values) {
  std::vector<size_t> order(values.size());
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
    return std::tie(values[a].begin, a) < std::tie(values[b].begin, b);
  });
  using Live = std::tuple<int64_t, uint64_t, uint64_t>;
  std::priority_queue<Live, std::vector<Live>, std::greater<Live>> live;
  FreeList free;
  uint64_t high = 0;
  for (size_t id : order) {
    auto &v = values[id];
    if (!v.size || v.size % 4 || v.end < v.begin)
      return llvm::createStringError("invalid arena interval");
    while (!live.empty() && std::get<0>(live.top()) < v.begin) {
      auto [end, off, n] = live.top();
      live.pop();
      free.release(off, n);
    }
    if (free.root && free.root->largest >= v.size) {
      v.offset = free.take(v.size);
    } else {
      if (v.size > UINT64_MAX - high)
        return llvm::createStringError("arena byte offset overflow");
      v.offset = high;
      high += v.size;
    }
    live.emplace(v.end, v.offset, v.size);
  }
  return high;
}

BatchResult arena(Reader in, uint64_t budget) {
  uint32_t n = in.u32();
  if (!in.ok || in.data.size() != uint64_t(n) * 24)
    return invalid("invalid arena interval table");
  if (n > budget / 160)
    return exhausted();
  std::vector<Interval> values(n);
  for (auto &v : values)
    v = {int64_t(in.u64()), int64_t(in.u64()), in.u64()};
  auto high = pack(values);
  if (!high)
    return invalid(llvm::toString(high.takeError()));
  BatchResult out;
  Writer writer{out.report};
  writer.u64(*high);
  for (const auto &v : values)
    writer.u64(v.offset);
  return out;
}
} // namespace hefra::compiler::physical
