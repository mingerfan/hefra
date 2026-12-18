// Research policies for the isolated v1 problem. Only L0 constructs schemes.
#include "hefra/Extension.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/ErrorHandling.h"

#include <algorithm>
#include <cstdint>
#include <map>
#include <set>
#include <tuple>
#include <utility>
#include <vector>

using namespace mlir;

namespace {
enum class Policy { Digits, Bytes, ModDown, Reuse, Hoist, Adaptive };
using Group = std::vector<size_t>;

struct Scheme {
  int64_t p, width; // P prefix, global width (0 = fixed)
  bool operator<(const Scheme &b) const {
    return p != b.p ? p < b.p : width < b.width;
  }
};

struct Source {
  int64_t id, q;
  bool relin; // c2, as opposed to c1 for rot/conj
  bool operator<(const Source &b) const {
    if (id != b.id)
      return id < b.id;
    return q != b.q ? q < b.q : relin < b.relin;
  }
};

template <typename T> struct KeyAt {
  StringRef key;
  T value;
  bool operator<(const KeyAt &b) const {
    return key != b.key ? key < b.key : value < b.value;
  }
};

struct Option {
  Scheme scheme;
  std::vector<int64_t> ids;
  uint64_t rows; // [b,a][N] rows; one row costs 16*N bytes
  uint64_t work;
};

struct Site {
  StringRef key;
  Source source;
  std::vector<Option> options;
  std::map<Scheme, size_t> index;
  size_t chosen = 0;
};

bool i64(Attribute attr, int64_t &value) {
  auto integer = dyn_cast_if_present<IntegerAttr>(attr);
  if (!integer || !integer.getType().isSignlessInteger(64))
    return false;
  value = integer.getInt();
  return true;
}

bool hasSchemeSuffix(StringRef key) {
  auto [stem, w] = key.rsplit(".w");
  auto p = stem.rsplit(".p").second;
  return !p.empty() && !w.empty() && p.trim("0123456789").empty() &&
         w.trim("0123456789").empty();
}

bool readProblem(ModuleOp module, int ranks, std::vector<Site> &sites,
                 uint64_t &rowBytes) {
  auto problem = dyn_cast_if_present<DictionaryAttr>(
      module->getDiscardableAttr("hefra.keyswitch_problem"));
  int64_t version, n;
  if (!problem || problem.size() != 3 || module->getAttrs().size() != 1 ||
      !module.getBody()->empty() || module.getBody()->getNumArguments() ||
      !i64(problem.get("version"), version) || version != 1 ||
      !i64(problem.get("N"), n) || n <= 0 || uint64_t(n) > UINT64_MAX / 16)
    return false;
  rowBytes = 16 * uint64_t(n);
  auto requests = problem.getAs<ArrayAttr>("sites");
  if (!requests)
    return false;

  std::set<int64_t> seen;
  uint64_t maxBasis = 0, totalDigits = 0;
  for (Attribute attr : requests) {
    auto request = dyn_cast<DictionaryAttr>(attr);
    int64_t id, source, q;
    if (!request || request.size() != 6 || !i64(request.get("site_id"), id) ||
        id < 0 || !seen.insert(id).second ||
        !i64(request.get("source_value_id"), source) || source < 0 ||
        !i64(request.get("q_count"), q) || q <= 0)
      return false;
    auto key = request.getAs<StringAttr>("key");
    auto kind = request.getAs<StringAttr>("kind");
    auto options = request.getAs<ArrayAttr>("options");
    if (!key || key.getValue().empty() || hasSchemeSuffix(key.getValue()) ||
        !kind ||
        (kind != "rot" && kind != "conj" && kind != "relin" &&
         kind != "cross") ||
        !options || options.empty() || (kind == "cross" && options.size() != 1))
      return false;
    auto &site = sites.emplace_back();
    site.key = key.getValue();
    site.source = {source, q, kind == "relin"};
    uint64_t maxDigits = 0;
    for (Attribute attr : options) {
      auto fields = dyn_cast<DictionaryAttr>(attr);
      int64_t p, width, digits, margin;
      bool fixed = site.options.empty();
      if (!fields || fields.size() != 5 || !i64(fields.get("p_count"), p) ||
          p <= 0 || (!fixed && p > site.options.front().scheme.p) ||
          !i64(fields.get("digit_width"), width) || width < 0 ||
          !i64(fields.get("digits"), digits) || digits <= 0 || digits > q ||
          (kind == "cross" ? (q == 2 ? width != 2 || p != 2 || digits != 1
                                     : q < 3 || p < 3 || width != 0)
                           : (width == 0) != fixed) ||
          !i64(fields.get("margin_millibits"), margin))
        return false;
      auto ids = fields.getAs<ArrayAttr>("active_digit_ids");
      Scheme scheme{p, width};
      if (!ids || ids.size() != size_t(digits) ||
          !site.index.emplace(scheme, site.options.size()).second)
        return false;

      // Bound even the sum of non-nested digit unions in u64 bytes. Scores
      // stay in rows, so their small integer weights also fit without rounding.
      uint64_t basis = uint64_t(q) + p;
      maxBasis = std::max(maxBasis, basis);
      maxDigits = std::max(maxDigits, uint64_t(digits));
      if (totalDigits + maxDigits > UINT64_MAX / rowBytes / maxBasis)
        return false;
      Option option{scheme, {}, basis * digits, 0};
      std::map<int, uint64_t> owners;
      uint64_t peak = 0;
      for (Attribute a : ids) {
        int64_t d;
        // Both pinned directions enumerate all their active rows from 0.
        if (!i64(a, d) || d < 0 ||
            (kind == "cross" && uint64_t(d) != option.ids.size()) ||
            (!option.ids.empty() && d <= option.ids.back()))
          return false;
        option.ids.push_back(d);
        peak = std::max(peak, ++owners[d % ranks]);
      }
      // Total inner work, critical owner (full Q || P), two ModDowns.
      option.work = option.rows + basis * peak + 2 * uint64_t(p);
      site.options.push_back(std::move(option));
    }
    totalDigits += maxDigits;
  }
  return true;
}

// A move reassigns a group of sites. Build the unchanged background once,
// then copy only touched EVK coverages when trying the group's alternatives.
struct Ledger {
  struct Coverage {
    uint64_t basis = 0;
    std::set<int64_t> ids;
    uint64_t rows() const { return basis * ids.size(); }
  };
  std::map<KeyAt<Scheme>, Coverage> keys;
  std::set<std::tuple<Source, Scheme, std::vector<int64_t>>> decompositions;
  uint64_t resident = 0, work = 0;
  const Ledger *background;

  explicit Ledger(const Ledger *base = nullptr) : background(base) {
    if (base) {
      resident = base->resident;
      work = base->work;
    }
  }

  void add(const Site &site, const Option &o) {
    KeyAt<Scheme> key{site.key, o.scheme};
    auto [it, fresh] = keys.try_emplace(key);
    auto &coverage = it->second;
    if (fresh && background) {
      auto old = background->keys.find(key);
      if (old != background->keys.end())
        coverage = old->second;
    }
    resident -= coverage.rows();
    coverage.basis = std::max(coverage.basis, o.rows / o.ids.size());
    coverage.ids.insert(o.ids.begin(), o.ids.end());
    resident += coverage.rows();

    work += o.work;
    auto up = std::make_tuple(site.source, o.scheme, o.ids);
    if ((!background || !background->decompositions.count(up)) &&
        decompositions.insert(std::move(up)).second)
      work += o.rows; // ModUp/NTT once per compatible source, not per key
  }
};

enum class Goal { Pack, Share, Balance };

// Candidate indices are local to each site. Compare actual scheme identities,
// retaining the incumbent (possibly mixed) on ties. Group indices are ordered.
void improve(std::vector<Site> &sites, const Group &group, Goal goal,
             uint64_t budget = UINT64_MAX) {
  Ledger rest;
  auto next = group.begin();
  for (size_t i = 0; i < sites.size(); ++i) {
    if (next != group.end() && i == *next)
      ++next;
    else
      rest.add(sites[i], sites[i].options[sites[i].chosen]);
  }
  auto score = [&](const std::vector<size_t> &choices) {
    Ledger plan(&rest);
    for (size_t j = 0; j < group.size(); ++j) {
      const Site &s = sites[group[j]];
      plan.add(s, s.options[choices[j]]);
    }
    if (goal == Goal::Pack)
      return std::make_pair(plan.resident, plan.work);
    if (goal == Goal::Share)
      return std::make_pair(plan.work, plan.resident);
    return std::make_pair(std::max(plan.resident, budget),
                          plan.work + plan.resident);
  };
  std::vector<size_t> best;
  for (size_t i : group)
    best.push_back(sites[i].chosen);
  auto bestScore = score(best);
  for (auto &o : sites[group.front()].options) {
    std::vector<size_t> trial;
    for (size_t i : group) {
      auto it = sites[i].index.find(o.scheme);
      if (it == sites[i].index.end())
        break;
      trial.push_back(it->second);
    }
    if (trial.size() != group.size())
      continue;
    auto candidate = score(trial);
    if (candidate < bestScore) {
      bestScore = candidate;
      best = std::move(trial);
    }
  }
  for (size_t j = 0; j < group.size(); ++j)
    sites[group[j]].chosen = best[j];
}

bool select(std::vector<Site> &sites, Policy policy, uint64_t budget) {
  if (policy == Policy::Digits || policy == Policy::Bytes ||
      policy == Policy::ModDown) {
    auto score = [policy](const Option &o) -> std::pair<uint64_t, uint64_t> {
      if (policy == Policy::Digits)
        return {o.ids.size(), 0}; // keep fixed if digit count cannot improve
      if (policy == Policy::Bytes)
        return {o.rows, o.ids.size()};
      return {o.scheme.p, o.rows};
    };
    for (auto &s : sites)
      for (size_t i = 1; i < s.options.size(); ++i)
        if (score(s.options[i]) < score(s.options[s.chosen]))
          s.chosen = i;
    return true;
  }

  std::map<StringRef, Group> keys;
  std::map<KeyAt<int64_t>, Group> levels;
  std::map<Source, Group> sources;
  for (size_t i = 0; i < sites.size(); ++i) {
    auto &s = sites[i];
    // Adaptive can split off a new EVK even if a contract mandates fixed.
    if (policy == Policy::Adaptive && s.options.size() == 1)
      continue;
    keys[s.key].push_back(i);
    levels[{s.key, s.source.q}].push_back(i);
    sources[s.source].push_back(i);
  }
  if (policy == Policy::Hoist) {
    for (auto &entry : sources)
      improve(sites, entry.second, Goal::Share);
    return true;
  }
  for (auto &entry : keys)
    improve(sites, entry.second, Goal::Pack);
  if (policy == Policy::Reuse)
    return true;

  // Open/close keys jointly, amortize a level-specific key over repeated
  // calls, then try hoisting a fanout together. Singles allow partial splits.
  // A second sweep revisits decisions after the other groups have changed.
  for (int sweep = 0; sweep < 2; ++sweep) {
    auto move = [&](const auto &groups) {
      for (const auto &entry : groups)
        if (entry.second.size() > 1)
          improve(sites, entry.second, Goal::Balance, budget);
    };
    move(keys);
    move(levels);
    move(sources);
    for (size_t i = 0; i < sites.size(); ++i)
      if (sites[i].options.size() > 1)
        improve(sites, {i}, Goal::Balance, budget);
  }
  Ledger plan;
  for (const Site &s : sites)
    plan.add(s, s.options[s.chosen]);
  return plan.resident <= budget;
}

LogicalResult propose(ModuleOp module, Policy policy, int ranks = 1,
                      int budgetMiB = 0) {
  if (ranks <= 0 || budgetMiB < 0)
    return module.emitError("expected ranks > 0 and budget-mib >= 0");
  std::vector<Site> sites;
  uint64_t rowBytes;
  if (!readProblem(module, ranks, sites, rowBytes))
    return module.emitError("expected isolated hefra.keyswitch_problem v1");
  uint64_t budget =
      budgetMiB ? (uint64_t(budgetMiB) << 20) / rowBytes : UINT64_MAX;
  Builder b(module.getContext());
  SmallVector<Attribute> indices;
  if (select(sites, policy, budget))
    for (const Site &site : sites)
      indices.push_back(b.getI64IntegerAttr(site.chosen));
  auto choice = b.getDictionaryAttr({
      b.getNamedAttr("version", b.getI64IntegerAttr(1)),
      b.getNamedAttr("indices", b.getArrayAttr(indices)),
  });
  module->setDiscardableAttr("hefra.keyswitch_choice", choice);
  return success();
}

template <Policy P>
class StrategyPass final
    : public PassWrapper<StrategyPass<P>, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(StrategyPass)
  StringRef getArgument() const override {
    switch (P) {
    case Policy::Digits:
      return "bench-ckks-bootstrap-ks-digits";
    case Policy::Bytes:
      return "bench-ckks-bootstrap-ks-bytes";
    case Policy::ModDown:
      return "bench-ckks-bootstrap-ks-moddown";
    case Policy::Reuse:
      return "bench-ckks-bootstrap-ks-reuse";
    case Policy::Hoist:
      return "bench-ckks-bootstrap-ks-hoist";
    default:
      llvm_unreachable("unexpected KeySwitch policy");
    }
  }
  StringRef getDescription() const override {
    return "Propose a CKKS KeySwitch scheme per isolated request";
  }
  void runOnOperation() override {
    if (failed(propose(this->getOperation(), P)))
      this->signalPassFailure();
  }
};

class AdaptivePass final
    : public PassWrapper<AdaptivePass, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(AdaptivePass)
  AdaptivePass() = default;
  AdaptivePass(const AdaptivePass &other) : PassWrapper(other) {}
  StringRef getArgument() const override {
    return "bench-ckks-bootstrap-ks-adaptive";
  }
  StringRef getDescription() const override {
    return "Balance CKKS EVK residency, owner work and same-source reuse";
  }
  void runOnOperation() override {
    if (failed(propose(getOperation(), Policy::Adaptive, ranks, budgetMiB)))
      signalPassFailure();
  }

private:
  Pass::Option<int> ranks{*this, "ranks", llvm::cl::init(1),
                          llvm::cl::desc("Digit owner count")};
  Pass::Option<int> budgetMiB{*this, "budget-mib", llvm::cl::init(0),
                              llvm::cl::desc("Total EVK MiB (0: unlimited)")};
};
} // namespace

namespace HEFRA_EXT_NAMESPACE {
void addKeySwitchPasses(hefra::ext::detail::PassRegistrar &registry) {
  registry.add<StrategyPass<Policy::Digits>>();
  registry.add<StrategyPass<Policy::Bytes>>();
  registry.add<StrategyPass<Policy::ModDown>>();
  registry.add<StrategyPass<Policy::Reuse>>();
  registry.add<StrategyPass<Policy::Hoist>>();
  registry.add<AdaptivePass>();
}
} // namespace HEFRA_EXT_NAMESPACE
