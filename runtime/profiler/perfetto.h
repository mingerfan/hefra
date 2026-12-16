#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace hefra::rt::profile {

// All timestamps share the same steady_clock origin. An empty interval is
// an instant. Each flow ID links a source start to a (possibly tied) later
// start, independently of when either interval ends.
struct Row {
  std::string track, name;
  uint64_t start_ns = 0, end_ns = 0;
  std::vector<std::pair<std::string, std::string>> args{};
  std::vector<uint64_t> flow_out{}, flow_in{};
};

struct Counter {
  std::string track;
  uint64_t time_ns;
  int64_t value;
};

// Inputs need not be ordered. Arguments appear as debug.<key> in Perfetto SQL.
bool write_perfetto(const std::string &path, const std::vector<Row> &rows,
                    const std::vector<Counter> &counters, std::string &error);

} // namespace hefra::rt::profile
