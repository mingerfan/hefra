#include "perfetto.h"

#include <algorithm>
#include <charconv>
#include <fstream>
#include <functional>
#include <map>
#include <queue>
#include <set>
#include <string_view>
#include <unordered_map>

namespace hefra::rt::profile {
namespace {

// Wire subset of Perfetto's trace.proto, trace_packet.proto and track_event/.
// Only varints (including signed int64, NOT zigzag), little-endian fixed64,
// and length-delimited strings/messages are needed. Reuse the packet buffers
// rather than constructing a second, serialized copy of the whole trace.
struct Message {
  std::string bytes;

  void varint(uint64_t v) {
    while (v >= 128) {
      bytes.push_back(static_cast<char>((v & 127) | 128));
      v >>= 7;
    }
    bytes.push_back(static_cast<char>(v));
  }

  void number(unsigned field, uint64_t v) {
    varint(field << 3);
    varint(v);
  }

  void fixed64(unsigned field, uint64_t v) {
    varint((field << 3) | 1);
    for (int i = 0; i < 8; ++i) {
      bytes.push_back(static_cast<char>(v & 255));
      v >>= 8;
    }
  }

  void blob(unsigned field, std::string_view data) {
    varint((field << 3) | 2);
    varint(data.size());
    bytes.append(data);
  }
};

template <typename T> bool decimal(std::string_view text, T &n) {
  const char *end = text.data() + text.size();
  auto result = std::from_chars(text.data(), end, n);
  return result.ec == std::errc{} && result.ptr == end;
}

class Writer {
  std::ostream &out;
  Message packet, body, arg;

  void send() {
    packet.number(10, 1); // TracePacket.trusted_packet_sequence_id
    Message prefix;
    prefix.varint((1 << 3) | 2); // Trace.packet
    prefix.varint(packet.bytes.size());
    out << prefix.bytes << packet.bytes;
    packet.bytes.clear();
    body.bytes.clear();
  }

  enum Type { Begin = 1, End = 2, Instant = 3, Sample = 4 };
  void event(uint64_t time, uint64_t track, Type type) {
    body.number(9, type);   // TrackEvent.type
    body.number(11, track); // track_uuid
    packet.number(8, time); // TracePacket.timestamp, absolute ns on one clock
    packet.blob(11, body.bytes); // track_event
    send();
  }

public:
  explicit Writer(std::ostream &stream) : out(stream) {
    packet.number(87, 1); // first_packet_on_sequence
    packet.number(13, 1); // sequence_flags: SEQ_INCREMENTAL_STATE_CLEARED
    send();               // Also makes an empty capture a recognizable trace.
  }

  void descriptor(uint64_t uuid, std::string_view name, bool counter) {
    body.number(1, uuid); // TrackDescriptor.uuid
    body.blob(2, name);   // name
    if (counter)
      body.blob(8, ""); // counter: empty CounterDescriptor, absolute values
    packet.blob(60, body.bytes); // TracePacket.track_descriptor
    send();
  }

  void sample(uint64_t uuid, const Counter &c) {
    body.number(30, static_cast<uint64_t>(c.value)); // TrackEvent.counter_value
    event(c.time_ns, uuid, Sample);
  }

  void end(uint64_t uuid, const Row &row) { event(row.end_ns, uuid, End); }

  void start(uint64_t uuid, const Row &row) {
    body.blob(23, row.name); // TrackEvent.name (non-interned)
    for (const auto &[key, value] : row.args) {
      arg.bytes.clear();
      arg.blob(10, key); // DebugAnnotation.name
      int64_t i;
      uint64_t u;
      if (decimal(value, i))
        arg.number(4, static_cast<uint64_t>(i)); // int_value
      else if (decimal(value, u))
        arg.number(3, u); // uint_value, including IDs above INT64_MAX
      else
        arg.blob(6, value);    // string_value
      body.blob(4, arg.bytes); // TrackEvent.debug_annotations
    }
    for (uint64_t id : row.flow_out)
      body.fixed64(47, id); // flow_ids
    for (uint64_t id : row.flow_in)
      body.fixed64(48, id); // terminating_flow_ids
    event(row.start_ns, uuid, row.start_ns == row.end_ns ? Instant : Begin);
  }
};

struct Event {
  uint64_t time;
  enum Kind { End, Start, Sample } kind;
  size_t index; // Row or Counter in the original input
};

// At equal timestamps the packet order determines flow direction. Topologically
// order only the tied starts, preferring the original outer-first ordering.
bool order_ties(Event *events, size_t count, const std::vector<Row> &rows) {
  std::unordered_map<uint64_t, size_t> dest;
  for (size_t i = 0; i < count; ++i)
    for (uint64_t id : rows[events[i].index].flow_in)
      dest.emplace(id, i);
  if (dest.empty())
    return true;

  auto successors = [&](size_t i, auto visit) {
    for (uint64_t id : rows[events[i].index].flow_out) {
      auto it = dest.find(id);
      if (it != dest.end())
        visit(it->second);
    }
  };
  std::vector<size_t> incoming(count);
  for (size_t i = 0; i < count; ++i)
    successors(i, [&](size_t j) { ++incoming[j]; });
  std::priority_queue<size_t, std::vector<size_t>, std::greater<>> ready;
  for (size_t i = 0; i < count; ++i)
    if (!incoming[i])
      ready.push(i);
  std::vector<Event> ordered;
  while (!ready.empty()) {
    size_t i = ready.top();
    ready.pop();
    ordered.push_back(events[i]);
    successors(i, [&](size_t j) {
      if (!--incoming[j])
        ready.push(j);
    });
  }
  if (ordered.size() != count)
    return false;
  std::copy(ordered.begin(), ordered.end(), events);
  return true;
}

// One name may need several UUIDs. Keep nested scopes on one stack, but
// never put crossing intervals on it. Perfetto groups the identically named
// lanes in the UI. The tightest enclosing stack wins; idle lanes fit last.
struct Tracks {
  uint64_t base = 0;
  bool counter = false;
  std::vector<std::vector<uint64_t>> stacks;
  std::set<std::pair<uint64_t, size_t>> available; // (innermost end, lane)

  void update(size_t lane) {
    const auto &s = stacks[lane];
    // Stay below Trace Processor's nesting limit even for coincident spans.
    if (s.size() < 256)
      available.emplace(s.empty() ? UINT64_MAX : s.back(), lane);
  }

  size_t start(const Row &row) {
    auto it = available.lower_bound({row.end_ns, 0});
    const size_t lane = it == available.end() ? stacks.size() : it->second;
    if (it == available.end())
      stacks.emplace_back();
    else
      available.erase(it);
    if (row.end_ns != row.start_ns)
      stacks[lane].push_back(row.end_ns);
    update(lane);
    return lane;
  }

  void end(size_t lane) {
    auto &s = stacks[lane];
    available.erase({s.back(), lane});
    s.pop_back();
    update(lane);
  }
};

} // namespace

bool write_perfetto(const std::string &path, const std::vector<Row> &rows,
                    const std::vector<Counter> &counters, std::string &error) {
  error.clear();
  if (path.find('\0') != std::string::npos) {
    error = "Invalid Perfetto path: embedded NUL";
    return false;
  }
  std::vector<Event> events;
  events.reserve(2 * rows.size() + counters.size());
  for (size_t i = 0; i < rows.size(); ++i) {
    const Row &r = rows[i];
    if (r.end_ns < r.start_ns) {
      error = "Perfetto slice ends before it starts: " + r.name;
      return false;
    }
    events.push_back({r.start_ns, Event::Start, i});
    if (r.start_ns != r.end_ns)
      events.push_back({r.end_ns, Event::End, i});
  }
  for (size_t i = 0; i < counters.size(); ++i)
    events.push_back({counters[i].time_ns, Event::Sample, i});

  // Close previous slices first; open parents before children. END packets
  // are anonymous, so coincident ends always pop in stack order.
  std::sort(events.begin(), events.end(), [&](const Event &a, const Event &b) {
    if (a.time != b.time)
      return a.time < b.time;
    if (a.kind != b.kind)
      return a.kind < b.kind;
    if (a.kind == Event::Start && rows[a.index].end_ns != rows[b.index].end_ns)
      return rows[a.index].end_ns > rows[b.index].end_ns;
    return a.index < b.index;
  });

  std::map<std::string_view, Tracks> tracks;
  std::vector<size_t> lanes(rows.size());
  for (size_t i = 0; i < events.size();) {
    const Event &e = events[i];
    if (e.kind == Event::Sample) {
      tracks[counters[e.index].track].counter = true;
      ++i;
    } else if (e.kind == Event::End) {
      tracks[rows[e.index].track].end(lanes[e.index]);
      ++i;
    } else {
      size_t j = i + 1;
      while (j < events.size() && events[j].time == e.time &&
             events[j].kind == Event::Start)
        ++j;
      if (j > i + 1 && !order_ties(&events[i], j - i, rows)) {
        error = "Cyclic Perfetto flows at timestamp " + std::to_string(e.time);
        return false;
      }
      for (; i < j; ++i) {
        size_t index = events[i].index;
        const Row &r = rows[index];
        lanes[index] = tracks[r.track].start(r);
      }
    }
  }

  std::ofstream out(path, std::ios::binary);
  if (!out) {
    error = "Cannot open Perfetto trace: " + path;
    return false;
  }
  Writer writer(out);
  // Allocate consecutive UUIDs in name order; a counter (if present) gets
  // its own UUID after all slice lanes even when it shares their name.
  uint64_t next = 1;
  for (auto &[name, group] : tracks) {
    group.base = next;
    for (size_t i = 0; i < group.stacks.size(); ++i)
      writer.descriptor(next++, name, false);
    if (group.counter)
      writer.descriptor(next++, name, true);
  }
  for (const Event &e : events) {
    if (!out)
      break;
    if (e.kind == Event::Sample) {
      const Counter &c = counters[e.index];
      const auto &group = tracks.at(c.track);
      writer.sample(group.base + group.stacks.size(), c);
    } else {
      const Row &r = rows[e.index];
      const uint64_t id = tracks.at(r.track).base + lanes[e.index];
      if (e.kind == Event::End)
        writer.end(id, r);
      else
        writer.start(id, r);
    }
  }
  out.close();
  if (!out) {
    error = "Cannot write Perfetto trace: " + path;
    return false;
  }
  return true;
}

} // namespace hefra::rt::profile
