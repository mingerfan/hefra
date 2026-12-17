#ifndef HEFRA_RT_BUFFER_PARAMS_H
#define HEFRA_RT_BUFFER_PARAMS_H

#include <charconv>
#include <cmath>
#include <string>
#include <string_view>
#include <vector>

namespace hefra::rt {
// The contents of a v3 params block are opaque to the runtime. Check the
// producer's compact, sorted UTF-8 JSON encoding without building a DOM or
// recursing on untrusted nesting depth. The outer value is a parameter map.
class BufferParams {
  std::string_view rest;
  bool take(char c) {
    if (rest.empty() || rest.front() != c) return false;
    rest.remove_prefix(1);
    return true;
  }
  bool string(std::string &decoded) {
    if (!take('"')) return false;
    while (!rest.empty()) {
      if (take('"')) return true;
      if (take('\\')) {
        // ensure_ascii=False: only quotes, backslashes and control codes
        // are escaped. Compare decoded keys, not their escaped spellings.
        constexpr std::string_view escapes = "\"\\bfnrt";
        constexpr std::string_view values = "\"\\\b\f\n\r\t";
        if (rest.empty()) return false;
        auto i = escapes.find(rest.front());
        if (i != escapes.npos) {
          decoded += values[i];
          rest.remove_prefix(1);
        } else {
          if (rest.size() < 5 || rest.substr(0, 3) != "u00" || (rest[3] != '0' && rest[3] != '1')) return false;
          auto low = std::string_view("0123456789abcdef").find(rest[4]);
          if (low == rest.npos) return false;
          char c = char(16 * (rest[3] - '0') + low);
          if (values.find(c) != values.npos) return false;
          decoded += c;
          rest.remove_prefix(5);
        }
        continue;
      }
      const auto first = static_cast<unsigned char>(rest.front());
      if (first < 0x20 || (first >= 0x80 && first < 0xc2) || first > 0xf4) return false;
      const size_t n = first < 0x80 ? 1 : first < 0xe0 ? 2 : first < 0xf0 ? 3 : 4;
      if (rest.size() < n) return false;
      for (size_t i = 1; i < n; ++i) {
        const auto b = static_cast<unsigned char>(rest[i]);
        if ((b & 0xc0) != 0x80) return false;
        if (i == 1 && ((first == 0xe0 && b < 0xa0) || (first == 0xed && b >= 0xa0) ||
                       (first == 0xf0 && b < 0x90) || (first == 0xf4 && b >= 0x90))) return false;
      }
      decoded.append(rest.data(), n);
      rest.remove_prefix(n);
    }
    return false;
  }
  bool scalar() {
    if (!rest.empty() && rest.front() == '"') {
      std::string ignored;
      return string(ignored);
    }
    auto token = rest.substr(0, rest.find_first_of(",]}"));
    rest.remove_prefix(token.size());
    if (token == "null" || token == "true" || token == "false") return true;
    if (token.find_first_of(".e") == token.npos) {
      if (token == "0") return true;
      if (!token.empty() && token.front() == '-') token.remove_prefix(1);
      return !token.empty() && token.front() != '0' && token.find_first_not_of("0123456789") == token.npos;
    }
    double v;
    auto end = token.data() + token.size();
    auto parsed = std::from_chars(token.data(), end, v);
    if (parsed.ec != std::errc{} || parsed.ptr != end || !std::isfinite(v)) return false;
    // Python's float repr uses shortest round-trip decimals and switches to
    // scientific notation below 1e-4 or at 1e16. Integral floats retain .0.
    const double x = std::abs(v);
    const bool scientific = x >= 1e16 || (x && x < 1e-4);
    char text[64];
    auto result = std::to_chars(text, text + sizeof(text) - 2, v,
                                scientific ? std::chars_format::scientific : std::chars_format::fixed);
    if (result.ec != std::errc{}) return false;
    if (!scientific && std::trunc(v) == v) {
      *result.ptr++ = '.';
      *result.ptr++ = '0';
    }
    return token == std::string_view(text, result.ptr - text);
  }

public:
  explicit BufferParams(std::string_view text) : rest(text) {}
  bool valid() {
    struct Frame { char close; bool first; std::string last; };
    if (rest.empty() || rest.front() != '{') return false;
    std::vector<Frame> stack;
    do {
      if (!stack.empty()) {
        auto &f = stack.back();
        if (take(f.close)) {
          stack.pop_back();
          continue;
        }
        if (!f.first && !take(',')) return false;
        if (f.close == '}') {
          std::string key;
          if (!string(key) || (!f.first && key <= f.last) || !take(':')) return false;
          f.last.swap(key);
        }
        f.first = false;
      }
      if (take('{')) stack.push_back({'}', true, {}});
      else if (take('[')) stack.push_back({']', true, {}});
      else if (!scalar()) return false;
    } while (!stack.empty());
    return rest.empty();
  }
};
} // namespace hefra::rt
#endif
