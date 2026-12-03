// Language contract for the two C++ executables. No silent C++17/23 fallback.
#pragma once
#include <cstdint>
#include <limits>
#include <string_view>
#if __cplusplus <= 202302L || !defined(__cpp_static_assert) || __cpp_static_assert < 202306L
#error "Use a C++26 mode implementing P2741R3 (user-generated static_assert messages)."
#endif
namespace limits_check {
using word = std::int64_t;
inline constexpr auto arithmetic_message =
    std::string_view{"A signed type with 63 value bits is required for the documented input limits."};
// P2741R3: a constexpr object supplies both .size() and .data() to static_assert.
static_assert(std::numeric_limits<word>::digits >= 63, arithmetic_message);
}

#include <array>
#include <charconv>
#include <cctype>
#include <istream>
#include <stdexcept>
namespace decimal {
inline bool space(int c) { return c != std::char_traits<char>::eof() && std::isspace(static_cast<unsigned char>(c)); }
template<class T> T integer(std::istream& in, T lo, T hi) {
    using traits = std::char_traits<char>;
    in >> std::ws;
    std::array<char,63> buf{};
    std::size_t k = 0;
    for (int c = in.peek(); c != traits::eof() && !space(c); c = in.peek()) {
        if (k == buf.size()) throw std::invalid_argument("integer token too long");
        buf[k++] = static_cast<char>(in.get());
    }
    const char* first = buf.data();
    const char* end = first + k;
    if (first != end && *first == '+') {
        ++first;
        if (first == end || *first < '0' || *first > '9') throw std::invalid_argument("invalid sign");
    }
    T v{};
    const auto [next, err] = std::from_chars(first,end,v,10);
    if (err != std::errc{} || next != end || v < lo || v > hi) throw std::invalid_argument("invalid bounded decimal");
    return v;
}
inline void require_end(std::istream& in) {
    in >> std::ws;
    if (in.bad() || in.peek() != std::char_traits<char>::eof()) throw std::invalid_argument("extra or unreadable input");
}
}
