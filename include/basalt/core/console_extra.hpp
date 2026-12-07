// include/basalt/core/console_extra.hpp - extra state lines a loaded model adds to the server console's periodic
// figures (the XSLOT / XMAP writer, program/serve/commands.cpp).  One source: the model sets it once it is loaded and
// clears it before the state it reads goes away; the serve loop calls it between windows, on its own thread.
//
//   XPLE v=1 mode=<ram|direct> rows=<n> bytes=<n> pages=<touched>/<total> page_bytes=4096 table_bytes=<n>
//        req=<n> hits=<n> reads=<n> read_bytes=<n> wait_us=<n> p50_us=<n> p99_us=<n> cache=<rows>/<capacity>
//       the n-gram table's reads since the load: rows gathered and their bytes, the distinct 4 KiB pages of the table
//       any of them lay on, and with `direct` the SSD reader's own counts (row-cache hits, reads, latencies)
#pragma once

#include <functional>
#include <mutex>
#include <string>

namespace basalt::core {

struct ConsoleExtra {
    std::mutex mu;
    std::function<std::string()> lines;   ///< complete lines, each ending in '\n'; empty when there is nothing to say
};
inline ConsoleExtra& console_extra() {
    static ConsoleExtra* e = new ConsoleExtra;
    return *e;
}
inline void set_console_extra(std::function<std::string()> f) {
    ConsoleExtra& e = console_extra();
    std::lock_guard<std::mutex> lk(e.mu);
    e.lines = std::move(f);
}
inline std::string console_extra_lines() {
    ConsoleExtra& e = console_extra();
    std::lock_guard<std::mutex> lk(e.mu);
    return e.lines ? e.lines() : std::string();
}

}  // namespace basalt::core
