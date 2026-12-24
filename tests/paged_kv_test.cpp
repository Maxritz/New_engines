// Paged KV unit tests — reference-counted fixed-size pages, copy-on-write,
// fork/trunk visibility mask. Synthetic storage checks only (no model file).
// Wired into ctest as paged_kv_test.

#include "engine/paged_kv.h"

#include <cstring>
#include <iostream>
#include <string>

static void check(bool v) { if (!v) throw std::runtime_error("paged kv test failed"); }

// Write one row at `position` (one position = one row of row_bytes bytes).
static void write_row(engine::cpu::PagePool& pool, engine::cpu::PagedKV& table,
                      std::size_t position, std::uint8_t marker, std::size_t row_bytes) {
    auto* raw = table.writable_page(position);
    check(raw);
    const auto page_pos = position % table.rows_per_page();
    auto* dst = raw + page_pos * row_bytes;
    check((page_pos + 1) * row_bytes <= pool.page_bytes());
    for (std::size_t i = 0; i < row_bytes; ++i) dst[i] = marker;
}

static std::uint8_t read_row_marker(const engine::cpu::PagePool& pool, const engine::cpu::PagedKV& table,
                                    std::size_t position, std::size_t row_bytes) {
    const auto page = position / table.rows_per_page();
    const auto off = (position % table.rows_per_page()) * row_bytes;
    const auto* raw = pool.data(table.block(page));
    check(raw && (off + row_bytes) <= pool.page_bytes());
    const auto marker = raw[off];
    for (std::size_t i = 1; i < row_bytes; ++i) check(raw[off + i] == marker);
    return marker;
}

int main() {
    using namespace engine::cpu;
    try {
        // ---- Bounded pool semantics -------------------------------------------
        {
            PagePool pool;
            check(!pool.init(0, 4));                 // zero page bytes -> invalid
            check(pool.init(64, 2));                 // 2 pages, 64 bytes each
            check(pool.capacity() == 2 && pool.live_pages() == 0 && pool.resident_bytes() == 0);
            PagePool::PageId a, b, c;
            check(pool.allocate(&a));
            check(pool.allocate(&b));
            check(pool.live_pages() == 2 && pool.resident_bytes() == 128);
            check(!pool.allocate(&c));               // arena 2 -> full
            check(pool.retain(a));                   // a now shared
            check(pool.ref_count(a) == 2 && pool.ref_count(b) == 1);
            check(pool.release(a));                  // back to 1
            check(pool.release(a));                  // drains -> reclaimed
            check(pool.live_pages() == 1 && pool.resident_bytes() == 64);
            check(pool.release(b));
            check(pool.live_pages() == 0 && pool.resident_bytes() == 0);
            check(!pool.release(b));                 // already released -> false
            pool.reset();
            check(pool.capacity() == 0 && pool.live_pages() == 0 && pool.resident_bytes() == 0);
        }

        // ---- Fresh table: append positions, no shared prefix ------------------
        {
            PagePool pool;
            check(pool.init(64, 8));                 // page = 8 rows * 8 bytes
            PagedKV table;
            check(table.bind(pool, 8));
            write_row(pool, table, 0, 0x11, 8);
            write_row(pool, table, 5, 0x22, 8);
            write_row(pool, table, 9, 0x33, 8);       // crosses into page 1
            check(table.block_count() == 2);
            check(!table.is_trunk_position(0));       // fresh table: no shared prefix
            check(read_row_marker(pool, table, 0, 8) == 0x11);
            check(read_row_marker(pool, table, 5, 8) == 0x22);
            check(read_row_marker(pool, table, 9, 8) == 0x33);
            table.reset();
            check(pool.live_pages() == 0);
        }

        // ---- Fork: trunk shared read-only, branch writes CoW --------------------
        {
            PagePool pool;
            check(pool.init(64, 16));                 // page = 4 rows * 16 bytes
            PagedKV parent;
            check(parent.bind(pool, 4));
            for (std::size_t p = 0; p < 6; ++p) write_row(pool, parent, p, std::uint8_t(0x10 + p), 16);
            check(parent.block_count() == 2);          // rows 0..3 (page 0) + rows 4..7 (page 1)
            PagedKV branch;
            check(branch.clone_prefix_from(parent, 6));   // fork point = 6
            check(branch.block_count() == 2);
            check(branch.trunk_rows() == 6);
            check(pool.ref_count(parent.block(0)) == 2);
            check(pool.ref_count(parent.block(1)) == 2);
            // trunk positions must be read-only
            check(branch.writable_page(0) == nullptr);
            check(branch.writable_page(5) == nullptr);
            check(branch.is_trunk_position(0) && branch.is_trunk_position(5));
            check(!branch.is_trunk_position(6) && !branch.is_trunk_position(7));
            // the branch's first write past the fork point CoW-detaches the shared
            // partial page (position 6 -> page 1), copying it byte-for-byte first
            auto* w = branch.writable_page(6);
            check(w);
            check(std::memcmp(w, pool.data(parent.block(1)), 64) == 0);
            // corrupt the copy: the parent's shared page must not change
            for (std::size_t i = 0; i < 16; ++i) w[2 * 16 + i] = 0xef;  // row 6 of page 1 (offset 32)
            check(read_row_marker(pool, parent, 4, 16) == 0x14);        // parent row 4 intact
            check(read_row_marker(pool, parent, 5, 16) == 0x15);        // parent row 5 intact
            check(read_row_marker(pool, parent, 6, 16) == 0x00);        // parent row 6 untouched
            check(branch.block_count() == 2);
            check(branch.block(1) != parent.block(1));                  // CoW'd private page
            check(pool.ref_count(branch.block(1)) == 1);
            check(pool.ref_count(parent.block(1)) == 1);
            // branch's private writes are visible to the branch only
            write_row(pool, branch, 6, 0x42, 16);
            check(read_row_marker(pool, branch, 6, 16) == 0x42);
            check(read_row_marker(pool, parent, 6, 16) != 0x42);
            // reset branch: its private refs drain, shared trunk remains live
            branch.reset();
            check(pool.ref_count(parent.block(0)) == 1);
            check(pool.ref_count(parent.block(1)) == 1);
            check(pool.live_pages() == 2);
        }

        // ---- Truncate -----------------------------------------------------------
        {
            PagePool pool;
            check(pool.init(16, 8));                  // page = 2 rows * 8 bytes
            PagedKV table;
            check(table.bind(pool, 2));
            for (std::size_t p = 0; p < 5; ++p) write_row(pool, table, p, std::uint8_t(0x20 + p), 8);
            check(table.block_count() == 3);
            check(table.truncate(3));                  // keep pages 0..1
            check(table.block_count() == 2);
            check(pool.live_pages() == 2);
            check(table.truncate(0));                  // drop the rest
            check(table.block_count() == 0 && pool.live_pages() == 0);
            // a fork cannot truncate below its trunk region
            PagedKV parent;
            check(parent.bind(pool, 2));
            for (std::size_t p = 0; p < 4; ++p) write_row(pool, parent, p, std::uint8_t(0x30 + p), 8);
            check(parent.block_count() == 2);
            PagedKV fork;
            check(fork.clone_prefix_from(parent, 4));   // fork point = 4
            check(!fork.truncate(2));                   // below trunk -> refused
            check(fork.block_count() == 2);
            check(parent.truncate(0));                  // fresh trunk-free table truncates cleanly
            check(parent.block_count() == 0);
            fork.reset();
            check(pool.live_pages() == 0);              // trunk refs drained by both sides
        }

        // ---- clone_from (full) shares everything read-only ----------------------
        {
            PagePool pool;
            check(pool.init(16, 8));
            PagedKV parent;
            check(parent.bind(pool, 2));
            write_row(pool, parent, 0, 0x51, 8);
            write_row(pool, parent, 1, 0x52, 8);
            write_row(pool, parent, 2, 0x53, 8);
            check(parent.block_count() == 2);
            PagedKV fork;
            check(fork.clone_from(parent));
            check(fork.trunk_rows() == parent.block_count() * 2);
            check(fork.is_trunk_position(2));
            check(fork.writable_page(0) == nullptr);
            check(fork.writable_page(2) == nullptr);
            check(pool.ref_count(parent.block(0)) == 2);
            check(pool.ref_count(parent.block(1)) == 2);
            fork.reset();
            check(pool.ref_count(parent.block(0)) == 1);
            check(pool.ref_count(parent.block(1)) == 1);
        }

        // ---- Move semantics ------------------------------------------------------
        {
            PagePool pool;
            check(pool.init(16, 8));
            PagedKV parent;
            check(parent.bind(pool, 2));
            write_row(pool, parent, 0, 0x61, 8);
            PagedKV moved = std::move(parent);
            check(moved.block_count() == 1);
            check(parent.block_count() == 0);
            check(pool.ref_count(moved.block(0)) == 1);
            moved.reset();
            check(pool.live_pages() == 0);
        }

        std::cout << "Paged KV tests passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "paged_kv_test failed: " << e.what() << "\n";
        return 1;
    }
}
