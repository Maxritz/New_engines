#pragma once
// Paged KV — reference-counted, copy-on-write KV pages for sequence state.
//
// Idea, re-derived for this engine (NOT a copy of any external design):
// KV for a sequence is stored as a list of fixed-size pages owned by a
// bounded arena. A page is only ever shared through an explicit fork: the
// parent ("trunk") keeps its pages, the fork retains the trunk prefix pages,
// and any write to a shared page detaches a private copy (copy-on-write)
// before bytes change hands. The fork's visible rows are split into a
// shared-trunk region [0, fork_point) and a private-branch region [fork_point,
// position) — this split is the visibility mask, exposed explicitly by
// trunk_rows()/is_trunk_position() and enforced by writable_page() returning
// nullptr for trunk positions.
//
// Pages are opaque byte blocks; the caller owns the row layout (rows_per_page
// positions per page, row width = caller-chosen). This module has no engine
// knowledge and is not yet wired into the decode/prefill path — it is a
// standalone storage primitive with tests, exactly like the prefix_cache demo.
//
// Not lossy: page layout never changes stored bytes; only sharing/refcounts do.

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

namespace engine::cpu {

class PagePool {
public:
    using PageId = std::uint32_t;
    static constexpr PageId kInvalidPage = std::numeric_limits<std::uint32_t>::max();

    PagePool() = default;
    PagePool(const PagePool&) = delete;
    PagePool& operator=(const PagePool&) = delete;

    // Bounded arena. Zero pages are allowed but nothing can be allocated.
    // Fails closed (leaves the pool empty) on allocation failure.
    bool init(std::size_t page_bytes, std::size_t page_capacity);
    void reset();

    std::size_t page_bytes() const { return page_bytes_; }
    std::size_t capacity() const { return refs_.size(); }
    std::size_t live_pages() const { return live_pages_; }
    std::size_t resident_bytes() const { return resident_bytes_; }

    // Allocate a page (zeroed on first use). Returns false when the arena is
    // full or cannot be served.
    bool allocate(PageId* out);
    // Retain another reference to a live page.
    bool retain(PageId id);
    // Release one reference; releases and resets the page when it drains to zero.
    bool release(PageId id);
    // If the page is shared, allocate a private copy, copy bytes over, release
    // the old reference, and replace *id. Unique pages pass through untouched.
    bool make_writable(PageId* id);

    const std::uint8_t* data(PageId id) const;
    std::uint8_t* data(PageId id);
    std::uint32_t ref_count(PageId id) const;

private:
    std::size_t page_bytes_ = 0;
    std::size_t live_pages_ = 0;
    std::size_t resident_bytes_ = 0;
    std::vector<std::unique_ptr<std::uint8_t[]>> pages_;  // payload allocated on first use
    std::vector<std::uint32_t> refs_;
    std::vector<PageId> free_;
};

class PagedKV {
public:
    PagedKV() = default;
    PagedKV(const PagedKV&) = delete;
    PagedKV& operator=(const PagedKV&) = delete;
    PagedKV(PagedKV&&) noexcept;
    PagedKV& operator=(PagedKV&&) noexcept;
    ~PagedKV();

    // Bind a fresh table to a pool (no prefix, no trunk). Rejects binding a
    // table that already holds pages or is already bound.
    bool bind(PagePool& pool, std::size_t rows_per_page);
    // Shallow clone: retains every referenced page of `source` (shared).
    // No pages are copied. Fails closed (refuses) if this table already holds pages.
    bool clone_from(const PagedKV& source);
    // Fork: retain pages intersecting [0, fork_point) and mark positions
    // [0, fork_point) as the shared trunk (read-only for this branch).
    // The partially-shared final page is detached from the source on the
    // branch's first write into it.
    // Fails closed if this table already holds pages.
    bool clone_prefix_from(const PagedKV& source, std::size_t fork_point);

    // Mutable access to the page containing `position`, copy-on-write.
    // Returns nullptr for trunk positions (shared/read-only) or on failure.
    // Appends new pages as needed.
    std::uint8_t* writable_page(std::size_t position);

    // Release pages outside [0, logical_rows). No-op when logical_rows covers
    // the current span. Never cuts into the shared trunk region: logical_rows
    // must be >= trunk_rows(). Returns false only on misuse (bad binding or
    // a trunk-region cut), never silently.
    bool truncate(std::size_t logical_rows);
    void reset();

    // Visibility mask: positions < trunk_rows() are the shared trunk
    // (visible to the branch but read-only); positions >= trunk_rows() are
    // the branch's private region (mutable). Zero trunk_rows() = fresh table.
    std::size_t trunk_rows() const { return trunk_rows_; }
    std::size_t block_count() const { return blocks_.size(); }
    std::size_t rows_per_page() const { return rows_per_page_; }
    bool is_trunk_position(std::size_t position) const { return position < trunk_rows_; }
    PagePool::PageId block(std::size_t index) const;

    PagePool& pool() { return *pool_; }
    const PagePool& pool() const { return *pool_; }

private:
    PagePool* pool_ = nullptr;
    std::size_t rows_per_page_ = 0;
    std::size_t trunk_rows_ = 0;
    std::vector<PagePool::PageId> blocks_;
};

}  // namespace engine::cpu
