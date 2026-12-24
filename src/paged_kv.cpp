// Paged KV — reference-counted, copy-on-write KV pages for sequence state.
// Idea re-derived for this engine; no external code is copied.

#include "engine/paged_kv.h"

#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

namespace engine::cpu {

bool PagePool::init(std::size_t page_bytes, std::size_t page_capacity) {
    reset();
    if (page_bytes == 0 || page_capacity > std::numeric_limits<std::size_t>::max()) return false;
    if (page_capacity && page_bytes > std::numeric_limits<std::size_t>::max() / page_capacity) return false;
    try {
        std::vector<std::unique_ptr<std::uint8_t[]>> pages(page_capacity);
        std::vector<std::uint32_t> refs(page_capacity, 0);
        std::vector<PageId> free;
        free.reserve(page_capacity);
        for (std::size_t i = page_capacity; i > 0; --i) free.push_back(static_cast<PageId>(i - 1));
        pages_.swap(pages);
        refs_.swap(refs);
        free_.swap(free);
        page_bytes_ = page_bytes;
        return true;
    } catch (const std::bad_alloc&) {
        reset();
        return false;
    } catch (const std::length_error&) {
        reset();
        return false;
    }
}

void PagePool::reset() {
    pages_.clear();
    refs_.clear();
    free_.clear();
    page_bytes_ = 0;
    live_pages_ = 0;
    resident_bytes_ = 0;
}

bool PagePool::allocate(PageId* out) {
    if (!out || free_.empty() || page_bytes_ == 0) return false;
    const PageId id = free_.back();
    if (!pages_[id]) {
        std::unique_ptr<std::uint8_t[]> page(new (std::nothrow) std::uint8_t[page_bytes_]);
        if (!page) return false;
        std::memset(page.get(), 0, page_bytes_);
        pages_[id] = std::move(page);
        resident_bytes_ += page_bytes_;
    } else {
        std::memset(pages_[id].get(), 0, page_bytes_);
    }
    free_.pop_back();
    refs_[id] = 1;
    ++live_pages_;
    *out = id;
    return true;
}

bool PagePool::retain(PageId id) {
    if (id != kInvalidPage && id < refs_.size() && refs_[id] != 0 &&
        refs_[id] != std::numeric_limits<std::uint32_t>::max()) {
        ++refs_[id];
        return true;
    }
    return false;
}

bool PagePool::release(PageId id) {
    if (id != kInvalidPage && id < refs_.size() && refs_[id] != 0) {
        if (--refs_[id] == 0) {
            std::memset(pages_[id].get(), 0, page_bytes_);
            free_.push_back(id);
            --live_pages_;
            resident_bytes_ -= page_bytes_;
        }
        return true;
    }
    return false;
}

bool PagePool::make_writable(PageId* id) {
    if (!id || *id == kInvalidPage || *id >= refs_.size() || refs_[*id] == 0) return false;
    if (refs_[*id] <= 1) return true;  // uniquely owned: already writable
    const PageId old = *id;
    PageId fresh = kInvalidPage;
    if (!allocate(&fresh)) return false;
    std::memcpy(this->data(fresh), this->data(old), page_bytes_);
    if (!release(old)) {
        release(fresh);
        return false;
    }
    *id = fresh;
    return true;
}

const std::uint8_t* PagePool::data(PageId id) const {
    return (id != kInvalidPage && id < refs_.size() && refs_[id] != 0 && pages_[id]) ? pages_[id].get() : nullptr;
}
std::uint8_t* PagePool::data(PageId id) {
    return (id != kInvalidPage && id < refs_.size() && refs_[id] != 0 && pages_[id]) ? pages_[id].get() : nullptr;
}
std::uint32_t PagePool::ref_count(PageId id) const {
    return (id != kInvalidPage && id < refs_.size()) ? refs_[id] : 0;
}

// -------------------------------------------------------------

PagedKV::~PagedKV() { reset(); }

PagedKV::PagedKV(PagedKV&& other) noexcept
    : pool_(other.pool_), rows_per_page_(other.rows_per_page_),
      trunk_rows_(other.trunk_rows_), blocks_(std::move(other.blocks_)) {
    other.pool_ = nullptr;
    other.rows_per_page_ = 0;
    other.trunk_rows_ = 0;
}

PagedKV& PagedKV::operator=(PagedKV&& other) noexcept {
    if (this == &other) return *this;
    reset();
    pool_ = other.pool_;
    rows_per_page_ = other.rows_per_page_;
    trunk_rows_ = other.trunk_rows_;
    blocks_ = std::move(other.blocks_);
    other.pool_ = nullptr;
    other.rows_per_page_ = 0;
    other.trunk_rows_ = 0;
    return *this;
}

bool PagedKV::bind(PagePool& pool, std::size_t rows_per_page) {
    if (pool_ || !blocks_.empty()) return false;
    if (rows_per_page == 0) return false;
    pool_ = &pool;
    rows_per_page_ = rows_per_page;
    return true;
}

bool PagedKV::clone_from(const PagedKV& source) {
    if (pool_ || !blocks_.empty()) return false;
    if (!source.pool_ || !source.rows_per_page_ || source.blocks_.empty()) return false;
    const std::size_t span = source.blocks_.size() * source.rows_per_page_;
    return clone_prefix_from(source, span);
}

bool PagedKV::clone_prefix_from(const PagedKV& source, std::size_t fork_point) {
    if (this == &source) return false;  // never self-reference; clone_from of own table is invalid
    if (pool_ || !blocks_.empty()) return false;  // never overwrite a live table
    if (!source.pool_ || !source.rows_per_page_) return false;
    if (pool_ && (pool_ != source.pool_ || rows_per_page_ != source.rows_per_page_)) return false;
    const std::size_t count = fork_point == 0
                                  ? 0
                                  : 1 + (fork_point - 1) / source.rows_per_page_;
    if (count > source.blocks_.size()) return false;
    std::vector<PagePool::PageId> copy;
    try {
        copy.reserve(count);
    } catch (const std::bad_alloc&) {
        return false;
    } catch (const std::length_error&) {
        return false;
    }
    for (std::size_t i = 0; i < count; ++i) {
        const PagePool::PageId id = source.blocks_[i];
        if (!source.pool_->retain(id)) {
            for (PagePool::PageId held : copy) source.pool_->release(held);
            return false;
        }
        copy.push_back(id);
    }
    pool_ = source.pool_;
    rows_per_page_ = source.rows_per_page_;
    trunk_rows_ = fork_point;
    blocks_.swap(copy);
    return true;
}

std::uint8_t* PagedKV::writable_page(std::size_t position) {
    if (!pool_ || rows_per_page_ == 0) return nullptr;
    if (position < trunk_rows_) return nullptr;  // trunk region is read-only
    const std::size_t wanted = position / rows_per_page_;
    if (wanted >= blocks_.size()) {
        const std::size_t count = wanted + 1 - blocks_.size();
        std::vector<PagePool::PageId> added;
        try {
            added.reserve(count);
            blocks_.reserve(wanted + 1);
        } catch (const std::bad_alloc&) {
            return nullptr;
        } catch (const std::length_error&) {
            return nullptr;
        }
        for (std::size_t i = 0; i < count; ++i) {
            PagePool::PageId id = PagePool::kInvalidPage;
            if (!pool_->allocate(&id)) {
                for (PagePool::PageId allocated : added) pool_->release(allocated);
                return nullptr;
            }
            added.push_back(id);
        }
        blocks_.insert(blocks_.end(), added.begin(), added.end());
    } else if (!pool_->make_writable(&blocks_[wanted])) {
        return nullptr;
    }
    return pool_->data(blocks_[wanted]);
}

bool PagedKV::truncate(std::size_t logical_rows) {
    if (!pool_ || rows_per_page_ == 0) return false;
    if (logical_rows < trunk_rows_) return false;  // never cut into the shared trunk region
    const std::size_t keep = logical_rows == 0 ? 0 : 1 + (logical_rows - 1) / rows_per_page_;
    if (keep >= blocks_.size()) return true;
    for (std::size_t i = keep; i < blocks_.size(); ++i)
        if (!pool_->release(blocks_[i])) return false;
    blocks_.resize(keep);
    return true;
}

void PagedKV::reset() {
    if (pool_) {
        for (PagePool::PageId id : blocks_) pool_->release(id);
    }
    blocks_.clear();
    trunk_rows_ = 0;
    pool_ = nullptr;
    rows_per_page_ = 0;
}

PagePool::PageId PagedKV::block(std::size_t index) const {
    return index < blocks_.size() ? blocks_[index] : PagePool::kInvalidPage;
}

}  // namespace engine::cpu
