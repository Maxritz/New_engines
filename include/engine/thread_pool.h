#pragma once
#include <cstddef>
#include <functional>
#include <memory>

namespace engine::cpu {
struct Trace;
// Fixed worker set; caller participates. One submitting thread, no nested runs.
class ThreadPool {
public:
    explicit ThreadPool(std::size_t threads,std::size_t spin_iterations=0);
    ~ThreadPool();
    ThreadPool(const ThreadPool&)=delete;
    ThreadPool& operator=(const ThreadPool&)=delete;
    std::size_t size() const;
    // Optional submitter-thread wait timing; nested within operation scopes.
    void set_trace(Trace* trace);
    // Disjoint contiguous ranges partition [0, n). Waits and rethrows errors.
    void run(std::size_t n,const std::function<void(std::size_t,std::size_t)>& fn);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}
