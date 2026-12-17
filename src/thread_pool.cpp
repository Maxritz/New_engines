#include "engine/thread_pool.h"
#include "engine/trace.h"
#include <condition_variable>
#include <atomic>
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace engine::cpu {
struct ThreadPool::Impl {
    std::size_t threads,spin,total=0;
    std::atomic<std::size_t> epoch{0},pending{0};
    bool stop=false;
    Trace* trace=nullptr;
    std::mutex mutex;
    std::condition_variable ready,done;
    std::function<void(std::size_t,std::size_t)> work;
    std::exception_ptr error;
    std::vector<std::thread> workers;
    explicit Impl(std::size_t n,std::size_t spins):threads(n),spin(spins) {
        if(spins>1000000)throw std::invalid_argument("spin count exceeds limit");
        if(!n || n>64)throw std::invalid_argument("thread count must be between 1 and 64");
        try {for(std::size_t i=1;i<n;++i)workers.emplace_back([this,i]{worker(i);});}
        catch(...) {{std::lock_guard<std::mutex> lock(mutex);stop=true;++epoch;}ready.notify_all();for(auto& t:workers)t.join();throw;}
    }
    ~Impl() {{std::lock_guard<std::mutex> lock(mutex);stop=true;++epoch;}ready.notify_all();for(auto& t:workers)t.join();}
    void execute(std::size_t id) {
        // Boundaries avoid overflow from total*id.
        const auto q=total/threads,r=total%threads;
        const auto begin=id*q+(id<r?id:r),end=begin+q+(id<r?1:0);
        if(begin==end)return;
        try {work(begin,end);} catch(...) {std::lock_guard<std::mutex> lock(mutex);if(!error)error=std::current_exception();}
    }
    void worker(std::size_t id) {
        std::size_t seen=0;std::unique_lock<std::mutex> lock(mutex);
        for(;;){ready.wait(lock,[&]{return stop||epoch.load(std::memory_order_acquire)!=seen;});if(stop)return;seen=epoch.load(std::memory_order_relaxed);
            lock.unlock();execute(id);lock.lock();if(pending.fetch_sub(1,std::memory_order_release)==1)done.notify_one();
            lock.unlock();for(std::size_t i=0;i<spin && epoch.load(std::memory_order_acquire)==seen;++i){
#if defined(__x86_64__) || defined(__i386__)
                _mm_pause();
#else
                std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
            }lock.lock();}
    }
    void run(std::size_t n,const std::function<void(std::size_t,std::size_t)>& fn) {
        if(!fn)throw std::invalid_argument("empty thread pool task");
        if(threads==1){if(n)fn(0,n);return;}
        {std::lock_guard<std::mutex> lock(mutex);total=n;work=fn;error=nullptr;pending=threads-1;++epoch;}
        ready.notify_all();execute(0);
        TraceScope scope(trace,TraceOp::PoolWait);
        for(std::size_t i=0;i<spin && pending.load(std::memory_order_acquire)!=0;++i){
#if defined(__x86_64__) || defined(__i386__)
              _mm_pause();
#else
              std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
          }
        std::unique_lock<std::mutex> lock(mutex);
        done.wait(lock,[&]{return pending.load(std::memory_order_acquire)==0;});
        auto e=error;work={};lock.unlock();if(e)std::rethrow_exception(e);
    }
};
ThreadPool::ThreadPool(std::size_t n,std::size_t spin):impl_(std::make_unique<Impl>(n,spin)){}
ThreadPool::~ThreadPool()=default;
std::size_t ThreadPool::size() const{return impl_->threads;}
void ThreadPool::set_trace(Trace* trace){impl_->trace=trace;}
void ThreadPool::run(std::size_t n,const std::function<void(std::size_t,std::size_t)>& fn){impl_->run(n,fn);}
}
