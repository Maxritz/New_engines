#include "engine/thread_pool.h"
#include "engine/trace.h"
#include <atomic>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define ENGINE_POOL_PAUSE() _mm_pause()
#else
#define ENGINE_POOL_PAUSE() do {} while (0)
#endif

namespace engine::cpu {
struct ThreadPool::Impl {
    std::size_t threads,total=0;
    std::atomic<std::size_t> epoch{0},pending{0},sleeping{0};
    std::atomic<bool> stop{false},waiting_done{false};
    Trace* trace=nullptr;
    std::mutex mutex;
    std::condition_variable ready,done;
    const std::function<void(std::size_t,std::size_t)>* work=nullptr;
    std::exception_ptr error;
    std::vector<std::thread> workers;
    static constexpr int kWorkerSpinIters = 1024;
    static constexpr int kSubmitterSpinIters = 4096;
    explicit Impl(std::size_t n):threads(n) {
        if(!n || n>64)throw std::invalid_argument("thread count must be between 1 and 64");
        try {for(std::size_t i=1;i<n;++i)workers.emplace_back([this,i]{worker(i);});}
        catch(...) {{std::lock_guard<std::mutex> lock(mutex);stop.store(true,std::memory_order_seq_cst);epoch.fetch_add(1,std::memory_order_seq_cst);}ready.notify_all();for(auto& t:workers)t.join();throw;}
    }
    ~Impl() {{std::lock_guard<std::mutex> lock(mutex);stop.store(true,std::memory_order_seq_cst);epoch.fetch_add(1,std::memory_order_seq_cst);}ready.notify_all();for(auto& t:workers)t.join();}
    void execute(std::size_t id) {
        // Boundaries avoid overflow from total*id.
        const auto q=total/threads,r=total%threads;
        const auto begin=id*q+(id<r?id:r),end=begin+q+(id<r?1:0);
        if(begin==end)return;
        try {(*work)(begin,end);} catch(...) {std::lock_guard<std::mutex> lock(mutex);if(!error)error=std::current_exception();}
    }
    void worker(std::size_t id) {
        std::size_t seen=0;
        for(;;){
            // Short spin avoids futex wake/sleep overhead between back-to-back
            // layer dispatches while still parking idle workers cleanly.
            bool got_work=false;
            for(int i=0;i<kWorkerSpinIters;++i){
                if(stop.load(std::memory_order_acquire))return;
                const auto cur=epoch.load(std::memory_order_acquire);
                if(cur!=seen){seen=cur;got_work=true;break;}
                ENGINE_POOL_PAUSE();
            }
            if(!got_work){
                std::unique_lock<std::mutex> lock(mutex);
                sleeping.fetch_add(1,std::memory_order_seq_cst);
                ready.wait(lock,[&]{return stop.load(std::memory_order_acquire)||epoch.load(std::memory_order_seq_cst)!=seen;});
                sleeping.fetch_sub(1,std::memory_order_relaxed);
                if(stop.load(std::memory_order_acquire))return;
                seen=epoch.load(std::memory_order_relaxed);
            } else if(stop.load(std::memory_order_acquire)) {
                return;
            }
            execute(id);
            if(pending.fetch_sub(1,std::memory_order_seq_cst)==1 && waiting_done.load(std::memory_order_seq_cst)){
                std::lock_guard<std::mutex> lock(mutex);
                done.notify_one();
            }
        }
    }
    void run(std::size_t n,const std::function<void(std::size_t,std::size_t)>& fn) {
        if(!fn)throw std::invalid_argument("empty thread pool task");
        if(threads==1){if(n)fn(0,n);return;}
        total=n;work=&fn;error=nullptr;
        pending.store(threads-1,std::memory_order_release);
        epoch.fetch_add(1,std::memory_order_seq_cst);
        if(sleeping.load(std::memory_order_seq_cst)>0){
            std::lock_guard<std::mutex> lock(mutex);
            ready.notify_all();
        }
        execute(0);
        if(pending.load(std::memory_order_acquire)!=0){
            TraceScope scope(trace,TraceOp::PoolWait);
            bool finished=false;
            for(int i=0;i<kSubmitterSpinIters;++i){
                if(pending.load(std::memory_order_acquire)==0){finished=true;break;}
                ENGINE_POOL_PAUSE();
            }
            if(!finished){
                std::unique_lock<std::mutex> lock(mutex);
                waiting_done.store(true,std::memory_order_seq_cst);
                done.wait(lock,[&]{return pending.load(std::memory_order_seq_cst)==0;});
                waiting_done.store(false,std::memory_order_relaxed);
            }
        } else if(trace){
            // Preserve PoolWait call accounting even when workers beat caller.
            TraceScope scope(trace,TraceOp::PoolWait);
        }
        auto e=error;work=nullptr;if(e)std::rethrow_exception(e);
    }
};
ThreadPool::ThreadPool(std::size_t n):impl_(std::make_unique<Impl>(n)){}
ThreadPool::~ThreadPool()=default;
std::size_t ThreadPool::size() const{return impl_->threads;}
void ThreadPool::set_trace(Trace* trace){impl_->trace=trace;}
void ThreadPool::run(std::size_t n,const std::function<void(std::size_t,std::size_t)>& fn){impl_->run(n,fn);}
}
