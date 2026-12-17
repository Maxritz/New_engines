#include "engine/thread_pool.h"
#include "engine/trace.h"
#include <condition_variable>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace engine::cpu {
struct ThreadPool::Impl {
    std::size_t threads,epoch=0,pending=0,total=0;
    bool stop=false;
    Trace* trace=nullptr;
    std::mutex mutex;
    std::condition_variable ready,done;
    std::function<void(std::size_t,std::size_t)> work;
    std::exception_ptr error;
    std::vector<std::thread> workers;
    explicit Impl(std::size_t n):threads(n) {
        if(!n || n>64)throw std::invalid_argument("thread count must be between 1 and 64");
        try {for(std::size_t i=1;i<n;++i)workers.emplace_back([this,i]{worker(i);});}
        catch(...) {{std::lock_guard<std::mutex> lock(mutex);stop=true;}ready.notify_all();for(auto& t:workers)t.join();throw;}
    }
    ~Impl() {{std::lock_guard<std::mutex> lock(mutex);stop=true;}ready.notify_all();for(auto& t:workers)t.join();}
    void execute(std::size_t id) {
        // Boundaries avoid overflow from total*id.
        const auto q=total/threads,r=total%threads;
        const auto begin=id*q+(id<r?id:r),end=begin+q+(id<r?1:0);
        if(begin==end)return;
        try {work(begin,end);} catch(...) {std::lock_guard<std::mutex> lock(mutex);if(!error)error=std::current_exception();}
    }
    void worker(std::size_t id) {
        std::size_t seen=0;std::unique_lock<std::mutex> lock(mutex);
        for(;;){ready.wait(lock,[&]{return stop||epoch!=seen;});if(stop)return;seen=epoch;
            lock.unlock();execute(id);lock.lock();if(--pending==0)done.notify_one();}
    }
    void run(std::size_t n,const std::function<void(std::size_t,std::size_t)>& fn) {
        if(!fn)throw std::invalid_argument("empty thread pool task");
        if(threads==1){if(n)fn(0,n);return;}
        {std::lock_guard<std::mutex> lock(mutex);total=n;work=fn;error=nullptr;pending=threads-1;++epoch;}
        ready.notify_all();execute(0);
        std::unique_lock<std::mutex> lock(mutex);
        { TraceScope scope(trace,TraceOp::PoolWait); done.wait(lock,[&]{return pending==0;}); }
        auto e=error;work={};lock.unlock();if(e)std::rethrow_exception(e);
    }
};
ThreadPool::ThreadPool(std::size_t n):impl_(std::make_unique<Impl>(n)){}
ThreadPool::~ThreadPool()=default;
std::size_t ThreadPool::size() const{return impl_->threads;}
void ThreadPool::set_trace(Trace* trace){impl_->trace=trace;}
void ThreadPool::run(std::size_t n,const std::function<void(std::size_t,std::size_t)>& fn){impl_->run(n,fn);}
}
