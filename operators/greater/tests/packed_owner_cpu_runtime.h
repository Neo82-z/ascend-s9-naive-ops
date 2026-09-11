#pragma once
// CPU semantics/ownership harness, NOT an Ascend simulator. Executes the real
// candidate with deferred per-pipe work, checked UB/GM spans and event tokens.
#include <array>
#include <cassert>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <vector>

#define __aicore__
#define __gm__
using half = uint16_t; // only exact numeric 0/1 are materialized by this kernel
using GM_ADDR = uint8_t *;
enum { PIPE_V = 0, PIPE_MTE2 = 1, PIPE_MTE3 = 2 };

namespace AscendC {
enum class TPosition { VECCALC };
enum class HardEvent { MTE2_V, V_MTE2, V_MTE3, MTE3_V, MTE3_MTE2 };
enum class CacheMode { CACHE_MODE_DISABLE };
enum class CMPMODE { EQ };
enum class SELMODE { VSEL_TENSOR_SCALAR_MODE };
enum class RoundMode { CAST_NONE };
struct BinaryRepeatParams { uint8_t dstBlk, src0Blk, src1Blk, dstRep, src0Rep, src1Rep; };
struct DataCopyExtParams { uint32_t blockCount, blockLen, srcStride, dstStride, reserved; };
template<class T> struct DataCopyPadExtParams { bool pad; uint8_t left, right; T value; };
unsigned coreIndex = 0, coreCount = 40;
unsigned GetBlockIdx() { return coreIndex; }
unsigned GetBlockNum() { return coreCount; }
// Asynchronous dependency model. WaitFlag belongs to the consumer pipe;
// it must not synchronously drain the producer (that would hide alias races).
struct Runtime {
    struct Command { std::function<void()> run; std::function<bool()> ready; };
    std::array<std::deque<Command>,3> queues;
    std::map<std::pair<HardEvent,int>,bool> events;
    std::vector<std::pair<HardEvent,int>> releases;
    std::array<int,5> next{};
    uint64_t ubBytes=0, inputBytes=0, outputBytes=0, maxCalls=0, gathers=0;
    uint64_t changingCopies=0, outputCopies=0, rawCopies=0;
    bool eager=false;
    unsigned schedule=0, rng=41;
    bool step() {
        unsigned start=0;
        if(schedule==1)start=2;
        if(schedule>=2){rng=rng*1664525U+1013904223U;start=rng%3;}
        for(unsigned i=0;i<3;++i){
            unsigned p=schedule==1 ? (start+3-i)%3 : (start+i)%3;
            auto &q=queues[p];
            if(!q.empty() && q.front().ready()){
                auto cmd=std::move(q.front());q.pop_front();cmd.run();return true;
            }
        }
        return false;
    }
    void issue(unsigned pipe, std::function<void()> f,
        std::function<bool()> ready=[] {return true;}) {
        queues[pipe].push_back({std::move(f),std::move(ready)});
        if(eager)while(step()){}
    }
    void clean() {
        while(step()){}
        for(auto &q:queues)assert(q.empty() && "event dependency deadlock");
        for(auto k:releases){assert(events.count(k) && !events.at(k));events.erase(k);}
        assert(events.empty());releases.clear();
    }
};
Runtime rt;
template<int P> void PipeBarrier() {rt.issue(P,[]{});}
template<HardEvent E> constexpr unsigned Producer() {
    return E==HardEvent::MTE2_V ? PIPE_MTE2 :
        (E==HardEvent::MTE3_V || E==HardEvent::MTE3_MTE2) ? PIPE_MTE3 : PIPE_V;
}
template<HardEvent E> constexpr unsigned Consumer() {
    return (E==HardEvent::MTE2_V || E==HardEvent::MTE3_V) ? PIPE_V :
        E==HardEvent::V_MTE3 ? PIPE_MTE3 : PIPE_MTE2;
}
template<HardEvent E> void SetFlag(int id) {
    auto key=std::make_pair(E,id); assert(rt.events.count(key));
    rt.issue(Producer<E>(),[key]{assert(!rt.events.at(key) && "event overwrite");rt.events.at(key)=true;});
}
template<HardEvent E> void WaitFlag(int id) {
    auto key=std::make_pair(E,id); assert(rt.events.count(key));
    rt.issue(Consumer<E>(),[key]{rt.events.at(key)=false;},[key]{return rt.events.at(key);});
}

struct Allocation {
    std::vector<uint64_t> storage;
    size_t bytes;
    explicit Allocation(size_t n):storage((n+7)/8+8,0xdeadbeefdeadbeefULL),bytes(n){}
    uint8_t *data(){return reinterpret_cast<uint8_t*>(storage.data()+4);}
    ~Allocation(){
        for(unsigned i=0;i<4;++i)assert(storage[i]==0xdeadbeefdeadbeefULL);
        for(size_t i=4+(bytes+7)/8;i<storage.size();++i)assert(storage[i]==0xdeadbeefdeadbeefULL);
    }
};
template<class T> struct LocalTensor {
    std::shared_ptr<Allocation> a; size_t offset=0;
    LocalTensor operator[](size_t n) const { auto v=*this;v.offset+=n*sizeof(T);assert(v.offset<=a->bytes);return v; }
    template<class U> LocalTensor<U> ReinterpretCast() const {return {a,offset};}
    T read(size_t i) const {assert(offset+(i+1)*sizeof(T)<=a->bytes);T v;std::memcpy(&v,a->data()+offset+i*sizeof(T),sizeof(T));return v;}
    void write(size_t i,T v) const {assert(offset+(i+1)*sizeof(T)<=a->bytes);std::memcpy(a->data()+offset+i*sizeof(T),&v,sizeof(T));}
    void align() const {assert(offset%32==0);}
    void span(size_t n) const {align();assert(offset+n*sizeof(T)<=a->bytes);}
};
template<TPosition P> struct TBuf {
    std::shared_ptr<Allocation> a;
    template<class T> LocalTensor<T> Get() {return {a,0};}
};
struct TPipe {
    template<TPosition P> void InitBuffer(TBuf<P>&b,size_t bytes) {
        assert(bytes%32==0);rt.ubBytes+=bytes;assert(rt.ubBytes<=184*1024);b.a=std::make_shared<Allocation>(bytes);
    }
    template<HardEvent E> int AllocEventID() {
        int id=rt.next[static_cast<unsigned>(E)]++;assert(id<8);
        assert(rt.events.emplace(std::make_pair(E,id),false).second);return id;
    }
    template<HardEvent E> void ReleaseEventID(int id) {
        auto k=std::make_pair(E,id);assert(rt.events.count(k));rt.releases.push_back(k);
    }
};
template<class T> struct GlobalTensor {
    T *base=nullptr;size_t length=0,offset=0;bool bypass=false;
    void SetGlobalBuffer(T*p,size_t n){base=p;length=n;}
    void SetL2CacheHint(CacheMode){bypass=true;}
    GlobalTensor operator[](size_t n)const{auto v=*this;v.offset+=n;assert(v.offset<=length);return v;}
};
template<class T> void DataCopyPad(LocalTensor<T>d,GlobalTensor<T>s,DataCopyExtParams p,DataCopyPadExtParams<T>) {
    assert(p.blockCount==1 && p.srcStride==0 && p.dstStride==0 && p.reserved==0);
    assert(p.blockLen%sizeof(T)==0);d.span(p.blockLen/sizeof(T));assert(s.offset+p.blockLen/sizeof(T)<=s.length);
    rt.inputBytes+=p.blockLen;
    if(s.bypass)++rt.changingCopies;else ++rt.rawCopies;
    rt.issue(PIPE_MTE2,[=]{std::memcpy(d.a->data()+d.offset,s.base+s.offset,p.blockLen);});
}
template<class T> void DataCopyPad(GlobalTensor<T>d,LocalTensor<T>s,DataCopyExtParams p) {
    assert(p.blockCount==1 && p.srcStride==0 && p.dstStride==0 && p.reserved==0);
    s.span(p.blockLen/sizeof(T));assert(d.offset+p.blockLen/sizeof(T)<=d.length);
    assert(!d.bypass);rt.outputBytes+=p.blockLen;++rt.outputCopies;
    rt.issue(PIPE_MTE3,[=]{std::memcpy(d.base+d.offset,s.a->data()+s.offset,p.blockLen);});
}
template<class T> void Duplicate(LocalTensor<T>d,T value,uint32_t n) {
    d.span(n);rt.issue(PIPE_V,[=]{for(uint32_t i=0;i<n;++i)d.write(i,value);});
}
inline void CreateVecIndex(LocalTensor<int32_t>d,int32_t start,uint32_t n) {
    d.span(n);rt.issue(PIPE_V,[=]{for(uint32_t i=0;i<n;++i)d.write(i,start+i);});
}
inline void Muls(LocalTensor<int32_t>d,LocalTensor<int32_t>s,int32_t scalar,uint32_t n) {
    d.span(n);s.span(n);rt.issue(PIPE_V,[=]{for(uint32_t i=0;i<n;++i){int64_t v=int64_t(s.read(i))*scalar;assert(v>=INT32_MIN && v<=INT32_MAX);d.write(i,v);}});
}
inline void Adds(LocalTensor<int32_t>d,LocalTensor<int32_t>s,int32_t scalar,uint32_t n) {
    d.span(n);s.span(n);
    assert(d.a!=s.a || d.offset+n*4<=s.offset || s.offset+n*4<=d.offset);
    rt.issue(PIPE_V,[=]{for(uint32_t i=0;i<n;++i){int64_t v=int64_t(s.read(i))+scalar;assert(v>=INT32_MIN && v<=INT32_MAX);d.write(i,v);}});
}
inline void ShiftRight(LocalTensor<int32_t>d,LocalTensor<int32_t>s,int32_t shift,uint32_t n) {
    d.span(n);s.span(n);rt.issue(PIPE_V,[=]{for(uint32_t i=0;i<n;++i){assert(s.read(i)>=0);d.write(i,s.read(i)>>shift);}});
}
inline void Add(LocalTensor<int32_t>d,LocalTensor<int32_t>a,LocalTensor<int32_t>b,uint32_t n) {
    d.span(n);a.span(n);b.span(n);rt.issue(PIPE_V,[=]{for(uint32_t i=0;i<n;++i)d.write(i,a.read(i)+b.read(i));});
}
inline void Gather(LocalTensor<int32_t>d,LocalTensor<int32_t>s,LocalTensor<uint32_t>index,uint32_t base,uint32_t n) {
    d.span(n);s.align();index.span(n);++rt.gathers;
    rt.issue(PIPE_V,[=]{for(uint32_t i=0;i<n;++i){auto byte=base+index.read(i);assert(byte%4==0);d.write(i,s.read(byte/4));}});
}
inline void Max(LocalTensor<int32_t>d,LocalTensor<int32_t>a,LocalTensor<int32_t>b,int32_t n) {
    assert(n>0);d.span(n);a.span(n);b.span(n);++rt.maxCalls;
    rt.issue(PIPE_V,[=]{for(int32_t i=0;i<n;++i)d.write(i,std::max(a.read(i),b.read(i)));});
}
inline void Compare(LocalTensor<uint8_t>d,LocalTensor<int32_t>a,LocalTensor<int32_t>b,CMPMODE,uint32_t n) {
    assert(n%64==0);d.span(n/8);a.span(n);b.span(n);
    rt.issue(PIPE_V,[=]{for(uint32_t byte=0;byte<n/8;++byte){uint8_t v=0;for(unsigned bit=0;bit<8;++bit)v|=(a.read(byte*8+bit)==b.read(byte*8+bit))<<bit;d.write(byte,v);}});
}
inline void Select(LocalTensor<half>d,LocalTensor<uint8_t>mask,LocalTensor<half>zero,
    half one,SELMODE,uint64_t active,uint8_t repeats,BinaryRepeatParams p) {
    assert(p.dstBlk==1 && p.src0Blk==1 && p.src1Blk==1 && p.dstRep==8 && p.src0Rep==0 && p.src1Rep==8);
    assert(active<=128 && repeats>0);d.span((repeats-1)*128+active);mask.span((repeats-1)*16+(active+7)/8);zero.span(active);
    rt.issue(PIPE_V,[=]{for(unsigned r=0;r<repeats;++r)for(unsigned i=0;i<active;++i){auto bit=r*128+i;bool eq=(mask.read(bit/8)>>(bit%8))&1;d.write(bit,eq?zero.read(i):one);}});
}
inline void Cast(LocalTensor<uint8_t>d,LocalTensor<half>s,RoundMode,uint32_t n) {
    d.span(n);s.span(n);rt.issue(PIPE_V,[=]{for(uint32_t i=0;i<n;++i){auto v=s.read(i);assert(v<=1);d.write(i,v);}});
}
} // namespace AscendC
