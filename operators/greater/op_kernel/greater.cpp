/*
 * greater.cpp - Ascend C Greater operator (x > other)
 *
 * Architecture: 910B/A2, AIV Only for this kernel
 * MTE2: GM -> UB(CopyIn)
 * MTE3: UB -> GM (CopyOut)
 * Vector: Compare/Select/Cast on UB data. TODO: verify whether Cast is needed.

 * Defined data types:
 *  Compare(GT) native: FP16, FP32
 *  Other types (INT8/16, BF16): cast to FP32 first (exact for BF16/INT8/16)
 *
 * INT32: cast to FP32, loses precision for values > 2^24
 *
 * CANN API dependencies (exact signatures may vary by version):
 *   DataCopyPad    - non-aligned GM<->UB copy
 *   Compare        - vector compare, produces packed bit mask
 *   Select         - mask-controlled element selection
 *   Cast           - type conversion
 *   VecDup         - fill buffer with scalar constant
*/

#include "kernel_operator.h"
using namespace AscendC;
constexpr uint32_t GM_ALIGN = 512; // GM addr alignment for BW
constexpr uint32_t MAX_TILE_B = 32 * 1024; // 32KB per input tile in UB
// Per-type vector element count (256-bit AIV vector width).

template<typename T> struct VecInfo {};
template<> struct VecInfo<float>  {static constexpr uint32_t N = 8;};
template<> struct VecInfo<half>   {static constexpr uint32_t N = 16;};
template<> struct VecInfo<int8_t>  {static constexpr uint32_t N = 32;};
template<> struct VecInfo<int32_t  {static constexpr uint32_t N = 8;};

template<typename T>
class Greater {
public:
    __aicore__ inline Greater() {}
    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR other, GM_ADDR out,
        uint32_t totalCount, uint32_t otherCount,
        bool isBroadcast)
    {
        xGm.SetGlobalBuffer((__gm__ T*)x, totalCount);
        oGm.SetGlobalBuffer((__gm__ T*)other, isBroadcast ? otherCount : totalCount);
        outGm.SetGlobalBuffer((__gm__ uint8_t*)out, totalCount);
        this->totalCount = totalCount;
        this->otherCount = otherCount;
        this->isBroadcast = isBroadcast;
        // Tile sizing: 512-byte aligned, multiple of vector width.
        uint32_t perVec = VecInfo<T>::N;
        tileElems = (MAX_TILE_B / sizeof(T) / perVec) * perVec;
        tileElems = (tileElems * sizeof(T) / GM_ALIGN / perVec) * perVec;
        if(tileElems == 0) tileElems = perVec;
        if(tileElems > totalCount) tileElems = totalCount;
        tileBytes = (tileElems * sizeof(T) / GM_ALIGN / perVec) * perVec;
        if(tileElems == 0) tileElems = perVec;
        if(tileElems > totalCount) tileElems = totalCount;
        tileBytes = tileElems * sizeof(T);
        // Allocate UB buffers.
        // xBuf, oBuf: input tiles.
        // zerosBuf, onesBuf: Select constants.
        // maskBuf: packed compare result (1 bit/element).
        // selBuf: Select result 0/1 in T.
        // castBuf: Cast result in uint8_t.
        pipe.InitBuffer(xBuf,  tileBytes);
        pipe.InitBuffer(oBuf,  isBroadcast ? otherCount * sizeof(T) : tileBytes);
        pipe.InitBuffer(zerosBuf, tileBytes);
        pipe.InitBuffer(onesBuf,  tileBytes);
        pipe.InitBuffer(maskBuf,  tileElems / 8);
        pipe.InitBuffer(selBuf,   tileBytes);
        pipe.InitBuffer(castBuf,  tileElems * sizeof(uint8_t));
        // Pre-fill Select constants once
        VecDup(zerosBuf.Get<T>(), static_cast<T>(0), tileElems);
        VecDup(onesBuf.Get<T>(),  static_cast<T>(1), tileElems);
        // TODO: remove the duplicate initialization after validating the first build.
        VecDup(zerosBuf.Get<T>(), static_cast<T>(0),tileElems);
        VecDup(onesBuf.Get<T>(), static_cast<T>(1), tileElems);
    }
    __aicore__ inline void Process() {
        if (isBroadcast && otherCount == 1) {
            ScalarBroadcastPath();
        } else if (isBroadcast) {
            VectorBroadcastPath();
        } else {
            SameShapePath();
        }
    }
private:
    // Same shape: x and other have identical sizes.
    __aicore__ inline void SameShapePath() {
        uint32_t off = 0;
        while(off < totalCount) {
            uint32_t cur = min(tileElems, totalCount - off);
            DataCopyPad(xBuf.Get<T>(), xGm[off], cur * sizeof(T)); // MTE2
            DataCopyPad(oBuf.Get<T>(), oGm[off], cur * sizeof(T)); // MTE2
            Compare(maskBuf.Get<uint8_t>(), xBuf.Get<T>(), CMPMODE::GT, cur); // Vector
            Select(selBuf.Get<T>(), zerosBuf.Get<T>(), onesBuf.Get<T>(), cur, CAST_TYPE::NONE);
            DataCopyPad(outGm[off], castBuf.Get<uint8_t>(), cur * sizeof(uint8_t));
            off += cur;
        }
    }

    // Broadcast: other is a vector (for example, [N] across [M, N]).
    // Load the complete other vector into UB once and reuse it for x row tiles.
    __aicore__ inline void VectorBroadcastPath() {
            DataCopyPad(oBuf.Get<T>(), oGm[0], otherCount * sizeof(T)); // MTE2
            uint32_t off = 0;
            while(off < totalCount) {
                uint32_t cur = min(tileElems, totalCount - off);
                DataCopyPad(xBuf.Get<T>(), xGm[off], cur * sizeof(T)); // MTE2
                uint32_t off = 0;
                while(off < totalCount) {
                    uint32_t cur = min(tileElems, totalCount - off);
                    DataCopyPad(xBuf.Get<T>(), xGm[off], cur * sizeof(T)); // MTE2
                    // oBuf still holds the complete other vector.
                    Compare(maskBuf.Get<uint8_t>(), xBuf.Get<T>(), oBuf.Get<T>(), CMPMODE::GT, cur);
                    Select(selBuf.Get<T>(), zerosBuf.Get<T>(), onesBuf.Get<T>(), maskBuf.Get<uint8_t>(), cur); // Vector
                    Cast(castBuf.Get<uint8_t>(), selBuf.Get<T>(), cur, CAST_TYPE::NONE);
                    DataCopyPad(outGm[off], castBuf.Get<uint8_t>(), cur * sizeof(uint8_t)); // MTE3
                    off += cur;
                }
            }
    }

    // Broadcast: other is a scalar (shape [] or [1]).
    __aicore__ inline void ScalarBroadcastPath() {
        // Load the scalar into UB.
        DataCopyPad(oBuf.Get<T>(), oGm[0], sizeof(T));
        // TODO: verify the supported CANN mechanism for reading a LocalTensor
        // scalar before keeping this provisional scalar-load path.
        float sv = 0;
        DataCopy(&sv, oGm[0], sizeof(T)); // Provisional scalar load.
        VecDup(oBuf.Get<T>(), *reinterpret_cast<T*>(&sv), tileElems); // Broadcast.
        uint32_t off = 0;
        while(off < totalCount) {
            uint32_t cur = min(tileElems, totalCount - off);
            DataCopyPad(xBuf.Get<T>(), xGm[off], cur * sizeof(T)); // MTE2
            Compare(maskBuf.Get<T>(), xGm[off], cur * sizeof(T)); // Vector
            Select(selBuf.Get<T>(), zerosBuf.Get<T>(), onesBuf.Get<T>(), maskBuf.Get<uint8_t>(), cur);
            Cast(castBuf.Get<uint8_t>(), selBuf.Get<T>(), cur, CAST_TYPE::NONE); // Vector
            DataCopyPad(outGm[off], castBuf.Get<uint8_t>(), cur * sizeof(uint8_t)); // MTE3
            off += cur;
        }
    }
    // Data.
    GlobalTensor<T> xGm, oGm;
    GlobalTensor<uint8_t> outGm;
    uint32_t totalCount, otherCount;
    uint32_t tileElems, tileBytes;
    bool isBroadcast;

    // UB buffers.
    TPipe pipe;
    TBuf<TPosition::VECCALC> xBuf, oBuf, zerosBuf, onesBuf;
    TBuf<TPosition::VECCALC> maskBuf, selBuf, castBuf;
};

// Instantiation for supported types.
// NOTE: Compare(CMPMODE::GT) natively supports FP32 and FP16 only.
//       INT32/BF16/INT8/INT16 need a wrapper that casts to FP32 first.
//
//       For the first iteration, test with float first.
using GreaterFP32 = Greater<float>;
// using GreaterFP16 = Greater<half>;   // uncomment after FP32 passes
