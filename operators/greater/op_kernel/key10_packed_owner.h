#ifndef GREATER_KEY10_PACKED_OWNER_H
#define GREATER_KEY10_PACKED_OWNER_H

// Included inside namespace device after the production period iterator.
class Key10PackedOwner {
public:
    __aicore__ inline void Init(GM_ADDR self, GM_ADDR other, GM_ADDR output,
        const BroadcastTiling &t, const greater_packed_owner::Plan &plan)
    {
        p = plan;
        broadcast.Load(t);
        inner.Load(t);
        selfGm.SetGlobalBuffer((__gm__ int32_t *)self, t.selfElements);
        otherGm.SetGlobalBuffer((__gm__ int32_t *)other, t.otherElements);
        outputGm.SetGlobalBuffer((__gm__ uint8_t *)output, t.totalElements);
        otherGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        pipe.InitBuffer(raw, 4U * p.rawElements);
        pipe.InitBuffer(reused, 4U * p.templateElements);
        pipe.InitBuffer(changing, 4U * (p.input0Elements + p.capacity));
        pipe.InitBuffer(scratch, 4U * M);
        pipe.InitBuffer(mask, greater_packed_owner::Align(M / 8U, 32U));
        pipe.InitBuffer(zero, 256U);
        // Define discarded EQ lanes. Valid GM reads/writes still use exact
        // byte lengths; alignment never grants permission to overread GM.
        AscendC::Duplicate(changing.Get<int32_t>(), static_cast<int32_t>(0),
            p.input0Elements + p.capacity);
        AscendC::Duplicate(scratch.Get<int32_t>(), static_cast<int32_t>(0), M);
        AscendC::Duplicate(zero.Get<half>(), static_cast<half>(0), 128U);
    }

    __aicore__ inline void Run()
    {
        InnerRunWorkIterator iterator;
        iterator.Init(broadcast, inner);
        InnerRunPeriodWork work{};
        if (!iterator.Next(broadcast, inner, work)) { return; }
        AllocateEvents();
        do {
            PrepareReused(work.selfBase);
            uint32_t slot = 0;
            uint32_t rows = Rows(work.rowCount);
            IssueChanging(slot, work.otherBase, rows);
            uint64_t completed = 0;
            while (completed < work.rowCount) {
                const uint64_t remaining = work.rowCount - completed - rows;
                const uint32_t nextRows = Rows(remaining);
                if (nextRows != 0) {
                    IssueChanging(slot ^ 1U, work.otherBase +
                        (completed + rows) * p.row, nextRows);
                }
                Consume(slot, rows, work.outputOffset + completed * p.row);
                completed += rows;
                rows = nextRows;
                slot ^= 1U;
            }
        } while (iterator.Next(broadcast, inner, work));
        DrainAndRelease();
    }

private:
    static constexpr uint32_t M = greater_packed_owner::COMPUTE_ELEMENTS;

    __aicore__ inline uint32_t Rows(uint64_t n) const
    { return static_cast<uint32_t>(n < p.panelRows ? n : p.panelRows); }

    __aicore__ inline AscendC::LocalTensor<int32_t> Input(uint32_t slot)
    { return changing.Get<int32_t>()[slot == 0 ? 0 : p.input0Elements]; }

    __aicore__ inline void WaitInputFree(uint32_t slot)
    {
        if (inputPending[slot]) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(inputFree[slot]);
            inputPending[slot] = false;
        }
    }

    __aicore__ inline void PrepareReused(uint64_t base)
    {
        // Only MTE3 completion returns ownership of a consumed input slot.
        // The MTE2 wait protects refill; this separate V wait protects the
        // next period's index arena, which is also inside changing[0].
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(periodFree);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(periodFree);
        WaitInputFree(0);
        WaitInputFree(1);
        const AscendC::DataCopyExtParams copy{1, p.row * 4U, 0, 0, 0};
        const AscendC::DataCopyPadExtParams<int32_t> pad{false, 0, 0, 0};
        AscendC::DataCopyPad(raw.Get<int32_t>(), selfGm[base], copy, pad);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(rawReady);
        auto index = Input(0);
        auto quotient = reused.Get<int32_t>();
        AscendC::CreateVecIndex(index, static_cast<int32_t>(0), p.indexElements);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(quotient, index, static_cast<int32_t>(p.multiplier), p.indexElements);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::ShiftRight(quotient, quotient, static_cast<int32_t>(p.shift), p.indexElements);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(quotient, quotient, -static_cast<int32_t>(p.row), p.indexElements);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(index, index, quotient, p.indexElements);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(index, index, static_cast<int32_t>(4), p.indexElements);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(rawReady);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Gather(reused.Get<int32_t>(), raw.Get<int32_t>(),
            index.ReinterpretCast<uint32_t>(), static_cast<uint32_t>(0), p.span);
        // Gather one aligned cyclic seed; extend values in UB rather than
        // generating quotient/index vectors for the full overhang. Every
        // source and destination is 32B aligned and their ranges are disjoint.
        for (uint32_t filled = p.span; filled < p.templateElements;) {
            const uint32_t left = p.templateElements - filled;
            const uint32_t n = left < filled ? left : filled;
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Adds(quotient[filled], quotient, static_cast<int32_t>(0), n);
            filled += n;
        }
        // Return the aliased index arena to MTE2 only after Gather has read it.
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(prepared);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(prepared);
    }

    __aicore__ inline void IssueChanging(uint32_t slot, uint64_t base, uint32_t rows)
    {
        WaitInputFree(slot);
        const AscendC::DataCopyExtParams copy{1, rows * p.row * 4U, 0, 0, 0};
        const AscendC::DataCopyPadExtParams<int32_t> pad{false, 0, 0, 0};
        AscendC::DataCopyPad(Input(slot), otherGm[base], copy, pad);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(inputReady[slot]);
    }

    __aicore__ inline void Select(uint32_t count)
    {
        // Proven C220 repeated-zero polarity: EQ(max(a,b),b) selects 0.
        // Keep the mask base 32B aligned for an odd number of 128-half repeats.
        const AscendC::BinaryRepeatParams params{1, 1, 1, 8, 0, 8};
        const uint32_t repeats = count / 128U;
        auto dst = scratch.Get<half>();
        if (repeats != 0) {
            AscendC::Select(dst, mask.Get<uint8_t>(), zero.Get<half>(), static_cast<half>(1),
                AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, static_cast<uint64_t>(128),
                static_cast<uint8_t>(repeats), params);
        }
        const uint32_t tail = count % 128U;
        if (tail != 0) {
            const bool backUp = repeats % 2U != 0;
            const uint32_t base = (backUp ? repeats - 1U : repeats) * 128U;
            AscendC::Select(dst[base], mask.Get<uint8_t>()[base / 8U], zero.Get<half>(),
                static_cast<half>(1), AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE,
                static_cast<uint64_t>(tail), static_cast<uint8_t>(backUp ? 2 : 1), params);
        }
    }

    __aicore__ inline void Consume(uint32_t slot, uint32_t rows, uint64_t outputOffset)
    {
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(inputReady[slot]);
        const uint32_t valid = rows * p.row;
        auto in = Input(slot);
        auto maximum = scratch.Get<int32_t>();
        auto out = in.ReinterpretCast<uint8_t>();
        uint32_t phase = 0;
        for (uint32_t done = 0; done < valid; done += M) {
            const uint32_t n = valid - done < M ? valid - done : M;
            const uint32_t count = greater_packed_owner::Align(n, 64U);
            // Phase and done are multiples of 8 INT32s, even for group8.
            // Full 4096-element compute chunks also keep every U8 output base
            // 32B aligned. No giant superrow repeat stride is encoded here.
            AscendC::Max(maximum, reused.Get<int32_t>()[phase], in[done],
                static_cast<int32_t>(n));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Compare(mask.Get<uint8_t>(), maximum, in[done], AscendC::CMPMODE::EQ, count);
            AscendC::PipeBarrier<PIPE_V>();
            Select(count);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(out[done], scratch.Get<half>(), AscendC::RoundMode::CAST_NONE, count);
            // Packed output [done,done+count) lies below the next unread
            // INT32 chunk [4*(done+M),...). The current chunk has been read
            // completely before Cast, and GM inputs are never written.
            AscendC::PipeBarrier<PIPE_V>();
            phase = greater_packed_owner::AdvancePhase(p, phase);
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(outputReady[slot]);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(outputReady[slot]);
        const AscendC::DataCopyExtParams copy{1, valid, 0, 0, 0};
        AscendC::DataCopyPad(outputGm[outputOffset], out, copy);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(inputFree[slot]);
        inputPending[slot] = true;
    }

    __aicore__ inline void AllocateEvents()
    {
        for (uint32_t i = 0; i < 2; ++i) {
            inputReady[i] = pipe.AllocEventID<AscendC::HardEvent::MTE2_V>();
            inputFree[i] = pipe.AllocEventID<AscendC::HardEvent::MTE3_MTE2>();
            outputReady[i] = pipe.AllocEventID<AscendC::HardEvent::V_MTE3>();
        }
        rawReady = pipe.AllocEventID<AscendC::HardEvent::MTE2_V>();
        prepared = pipe.AllocEventID<AscendC::HardEvent::V_MTE2>();
        periodFree = pipe.AllocEventID<AscendC::HardEvent::MTE3_V>();
    }

    __aicore__ inline void DrainAndRelease()
    {
        for (uint32_t i = 0; i < 2; ++i) {
            WaitInputFree(i);
            pipe.ReleaseEventID<AscendC::HardEvent::MTE2_V>(inputReady[i]);
            pipe.ReleaseEventID<AscendC::HardEvent::MTE3_MTE2>(inputFree[i]);
            pipe.ReleaseEventID<AscendC::HardEvent::V_MTE3>(outputReady[i]);
        }
        pipe.ReleaseEventID<AscendC::HardEvent::MTE2_V>(rawReady);
        pipe.ReleaseEventID<AscendC::HardEvent::V_MTE2>(prepared);
        pipe.ReleaseEventID<AscendC::HardEvent::MTE3_V>(periodFree);
    }

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> raw, reused, changing, scratch, mask, zero;
    AscendC::GlobalTensor<int32_t> selfGm, otherGm;
    AscendC::GlobalTensor<uint8_t> outputGm;
    BroadcastMetadata broadcast;
    InnerRunMetadata inner;
    greater_packed_owner::Plan p;
    int32_t inputReady[2]{}, inputFree[2]{}, rawReady = -1, prepared = -1;
    int32_t outputReady[2]{}, periodFree = -1;
    bool inputPending[2]{};
};
#endif
