// CPU metadata only. One writer (Engine::PresentLoop); serialize after stop.
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <deque>
#include <iomanip>
#include <ostream>

namespace fs {

class PlayoutTrace {
public:
    // Only the last five outcomes are terminal drops. A failed Present can
    // be retried; a gate or waitable-object miss is only a poll observation.
    enum class Kind { Pair, Source, Accepted, Refused, Flush, Rephase,
                      Late, Capacity, Skipped, Generation, Invalid };
    struct Event {
        Kind kind;
        double at, capture, deadline;
        size_t depth;
        bool intermediate = false;
        double next = 0; // superseding PTS for Late/Skipped; next queued PTS for Capacity
        size_t count = 1; // outputs planned or flushed
        double dt = 0, original = 0, start = 0, end = 0;
        bool guarded = false;
        double submit = 0, slotWait = 0;
    };

    explicit PlayoutTrace(double origin) : origin_(origin) {}

    // Called only for a due head. No second DXGI query. Capture/enqueue can
    // run before admission, so a preceding poll is timestamped, not inferred.
    void Poll(double now, double gateAnchor, double interval, size_t due,
              bool eligible, bool acquired, unsigned limit, bool waitable, bool fromStart = false) {
        auto& b = Bucket(now);
        b.peakDue = std::max(b.peakDue,due);
        poll_.at = now;
        poll_.due = due;
        poll_.limit = limit;
        poll_.waitable = waitable;
        poll_.minimum = interval;
        poll_.anchor = gateAnchor;
        poll_.fromStart = fromStart;
        poll_.allowAt = gateAnchor + interval;
        if (!eligible) {
            ++b.gatePolls;
            ++poll_.gatePolls;
            poll_.gateAt = now;
        } else if (!acquired) {
            ++b.slotMisses;
            ++poll_.slotMisses;
            poll_.missAt = now;
        }
    }

    void Record(const Event& e, uint64_t captureDrops, float flow, float blend) {
        auto& b = Bucket(e.at);
        b.peakDepth = std::max(b.peakDepth,e.depth);
        b.captureDropsTotal = captureDrops;
        b.flowMax = std::max(b.flowMax,flow);
        b.blendMax = std::max(b.blendMax,blend);
        switch (e.kind) {
        case Kind::Pair:
            if (b.pairs++ == 0) {
                b.minDt = b.maxDt = e.dt;
                b.minLead = e.deadline - e.at;
                b.maxReadyLag = e.at - e.capture;
            }
            b.minDt = std::min(b.minDt,e.dt);
            b.maxDt = std::max(b.maxDt,e.dt);
            b.minLead = std::min(b.minLead,e.deadline - e.at);
            b.maxReadyLag = std::max(b.maxReadyLag,e.at - e.capture);
            b.guarded += e.guarded;
            b.planned += e.count;
            break;
        case Kind::Source: ++b.planned; break;
        case Kind::Accepted:
            ++b.accepted;
            if (lastReturn_ > 0) b.maxGap = std::max(b.maxGap,e.at-lastReturn_);
            b.maxAge = std::max(b.maxAge,e.at-e.capture);
            b.maxPresenter = std::max(b.maxPresenter,e.at-e.submit);
            b.maxSlotWait = std::max(b.maxSlotWait,e.slotWait);
            break;
        case Kind::Refused: ++b.refused; break;
        case Kind::Flush: b.flushed += e.count; break;
        case Kind::Rephase: ++b.rephases; break;
        case Kind::Late: ++b.late; break;
        case Kind::Capacity: ++b.capacity; break;
        case Kind::Skipped: ++b.skipped; break;
        case Kind::Generation: ++b.failed; break;
        case Kind::Invalid: ++b.invalid; break;
        }
        const Row row{++sequence_, e, poll_, lastReturn_, captureDrops, flow, blend};
        Track(row);
        if (e.kind == Kind::Accepted) {
            lastReturn_ = e.at;
            poll_ = {};
        }
    }

    // One small row per occupied second, not one row per poll/frame. Keep
    // the whole activation; never wrap or discard startup like present.csv.
    void WriteSeconds(std::ostream& out) const {
        out << "activation_second,planned,accepted,late,capacity,pre_dispatch,generation_failure,invalid,"
               "flushed,present_refused,gate_blocked_polls,slot_miss_polls,pairs,cadence_limited,"
               "peak_depth,peak_due,min_capture_dt_ms,max_capture_dt_ms,max_ready_minus_capture_ms,"
               "min_first_pts_minus_ready_ms,max_present_gap_ms,max_b_age_ms,max_presenter_ms,"
               "max_slot_wait_ms,max_flow_gpu_ema_ms,max_blend_gpu_ema_ms,wgc_drops_total_at_last_event,queue_rephases\n"
            << std::fixed << std::setprecision(5);
        for (const auto& b : bins_)
            out << b.second << ',' << b.planned << ',' << b.accepted << ',' << b.late << ','
                << b.capacity << ',' << b.skipped << ',' << b.failed << ',' << b.invalid << ','
                << b.flushed << ',' << b.refused << ',' << b.gatePolls << ',' << b.slotMisses << ','
                << b.pairs << ',' << b.guarded << ',' << b.peakDepth << ',' << b.peakDue << ','
                << b.minDt*1000 << ',' << b.maxDt*1000 << ',' << b.maxReadyLag*1000 << ','
                << b.minLead*1000 << ',' << b.maxGap*1000 << ',' << b.maxAge*1000 << ','
                << b.maxPresenter*1000 << ',' << b.maxSlotWait*1000 << ',' << b.flowMax << ','
                << b.blendMax << ',' << b.captureDropsTotal << ',' << b.rephases << '\n';
    }

    void WriteBursts(std::ostream& out) {
        Finish();
        out << "burst_first_s,burst_last_s,burst_drops,seq,event,event_s,capture_b_s,deadline_s,"
               "next_pts_s,depth,intermediate,count,capture_dt_ms,original_start_s,start_s,end_s,"
               "cadence_limited,previous_return_s,poll_s,due,min_interval_ms,gate_until_s,"
               "gate_blocked_polls,last_block_s,slot_miss_polls,last_miss_s,dxgi_limit,waitable,"
               "submit_s,slot_wait_ms,wgc_drops_total,flow_gpu_ema_ms,blend_gpu_ema_ms,gate_anchor_s,gate_from_start\n"
            << std::fixed << std::setprecision(7);
        static constexpr const char* labels[] = {"pair","source","accepted","present_refused",
            "flush","rephase","late","capacity","pre_dispatch","generation_failure","invalid"};
        for (const auto& w : windows_) {
            if (!w.drops) continue;
            const auto write = [&](const Row& row) {
                const auto& e = row.event;
                const auto& p = row.poll;
                out << w.first << ',' << w.last << ',' << w.drops << ',' << row.seq << ','
                    << labels[static_cast<size_t>(e.kind)] << ',' << e.at << ',' << e.capture << ','
                    << e.deadline << ',' << e.next << ',' << e.depth << ',' << e.intermediate << ','
                    << e.count << ',' << e.dt*1000 << ',' << e.original << ',' << e.start << ','
                    << e.end << ',' << e.guarded << ',' << row.previous << ',' << p.at << ','
                    << p.due << ',' << p.minimum*1000 << ',' << p.allowAt << ',' << p.gatePolls << ','
                    << p.gateAt << ',' << p.slotMisses << ',' << p.missAt << ',' << p.limit << ','
                    << p.waitable << ',' << e.submit << ',' << e.slotWait*1000 << ','
                    << row.captureDrops << ',' << row.flow << ',' << row.blend << ','
                    << p.anchor << ',' << p.fromStart << '\n';
            };
            for (size_t i=0; i<w.headCount; ++i) write(w.head[i]);
            const size_t n = std::min(w.tailCount,w.tail.size());
            for (size_t i=w.tailCount-n; i<w.tailCount; ++i) write(w.tail[i % w.tail.size()]);
        }
    }

private:
    struct Bin {
        uint64_t second=0, planned=0, accepted=0, late=0, capacity=0, skipped=0, failed=0, invalid=0;
        uint64_t rephases=0, flushed=0, refused=0, gatePolls=0, slotMisses=0, pairs=0, guarded=0, captureDropsTotal=0;
        size_t peakDepth=0, peakDue=0;
        double minDt=0, maxDt=0, maxReadyLag=0, minLead=0, maxGap=0, maxAge=0, maxPresenter=0, maxSlotWait=0;
        float flowMax=0, blendMax=0;
    };
    struct Admission {
        double at=0, minimum=0, allowAt=0, gateAt=0, missAt=0, anchor=0;
        uint64_t gatePolls=0, slotMisses=0;
        size_t due=0;
        unsigned limit=0;
        bool waitable=false, fromStart=false;
    };
    struct Row {
        uint64_t seq;
        Event event;
        Admission poll;
        double previous;
        uint64_t captureDrops;
        float flow, blend;
    };
    struct Window {
        double first=0, last=0;
        uint64_t drops=0;
        size_t headCount=0, tailCount=0;
        std::array<Row,96> head;
        std::array<Row,64> tail;
    };

    Bin& Bucket(double at) {
        const auto second = static_cast<uint64_t>(std::max(0.,at-origin_));
        if (bins_.empty() || bins_.back().second != second) {
            bins_.emplace_back();
            bins_.back().second = second;
            if (bins_.size() > 1) bins_.back().captureDropsTotal = bins_[bins_.size()-2].captureDropsTotal;
        }
        return bins_.back();
    }

    // Eight strongest bursts + one workspace. Adjacent terminal drops with
    // <=100 ms between them form one burst. Keep both ends even under overload.
    void Finish() {
        if (!windows_[active_].drops) return;
        for (size_t i=0; i<windows_.size(); ++i)
            if (windows_[i].drops < windows_[active_].drops) active_ = i;
        auto& w = windows_[active_];
        w.drops = w.headCount = w.tailCount = 0;
    }
    void Track(const Row& row) {
        const double now = row.event.at;
        if (windows_[active_].drops && now-windows_[active_].last > 0.100) Finish();
        auto& w = windows_[active_];
        if (row.event.kind >= Kind::Late) {
            if (!w.drops) {
                w.first = now;
                const size_t n = std::min(seen_,history_.size());
                for (size_t i=seen_-n; i<seen_; ++i)
                    w.head[w.headCount++] = history_[i % history_.size()];
            }
            ++w.drops;
            w.last = now;
        }
        if (w.drops) {
            if (w.headCount < w.head.size()) w.head[w.headCount++] = row;
            else w.tail[w.tailCount++ % w.tail.size()] = row;
        }
        history_[seen_++ % history_.size()] = row;
    }

    double origin_, lastReturn_ = 0;
    uint64_t sequence_ = 0;
    size_t seen_ = 0, active_ = 0;
    Admission poll_;
    std::deque<Bin> bins_;
    std::array<Row,32> history_;
    std::array<Window,9> windows_;
};

} // namespace fs
