// Simulate ONLY queue capacity, with the original endpoint deadlines.
// Input is a fixed x2 present.csv with separate real endpoints.
// Build: g++ -std=c++20 -O2 tools/replay_queue.cpp -o replay_queue
#include "../src/core/PacerMath.h"
#include <algorithm>
#include <deque>
#include <fstream>
#include <iostream>
#include <sstream>
#include <vector>

struct Endpoint { double capture, pts; };

void replay(const std::vector<Endpoint>& frames, double delay, double hz, size_t limit) {
    std::deque<fs::ScheduledFrame> pending;
    std::vector<double> intervals;
    double clock = 0, last = 0;
    int capacity = 0, late = 0, accepted = 0;
    auto drain = [&](double until) {
        while (!pending.empty()) {
            double at = std::max({clock, last+1.0/hz, pending.front().pts});
            if (at >= until) break;
            while (pending.size() > 1 && pending[1].pts <= at) {
                ++late;
                pending.pop_front();
            }
            if (last > 0) intervals.push_back(1000*(at-last));
            accepted += pending.front().generated;
            pending.pop_front();
            last = at;
        }
        clock = until;
    };
    for (size_t i=1;i<frames.size();++i) {
        const auto& f = frames[i];
        drain(f.capture+delay);
        auto plan=fs::FramePacingScheduler::BuildSegment(frames[i-1].pts,f.pts,2);
        for (size_t j=0;j<plan.count;++j) {
            if (fs::FramePacingScheduler::Superseded(plan,j,clock)) { ++late; continue; }
            if (pending.size() >= limit) {
                ++capacity;
                pending.pop_front();
            }
            pending.push_back(plan.frames[j]);
        }
    }
    drain(clock+10.0);
    if (intervals.empty()) return;
    std::sort(intervals.begin(), intervals.end());
    std::cout << delay*1000 << ',' << limit << ',' << capacity << ',' << late << ','
              << accepted << ',' << intervals[size_t(.95*(intervals.size()-1))] << ','
              << intervals[size_t(.99*(intervals.size()-1))] << '\n';
}

int main(int argc, char** argv) {
    if (argc!=3) { std::cerr << "usage: replay_queue present.csv refresh_hz\n"; return 1; }
    std::ifstream input(argv[1]);
    double hz=std::stod(argv[2]);
    std::string line;
    std::getline(input,line);
    std::vector<Endpoint> frames;
    while (std::getline(input,line)) {
        std::replace(line.begin(),line.end(),',',' ');
        std::istringstream row(line);
        double capture,pts,returned,lag,flow,blend;
        int generated;
        if (!(row>>capture>>pts>>returned>>lag>>flow>>blend>>generated)) return 2;
        if (!generated) frames.push_back({capture,pts});
    }
    if (frames.size()<2 || !std::isfinite(hz) || hz<=0) return 3;
    std::cout << "ready_delay_ms,capacity,capacity_drops,late_drops,intermediates,p95_ms,p99_ms\n";
    for (double delay : {0.,.002,.004,.006})
        for (size_t cap : {size_t(5),fs::BurstCapacity(5,2,10)}) replay(frames,delay,hz,cap);
}
