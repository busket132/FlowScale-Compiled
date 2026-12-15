// Fixed x2 only. Identical capture/ready inputs, starting pair and queue capacity.
// No OS/DXGI emulation. Optional recorded host costs are only a sensitivity
// test: changing admission also changes which samples are presented and when.
#include "../src/core/PacerMath.h"
#include <iostream>
#include <sstream>
#include <fstream>
#include <vector>
#include <deque>
#include <iomanip>
#include <map>
#include <iterator>
#include <string>
struct Pair { double capture,ready,original,start,end,advance; };
struct Slot { double pts,capture; bool generated; };
double pct(std::vector<double> v, double q) {
    if (v.empty()) return 0;
    std::sort(v.begin(),v.end());
    return v[size_t(q*(v.size()-1))]*1000;
}
// The input is a FlowScale numeric timing export, not general quoted CSV.
using Costs = std::map<double,double>;
bool readCosts(const std::string& path, Costs& costs) {
    std::ifstream file(path);
    std::string line;
    if (!std::getline(file,line)) return false;
    auto split=[](const std::string& row) {
        std::vector<std::string> fields;
        std::istringstream in(row);
        std::string field;
        while(std::getline(in,field,',')) fields.push_back(field);
        return fields;
    };
    const auto header=split(line);
    auto column=[&](const char* name) {
        return size_t(std::find(header.begin(),header.end(),name)-header.begin());
    };
    const auto submit=column("submit_s"), event=column("event");
    const bool bursts=event<header.size();
    const auto value=column(bursts?"event_s":"presenter_ms");
    if (submit>=header.size() || value>=header.size()) return false;
    try {
        while(std::getline(file,line)) {
            const auto row=split(line);
            if(bursts && row.at(event)!="accepted") continue;
            const double t=std::stod(row.at(submit)), v=std::stod(row.at(value));
            const double duration=bursts?v-t:v*.001;
            if(!(t>0.) || !std::isfinite(t) || duration<0. || !std::isfinite(duration)) return false;
            costs[t]=duration; // deduplicate overlapping burst windows
        }
    } catch(const std::exception&) { return false; }
    return !file.bad();
}

double estimateCost(const Costs& costs,double t,double fallback) {
    if(costs.empty()) return fallback;
    auto it=costs.lower_bound(t);
    if(it==costs.end() || (it!=costs.begin() && t-std::prev(it)->first < it->first-t)) --it;
    return std::abs(it->first-t)<.025 ? it->second : fallback;
}

enum class Policy { Recorded, Baseline, Cadence, Rephase, HostStart };
void run(const std::vector<Pair>& pairs,double hz,Policy policy,double periodScale,size_t cap,
         double cost,double poll,const Costs& costs){
    fs::ResponsiveClock clock;
    std::deque<Slot> pending;
    std::vector<double> gaps,ages,allAges;
    double last=0,now=0,prevEnd=pairs.front().original;
    size_t capacity=0,late=0,skipped=0,resets=0,accepted=0,guarded=0;
    size_t rephases=0, sampled=0;
    double lastSubmit=0., minimumStartGap=0.;
    const bool host=policy==Policy::HostStart;
    auto gate=[&] {
        if(host) return fs::MakeSubmitGate(hz,0.,last,lastSubmit,true,true);
        return fs::SubmitGate{last,periodScale/hz,false};
    };
    double peakAdvance=0.;
    auto drain=[&](double until){
        while(!pending.empty()){
            const auto admission=gate();
            double at=std::max({now,admission.anchor+admission.interval,pending.front().pts});
            if(poll>0.) at=now+std::ceil((at-now)/poll)*poll;
            if(at>=until)break;
            while(pending.size()>1 && pending[1].pts<=at){
                ++late;
                pending.pop_front();
            }
            if(lastSubmit>0. && (minimumStartGap==0. || at-lastSubmit<minimumStartGap))
                minimumStartGap=at-lastSubmit;
            lastSubmit=at;
            const double measured=estimateCost(costs,at,-1.);
            if(measured>=0.) ++sampled;
            at+=measured>=0. ? measured : cost;
            now=at;
            if(last>0) gaps.push_back(at-last);
            allAges.push_back(at-pending.front().capture);
            if(!pending.front().generated) ages.push_back(at-pending.front().capture);
            else ++accepted;
            last=at;
            pending.pop_front();
        }
        now=std::max(now,until);
    };
    for(size_t i=0;i<pairs.size();++i){
        auto p=pairs[i];
        drain(p.ready);
        // The clipped prefix and prior queue are unknown. All simulations
        // seed from the first recorded plan; recorded is a reference only.
        if(policy!=Policy::Recorded && i){
            auto next=clock.Schedule(prevEnd,p.capture,now,p.capture-pairs[i-1].capture,
                                     hz,pending.size(),.120,policy!=Policy::Baseline);
            p.start=next.start; p.end=next.end;
            resets+=next.recovered;
            guarded+=next.cadenceLimited;
        }else resets+=p.start>p.original;
        prevEnd=p.end;
        const bool futureHead=!pending.empty() && pending.front().pts>now;
        const auto capacityBefore=capacity;
        auto plan=fs::FramePacingScheduler::BuildSegment(p.start,p.end,2);
        for(size_t k=0;k<plan.count;++k){
            if(fs::FramePacingScheduler::Superseded(plan,k,now)){++skipped;continue;}
            if(pending.size()>=cap){pending.pop_front();++capacity;}
            pending.push_back({plan.frames[k].pts,p.capture,k==0});
        }
        double advance=0.;
        if(policy==Policy::Rephase || host){
            const bool displaced=futureHead && capacity>capacityBefore && pending.size()==cap;
            const auto admission=gate();
            advance=fs::RephaseFutureQueue(pending,displaced,now,admission.anchor,admission.interval);
        }else if(policy==Policy::Recorded && p.advance>0.){
            advance=p.advance;
            for(auto& item:pending) item.pts-=advance;
        }
        prevEnd-=advance;
        if(advance>0.) ++rephases;
        peakAdvance=std::max(peakAdvance,advance);
    }
    drain(INFINITY);
    const auto name = policy==Policy::Recorded ? "recorded" :
                      policy==Policy::Baseline ? "baseline" :
                      policy==Policy::Cadence ? "cadence" : host ? "host_start" : "rephase";
    std::cout<<std::fixed<<std::setprecision(3)<<name<<','
        <<periodScale<<','<<capacity<<','<<late<<','<<resets<<','<<accepted<<','
        <<pct(gaps,.95)<<','<<pct(gaps,.99)<<','<<pct(ages,.50)<<','<<pct(ages,.95)<<','
        <<pct(allAges,.95)<<','<<skipped<<','<<guarded<<','<<pairs.size()*2<<','
        <<1000.*(late+capacity+skipped)/(pairs.size()*2)<<','
        <<pct(gaps,1.)<<','<<rephases<<','<<peakAdvance*1000<<','<<cost*1000<<','<<poll*1000<<','
        <<std::setprecision(6)<<minimumStartGap*1000<<','<<sampled<<','
        <<std::count_if(gaps.begin(),gaps.end(),[&](double v){return v+1.e-8<1./hz;})<<'\n';
}
int main(int argc,char** argv){
    const bool sweep = argc>1 && std::string(argv[1])=="--queue-caps";
    if(sweep) { --argc; ++argv; }
    if(argc!=3 && (argc<5 || argc>7)){
        std::cerr<<"usage: replay_low [--queue-caps] pairs.csv refresh_hz [present_cost_ms poll_step_ms [present.csv [pacing_bursts.csv]]]\n";return 1;
    }
    const double cost=argc>=5 ? std::stod(argv[3])*.001 : 0.;
    const double poll=argc>=5 ? std::stod(argv[4])*.001 : 0.;
    if(!std::isfinite(cost)||!std::isfinite(poll)||cost<0.||poll<0.) return 3;
    Costs costs;
    for(int i=5;i<argc;++i) {
        if(!readCosts(argv[i],costs)) {
            std::cerr<<"Invalid timing export: "<<argv[i]<<"\n";
            return 4;
        }
    }
    double hz=std::stod(argv[2]);
    std::ifstream input(argv[1]);
    std::vector<Pair> pairs;
    std::string line;
    std::getline(input,line);
    const bool hasAdvance=line.find("queue_advance_s")!=std::string::npos;
    size_t cap=0;
    while(std::getline(input,line)){
        std::replace(line.begin(),line.end(),',',' ');
        std::istringstream row(line);
        Pair p{};
        int depth,target,factor,adaptive;
        if(!(row>>p.capture>>p.ready>>p.original>>p.start>>p.end>>depth>>target>>cap>>factor>>adaptive)
            || (hasAdvance && !(row>>p.advance)) || p.advance<0.
            || factor!=2 || adaptive || target!=3 || cap!=6 || p.end<=p.start ||
               (!pairs.empty() && (p.capture<=pairs.back().capture || p.ready<pairs.back().ready ||
                 std::abs(p.original-(pairs.back().end-pairs.back().advance))>1.e-6))) {
            std::cerr<<"Expected continuous Low latency x2 pairs, row "<<pairs.size()+2<<"\n";
            return 2;
        }
        pairs.push_back(p);
    }
    if(pairs.empty()||!std::isfinite(hz)||hz<=0)return 3;
    if(sweep) std::cout<<"queue_cap,";
    std::cout<<"schedule,min_period_multiplier,capacity_drops,late_drops,recoveries,gen,gap_p95,gap_p99,endpoint_age_p50,endpoint_age_p95,all_age_p95,pre_dispatch,guarded,planned,drops_per_1000,gap_max,rephases,max_advance_ms,cost_ms,poll_ms,min_host_start_ms,sampled_calls,returns_under_refresh\n";
    if(sweep) {
        for(size_t trial=2;trial<=cap;++trial) {
            std::cout<<trial<<',';
            run(pairs,hz,Policy::HostStart,1.,trial,cost,poll,costs);
        }
        return 0;
    }
    for(double scale:{.9,1.,1.1,1.25}){
        for(auto mode:{Policy::Recorded,Policy::Baseline,Policy::Cadence,Policy::Rephase})
            run(pairs,hz,mode,scale,cap,cost,poll,costs);
    }
    // v3 always uses one whole monitor period between host call starts.
    run(pairs,hz,Policy::HostStart,1.,cap,cost,poll,costs);
}
