// Compare x2 deadline policies with identical recorded pair availability.
// This model excludes the OS compositor and the actual time spent in Present.
#include "../src/core/PacerMath.h"
#include <iostream>
#include <sstream>
#include <fstream>
#include <vector>
#include <deque>
#include <iomanip>
struct Pair { double capture,ready,original,start,end; };
struct Slot { double pts,capture; bool generated; };
double pct(std::vector<double> v, double q) {
    if (v.empty()) return 0;
    std::sort(v.begin(),v.end());
    return v[size_t(q*(v.size()-1))]*1000;
}
void run(const std::vector<Pair>& pairs,double hz,bool updated,double periodScale,size_t cap){
    fs::ResponsiveClock clock;
    std::deque<Slot> pending;
    std::vector<double> gaps,ages;
    double last=0,now=0,prevEnd=pairs.front().original;
    size_t capacity=0,late=0,resets=0,accepted=0;
    auto drain=[&](double until){
        while(!pending.empty()){
            double at=std::max({now,last+periodScale/hz,pending.front().pts});
            if(at>=until)break;
            while(pending.size()>1 && pending[1].pts<=at){
                ++late;
                pending.pop_front();
            }
            if(last>0) gaps.push_back(at-last);
            if(!pending.front().generated) ages.push_back(at-pending.front().capture);
            else ++accepted;
            last=at;
            pending.pop_front();
        }
        now=until;
    };
    for(size_t i=0;i<pairs.size();++i){
        auto p=pairs[i];
        drain(p.ready);
        if(updated && i){
            auto next=clock.Schedule(prevEnd,p.capture,p.ready,p.capture-pairs[i-1].capture,
                                     hz,pending.size(),.120);
            p.start=next.start; p.end=next.end;
            resets+=next.recovered;
        }else resets+=p.start>p.original;
        prevEnd=p.end;
        auto plan=fs::FramePacingScheduler::BuildSegment(p.start,p.end,2);
        for(size_t k=0;k<plan.count;++k){
            if(fs::FramePacingScheduler::Superseded(plan,k,now)){++late;continue;}
            if(pending.size()>=cap){pending.pop_front();++capacity;}
            pending.push_back({plan.frames[k].pts,p.capture,k==0});
        }
    }
    drain(now+1);
    std::cout<<std::fixed<<std::setprecision(3)<<(updated?"candidate":"recorded")<<','
        <<periodScale<<','<<capacity<<','<<late<<','<<resets<<','<<accepted<<','
        <<pct(gaps,.95)<<','<<pct(gaps,.99)<<','<<pct(ages,.50)<<','<<pct(ages,.95)<<'\n';
}
int main(int argc,char** argv){
    if(argc!=3){std::cerr<<"usage: replay_low pairs.csv refresh_hz\n";return 1;}
    double hz=std::stod(argv[2]);
    std::ifstream input(argv[1]);
    std::vector<Pair> pairs;
    std::string line;
    std::getline(input,line);
    size_t cap=0;
    while(std::getline(input,line)){
        std::replace(line.begin(),line.end(),',',' ');
        std::istringstream row(line);
        Pair p{};
        int depth,target,factor,adaptive;
        if(!(row>>p.capture>>p.ready>>p.original>>p.start>>p.end>>depth>>target>>cap>>factor>>adaptive)
            || factor!=2 || adaptive || cap==0) return 2;
        pairs.push_back(p);
    }
    if(pairs.empty()||!std::isfinite(hz)||hz<=0)return 3;
    std::cout<<"schedule,min_period_multiplier,capacity_drops,late_drops,recoveries,gen,gap_p95,gap_p99,endpoint_age_p50,endpoint_age_p95\n";
    for(double scale:{1.,1.1,1.25}){
        run(pairs,hz,false,scale,cap);
        run(pairs,hz,true,scale,6);
    }
}
