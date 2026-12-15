#include "../src/neural/RifeQualityMath.h"
#include <cassert>
#include <limits>
#include <iostream>

int main() {
    using namespace fs::rife;
    constexpr uint8_t sample[]={
       10,20,30,255, 30,40,50,255, 65,75,85,255,
       50,60,70,255, 70,80,90,255, 95,105,115,255
    };
    constexpr size_t plane=32*32;
    std::vector<float> out;
    assert(PackHalf(sample,12,3,2,true,out));
    assert(out.size()==3*plane);
    const auto near=[](float a,float b){return std::abs(a-b)<1.e-6f;};
    assert(near(out[0],60.f/255.f) && near(out[plane],50.f/255.f) && near(out[2*plane],40.f/255.f));
    assert(near(out[1],100.f/255.f) && near(out[plane+1],90.f/255.f));
    assert(out[2]==0.f && out[32]==0.f && !PackHalf(sample,11,3,2,false,out));
    assert(PackHalf(sample,12,3,2,false,out));
    assert(near(out[0],40.f/255.f));
    std::vector<float> a(plane*3,0.f), b(plane*3,1.f);
    assert(!ObviousCut(a.data(),a.data(),2,1,32,32));
    assert(ObviousCut(a.data(),b.data(),2,1,32,32));
    std::vector<float> field(plane*5,0.f),packed,mask;
    field[0]=1.f;field[plane+1]=2.f;field[4*plane+1]=1.01f;
    assert(CropFields(field.data(),field.size(),2,1,32,32,packed,mask));
    assert(packed.size()==8 && packed[0]==1.f && packed[5]==2.f && mask[1]==1.f);
    assert(!CropFields(field.data(),field.size()-1,2,1,32,32,packed,mask));
    field[plane]=std::numeric_limits<float>::quiet_NaN();
    assert(!CropFields(field.data(),field.size(),2,1,32,32,packed,mask));
    std::cout << "RIFE half packing, obvious-cut gate and field layout tests passed\n";
}
