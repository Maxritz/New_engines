#include "engine/decoder.h"
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

using namespace engine::cpu;
static void check(bool b) { if (!b) throw std::runtime_error("decoder test failed"); }
static bool near(float a,float b) { return std::abs(a-b)<1e-5f; }
int main() {
    try {
        LayerWeights w{}; w.width=2; w.hidden=2; w.epsilon=1e-5f; w.rope_base=10000;
        w.attention_norm=w.ffn_norm={1,1}; w.q=w.k=w.v=w.o={1,0,0,1};
        w.gate=w.up=w.down={0,0,0,0};
        DecoderLayer layer(w,2);
        float a[]={1,2}, b[]={3,1}, y[2], first[2], second[2];
        check(layer.forward(a,first) && layer.position()==1);
        float scale=1/std::sqrt(2.5f+1e-5f);
        check(near(first[0],1+scale) && near(first[1],2+2*scale));
        check(layer.forward(b,second) && !layer.forward(a,y) && layer.position()==2);
        check(layer.rewind(1) && layer.forward(b,y) && near(y[0],second[0]) && near(y[1],second[1]));
        check(!layer.rewind(3)); layer.reset();
        check(layer.forward(a,y) && near(y[0],first[0]) && near(y[1],first[1]));
        float invalid[]={std::numeric_limits<float>::quiet_NaN(),0};
        check(!layer.forward(invalid,y) && layer.position()==1);
        bool threw=false; try { w.q.pop_back(); DecoderLayer bad(w,2); } catch (const std::invalid_argument&) { threw=true; }
        check(threw);
        std::cout << "decoder layer tests passed\n";
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
