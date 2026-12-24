// Compares a serial-depth draft verifier with regular batched greedy decode.
// No drafter is timed; this cannot establish speculative-generation speedup.
//
// Optional --drafter FILE: loads the SHA-pinned .ned drafter artifact (item 8
// — independent format, docs/DRAFTER_ARTIFACT_SPEC.md), uses its deterministic
// propose_logits functor as a SYNTHETIC draft source (NOT a trained MTP/EAGLE
// head, NOT a real acceptance path), then runs the real engine's greedy
// verification against the model's target logits. The synthetic acceptance
// numbers are labeled as such and never presented as acceptance proof.
#include "engine/speculative.h"
#include "engine/drafter_artifact.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
using namespace engine::cpu;
using Clock=std::chrono::steady_clock;
static std::int32_t argmax(const std::vector<float>& v){return std::int32_t(std::max_element(v.begin(),v.end())-v.begin());}
int main(int argc,char** argv) {
 if(argc<2){std::cerr<<"usage: greedy_verifier_bench MODEL.gguf [--drafter FILE]\n";return 2;}
 std::string model_path, drafter_path;
 for(int i=1;i<argc;++i){
  const std::string a=argv[i];
  if(a=="--drafter"&&i+1<argc)drafter_path=argv[++i];
  else if(model_path.empty())model_path=a;
  else{std::cerr<<"unknown option: "<<a<<'\n';return 2;}
 }
 try {
  if(drafter_path.empty()){
   // existing behavior (no drafter): timing comparison only
   LlamaModel m(model_path,256,512ull<<20);m.set_threads(2);if(!m.set_packed_q8_head(true))throw std::runtime_error("packed head unavailable");
   constexpr int streams=4,depth=8,rounds=12;
   for(int i=0;i<streams;++i)m.create_sequence(i);
   auto reset=[&](){for(int i=0;i<streams;++i)m.reset_sequence(i);std::vector<SequenceToken> b;for(int i=0;i<streams;++i)b.push_back({std::uint64_t(i),std::int32_t(i+1)});return m.decode_sequences(b);};
   auto initial=reset();auto current=initial;std::vector<std::vector<std::int32_t>> tokens(streams);
   for(int t=0;t<depth;++t){std::vector<SequenceToken> b;for(int i=0;i<streams;++i){auto tok=argmax(current[i]);tokens[i].push_back(tok);b.push_back({std::uint64_t(i),tok});}current=m.decode_sequences(b);}
   const auto expected=current;
   for(int r=0;r<rounds;++r)for(int z=0;z<2;++z){
    bool verify=(r+z)%2;auto seed=reset();std::vector<GreedyDraft> drafts;for(int i=0;i<streams;++i)drafts.push_back({std::uint64_t(i),tokens[i],seed[i]});
    auto start=Clock::now();std::vector<std::vector<float>> result;
    if(verify){auto out=verify_greedy_drafts(m,drafts);for(auto& x:out){if(x.accepted!=depth)throw std::runtime_error("unexpected rejection");result.push_back(std::move(x.next_logits));}}
    else {result=seed;for(int t=0;t<depth;++t){std::vector<SequenceToken> b;for(int i=0;i<streams;++i){auto tok=argmax(result[i]);if(tok!=tokens[i][t])throw std::runtime_error("token mismatch");b.push_back({std::uint64_t(i),tok});}result=m.decode_sequences(b);}}
    auto stop=Clock::now();if(result!=expected)throw std::runtime_error("logits mismatch");
    if(r)std::cout<<"round="<<r<<" mode="<<(verify?"verify":"batched-greedy")<<" ms="<<std::chrono::duration<double,std::milli>(stop-start).count()<<'\n';
   }
   return 0;
  }

  // ---- Synthetic drafter path (item 8 wiring) ----
  std::string notice;
  DrafterArtifact drafter=load_drafter(drafter_path,&notice);  // SHA-pinned, fail-closed
  if(!notice.empty())std::cerr<<"[drafter] "<<notice<<'\n';
  std::string fingerprint=current_machine_fingerprint();
  if(fingerprint.empty()){std::cerr<<"[drafter] unsupported platform: no machine fingerprint\n";return 1;}
  // Tune-once cache, keyed on (artifact SHA-256, machine fingerprint);
  // a stale entry is rejected, never silently reused.
  const std::string cache_path=drafter_path+".tunecache";
  TuneOnceCache cache;
  bool cache_hit=tune_once_lookup(cache_path,drafter.payload_sha256,fingerprint,cache);
  std::cout<<"drafter="<<drafter_path<<" (width="<<drafter.width<<" vocab="<<drafter.vocab
           <<" max_draft="<<drafter.max_draft<<")"<<(cache_hit?" cache=hit":" cache=miss")<<"\n";
  std::cout<<"drafter_note=SYNTHETIC deterministic toy head; NOT a trained MTP/EAGLE drafter; no acceptance/speedup claim\n";
  LlamaModel m(model_path,256,512ull<<20);m.set_threads(2);if(!m.set_packed_q8_head(true))throw std::runtime_error("packed head unavailable");
  constexpr int streams=4;
  for(int i=0;i<streams;++i)m.create_sequence(i);
  auto reset=[&](){for(int i=0;i<streams;++i)m.reset_sequence(i);std::vector<SequenceToken> b;for(int i=0;i<streams;++i)b.push_back({std::uint64_t(i),std::int32_t(i+1)});return m.decode_sequences(b);};
  // Deterministic synthetic feature (fixed, documented); propose_logits maps width->vocab.
  std::vector<float> feature(drafter.width,0.25f);
  auto propose=[&](){
   auto logits=propose_logits(drafter,feature);
   return argmax(logits);
  };
  int accepted=0,checked=0;
  for(int r=0;r<8;++r){
   auto seed=reset();
   std::vector<GreedyDraft> drafts;
   for(int i=0;i<streams;++i){
    auto tok=propose();
    drafts.push_back({std::uint64_t(i),{tok},seed[i]});
   }
   auto out=verify_greedy_drafts(m,drafts);
   for(int i=0;i<streams;++i){accepted+=out[i].accepted;checked+=1;}
  }
  // Record the final proposal into the tune-once cache (honest: this is a
  // synthetic fixture, not a tuned acceptance measurement).
  TuneOnceCache out2;
  out2.usable=true;out2.artifact_sha256=drafter.payload_sha256;out2.machine_fingerprint=fingerprint;out2.call_count=1;
  out2.last_probed_logits=propose_logits(drafter,feature);
  if(tune_once_store(cache_path,drafter.payload_sha256,fingerprint,out2))std::cout<<"drafter=saved tunecache to "<<cache_path<<"\n";
  std::cout<<"synthetic-draft acceptance: accepted="<<accepted<<" checked="<<checked
           <<" (target argmax matched the synthetic proposal at the first position)\n";
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
