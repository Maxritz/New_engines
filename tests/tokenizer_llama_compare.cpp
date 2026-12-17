#include "engine/tokenizer.h"
#include "llama.h"
#include <iostream>
#include <string>
#include <vector>
int main(int argc,char** argv) {
 if(argc!=2)return 2;
 auto tok=engine::SpmTokenizer::from_gguf(argv[1]);
 llama_backend_init(); auto p=llama_model_default_params(); p.vocab_only=true;
 auto* model=llama_model_load_from_file(argv[1],p); if(!model) return 2;
 auto* vocab=llama_model_get_vocab(model);
 std::vector<std::string> cases={"","hello","Hello world!"," a  b","the quick brown fox jumps over the lazy dog",u8"café नमस्ते 🚀","a\nb\tccc","0123456789","something_really_long_and_unusual_123"};
 for(auto& s:cases) for(bool special:{false,true}) {
  auto got=tok.encode(s,special); std::vector<llama_token> ref(s.size()*8+10);
  int n=llama_tokenize(vocab,s.data(),int(s.size()),ref.data(),int(ref.size()),special,false);
  if(n<0) { std::cerr << "reference buffer error\n"; return 1; } ref.resize(n);
  if(got!=ref) { std::cerr << "mismatch for: " << s << " special=" << special << "\nours:"; for(auto v:got)std::cerr<<' '<<v; std::cerr<<"\nref: "; for(auto v:ref)std::cerr<<' '<<v; std::cerr<<'\n';return 1; }
 }
 std::cout << cases.size()*2 << " tokenizer comparisons passed\n"; llama_model_free(model); llama_backend_free();
}
