#include "engine/llama_compat.h"
#include <iostream>
#include <stdexcept>
int main(){
 try{
  auto check=[](engine::LlamaCompatOptions o){bool ok=false;try{engine::LlamaCompat x("nonexistent-compat-model.gguf",o);}catch(const std::invalid_argument&){ok=true;}if(!ok)throw std::runtime_error("invalid options accepted");};
  engine::LlamaCompatOptions o;o.context=0;check(o);o={};o.batch=0;check(o);o={};o.batch=o.context+1;check(o);o={};o.threads=0;check(o);o={};o.gpu_layers=-1;check(o);
  bool ok=false;try{engine::LlamaCompat x("",{});}catch(const std::invalid_argument&){ok=true;}if(!ok)throw std::runtime_error("empty path accepted");
  ok=false;try{engine::LlamaCompat x("nonexistent-compat-model.gguf",{});}catch(const std::runtime_error&){ok=true;}if(!ok)throw std::runtime_error("missing file accepted");
  std::cout<<"compatibility options validated\n";
 }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
}
