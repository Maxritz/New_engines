#include "engine/gguf.h"
#include <exception>
#include <iostream>
int main(int argc, char** argv) {
    if (argc != 2) { std::cerr << "usage: gguf_inspect MODEL.gguf\n"; return 2; }
    try {
        const auto model = engine::gguf::inspect(argv[1]);
        std::cout << "GGUF version=" << model.version << " bytes=" << model.file_size << " data_offset=" << model.data_offset << '\n';
        for (const auto& m : model.metadata) std::cout << "meta " << m.key << " [" << m.type << "] = " << m.value << '\n';
        for (const auto& t : model.tensors) {
            std::cout << "tensor " << t.name << " [";
            for (std::size_t i = 0; i < t.dimensions.size(); ++i) std::cout << (i ? "," : "") << t.dimensions[i];
            std::cout << "] " << engine::gguf::tensor_type_name(t.type) << "(" << t.type << ") bytes=" << (t.byte_size ? std::to_string(t.byte_size) : "unknown") << " offset=" << t.offset << '\n';
        }
    } catch (const std::exception& e) { std::cerr << "GGUF: " << e.what() << '\n'; return 1; }
}
