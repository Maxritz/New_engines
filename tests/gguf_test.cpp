#include "engine/gguf.h"
#include <cstdio>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using Bytes = std::vector<unsigned char>;
static void put(Bytes& b, std::uint64_t v, int n) { for (int i = 0; i < n; ++i) b.push_back(static_cast<unsigned char>(v >> (8 * i))); }
static void str(Bytes& b, const std::string& s) { put(b, s.size(), 8); b.insert(b.end(), s.begin(), s.end()); }
static Bytes fixture() {
    Bytes b{'G','G','U','F'}; put(b, 3, 4); put(b, 1, 8); put(b, 3, 8);
    str(b, "general.architecture"); put(b, 8, 4); str(b, "llama");
    str(b, "general.alignment"); put(b, 4, 4); put(b, 32, 4);
    str(b, "tokenizer.ggml.tokens"); put(b, 9, 4); put(b, 8, 4); put(b, 2, 8); str(b, "a"); str(b, "b");
    str(b, "weight"); put(b, 2, 4); put(b, 2, 8); put(b, 2, 8); put(b, 0, 4); put(b, 0, 8);
    while (b.size() % 32) b.push_back(0);
    b.insert(b.end(), 16, 0); return b;
}
static Bytes arrays() {
    Bytes b{'G','G','U','F'}; put(b,3,4); put(b,0,8); put(b,4,8);
    str(b,"tokens"); put(b,9,4); put(b,8,4); put(b,2,8); str(b,"hello"); str(b,"world");
    str(b,"scores"); put(b,9,4); put(b,6,4); put(b,2,8); put(b,0x3f800000,4); put(b,0xc0000000,4);
    str(b,"types"); put(b,9,4); put(b,5,4); put(b,2,8); put(b,0xffffffff,4); put(b,0x80000000,4);
    str(b,"small"); put(b,6,4); put(b,0x358637bd,4); // 1e-6
    return b;
}
static Bytes varied_strings() {
    Bytes b{'G','G','U','F'};put(b,3,4);put(b,0,8);put(b,2,8);
    str(b,"tokens");put(b,9,4);put(b,8,4);put(b,5,8);
    for(std::size_t n:{0u,1u,256u,257u,8192u})str(b,std::string(n,'x'));
    str(b,"following");put(b,4,4);put(b,0x12345678,4);return b;
}
static Bytes scalar_types() {
    Bytes b{'G','G','U','F'};put(b,3,4);put(b,0,8);put(b,8,8);
    str(b,"u8");put(b,0,4);put(b,255,1);
    str(b,"i8");put(b,1,4);put(b,0x80,1);
    str(b,"i16");put(b,3,4);put(b,0xffff,2);
    str(b,"i32");put(b,5,4);put(b,0x80000000,4);
    str(b,"i64");put(b,11,4);put(b,0x8000000000000000ull,8);
    str(b,"u64");put(b,10,4);put(b,0xffffffffffffffffull,8);
    str(b,"bool");put(b,7,4);put(b,1,1);
    str(b,"double");put(b,12,4);put(b,0x3ff8000000000000ull,8);
    return b;
}
static Bytes two_tensors(std::uint64_t offset, std::uint32_t type = 0, std::uint64_t dim = 16) {
    Bytes b{'G','G','U','F'}; put(b, 3, 4); put(b, 2, 8); put(b, 0, 8);
    for (int i = 0; i < 2; ++i) {
        str(b, i ? "b" : "a"); put(b, 1, 4); put(b, dim, 8); put(b, type, 4); put(b, i ? offset : 0, 8);
    }
    while (b.size() % 32) b.push_back(0);
    b.resize(b.size() + 256); return b;
}
static void write(const std::string& path, const Bytes& b) { std::ofstream f(path, std::ios::binary); f.write(reinterpret_cast<const char*>(b.data()), b.size()); if (!f) throw std::runtime_error("fixture write failed"); }
static bool fails(const std::string& path, const Bytes& b) { write(path, b); try { (void)engine::gguf::inspect(path); return false; } catch (const std::exception&) { return true; } }
int main() {
    const std::string path = "gguf_test_fixture.tmp";
    try {
        auto b = fixture(); write(path, b); auto m = engine::gguf::inspect(path);
        if (m.version != 3 || m.tensors.size() != 1 || m.metadata.size() != 3 || m.metadata[0].value != "llama" || m.tensors[0].dimensions != std::vector<std::uint64_t>{2,2} || m.data_offset + 16 != b.size()) throw std::runtime_error("fixture mismatch");
        b[m.data_offset] = 123; write(path, b);
        auto tensor = engine::gguf::read_tensor(path, "weight", 16);
        if (tensor.bytes.size() != 16 || tensor.bytes[0] != 123 || tensor.descriptor.byte_size != 16) throw std::runtime_error("tensor read mismatch");
        bool limited = false; try { (void)engine::gguf::read_tensor(path, "weight", 15); } catch (const std::exception&) { limited = true; }
        if (!limited) throw std::runtime_error("tensor read limit ignored");
        bool missing = false; try { (void)engine::gguf::read_tensor(path, "missing", 16); } catch (const std::exception&) { missing = true; }
        if (!missing) throw std::runtime_error("missing tensor accepted");
        { // One validated session supports repeated reads and recovers after errors.
            auto multi=two_tensors(64);write(path,multi);engine::gguf::TensorFile source(path);
            if(source.model().tensors.size()!=2)throw std::runtime_error("tensor session metadata mismatch");
            auto first=source.read("a",64),second=source.read("b",64);
            if(first.bytes.size()!=64 || second.bytes.size()!=64 || first.descriptor.name!="a" || second.descriptor.name!="b")throw std::runtime_error("tensor session read mismatch");
            bool rejected=false;try{source.read("a",63);}catch(const std::exception&){rejected=true;}if(!rejected)throw std::runtime_error("session ignored limit");
            rejected=false;try{source.read("missing",64);}catch(const std::exception&){rejected=true;}if(!rejected)throw std::runtime_error("session accepted missing tensor");
            if(source.read("a",64).bytes!=first.bytes)throw std::runtime_error("session failed after rejected read");
            multi.resize(multi.size()-1);write(path,multi);rejected=false;try{source.read("a",64);}catch(const std::exception&){rejected=true;}if(!rejected)throw std::runtime_error("session accepted changed file size");
        }
        { // Unknown tensor extent must fail before any reads are exposed.
            write(path,two_tensors(128,999,16));bool rejected=false;try{engine::gguf::TensorFile source(path);}catch(const std::exception&){rejected=true;}if(!rejected)throw std::runtime_error("session accepted unknown extent");
        }
        auto bad = b; bad[0] = 'X'; if (!fails(path, bad)) throw std::runtime_error("bad magic accepted");
        bad = b; bad[4] = 1; if (!fails(path, bad)) throw std::runtime_error("bad version accepted");
        bad = b; bad.resize(30); if (!fails(path, bad)) throw std::runtime_error("truncated metadata accepted");
        bad = b; bad.resize(m.data_offset + 15); if (!fails(path, bad)) throw std::runtime_error("truncated tensor accepted");
        bad = b; bad.resize(m.data_offset); if (!fails(path, bad)) throw std::runtime_error("missing tensor data accepted");
        if (!fails(path, two_tensors(32))) throw std::runtime_error("overlap accepted");
        if (fails(path, two_tensors(64))) throw std::runtime_error("valid tensors rejected");
        if (!fails(path, two_tensors(128, 11, 128))) throw std::runtime_error("invalid Q3_K row accepted");
        if (fails(path, two_tensors(128, 11, 256))) throw std::runtime_error("valid Q3_K tensors rejected");
        if (!fails(path,two_tensors(160,23,128)))throw std::runtime_error("invalid IQ4_XS row accepted");
        auto iq=two_tensors(160,23,256);iq.resize(iq.size()+64);
        if(fails(path,iq))throw std::runtime_error("valid IQ4_XS tensors rejected");
        auto im=engine::gguf::inspect(path);if(im.tensors.size()!=2 || im.tensors[0].byte_size!=136 || std::string(engine::gguf::tensor_type_name(23))!="IQ4_XS")throw std::runtime_error("IQ4_XS extent mismatch");
        auto overlap=two_tensors(128,23,256);overlap.resize(overlap.size()+64);if(!fails(path,overlap))throw std::runtime_error("overlapping IQ4_XS tensors accepted");
        bad = b; for (int i = 8; i < 16; ++i) bad[i] = 0xff; if (!fails(path, bad)) throw std::runtime_error("excessive count accepted");
        write(path,arrays());
        auto tokens=engine::gguf::read_string_array(path,"tokens",2,10);
        if (tokens != std::vector<std::string>{"hello","world"}) throw std::runtime_error("string array mismatch");
        auto scores=engine::gguf::read_float_array(path,"scores",2);
        if (scores != std::vector<float>{1,-2}) throw std::runtime_error("float array mismatch");
        auto types=engine::gguf::read_int32_array(path,"types",2);
        if (types != std::vector<std::int32_t>{-1,(-2147483647-1)}) throw std::runtime_error("int array mismatch");
        auto array_model=engine::gguf::inspect(path);
        if (std::get<float>(array_model.metadata[3].typed_value) != 1e-6f) throw std::runtime_error("typed float mismatch");
        if(std::get<std::string>(m.metadata[0].typed_value)!="llama" || std::get<std::uint64_t>(m.metadata[1].typed_value)!=32 || !std::holds_alternative<std::monostate>(m.metadata[2].typed_value))throw std::runtime_error("typed metadata mismatch");
        if (std::stod(array_model.metadata[3].value) < .0000009) throw std::runtime_error("float metadata precision lost");
        bool reject=false; try { (void)engine::gguf::read_string_array(path,"tokens",2,9); } catch (const std::exception&) { reject=true; }
        if (!reject) throw std::runtime_error("payload limit ignored");
        reject=false; try { (void)engine::gguf::read_float_array(path,"tokens",2); } catch (const std::exception&) { reject=true; }
        if (!reject) throw std::runtime_error("array type ignored");
        reject=false; try { (void)engine::gguf::read_float_array(path,"scores",1); } catch (const std::exception&) { reject=true; }
        if (!reject) throw std::runtime_error("array count ignored");
        write(path,varied_strings());auto varied=engine::gguf::inspect(path);
        if(varied.metadata.size()!=2 || std::get<std::uint64_t>(varied.metadata[1].typed_value)!=0x12345678)throw std::runtime_error("buffered string skip desynchronized metadata");
        auto lengths=engine::gguf::read_string_array(path,"tokens",5,9000);const std::vector<std::size_t> expected{0,1,256,257,8192};
        for(std::size_t i=0;i<expected.size();++i)if(lengths[i]!=std::string(expected[i],'x'))throw std::runtime_error("varied metadata strings mismatch");
        write(path,scalar_types());auto scalars=engine::gguf::inspect(path);
        if(std::get<std::uint64_t>(scalars.metadata[0].typed_value)!=255 || std::get<std::int64_t>(scalars.metadata[1].typed_value)!=-128 ||
           std::get<std::int64_t>(scalars.metadata[2].typed_value)!=-1 || std::get<std::int64_t>(scalars.metadata[3].typed_value)!=-2147483648ll ||
           std::get<std::int64_t>(scalars.metadata[4].typed_value)!=(-9223372036854775807ll-1) || std::get<std::uint64_t>(scalars.metadata[5].typed_value)!=0xffffffffffffffffull ||
           !std::get<bool>(scalars.metadata[6].typed_value) || std::get<double>(scalars.metadata[7].typed_value)!=1.5)throw std::runtime_error("typed scalar boundary mismatch");
        std::remove(path.c_str()); std::cout << "GGUF inspection tests passed\n"; return 0;
    } catch (const std::exception& e) { std::remove(path.c_str()); std::cerr << e.what() << '\n'; return 1; }
}
