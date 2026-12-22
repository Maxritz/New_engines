#include "engine/gguf.h"
#include <algorithm>
#include <cstring>
#include <fstream>
#include <limits>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <unordered_set>
#include <unordered_map>

namespace engine::gguf {
namespace {
constexpr std::uint64_t max_entries = 1000000;
constexpr std::uint64_t max_string = 16 * 1024 * 1024;
class Reader {
    std::ifstream file;
public:
    std::uint64_t size, pos = 0;
    explicit Reader(const std::string& path) : file(path, std::ios::binary | std::ios::ate) {
        if (!file) throw std::runtime_error("cannot open file: " + path);
        auto end = file.tellg();
        if (end < 0) throw std::runtime_error("cannot determine file size");
        size = static_cast<std::uint64_t>(end);
        file.seekg(0);
    }
    void read(void* dst, std::uint64_t n) {
        if (n > size - pos) throw std::runtime_error("truncated GGUF file");
        if (n && !file.read(static_cast<char*>(dst), static_cast<std::streamsize>(n))) throw std::runtime_error("file read failed");
        pos += n;
    }
    void skip(std::uint64_t n) {
        if (n > size - pos) throw std::runtime_error("truncated GGUF file");
        if (!n) return;
        // Token arrays contain many short strings. Consume them through the
        // existing stream buffer instead of seeking for every token; retain
        // seek for large skips to avoid reading discarded payloads.
        if (n <= 256) {
            file.ignore(static_cast<std::streamsize>(n));
            if (!file || file.gcount()!=static_cast<std::streamsize>(n))throw std::runtime_error("file skip failed");
            pos += n;
            return;
        }
        pos += n;
        file.seekg(static_cast<std::streamoff>(pos));
        if (!file) throw std::runtime_error("file seek failed");
    }
    std::uint64_t integer(unsigned n) {
        unsigned char bytes[8]{}; read(bytes, n);
        std::uint64_t v = 0;
        for (unsigned i = 0; i < n; ++i) v |= std::uint64_t(bytes[i]) << (8 * i);
        return v;
    }
    void seek(std::uint64_t n) {
        if (n > size) throw std::runtime_error("seek outside file");
        pos = n; file.seekg(static_cast<std::streamoff>(n));
        if (!file) throw std::runtime_error("file seek failed");
    }
    std::string string() {
        auto n = integer(8);
        if (n > max_string) throw std::runtime_error("GGUF string exceeds limit");
        std::string s(static_cast<std::size_t>(n), '\0'); read(s.data(), n); return s;
    }
};
struct Layout { std::uint64_t block, bytes; };
Layout layout(std::uint32_t t) {
    switch (t) {
    case 0: return {1,4}; case 1: return {1,2};
    case 2: return {32,18}; case 3: return {32,20};
    case 6: return {32,22}; case 7: return {32,24};
    case 8: return {32,34}; case 9: return {32,36};
    case 10: return {256,84}; case 11: return {256,110};
    case 12: return {256,144}; case 13: return {256,176};
    case 14: return {256,210}; case 15: return {256,292};
    case 20: return {32,18}; case 23: return {256,136};
    case 24: return {1,1}; case 25: return {1,2};
    case 26: return {1,4}; case 27: case 28: return {1,8};
    case 30: return {1,2}; case 143: return {128,28}; default: return {0,0};
    }
}
unsigned width(std::uint32_t type) {
    switch (type) { case 0: case 1: case 7: return 1; case 2: case 3: return 2;
      case 4: case 5: case 6: return 4; case 10: case 11: case 12: return 8; default: return 0; }
}
std::string value(Reader& r, std::uint32_t type, Metadata& metadata) {
    if (type == 8) {auto v=r.string();metadata.typed_value=v;return v;}
    if (type == 9) {
        auto elem = static_cast<std::uint32_t>(r.integer(4));
        auto count = r.integer(8);
        metadata.array_type = elem; metadata.array_count = count; metadata.array_offset = r.pos;
        if (count > max_entries * 100) throw std::runtime_error("metadata array exceeds limit");
        auto w = width(elem);
        if (w && elem != 7) {
            if (count > (r.size - r.pos) / w) throw std::runtime_error("truncated metadata array");
            r.skip(count * w);
        } else if (elem == 8 || elem == 7) {
            for (std::uint64_t i = 0; i < count; ++i) { if (elem == 8) { auto n = r.integer(8); if (n > max_string) throw std::runtime_error("GGUF string exceeds limit"); r.skip(n); } else { auto b = r.integer(1); if (b > 1) throw std::runtime_error("invalid bool"); } }
        } else throw std::runtime_error("unsupported array element type");
        return "array(type=" + std::to_string(elem) + ", count=" + std::to_string(count) + ")";
    }
    auto w = width(type);
    if (!w) throw std::runtime_error("unsupported metadata type");
    auto n = r.integer(w);
    if (type == 7) { if (n > 1) throw std::runtime_error("invalid bool"); metadata.typed_value=bool(n); return n ? "true" : "false"; }
    if (type == 6) { std::uint32_t bits = static_cast<std::uint32_t>(n); float v; std::memcpy(&v, &bits, 4); metadata.typed_value=v; std::ostringstream s; s << std::setprecision(std::numeric_limits<float>::max_digits10) << v; return s.str(); }
    if (type == 12) { double v; std::memcpy(&v, &n, 8); metadata.typed_value=v; std::ostringstream s; s << std::setprecision(std::numeric_limits<double>::max_digits10) << v; return s.str(); }
    if (type == 1 || type == 3 || type == 5 || type == 11) {
        // Sign-extend without implementation-defined unsigned-to-signed conversion.
        const unsigned bits = w * 8;
        if (n & (std::uint64_t(1) << (bits - 1))) {
            std::uint64_t magnitude = bits == 64 ? (~n + 1) : ((~n + 1) & ((std::uint64_t(1) << bits) - 1));
            metadata.typed_value=magnitude==(std::uint64_t(1)<<63) ? std::numeric_limits<std::int64_t>::min() : -static_cast<std::int64_t>(magnitude);
            return "-" + std::to_string(magnitude);
        }
    }
    if(type==1 || type==3 || type==5 || type==11)metadata.typed_value=static_cast<std::int64_t>(n);
    else metadata.typed_value=n;
    return std::to_string(n);
}
}
Model inspect(const std::string& path) {
    Reader r(path); char magic[4]; r.read(magic, 4);
    if (std::memcmp(magic, "GGUF", 4)) throw std::runtime_error("invalid GGUF magic");
    Model model{}; model.version = static_cast<std::uint32_t>(r.integer(4)); model.file_size = r.size;
    if (model.version != 2 && model.version != 3) throw std::runtime_error("only GGUF v2/v3 supported");
    auto nt = r.integer(8), nm = r.integer(8);
    if (nt > max_entries || nm > max_entries) throw std::runtime_error("GGUF entry count exceeds limit");
    std::uint64_t alignment = 32;
    std::unordered_set<std::string> keys, names;
    for (std::uint64_t i = 0; i < nm; ++i) {
        Metadata m; m.key = r.string(); m.type = static_cast<std::uint32_t>(r.integer(4));
        if (!keys.insert(m.key).second) throw std::runtime_error("duplicate metadata key");
        m.value = value(r, m.type, m);
        if (m.key == "general.alignment") {
            if (m.type != 4) throw std::runtime_error("general.alignment must be uint32");
            alignment = std::get<std::uint64_t>(m.typed_value);
            if (!alignment || (alignment & (alignment - 1))) throw std::runtime_error("invalid alignment");
        }
        model.metadata.push_back(std::move(m));
    }
    for (std::uint64_t i = 0; i < nt; ++i) {
        Tensor t; t.name = r.string();
        if (!names.insert(t.name).second) throw std::runtime_error("duplicate tensor name");
        auto dims = r.integer(4);
        if (dims < 1 || dims > 4) throw std::runtime_error("invalid tensor dimension count");
        std::uint64_t elements = 1;
        for (std::uint64_t d = 0; d < dims; ++d) {
            auto n = r.integer(8);
            if (!n || n > std::numeric_limits<std::uint64_t>::max() / elements) throw std::runtime_error("invalid tensor shape");
            elements *= n; t.dimensions.push_back(n);
        }
        t.type = static_cast<std::uint32_t>(r.integer(4)); t.offset = r.integer(8);
        const auto spec = layout(t.type);
        t.byte_size = 0;
        if (spec.block) {
            if (t.dimensions[0] % spec.block) throw std::runtime_error("tensor row is not block-aligned");
            const auto blocks = elements / spec.block;
            if (blocks > std::numeric_limits<std::uint64_t>::max() / spec.bytes) throw std::runtime_error("tensor size overflow");
            t.byte_size = blocks * spec.bytes;
        }
        if (t.offset % alignment) throw std::runtime_error("unaligned tensor offset");
        model.tensors.push_back(std::move(t));
    }
    const auto padding = (alignment - r.pos % alignment) % alignment;
    if (padding > r.size - r.pos && !model.tensors.empty()) throw std::runtime_error("missing data alignment padding");
    model.data_offset = padding <= r.size - r.pos ? r.pos + padding : r.pos;
    std::vector<const Tensor*> sorted;
    for (const auto& t : model.tensors) {
        const auto available = r.size - model.data_offset;
        if (t.offset >= available || (t.byte_size && t.byte_size > available - t.offset))
            throw std::runtime_error("tensor extends outside file");
        sorted.push_back(&t);
    }
    std::sort(sorted.begin(), sorted.end(), [](const Tensor* a, const Tensor* b) { return a->offset < b->offset; });
    for (std::size_t i = 1; i < sorted.size(); ++i) {
        if (sorted[i-1]->offset == sorted[i]->offset ||
            (sorted[i-1]->byte_size && sorted[i-1]->byte_size > sorted[i]->offset - sorted[i-1]->offset))
            throw std::runtime_error("overlapping tensor data");
    }
    return model;
}
struct TensorFile::Impl {
    Model model;
    std::ifstream file;
    std::unordered_map<std::string,std::size_t> index;
    explicit Impl(const std::string& path):model(inspect(path)),file(path,std::ios::binary | std::ios::ate) {
        for(std::size_t i=0;i<model.tensors.size();++i){
            const auto& tensor=model.tensors[i];
            if(!tensor.byte_size)throw std::runtime_error("cannot safely load file with unknown tensor extents");
            index.emplace(tensor.name,i);
        }
        if(!file || file.tellg()<0 || static_cast<std::uint64_t>(file.tellg())!=model.file_size)
            throw std::runtime_error("model file changed or could not be reopened");
    }
};
TensorFile::TensorFile(const std::string& path):impl_(std::make_unique<Impl>(path)) {}
TensorFile::~TensorFile()=default;
const Model& TensorFile::model() const {return impl_->model;}
TensorData TensorFile::read(const std::string& name,std::uint64_t max_bytes) {
    const auto found=impl_->index.find(name);
    if(found==impl_->index.end())throw std::runtime_error("tensor not found: "+name);
    const auto& t=impl_->model.tensors[found->second];
    if(t.byte_size>max_bytes || t.byte_size>std::numeric_limits<std::size_t>::max() ||
       t.byte_size>static_cast<std::uint64_t>(std::numeric_limits<std::streamsize>::max()))
        throw std::runtime_error("tensor exceeds read limit");
    auto& file=impl_->file;file.clear();file.seekg(0,std::ios::end);
    if(!file || file.tellg()<0 || static_cast<std::uint64_t>(file.tellg())!=impl_->model.file_size)
        throw std::runtime_error("model file changed or could not be reopened");
    const auto offset=impl_->model.data_offset+t.offset;
    if(offset>static_cast<std::uint64_t>(std::numeric_limits<std::streamoff>::max()))
        throw std::runtime_error("tensor offset exceeds stream limits");
    file.seekg(static_cast<std::streamoff>(offset));
    TensorData result{t,std::vector<std::uint8_t>(static_cast<std::size_t>(t.byte_size))};
    if(!file.read(reinterpret_cast<char*>(result.bytes.data()),static_cast<std::streamsize>(result.bytes.size())))
        throw std::runtime_error("failed to read tensor");
    return result;
}
TensorData read_tensor(const std::string& path,const std::string& name,std::uint64_t max_bytes) {
    TensorFile source(path);return source.read(name,max_bytes);
}

namespace {
struct ArrayLocation { std::uint64_t offset, count, file_size; };
ArrayLocation find_array(const std::string& path, const std::string& key, std::uint32_t type, std::uint64_t max_elements) {
    const auto model = inspect(path);
    const auto it = std::find_if(model.metadata.begin(), model.metadata.end(), [&](const Metadata& m) { return m.key == key; });
    if (it == model.metadata.end() || it->type != 9 || it->array_type != type)
        throw std::runtime_error("missing metadata array or wrong element type: " + key);
    if (it->array_count > max_elements || it->array_count > std::numeric_limits<std::size_t>::max())
        throw std::runtime_error("metadata array exceeds element limit");
    return {it->array_offset, it->array_count, model.file_size};
}
}
std::vector<std::string> read_string_array(const std::string& path, const std::string& key,
                                           std::uint64_t max_elements, std::uint64_t max_payload_bytes) {
    const auto loc = find_array(path,key,8,max_elements);
    Reader r(path); if (r.size != loc.file_size) throw std::runtime_error("file changed"); r.seek(loc.offset);
    std::vector<std::string> result; result.reserve(static_cast<std::size_t>(loc.count));
    std::uint64_t total = 0;
    for (std::uint64_t i=0;i<loc.count;++i) {
        auto n=r.integer(8);
        if (n > max_string || n > max_payload_bytes-total) throw std::runtime_error("metadata string payload exceeds limit");
        std::string s(static_cast<std::size_t>(n),'\0'); r.read(s.data(),n);
        total += n; result.push_back(std::move(s));
    }
    return result;
}
std::vector<float> read_float_array(const std::string& path, const std::string& key, std::uint64_t max_elements) {
    const auto loc = find_array(path,key,6,max_elements);
    Reader r(path); if (r.size != loc.file_size) throw std::runtime_error("file changed"); r.seek(loc.offset);
    std::vector<float> result; result.reserve(static_cast<std::size_t>(loc.count));
    for (std::uint64_t i=0;i<loc.count;++i) {
        std::uint32_t bits=static_cast<std::uint32_t>(r.integer(4)); float v; std::memcpy(&v,&bits,4); result.push_back(v);
    }
    return result;
}
std::vector<std::int32_t> read_int32_array(const std::string& path, const std::string& key, std::uint64_t max_elements) {
    const auto loc = find_array(path,key,5,max_elements);
    Reader r(path); if (r.size != loc.file_size) throw std::runtime_error("file changed"); r.seek(loc.offset);
    std::vector<std::int32_t> result; result.reserve(static_cast<std::size_t>(loc.count));
    for (std::uint64_t i=0;i<loc.count;++i) {
        const auto n=static_cast<std::uint32_t>(r.integer(4));
        // Decode signed two's-complement without implementation-defined casts.
        const auto v = n <= 0x7fffffffu ? std::int64_t(n) : std::int64_t(n) - 0x100000000LL;
        result.push_back(static_cast<std::int32_t>(v));
    }
    return result;
}
const char* tensor_type_name(std::uint32_t t) {
    switch (t) { case 0:return "F32"; case 1:return "F16"; case 2:return "Q4_0"; case 3:return "Q4_1";
    case 6:return "Q5_0"; case 7:return "Q5_1"; case 8:return "Q8_0"; case 9:return "Q8_1";
    case 10:return "Q2_K"; case 11:return "Q3_K"; case 12:return "Q4_K"; case 13:return "Q5_K"; case 14:return "Q6_K"; case 15:return "Q8_K"; case 20:return "IQ4_NL"; case 23:return "IQ4_XS"; case 143:return "PTQ1_0";
    default:return "unknown"; }
}
}
