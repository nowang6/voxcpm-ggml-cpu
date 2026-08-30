#include "voxcpm/weight-store.h"

#include "voxcpm/backend.h"

#include <cstdio>
#include <vector>

namespace voxcpm {

namespace {

// 文件中的原始类型与张量类型不一致时做上转换(当前仅 F16 → F32)。
bool load_tensor_data(FILE* file,
                      gguf_context* gguf_ctx,
                      int tensor_idx,
                      ggml_tensor* tensor,
                      ggml_backend_buffer_t buffer) {
    if (!file || !gguf_ctx || !tensor || !buffer) {
        return false;
    }

    const size_t offset = gguf_get_data_offset(gguf_ctx) + gguf_get_tensor_offset(gguf_ctx, tensor_idx);
    const size_t nbytes = ggml_nbytes(tensor);
    const size_t src_nbytes = gguf_get_tensor_size(gguf_ctx, tensor_idx);

#ifdef _WIN32
    if (_fseeki64(file, static_cast<__int64>(offset), SEEK_SET) != 0) {
#else
    if (fseeko(file, static_cast<off_t>(offset), SEEK_SET) != 0) {
#endif
        return false;
    }

    const bool host_buffer = ggml_backend_buffer_is_host(buffer);

    if (src_nbytes != nbytes) {
        if (tensor->type != GGML_TYPE_F32) {
            return false;
        }
        std::vector<uint8_t> raw(src_nbytes);
        if (fread(raw.data(), 1, src_nbytes, file) != src_nbytes) {
            return false;
        }
        const int64_t n_elems = ggml_nelements(tensor);
        const ggml_fp16_t* src = reinterpret_cast<const ggml_fp16_t*>(raw.data());
        if (host_buffer) {
            float* dst = static_cast<float*>(tensor->data);
            for (int64_t i = 0; i < n_elems; ++i) {
                dst[i] = ggml_fp16_to_fp32(src[i]);
            }
        } else {
            std::vector<float> conv(static_cast<size_t>(n_elems));
            for (int64_t i = 0; i < n_elems; ++i) {
                conv[static_cast<size_t>(i)] = ggml_fp16_to_fp32(src[i]);
            }
            ggml_backend_tensor_set(tensor, conv.data(), 0, nbytes);
        }
        return true;
    }

    if (host_buffer) {
        return fread(tensor->data, 1, nbytes, file) == nbytes;
    }

    std::vector<uint8_t> temp(nbytes);
    if (fread(temp.data(), 1, nbytes, file) != nbytes) {
        return false;
    }

    ggml_backend_tensor_set(tensor, temp.data(), 0, nbytes);
    return true;
}

}  // namespace

VoxCPMWeightStore::~VoxCPMWeightStore() {
    if (buffer_) {
        ggml_backend_buffer_free(buffer_);
        buffer_ = nullptr;
    }
    if (gguf_ctx_) {
        gguf_free(gguf_ctx_);
        gguf_ctx_ = nullptr;
    }
    if (ggml_ctx_) {
        ggml_free(ggml_ctx_);
        ggml_ctx_ = nullptr;
    }
}

bool VoxCPMWeightStore::load_from_file(const std::string& gguf_path, VoxCPMBackend& backend) {
    if (owns_storage()) {
        return path_ == gguf_path;
    }

    // 元数据 + 原始张量定义(no_alloc,不分配数据)。
    ggml_context* meta_ctx = nullptr;
    gguf_init_params params = {
        .no_alloc = true,
        .ctx = &meta_ctx,
    };

    gguf_context* gguf_ctx = gguf_init_from_file(gguf_path.c_str(), params);
    if (!gguf_ctx || !meta_ctx) {
        if (gguf_ctx) {
            gguf_free(gguf_ctx);
        }
        if (meta_ctx) {
            ggml_free(meta_ctx);
        }
        return false;
    }

    // 计算侧的二元算子(add/mul/div 等)没有 F32(src0) + F16(src1) → F32 路径,
    // 因此这里重建张量:GGUF 中的 F16 统一上转换为 F32,其余类型(q8_0/f32)原样保留。
    const int n_tensors = gguf_get_n_tensors(gguf_ctx);
    ggml_init_params vox_params = {
        .mem_size = ggml_tensor_overhead() * (static_cast<size_t>(n_tensors) + 8),
        .mem_buffer = nullptr,
        .no_alloc = true,
    };
    ggml_context* vox_ctx = ggml_init(vox_params);
    if (!vox_ctx) {
        gguf_free(gguf_ctx);
        ggml_free(meta_ctx);
        return false;
    }

    for (int i = 0; i < n_tensors; ++i) {
        const char* name = gguf_get_tensor_name(gguf_ctx, i);
        ggml_tensor* meta = ggml_get_tensor(meta_ctx, name);
        if (!meta) {
            gguf_free(gguf_ctx);
            ggml_free(meta_ctx);
            ggml_free(vox_ctx);
            return false;
        }
        const ggml_type type = meta->type == GGML_TYPE_F16 ? GGML_TYPE_F32 : meta->type;
        ggml_tensor* tensor = ggml_new_tensor(vox_ctx, type, ggml_n_dims(meta), meta->ne);
        ggml_set_name(tensor, name);
    }

    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(vox_ctx, backend.raw_backend());
    if (!buffer) {
        gguf_free(gguf_ctx);
        ggml_free(meta_ctx);
        ggml_free(vox_ctx);
        return false;
    }
    ggml_backend_buffer_set_usage(buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    FILE* file = fopen(gguf_path.c_str(), "rb");
    if (!file) {
        ggml_backend_buffer_free(buffer);
        gguf_free(gguf_ctx);
        ggml_free(meta_ctx);
        ggml_free(vox_ctx);
        return false;
    }

    bool ok = true;
    for (int i = 0; i < n_tensors && ok; ++i) {
        const char* name = gguf_get_tensor_name(gguf_ctx, i);
        ggml_tensor* tensor = ggml_get_tensor(vox_ctx, name);
        if (!tensor) {
            ok = false;
            break;
        }
        ok = load_tensor_data(file, gguf_ctx, i, tensor, buffer);
    }

    fclose(file);
    ggml_free(meta_ctx);

    if (!ok) {
        ggml_backend_buffer_free(buffer);
        gguf_free(gguf_ctx);
        ggml_free(vox_ctx);
        return false;
    }

    gguf_ctx_ = gguf_ctx;
    ggml_ctx_ = vox_ctx;
    buffer_ = buffer;
    path_ = gguf_path;
    return true;
}

ggml_tensor* VoxCPMWeightStore::get_tensor(const char* name) const {
    if (!ggml_ctx_ || !name) {
        return nullptr;
    }
    return ggml_get_tensor(ggml_ctx_, name);
}

bool VoxCPMWeightStore::has_tensor(const char* name) const {
    return get_tensor(name) != nullptr;
}

bool VoxCPMWeightStore::get_u32(const char* key, uint32_t& value) const {
    if (!gguf_ctx_ || !key) {
        return false;
    }
    const int idx = gguf_find_key(gguf_ctx_, key);
    if (idx < 0) {
        return false;
    }
    value = gguf_get_val_u32(gguf_ctx_, idx);
    return true;
}

bool VoxCPMWeightStore::get_f32(const char* key, float& value) const {
    if (!gguf_ctx_ || !key) {
        return false;
    }
    const int idx = gguf_find_key(gguf_ctx_, key);
    if (idx < 0) {
        return false;
    }
    value = gguf_get_val_f32(gguf_ctx_, idx);
    return true;
}

bool VoxCPMWeightStore::get_bool(const char* key, bool& value) const {
    if (!gguf_ctx_ || !key) {
        return false;
    }
    const int idx = gguf_find_key(gguf_ctx_, key);
    if (idx < 0) {
        return false;
    }
    const gguf_type type = gguf_get_kv_type(gguf_ctx_, idx);
    if (type == GGUF_TYPE_BOOL) {
        value = gguf_get_val_bool(gguf_ctx_, idx);
        return true;
    }
    if (type == GGUF_TYPE_UINT32) {
        value = gguf_get_val_u32(gguf_ctx_, idx) != 0;
        return true;
    }
    return false;
}

bool VoxCPMWeightStore::get_string(const char* key, std::string& value) const {
    if (!gguf_ctx_ || !key) {
        return false;
    }
    const int idx = gguf_find_key(gguf_ctx_, key);
    if (idx < 0 || gguf_get_kv_type(gguf_ctx_, idx) != GGUF_TYPE_STRING) {
        return false;
    }
    const char* data = gguf_get_val_str(gguf_ctx_, idx);
    if (!data) {
        return false;
    }
    value = data;
    return true;
}

bool VoxCPMWeightStore::get_i32_array(const char* key, std::vector<int>& values) const {
    if (!gguf_ctx_ || !key) {
        return false;
    }
    const int idx = gguf_find_key(gguf_ctx_, key);
    if (idx < 0) {
        return false;
    }
    const int32_t* data = static_cast<const int32_t*>(gguf_get_arr_data(gguf_ctx_, idx));
    const size_t n = gguf_get_arr_n(gguf_ctx_, idx);
    if (!data && n != 0) {
        return false;
    }
    values.assign(data, data + n);
    return true;
}

bool VoxCPMWeightStore::get_f32_array(const char* key, std::vector<float>& values) const {
    if (!gguf_ctx_ || !key) {
        return false;
    }
    const int idx = gguf_find_key(gguf_ctx_, key);
    if (idx < 0) {
        return false;
    }
    const float* data = static_cast<const float*>(gguf_get_arr_data(gguf_ctx_, idx));
    const size_t n = gguf_get_arr_n(gguf_ctx_, idx);
    if (!data && n != 0) {
        return false;
    }
    values.assign(data, data + n);
    return true;
}

bool VoxCPMWeightStore::get_string_array(const char* key, std::vector<std::string>& values) const {
    if (!gguf_ctx_ || !key) {
        return false;
    }
    const int idx = gguf_find_key(gguf_ctx_, key);
    if (idx < 0 || gguf_get_arr_type(gguf_ctx_, idx) != GGUF_TYPE_STRING) {
        return false;
    }

    const size_t n = gguf_get_arr_n(gguf_ctx_, idx);
    values.clear();
    values.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        const char* value = gguf_get_arr_str(gguf_ctx_, idx, i);
        values.emplace_back(value ? value : "");
    }
    return true;
}

size_t VoxCPMWeightStore::buffer_size() const {
    return buffer_ ? ggml_backend_buffer_get_size(buffer_) : 0;
}

int VoxCPMWeightStore::tensor_count() const {
    return gguf_ctx_ ? gguf_get_n_tensors(gguf_ctx_) : 0;
}

}  // namespace voxcpm
