#include "voxcpm/weight-store.h"

#include "voxcpm/backend.h"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace voxcpm {

namespace {

// BaseLM carries the empty weight prefix: blk.{i}.* and output_norm.weight.
// Every other module has its own prefix (residual_lm.*, locenc.*, locdit.*,
// fsq.*, audio_vae.*, token_embd.weight), so it never matches here.
bool is_base_lm_offload_tensor(const char* name) {
    return strcmp(name, "output_norm.weight") == 0 || strncmp(name, "blk.", 4) == 0;
}

// Mirrors ggml_hexagon_supported_mul_mat's constraints for quantized src0 so a
// mis-shaped model fails loudly at load time instead of silently falling back
// (or aborting inside the scheduler) at compute time.
bool check_offload_tensor_layout(const ggml_tensor* t, std::string& why_not) {
    if (t->type == GGML_TYPE_Q8_0 || t->type == GGML_TYPE_Q4_0 || t->type == GGML_TYPE_MXFP4) {
        if (t->ne[0] % 32 != 0) {
            why_not = "ne[0] not a multiple of 32";
            return false;
        }
        if (t->ne[1] > 16 * 1024) {
            why_not = "ne[1] exceeds the 16384-row limit";
            return false;
        }
    } else if (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16) {
        why_not = "unsupported weight type";
        return false;
    }
    return true;
}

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

#ifdef _WIN32
    if (_fseeki64(file, static_cast<__int64>(offset), SEEK_SET) != 0) {
#else
    if (fseeko(file, static_cast<off_t>(offset), SEEK_SET) != 0) {
#endif
        return false;
    }

    if (ggml_backend_buffer_is_host(buffer)) {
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
    if (offload_buffer_) {
        ggml_backend_buffer_free(offload_buffer_);
        offload_buffer_ = nullptr;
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
    return load_from_file(gguf_path, backend, nullptr);
}

bool VoxCPMWeightStore::load_from_file(const std::string& gguf_path, VoxCPMBackend& backend,
                                       VoxCPMBackend* offload_backend) {
    if (owns_storage()) {
        return path_ == gguf_path;
    }

    ggml_context* ggml_ctx_ptr = nullptr;
    gguf_init_params params = {
        .no_alloc = true,
        .ctx = &ggml_ctx_ptr,
    };

    gguf_context* gguf_ctx = gguf_init_from_file(gguf_path.c_str(), params);
    if (!gguf_ctx || !ggml_ctx_ptr) {
        if (gguf_ctx) {
            gguf_free(gguf_ctx);
        }
        if (ggml_ctx_ptr) {
            ggml_free(ggml_ctx_ptr);
        }
        return false;
    }

    const auto cleanup_early = [&](ggml_backend_buffer_t offload_buffer) {
        if (offload_buffer) {
            ggml_backend_buffer_free(offload_buffer);
        }
        gguf_free(gguf_ctx);
        ggml_free(ggml_ctx_ptr);
    };

    // Phase 1: bind BaseLM tensors into the offload backend's extra (repack)
    // buffer type. ggml_backend_alloc_ctx_tensors later skips everything that
    // already carries a buffer, so the remaining tensors stay on `backend`.
    // VOXCPM_DISABLE_BASELM_OFFLOAD=1 keeps every weight on the primary backend
    // (control experiment: scheduler plumbing without any HTP-resident weights).
    ggml_backend_buffer_t offload_buffer = nullptr;
    const char* disable_offload = std::getenv("VOXCPM_DISABLE_BASELM_OFFLOAD");
    if (offload_backend != nullptr && !(disable_offload && disable_offload[0] != '\0')) {
        ggml_backend_buffer_type_t offload_buft = offload_backend->extra_buffer_type();
        if (!offload_buft) {
            std::fprintf(stderr,
                         "[weight-store] offload backend '%s' exposes no extra buffer type "
                         "(device repack buffers unavailable)\n",
                         offload_backend->backend_name());
            cleanup_early(nullptr);
            return false;
        }

        const size_t alignment = ggml_backend_buft_get_alignment(offload_buft);
        const size_t max_size = ggml_backend_buft_get_max_size(offload_buft);

        const int n_tensors = gguf_get_n_tensors(gguf_ctx);
        size_t offload_bytes = 0;
        int n_offload = 0;
        for (int i = 0; i < n_tensors; ++i) {
            const char* name = gguf_get_tensor_name(gguf_ctx, i);
            if (!is_base_lm_offload_tensor(name)) {
                continue;
            }
            ggml_tensor* tensor = ggml_get_tensor(ggml_ctx_ptr, name);
            std::string why_not;
            if (!tensor || !check_offload_tensor_layout(tensor, why_not)) {
                std::fprintf(stderr,
                             "[weight-store] offload tensor '%s' rejected: %s\n",
                             name,
                             tensor ? why_not.c_str() : "not found in context");
                cleanup_early(nullptr);
                return false;
            }
            offload_bytes += GGML_PAD(ggml_backend_buft_get_alloc_size(offload_buft, tensor), alignment);
            ++n_offload;
        }

        if (n_offload > 0) {
            if (max_size > 0 && offload_bytes > max_size) {
                std::fprintf(stderr,
                             "[weight-store] offload weights need %zu bytes but the device buffer "
                             "type is capped at %zu\n",
                             offload_bytes,
                             max_size);
                cleanup_early(nullptr);
                return false;
            }

            offload_buffer = ggml_backend_buft_alloc_buffer(offload_buft, offload_bytes);
            if (!offload_buffer) {
                std::fprintf(stderr,
                             "[weight-store] failed to allocate %zu-byte offload buffer '%s'\n",
                             offload_bytes,
                             ggml_backend_buft_name(offload_buft));
                cleanup_early(nullptr);
                return false;
            }

            uint8_t* cursor = static_cast<uint8_t*>(ggml_backend_buffer_get_base(offload_buffer));
            for (int i = 0; i < n_tensors; ++i) {
                const char* name = gguf_get_tensor_name(gguf_ctx, i);
                if (!is_base_lm_offload_tensor(name)) {
                    continue;
                }
                ggml_tensor* tensor = ggml_get_tensor(ggml_ctx_ptr, name);
                if (ggml_backend_tensor_alloc(offload_buffer, tensor, cursor) != GGML_STATUS_SUCCESS) {
                    cleanup_early(offload_buffer);
                    return false;
                }
                cursor += GGML_PAD(ggml_backend_buft_get_alloc_size(offload_buft, tensor), alignment);
            }
            ggml_backend_buffer_set_usage(offload_buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        }

        std::fprintf(stderr,
                     "[weight-store] offloaded %d BaseLM tensors (%.1f MiB) to %s\n",
                     n_offload,
                     static_cast<double>(offload_bytes) / (1024.0 * 1024.0),
                     offload_buffer ? ggml_backend_buffer_name(offload_buffer) : "(none)");
    }

    // Phase 2: everything else on the primary backend.
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ggml_ctx_ptr, backend.raw_backend());
    if (!buffer) {
        cleanup_early(offload_buffer);
        return false;
    }
    ggml_backend_buffer_set_usage(buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    FILE* file = fopen(gguf_path.c_str(), "rb");
    if (!file) {
        ggml_backend_buffer_free(buffer);
        cleanup_early(offload_buffer);
        return false;
    }

    bool ok = true;
    const int n_tensors = gguf_get_n_tensors(gguf_ctx);
    for (int i = 0; i < n_tensors && ok; ++i) {
        const char* name = gguf_get_tensor_name(gguf_ctx, i);
        ggml_tensor* tensor = ggml_get_tensor(ggml_ctx_ptr, name);
        if (!tensor || !tensor->buffer) {
            ok = false;
            break;
        }
        // Route by the tensor's own buffer: repack buffers are not host-visible,
        // so this goes through tensor_set and triggers the Q8_0 repack on DSP.
        ok = load_tensor_data(file, gguf_ctx, i, tensor, tensor->buffer);
    }

    fclose(file);

    if (!ok) {
        ggml_backend_buffer_free(buffer);
        cleanup_early(offload_buffer);
        return false;
    }

    gguf_ctx_ = gguf_ctx;
    ggml_ctx_ = ggml_ctx_ptr;
    buffer_ = buffer;
    offload_buffer_ = offload_buffer;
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
    size_t total = buffer_ ? ggml_backend_buffer_get_size(buffer_) : 0;
    if (offload_buffer_) {
        total += ggml_backend_buffer_get_size(offload_buffer_);
    }
    return total;
}

int VoxCPMWeightStore::tensor_count() const {
    return gguf_ctx_ ? gguf_get_n_tensors(gguf_ctx_) : 0;
}

}  // namespace voxcpm
