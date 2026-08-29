/**
 * @file tts_offline.cpp
 * @brief 非流式 VoxCPM 语音合成（TTS）命令行工具（仅 CPU 后端）
 *
 * 整体流程：
 *   1. parse_args()       解析命令行参数（待合成文本 / 输出路径 / 模型 / 可选参考音频）
 *   2. 加载 GGUF 权重      一次加载，同时供 VoxCPM 主模型、AudioVAE、tokenizer 使用
 *   3. prepare_inputs()   文本转 token；若有参考音频，先用 AudioVAE 编码成 latent 特征，
 *                         拼成 [文本 token..., <audio_start>, 参考音频各帧...] 的输入序列
 *   4. runtime.prefill()  一次性处理整条输入序列，建立 KV cache
 *   5. 自回归解码循环      每个 step 生成一个 patch（patch_size 帧 latent 特征），
 *                         内部用 flow matching（kInferenceTimesteps 步去噪 + CFG 引导），
 *                         直到模型输出停止符或达到 max_len 上限
 *   6. decode_audio()     用 AudioVAE 解码器把 latent 特征还原成 PCM 波形
 *   7. write_wav_pcm16()  写出 16bit 单声道 WAV，并打印耗时 / RTF 统计
 *
 * 两种工作模式：
 *   - 无参考音频（零样本模式）：直接用基础音色合成 --text 中的内容，文本开头的
 *     括号控制指令（如 "(happy)..."）对基础模型生效。
 *   - 有参考音频（音色克隆 / Hi-Fi 模式）：用 --prompt-audio + --prompt-text 提供一段
 *     "参考音频 + 它对应的文字"，模型模仿该音色合成新文本；此时括号控制指令无效，
 *     会被 strip_hifi_control_prefix() 剥掉。
 */

#include "voxcpm/audio-vae.h"
#include "voxcpm/audio_io.h"
#include "voxcpm/backend.h"
#include "voxcpm/context.h"
#include "voxcpm/tokenizer.h"
#include "voxcpm/voxcpm.h"
#include "voxcpm/weight-store.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace voxcpm {
namespace {

// 命令行参数集合
struct Options {
  std::string text;                // 待合成的文本（--text）
  std::string output_path;         // 输出 WAV 文件路径（--output）
  std::string prompt_audio_path;   // 参考音频路径（可选，--prompt-audio，用于音色克隆）
  std::string prompt_text;         // 参考音频对应的文字（必须与音频成对提供，--prompt-text）
  std::string model_path;          // GGUF 模型文件路径（--model-path）
  int threads = 4;                 // CPU 线程数（--threads）
  BackendType backend = BackendType::CPU;  // 推理后端（--backend；hexagon = Base_LM 上 NPU）
  unsigned seed = 0;               // 噪声采样种子（--seed；0 表示随机）
};

// 从 WAV 文件读出的原始数据（多声道采样点交织存放）
struct WavData {
  int sample_rate = 0;         // 采样率（Hz）
  int channels = 0;            // 声道数
  std::vector<float> samples;  // 采样值，已归一化到 [-1, 1]
};

// 送入 VoxCPM 主模型 prefill 前组装好的全部输入。
// 输入序列的布局为：[ 文本 token 们..., <audio_start>起始符, (参考音频各帧...) ]
// 每个序列位置都同时带三样东西：token、文本掩码、音频特征。
struct PreparedInputs {
  std::vector<int32_t> full_text_tokens;  // 各位置的 token id（参考音频位置填占位 0）
  std::vector<int32_t> text_mask;         // 1 表示该位置是文本 token
  std::vector<int32_t> feat_mask;         // 1 表示该位置携带真实音频特征（参考音频帧）
  std::vector<float> feat;                // 各位置的音频特征，布局 [帧数, patch_size*feat_dim]；
                                          // 文本位置全部填 0
  std::vector<float> prompt_feat;         // 参考音频的 latent 特征（另存一份，供最后解码时
                                          // 拼接"上下文垫片"用，见 build_decode_feature_sequence）
  int prompt_audio_length = 0;            // 参考音频的帧数（一帧 = patch_size 个 latent patch）
  bool has_prompt_audio = false;          // 是否处于音色克隆模式
};

// 音频起始 token：文本 token 序列末尾追加它之后，模型从它开始"接龙"生成音频
constexpr int32_t kAudioStartToken = 101;

// 补零的位置：左侧（Lo-Fi 编码前对齐用）或右侧
enum class PaddingMode {
  Left,
  Right,
};

// 从 pos 开始跳过 ASCII 空白字符，返回第一个非空白位置
size_t skip_ascii_whitespace(const std::string &text, size_t pos) {
  while (pos < text.size() &&
         std::isspace(static_cast<unsigned char>(text[pos])) != 0) {
    ++pos;
  }
  return pos;
}

// 剥掉文本开头括号括起来的控制指令前缀。
// 例如 "(angry) 你好" / "（angry）你好" -> 返回 {"你好", true}。
// 仅在音色克隆模式下使用：克隆模式不认识控制指令，留着反而会被当成正文读出来。
std::pair<std::string, bool>
strip_hifi_control_prefix(const std::string &text) {
  const size_t start = skip_ascii_whitespace(text, 0);
  if (start >= text.size()) {
    return {text, false};
  }

  // 识别半角 "(" 或全角 "（" 开头，并找到配对的右括号
  size_t content_start = std::string::npos;
  size_t close_pos = std::string::npos;
  size_t close_len = 0;
  if (text.compare(start, 1, "(") == 0) {
    content_start = start + 1;
    close_pos = text.find(')', content_start);
    close_len = 1;
  } else if (text.compare(start, 3, "（") == 0) {
    content_start = start + 3;
    close_pos = text.find("）", content_start);
    close_len = 3;
  }
  if (close_pos == std::string::npos) {
    return {text, false};
  }

  // 跳过右括号之后的空白，返回剩余文本
  const size_t next = skip_ascii_whitespace(text, close_pos + close_len);
  return {text.substr(next), true};
}

// 统一的报错出口：抛异常，由 main 外层结束进程
[[noreturn]] void fail(const std::string &message) {
  throw std::runtime_error(message);
}

// 后端类型转字符串，仅用于日志打印
const char *backend_type_name(BackendType type) {
  switch (type) {
  case BackendType::CPU:
    return "cpu";
  case BackendType::Hexagon:
    return "hexagon";
  default:
    return "unknown";
  }
}

// 解析 --backend 参数值；仅接受本 CLI 实际支持的两种后端
BackendType parse_backend_type(const std::string &value) {
  if (value == "cpu") {
    return BackendType::CPU;
  }
  if (value == "hexagon") {
    return BackendType::Hexagon;
  }
  fail("Unsupported backend: " + value + " (expected cpu or hexagon)");
}

// 把秒数格式化成 "m:ss" 或 "h:mm:ss" 的紧凑形式
std::string format_duration_compact(double seconds) {
  const int total_seconds =
      static_cast<int>(std::max(0.0, std::floor(seconds)));
  const int hours = total_seconds / 3600;
  const int minutes = (total_seconds % 3600) / 60;
  const int secs = total_seconds % 60;

  std::ostringstream oss;
  if (hours > 0) {
    oss << hours << ":" << std::setw(2) << std::setfill('0') << minutes << ":"
        << std::setw(2) << secs;
  } else {
    oss << minutes << ":" << std::setw(2) << std::setfill('0') << secs;
  }
  return oss.str();
}

// 解码进度条：在 stderr 上用 '\r' 反复回车重写同一行，显示
// "已完成步数 / 总步数 | 已耗时 | 速度"。仅支持终端单行刷新。
class DecodeProgressPrinter {
public:
  explicit DecodeProgressPrinter(int total_steps)
      : total_steps_(std::max(1, total_steps)),
        start_time_(std::chrono::steady_clock::now()) {}

  // 用空格擦掉已打印的进度行（在需要输出其他日志前调用，避免日志混进进度行）
  void clear_line() {
    if (!has_rendered_) {
      return;
    }
    std::cerr << '\r' << std::string(last_width_, ' ') << '\r' << std::flush;
    has_rendered_ = false;
    last_width_ = 0;
  }

  // 刷新一次进度行（completed_steps 为已完成的步数）
  void render(int completed_steps) {
    const int clamped_steps = std::clamp(completed_steps, 0, total_steps_);
    const auto now = std::chrono::steady_clock::now();
    const double elapsed =
        std::chrono::duration<double>(now - start_time_).count();
    const double safe_elapsed = std::max(elapsed, 1e-9);
    const double it_per_sec =
        clamped_steps > 0 ? static_cast<double>(clamped_steps) / safe_elapsed
                          : 0.0;
    const double sec_per_it =
        clamped_steps > 0 ? safe_elapsed / static_cast<double>(clamped_steps)
                          : 0.0;

    std::ostringstream oss;
    oss << "[decode] " << clamped_steps << "/" << total_steps_ << " | elapsed "
        << format_duration_compact(elapsed) << " | " << std::fixed
        << std::setprecision(2) << it_per_sec << " it/s"
        << " | " << std::setprecision(3) << sec_per_it << " s/it";

    // 新行可能比上一行短，用空格补齐擦除残留字符
    const std::string line = oss.str();
    last_width_ = std::max(last_width_, line.size());
    std::cerr << '\r' << line;
    if (line.size() < last_width_) {
      std::cerr << std::string(last_width_ - line.size(), ' ');
    }
    std::cerr << std::flush;
    has_rendered_ = true;
  }

  // 结束：输出最终进度并换行
  void finish(int completed_steps) {
    render(completed_steps);
    std::cerr << "\n";
    has_rendered_ = false;
    last_width_ = 0;
  }

private:
  int total_steps_ = 0;
  std::chrono::steady_clock::time_point start_time_;
  size_t last_width_ = 0;
  bool has_rendered_ = false;
};

void print_usage(const char *argv0) {
  std::cerr
      << "Usage:\n"
      << "  " << argv0
      << " --text TEXT --output OUTPUT --model-path MODEL.gguf [options]\n\n"
      << "Options:\n"
      << "  --text, -t TEXT\n"
      << "  --output, -o OUTPUT\n"
      << "  --prompt-audio, -pa PROMPT_AUDIO\n"
      << "  --prompt-text, -pt PROMPT_TEXT\n"
      << "  --threads INT (default: 4)\n"
      << "  --backend {cpu|hexagon} (default: cpu; hexagon = Base_LM on NPU, rest CPU)\n"
      << "  --seed UINT (default: random; pin it to make runs reproducible)\n"
      << "  --model-path GGUF\n";
}

// 解析并校验命令行参数
Options parse_args(int argc, char **argv) {
  Options options;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    // 取当前选项的值（下一个 argv）；缺失则报错
    const auto require_value = [&](const char *name) -> std::string {
      if (i + 1 >= argc) {
        fail(std::string("Missing value for ") + name);
      }
      return argv[++i];
    };

    if (arg == "--text" || arg == "-t") {
      options.text = require_value("--text");
    } else if (arg == "--output" || arg == "-o") {
      options.output_path = require_value("--output");
    } else if (arg == "--prompt-audio" || arg == "-pa") {
      options.prompt_audio_path = require_value("--prompt-audio");
    } else if (arg == "--prompt-text" || arg == "-pt") {
      options.prompt_text = require_value("--prompt-text");
    } else if (arg == "--threads") {
      options.threads = std::stoi(require_value("--threads"));
    } else if (arg == "--backend") {
      options.backend = parse_backend_type(require_value("--backend"));
    } else if (arg == "--seed") {
      options.seed = static_cast<unsigned>(
          std::stoul(require_value("--seed")));
    } else if (arg == "--model-path") {
      options.model_path = require_value("--model-path");
    } else if (arg == "--help" || arg == "-h") {
      print_usage(argv[0]);
      std::exit(0);
    } else {
      fail("Unknown argument: " + arg);
    }
  }

  // ---- 必填项与合法性校验 ----
  if (options.text.empty()) {
    fail("--text is required");
  }
  if (options.output_path.empty()) {
    fail("--output is required");
  }
  if (options.model_path.empty()) {
    fail("--model-path is required");
  }
  // 参考音频与参考文字必须成对出现（异或关系即为错）
  if ((options.prompt_audio_path.empty()) != (options.prompt_text.empty())) {
    fail("--prompt-audio and --prompt-text must be provided together");
  }
  if (options.threads < 1) {
    fail("--threads must be >= 1");
  }

  const std::filesystem::path model_path(options.model_path);
  if (!std::filesystem::exists(model_path) ||
      !std::filesystem::is_regular_file(model_path)) {
    fail("--model-path must point to an existing GGUF file");
  }
  if (!options.prompt_audio_path.empty() &&
      !std::filesystem::exists(options.prompt_audio_path)) {
    fail("Prompt audio file does not exist: " + options.prompt_audio_path);
  }

  return options;
}

// ---- 以下两个 helper：从 istream 读取小端（little-endian）整数 ----
// WAV 是小端格式，逐字节拼装不依赖宿主机字节序，最稳妥

uint16_t read_le_u16(std::istream &in) {
  uint8_t bytes[2] = {0, 0};
  in.read(reinterpret_cast<char *>(bytes), 2);
  return static_cast<uint16_t>(bytes[0] | (bytes[1] << 8));
}

uint32_t read_le_u32(std::istream &in) {
  uint8_t bytes[4] = {0, 0, 0, 0};
  in.read(reinterpret_cast<char *>(bytes), 4);
  return static_cast<uint32_t>(bytes[0] | (bytes[1] << 8) | (bytes[2] << 16) |
                               (bytes[3] << 24));
}

// 手写一个轻量 WAV 解析器（不引第三方库）。
// 遍历 RIFF chunk，只关心 "fmt "（格式信息）和 "data"（采样数据）两个 chunk，
// 其余 chunk（如 LIST/fact）直接跳过。支持 PCM 16/24/32bit 与 32bit float，
// 输出统一归一化到 [-1, 1] 的 float。
WavData read_wav_file(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  if (!in.is_open()) {
    fail("Failed to open WAV file: " + path);
  }

  // 文件头： "RIFF" + 总大小 + "WAVE"
  char riff[4] = {0};
  char wave[4] = {0};
  in.read(riff, 4);
  const uint32_t riff_size = read_le_u32(in);
  (void)riff_size;  // 总大小不做严格校验
  in.read(wave, 4);
  if (std::string(riff, 4) != "RIFF" || std::string(wave, 4) != "WAVE") {
    fail("Invalid WAV header: " + path);
  }

  uint16_t audio_format = 0;      // 1 = PCM, 3 = IEEE float
  uint16_t num_channels = 0;
  uint32_t sample_rate = 0;
  uint16_t bits_per_sample = 0;
  std::vector<uint8_t> data_chunk;

  // 逐个 chunk 扫描，直到拿齐 fmt 信息和 data 数据为止
  while (in && (!sample_rate || data_chunk.empty())) {
    char chunk_id[4] = {0};
    in.read(chunk_id, 4);
    if (in.gcount() != 4) {
      break;
    }
    const uint32_t chunk_size = read_le_u32(in);
    const std::string id(chunk_id, 4);

    if (id == "fmt ") {
      // fmt chunk：格式、声道数、采样率、位深（byte_rate/block_align 用不到）
      audio_format = read_le_u16(in);
      num_channels = read_le_u16(in);
      sample_rate = read_le_u32(in);
      const uint32_t byte_rate = read_le_u32(in);
      const uint16_t block_align = read_le_u16(in);
      (void)byte_rate;
      (void)block_align;
      bits_per_sample = read_le_u16(in);
      if (chunk_size > 16) {
        // 扩展 fmt（如 WAVE_FORMAT_EXTENSIBLE），跳过多出来的字段
        in.seekg(static_cast<std::streamoff>(chunk_size - 16), std::ios::cur);
      }
    } else if (id == "data") {
      data_chunk.resize(chunk_size);
      in.read(reinterpret_cast<char *>(data_chunk.data()),
              static_cast<std::streamsize>(chunk_size));
    } else {
      // 未知 chunk：整体跳过
      in.seekg(static_cast<std::streamoff>(chunk_size), std::ios::cur);
    }
    if (chunk_size % 2 != 0) {
      // RIFF 规定 chunk 按 2 字节对齐，奇数长度要补 1 字节 padding
      in.seekg(1, std::ios::cur);
    }
  }

  if (sample_rate == 0 || num_channels == 0 || data_chunk.empty()) {
    fail("Incomplete WAV file: " + path);
  }
  if (audio_format != 1 && audio_format != 3) {
    fail("Unsupported WAV format in " + path + " (only PCM/float supported)");
  }

  const size_t bytes_per_sample = static_cast<size_t>(bits_per_sample) / 8;
  if (bytes_per_sample == 0) {
    fail("Invalid bits-per-sample in WAV file: " + path);
  }

  // 一个"帧" = 一次所有声道的同时采样；总帧数 = 数据量 / (每采样字节数 * 声道数)
  const size_t frame_count =
      data_chunk.size() / (bytes_per_sample * num_channels);
  std::vector<float> samples(frame_count * num_channels, 0.0f);

  // 逐采样点解码并归一化到 [-1, 1]
  size_t offset = 0;
  for (size_t i = 0; i < frame_count * num_channels; ++i) {
    if (audio_format == 3 && bits_per_sample == 32) {
      // float32：本身就是 [-1,1] 浮点，直接拷
      float value = 0.0f;
      std::memcpy(&value, data_chunk.data() + offset, sizeof(float));
      samples[i] = value;
    } else if (audio_format == 1 && bits_per_sample == 16) {
      // int16：除以 32768 归一化
      const int16_t value = static_cast<int16_t>(data_chunk[offset] |
                                                 (data_chunk[offset + 1] << 8));
      samples[i] = static_cast<float>(value) / 32768.0f;
    } else if (audio_format == 1 && bits_per_sample == 24) {
      // int24：拼 3 字节并做符号扩展（最高字节为 1 时补高位 1）
      int32_t value = (static_cast<int32_t>(data_chunk[offset]) |
                       (static_cast<int32_t>(data_chunk[offset + 1]) << 8) |
                       (static_cast<int32_t>(data_chunk[offset + 2]) << 16));
      if (value & 0x800000) {
        value |= ~0xFFFFFF;
      }
      samples[i] = static_cast<float>(value) / 8388608.0f;
    } else if (audio_format == 1 && bits_per_sample == 32) {
      // int32：除以 2^31 归一化
      int32_t value = 0;
      std::memcpy(&value, data_chunk.data() + offset, sizeof(int32_t));
      samples[i] = static_cast<float>(value) / 2147483648.0f;
    } else {
      fail("Unsupported WAV bit depth in WAV file: " + path);
    }
    offset += bytes_per_sample;
  }

  return WavData{
      static_cast<int>(sample_rate),
      static_cast<int>(num_channels),
      std::move(samples),
  };
}

// 多声道 -> 单声道：逐帧对所有声道取平均
std::vector<float> convert_to_mono(const WavData &wav) {
  if (wav.channels == 1) {
    return wav.samples;
  }

  const size_t frame_count =
      wav.samples.size() / static_cast<size_t>(wav.channels);
  std::vector<float> mono(frame_count, 0.0f);
  for (size_t frame = 0; frame < frame_count; ++frame) {
    float sum = 0.0f;
    for (int channel = 0; channel < wav.channels; ++channel) {
      sum += wav.samples[frame * static_cast<size_t>(wav.channels) +
                         static_cast<size_t>(channel)];
    }
    mono[frame] = sum / static_cast<float>(wav.channels);
  }
  return mono;
}

// 线性插值重采样：把 src_rate 的音频粗略转成 dst_rate。
// 这里用最简单的逐点线性插值（AudioVAE 内部还会做正规预处理，精度足够）。
std::vector<float> linear_resample(const std::vector<float> &input,
                                   int src_rate, int dst_rate) {
  if (src_rate == dst_rate || input.empty()) {
    return input;
  }

  const double scale =
      static_cast<double>(dst_rate) / static_cast<double>(src_rate);
  const size_t out_size = std::max<size_t>(
      1, static_cast<size_t>(std::llround(input.size() * scale)));
  std::vector<float> out(out_size, 0.0f);

  for (size_t i = 0; i < out_size; ++i) {
    // 输出第 i 个点对应输入的浮点位置 src_pos，在 floor/ceil 两点间线性插值
    const double src_pos = static_cast<double>(i) / scale;
    const size_t left = static_cast<size_t>(std::floor(src_pos));
    const size_t right = std::min(left + 1, input.size() - 1);
    const double frac = src_pos - static_cast<double>(left);
    out[i] =
        static_cast<float>((1.0 - frac) * input[left] + frac * input[right]);
  }

  return out;
}

// 补零使音频长度凑成 patch_len 的整数倍。
// patch_len = patch_size * hop_length：保证 AudioVAE 编码出的 latent patch 数
// 能被 patch_size 整除（即"帧"的概念能够成立，见 extract_prompt_features）。
void pad_audio_for_patch_alignment(std::vector<float> &audio, size_t patch_len,
                                   PaddingMode mode) {
  if (patch_len == 0 || audio.empty() || (audio.size() % patch_len) == 0) {
    return;
  }
  const size_t padding = patch_len - (audio.size() % patch_len);
  if (mode == PaddingMode::Left) {
    audio.insert(audio.begin(), padding, 0.0f);
  } else {
    audio.insert(audio.end(), padding, 0.0f);
  }
}

// 把 float 波形写成标准 16bit PCM 单声道 WAV（44 字节头 + 数据）
void write_wav_pcm16(const std::string &path, const std::vector<float> &audio,
                     int sample_rate) {
  const std::filesystem::path output_path(path);
  if (output_path.has_parent_path()) {
    std::filesystem::create_directories(output_path.parent_path());
  }

  std::ofstream out(path, std::ios::binary);
  if (!out.is_open()) {
    fail("Failed to open output WAV file: " + path);
  }

  // ---- 组装并写入 RIFF/WAVE 头 ----
  const uint16_t channels = 1;
  const uint16_t bits_per_sample = 16;
  const uint32_t byte_rate = sample_rate * channels * (bits_per_sample / 8);
  const uint16_t block_align = channels * (bits_per_sample / 8);
  const uint32_t data_size =
      static_cast<uint32_t>(audio.size() * sizeof(int16_t));
  const uint32_t riff_size = 36 + data_size;  // 44 字节头减去 "RIFF"+4 字节

  out.write("RIFF", 4);
  out.write(reinterpret_cast<const char *>(&riff_size), 4);
  out.write("WAVE", 4);

  // fmt chunk：PCM(1)、单声道、采样率、位深
  const uint32_t fmt_size = 16;
  const uint16_t audio_format = 1;
  out.write("fmt ", 4);
  out.write(reinterpret_cast<const char *>(&fmt_size), 4);
  out.write(reinterpret_cast<const char *>(&audio_format), 2);
  out.write(reinterpret_cast<const char *>(&channels), 2);
  out.write(reinterpret_cast<const char *>(&sample_rate), 4);
  out.write(reinterpret_cast<const char *>(&byte_rate), 4);
  out.write(reinterpret_cast<const char *>(&block_align), 2);
  out.write(reinterpret_cast<const char *>(&bits_per_sample), 2);

  // data chunk：float clamp 到 [-1,1] 后量化成 int16
  out.write("data", 4);
  out.write(reinterpret_cast<const char *>(&data_size), 4);
  for (float sample : audio) {
    const float clamped = std::max(-1.0f, std::min(1.0f, sample));
    const int16_t pcm = static_cast<int16_t>(std::lrint(clamped * 32767.0f));
    out.write(reinterpret_cast<const char *>(&pcm), sizeof(int16_t));
  }
}

// 用 AudioVAE 编码器把一段波形编码成 latent 特征，并重排成
// [audio_length, patch_size, feat_dim] 的"帧优先"布局返回。
// 参数 label 仅用于日志（如 "prompt"）。
std::vector<float> extract_prompt_features(AudioVAE &audio_vae,
                                           VoxCPMBackend &backend,
                                           std::vector<float> audio,
                                           int sample_rate, int patch_size,
                                           int feat_dim, const char *label) {
  std::cerr << "Encoding " << label << " audio...\n";
  // 为本次编码新建一个临时计算图上下文（容量参数：预估张量数、图节点上限）
  VoxCPMContext graph_ctx(ContextType::Graph, 32768, 262144);
  ggml_tensor *latent =
      audio_vae.encode(graph_ctx, backend, audio, sample_rate);
  if (!latent) {
    fail("Failed to build AudioVAE encode graph");
  }

  // 搭建并执行编码计算图：reserve(预估内存) -> alloc(分配) -> 填输入 -> compute
  ggml_cgraph *graph = graph_ctx.new_graph();
  graph_ctx.build_forward(graph, latent);
  backend.reserve_compute_memory(graph, "tts.audio_vae.encode");
  backend.alloc_graph(graph, "tts.audio_vae.encode");
  // 把 VAE 内部预处理后的音频写入其输入张量，再执行整个图
  const auto &preprocessed = audio_vae.last_preprocessed_audio();
  backend.tensor_set(audio_vae.last_input_tensor(), preprocessed.data(), 0,
                     preprocessed.size() * sizeof(float));
  if (backend.compute(graph) != GGML_STATUS_SUCCESS) {
    fail("AudioVAE encode failed");
  }

  // 编码输出 latent 的形状：ne[0] = 时间维（latent patch 数），ne[1] = 特征维
  const int total_patches = static_cast<int>(latent->ne[0]);
  const int latent_dim = static_cast<int>(latent->ne[1]);
  if (latent_dim != feat_dim) {
    fail("Prompt latent dim mismatch");
  }
  if (total_patches % patch_size != 0) {
    fail("Prompt latent patches are not divisible by patch size");
  }

  // latent 拷回 host。此时内存布局是"特征优先"：encoded[d * total_patches + t]
  std::vector<float> encoded(static_cast<size_t>(total_patches) * latent_dim);
  backend.tensor_get(latent, encoded.data(), 0, encoded.size() * sizeof(float));

  // 重排成模型需要的"帧优先"布局：
  //   一个音频帧（共 audio_length 帧）= 连续 patch_size 个 latent patch；
  //   features[(t*patch_size + p)*feat_dim + d] = encoded[d*total_patches + t*patch_size + p]
  const int audio_length = total_patches / patch_size;
  std::vector<float> features(
      static_cast<size_t>(audio_length) * patch_size * feat_dim, 0.0f);
  for (int t = 0; t < audio_length; ++t) {
    for (int p = 0; p < patch_size; ++p) {
      const int patch_index = t * patch_size + p;
      for (int d = 0; d < feat_dim; ++d) {
        const size_t src = static_cast<size_t>(d) * total_patches + patch_index;
        const size_t dst =
            (static_cast<size_t>(t) * patch_size + p) * feat_dim + d;
        features[dst] = encoded[src];
      }
    }
  }
  return features;
}

// 参考音频的完整预处理流水线：
// 读 WAV -> 转单声道 -> 重采样到 VAE 工作采样率 -> VAD 去首尾静音 ->
// 补零对齐到 patch_len 整数倍 -> AudioVAE 编码成特征
std::vector<float>
load_audio_features(const std::string &path, PaddingMode padding_mode,
                    AudioVAE &audio_vae, VoxCPMBackend &backend, int patch_size,
                    int feat_dim, int patch_len, const char *label) {
  const WavData wav = read_wav_file(path);
  std::vector<float> mono = convert_to_mono(wav);
  mono = linear_resample(mono, wav.sample_rate, audio_vae.config().sample_rate);
  mono = trim_audio_silence_vad(mono, audio_vae.config().sample_rate);
  pad_audio_for_patch_alignment(mono, static_cast<size_t>(patch_len),
                                padding_mode);
  return extract_prompt_features(audio_vae, backend, mono,
                                 audio_vae.config().sample_rate, patch_size,
                                 feat_dim, label);
}

// 用 AudioVAE 解码器把 latent 特征还原成 PCM 波形（得到最终音频的最后一步）
std::vector<float> decode_audio(AudioVAE &audio_vae, VoxCPMBackend &backend,
                                const std::vector<float> &features,
                                int total_patches, int feat_dim) {
  std::cerr << "Decoding waveform from " << total_patches
            << " latent patches...\n";
  // 新建临时计算图：输入 latent [total_patches, feat_dim]，输出波形
  VoxCPMContext graph_ctx(ContextType::Graph, 32768, 262144);
  ggml_tensor *latent =
      graph_ctx.new_tensor_2d(GGML_TYPE_F32, total_patches, feat_dim);
  ggml_set_input(latent);
  ggml_tensor *audio = audio_vae.decode(graph_ctx, backend, latent);
  if (!audio) {
    fail("Failed to build AudioVAE decode graph");
  }

  ggml_cgraph *graph = graph_ctx.new_graph();
  graph_ctx.build_forward(graph, audio);
  backend.reserve_compute_memory(graph, "tts.audio_vae.decode");
  backend.alloc_graph(graph, "tts.audio_vae.decode");
  // 填入 latent 数据，准备解码器所需的其他输入，然后执行
  backend.tensor_set(latent, features.data(), 0,
                     features.size() * sizeof(float));
  audio_vae.prepare_decode_inputs(backend);
  if (backend.compute(graph) != GGML_STATUS_SUCCESS) {
    fail("AudioVAE decode failed");
  }

  // 解码出的波形拷回 host
  std::vector<float> waveform(static_cast<size_t>(ggml_nelements(audio)));
  backend.tensor_get(audio, waveform.data(), 0,
                     waveform.size() * sizeof(float));
  return waveform;
}

// 最后一步能否直接从 output pool 导出 AudioVAE latent。
// output_pool 是解码循环中常驻后端内存的输出缓存（每步生成的 latent 一直留在里面）。
// 若它可用且序列不太长，就可以按帧区间直接导出，省掉 host 侧的重排拷贝。
bool should_use_output_pool_final_decode(const VoxCPMDecodeState &state,
                                         int seq_len) {
  constexpr int kOutputPoolSeqLimit = 256;
  return state.output_pool != nullptr && state.output_pool->is_initialized() &&
         seq_len <= kOutputPoolSeqLimit;
}

// 用标准正态分布填充噪声缓冲。
// 这个噪声是 flow matching 的初始状态 x_T（"纯噪声"），decode 内部会迭代去噪。
void fill_noise(std::vector<float> &noise, int patch_size, int feat_dim,
                std::mt19937 &rng) {
  std::normal_distribution<float> dist(0.0f, 1.0f);
  noise.resize(static_cast<size_t>(patch_size) * feat_dim);
  for (float &value : noise) {
    value = dist(rng);
  }
}

// 组装最终交给 AudioVAE 解码的帧序列：
//   [ 参考音频最后 context_frames 帧（上下文垫片）, 本次生成的 generated 帧 ]
//
// 为什么要垫片：AudioVAE 解码器是卷积结构，序列开头几帧缺乏左侧感受野，
// 直接解码会让"开头发闷/爆音"。因此借参考音频结尾几帧垫在前面。
// 垫多少帧：min(streaming_prefix_len - 1, 参考音频帧数)。
// 出参 prepended_context_frames 告诉调用方垫了几帧，波形写出前好按比例裁掉。
std::vector<float> build_decode_feature_sequence(
    const std::vector<float> &prompt_feat, int prompt_audio_length,
    const std::vector<float> &generated_steps, int streaming_prefix_len,
    int patch_size, int feat_dim, int *prepended_context_frames) {
  const size_t frame_stride = static_cast<size_t>(patch_size) * feat_dim;

  // 仅在克隆模式下才有垫片可借（prompt_feat 非空）
  int context_frames = 0;
  if (!prompt_feat.empty() && prompt_audio_length > 0 &&
      streaming_prefix_len > 1) {
    context_frames = std::min(streaming_prefix_len - 1, prompt_audio_length);
  }

  std::vector<float> decode_frames;
  decode_frames.reserve(static_cast<size_t>(context_frames) * frame_stride +
                        generated_steps.size());
  if (context_frames > 0) {
    // 取参考音频"最后 context_frames 帧"（从对应偏移处一直到结尾）
    const size_t context_offset =
        static_cast<size_t>(prompt_audio_length - context_frames) *
        frame_stride;
    decode_frames.insert(decode_frames.end(),
                         prompt_feat.begin() +
                             static_cast<std::ptrdiff_t>(context_offset),
                         prompt_feat.end());
  }
  // 再接上解码循环里生成的全部帧
  decode_frames.insert(decode_frames.end(), generated_steps.begin(),
                       generated_steps.end());

  if (prepended_context_frames != nullptr) {
    *prepended_context_frames = context_frames;
  }
  return decode_frames;
}

// 布局转换（写出到出参 latent 的版本）：
//   输入 frames："帧优先"布局 [帧数, patch_size, feat_dim]（模型/生成侧的排法）
//   输出 latent："特征优先"布局 [feat_dim, total_patches]，即 latent[d*total_patches + t]
// 其中 total_patches = 帧数 * patch_size，时间下标 t = 帧*patch_size + 帧内偏移。
// 这是 AudioVAE 解码器期望的张量排法（与 extract_prompt_features 里的重排互为逆操作）。
void patch_major_to_latent(const std::vector<float> &frames, int patch_size,
                           int feat_dim, std::vector<float> &latent) {
  const size_t frame_stride = static_cast<size_t>(patch_size) * feat_dim;
  const int total_frames = static_cast<int>(frames.size() / frame_stride);
  const int total_patches = total_frames * patch_size;
  latent.assign(static_cast<size_t>(total_patches) * feat_dim, 0.0f);
  for (int frame = 0; frame < total_frames; ++frame) {
    for (int patch = 0; patch < patch_size; ++patch) {
      const int time_index = frame * patch_size + patch;
      for (int d = 0; d < feat_dim; ++d) {
        const size_t src =
            (static_cast<size_t>(frame) * patch_size + patch) * feat_dim + d;
        const size_t dst = static_cast<size_t>(d) * total_patches + time_index;
        latent[dst] = frames[src];
      }
    }
  }
}

// 上一个函数的便捷版本（返回值形式）
std::vector<float> patch_major_to_latent(const std::vector<float> &frames,
                                         int patch_size, int feat_dim) {
  std::vector<float> latent;
  patch_major_to_latent(frames, patch_size, feat_dim, latent);
  return latent;
}

// 组装 prefill 所需的全部输入（见文件头"整体流程"第 3 步）：
//   1. 克隆模式：先对参考音频做完整预处理并编码成特征（左补零对齐）
//   2. 文本 = 参考文字 + 待合成文本，tokenize 后追加 <audio_start> 起始符
//   3. 每个文本 token 占一个序列位置：token=词表 id、text_mask=1、特征全 0
//   4. 参考音频每一帧占一个位置：token=0、text_mask=0、feat_mask=1、特征填真值
PreparedInputs prepare_inputs(const Options &options,
                              const std::string &effective_text,
                              ChineseCharSplitTokenizer &split_tokenizer,
                              AudioVAE &audio_vae, VoxCPMBackend &backend,
                              int patch_size, int feat_dim, int patch_len) {
  PreparedInputs prepared;

  // ---- 第 1 步：克隆模式下先编码参考音频 ----
  if (!options.prompt_audio_path.empty()) {
    prepared.has_prompt_audio = true;
    prepared.prompt_feat = load_audio_features(
        options.prompt_audio_path, PaddingMode::Left, audio_vae, backend,
        patch_size, feat_dim, patch_len, "prompt");
    prepared.prompt_audio_length =
        static_cast<int>(prepared.prompt_feat.size() /
                         static_cast<size_t>(patch_size * feat_dim));
  }

  // ---- 第 2 步：tokenize 文本（克隆模式要把参考文字也一并给模型）----
  const std::string main_text = prepared.has_prompt_audio
                                    ? options.prompt_text + effective_text
                                    : effective_text;
  std::vector<int32_t> text_tokens = split_tokenizer.encode(main_text, false);
  text_tokens.push_back(kAudioStartToken);

  // 一帧特征的大小 = patch_size * feat_dim 个 float
  const size_t frame_stride = static_cast<size_t>(patch_size) * feat_dim;
  const size_t total_frames = static_cast<size_t>(text_tokens.size()) +
                              static_cast<size_t>(prepared.prompt_audio_length);
  prepared.full_text_tokens.reserve(total_frames);
  prepared.text_mask.reserve(total_frames);
  prepared.feat_mask.reserve(total_frames);
  prepared.feat.reserve(total_frames * frame_stride);

  const auto append_zero_frame = [&]() {
    prepared.feat.insert(prepared.feat.end(), frame_stride, 0.0f);
  };
  const auto append_feat_frames = [&](const std::vector<float> &frames,
                                      int frame_count) {
    prepared.feat.insert(
        prepared.feat.end(), frames.begin(),
        frames.begin() + static_cast<std::ptrdiff_t>(
                             static_cast<size_t>(frame_count) * frame_stride));
  };

  // ---- 第 3 步：文本位置（特征占位为 0）----
  for (int32_t token : text_tokens) {
    prepared.full_text_tokens.push_back(token);
    prepared.text_mask.push_back(1);
    prepared.feat_mask.push_back(0);
    append_zero_frame();
  }

  // ---- 第 4 步：参考音频位置（token 占位 0，特征填真值）----
  if (prepared.has_prompt_audio) {
    for (int i = 0; i < prepared.prompt_audio_length; ++i) {
      prepared.full_text_tokens.push_back(0);
      prepared.text_mask.push_back(0);
      prepared.feat_mask.push_back(1);
    }
    append_feat_frames(prepared.prompt_feat, prepared.prompt_audio_length);
  }
  return prepared;
}

} // namespace
} // namespace voxcpm

int main(int argc, char **argv) {
  using namespace voxcpm;

  const Options options = parse_args(argc, argv);
  // 三个关键推理超参：
  //   kStreamingPrefixLen  流式上下文长度（prefill/decode 共用；也决定解码垫片帧数）
  //   kCfgValue            CFG（无分类器引导）强度，越大越贴合文本但会损失自然度
  //   kInferenceTimesteps  flow matching 每个自回归步的去噪迭代次数
  constexpr int kStreamingPrefixLen = 3;
  constexpr float kCfgValue = 2.0f;
  constexpr int kInferenceTimesteps = 10;

  // ============ 1. 初始化后端并加载 GGUF ============
  // "--backend hexagon" 的含义：主后端仍是 CPU（其余 6 个模块不变），
  // 仅 Base_LM 由专用的 Hexagon HTP 后端执行（Q8_0 matmul 走 NPU）。
  VoxCPMBackend backend(options.backend == BackendType::Hexagon
                             ? BackendType::CPU
                             : options.backend,
                         options.threads);
  std::unique_ptr<VoxCPMBackend> base_lm_backend;
  if (options.backend == BackendType::Hexagon) {
    base_lm_backend = std::make_unique<VoxCPMBackend>(BackendType::Hexagon,
                                                      options.threads);
  }
  std::cerr << "Using backend: " << backend_type_name(backend.type()) << " ("
            << backend.backend_name();
  if (std::strlen(backend.backend_description()) > 0) {
    std::cerr << " | " << backend.backend_description();
  }
  std::cerr << ")\n";
  if (base_lm_backend) {
    std::cerr << "BaseLM backend: "
              << backend_type_name(base_lm_backend->type()) << " ("
              << base_lm_backend->backend_name()
              << ") - Q8_0 matmuls on HTP\n";
    std::cerr << "NOTE: --backend hexagon output matches CPU within Q8_0 noise "
                 "(stop-logit diff < 0.02), but per-step decode is currently "
                 "~6% slower than clean CPU (many small ops pay HTP dispatch "
                 "overhead).\n";
  }
  std::cerr << "Loading GGUF from " << options.model_path << " with "
            << options.threads << " threads...\n";
  auto store = std::make_shared<VoxCPMWeightStore>();
  if (!store->load_from_file(options.model_path, backend,
                             base_lm_backend.get())) {
    fail("Failed to load GGUF: " + options.model_path);
  }

  // 同一份权重分别初始化三个模块：VoxCPM 主模型 / AudioVAE / tokenizer 元数据
  VoxCPMRuntime runtime;
  if (!runtime.load_from_store(store, backend, base_lm_backend.get())) {
    fail("Failed to initialize VoxCPM runtime from GGUF");
  }

  AudioVAE audio_vae;
  if (!audio_vae.load_from_store(store)) {
    fail("Failed to initialize AudioVAE from GGUF");
  }

  VoxCPMTokenizer tokenizer;
  if (!tokenizer.load_from_store(*store)) {
    fail("Failed to load tokenizer metadata from GGUF");
  }
  ChineseCharSplitTokenizer split_tokenizer(tokenizer);
  std::cerr << "Tokenizer loaded from GGUF metadata.\n";

  // 读取关键维度：
  //   patch_size  一个自回归 step 生成的 latent patch 数
  //   feat_dim    每个 latent patch 的特征维度
  //   encode/decode patch_len  编解码 hop 不同，"一帧"对应的原始采样点数也不同
  const int patch_size = runtime.config().patch_size;
  const int feat_dim = runtime.config().feat_dim;
  const int encode_patch_len = patch_size * audio_vae.config().hop_length();
  const int decode_patch_len =
      patch_size * audio_vae.config().decode_hop_length();

  // ============ 2. 准备输入（含参考音频的 VAE 编码）============
  const auto encode_start = std::chrono::steady_clock::now();
  std::string effective_text = options.text;
  // 克隆模式不认识括号控制指令，剥掉以免被当正文读出来
  if (!options.prompt_audio_path.empty()) {
    const auto [stripped_text, stripped] =
        strip_hifi_control_prefix(options.text);
    if (stripped) {
      std::cerr << "Hi-Fi mode ignores control instructions; stripping the "
                   "leading parenthesized prefix.\n";
      effective_text = stripped_text;
    }
  }
  const PreparedInputs prepared =
      prepare_inputs(options, effective_text, split_tokenizer, audio_vae,
                     backend, patch_size, feat_dim, encode_patch_len);
  const auto encode_end = std::chrono::steady_clock::now();
  const double vae_encode_time =
      std::chrono::duration<double>(encode_end - encode_start).count();

  // ============ 3. 估算生成长度上限 ============
  // 经验比例：每个文本 token 最多对应 6 帧音频，再加 10 帧余量，封顶 2000 帧。
  // 用于防止模型失控时无限生成。
  const int target_text_token_count = std::max<int>(
      1, static_cast<int>(split_tokenizer.tokenize(effective_text).size()));
  constexpr float kMaxAudioTextRatio = 6.0f;
  const int max_len = std::min(
      static_cast<int>(target_text_token_count * kMaxAudioTextRatio + 10.0f),
      2000);
  constexpr int kMinLen = 2;  // 前 2 步内不允许提前停止（避免一开口就停）

  const auto model_start = std::chrono::steady_clock::now();

  // ============ 4. Prefill：一次性处理整条输入序列，建立 KV cache ============
  const int seq_len = static_cast<int>(prepared.full_text_tokens.size());
  std::cerr << "Running prefill, seq_len=" << seq_len << "...\n";
  VoxCPMDecodeState state = runtime.prefill(
      prepared.full_text_tokens, prepared.text_mask, prepared.feat,
      prepared.feat_mask, seq_len, kStreamingPrefixLen);

  // ============ 5. 自回归解码循环 ============
  // 每步：采样噪声 -> runtime.decode（内部 flow matching 去噪 + CFG）->
  //       收集本步生成的 patch 特征（output_0）-> 换新状态（output_1）->
  //       检查停止符（output_2）。注意 VoxCPMDecodeState 不可拷贝，只能 std::move。
  // 固定 --seed 时使用固定种子，保证 CPU vs HTP 的输出可逐位对比
  std::mt19937 rng(options.seed != 0 ? options.seed
                                     : std::random_device{}());
  std::vector<float> generated_steps;
  generated_steps.reserve(static_cast<size_t>(max_len) * patch_size * feat_dim);
  std::vector<float> noise;

  std::cerr << "Running decode loop, max_len=" << max_len << "...\n";
  DecodeProgressPrinter decode_progress(max_len);
  for (int step = 0; step < max_len; ++step) {
    fill_noise(noise, patch_size, feat_dim, rng);
    VoxCPMDecodeResult result = runtime.decode(std::move(state), noise,
                                               kInferenceTimesteps, kCfgValue);
    generated_steps.insert(generated_steps.end(), result.output_0.begin(),
                           result.output_0.end());
    state = std::move(result.output_1);
    decode_progress.render(step + 1);

    if (step > kMinLen && result.output_2) {
      decode_progress.clear_line();
      std::cerr << "Stop token triggered at step " << step << ".\n";
      break;
    }
  }
  decode_progress.finish(static_cast<int>(
      generated_steps.size() / static_cast<size_t>(patch_size * feat_dim)));

  // 生成了多少"帧"（一帧 = patch_size * feat_dim 个 float）
  const int generated_frames = static_cast<int>(
      generated_steps.size() / static_cast<size_t>(patch_size * feat_dim));

  // ============ 6. 组装待解码特征并交给 AudioVAE 还原波形 ============
  int prepended_context_frames = 0;
  const std::vector<float> decode_frames = build_decode_feature_sequence(
      prepared.prompt_feat, prepared.prompt_audio_length, generated_steps,
      kStreamingPrefixLen, patch_size, feat_dim, &prepended_context_frames);
  const int total_frames = static_cast<int>(
      decode_frames.size() / static_cast<size_t>(patch_size * feat_dim));
  const int total_patches = total_frames * patch_size;
  if (generated_frames == 0 || total_patches == 0) {
    fail("Model generated no audio patches");
  }

  const auto decode_start = std::chrono::steady_clock::now();
  // 快路径：满足条件时 latent 一直留在后端 output pool 里，
  // 直接按帧区间导出即可，跳过 host 侧的 patch_major_to_latent 重排。
  // 前提：pool 里的帧数已覆盖 [参考音频 + 全部生成帧]。
  const bool use_output_pool_final_audio_decode =
      should_use_output_pool_final_decode(state, seq_len) &&
      state.audio_frame_count >=
          prepared.prompt_audio_length + generated_frames;

  std::vector<float> latent;
  if (use_output_pool_final_audio_decode) {
    // pool 里从"参考音频第一帧"开始存帧；要导出 [垫片 + 生成帧]，
    // 起点应跳过 prompt 音频中未被垫片覆盖的前缀
    const int frame_offset =
        std::max(0, prepared.prompt_audio_length - prepended_context_frames);
    latent = state.output_pool->export_audio_vae_latent_to_host(
        backend, frame_offset, total_frames);
  } else {
    // 常规路径：在 host 侧把"帧优先"布局转成 AudioVAE 需要的"特征优先"布局
    latent = patch_major_to_latent(decode_frames, patch_size, feat_dim);
  }
  std::vector<float> waveform =
      decode_audio(audio_vae, backend, latent, total_patches, feat_dim);
  const auto decode_end = std::chrono::steady_clock::now();
  const double vae_decode_time =
      std::chrono::duration<double>(decode_end - decode_start).count();

  const auto model_end = std::chrono::steady_clock::now();
  const double model_time =
      std::chrono::duration<double>(model_end - model_start).count();

  // 克隆模式下，波形开头是垫片帧（参考音频上下文）对应的部分，按
  // "一帧 = decode_patch_len 个输出采样点"裁掉，只保留真正合成的内容
  if (prepared.has_prompt_audio) {
    const size_t trim = static_cast<size_t>(decode_patch_len) *
                        static_cast<size_t>(prepended_context_frames);
    if (waveform.size() > trim) {
      waveform.erase(waveform.begin(),
                     waveform.begin() + static_cast<std::ptrdiff_t>(trim));
    }
  }
  if (waveform.empty()) {
    fail("Decode produced no waveform");
  }

  // ============ 7. 写出 WAV 并统计性能 ============
  write_wav_pcm16(options.output_path, waveform,
                  audio_vae.config().output_sample_rate());

  const double audio_seconds =
      static_cast<double>(waveform.size()) /
      static_cast<double>(audio_vae.config().output_sample_rate());

  // RTF（Real-Time Factor）= 合成耗时 / 音频时长，小于 1 表示比实时快
  const double total_synth_time =
      vae_encode_time + model_time + vae_decode_time;
  const double rtf_total =
      audio_seconds > 0.0 ? (total_synth_time / audio_seconds) : 0.0;
  const double rtf_model_only =
      audio_seconds > 0.0 ? (model_time / audio_seconds) : 0.0;
  const double rtf_without_encode =
      audio_seconds > 0.0 ? ((model_time + vae_decode_time) / audio_seconds)
                          : 0.0;

  std::cerr << "Saved audio to " << options.output_path << " (" << std::fixed
            << std::setprecision(3) << audio_seconds << "s)\n";
  std::cerr << std::fixed << std::setprecision(3)
            << "\n=== Timing Breakdown ===\n"
            << "  AudioVAE encode:   " << vae_encode_time << "s\n"
            << "  Model inference:   " << model_time
            << "s  (prefill + decode loop)\n"
            << "  AudioVAE decode:   " << vae_decode_time << "s\n"
            << "  -------------------------\n"
            << "  Total:             " << total_synth_time << "s\n"
            << "\n=== RTF (Real-Time Factor) ===\n"
            << "  Without AudioVAE:        " << rtf_model_only << "\n"
            << "  Without AudioVAE Encode: " << rtf_without_encode
            << "  (model + decode)\n"
            << "  Full pipeline:           " << rtf_total << "\n";
  return 0;
}
