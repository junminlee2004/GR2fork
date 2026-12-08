// SPDX-FileCopyrightText: Copyright 2024-2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstring>
#include <limits>
#include <optional>
#include <ranges>
#include <xxhash.h>

#include "common/hash.h"
#include "common/io_file.h"
#include "common/path_util.h"
#include "common/thread.h"
#include "core/debug_state.h"
#include "core/emulator_settings.h"
#include "shader_recompiler/backend/spirv/emit_spirv.h"
#include "shader_recompiler/info.h"
#include "shader_recompiler/recompiler.h"
#include "shader_recompiler/runtime_info.h"
#include "video_core/amdgpu/liverpool.h"
#include "video_core/amdgpu/pixel_format.h"
#include "video_core/cache_storage.h"
#include "video_core/renderer_vulkan/liverpool_to_vk.h"
#include "video_core/renderer_vulkan/vk_graphics_pipeline.h"
#include "video_core/renderer_vulkan/vk_instance.h"
#include "video_core/renderer_vulkan/vk_pipeline_serialization.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_shader_util.h"
#include "video_core/skipcache/skipcache.h"
#include "video_core/texture_cache/photo_readback.h"

namespace Vulkan {

namespace Skipcache = VideoCore::Skipcache;

using Shader::HwStage;
using Shader::Output;
using Shader::SwStage;

namespace {

// Hash only the header plus the stage-active union member: RuntimeInfo::operator== switches on
// stage and compares just that member, so header+active is a superset of what equality reads and
// can only over-discriminate, and hashing the whole struct would run past XXH3's midsize cutoff
// into hashLong for union bytes equality never reads. Lengths come from sizeof only: MSVC packs
// FragmentRuntimeInfo's bitfields differently, so literals would be wrong there.
u64 RuntimeInfoProxyHash(const Shader::RuntimeInfo& ri) noexcept {
    // Not offsetof: the union members inherit, making RuntimeInfo
    // non-standard-layout, where offsetof is only conditionally supported.
    // The pointer differences fold to the same constants.
    const auto off = [&ri](const void* p) {
        return static_cast<size_t>(reinterpret_cast<const char*>(p) -
                                   reinterpret_cast<const char*>(&ri));
    };
    const size_t sw_off = off(&ri.sw);
    const size_t hw_off = off(&ri.hw);
    // Exactly the bytes HasSameSwInfo and HasSameHwInfo read: a stage whose
    // switch falls to the default compares no union bytes at all, so hashing
    // them would only turn a repeat into a miss on whatever garbage the union
    // happened to hold.
    size_t sw_active = 0;
    switch (ri.sw_stage) {
    case Shader::SwStage::Vertex:
        sw_active = sizeof(Shader::SwVertexRuntimeInfo);
        break;
    case Shader::SwStage::TessellationControl:
        sw_active = sizeof(Shader::SwTessControlRuntimeInfo);
        break;
    case Shader::SwStage::TessellationEval:
        sw_active = sizeof(Shader::SwTessEvalRuntimeInfo);
        break;
    default:
        break;
    }
    size_t hw_active = 0;
    switch (ri.hw_stage) {
    case Shader::HwStage::Local:
        hw_active = sizeof(Shader::HwLocalRuntimeInfo);
        break;
    case Shader::HwStage::Export:
        hw_active = sizeof(Shader::HwExportRuntimeInfo);
        break;
    case Shader::HwStage::Geometry:
        hw_active = sizeof(Shader::HwGeometryRuntimeInfo);
        break;
    case Shader::HwStage::Vertex:
        hw_active = sizeof(Shader::HwVertexRuntimeInfo);
        break;
    case Shader::HwStage::Fragment:
        hw_active = sizeof(Shader::HwFragmentRuntimeInfo);
        break;
    case Shader::HwStage::Compute:
        hw_active = sizeof(Shader::HwComputeRuntimeInfo);
        break;
    default:
        break;
    }
    const auto* base = reinterpret_cast<const u8*>(&ri);
    // The header hash covers both stages, so equal active bytes under
    // different stages (and therefore different lengths) cannot collide.
    const u64 h_header = XXH3_64bits(base, sw_off);
    const u64 h_sw = XXH3_64bits(base + sw_off, sw_active);
    const u64 h_hw = XXH3_64bits(base + hw_off, hw_active);
    return h_header ^ (h_sw * 0x9E3779B97F4A7C15ull) ^ (h_hw * 0xC2B2AE3D27D4EB4Full);
}

// Sharp bit masks for the canonical key, derived from the fields
// StageSpecialization::Rebuild reads by setting them on a zeroed sharp.
struct SpecSharpMasks {
    std::array<u64, 2> buffer;
    u64 attrib;
    std::array<u64, 2> image;
    u64 fmask;
    u64 sampler;
};

// Gather image and buffer reads outside the in-place arm this window: slow
// ones assembled through Fetch, const buffers keyed as zero without
// assembling. Drained by DumpSharpReadStats.
u64 sharp_gather_slow_reads = 0;
u64 sharp_gather_slow_buffers = 0;
u64 sharp_gather_const_buffers = 0;

const SpecSharpMasks kSpecSharpMasks = [] {
    // Not const: a constant here would be diagnosed as a truncating store.
    u64 ones = ~u64{0};
    SpecSharpMasks m{};
    AmdGpu::Buffer b{};
    b.stride = ones;
    b.swizzle_enable = ones;
    b.dst_sel_x = ones;
    b.dst_sel_y = ones;
    b.dst_sel_z = ones;
    b.dst_sel_w = ones;
    b.num_format = ones;
    b.data_format = ones;
    b.element_size = ones;
    b.index_stride = ones;
    m.buffer = std::bit_cast<std::array<u64, 2>>(b);
    AmdGpu::Buffer a{};
    a.dst_sel_x = ones;
    a.dst_sel_y = ones;
    a.dst_sel_z = ones;
    a.dst_sel_w = ones;
    a.num_format = ones;
    a.data_format = ones;
    m.attrib = std::bit_cast<std::array<u64, 2>>(a)[1];
    AmdGpu::Image i{};
    i.data_format = ones;
    i.num_format = ones;
    i.dst_sel_x = ones;
    i.dst_sel_y = ones;
    i.dst_sel_z = ones;
    i.dst_sel_w = ones;
    i.base_level = ones;
    i.last_level = ones;
    i.type = ones;
    const auto iw = std::bit_cast<std::array<u64, 4>>(i);
    m.image = {iw[0], iw[1]};
    AmdGpu::Image f{};
    f.width = ones;
    f.height = ones;
    m.fmask = std::bit_cast<std::array<u64, 4>>(f)[1];
    AmdGpu::Sampler smp{};
    smp.force_unnormalized.Assign(1);
    smp.force_degamma.Assign(1);
    m.sampler = smp.raw0;
    return m;
}();

// Worst case: the bindings word + ri hash + every descriptor list + fetch address +
// 32 attributes, each list followed by its validity word. 32 attributes is an assumption, not
// a cap enforced here (the attribute list is a guest-parsed vector).
static_assert(sizeof(Shader::Backend::Bindings) == 8,
              "the unaligned bindings write must match the aligned word");
constexpr size_t SpecKeyMaxBytes = 8 + 8 + Shader::NUM_BUFFERS * 16 + Shader::NUM_IMAGES * 16 +
                                   Shader::NUM_FMASKS * 8 + Shader::NUM_SAMPLERS * 8 + 5 * 8 + 8 +
                                   32 * 8;
static_assert(SpecKeyMaxBytes <= 4096, "the key scratch member must hold a whole key");
static_assert(Shader::NUM_BUFFERS <= 64 && Shader::NUM_IMAGES <= 64 && Shader::NUM_FMASKS <= 64 &&
                  Shader::NUM_SAMPLERS <= 64,
              "the per-section validity word holds one bit per descriptor");

// Copies src over dst and returns the OR of every differing word, so a slot
// compare and its refill are one pass. n is a multiple of 4.
SHAD_FORCE_INLINE u64 FoldWords(u8* __restrict dst, const u8* __restrict src, size_t n) noexcept {
    u64 diff = 0;
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        u64 a, b;
        std::memcpy(&a, src + i, 8);
        std::memcpy(&b, dst + i, 8);
        diff |= a ^ b;
        std::memcpy(dst + i, &a, 8);
    }
    if (i < n) {
        u32 a, b;
        std::memcpy(&a, src + i, 4);
        std::memcpy(&b, dst + i, 4);
        diff |= a ^ b;
        std::memcpy(dst + i, &a, 4);
    }
    return diff;
}

// Packs the canonical key; an invalid sharp contributes only its cleared
// validity bit, as the specialization skips it. The vertex attribute layout
// comes from a stored permutation's fetch data; returns 0 while none carries
// it, which sends the call to the full resolve.
// The fused form writes the key over the compare slot it is compared with
// and folds the differing-word OR into the same pass; buf is then a heap
// member, so it is declared free of aliases with the sharps it reads.
template <bool Fold>
size_t GatherSpecKeyImpl(const Shader::Info& info, const Program& program, u64 ri_fp_hash,
                         const Shader::Backend::Bindings& start, u8* __restrict buf, bool aligned,
                         u64* diff_out) noexcept {
    const auto& m = kSpecSharpMasks;
    size_t len = 0;
    [[maybe_unused]] u64 diff = 0;
    const auto put = [&](const void* p, size_t n) noexcept {
        if constexpr (Fold) {
            diff |= FoldWords(buf + len, static_cast<const u8*>(p), n);
        } else {
            std::memcpy(buf + len, p, n);
        }
        len += n;
    };
    if (aligned) {
        // Every key word starts on an 8-byte boundary, so the fold's loads
        // forward from the gather's stores.
        const u64 w0 = u64{start.unified} | (u64{start.buffer} << 32);
        put(&w0, sizeof(w0));
    } else {
        put(&start, sizeof(start));
    }
    put(&ri_fp_hash, sizeof(ri_fp_hash));
    u64 valid = 0;
    u32 n = 0;
    for (const auto& d : info.buffers) {
        u64 w0;
        u64 w1;
        if (d.sharp_fetch.direct) [[likely]] {
            // In place and word by word: a 16-byte copy into a temporary is
            // stored as one vector and reloaded as two scalars, and the upper
            // reload cannot forward from that store. The type bits are the
            // Valid() test GetSharp makes; its Null() carries no records, so
            // an invalid sharp keys as zero words on both paths.
            const u32* src = info.flat_ud + d.sharp_fetch.offsets[0];
            std::memcpy(&w0, src, sizeof(w0));
            std::memcpy(&w1, src + 2, sizeof(w1));
            if ((w1 >> 62) != 0) [[unlikely]] {
                w1 = 0;
            }
        } else if (d.sharp_fetch.load_mask == 0 && d.post_op == Shader::SharpFetchPostOp::None &&
                   (d.sharp_fetch.immediates[0] | d.sharp_fetch.immediates[1] |
                    d.sharp_fetch.immediates[2] | d.sharp_fetch.immediates[3]) == 0) {
            // No dword is loaded and none is set, so num_records is 0 whether
            // the sharp assembles as zero or as Null; keep is 0 and the words
            // fold as zero.
            ++sharp_gather_const_buffers;
            w0 = 0;
            w1 = 0;
        } else {
            ++sharp_gather_slow_buffers;
            const auto w = std::bit_cast<std::array<u64, 2>>(d.GetSharp(info));
            w0 = w[0];
            w1 = w[1];
        }
        const u64 keep = (w1 & 0xFFFFFFFFu) != 0 ? ~u64{0} : 0;
        valid |= (keep & 1) << n++;
        const std::array<u64, 2> w{w0 & m.buffer[0] & keep, w1 & m.buffer[1] & keep};
        put(&w, sizeof(w));
    }
    put(&valid, sizeof(valid));
    valid = 0;
    n = 0;
    AmdGpu::Image image_scratch{};
    for (const auto& d : info.images) {
        if (!d.sharp_fetch.direct) [[unlikely]] {
            ++sharp_gather_slow_reads;
        }
        const AmdGpu::Image& s = d.GetSharpRef(info, image_scratch);
        const u64 keep = s.base_address != 0 ? ~u64{0} : 0;
        valid |= (keep & 1) << n++;
        const auto iw = std::bit_cast<std::array<u64, 4>>(s);
        const std::array<u64, 2> w{iw[0] & m.image[0] & keep, iw[1] & m.image[1] & keep};
        put(&w, sizeof(w));
    }
    put(&valid, sizeof(valid));
    valid = 0;
    n = 0;
    for (const auto& d : info.fmasks) {
        const AmdGpu::Image s = d.GetSharp(info);
        const u64 keep = s.base_address != 0 ? ~u64{0} : 0;
        valid |= (keep & 1) << n++;
        const u64 w = std::bit_cast<std::array<u64, 4>>(s)[1] & m.fmask & keep;
        put(&w, sizeof(w));
    }
    put(&valid, sizeof(valid));
    valid = 0;
    n = 0;
    for (const auto& d : info.samplers) {
        u64 raw0;
        u64 raw1;
        if (d.sharp_fetch.direct) [[likely]] {
            const u32* src = info.flat_ud + d.sharp_fetch.offsets[0];
            std::memcpy(&raw0, src, sizeof(raw0));
            std::memcpy(&raw1, src + 2, sizeof(raw1));
        } else {
            const AmdGpu::Sampler s = d.GetSharp(info);
            raw0 = s.raw0;
            raw1 = s.raw1;
        }
        const u64 keep = (raw0 | raw1) != 0 ? ~u64{0} : 0;
        valid |= (keep & 1) << n++;
        const u64 w = raw0 & m.sampler & keep;
        put(&w, sizeof(w));
    }
    put(&valid, sizeof(valid));
    if (info.hw_stage == Shader::HwStage::Vertex && info.has_fetch_shader) {
        if (program.fetch_mask == 0) {
            if constexpr (Fold) {
                *diff_out = diff;
            }
            return 0;
        }
        const auto& fetch =
            program.modules[std::countr_zero(program.fetch_mask)].spec.fetch_shader_data;
        u64 fetch_addr = 0;
        std::memcpy(&fetch_addr, &info.user_data[info.fetch_shader_sgpr_base], sizeof(fetch_addr));
        put(&fetch_addr, sizeof(fetch_addr));
        valid = 0;
        n = 0;
        for (const auto& a : fetch.attributes) {
            const AmdGpu::Buffer s = a.GetSharp(info);
            const u64 keep = s.num_records != 0 ? ~u64{0} : 0;
            valid |= (keep & 1) << n++;
            const u64 w = std::bit_cast<std::array<u64, 2>>(s)[1] & m.attrib & keep;
            put(&w, sizeof(w));
        }
        put(&valid, sizeof(valid));
    }
    if constexpr (Fold) {
        *diff_out = diff;
    }
    return len;
}

SHAD_NO_INLINE size_t GatherSpecKey(const Shader::Info& info, const Program& program,
                                    u64 ri_fp_hash, const Shader::Backend::Bindings& start, u8* buf,
                                    bool aligned) noexcept {
    return GatherSpecKeyImpl<false>(info, program, ri_fp_hash, start, buf, aligned, nullptr);
}

// The slot compare and its refill in one pass.
SHAD_NO_INLINE u64 FoldKeyIntoSlot(u8* __restrict dst, const u8* __restrict src,
                                   size_t len) noexcept {
    return FoldWords(dst, src, len);
}

// One past the highest flat-buffer dword this sharp can read. A direct read takes N consecutive
// dwords from offsets[0]; otherwise Fetch reads the offsets[i] dwords (a SingleLoad run is exactly
// those) and bails on UNKNOWN.
template <typename Sf>
u32 SharpFetchTopDw(const Sf& sf) noexcept {
    if (sf.direct) {
        return u32{sf.offsets[0]} + static_cast<u32>(Sf::N);
    }
    u32 top = 0;
    for (u32 i = 0; i < Sf::N; ++i) {
        if (sf.offsets[i] == Shader::UNKNOWN_LOCATION) {
            continue;
        }
        const u32 end = u32{sf.offsets[i]} + 1;
        top = end > top ? end : top;
    }
    return top;
}

// One past the highest flat-buffer dword any descriptor section of the specialization key can
// read for this program. The passes place every offset inside the flat window by construction
// (flatten_extended_userdata_pass sets flattened_bufsize_dw from the last destination), but
// nothing asserts it, and the gather-input memo turns a stray read into a wrong permutation
// rather than a garbage key - so the memo only arms when this bound is inside the record.
u32 ComputeSharpTopDw(const Shader::Info& info) noexcept {
    u32 top = 0;
    const auto raise = [&](u32 v) noexcept { top = v > top ? v : top; };
    for (const auto& d : info.buffers) {
        raise(SharpFetchTopDw(d.sharp_fetch));
    }
    for (const auto& d : info.images) {
        raise(SharpFetchTopDw(d.sharp_fetch));
    }
    for (const auto& d : info.samplers) {
        raise(SharpFetchTopDw(d.sharp_fetch));
        // The aniso post-op reads one more dword of the paired T#.
        if (d.post_op == Shader::SharpFetchPostOp::DisableAnisoIfSingleLod &&
            d.post_op_tsharp_dw3_off != Shader::UNKNOWN_LOCATION) {
            raise(u32{d.post_op_tsharp_dw3_off} + 1);
        }
    }
    for (const auto& d : info.fmasks) {
        // ReadUdSharp<Image>: a whole 8-dword T# in place.
        raise(u32{d.sharp_idx} + static_cast<u32>(sizeof(AmdGpu::Image) / sizeof(u32)));
    }
    return top;
}

// Per-Program verdict, computed once: may the memo's record stand in for every flat-buffer byte
// the key's descriptor sections read? Also caps the recorded window at kGatherMemoDw so the
// probe's compare stays bounded while the logged dw= is still unknown.
bool GatherMemoWindowOk(Program& program, const Shader::Info& info, u32 flat_dw) noexcept {
    if (program.gim_window == 0) {
        const u32 top = ComputeSharpTopDw(info);
        program.gim_window = (top <= flat_dw && flat_dw <= kGatherMemoDw) ? 1 : 2;
    }
    return program.gim_window == 1;
}

// Address-independent specialization fingerprint over the per-draw spec inputs (runtime_info
// hash, binding start, every bound sharp) with base_address zeroed, so a pointer re-emit hashes
// identically. A superset of the spec identity: it can only over-discriminate, never wrongly
// reuse. Callers exclude HS/DS (their spec folds tess constant-buffer contents read from guest
// memory). ri_bytes_hash is the raw-byte hash of the stage's persistent RuntimeInfo member.
SHAD_NO_INLINE u64 ComputeSpecProxyFp(const Shader::Info& info,
                                      const Shader::Gcn::FetchShaderData& fetch_data,
                                      u64 ri_bytes_hash,
                                      const Shader::Backend::Bindings& start) noexcept {
    u64 h = 0x84222325cbf29ce4ULL;
    const auto mix = [&](u64 v) noexcept { h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2); };
    // Batched gather: one XXH3 over every sharp instead of one call per sharp.
    // Worst case: 12 B bindings + 40*16 + 64*32 + 8*32 + 16*16 sharps + VS attribute sharps.
    // 4096 covers it with headroom for 32 attrs.
    alignas(16) u8 buf[4096];
    size_t len = 0;
    const auto put = [&](const void* p, size_t n) noexcept {
        std::memcpy(buf + len, p, n);
        len += n;
    };
    const size_t attrib_bytes = (info.hw_stage == Shader::HwStage::Vertex && !fetch_data.Empty())
                                    ? fetch_data.attributes.size() * sizeof(AmdGpu::Buffer)
                                    : 0;
    const size_t needed = sizeof(start) + info.buffers.size() * sizeof(AmdGpu::Buffer) +
                          info.images.size() * sizeof(AmdGpu::Image) +
                          info.fmasks.size() * sizeof(AmdGpu::Image) +
                          info.samplers.size() * sizeof(AmdGpu::Sampler) + attrib_bytes;
    // Image/fmask validity IS base_address != 0, and the spec bitset branches
    // on it, so zeroing the address must not erase it: fold a per-sharp
    // validity bit or two T#s differing only in valid-vs-null alias to one fp
    // and a hit returns the wrong permutation. Buffer validity is num_records,
    // which stays in the hashed bytes.
    u64 vmask = 0;
    u32 vidx = 0;
    const auto mix_valid = [&](bool valid) noexcept {
        vmask |= static_cast<u64>(valid) << (vidx++ & 63);
    };
    if (needed <= sizeof(buf)) [[likely]] {
        put(&start, sizeof(start));
        for (const auto& d : info.buffers) {
            AmdGpu::Buffer s = d.GetSharp(info);
            s.base_address = 0;
            put(&s, sizeof(s));
        }
        for (const auto& d : info.images) {
            AmdGpu::Image s = d.GetSharp(info);
            mix_valid(s.base_address != 0);
            s.base_address = 0;
            put(&s, sizeof(s));
        }
        for (const auto& d : info.fmasks) {
            AmdGpu::Image s = d.GetSharp(info);
            mix_valid(s.base_address != 0);
            s.base_address = 0;
            put(&s, sizeof(s));
        }
        for (const auto& d : info.samplers) {
            AmdGpu::Sampler s = d.GetSharp(info);
            put(&s, sizeof(s));
        }
        // vs_attribs are specialized only for the Vertex stage (see StageSpecialization);
        // fold the vertex-buffer sharps that feed them.
        if (attrib_bytes != 0) {
            for (const auto& a : fetch_data.attributes) {
                AmdGpu::Buffer s = a.GetSharp(info);
                s.base_address = 0;
                put(&s, sizeof(s));
            }
        }
        mix(ri_bytes_hash);
        mix(vmask);
        mix(XXH3_64bits(buf, len));
        return h ? h : 1ULL;
    }
    // Per-sharp overflow fallback (an absurd attribute count); counts are Program-static, so
    // the chosen form stays consistent for this Program.
    mix(ri_bytes_hash);
    mix(XXH3_64bits(&start, sizeof(start)));
    for (const auto& d : info.buffers) {
        AmdGpu::Buffer s = d.GetSharp(info);
        s.base_address = 0;
        mix(XXH3_64bits(&s, sizeof(s)));
    }
    for (const auto& d : info.images) {
        AmdGpu::Image s = d.GetSharp(info);
        mix_valid(s.base_address != 0);
        s.base_address = 0;
        mix(XXH3_64bits(&s, sizeof(s)));
    }
    for (const auto& d : info.fmasks) {
        AmdGpu::Image s = d.GetSharp(info);
        mix_valid(s.base_address != 0);
        s.base_address = 0;
        mix(XXH3_64bits(&s, sizeof(s)));
    }
    for (const auto& d : info.samplers) {
        AmdGpu::Sampler s = d.GetSharp(info);
        mix(XXH3_64bits(&s, sizeof(s)));
    }
    if (info.hw_stage == Shader::HwStage::Vertex && !fetch_data.Empty()) {
        for (const auto& a : fetch_data.attributes) {
            AmdGpu::Buffer s = a.GetSharp(info);
            s.base_address = 0;
            mix(XXH3_64bits(&s, sizeof(s)));
        }
    }
    mix(vmask);
    return h ? h : 1ULL;
}

constexpr size_t MaxFreeShaderPools = 16;

// What a shader compile worker compiles a graphics pipeline from. The next draws republish the
// infos, runtime infos and modules and rewrite the user data the infos read their sharps from, so
// the worker builds from copies of all of them.
struct GraphicsPipelineJob {
    GraphicsPipelineKey key;
    u64 hash{};
    std::array<std::optional<Shader::Info>, MaxShaderStages> info_copies;
    std::array<std::array<u32, Shader::ShaderParams::NumShaderUserData>, MaxShaderStages>
        user_data{};
    std::array<const Shader::Info*, MaxShaderStages> infos{};
    std::array<const Shader::Info*, MaxShaderStages> live_infos{};
    std::array<Shader::RuntimeInfo, MaxShaderStages> runtime_infos{};
    std::array<vk::ShaderModule, MaxShaderStages> modules{};
    std::optional<Shader::Gcn::FetchShaderData> fetch_shader;
    // Without vertex input dynamic state the pipeline bakes in the vertex buffer formats.
    std::vector<AmdGpu::Buffer> vertex_sharps;
    std::promise<std::unique_ptr<GraphicsPipeline>> pipeline;
};

} // namespace

// A program the GPU thread translated, whose SPIR-V a shader compile worker emits. The next draws
// rewrite the user data registers and the guest memory they point to, so the info reads a copy of
// the registers and the emission takes the vertex inputs read at translation.
struct ShaderCompileResult {
    std::array<u32, Shader::ShaderParams::NumShaderUserData> user_data{};
    Shader::Info info;
    Shader::RuntimeInfo runtime_info{};
    Shader::Backend::Bindings bindings{};
    Shader::StageSpecialization spec{};
    Shader::Gcn::FetchShaderData fetch_shader{};
    std::vector<AmdGpu::Buffer> vertex_sharps;
    std::unique_ptr<Shader::Pools> pools;
    std::optional<Shader::IR::Program> ir_program;
    std::promise<void> done;
    std::future<void> completion;
    vk::ShaderModule module{};
    size_t perm_idx{};
    bool initial{};
    // Kept for the shader collection only.
    bool collect{};
    std::vector<u32> code;
    std::vector<u32> spv;
    std::optional<std::vector<u32>> patch;
    bool is_patched{};
};

constexpr static auto SpirvVersion1_6 = 0x00010600U;

constexpr static std::array DescriptorHeapSizes = {
    vk::DescriptorPoolSize{vk::DescriptorType::eUniformBuffer, 512},
    vk::DescriptorPoolSize{vk::DescriptorType::eStorageBuffer, 8192},
    vk::DescriptorPoolSize{vk::DescriptorType::eSampledImage, 8192},
    vk::DescriptorPoolSize{vk::DescriptorType::eStorageImage, 1024},
    vk::DescriptorPoolSize{vk::DescriptorType::eSampler, 1024},
};

static u32 MapOutputs(std::span<Shader::OutputMap, 3> outputs, const AmdGpu::VsOutputControl& ctl) {
    u32 num_outputs = 0;

    if (ctl.vs_out_misc_enable) {
        auto& misc_vec = outputs[num_outputs++];
        misc_vec[0] = ctl.use_vtx_point_size ? Output::PointSize : Output::None;
        misc_vec[1] = ctl.use_vtx_edge_flag
                          ? Output::EdgeFlag
                          : (ctl.use_vtx_gs_cut_flag ? Output::GsCutFlag : Output::None);
        misc_vec[2] =
            ctl.use_vtx_kill_flag
                ? Output::KillFlag
                : (ctl.use_vtx_render_target_idx ? Output::RenderTargetIndex : Output::None);
        misc_vec[3] = ctl.use_vtx_viewport_idx ? Output::ViewportIndex : Output::None;
    }

    if (ctl.vs_out_ccdist0_enable) {
        auto& ccdist0 = outputs[num_outputs++];
        ccdist0[0] = ctl.IsClipDistEnabled(0)
                         ? Output::ClipDist0
                         : (ctl.IsCullDistEnabled(0) ? Output::CullDist0 : Output::None);
        ccdist0[1] = ctl.IsClipDistEnabled(1)
                         ? Output::ClipDist1
                         : (ctl.IsCullDistEnabled(1) ? Output::CullDist1 : Output::None);
        ccdist0[2] = ctl.IsClipDistEnabled(2)
                         ? Output::ClipDist2
                         : (ctl.IsCullDistEnabled(2) ? Output::CullDist2 : Output::None);
        ccdist0[3] = ctl.IsClipDistEnabled(3)
                         ? Output::ClipDist3
                         : (ctl.IsCullDistEnabled(3) ? Output::CullDist3 : Output::None);
    }

    if (ctl.vs_out_ccdist1_enable) {
        auto& ccdist1 = outputs[num_outputs++];
        ccdist1[0] = ctl.IsClipDistEnabled(4)
                         ? Output::ClipDist4
                         : (ctl.IsCullDistEnabled(4) ? Output::CullDist4 : Output::None);
        ccdist1[1] = ctl.IsClipDistEnabled(5)
                         ? Output::ClipDist5
                         : (ctl.IsCullDistEnabled(5) ? Output::CullDist5 : Output::None);
        ccdist1[2] = ctl.IsClipDistEnabled(6)
                         ? Output::ClipDist6
                         : (ctl.IsCullDistEnabled(6) ? Output::CullDist6 : Output::None);
        ccdist1[3] = ctl.IsClipDistEnabled(7)
                         ? Output::ClipDist7
                         : (ctl.IsCullDistEnabled(7) ? Output::CullDist7 : Output::None);
    }

    return num_outputs;
}

const Shader::RuntimeInfo& PipelineCache::BuildRuntimeInfo(HwStage stage, SwStage l_stage) {
    auto& info = runtime_infos[u32(l_stage)];
    const auto& regs = liverpool->regs;
    const auto BuildCommon = [&](const auto& program) {
        info.props.fp_denorm_mode32 = program.settings.fp_denorm_mode32;
        info.props.fp_denorm_mode16_64 = program.settings.fp_denorm_mode64;
        info.props.fp_round_mode32 = program.settings.fp_round_mode32;
        info.props.fp_round_mode16_64 = program.settings.fp_round_mode64;
        info.props.num_allocated_vgprs = program.NumVgprs();
        info.props.num_user_data = program.settings.num_user_regs;
        info.props.num_input_vgprs = program.settings.vgpr_comp_cnt;
        info.props.dx10_clamp = program.settings.dx10_clamp;
    };
    info.Initialize(stage, l_stage);
    switch (stage) {
    case HwStage::Local: {
        BuildCommon(regs.ls_program);
        Shader::TessellationDataConstantBuffer tess_constants{};
        const auto* hull_info = infos[u32(SwStage::TessellationControl)];
        hull_info->ReadTessConstantBuffer(tess_constants);
        info.hw.ls.ls_stride = tess_constants.ls_stride;
        break;
    }
    case HwStage::Hull:
        BuildCommon(regs.hs_program);
        break;
    case HwStage::Export:
        BuildCommon(regs.es_program);
        info.hw.es.vertex_data_size = regs.vgt_esgs_ring_itemsize;
        break;
    case HwStage::Geometry: {
        BuildCommon(regs.gs_program);
        info.hw.gs.num_outputs = MapOutputs(info.hw.gs.outputs, regs.vs_output_control);
        info.hw.gs.output_vertices = regs.vgt_gs_max_vert_out;
        info.hw.gs.num_invocations =
            regs.vgt_gs_instance_cnt.IsEnabled() ? regs.vgt_gs_instance_cnt.count : 1;
        if (regs.stage_enable.raw == AmdGpu::ShaderStageEnable::LsHsEsGs) {
            info.hw.gs.in_primitive = [&]() {
                switch (regs.tess_config.topology) {
                case AmdGpu::TessellationTopology::Point:
                    return AmdGpu::PrimitiveType::PointList;
                case AmdGpu::TessellationTopology::Line:
                    return AmdGpu::PrimitiveType::LineList;
                case AmdGpu::TessellationTopology::TriangleCw:
                case AmdGpu::TessellationTopology::TriangleCcw:
                    return AmdGpu::PrimitiveType::TriangleList;
                default:
                    UNREACHABLE();
                }
            }();
        } else {
            info.hw.gs.in_primitive = regs.primitive_type;
        }
        for (u32 stream_id = 0; stream_id < Shader::GsMaxOutputStreams; ++stream_id) {
            info.hw.gs.out_primitive[stream_id] =
                regs.vgt_gs_out_prim_type.GetPrimitiveType(stream_id);
        }
        info.hw.gs.in_vertex_data_size = regs.vgt_esgs_ring_itemsize;
        info.hw.gs.out_vertex_data_size = regs.vgt_gs_vert_itemsize[0];
        info.hw.gs.mode = regs.vgt_gs_mode.mode;
        const auto params_vc = AmdGpu::GetParams(regs.vs_program);
        info.hw.gs.vs_copy = params_vc.code;
        info.hw.gs.vs_copy_hash = params_vc.hash;
        DumpShader(info.hw.gs.vs_copy, info.hw.gs.vs_copy_hash, Shader::HwStage::Vertex, 0,
                   "copy.bin");
        break;
    }
    case HwStage::Vertex: {
        BuildCommon(regs.vs_program);
        info.hw.vs.user_clip_plane_mask = regs.clipper_control.user_clip_plane_enable;
        info.hw.vs.num_outputs = MapOutputs(info.hw.vs.outputs, regs.vs_output_control);
        info.hw.vs.emulate_depth_negative_one_to_one =
            !instance.IsDepthClipControlSupported() &&
            regs.clipper_control.clip_space == AmdGpu::ClipSpace::MinusWToW;
        info.hw.vs.clip_disable = regs.IsClipDisabled();
        break;
    }
    case HwStage::Fragment: {
        BuildCommon(regs.ps_program);
        info.hw.fs.en_flags = regs.ps_input_ena;
        info.hw.fs.addr_flags = regs.ps_input_addr;
        info.hw.fs.num_inputs = regs.num_interp;
        info.hw.fs.front_face_all_bits = regs.barycentric_control.front_face_all_bits;
        info.hw.fs.depth_before_shader = regs.depth_shader_control.depth_before_shader;
        info.hw.fs.num_samples =
            regs.ps_input_addr.sample_coverage_ena && regs.ps_input_ena.sample_coverage_ena
                ? regs.aa_config.NumSamples()
                : 1;
        info.hw.fs.z_export_format = regs.z_export_format;
        u8 stencil_ref_export_enable = regs.depth_shader_control.stencil_op_val_export_enable |
                                       regs.depth_shader_control.stencil_test_val_export_enable;
        info.hw.fs.mrtz_mask = regs.depth_shader_control.z_export_enable |
                               (stencil_ref_export_enable << 1) |
                               (regs.depth_shader_control.mask_export_enable << 2) |
                               (regs.depth_shader_control.coverage_to_mask_enable << 3);
        const u32 sample_bits = (1u << (1u << regs.aa_config.msaa_num_samples)) - 1u;
        std::array<u16, 4> aa_mask;
        for (u32 pixel = 0; pixel < 4; ++pixel) {
            aa_mask[pixel] = regs.aa_mask.pixel[pixel] & sample_bits;
        }
        info.hw.fs.aa_mask_per_pixel =
            !std::ranges::all_of(aa_mask, [&](u16 mask) { return mask == aa_mask[0]; });
        if (info.hw.fs.aa_mask_per_pixel) {
            info.hw.fs.aa_mask = aa_mask;
        }
        const auto mrt0_export_format = regs.color_export_format.GetFormat(0);
        const bool mrt0_alpha = mrt0_export_format >= AmdGpu::ShaderExportFormat::AR_32 &&
                                mrt0_export_format <= AmdGpu::ShaderExportFormat::ABGR_32;
        info.hw.fs.alpha_to_mask_enable =
            regs.alpha_to_mask.enable && !regs.depth_shader_control.alpha_to_mask_disable &&
            mrt0_alpha &&
            (regs.color_shader_mask.GetMask(0) & AmdGpu::ColorBufferMask::ComponentA) != 0;
        info.hw.fs.coverage_to_mask_enable = regs.depth_shader_control.coverage_to_mask_enable;
        if (info.hw.fs.alpha_to_mask_enable || info.hw.fs.coverage_to_mask_enable ||
            regs.depth_shader_control.mask_export_enable) {
            info.hw.fs.msaa_num_samples = regs.aa_config.msaa_num_samples;
        }
        if (regs.depth_shader_control.mask_export_enable) {
            info.hw.fs.mask_export_num_samples = regs.depth_eqaa.mask_export_num_samples;
        }
        if (info.hw.fs.alpha_to_mask_enable || info.hw.fs.coverage_to_mask_enable) {
            info.hw.fs.alpha_to_mask_num_samples =
                std::min<u32>(regs.depth_eqaa.alpha_to_mask_num_samples, 4);
            info.hw.fs.alpha_to_mask_eqaa_disable = regs.depth_eqaa.alpha_to_mask_eqaa_disable;
            u32 offsets = 0;
            for (u32 pixel = 0; pixel < 4; ++pixel) {
                offsets |= regs.alpha_to_mask.Offset(pixel) << (3 * pixel);
            }
            info.hw.fs.alpha_to_mask_offsets = offsets;
            info.hw.fs.mrt0_export_format = mrt0_export_format;
        }
        const auto& cb0_blend = regs.blend_control[0];
        if (cb0_blend.enable) {
            info.hw.fs.dual_source_blending =
                LiverpoolToVK::IsDualSourceBlendFactor(cb0_blend.color_dst_factor) ||
                LiverpoolToVK::IsDualSourceBlendFactor(cb0_blend.color_src_factor);
            if (cb0_blend.separate_alpha_blend) {
                info.hw.fs.dual_source_blending |=
                    LiverpoolToVK::IsDualSourceBlendFactor(cb0_blend.alpha_dst_factor) ||
                    LiverpoolToVK::IsDualSourceBlendFactor(cb0_blend.alpha_src_factor);
            }
        } else {
            info.hw.fs.dual_source_blending = false;
        }
        const auto& ps_inputs = regs.ps_inputs;
        for (u32 i = 0; i < regs.num_interp; i++) {
            info.hw.fs.inputs[i] = {
                .param_index = u16(ps_inputs[i].input_offset),
                .is_default = u16(ps_inputs[i].use_default),
                .is_flat = u16(ps_inputs[i].flat_shade),
                .default_value = u16(ps_inputs[i].default_value),
            };
        }
        for (u32 i = 0; i < Shader::MaxColorBuffers; i++) {
            const auto& col_buf = regs.color_buffers[i];
            const auto data_format = col_buf.GetDataFmt();
            const auto num_format = col_buf.GetNumberFmt();
            // Metal seems to have an issue where 8-bit unorm/snorm/sRGB outputs to render target
            // need a bias applied to round correctly; detect and set the flag for that here.
            const auto needs_unorm_fixup = profile.needs_unorm_fixup &&
                                           (num_format == AmdGpu::NumberFormat::Unorm ||
                                            num_format == AmdGpu::NumberFormat::Snorm ||
                                            num_format == AmdGpu::NumberFormat::Srgb) &&
                                           (data_format == AmdGpu::DataFormat::Format8 ||
                                            data_format == AmdGpu::DataFormat::Format8_8 ||
                                            data_format == AmdGpu::DataFormat::Format8_8_8_8);
            info.hw.fs.color_buffers[i] = Shader::PsColorBuffer{
                .swizzle = col_buf.Swizzle().raw,
                .num_class = u16(AmdGpu::GetNumberClass(num_format)),
                .num_conversion = u16(col_buf.GetNumberConversion()),
                .export_format = u16(regs.color_export_format.GetFormat(i)),
                .blend_self_scale =
                    !col_buf.info.blend_bypass && regs.blend_control[i].NeedsSelfScale(),
                .needs_unorm_fixup = needs_unorm_fixup,
            };
        }
        // Lowered user clip planes ride the same emulation path as guest-exported distances, so
        // the fragment side arms whenever the hardware vertex stage lowers them, keeping its input
        // locations in sync with the shifted vertex outputs.
        const bool lowers_user_clip_planes =
            regs.clipper_control.user_clip_plane_enable &&
            !regs.stage_enable.IsStageEnabled(static_cast<u32>(HwStage::Geometry));
        info.hw.fs.clip_distance_emulation =
            ((regs.vs_output_control.clip_distance_enable &&
              !regs.stage_enable.IsStageEnabled(static_cast<u32>(HwStage::Local))) ||
             lowers_user_clip_planes) &&
            profile.needs_clip_distance_emulation;
        break;
    }
    case HwStage::Compute: {
        const auto& cs_pgm = liverpool->GetCsRegs();
        info.props.num_user_data = cs_pgm.settings.num_user_regs;
        info.props.num_allocated_vgprs = cs_pgm.settings.num_vgprs * 4;
        info.props.fp_denorm_mode32 = cs_pgm.settings.fp_denorm_mode32;
        info.props.fp_denorm_mode16_64 = cs_pgm.settings.fp_denorm_mode64;
        info.props.fp_round_mode32 = cs_pgm.settings.fp_round_mode32;
        info.props.fp_round_mode16_64 = cs_pgm.settings.fp_round_mode64;
        info.props.dx10_clamp = cs_pgm.settings.dx10_clamp;
        info.hw.cs.workgroup_size = {cs_pgm.num_thread_x.full, cs_pgm.num_thread_y.full,
                                     cs_pgm.num_thread_z.full};
        info.hw.cs.tgid_enable = {cs_pgm.IsTgidEnabled(0), cs_pgm.IsTgidEnabled(1),
                                  cs_pgm.IsTgidEnabled(2)};
        info.hw.cs.tg_size_en = cs_pgm.settings.tg_size_enable;
        info.hw.cs.shared_memory_size = cs_pgm.SharedMemSize();
        break;
    }
    default:
        break;
    }
    switch (l_stage) {
    case SwStage::Vertex:
        info.sw.vs.step_rate_0 = regs.vgt_instance_step_rate_0;
        info.sw.vs.step_rate_1 = regs.vgt_instance_step_rate_1;
        info.sw.vs.vertex_sgpr_offset = draw_indirect_params.vertex_sgpr_offset;
        info.sw.vs.instance_sgpr_offset = draw_indirect_params.instance_sgpr_offset;
        info.sw.vs.is_indirect = draw_indirect_params.is_indirect;
        info.sw.vs.tess_emulated_primitive =
            regs.primitive_type == AmdGpu::PrimitiveType::RectList ||
            regs.primitive_type == AmdGpu::PrimitiveType::QuadList;
        break;
    case SwStage::TessellationControl: {
        info.sw.tcs.num_input_control_points = regs.ls_hs_config.hs_input_control_points;
        info.sw.tcs.num_threads = regs.ls_hs_config.hs_output_control_points;
        info.sw.tcs.tess_type = regs.tess_config.type;
        info.sw.tcs.offchip_lds_enable = regs.hs_program.settings.oc_lds_en;
        break;
    }
    case SwStage::TessellationEval: {
        info.sw.tes.tess_type = regs.tess_config.type;
        info.sw.tes.tess_topology = regs.tess_config.topology;
        info.sw.tes.tess_partitioning = regs.tess_config.partitioning;
        break;
    }
    default:
        break;
    }
    return info;
}

// The words each memoized arm of BuildRuntimeInfo reads: the program settings
// first so a program switch fails at word 0, the color buffers and the
// interpolant table last. Every other arm reads guest memory or code.
template <bool Fuse>
SHAD_NO_INLINE u32 PipelineCache::SnapshotRuntimeInputs(HwStage stage, u32* __restrict out,
                                                        const u32* __restrict cmp,
                                                        u64* diff) const {
    const auto& regs = liverpool->regs;
    u32 n = 0;
    // Two accumulators: a single OR chain over up to 67 words is a latency
    // chain the core cannot overlap. Words are read from the source through
    // memcpy, never through an aliasing pointer, so padding reaches the entry
    // exactly as the block copy wrote it.
    [[maybe_unused]] u64 d0 = 0;
    [[maybe_unused]] u64 d1 = 0;
    const auto fold = [&]([[maybe_unused]] const void* src, [[maybe_unused]] u32 words) {
        if constexpr (Fuse) {
            const u8* p = static_cast<const u8*>(src);
            const u32* c = cmp + n;
            u32 i = 0;
            for (; i + 2 <= words; i += 2) {
                u64 x, y;
                std::memcpy(&x, p + i * sizeof(u32), sizeof(x));
                std::memcpy(&y, c + i, sizeof(y));
                if (i & 2) {
                    d1 |= x ^ y;
                } else {
                    d0 |= x ^ y;
                }
            }
            if (i < words) {
                u32 x, y;
                std::memcpy(&x, p + i * sizeof(u32), sizeof(x));
                std::memcpy(&y, c + i, sizeof(y));
                d0 |= u64{x ^ y};
            }
        }
    };
    const auto put_words = [&](const void* src, u32 words) {
        std::memcpy(out + n, src, words * sizeof(u32));
        fold(src, words);
        n += words;
    };
    const auto put = [&](const auto& v) {
        static_assert(sizeof(v) % sizeof(u32) == 0);
        put_words(&v, static_cast<u32>(sizeof(v) / sizeof(u32)));
    };
    switch (stage) {
    case HwStage::Vertex:
        put(regs.vs_program.settings);
        put(regs.clipper_control);
        put(regs.vgt_instance_step_rate_0);
        put(regs.vgt_instance_step_rate_1);
        put(regs.vs_output_control);
        put(regs.primitive_type);
        put(regs.tess_config);
        put(indirect_key_);
        break;
    case HwStage::Fragment: {
        put(regs.ps_program.settings);
        put(regs.ps_input_ena);
        put(regs.ps_input_addr);
        put(regs.barycentric_control);
        put(regs.aa_config);
        const u32 num_interp = regs.num_interp;
        put(num_interp);
        put(regs.z_export_format);
        put(regs.depth_shader_control);
        put(regs.depth_eqaa);
        put(regs.alpha_to_mask);
        put(regs.aa_mask);
        put(regs.color_export_format);
        put(regs.color_shader_mask);
        put(regs.blend_control);
        put(regs.clipper_control);
        put(regs.stage_enable);
        put(regs.vs_output_control);
        for (const auto& col_buf : regs.color_buffers) {
            put(col_buf.info.raw);
        }
        const u32 count = std::min<u32>(num_interp, static_cast<u32>(regs.ps_inputs.size()));
        put_words(regs.ps_inputs.data(), count);
        break;
    }
    case HwStage::Compute: {
        const auto& cs = liverpool->GetCsRegs();
        put(cs.settings);
        put(cs.num_thread_x);
        put(cs.num_thread_y);
        put(cs.num_thread_z);
        break;
    }
    default:
        break;
    }
    ASSERT(n <= kRuntimeInputWords);
    if constexpr (Fuse) {
        *diff = d0 | d1;
    }
    return n;
}

bool PipelineCache::MemoRuntimeInfo(HwStage stage, SwStage l_stage, RuntimeInfoStamp& slot) {
    std::array<u32, kRuntimeInputWords> words;
    const u32 l = static_cast<u32>(l_stage);
    auto& entries = ri_memo[l];
    RuntimeInputMemo*& last = ri_memo_last[l];
    // The fused form compares against the candidate while it snapshots. Two
    // entries never hold the same words (a miss writes the non-last entry and
    // a miss means neither matched), so probing the candidate first cannot
    // change which entry is selected; the scan below only skips it.
    RuntimeInputMemo* const cand = last ? last : &entries[0];
    u64 diff = 0;
    const u32 n = ri_memo_fused_cmp
                      ? SnapshotRuntimeInputs<true>(stage, words.data(), cand->words.data(), &diff)
                      : SnapshotRuntimeInputs<false>(stage, words.data(), nullptr, nullptr);
    if (n == 0) {
        return false;
    }
    const bool fused_hit = ri_memo_fused_cmp && cand->used && cand->n_words == n && diff == 0;
    if (ri_memo_fused_cmp) {
        rimemo_fused += fused_hit;
        rimemo_scan += !fused_hit;
    }
    RuntimeInputMemo* hit = fused_hit ? cand : nullptr;
    if (!hit) {
        for (auto& e : entries) {
            if ((ri_memo_fused_cmp && &e == cand) || !e.used || e.n_words != n ||
                std::memcmp(e.words.data(), words.data(), n * sizeof(u32)) != 0) {
                continue;
            }
            hit = &e;
            break;
        }
    }
    if (hit) {
        auto& e = *hit;
        if (&e != last) {
            // The full struct, inactive union tail included: the rebuild's
            // memset zeroes it, so the copy reproduces the rebuilt bytes.
            std::memcpy(&runtime_infos[l], &e.ri, sizeof(Shader::RuntimeInfo));
            last = &e;
            ++rimemo_restores;
        }
        slot.ri_fp_hash = e.ri_fp_hash;
        slot.hash_valid = e.hash_valid;
        ++rimemo_hits;
        if (ri_memo_validate) {
            ValidateRuntimeInfoMemo(stage, l_stage, e, slot);
        }
        return true;
    }
    BuildRuntimeInfo(stage, l_stage);
    RuntimeInputMemo& e = &entries[0] == last ? entries[1] : entries[0];
    e.n_words = static_cast<u8>(n);
    std::memcpy(e.words.data(), words.data(), n * sizeof(u32));
    std::memcpy(&e.ri, &runtime_infos[l], sizeof(Shader::RuntimeInfo));
    e.used = true;
    e.hash_valid = false;
    last = &e;
    slot.hash_valid = false;
    ++rimemo_misses;
    return true;
}

SHAD_NO_INLINE void PipelineCache::ValidateRuntimeInfoMemo(HwStage stage, SwStage l_stage,
                                                           RuntimeInputMemo& e,
                                                           RuntimeInfoStamp& slot) {
    const u32 l = static_cast<u32>(l_stage);
    Shader::RuntimeInfo memoized{};
    std::memcpy(&memoized, &runtime_infos[l], sizeof(memoized));
    BuildRuntimeInfo(stage, l_stage);
    if (RuntimeInfoProxyHash(memoized) != RuntimeInfoProxyHash(runtime_infos[l])) {
        ++rimemo_vmiss;
        LOG_ERROR(Render_Vulkan, "memoized runtime info for stage {} differs from a rebuild",
                  static_cast<u32>(stage));
        std::memcpy(&e.ri, &runtime_infos[l], sizeof(Shader::RuntimeInfo));
        e.hash_valid = false;
        slot.hash_valid = false;
    }
}

PipelineCache::PipelineCache(const Instance& instance_, Scheduler& scheduler_,
                             AmdGpu::Liverpool* liverpool_, u32 sparse_page_shift)
    : instance{instance_}, scheduler{scheduler_}, liverpool{liverpool_},
      desc_heap{instance, scheduler.GetWorkSemaphore(), DescriptorHeapSizes}, layouts{instance} {
    const auto& vk12_props = instance.GetVk12Properties();
    profile = Shader::Profile{
        .max_viewport_width = instance.GetMaxViewportWidth(),
        .max_viewport_height = instance.GetMaxViewportHeight(),
        .max_shared_memory_size = instance.MaxComputeSharedMemorySize(),
        .supported_spirv = SpirvVersion1_6,
        .subgroup_size = instance.SubgroupSize(),
        .sparse_page_shift = sparse_page_shift,
        .support_int8 = instance.IsShaderInt8Supported(),
        .support_int16 = instance.IsShaderInt16Supported(),
        .support_int64 = instance.IsShaderInt64Supported(),
        .support_float16 = instance.IsShaderFloat16Supported(),
        .support_float64 = instance.IsShaderFloat64Supported(),
        .supports_denorm_behavior_independence =
            vk12_props.denormBehaviorIndependence != vk::ShaderFloatControlsIndependence::eNone,
        .supports_rounding_mode_independence =
            vk12_props.roundingModeIndependence != vk::ShaderFloatControlsIndependence::eNone,
        .support_fp16_denorm_preserve = bool(vk12_props.shaderDenormPreserveFloat16),
        .support_fp16_denorm_flush = bool(vk12_props.shaderDenormFlushToZeroFloat16),
        .support_fp16_round_to_zero = bool(vk12_props.shaderRoundingModeRTZFloat16),
        .support_fp32_denorm_preserve = bool(vk12_props.shaderDenormPreserveFloat32),
        .support_fp32_denorm_flush = bool(vk12_props.shaderDenormFlushToZeroFloat32),
        .support_fp32_round_to_zero = bool(vk12_props.shaderRoundingModeRTZFloat32),
        .support_fp64_denorm_preserve = bool(vk12_props.shaderDenormPreserveFloat64),
        .support_fp64_denorm_flush = bool(vk12_props.shaderDenormFlushToZeroFloat64),
        .support_fp64_round_to_zero = bool(vk12_props.shaderRoundingModeRTZFloat64),
        .support_fp16_signed_zero_inf_nan_preserve =
            bool(vk12_props.shaderSignedZeroInfNanPreserveFloat16),
        .support_fp32_signed_zero_inf_nan_preserve =
            bool(vk12_props.shaderSignedZeroInfNanPreserveFloat32),
        .support_fp64_signed_zero_inf_nan_preserve =
            bool(vk12_props.shaderSignedZeroInfNanPreserveFloat64),
        .supports_image_load_store_lod = instance_.IsImageLoadStoreLodSupported(),
        .supports_native_cube_calc = instance_.IsAmdGcnShaderSupported(),
        .supports_trinary_minmax = instance_.IsAmdShaderTrinaryMinMaxSupported(),
        .supports_buffer_fp32_atomic_min_max =
            instance_.IsShaderAtomicFloatBuffer32MinMaxSupported(),
        .supports_image_fp32_atomic_min_max = instance_.IsShaderAtomicFloatImage32MinMaxSupported(),
        .supports_shared_fp32_atomic_min_max =
            instance_.IsShaderAtomicFloatShared32MinMaxSupported(),
        .supports_buffer_int64_atomics = instance_.IsBufferInt64AtomicsSupported(),
        .supports_shared_int64_atomics = instance_.IsSharedInt64AtomicsSupported(),
        .supports_workgroup_explicit_memory_layout =
            instance_.IsWorkgroupMemoryExplicitLayoutSupported(),
        .supports_amd_shader_explicit_vertex_parameter =
            instance_.IsAmdShaderExplicitVertexParameterSupported(),
        .supports_fragment_shader_barycentric = instance_.IsFragmentShaderBarycentricSupported(),
        .supports_shader_subgroup_clock = instance_.IsShaderSubgroupClockSupported(),
        .needs_manual_interpolation = instance.IsFragmentShaderBarycentricSupported() &&
                                      instance.GetDriverID() == vk::DriverId::eNvidiaProprietary,
        .needs_lds_barriers = instance.GetDriverID() == vk::DriverId::eNvidiaProprietary ||
                              instance.GetDriverID() == vk::DriverId::eMesaKosmickrisp,
        .needs_buffer_offsets = instance.StorageMinAlignment() > 4,
        .needs_unorm_fixup = instance.GetDriverID() == vk::DriverId::eMesaKosmickrisp,
        .needs_clip_distance_emulation = instance.GetDriverID() == vk::DriverId::eNvidiaProprietary,
        .supports_shader_stencil_export = instance_.IsShaderStencilExportSupported(),
        .fast_shader_math = EmulatorSettings.IsFastShaderMath(),
        .support_bda = instance_.IsBufferDeviceAddressSupported(),
    };
    spec_mru_perm_probe = EmulatorSettings.IsSpecMruPermProbe();
    // The stamp arms once at Liverpool construction; a runtime-enabled
    // skipcache mode would leave it frozen, so the gate latches the BOOT
    // stamp state, never Framework::Active().
    ri_stamp_gate = EmulatorSettings.IsRuntimeInfoStampGate() && liverpool->IsGfxStampActive();
    ri_input_memo = EmulatorSettings.IsRuntimeInfoInputMemo();
    ri_memo_fused_cmp = ri_input_memo && EmulatorSettings.IsRiMemoFusedCmp();
    const bool validate_only =
        Skipcache::Framework::Instance().ActiveMode() == Skipcache::Mode::ValidateOnly;
    ri_memo_validate = ri_input_memo && validate_only;
    // The reuse copies the previous key back before the stage resolve, so the
    // vertex-format arm (which appends per attribute) must be dynamic, and the
    // Fragment runtime-info slot must be stamp-gated (see ReuseGraphicsKey).
    if (EmulatorSettings.IsPipelineKeyStampReuse()) {
        key_stamp_reuse = ri_stamp_gate && instance.IsVertexInputDynamicState();
        key_reuse_validate = validate_only;
        if (!key_stamp_reuse) {
            LOG_WARNING(Render_Vulkan, "pipeline key stamp reuse needs runtime_info_stamp_gate "
                                       "and dynamic vertex input; the lookup runs unchanged");
        }
    }
    const auto latch = [](bool want, bool ok, bool& out) {
        out = want && ok;
        return want && !ok;
    };
    if (latch(EmulatorSettings.IsKeyReuseHashDiff(), key_stamp_reuse, key_reuse_hash_diff)) {
        LOG_WARNING(Render_Vulkan, "the stage hash accumulator needs pipeline_key_stamp_reuse; "
                                   "the compare runs unchanged");
    }
    // Latched before WarmUp so deserialized permutations get signatures computed.
    spec_fp_cache = EmulatorSettings.IsSpecFpCache();
    shader_params_memo = EmulatorSettings.IsShaderParamsMemo();
    if (const u32 want = EmulatorSettings.GetShaderParamsMemoEntries(); want != 0) {
        if (!shader_params_memo) {
            LOG_WARNING(
                Render_Vulkan,
                "the binary info table needs shader_params_memo; the search runs unchanged");
        } else {
            const u32 n = std::bit_ceil(std::min(want, 4096u));
            identity_table.resize(n);
            identity_table_mask = n - 1;
        }
    }
    if (const u32 canonical = EmulatorSettings.GetSpecFpCanonical(); canonical != 0) {
        if (canonical > 2) {
            LOG_WARNING(Render_Vulkan,
                        "spec_fp_canonical {} is out of range; the tier runs unchanged", canonical);
        } else if (!spec_fp_cache) {
            LOG_WARNING(Render_Vulkan, "canonical specialization fingerprint needs spec_fp_cache; "
                                       "the tier runs unchanged");
        } else {
            spec_fp_canonical = static_cast<u8>(canonical);
            spec_fp_validate = validate_only;
        }
    }
    if (latch(EmulatorSettings.IsSpecFpSlotInplace(), spec_fp_canonical == 2,
              spec_fp_slot_inplace)) {
        LOG_WARNING(Render_Vulkan, "in-place specialization slot needs spec_fp_canonical 2; "
                                   "the slot compare runs unchanged");
    }
    if (latch(EmulatorSettings.IsSpecFpFront(), spec_fp_canonical != 0, spec_fp_front)) {
        LOG_WARNING(Render_Vulkan, "specialization fingerprint front needs spec_fp_canonical; "
                                   "the tier runs unchanged");
    }
    if (const u32 fast = EmulatorSettings.GetSpecKeyFast(); fast != 0) {
        if (spec_fp_canonical == 0) {
            LOG_WARNING(Render_Vulkan,
                        "spec_key_fast needs spec_fp_canonical; the key runs unchanged");
        } else {
            spec_key_align = true;
            slot_prefetch = fast >= 2 && spec_fp_canonical == 2;
        }
    }
    if (latch(EmulatorSettings.IsSpecKeyFused(),
              spec_fp_canonical == 2 && spec_fp_slot_inplace && spec_key_align, spec_key_fused)) {
        LOG_WARNING(Render_Vulkan, "the fused specialization key needs spec_fp_canonical 2, "
                                   "spec_fp_slot_inplace and spec_key_fast; the key is built "
                                   "in two passes");
    }
    if (EmulatorSettings.IsGatherInputMemo()) {
        if (!spec_key_fused) {
            LOG_WARNING(Render_Vulkan, "gather_input_memo needs the fused specialization key; the "
                                       "gather runs on every call");
        } else if (spec_fp_validate) {
            // A memoized hit has no gathered key for ValidateSpecHit to check, so the verify arm
            // would stop covering exactly the hits the memo introduces.
            LOG_WARNING(Render_Vulkan, "gather_input_memo is disabled while spec_fp_validate is "
                                       "on; the verify arm rebuilds every hit");
        } else {
            gather_input_memo = true;
        }
    }
    share_layouts = EmulatorSettings.IsDescLayoutShare();
    async_shader_recompiling = EmulatorSettings.IsAsyncShaderRecompiling();
    sync_budget =
        std::chrono::milliseconds{std::clamp(EmulatorSettings.GetPipelineSyncBudgetMs(), 0, 50000)};
    WarmUp();

    auto [cache_result, cache] = instance.GetDevice().createPipelineCacheUnique({});
    ASSERT_MSG(cache_result == vk::Result::eSuccess, "Failed to create pipeline cache: {}",
               vk::to_string(cache_result));
    pipeline_cache = std::move(cache);

    for (u32 i = 0; i < NumCompileWorkers; ++i) {
        compile_workers[i] = std::thread{[this, i] { CompileWorker(i); }};
    }
}

PipelineCache::~PipelineCache() {
    {
        std::scoped_lock lock{compile_mutex};
        compile_workers_stopping = true;
    }
    compile_cv.notify_all();
    for (auto& worker : compile_workers) {
        worker.join();
    }
}

void PipelineCache::CompileWorker(u32 index) {
    Common::SetCurrentThreadName(fmt::format("shadPS4:ShaderCompiler{}", index).c_str());
    Common::SetCurrentThreadPriority(Common::ThreadPriority::Low);
    if (const u64 strip = Common::GetExclusionStripMask()) {
        Common::SetCurrentThreadAffinityMask(~strip);
    }
    std::unique_lock lock{compile_mutex};
    while (true) {
        compile_cv.wait(lock,
                        [this] { return compile_workers_stopping || !compile_tasks.empty(); });
        if (compile_tasks.empty()) {
            return;
        }
        auto task = std::move(compile_tasks.front());
        compile_tasks.pop_front();
        ++compile_tasks_in_flight;
        lock.unlock();
        task();
        lock.lock();
        --compile_tasks_in_flight;
        if (compile_tasks.empty() && compile_tasks_in_flight == 0) {
            compile_idle_cv.notify_all();
        }
    }
}

void PipelineCache::QueueCompileTask(std::function<void()>&& task, bool front) {
    {
        std::scoped_lock lock{compile_mutex};
        if (front) {
            compile_tasks.emplace_front(std::move(task));
        } else {
            compile_tasks.emplace_back(std::move(task));
        }
    }
    compile_cv.notify_one();
}

template <typename T>
bool PipelineCache::WaitForQueuedCompile(const std::future<T>& compile) {
    const auto now = std::chrono::steady_clock::now();
    if (!compile_deadline_armed) {
        compile_deadline_armed = true;
        compile_deadline = now + sync_budget;
    }
    if (now < compile_deadline && pre_compile_hook_) {
        pre_compile_hook_(pre_compile_user_);
    }
    return compile.wait_until(compile_deadline) == std::future_status::ready;
}

const GraphicsPipeline* PipelineCache::GetGraphicsPipeline(const DrawIndirectParams params) {
    ++graphics_lookups;
    compile_deadline_armed = false;
    // The indirect draw's SGPR offsets reach the vertex runtime info without
    // passing through a register, so the register stamp does not cover them.
    // Both offsets are u16 at the only producer (Rasterizer::DrawIndirect), so
    // the packed word is injective - the same bound indirect_key_ already has.
    const u32 key = static_cast<u32>(params.vertex_sgpr_offset) |
                    (static_cast<u32>(params.instance_sgpr_offset) << 16);
    const bool params_changed = key != indirect_key_;
    draw_indirect_params = params;
    indirect_key_ = key;
    // pipe_gen invalidates the cached pair when ReplaceShader erases entries.
    const u64 pipe_gen =
        Skipcache::Framework::Instance().Gens().pipe_gen.load(std::memory_order_acquire);
    lookup_pipe_gen_ = pipe_gen;
    if (key_stamp_reuse && !params_changed && ReuseGraphicsKey(pipe_gen)) {
        return last_graphics_pipeline;
    }
    if (!RefreshGraphicsKey()) {
        return nullptr;
    }
    // Registers the key does not read (viewport, scissor) restamp every draw,
    // so the restamp here keys the reuse on the stamp this key was last built
    // at, not on the one that first stored it.
    if (last_graphics_pipeline && pipe_gen == last_graphics_pipe_gen &&
        graphics_key == last_graphics_key) {
        last_key_stamp = liverpool->GetGfxStateStamp();
        key_is_last = true;
        ++key_refresh_same;
        return last_graphics_pipeline;
    }
    const GraphicsPipeline* pipeline;
    if (const auto it = graphics_pipelines.find(graphics_key); it != graphics_pipelines.end()) {
        pipeline = it->second.get();
    } else {
        pipeline = CreateGraphicsPipeline();
        if (!pipeline) {
            return nullptr;
        }
    }
    // memcpy keeps the padding bytes deterministic for the memcmp-based compare.
    std::memcpy(&last_graphics_key, &graphics_key, sizeof(graphics_key));
    last_graphics_pipeline = pipeline;
    last_graphics_pipe_gen = pipe_gen;
    last_key_stamp = liverpool->GetGfxStateStamp();
    key_is_last = true;
    return last_graphics_pipeline;
}

const GraphicsPipeline* PipelineCache::CreateGraphicsPipeline() {
    const bool photo = async_shader_recompiling && DrawsPhoto();
    if (!pending_graphics_pipelines.empty()) {
        const auto pending_it = pending_graphics_pipelines.find(graphics_key);
        if (pending_it != pending_graphics_pipelines.end()) {
            if (pending_it->second.wait_for(std::chrono::seconds::zero()) !=
                std::future_status::ready) {
                if (!photo) {
                    return nullptr;
                }
                if (pre_compile_hook_) {
                    pre_compile_hook_(pre_compile_user_);
                }
                pending_it->second.wait();
            }
            auto future = std::move(pending_it.value());
            pending_graphics_pipelines.erase(pending_it);
            return InstallGraphicsPipeline(future.get());
        }
    }

    const auto pipeline_hash = std::hash<GraphicsPipelineKey>{}(graphics_key);
    const Shader::Gcn::FetchShaderData* fetch_shader =
        fetch_shader_ref ? &fetch_shader_ref.Get() : nullptr;
    Shader::Gcn::FetchShaderData live_fetch{};
    if (!fetch_shader) {
        // A vertex stage that reads its attributes through a fetch shader must never get a
        // pipeline with no vertex input: the draw faults the GPU. Decode the live fetch
        // shader when the permutation resolve handed over none.
        const auto* vs_info = infos[static_cast<u32>(Shader::SwStage::Vertex)];
        if (vs_info && vs_info->has_fetch_shader) {
            if (Shader::Gcn::ParseFetchShader(*vs_info, live_fetch)) {
                fetch_shader = &live_fetch;
            }
            LOG_WARNING(Render_Vulkan,
                        "Vertex shader {:#x} resolved without fetch shader data; decoded "
                        "live ({} attributes)",
                        vs_info->pgm_hash, fetch_shader ? fetch_shader->attributes.size() : 0);
        }
    }
    if (EmulatorSettings.IsShaderCollect()) {
        for (auto stage = 0; stage < MaxShaderStages; ++stage) {
            if (infos[stage]) {
                auto& m = modules[stage];
                module_related_pipelines[m].emplace_back(graphics_key);
            }
        }
    }
    if (async_shader_recompiling && !photo) {
        auto compile = QueueGraphicsPipeline(pipeline_hash, fetch_shader);
        if (WaitForQueuedCompile(compile)) {
            return InstallGraphicsPipeline(compile.get());
        }
        pending_graphics_pipelines.emplace(graphics_key, std::move(compile));
        return nullptr;
    }

    LOG_INFO(Render_Vulkan, "Compiling graphics pipeline {:#x}", pipeline_hash);
    GraphicsPipeline::SerializationSupport sdata{};
    if (pre_compile_hook_) {
        pre_compile_hook_(pre_compile_user_);
    }
    auto pipeline = std::make_unique<GraphicsPipeline>(
        instance, scheduler, desc_heap, share_layouts ? &layouts : nullptr, profile, graphics_key,
        *pipeline_cache, infos, runtime_infos, fetch_shader, modules, sdata, false);
    RegisterPipelineData(graphics_key, pipeline_hash, sdata);
    return InstallGraphicsPipeline(std::move(pipeline));
}

std::future<std::unique_ptr<GraphicsPipeline>> PipelineCache::QueueGraphicsPipeline(
    u64 hash, const Shader::Gcn::FetchShaderData* fetch_shader) {
    auto job = std::make_shared<GraphicsPipelineJob>();
    job->key = graphics_key;
    job->hash = hash;
    job->live_infos = infos;
    for (u32 i = 0; i < MaxShaderStages; ++i) {
        const Shader::Info* live = infos[i];
        if (!live) {
            continue;
        }
        auto& info = job->info_copies[i].emplace(*live);
        auto& user_data = job->user_data[i];
        ASSERT(live->user_data.size() <= user_data.size());
        std::ranges::copy(live->user_data, user_data.begin());
        info.user_data = std::span<const u32>{user_data.data(), live->user_data.size()};
        info.flat_ud = live->flat_ud == live->user_data.data() ? user_data.data()
                                                               : info.flattened_ud_buf.data();
        job->infos[i] = &info;
    }
    job->runtime_infos = runtime_infos;
    job->modules = modules;
    if (fetch_shader) {
        job->fetch_shader = *fetch_shader;
        const auto* vs_info = infos[static_cast<u32>(Shader::SwStage::Vertex)];
        if (!instance.IsVertexInputDynamicState() && vs_info) {
            for (const auto& attrib : fetch_shader->attributes) {
                job->vertex_sharps.push_back(attrib.GetSharp(*vs_info));
            }
        }
    }
    auto compile = job->pipeline.get_future();
    QueueCompileTask(
        [this, job] {
            try {
                LOG_INFO(Render_Vulkan, "Compiling graphics pipeline {:#x} asynchronously",
                         job->hash);
                GraphicsPipeline::SerializationSupport sdata{};
                auto pipeline = std::make_unique<GraphicsPipeline>(
                    instance, scheduler, desc_heap, share_layouts ? &layouts : nullptr, profile,
                    job->key, *pipeline_cache, job->infos, job->runtime_infos,
                    job->fetch_shader ? &*job->fetch_shader : nullptr, job->modules, sdata, false,
                    job->vertex_sharps);
                pipeline->SetStages(job->live_infos);
                RegisterPipelineData(job->key, job->hash, sdata);
                job->pipeline.set_value(std::move(pipeline));
            } catch (...) {
                job->pipeline.set_exception(std::current_exception());
            }
        },
        // The draw waits for it within the budget, ahead of the compiles nothing waits for.
        sync_budget.count() != 0);
    return compile;
}

const GraphicsPipeline* PipelineCache::InstallGraphicsPipeline(
    std::unique_ptr<GraphicsPipeline> pipeline) {
    constexpr auto full_mask = vk::ColorComponentFlagBits::eR | vk::ColorComponentFlagBits::eG |
                               vk::ColorComponentFlagBits::eB | vk::ColorComponentFlagBits::eA;
    for (u32 cb = 0; cb < graphics_key.num_color_attachments; ++cb) {
        if (graphics_key.write_masks[cb] != full_mask) {
            ++nonfull_mask_pipelines;
            break;
        }
    }
    ++num_new_pipelines;
    return graphics_pipelines.emplace(graphics_key, std::move(pipeline)).first->second.get();
}

// Whether the draw is part of a photo: made while the game takes one, or into a colour target of
// the size and layout of the photo. The registers are read because a draw skipped for its pipeline
// never binds the target the texture cache tracks.
bool PipelineCache::DrawsPhoto() const {
    if (VideoCore::PhotoReadback::IsCapturing()) {
        return true;
    }
    const auto& regs = liverpool->regs;
    if (regs.color_control.mode == AmdGpu::ColorControl::OperationMode::Disable) {
        return false;
    }
    for (s32 cb = 0; cb < AmdGpu::NUM_COLOR_BUFFERS; ++cb) {
        const auto& col_buf = regs.color_buffers[cb];
        if (col_buf && regs.color_target_mask.GetMask(cb) && !col_buf.IsTiled() &&
            VideoCore::PhotoReadback::IsArmed(col_buf.Pitch(), col_buf.Height())) {
            return true;
        }
    }
    return false;
}

// The stamp covers every register the key reads (context, SH and uconfig), so
// while it repeats the previous key's register-derived fields still hold; only
// the stage resolve can still change the key, which falls back to the full
// refresh. The Fragment runtime-info slot must be stamp-current too, so a reuse
// never pairs the copied key with runtime info built from older registers.
bool PipelineCache::ReuseGraphicsKey(u64 pipe_gen) {
    const u64 stamp = liverpool->GetGfxStateStamp();
    const auto& fs_slot = ri_stamp[static_cast<u32>(SwStage::Fragment)];
    if (!last_graphics_pipeline || pipe_gen != last_graphics_pipe_gen || stamp != last_key_stamp ||
        !fs_slot.valid || fs_slot.stamp != stamp) {
        ++key_reuse_stamp_misses;
        return false;
    }
    if (!key_is_last) {
        std::memcpy(&graphics_key, &last_graphics_key, sizeof(graphics_key));
        key_is_last = true;
    }
    // The stage resolve writes only the stage hashes, the MRT mask and the
    // attachment count (the vertex formats are dynamic here), so those three
    // are the whole compare.
    const bool resolved = RefreshGraphicsStages(key_reuse_hash_diff);
    if (!resolved) {
        key_is_last = false;
        ++key_reuse_rebuilds;
        return false;
    }
    const bool stages_changed = key_reuse_hash_diff
                                    ? stage_hash_diff != 0
                                    : graphics_key.stage_hashes != last_graphics_key.stage_hashes;
    key_reuse_diff_decisions += key_reuse_hash_diff;
    if (stages_changed || graphics_key.mrt_mask != last_graphics_key.mrt_mask ||
        graphics_key.num_color_attachments != last_graphics_key.num_color_attachments) {
        key_is_last = false;
        ++key_reuse_rebuilds;
        return false;
    }
    ++key_reuse_hits;
    if (!key_reuse_validate) {
        return true;
    }
    if (RefreshGraphicsKey() && graphics_key == last_graphics_key) {
        key_is_last = true;
        return true;
    }
    ++key_reuse_mismatches;
    LOG_ERROR(Render_Vulkan, "stamp-reused graphics key differs from a full refresh at stamp {}",
              stamp);
    return false;
}

// A stored spec whose info points elsewhere came from the serialized cache;
// its compare is not meaningful, so only live-info permutations are checked.
void PipelineCache::ValidateSpecHit(const Program& program, u32 hit_idx, const Shader::Info& info,
                                    const Shader::RuntimeInfo& runtime_info,
                                    Shader::Backend::Bindings start) {
    const auto& stored = program.modules[hit_idx].spec;
    if (stored.info != &program.info) {
        return;
    }
    spec_scratch.Rebuild(info, runtime_info, profile, start);
    if (!(stored == spec_scratch)) {
        ++specfp_validate_misses;
        LOG_ERROR(Render_Vulkan,
                  "canonical fingerprint hit on permutation {} of {:#x} differs from the rebuilt "
                  "specialization",
                  hit_idx, info.pgm_hash);
    }
}

// Default-off tripwire: re-derives the fused fold's diff word from the pre-gather copy and
// the refilled slot, so a wrong accumulator shows up as a counter rather than a bad hit.
SHAD_NO_INLINE void PipelineCache::NoteFusedDiff(const u8* before, const u8* after, size_t key_len,
                                                 u64 diff) {
    u64 ref = 0;
    size_t i = 0;
    for (; i + 8 <= key_len; i += 8) {
        u64 a, b;
        std::memcpy(&a, before + i, 8);
        std::memcpy(&b, after + i, 8);
        ref |= a ^ b;
    }
    if (i < key_len) {
        u32 a, b;
        std::memcpy(&a, before + i, 4);
        std::memcpy(&b, after + i, 4);
        ref |= a ^ b;
    }
    if (ref != diff) {
        ++specfp_fused_miss;
    }
}

void PipelineCache::DumpColorMaskStats(u64 emit_skips) {
    if (graphics_pipelines.empty()) {
        return;
    }
    LOG_INFO(Render_Skipcache,
             "[SkipCache] CWMASK static={} pipes={} nonfull={} emitskip={} draws={} per300f",
             instance.IsDynamicColorWriteMaskEnabled() ? 0 : 1, graphics_pipelines.size(),
             nonfull_mask_pipelines, emit_skips, graphics_lookups);
    graphics_lookups = 0;
}

void PipelineCache::DumpRuntimeInfoMemoStats() {
    if (!ri_input_memo) {
        return;
    }
    LOG_INFO(Render_Skipcache,
             "[SkipCache] RIMEMO hits={} misses={} restores={} vmiss={} fused={} scan={} per300f",
             rimemo_hits, rimemo_misses, rimemo_restores, rimemo_vmiss, rimemo_fused, rimemo_scan);
    rimemo_hits = rimemo_misses = rimemo_restores = rimemo_vmiss = rimemo_fused = rimemo_scan = 0;
}

void PipelineCache::DumpLayoutStats() {
    if (!share_layouts) {
        return;
    }
    LOG_INFO(Render_Skipcache, "[SkipCache] LAYOUTS shapes={} pipelines={}", layouts.NumLayouts(),
             graphics_pipelines.size() + compute_pipelines.size());
}

void PipelineCache::DumpHeapPipelineStats() {
    u64 heap = 0;
    u64 arrays = 0;
    for (const auto& [key, pipeline] : graphics_pipelines) {
        heap += !pipeline->UsesPushDescriptors();
        arrays += pipeline->HasDescriptorArrays();
    }
    for (const auto& [key, pipeline] : compute_pipelines) {
        heap += !pipeline->UsesPushDescriptors();
        arrays += pipeline->HasDescriptorArrays();
    }
    LOG_INFO(Render_Skipcache, "[SkipCache] HEAPPIPES heap={} arrays={} of {}", heap, arrays,
             graphics_pipelines.size() + compute_pipelines.size());
}

void PipelineCache::DumpDescHeapStats() {
    const auto hs = desc_heap.DrainStats();
    if (hs.commits == 0) {
        return;
    }
    LOG_INFO(Render_Skipcache,
             "[SkipCache] DESCHEAP commits={} reused={} fresh={} live={} pools={} per300f",
             hs.commits, hs.reused, hs.fresh, hs.live, hs.pools);
}

void PipelineCache::DumpSpecFpStats() {
    if (spec_fp_canonical == 0) {
        return;
    }
    LOG_INFO(Render_Skipcache,
             "[SkipCache] SPECFP slot={} mru={} mru2={} table={} rebuild={} vmiss={} inplace_kb={} "
             "rihash={} front={} pf={} fused={} fusedmiss={} per300f",
             specfp_slot_hits, specfp_mru_hits, specfp_mru2_hits, specfp_table_hits,
             specfp_rebuilds, specfp_validate_misses, specfp_inplace_bytes >> 10, specfp_ri_rehash,
             specfp_front_hits, specfp_slot_pf, specfp_fused, specfp_fused_miss);
    specfp_slot_hits = specfp_mru_hits = specfp_mru2_hits = specfp_table_hits = specfp_rebuilds =
        specfp_validate_misses = specfp_inplace_bytes = specfp_ri_rehash = specfp_front_hits =
            specfp_slot_pf = specfp_fused = specfp_fused_miss = 0;
    if (gather_input_memo) {
        LOG_INFO(Render_Skipcache,
                 "[SkipCache] GIMEMO probes={} hits={} wprobes={} whits={} recs={} big={} dw={} "
                 "per300f",
                 gim_probes, gim_hits, gim_wprobes, gim_whits, gim_recs, gim_big, gim_dw);
        gim_probes = gim_hits = gim_wprobes = gim_whits = gim_recs = gim_big = gim_dw = 0;
    }
}

void PipelineCache::NoteSharpVerdicts(const Shader::Info& info) {
    for (const auto& d : info.buffers) {
        ++(d.sharp_fetch.direct ? sharp_direct_buf : sharp_slow_buf);
    }
    for (const auto& d : info.images) {
        ++(d.sharp_fetch.direct ? sharp_direct_img : sharp_slow_img);
    }
    for (const auto& d : info.samplers) {
        ++(d.sharp_fetch.direct ? sharp_direct_smp : sharp_slow_smp);
    }
}

void PipelineCache::DumpSharpReadStats() {
    // img/buf/smp are direct/slow descriptor counts cumulative over program creation;
    // gslow/bslow are this window's gather image and buffer reads that assembled
    // through Fetch; bconst the buffer reads keyed as zero without assembling.
    LOG_INFO(Render_Skipcache,
             "[SkipCache] SHARPREAD img={}/{} buf={}/{} smp={}/{} gslow={} bslow={} bconst={} "
             "per300f",
             sharp_direct_img, sharp_slow_img, sharp_direct_buf, sharp_slow_buf, sharp_direct_smp,
             sharp_slow_smp, sharp_gather_slow_reads, sharp_gather_slow_buffers,
             sharp_gather_const_buffers);
    sharp_gather_slow_reads = sharp_gather_slow_buffers = sharp_gather_const_buffers = 0;
}

void PipelineCache::DumpProgramIdentityStats() {
    if (pgmid_map_hits == 0 && pgmid_map_probes == 0) {
        return;
    }
    LOG_INFO(Render_Skipcache,
             "[SkipCache] PGMID map_hits={} map_probes={} params_hits={} params_misses={} "
             "table_hits={} table_misses={} pf={} per300f",
             pgmid_map_hits, pgmid_map_probes, params_hits, params_misses, params_table_hits,
             params_table_misses, params_prefetches);
    pgmid_map_hits = pgmid_map_probes = params_hits = params_misses = 0;
    params_table_hits = params_table_misses = params_prefetches = 0;
}

void PipelineCache::DumpKeyReuseStats() {
    if (!key_stamp_reuse) {
        return;
    }
    LOG_INFO(Render_Skipcache,
             "[SkipCache] KEYREUSE hits={} rebuilds={} misses={} mismatches={} hdiff={} "
             "samekey={} per300f",
             key_reuse_hits, key_reuse_rebuilds, key_reuse_stamp_misses, key_reuse_mismatches,
             key_reuse_diff_decisions, key_refresh_same);
    key_reuse_hits = key_reuse_rebuilds = key_reuse_stamp_misses = key_reuse_mismatches = 0;
    key_reuse_diff_decisions = key_refresh_same = 0;
}

const ComputePipeline* PipelineCache::GetComputePipeline() {
    lookup_pipe_gen_ =
        Skipcache::Framework::Instance().Gens().pipe_gen.load(std::memory_order_acquire);
    if (!RefreshComputeKey()) {
        return nullptr;
    }
    const auto [it, is_new] = compute_pipelines.try_emplace(compute_key);
    if (is_new) {
        const auto pipeline_hash = std::hash<ComputePipelineKey>{}(compute_key);
        LOG_INFO(Render_Vulkan, "Compiling compute pipeline {:#x}", pipeline_hash);

        ComputePipeline::SerializationSupport sdata{};
        if (pre_compile_hook_) {
            pre_compile_hook_(pre_compile_user_);
        }
        it.value() = std::make_unique<ComputePipeline>(
            instance, scheduler, desc_heap, share_layouts ? &layouts : nullptr, profile,
            *pipeline_cache, compute_key, *infos[0], modules[0], sdata, false);
        RegisterPipelineData(compute_key, sdata);
        ++num_new_pipelines;

        if (EmulatorSettings.IsShaderCollect()) {
            auto& m = modules[0];
            module_related_pipelines[m].emplace_back(compute_key);
        }
    }
    return it->second.get();
}

bool PipelineCache::RefreshGraphicsKey() {
    std::memset(&graphics_key, 0, sizeof(GraphicsPipelineKey));
    key_is_last = false;
    const auto& regs = liverpool->regs;
    auto& key = graphics_key;

    const bool db_enabled = regs.depth_buffer.DepthValid() || regs.depth_buffer.StencilValid();

    key.z_format = regs.depth_buffer.DepthValid() ? regs.depth_buffer.z_info.format
                                                  : AmdGpu::DepthBuffer::ZFormat::Invalid;
    key.stencil_format = regs.depth_buffer.StencilValid()
                             ? regs.depth_buffer.stencil_info.format
                             : AmdGpu::DepthBuffer::StencilFormat::Invalid;
    key.depth_clamp_enable = !regs.depth_render_override.disable_viewport_clamp;
    key.depth_clip_enable = regs.clipper_control.ZclipEnable();
    key.clip_space = regs.clipper_control.clip_space;
    key.provoking_vtx_last = regs.polygon_control.provoking_vtx_last;
    key.prim_type = regs.primitive_type;
    key.polygon_mode = regs.polygon_control.PolyMode();
    key.patch_control_points =
        regs.stage_enable.hs_en ? regs.ls_hs_config.hs_input_control_points : 0;
    key.logic_op = regs.color_control.rop3;
    key.depth_samples = db_enabled ? regs.depth_buffer.NumSamples() : 1;
    key.num_samples = key.depth_samples;
    key.sample_mask = 0;
    for (const u16 pixel_mask : regs.aa_mask.pixel) {
        key.sample_mask |= pixel_mask;
    }
    key.cb_shader_mask = regs.color_shader_mask;

    const bool skip_cb_binding =
        regs.color_control.mode == AmdGpu::ColorControl::OperationMode::Disable;

    // First pass to fill render target information needed by shader recompiler
    for (s32 cb = 0; cb < AmdGpu::NUM_COLOR_BUFFERS && !skip_cb_binding; ++cb) {
        const auto& col_buf = regs.color_buffers[cb];
        if (!col_buf ||
            !(regs.color_target_mask.GetMask(cb) & regs.color_shader_mask.GetMask(cb))) {
            // No attachment bound or writing to it is disabled.
            continue;
        }

        // Fill color target information
        key.color_buffers[cb] = ColorBuffer{
            .data_format = u16(col_buf.GetDataFmt()),
            .num_format = u16(col_buf.GetNumberFmt()),
            .blend_self_scale =
                !col_buf.info.blend_bypass && regs.blend_control[cb].NeedsSelfScale(),
        };
    }

    // Compile and bind shader stages
    if (!RefreshGraphicsStages(false)) {
        return false;
    }

    // Second pass to mask out render targets not written by shader and fill remaining info
    u8 color_samples = 0;
    bool all_color_samples_same = true;
    // Local accumulator; nothing in the loop reads key.num_samples.
    u8 num_samples = key.num_samples;
    for (s32 cb = 0; cb < key.num_color_attachments && !skip_cb_binding; ++cb) {
        const auto& col_buf = regs.color_buffers[cb];
        const u32 target_mask =
            regs.color_target_mask.GetMask(cb) & regs.color_shader_mask.GetMask(cb);
        if (!col_buf || !target_mask) {
            continue;
        }
        if ((key.mrt_mask & (1u << cb)) == 0) {
            key.color_buffers[cb] = {};
            continue;
        }

        // Fill color blending information
        if (regs.blend_control[cb].enable && !col_buf.info.blend_bypass) {
            key.blend_controls[cb] = regs.blend_control[cb];
        }

        // Apply swizzle to target mask
        key.write_masks[cb] = vk::ColorComponentFlags{col_buf.Swizzle().ApplyMask(target_mask)};

        // Fill color samples
        const u8 prev_color_samples = std::exchange(color_samples, col_buf.NumSamples());
        all_color_samples_same &= color_samples == prev_color_samples || prev_color_samples == 0;
        key.color_samples[cb] = color_samples;
        num_samples = std::max(num_samples, color_samples);
    }
    key.num_samples = num_samples;

    // Force all color samples to match depth samples to avoid unsupported MSAA configuration
    if (color_samples != 0) {
        const bool depth_mismatch = db_enabled && color_samples != key.depth_samples;
        if (!all_color_samples_same && !instance.IsMixedAnySamplesSupported() ||
            all_color_samples_same && depth_mismatch && !instance.IsMixedDepthSamplesSupported()) {
            key.color_samples.fill(key.depth_samples);
            key.num_samples = key.depth_samples;
        }
    }

    return true;
}

// Every record here is followed by GetProgram inserting that hash, so a memo
// hit never feeds a compile path's params.code. A null compute address takes
// the search.
template <typename Pgm>
Shader::ShaderParams PipelineCache::ResolveParams(SwStage l_stage, const Pgm& pgm) {
    if (!shader_params_memo) {
        return AmdGpu::GetParams(pgm);
    }
    auto& id = stage_identity[static_cast<u32>(l_stage)];
    const u32* const code = pgm.template Address<u32*>();
    if (code && id.code != code && !identity_table.empty()) {
        // Evict the front (it holds the last resolve's program) into the table before replacing it.
        // A table hit is accepted only on the search's own anchors, the 0xBEEB03FF token and the
        // trailer position; the hash re-read below validates it. A written-back entry has hash ==
        // program_hash, so a failed re-read carries a program GetProgram's hash test rejects.
        if (id.code) {
            identity_table[IdentitySlot(id.code)].id = id;
        }
        const auto& e = identity_table[IdentitySlot(code)].id;
        if (e.code == code && code[0] == 0xBEEB03FF &&
            e.hash_ptr ==
                &std::bit_cast<const AmdGpu::BinaryInfo*>(code + (code[1] + 1) * 2)->shader_hash) {
            id = e;
            ++params_table_hits;
        } else {
            ++params_table_misses;
        }
    }
    if (code && id.code == code) {
        // memcpy: on the linear-scan branch the BinaryInfo is only 4-byte aligned.
        u64 hash;
        std::memcpy(&hash, id.hash_ptr, sizeof(hash));
        if (hash == id.hash) {
            ++params_hits;
            return {.user_data = pgm.user_data, .code = std::span{code, id.len_dw}, .hash = hash};
        }
    }
    ++params_misses;
    const auto& bininfo = AmdGpu::SearchBinaryInfo(code);
    id.code = code;
    id.hash_ptr = &bininfo.shader_hash;
    id.hash = bininfo.shader_hash;
    id.len_dw = bininfo.length / sizeof(u32);
    return {.user_data = pgm.user_data, .code = std::span{code, id.len_dw}, .hash = id.hash};
}

bool PipelineCache::RefreshGraphicsStages(bool track_hash_diff) {
    const auto& regs = liverpool->regs;
    auto& key = graphics_key;
    fetch_shader_ref = {};
    stage_hash_diff = 0;

    // An armed resolve accumulates old ^ new per stage hash it writes, so the
    // reuse decision never reloads the array right after these stores.
    const auto store_hash = [&](u32 idx, u64 hash) {
        if (track_hash_diff) {
            stage_hash_diff |= key.stage_hashes[idx] ^ hash;
        }
        key.stage_hashes[idx] = hash;
    };
    Shader::Backend::Bindings binding{};
    // A stage still compiling ends the resolve: the bindings of the stages after it depend on
    // its own.
    enum class BindResult { Inactive, Ready, Pending };
    const auto bind_stage = [&](HwStage stage_in, SwStage stage_out) {
        const auto stage_in_idx = static_cast<u32>(stage_in);
        const auto stage_out_idx = static_cast<u32>(stage_out);
        if (!regs.stage_enable.IsStageEnabled(stage_in_idx)) {
            store_hash(stage_out_idx, 0);
            infos[stage_out_idx] = nullptr;
            return BindResult::Inactive;
        }

        const auto* pgm = regs.ProgramForStage(stage_in_idx);
        if (!pgm || !pgm->Address<u32*>()) {
            store_hash(stage_out_idx, 0);
            infos[stage_out_idx] = nullptr;
            return BindResult::Inactive;
        }

        const auto params = ResolveParams(stage_out, *pgm);
        store_hash(stage_out_idx, GetProgram(stage_in, stage_out, params, binding, stage_out_idx));
        return modules[stage_out_idx] ? BindResult::Ready : BindResult::Pending;
    };

    infos.fill(nullptr);
    modules.fill(nullptr);

    if (!identity_table.empty() &&
        regs.stage_enable.raw == static_cast<u32>(AmdGpu::ShaderStageEnable::VgtStages::Vs)) {
        // The Vertex lines are demanded after the Fragment resolve: the code
        // start by the token check or the search, the remembered hash line by
        // the re-read when the front or the table names this program.
        if (const u32* code = regs.vs_program.Address<u32*>()) {
            const auto& vid = stage_identity[static_cast<u32>(SwStage::Vertex)];
            const auto& e = identity_table[IdentitySlot(code)].id;
            const StageIdentity* known = vid.code == code ? &vid : e.code == code ? &e : nullptr;
            __builtin_prefetch(code, 0, 3);
            if (known) {
                __builtin_prefetch(known->hash_ptr, 0, 3);
            }
            ++params_prefetches;
        }
    }

    if (bind_stage(HwStage::Fragment, SwStage::Fragment) == BindResult::Pending) {
        return false;
    }

    const auto* fs_info = infos[static_cast<u32>(SwStage::Fragment)];
    key.mrt_mask = fs_info ? fs_info->mrt_mask : 0u;
    // Shader::Info::mrt_mask is u8, which is the only thing bounding this to
    // NUM_COLOR_BUFFERS; the second color loop indexes both regs.color_buffers and
    // key.color_buffers with it.
    key.num_color_attachments = std::bit_width(key.mrt_mask);

    switch (regs.stage_enable.raw) {
    case AmdGpu::ShaderStageEnable::VgtStages::EsGs:
        if (!instance.IsGeometryStageSupported()) {
            LOG_WARNING(Render_Vulkan, "Geometry shader stage unsupported, skipping");
            return false;
        }
        if (regs.vgt_gs_mode.onchip || regs.vgt_strmout_config.raw) {
            LOG_WARNING(Render_Vulkan, "Geometry shader features unsupported, skipping");
            return false;
        }
        if (bind_stage(HwStage::Export, SwStage::Vertex) != BindResult::Ready) {
            return false;
        }
        if (bind_stage(HwStage::Geometry, SwStage::Geometry) != BindResult::Ready) {
            return false;
        }
        break;
    case AmdGpu::ShaderStageEnable::VgtStages::LsHs:
        if (!instance.IsTessellationSupported()) {
            return false;
        }
        if (bind_stage(HwStage::Hull, SwStage::TessellationControl) != BindResult::Ready) {
            return false;
        }
        if (bind_stage(HwStage::Vertex, SwStage::TessellationEval) != BindResult::Ready) {
            return false;
        }
        if (bind_stage(HwStage::Local, SwStage::Vertex) != BindResult::Ready) {
            return false;
        }
        break;
    case AmdGpu::ShaderStageEnable::VgtStages::LsHsEsGs:
        if (!instance.IsTessellationSupported()) {
            return false;
        }
        if (!instance.IsGeometryStageSupported()) {
            LOG_WARNING(Render_Vulkan, "Geometry shader stage unsupported, skipping");
            return false;
        }
        if (regs.vgt_gs_mode.onchip || regs.vgt_strmout_config.raw) {
            LOG_WARNING(Render_Vulkan, "Geometry shader features unsupported, skipping");
            return false;
        }
        if (bind_stage(HwStage::Hull, SwStage::TessellationControl) != BindResult::Ready) {
            return false;
        }
        if (bind_stage(HwStage::Export, SwStage::TessellationEval) != BindResult::Ready) {
            return false;
        }
        if (bind_stage(HwStage::Local, SwStage::Vertex) != BindResult::Ready) {
            return false;
        }
        if (bind_stage(HwStage::Geometry, SwStage::Geometry) != BindResult::Ready) {
            return false;
        }
        break;
    case AmdGpu::ShaderStageEnable::VgtStages::Vs:
        if (bind_stage(HwStage::Vertex, SwStage::Vertex) == BindResult::Pending) {
            return false;
        }
        break;
    default:
        LOG_WARNING(Render_Vulkan, "unimplemented shader stage {}", (u32)regs.stage_enable.raw);
        return false;
    }

    const auto* vs_info = infos[static_cast<u32>(Shader::SwStage::Vertex)];
    if (!instance.IsVertexInputDynamicState() && vs_info && fetch_shader_ref) {
        // Without vertex input dynamic state, the pipeline needs to specialize on format.
        // Stride will still be handled outside the pipeline using dynamic state.
        u32 vertex_binding = 0;
        for (const auto& attrib : fetch_shader_ref.Get().attributes) {
            const auto& buffer = attrib.GetSharp(*vs_info);
            ASSERT_MSG(vertex_binding < MaxVertexBufferCount,
                       "Vertex attribute binding count exceeded limit: {} >= {}", vertex_binding,
                       MaxVertexBufferCount);
            key.vertex_buffer_formats[vertex_binding++] =
                Vulkan::LiverpoolToVK::SurfaceFormat(buffer.GetDataFmt(), buffer.GetNumberFmt());
        }
    }

    return true;
}

bool PipelineCache::RefreshComputeKey() {
    Shader::Backend::Bindings binding{};
    const auto& cs_pgm = liverpool->GetCsRegs();
    const auto cs_params = ResolveParams(SwStage::Compute, cs_pgm);
    // The compute program publishes into slot 0, which the compute lookup
    // dereferences; compute stages carry no fetch shader.
    compute_key.value =
        GetProgram(Shader::HwStage::Compute, SwStage::Compute, cs_params, binding, 0);
    return true;
}

vk::ShaderModule PipelineCache::CompileModule(Shader::Info& info, Shader::RuntimeInfo& runtime_info,
                                              const std::span<const u32>& code, size_t perm_idx,
                                              Shader::Backend::Bindings& binding) {
    LOG_INFO(Render_Vulkan, "Compiling {} shader {:#x} {}", info.hw_stage, info.pgm_hash,
             perm_idx != 0 ? "(permutation)" : "");
    DumpShader(code, info.pgm_hash, info.hw_stage, perm_idx, "bin");

    const auto ir_program = Shader::TranslateProgram(code, pools, info, runtime_info, profile);
    info.ResolveDirectReads();
    auto spv = Shader::Backend::SPIRV::EmitSPIRV(profile, runtime_info, ir_program, binding);
    DumpShader(spv, info.pgm_hash, info.hw_stage, perm_idx, "spv");

    vk::ShaderModule module;

    auto patch = GetShaderPatch(info.pgm_hash, info.hw_stage, perm_idx, "spv");
    const bool is_patched = patch && EmulatorSettings.IsPatchShaders();
    if (is_patched) {
        LOG_INFO(Loader, "Loaded patch for {} shader {:#x}", info.hw_stage, info.pgm_hash);
        module = CompileSPV(*patch, instance.GetDevice());
    } else {
        module = CompileSPV(spv, instance.GetDevice());
    }

    RegisterShaderBinary(std::move(spv), info.pgm_hash, perm_idx);

    const auto name = GetShaderName(info.hw_stage, info.pgm_hash, perm_idx);
    Vulkan::SetObjectName(instance.GetDevice(), module, name);
    if (EmulatorSettings.IsShaderCollect()) {
        DebugState.CollectShader(name, info.sw_stage, module, spv, code,
                                 patch ? *patch : std::span<const u32>{}, is_patched);
    }
    return module;
}

// Translates the program as CompileModule does and hands its SPIR-V emission to a shader compile
// worker, which the draw waits for within its sync budget. Returns whether the permutation was
// added to the program; otherwise it stays pending. A null spec builds the first permutation.
bool PipelineCache::CompileProgramOnWorker(Program& program, HwStage stage, SwStage l_stage,
                                           const Shader::ShaderParams& params,
                                           Shader::Backend::Bindings& binding,
                                           Shader::StageSpecialization* spec, size_t perm_idx,
                                           u64 perm_hash) {
    auto result = std::make_shared<ShaderCompileResult>();
    std::ranges::copy(params.user_data, result->user_data.begin());
    auto& info = result->info;
    info = Shader::Info(stage, l_stage, params);
    info.user_data = result->user_data;
    result->runtime_info = runtime_infos[static_cast<u32>(l_stage)];
    result->bindings = binding;
    result->perm_idx = perm_idx;
    result->initial = spec == nullptr;
    result->collect = EmulatorSettings.IsShaderCollect();
    if (result->collect) {
        result->code.assign(params.code.begin(), params.code.end());
    }
    {
        std::scoped_lock lock{free_pools_mutex};
        if (!free_pools.empty()) {
            result->pools = std::move(free_pools.back());
            free_pools.pop_back();
        }
    }
    if (!result->pools) {
        result->pools = std::make_unique<Shader::Pools>();
    }

    LOG_INFO(Render_Vulkan, "Compiling {} shader {:#x} {}", info.hw_stage, info.pgm_hash,
             perm_idx != 0 ? "(permutation)" : "");
    DumpShader(params.code, info.pgm_hash, info.hw_stage, perm_idx, "bin");
    result->ir_program.emplace(
        Shader::TranslateProgram(params.code, *result->pools, info, result->runtime_info, profile));
    info.ResolveDirectReads();
    if (info.sw_stage == SwStage::Vertex &&
        Shader::Gcn::ParseFetchShader(info, result->fetch_shader)) {
        for (const auto& attrib : result->fetch_shader.attributes) {
            result->vertex_sharps.push_back(attrib.GetSharp(info));
        }
        info.emit_fetch_shader = &result->fetch_shader;
        info.emit_vertex_sharps = result->vertex_sharps;
    }
    if (spec) {
        result->spec = std::move(*spec);
    } else {
        NoteSharpVerdicts(info);
        result->spec = Shader::StageSpecialization(info, result->runtime_info, profile, binding);
        if (spec_fp_cache) {
            result->spec.ComputeSig();
        }
        RegisterShaderMeta(info, result->spec.fetch_shader_data, result->spec, perm_hash, 0);
    }

    result->completion = result->done.get_future();
    program.pending_compilation = result;
    QueueCompileTask(
        [this, result] {
            try {
                EmitProgram(*result);
                result->done.set_value();
            } catch (...) {
                result->done.set_exception(std::current_exception());
            }
            result->ir_program.reset();
            result->pools->ReleaseContents();
            std::scoped_lock lock{free_pools_mutex};
            if (free_pools.size() < MaxFreeShaderPools) {
                free_pools.push_back(std::move(result->pools));
            }
        },
        true);
    if (!WaitForQueuedCompile(result->completion)) {
        return false;
    }
    binding = result->bindings;
    PublishPendingCompilation(program);
    return true;
}

void PipelineCache::EmitProgram(ShaderCompileResult& result) {
    const auto& info = result.info;
    auto spv = Shader::Backend::SPIRV::EmitSPIRV(profile, result.runtime_info, *result.ir_program,
                                                 result.bindings);
    DumpShader(spv, info.pgm_hash, info.hw_stage, result.perm_idx, "spv");

    auto patch = GetShaderPatch(info.pgm_hash, info.hw_stage, result.perm_idx, "spv");
    const bool is_patched = patch && EmulatorSettings.IsPatchShaders();
    if (is_patched) {
        LOG_INFO(Loader, "Loaded patch for {} shader {:#x}", info.hw_stage, info.pgm_hash);
    }
    result.module = CompileSPV(is_patched ? *patch : spv, instance.GetDevice());
    Vulkan::SetObjectName(instance.GetDevice(), result.module,
                          GetShaderName(info.hw_stage, info.pgm_hash, result.perm_idx));
    if (result.collect) {
        result.spv = spv;
        result.patch = std::move(patch);
        result.is_patched = is_patched;
    }
    RegisterShaderBinary(std::move(spv), info.pgm_hash, result.perm_idx);
}

// Adds the permutation a worker compiled to the program once it is done. A draw into a photo waits
// for it.
bool PipelineCache::PublishPendingCompilation(Program& program) {
    if (program.pending_compilation->completion.wait_for(std::chrono::seconds::zero()) !=
        std::future_status::ready) {
        if (!DrawsPhoto()) {
            return false;
        }
        if (pre_compile_hook_) {
            pre_compile_hook_(pre_compile_user_);
        }
        program.pending_compilation->completion.wait();
    }
    const auto result = std::move(program.pending_compilation);
    result->completion.get();
    ASSERT(program.modules.size() == result->perm_idx);
    if (result->initial) {
        program.info = std::move(result->info);
        program.info.emit_fetch_shader = nullptr;
        program.info.emit_vertex_sharps = {};
    }
    result->spec.info = &program.info;
    program.AddPermut(result->module, std::move(result->spec));
    if (result->collect) {
        DebugState.CollectShader(
            GetShaderName(program.info.hw_stage, program.info.pgm_hash, result->perm_idx),
            program.info.sw_stage, result->module, result->spv, result->code,
            result->patch ? *result->patch : std::span<const u32>{}, result->is_patched);
    }
    return true;
}

// Single publish point for every GetProgram exit: infos/modules feed the pipeline lookups,
// the fetch shader ref the vertex format walk; compute stages carry none.
SHAD_FORCE_INLINE u64 PipelineCache::Publish(u32 out_slot, SwStage l_stage,
                                             const Shader::Info* out_info, vk::ShaderModule module,
                                             const Program* pgm, u32 perm_idx, u64 hash) {
    DEBUG_ASSERT(out_slot < MaxShaderStages);
    infos[out_slot] = out_info;
    modules[out_slot] = module;
    const FetchShaderRef ref{pgm, perm_idx};
    if (l_stage != SwStage::Compute && ref) {
        fetch_shader_ref = ref;
    }
    return hash;
}

// The first-ever build of a program: a few hundred calls per session, each
// carrying a StageSpecialization that must not sit in GetProgram's frame.
u64 PipelineCache::CreateProgramSlow(HwStage stage, SwStage l_stage,
                                     const Shader::ShaderParams& params,
                                     Shader::Backend::Bindings& binding, u32 out_slot,
                                     std::unique_ptr<Program>& created_slot, StageIdentity& id) {
    const auto& runtime_info = runtime_infos[static_cast<u32>(l_stage)];
    created_slot = std::make_unique<Program>(stage, l_stage, params);
    id.program = created_slot.get();
    id.program_hash = params.hash;
    if (async_shader_recompiling && stage != HwStage::Compute && !DrawsPhoto()) {
        const auto perm_hash = HashCombine(params.hash, 0);
        if (!CompileProgramOnWorker(*created_slot, stage, l_stage, params, binding, nullptr, 0,
                                    perm_hash)) {
            return Publish(out_slot, l_stage, nullptr, {}, nullptr, 0u, 0);
        }
        // Points the info the compile published at the live user data registers.
        auto& info = created_slot->info;
        info.user_data = params.user_data;
        info.RefreshFlatBuf();
        return Publish(out_slot, l_stage, &info, created_slot->modules[0].module,
                       created_slot.get(), 0u, perm_hash);
    }
    auto start = binding;
    auto ri_compile = runtime_info;
    const auto module = CompileModule(created_slot->info, ri_compile, params.code, 0, binding);
    NoteSharpVerdicts(created_slot->info);
    auto spec = Shader::StageSpecialization(created_slot->info, ri_compile, profile, start);
    const auto perm_hash = HashCombine(params.hash, 0);

    if (spec_fp_cache) {
        spec.ComputeSig();
    }
    RegisterShaderMeta(created_slot->info, spec.fetch_shader_data, spec, perm_hash, 0);
    created_slot->AddPermut(module, std::move(spec));
    return Publish(out_slot, l_stage, &created_slot->info, module, created_slot.get(), 0u,
                   perm_hash);
}

u64 PipelineCache::GetProgram(HwStage stage, SwStage l_stage, const Shader::ShaderParams& params,
                              Shader::Backend::Bindings& binding, u32 out_slot) {
    const bool non_tess =
        l_stage != SwStage::TessellationControl && l_stage != SwStage::TessellationEval;
    auto& ri_slot = ri_stamp[static_cast<u32>(l_stage)];
    if (slot_prefetch && non_tess) {
        // Warms the slot lines the fold reads and writes: the header and the
        // first 256 bytes of the key, issued ahead of the runtime info and
        // the gather.
        const auto* p = reinterpret_cast<const char*>(&gather_slots[static_cast<u32>(l_stage)]);
        for (u32 i = 0; i < 5; ++i) {
            __builtin_prefetch(p + i * 64, 1, 3);
        }
    }
    const bool stampable =
        ri_stamp_gate && (stage == HwStage::Vertex || stage == HwStage::Fragment);
    const u64 reg_stamp = stampable ? liverpool->GetGfxStateStamp() : 0;
    if (!stampable || !ri_slot.valid || ri_slot.stamp != reg_stamp ||
        ri_slot.stage != static_cast<u8>(stage) ||
        (stage == HwStage::Vertex && ri_slot.indirect_key != indirect_key_)) {
        if (!ri_input_memo || !MemoRuntimeInfo(stage, l_stage, ri_slot)) {
            BuildRuntimeInfo(stage, l_stage);
            ri_memo_last[static_cast<u32>(l_stage)] = nullptr;
            ri_slot.hash_valid = false;
        }
        ri_slot.stamp = reg_stamp;
        ri_slot.stage = static_cast<u8>(stage);
        ri_slot.indirect_key = indirect_key_;
        ri_slot.valid = stampable;
    }
    // Reference, not a copy: the member lives until the next BuildRuntimeInfo. Compile
    // branches copy it first because CompileModule rewrites tess/fragment fields through its
    // reference, and a new program's spec must be built from that same mutated copy.
    const auto& runtime_info = runtime_infos[static_cast<u32>(l_stage)];
    auto& id = stage_identity[static_cast<u32>(l_stage)];
    Program* program = id.program && id.program_hash == params.hash ? id.program : nullptr;
    if (program) {
        ++pgmid_map_hits;
    } else {
        ++pgmid_map_probes;
        auto [it_pgm, new_program] = program_cache.try_emplace(params.hash);
        if (new_program) {
            return CreateProgramSlow(stage, l_stage, params, binding, out_slot, it_pgm.value(), id);
        }
        program = it_pgm.value().get();
        id.program = program;
        id.program_hash = params.hash;
    }
    if (program->pending_compilation && !PublishPendingCompilation(*program) &&
        program->modules.empty()) [[unlikely]] {
        return Publish(out_slot, l_stage, nullptr, {}, nullptr, 0u, 0);
    }
    auto& info = program->info;
    info.pgm_base = params.Base(); // Needs to be actualized for inline cbuffer address fixup
    info.user_data = params.user_data;
    info.RefreshFlatBuf();

    // Spec-fingerprint tier: catches the per-draw UBO-pointer churn a raw user_data key cannot
    // (the raw bytes change every draw, the spec result does not). A hit skips the
    // StageSpecialization rebuild below entirely. HS/DS are excluded - their spec folds tess
    // constant-buffer contents this key cannot cover. spec_fp is reused at the populate site
    // after resolution; it stays 0 when the tier did not run.
    u64 spec_fp = 0;
    const bool spec_fp_eligible = spec_fp_cache && non_tess;
    size_t key_len = 0;
    if (spec_fp_eligible && !program->modules.empty()) {
        // Raw-byte hash of the persistent member: its padding is stable across calls, so a
        // padding mismatch can only over-discriminate into a miss.
        u64 ri_fp_hash;
        if (ri_slot.hash_valid) {
            ri_fp_hash = ri_slot.ri_fp_hash;
        } else {
            ri_fp_hash = RuntimeInfoProxyHash(runtime_info);
            ++specfp_ri_rehash;
            ri_slot.ri_fp_hash = ri_fp_hash;
            // The memo entry the member was restored from keeps the hash with
            // its bytes, so a later restore brings both back.
            auto* memo = ri_input_memo ? ri_memo_last[static_cast<u32>(l_stage)] : nullptr;
            if (memo) {
                memo->ri_fp_hash = ri_fp_hash;
                memo->hash_valid = true;
            }
            ri_slot.hash_valid = ri_slot.valid || memo != nullptr;
        }
        auto& slot = gather_slots[static_cast<u32>(l_stage)];
        const auto slot_hit = [&]() -> u64 {
            ++specfp_slot_hits;
            if (spec_fp_validate) {
                ValidateSpecHit(*program, slot.perm_idx, info, runtime_info, binding);
            }
            info.AddBindings(binding);
            return Publish(out_slot, l_stage, &program->info, slot.module, program, slot.perm_idx,
                           slot.perm_hash);
        };
        if (spec_key_fused) {
            // Whenever slot.program is set, slot.buf holds that program's key;
            // the gather writes the slot before the header fields describe it,
            // and nothing inside this window resolves the same stage again.
            const bool pre_same = slot.program == program && slot.pipe_gen == lookup_pipe_gen_;
            u64 diff = 0;
            // The flat window RefreshFlatBuf just produced, read only when the memo is on so the
            // off arm keeps today's instruction stream. Walker-less programs alias the 16
            // user-data registers; a walker's first destination dword is NUM_USER_DATA_REGS, so
            // the window always starts with those same registers either way.
            bool walker = false;
            u32 flat_dw = Shader::NUM_USER_DATA_REGS;
            if (gather_input_memo) {
                walker = info.srt_info.walker_func != nullptr;
                if (walker) {
                    flat_dw = info.srt_info.flattened_bufsize_dw;
                }
            }
            if (gather_input_memo && pre_same && slot.in_program == program) {
                // Byte identity over every input the key's descriptor sections read is strictly
                // stronger than the fold's masked compare, so the recorded permutation is the one
                // the gather would have resolved to. Conjuncts are ordered cheapest-first: the
                // scalar mismatch is the common one.
                ++gim_probes;
                gim_wprobes += walker;
                gim_dw += flat_dw;
                if (slot.in_len == flat_dw && slot.in_pgm_base == info.pgm_base &&
                    slot.in_ri_hash == ri_fp_hash && slot.in_bind[0] == binding.unified &&
                    slot.in_bind[1] == binding.buffer &&
                    std::memcmp(slot.in_flat.data(), info.flat_ud, size_t{flat_dw} * sizeof(u32)) ==
                        0) {
                    ++gim_hits;
                    gim_whits += walker;
                    ++specfp_slot_hits;
                    specfp_slot_pf += slot_prefetch;
                    info.AddBindings(binding);
                    return Publish(out_slot, l_stage, &program->info, slot.module, program,
                                   slot.perm_idx, slot.perm_hash);
                }
            }
            if (spec_fp_validate) {
                // The tripwire keeps the bytes the gather replaces, so the
                // accumulator is checked against them and not against the
                // sharps, which guest threads rewrite concurrently.
                std::memcpy(key_scratch.data(), slot.buf.data(), slot.buf.size());
            }
            key_len = GatherSpecKeyImpl<true>(info, *program, ri_fp_hash, binding, slot.buf.data(),
                                              true, &diff);
            ++specfp_fused;
            if (key_len == 0) {
                // A partial key sits in the slot and no field describes it.
                slot.program = nullptr;
                slot.in_program = nullptr;
            } else {
                if (gather_input_memo) {
                    // Record what this call's key was gathered from, next to the key itself: every
                    // later exit leaves slot.program either null or describing this permutation,
                    // so pre_same certifies the record the same way it certifies the key. A
                    // vertex stage with a fetch shader never arms - its attribute section walks
                    // the guest fetch table through a pointer in user data, which no flat-byte
                    // compare covers - and neither does a program whose sharps could reach past
                    // the recorded window.
                    const bool attr_key =
                        info.hw_stage == Shader::HwStage::Vertex && info.has_fetch_shader;
                    const bool arm = !attr_key && GatherMemoWindowOk(*program, info, flat_dw);
                    gim_big += !attr_key && flat_dw > kGatherMemoDw;
                    if (arm) {
                        std::memcpy(slot.in_flat.data(), info.flat_ud,
                                    size_t{flat_dw} * sizeof(u32));
                        slot.in_len = flat_dw;
                        slot.in_pgm_base = info.pgm_base;
                        slot.in_ri_hash = ri_fp_hash;
                        slot.in_bind = {binding.unified, binding.buffer};
                        ++gim_recs;
                    }
                    slot.in_program = arm ? program : nullptr;
                }
                if (spec_fp_validate) {
                    NoteFusedDiff(key_scratch.data(), slot.buf.data(), key_len, diff);
                }
                specfp_inplace_bytes += key_len;
                specfp_slot_pf += slot_prefetch;
                if (pre_same && slot.len == key_len && diff == 0) {
                    return slot_hit();
                }
                slot.program = nullptr;
                spec_fp = XXH3_64bits(slot.buf.data(), key_len);
                spec_fp = spec_fp ? spec_fp : 1;
            }
        } else if (spec_fp_canonical != 0) {
            key_len = GatherSpecKey(info, *program, ri_fp_hash, binding, key_scratch.data(),
                                    spec_key_align);
            if (key_len != 0 && spec_fp_canonical == 2) {
                const bool same = slot.program == program && slot.len == key_len &&
                                  slot.pipe_gen == lookup_pipe_gen_;
                bool hit;
                if (spec_fp_slot_inplace) {
                    // The fold rewrites the slot on every resolve, so the key
                    // the fill below records is the key the slot holds; a miss
                    // leaves a key no slot field describes until then.
                    const u64 diff = FoldKeyIntoSlot(slot.buf.data(), key_scratch.data(), key_len);
                    hit = same && diff == 0;
                    if (!hit) {
                        slot.program = nullptr;
                    }
                    specfp_inplace_bytes += key_len;
                    specfp_slot_pf += slot_prefetch;
                } else {
                    hit = same && std::memcmp(slot.buf.data(), key_scratch.data(), key_len) == 0;
                }
                if (hit) {
                    return slot_hit();
                }
            }
            if (key_len != 0) {
                spec_fp = XXH3_64bits(key_scratch.data(), key_len);
                spec_fp = spec_fp ? spec_fp : 1;
            }
        } else {
            spec_fp = ComputeSpecProxyFp(info, program->modules[0].spec.fetch_shader_data,
                                         ri_fp_hash, binding);
        }
        // A resolved hit: the MRU carries the module so the strided Module
        // load is skipped on repeats, and value 2 records the key.
        const auto resolved = [&](size_t hit_idx, vk::ShaderModule module) {
            const u64 hit_hash = HashCombine(params.hash, hit_idx);
            if (spec_fp_canonical != 0) {
                program->mru.module = module;
                program->mru.pipe_gen = lookup_pipe_gen_;
                if (spec_fp_canonical == 2) {
                    slot.program = program;
                    slot.pipe_gen = lookup_pipe_gen_;
                    slot.perm_hash = hit_hash;
                    slot.module = module;
                    slot.perm_idx = static_cast<u32>(hit_idx);
                    slot.len = static_cast<u32>(key_len);
                    if (!spec_fp_slot_inplace) {
                        std::memcpy(slot.buf.data(), key_scratch.data(), key_len);
                    }
                }
                if (spec_fp_validate) {
                    ValidateSpecHit(*program, static_cast<u32>(hit_idx), info, runtime_info,
                                    binding);
                }
            }
            info.AddBindings(binding);
            program->last_hit_perm = static_cast<u32>(hit_idx);
            return Publish(out_slot, l_stage, &program->info, module, program,
                           static_cast<u32>(hit_idx), hit_hash);
        };
        // MRU front: consecutive draws overwhelmingly repeat the fingerprint,
        // and this compare reads a line the probe already has hot.
        if (spec_fp != 0) [[likely]] {
            if (program->mru.fp == spec_fp && program->mru.perm_idx < program->modules.size())
                [[likely]] {
                const size_t hit_idx = program->mru.perm_idx;
                ++specfp_mru_hits;
                const vk::ShaderModule module =
                    spec_fp_canonical != 0 && program->mru.pipe_gen == lookup_pipe_gen_
                        ? program->mru.module
                        : program->modules[hit_idx].module;
                return resolved(hit_idx, module);
            }
            if (spec_fp_front) {
                auto& fr = program->front;
                if (fr.pipe_gen == lookup_pipe_gen_) {
                    u32 mask = 0;
                    for (u32 i = 0; i < Program::kSpecFpFront; ++i) {
                        mask |= static_cast<u32>(fr.fp[i] == spec_fp) << i;
                    }
                    if (mask != 0) {
                        const u32 i = std::countr_zero(mask);
                        const size_t hit_idx = fr.perm_idx[i];
                        if (hit_idx < program->modules.size()) {
                            ++specfp_front_hits;
                            program->mru.fp = spec_fp;
                            program->mru.perm_idx = static_cast<u32>(hit_idx);
                            return resolved(hit_idx, fr.module[i]);
                        }
                    }
                }
            } else if (spec_fp_canonical != 0 && program->mru2.fp == spec_fp &&
                       program->mru2.perm_idx < program->modules.size()) {
                program->SwapMru();
                const size_t hit_idx = program->mru.perm_idx;
                ++specfp_mru2_hits;
                const vk::ShaderModule module = program->mru.pipe_gen == lookup_pipe_gen_
                                                    ? program->mru.module
                                                    : program->modules[hit_idx].module;
                return resolved(hit_idx, module);
            }
            // No lazy allocation here: a table allocated at this probe would be
            // value-initialised, so the probe that triggered it always misses. The populate
            // site in ResolvePermutationSlow allocates for itself.
            if (program->spec_fp_lru) {
                const u32 fp_slot = static_cast<u32>(spec_fp) & (Program::kSpecFpCacheSize - 1);
                const auto& fe = (*program->spec_fp_lru)[fp_slot];
                if (fe.fp == spec_fp && fe.perm_idx < program->modules.size()) [[likely]] {
                    const size_t hit_idx = fe.perm_idx;
                    ++specfp_table_hits;
                    if (spec_fp_front) {
                        program->FrontInsert(spec_fp, fe.perm_idx, program->modules[hit_idx].module,
                                             lookup_pipe_gen_);
                    } else if (spec_fp_canonical != 0) {
                        program->DemoteMru();
                    }
                    program->mru.fp = spec_fp;
                    program->mru.perm_idx = fe.perm_idx;
                    return resolved(hit_idx, program->modules[hit_idx].module);
                }
            }
        }
    }
    return ResolvePermutationSlow(stage, l_stage, params, binding, out_slot, program, spec_fp,
                                  key_len);
}

u64 PipelineCache::ResolvePermutationSlow(HwStage stage, SwStage l_stage,
                                          const Shader::ShaderParams& params,
                                          Shader::Backend::Bindings& binding, u32 out_slot,
                                          Program* program, u64 spec_fp, size_t key_len) {
    auto& info = program->info;
    const auto& runtime_info = runtime_infos[static_cast<u32>(l_stage)];
    auto& spec = spec_scratch;
    spec.Rebuild(info, runtime_info, profile, binding);
#ifdef _DEBUG
    {
        // A fresh construction must match the rebuilt scratch member for member.
        const Shader::StageSpecialization ref_spec(info, runtime_info, profile, binding);
        DEBUG_ASSERT(ref_spec.info == spec.info && ref_spec.runtime_info == spec.runtime_info &&
                     ref_spec.bitset == spec.bitset &&
                     ref_spec.fetch_shader_data == spec.fetch_shader_data &&
                     ref_spec.vs_attribs == spec.vs_attribs && ref_spec.buffers == spec.buffers &&
                     ref_spec.images == spec.images && ref_spec.fmasks == spec.fmasks &&
                     ref_spec.samplers == spec.samplers && ref_spec.start == spec.start);
    }
#endif

    size_t perm_idx = program->modules.size();
    u64 perm_hash = HashCombine(params.hash, perm_idx);

    vk::ShaderModule module{};
    size_t hit_idx = std::numeric_limits<size_t>::max();

    if (spec_fp_cache) {
        // Fast path: a (sig, sig2) pair stands in for the deep spec comparison the legacy
        // branch runs.
        spec.ComputeSig();
        if (const auto it_sig = program->perm_index_by_sig.find(spec.sig);
            it_sig != program->perm_index_by_sig.end() &&
            it_sig->second < program->modules.size()) {
            const auto& ms = program->modules[it_sig->second].spec;
            if (ms.sig == spec.sig && ms.sig2 == spec.sig2) [[likely]] {
                hit_idx = it_sig->second;
            }
        }
        if (hit_idx == std::numeric_limits<size_t>::max()) {
            // perm_index_by_sig keeps only the first index per sig (AddPermut), so a sig
            // collision still needs the scan.
            for (size_t i = 0; i < program->modules.size(); ++i) {
                const auto& ms = program->modules[i].spec;
                if (ms.sig == spec.sig && ms.sig2 == spec.sig2) {
                    hit_idx = i;
                    break;
                }
            }
            if (hit_idx == std::numeric_limits<size_t>::max()) {
                // The signatures hash more bytes than the structural compare tests, so a
                // permutation can go unrecognised by (sig, sig2) while being the same
                // specialization; compiling it again stores a duplicate the warm-up later
                // refuses to preload. Settle a miss structurally before compiling.
                const auto it = std::ranges::find(program->modules, spec, &Program::Module::spec);
                if (it != program->modules.end()) {
                    hit_idx = static_cast<size_t>(std::distance(program->modules.begin(), it));
                }
            }
            if (hit_idx != std::numeric_limits<size_t>::max()) {
                // Keep the map warm for future lookups.
                program->perm_index_by_sig.try_emplace(spec.sig, hit_idx);
            }
        }
    } else {
        if (spec_mru_perm_probe) {
            // Probes the previously matched permutation with the same predicate and
            // orientation the linear search below uses.
            const u32 mru = program->last_hit_perm;
            if (mru < program->modules.size() && program->modules[mru].spec == spec) {
                hit_idx = mru;
            }
        }
        if (hit_idx == std::numeric_limits<size_t>::max()) {
            const auto it = std::ranges::find(program->modules, spec, &Program::Module::spec);
            if (it != program->modules.end()) {
                hit_idx = static_cast<size_t>(std::distance(program->modules.begin(), it));
            }
        }
    }
    if (hit_idx == std::numeric_limits<size_t>::max()) {
        // One permutation of a program compiles at a time.
        if (program->pending_compilation) {
            return Publish(out_slot, l_stage, nullptr, {}, nullptr, 0u, 0);
        }
        if (async_shader_recompiling && stage != HwStage::Compute && !DrawsPhoto()) {
            RegisterShaderMeta(info, spec.fetch_shader_data, spec, perm_hash, perm_idx);
            if (!CompileProgramOnWorker(*program, stage, l_stage, params, binding, &spec, perm_idx,
                                        perm_hash)) {
                return Publish(out_slot, l_stage, nullptr, {}, nullptr, 0u, 0);
            }
            module = program->modules[perm_idx].module;
        } else {
            auto new_info = Shader::Info(stage, l_stage, params);
            auto ri_compile = runtime_info;
            module = CompileModule(new_info, ri_compile, params.code, perm_idx, binding);

            RegisterShaderMeta(info, spec.fetch_shader_data, spec, perm_hash, perm_idx);
            program->AddPermut(module, std::move(spec));
        }
    } else {
        info.AddBindings(binding);
        module = program->modules[hit_idx].module;
        perm_idx = hit_idx;
        perm_hash = HashCombine(params.hash, perm_idx);
    }
    // Record spec fingerprint -> perm_idx: the next draw with structurally identical
    // sharps skips the rebuild. spec_fp != 0 only in the eligible tier.
    if (spec_fp != 0) {
        const u32 fp_slot = static_cast<u32>(spec_fp) & (Program::kSpecFpCacheSize - 1);
        if (!program->spec_fp_lru) {
            program->spec_fp_lru = std::make_unique<
                std::array<Program::SpecFpCacheEntry, Program::kSpecFpCacheSize>>();
        }
        (*program->spec_fp_lru)[fp_slot] = Program::SpecFpCacheEntry{
            .fp = spec_fp,
            .perm_idx = static_cast<u32>(perm_idx),
        };
        if (spec_fp_front) {
            program->FrontInsert(spec_fp, static_cast<u32>(perm_idx), module, lookup_pipe_gen_);
        } else if (spec_fp_canonical != 0) {
            program->DemoteMru();
        }
        program->mru.fp = spec_fp;
        program->mru.perm_idx = static_cast<u32>(perm_idx);
        if (spec_fp_canonical != 0) {
            ++specfp_rebuilds;
            program->mru.module = module;
            program->mru.pipe_gen = lookup_pipe_gen_;
            if (spec_fp_canonical == 2) {
                auto& slot = gather_slots[static_cast<u32>(l_stage)];
                slot.program = program;
                slot.pipe_gen = lookup_pipe_gen_;
                slot.perm_hash = perm_hash;
                slot.module = module;
                slot.perm_idx = static_cast<u32>(perm_idx);
                slot.len = static_cast<u32>(key_len);
                if (!spec_fp_slot_inplace) {
                    std::memcpy(slot.buf.data(), key_scratch.data(), key_len);
                }
            }
        }
    }
    program->last_hit_perm = static_cast<u32>(perm_idx);
    return Publish(out_slot, l_stage, &program->info, module, program, static_cast<u32>(perm_idx),
                   perm_hash);
}

std::optional<vk::ShaderModule> PipelineCache::ReplaceShader(vk::ShaderModule module,
                                                             std::span<const u32> spv_code) {
    {
        // A worker may be compiling a pipeline from the module replaced here.
        std::unique_lock lock{compile_mutex};
        compile_idle_cv.wait(
            lock, [this] { return compile_tasks.empty() && compile_tasks_in_flight == 0; });
    }
    std::optional<vk::ShaderModule> new_module{};
    for (const auto& [_, program] : program_cache) {
        for (auto& m : program->modules) {
            if (m.module == module) {
                const auto& d = instance.GetDevice();
                d.destroyShaderModule(m.module);
                m.module = CompileSPV(spv_code, d);
                new_module = m.module;
                // Index-keyed memos (spec_fp_lru, perm_index_by_sig) survive the in-place
                // swap; the pipe_gen bump below covers the pipeline memo.
            }
        }
    }
    if (module_related_pipelines.contains(module)) {
        auto& pipeline_keys = module_related_pipelines[module];
        // Recorded draws may still bind the pipelines; they die once the GPU passed them.
        for (auto& key : pipeline_keys) {
            if (std::holds_alternative<GraphicsPipelineKey>(key)) {
                auto& graphics_key = std::get<GraphicsPipelineKey>(key);
                if (auto it = graphics_pipelines.find(graphics_key);
                    it != graphics_pipelines.end()) {
                    {
                        std::scoped_lock lk{retired_pipelines_mutex};
                        retired_pipelines.push_back(std::move(it.value()));
                    }
                    scheduler.DeferOperation([this] {
                        std::scoped_lock lk{retired_pipelines_mutex};
                        retired_pipelines.pop_front();
                    });
                    graphics_pipelines.erase(it);
                }
            } else if (std::holds_alternative<ComputePipelineKey>(key)) {
                auto& compute_key = std::get<ComputePipelineKey>(key);
                if (auto it = compute_pipelines.find(compute_key); it != compute_pipelines.end()) {
                    {
                        std::scoped_lock lk{retired_pipelines_mutex};
                        retired_pipelines.push_back(std::move(it.value()));
                    }
                    scheduler.DeferOperation([this] {
                        std::scoped_lock lk{retired_pipelines_mutex};
                        retired_pipelines.pop_front();
                    });
                    compute_pipelines.erase(it);
                }
            }
        }
    }
    Skipcache::Framework::Instance().BumpPipeGen();
    return new_module;
}

std::string PipelineCache::GetShaderName(Shader::HwStage stage, u64 hash,
                                         std::optional<size_t> perm) {
    if (perm) {
        return fmt::format("{}_{:#018x}_{}", stage, hash, *perm);
    }
    return fmt::format("{}_{:#018x}", stage, hash);
}

void PipelineCache::DumpShader(std::span<const u32> code, u64 hash, Shader::HwStage stage,
                               size_t perm_idx, std::string_view ext) {
    if (!EmulatorSettings.IsDumpShaders()) {
        return;
    }

    using namespace Common::FS;
    const auto dump_dir = GetUserPath(PathType::ShaderDir) / "dumps";
    if (!std::filesystem::exists(dump_dir)) {
        std::filesystem::create_directories(dump_dir);
    }
    const auto filename = fmt::format("{}.{}", GetShaderName(stage, hash, perm_idx), ext);
    const auto file = IOFile{dump_dir / filename, FileAccessMode::Create};
    file.WriteSpan(code);
}

std::optional<std::vector<u32>> PipelineCache::GetShaderPatch(u64 hash, Shader::HwStage stage,
                                                              size_t perm_idx,
                                                              std::string_view ext) {

    using namespace Common::FS;
    const auto patch_dir = GetUserPath(PathType::ShaderDir) / "patch";
    if (!std::filesystem::exists(patch_dir)) {
        std::filesystem::create_directories(patch_dir);
    }
    const auto filename = fmt::format("{}.{}", GetShaderName(stage, hash, perm_idx), ext);
    const auto filepath = patch_dir / filename;
    if (!std::filesystem::exists(filepath)) {
        return {};
    }
    const auto file = IOFile{patch_dir / filename, FileAccessMode::Read};
    std::vector<u32> code(file.GetSize() / sizeof(u32));
    file.Read(code);
    return code;
}
} // namespace Vulkan
