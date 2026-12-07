// SPDX-FileCopyrightText: Copyright 2024-2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <bit>
#include <cstring>
#include <limits>

#include <xxhash.h>

#include <magic_enum/magic_enum.hpp>
#include "common/assert.h"
#include "common/debug.h"
#include "common/div_ceil.h"
#include "common/gravity_rush.h"
#include "common/rdtsc.h"
#include "common/scope_exit.h"
#include "core/emulator_settings.h"
#include "core/memory/kernel.h"
#include "video_core/amdgpu/liverpool.h"
#include "video_core/buffer_cache/buffer_cache.h"
#include "video_core/page_manager.h"
#include "video_core/renderer_vulkan/liverpool_to_vk.h"
#include "video_core/renderer_vulkan/vk_instance.h"
#include "video_core/renderer_vulkan/vk_runtime.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/skipcache/skipcache.h"
#include "video_core/texture_cache/host_compatibility.h"
#include "video_core/texture_cache/photo_readback.h"
#include "video_core/texture_cache/texture_cache.h"
#include "video_core/texture_cache/tile_manager.h"

namespace VideoCore {

static constexpr u32 MAX_IMAGES = std::numeric_limits<u16>::max();
static constexpr u32 MAX_IMAGE_VIEWS = std::numeric_limits<u16>::max();
static constexpr u32 MAX_SAMPLERS = std::numeric_limits<u16>::max();

namespace {
constexpr u32 ClampMemoWays(u32 v) {
    return v == 0 ? 0 : v >= 4 ? 4 : v >= 2 ? 2 : 1;
}
// 1024 keeps the direct-mapped mask in range, 32768 keeps memo_slot in u16.
constexpr u32 ClampMemoEntries(u32 v) {
    return v == 0 ? 2048u : std::bit_floor(std::clamp<u32>(v, 1024u, 32768u));
}
constexpr u8 ViewKeyOf(const TextureCache::ImageDesc& desc) {
    return static_cast<u8>(desc.deferred_is_depth) |
           static_cast<u8>(static_cast<u8>(desc.deferred_is_array) << 1);
}
} // namespace

static u64 HashBackingMemory(VAddr virtual_addr, u64 size) {
    static constexpr std::array<u8, Core::GUEST_PAGE_SIZE> zeros{};
    auto* state = XXH3_createState();
    const auto& backing_pages = Core::Memory::Instance()->GetAddressSpace().BackingPages();
    XXH3_64bits_reset(state);
    while (size) {
        const u64 page = virtual_addr >> Core::GUEST_PAGE_BITS;
        const u64 offset_in_page = virtual_addr & (Core::GUEST_PAGE_SIZE - 1);
        const u64 hash_size = std::min<u64>(Core::GUEST_PAGE_SIZE - offset_in_page, size);
        if (auto* entry = backing_pages.find(page); entry && *entry) {
            XXH3_64bits_update(state, *entry + offset_in_page, hash_size);
        } else {
            XXH3_64bits_update(state, zeros.data(), hash_size);
        }
        size -= hash_size;
        virtual_addr += hash_size;
    }
    const u64 hash = XXH3_64bits_digest(state);
    XXH3_freeState(state);
    return hash;
}

TextureCache::TextureCache(const Vulkan::Instance& instance_, Vulkan::Scheduler& scheduler_,
                           Vulkan::Runtime& runtime_, AmdGpu::Liverpool* liverpool_,
                           BufferCache& buffer_cache_, PageManager& page_manager_)
    : find_image_memo_(ClampMemoEntries(EmulatorSettings.GetFindimgMemoEntries())),
      instance{instance_}, scheduler{scheduler_}, runtime{runtime_}, liverpool{liverpool_},
      buffer_cache{buffer_cache_}, page_manager{page_manager_}, slot_images{MAX_IMAGES},
      slot_image_views{MAX_IMAGE_VIEWS}, slot_samplers{MAX_SAMPLERS},
      blit_helper{instance, scheduler},
      tile_manager{instance, scheduler, runtime, buffer_cache.GetStreamBuffer()},
      // Gravity Rush Remastered always reads linear images back asynchronously and Gravity Rush 2
      // never reads them back, whatever the settings say.
      readback_linear_images{
          (EmulatorSettings.IsReadbackLinearImagesEnabled() || Common::IsGravityRushRemastered()) &&
          !Common::IsGravityRush2()},
      readback_linear_images_async{
          readback_linear_images &&
          (EmulatorSettings.IsReadbackLinearImagesAsync() || Common::IsGravityRushRemastered())},
      image_fast_state{EmulatorSettings.IsImageFastState()},
      view_memo{EmulatorSettings.IsTextureViewMemo()},
      findimg_trust_gen{EmulatorSettings.IsFindimgTrustGen()},
      findimg_range_inval{EmulatorSettings.IsFindimgRangeInvalidate() && findimg_trust_gen},
      memo_first{EmulatorSettings.IsFindimgMemoFirst()},
      bind_noop{EmulatorSettings.IsBindNoopMemo() && view_memo},
      image_update_direct{EmulatorSettings.IsImageUpdateDirect() && image_fast_state},
      lru_lazy_touch{EmulatorSettings.IsTextureLruLazyTouch()},
      invalidate_filter{EmulatorSettings.IsTextureInvalidateFilter()},
      memo_ways{ClampMemoWays(EmulatorSettings.GetFindimgMemoWays())},
      memo_set_shift{static_cast<u32>(
          64 - std::countr_zero(u64{find_image_memo_.size() / std::max<u32>(memo_ways, 1u)}))},
      // The side array exists only under the setting: with it off nothing is
      // allocated and no populate ever stores a range.
      memo_range_(findimg_range_inval ? find_image_memo_.size() : 0) {

    invalidate_cover_ = std::make_unique<std::atomic<u64>[]>(CoverWords);
    addr_filter_.resize(slot_images.MaxIndexCapacity());
    if (EmulatorSettings.IsImageUpdateDirect() && !image_update_direct) {
        LOG_WARNING(Render_Vulkan,
                    "direct image updates need image_fast_state; the dedup probe runs unchanged");
    }
    if (EmulatorSettings.IsFindimgRangeInvalidate() && !findimg_range_inval) {
        LOG_WARNING(Render_Vulkan, "range-scoped memo invalidation needs findimg_trust_gen; the "
                                   "global texture generation keeps invalidating the whole memo");
    }
    if (EmulatorSettings.IsBindNoopMemo() && !bind_noop) {
        LOG_WARNING(Render_Vulkan,
                    "bind no-op memo needs texture_view_memo; the transit probe runs unchanged");
    }
    if (Common::IsGravityRushRemastered()) {
        LOG_INFO(Render_Vulkan, "Gravity Rush Remastered: linear images are read back "
                                "asynchronously");
    } else if (Common::IsGravityRush2()) {
        LOG_INFO(Render_Vulkan, "Gravity Rush 2: linear images are not read back");
    }
    u32 max_samplers = instance.GetMaxSamplerAllocationCount();
    trigger_gc_samplers = max_samplers * 3 / 4;
    pressure_gc_samplers = max_samplers * 7 / 8;
    critical_gc_samplers = max_samplers * 15 / 16;

    // Set up garbage collection parameters.
    if (!instance.CanReportMemoryUsage()) {
        trigger_gc_memory = 0;
        pressure_gc_memory = DEFAULT_PRESSURE_GC_MEMORY;
        critical_gc_memory = DEFAULT_CRITICAL_GC_MEMORY;
        return;
    }

    const s64 device_local_memory = static_cast<s64>(instance.GetTotalMemoryBudget());
    const s64 min_spacing_expected = device_local_memory - 1_GB;
    const s64 min_spacing_critical = device_local_memory - 512_MB;
    const s64 mem_threshold = std::min<s64>(device_local_memory, TARGET_GC_THRESHOLD);
    const s64 min_vacancy_expected = (6 * mem_threshold) / 10;
    const s64 min_vacancy_critical = (2 * mem_threshold) / 10;
    const s64 min_pressure_floor =
        std::clamp<s64>(device_local_memory / 4, 256_MB, DEFAULT_PRESSURE_GC_MEMORY);
    const s64 min_critical_floor =
        std::clamp<s64>(device_local_memory / 2, 512_MB, DEFAULT_CRITICAL_GC_MEMORY);
    pressure_gc_memory = static_cast<u64>(
        std::max<s64>(std::min(device_local_memory - min_vacancy_expected, min_spacing_expected),
                      min_pressure_floor));
    critical_gc_memory = static_cast<u64>(
        std::max<s64>(std::min(device_local_memory - min_vacancy_critical, min_spacing_critical),
                      min_critical_floor));
    trigger_gc_memory = static_cast<u64>((device_local_memory - mem_threshold) / 2);
}

TextureCache::~TextureCache() = default;

void TextureCache::ProcessDownloadImages() {
    std::unique_lock lk{download_images_mutex};
    if (readback_linear_images_async) {
        bool recorded = false;
        for (const ImageId image_id : download_images) {
            recorded |= DownloadImageMemoryAsync(image_id);
        }
        download_images.clear();
        if (recorded) {
            // Makes the copies visible to the background writer's host reads.
            const vk::MemoryBarrier2 barrier = {
                .srcStageMask = vk::PipelineStageFlagBits2::eTransfer,
                .srcAccessMask = vk::AccessFlagBits2::eTransferWrite,
                .dstStageMask = vk::PipelineStageFlagBits2::eHost,
                .dstAccessMask = vk::AccessFlagBits2::eHostRead,
            };
            scheduler.CommandBuffer().pipelineBarrier2(vk::DependencyInfo{
                .memoryBarrierCount = 1,
                .pMemoryBarriers = &barrier,
            });
        }
        return;
    }
    if (download_images.empty()) {
        return;
    }
    for (const ImageId image_id : download_images) {
        DownloadImageMemory(image_id);
    }
    download_images.clear();
    const u64 t0 = Common::FencedRDTSC();
    scheduler.Finish();
    scheduler.RecordWait(Vulkan::Scheduler::WaitSite::DownloadImage, Common::FencedRDTSC() - t0);
    scheduler.DrainPendingOperations();
}

void TextureCache::DownloadImageMemory(ImageId image_id, DownloadMemoryFlags flags) {
    Image& image = slot_images[image_id];
    if (False(image.flags & ImageFlagBits::GpuModified)) {
        return;
    }
    const auto image_addr = image.info.guest_address;
    const auto image_size = image.info.guest_size;
    const auto image_mips = image.info.resources.levels;
    const auto is_sync = True(flags & DownloadMemoryFlags::Sync);
    const auto is_priority = True(flags & DownloadMemoryFlags::Priority);
    const auto discard_buffer_cache = True(flags & DownloadMemoryFlags::DiscardBufferCache);
    ASSERT(!(is_sync && is_priority));

    u32 copy_size = 0;
    boost::container::small_vector<vk::BufferImageCopy, 8> buffer_copies;
    for (u32 mip = 0; mip < image_mips; ++mip) {
        const u32 width = std::max(image.info.size.width >> mip, 1u);
        const u32 height = std::max(image.info.size.height >> mip, 1u);
        const u32 depth =
            image.info.props.is_volume ? std::max(image.info.size.depth >> mip, 1u) : 1u;
        const auto [mip_size, mip_pitch, mip_height, mip_offset] = image.info.mips_layout[mip];
        const u32 extent_width = mip_pitch ? std::min<u32>(mip_pitch, width) : width;
        const u32 extent_height = mip_height ? std::min<u32>(mip_height, height) : height;
        buffer_copies.push_back(vk::BufferImageCopy{
            .bufferOffset = mip_offset,
            .bufferRowLength = mip_pitch,
            .bufferImageHeight = mip_height,
            .imageSubresource{
                .aspectMask = image.aspect_mask & ~vk::ImageAspectFlagBits::eStencil,
                .mipLevel = mip,
                .baseArrayLayer = 0,
                .layerCount = image.info.resources.layers,
            },
            .imageOffset = {0, 0, 0},
            .imageExtent = {extent_width, extent_height, depth},
        });
        copy_size += mip_size;
    }
    if (buffer_copies.empty()) {
        return;
    }
    ASSERT(copy_size <= image.info.guest_size);
    const auto download =
        runtime.GetStagingPool().Request(copy_size, MemoryType::HostCached, 16, !is_sync);

    tile_manager.TileImage(image, buffer_copies, download.buffer, download.offset);

    const auto write_data = [this, image_id, image_addr, copy_size, download, discard_buffer_cache,
                             is_sync] {
        download.Invalidate();
        Image& image = slot_images[image_id];
        {
            std::scoped_lock lk{image.mutex};
            MarkDirtyIfEdgesModified(image);
            if (False(image.flags & ImageFlagBits::Dirty)) {
                Core::Memory::Instance()->TryWriteBacking(std::bit_cast<u8*>(image_addr),
                                                          download.mapped, copy_size);
                Skipcache::Framework::Instance().BumpMemGen();
                if (discard_buffer_cache) {
                    buffer_cache.UnmarkRegionAsGpuModified(image_addr, copy_size, true);
                }
            }
        }
        if (!is_sync) {
            runtime.GetStagingPool().FreeDeferred(download);
        }
    };

    if (is_priority) {
        scheduler.DeferPriorityOperation(std::move(write_data));
    } else if (is_sync) {
        const u64 t0 = Common::FencedRDTSC();
        scheduler.Finish();
        scheduler.RecordWait(Vulkan::Scheduler::WaitSite::DownloadImage,
                             Common::FencedRDTSC() - t0);
        write_data();
    } else {
        scheduler.DeferOperation(std::move(write_data));
    }
}

bool TextureCache::DownloadImageMemoryAsync(ImageId image_id) {
    Image& image = slot_images[image_id];
    // Copies into a buffer need a single-sample image.
    if (False(image.flags & ImageFlagBits::GpuModified) || image.info.guest_address == 0 ||
        image.info.num_samples > 1) {
        return false;
    }
    const u32 download_size = image.info.pitch * image.info.size.height * image.info.size.depth *
                              image.info.resources.layers * (image.info.num_bits / 8);
    // A resolution-scaled image is larger than the guest allocation it would be written into.
    constexpr u64 MaxDownloadSize = 64_MB;
    if (download_size == 0 || download_size > image.info.guest_size ||
        download_size > MaxDownloadSize) {
        return false;
    }
    // Each copy gets its own staging buffer, so no later copy can reuse the bytes before the
    // background writer has read them.
    std::unique_ptr<Buffer> staging;
    {
        std::scoped_lock lk{async_staging_mutex};
        const auto it = std::ranges::find_if(async_staging_pool, [&](const auto& buffer) {
            return buffer->SizeBytes() >= download_size;
        });
        if (it != async_staging_pool.end()) {
            staging = std::move(*it);
            async_staging_pool.erase(it);
        }
    }
    if (!staging) {
        staging = std::make_unique<Buffer>(instance, 0,
                                           std::max<u64>(std::bit_ceil(u64{download_size}), 64_KB),
                                           MemoryType::HostCached, "Async Image Download");
    }
    const vk::BufferImageCopy image_download = {
        .bufferOffset = 0,
        .bufferRowLength = image.info.pitch,
        .bufferImageHeight = image.info.size.height,
        .imageSubresource =
            {
                .aspectMask = image.info.props.is_depth ? vk::ImageAspectFlagBits::eDepth
                                                        : vk::ImageAspectFlagBits::eColor,
                .mipLevel = 0,
                .baseArrayLayer = 0,
                .layerCount = image.info.resources.layers,
            },
        .imageOffset = {0, 0, 0},
        .imageExtent = {image.info.size.width, image.info.size.height, image.info.size.depth},
    };
    runtime.DownloadImage(&image, staging.get(), std::span{&image_download, 1});
    scheduler.DeferPriorityOperation([this, staging = std::move(staging),
                                      device_addr = image.info.guest_address,
                                      download_size]() mutable {
        staging->Invalidate(0, download_size);
        Core::Memory::Instance()->TryWriteBacking(std::bit_cast<u8*>(device_addr),
                                                  staging->mapped_data.data(), download_size);
        Skipcache::Framework::Instance().BumpMemGen();
        constexpr size_t MaxPooledBuffers = 8;
        constexpr u64 MaxPooledSize = 16_MB;
        std::scoped_lock lk{async_staging_mutex};
        if (async_staging_pool.size() < MaxPooledBuffers && staging->SizeBytes() <= MaxPooledSize) {
            async_staging_pool.push_back(std::move(staging));
        }
    });
    return true;
}

void TextureCache::MarkAsMaybeDirty(ImageId image_id, Image& image) {
    if (image.cpu_hash == 0) {
        // Initialize hash
        const u8* addr = std::bit_cast<u8*>(image.info.guest_address);
        image.cpu_hash = XXH3_64bits(addr, image.info.guest_size);
    }
    image.flags |= ImageFlagBits::MaybeCpuDirty;
    image.MarkFastStateDirty();
    UntrackImage(image_id);
}

void TextureCache::InvalidateMemory(VAddr addr, size_t size) {
    // The coverage probe runs ahead of the page table walk: most guest faults land in
    // memory no image covers, and the walk they would take visits nothing.
    // With the filter off the walk still runs and audits the probe.
    const bool covered = size == 0 || CoverAny(addr, size);
    invfilter_probes_.fetch_add(1, std::memory_order_relaxed);
    if (!covered) {
        invfilter_skips_.fetch_add(1, std::memory_order_relaxed);
        if (invalidate_filter) {
            return;
        }
    }
    const auto pages_start = PageManager::GetPageAddr(addr);
    const auto pages_end = PageManager::GetNextPageAddr(addr + size - 1);

    SmallVector<ImageId, 8> image_ids;
    ForEachImageInRegion(pages_start, pages_end - pages_start,
                         [&](ImageId image_id, Image&) { image_ids.push_back(image_id); });
    if (!covered && !image_ids.empty()) {
        invfilter_unsound_.fetch_add(1, std::memory_order_relaxed);
    }

    for (const auto image_id : image_ids) {
        Image& image = slot_images[image_id];
        std::scoped_lock lk{image.mutex};

        const auto image_begin = image.info.guest_address;
        const auto image_end = image.info.guest_address + image.info.guest_size;
        if (image.Overlaps(addr, size)) {
            // Modified region overlaps image, so the image was definitely accessed by this fault.
            // Untrack the image, so that the range is unprotected and the guest can write freely.
            image.flags |= ImageFlagBits::CpuDirty;
            image.MarkFastStateDirty();
            UntrackImage(image_id);
        } else if (pages_end < image_end) {
            // This page access may or may not modify the image.
            // We should not mark it as dirty now. If it really was modified
            // it will receive more invalidations on its other pages.
            // Remove tracking from this page only.
            UntrackImageHead(image_id);
        } else if (image_begin < pages_start) {
            // This page access does not modify the image but the page should be untracked.
            // We should not mark this image as dirty now. If it really was modified
            // it will receive more invalidations on its other pages.
            UntrackImageTail(image_id);
        } else {
            // Image begins and ends on this page so it can not receive any more invalidations.
            // We will check it's hash later to see if it really was modified.
            MarkAsMaybeDirty(image_id, image);
        }
    }
}

void TextureCache::InvalidateMemoryFromGPU(VAddr address, size_t max_size) {
    bool marked = false;
    // Mark the image at the written address, then follow images stored right after it
    // (e.g. the chroma planes after a luma plane).
    const VAddr end = address + max_size;
    VAddr next = address;
    while (next < end) {
        VAddr next_end = 0;
        ForEachImageWithAddress(next, [&](ImageId image_id, Image& image) {
            if (image.info.guest_address != next) {
                return;
            }
            // Ensure image is reuploaded when accessed again.
            image.flags |= ImageFlagBits::GpuDirty;
            image.MarkFastStateDirty();
            marked = true;
            next_end = std::max<VAddr>(next_end, next + image.info.guest_size);
        });
        next = next_end > next ? next_end : end;
    }
    // Every written storage buffer binding lands here; with no image marked
    // nothing the dirty generation guards has changed.
    if (marked) {
        Skipcache::Framework::Instance().BumpImgDirtyGen();
    }
}

void TextureCache::MarkAsMaybeGpuDirty(VAddr addr, size_t size) {
    ForEachImageInRegion(addr, size, [&](ImageId image_id, Image& image) {
        if (image.gpu_hash == 0) {
            // Read backing pages directly, without faulting through the guest readback path.
            image.gpu_hash = HashBackingMemory(image.info.guest_address, image.info.guest_size);
        }
    });
}

void TextureCache::UnmapMemory(VAddr cpu_addr, size_t size) {
    SmallVector<ImageId, 16> deleted_images;
    ForEachImageInRegion(cpu_addr, size, [&](ImageId id, Image&) { deleted_images.push_back(id); });
    for (const ImageId id : deleted_images) {
        // TODO: Download image data back to host.
        FreeImage(id);
    }
}

ImageId TextureCache::ResolveDepthOverlap(const ImageInfo& requested_info, BindingType binding,
                                          ImageId cache_image_id) {
    auto& cache_image = slot_images[cache_image_id];

    if (!cache_image.info.props.is_depth && !requested_info.props.is_depth) {
        return {};
    }

    const bool stencil_match =
        requested_info.props.has_stencil == cache_image.info.props.has_stencil;
    const bool bpp_match = requested_info.num_bits == cache_image.info.num_bits;

    // If an image in the cache has less slices we need to expand it
    bool recreate = !cache_image.info.resources.Contains(requested_info.resources);

    switch (binding) {
    case BindingType::Texture:
        // The guest requires a depth sampled texture, but cache can offer only Rxf. Need to
        // recreate the image.
        recreate |= requested_info.props.is_depth && !cache_image.info.props.is_depth;
        break;
    case BindingType::Storage:
        // If the guest is going to use previously created depth as storage, the image needs to be
        // recreated. (TODO: Probably a case with linear rgba8 aliasing is legit)
        recreate |= cache_image.info.props.is_depth;
        break;
    case BindingType::RenderTarget:
        // Render target can have only Rxf format. If the cache contains only Dx[S8] we need to
        // re-create the image.
        ASSERT(!requested_info.props.is_depth);
        recreate |= cache_image.info.props.is_depth;
        break;
    case BindingType::DepthTarget:
        // The guest has requested previously allocated texture to be bound as a depth target.
        // In this case we need to convert Rx float to a Dx[S8] as requested
        recreate |= !cache_image.info.props.is_depth;

        // The guest is trying to bind a depth target and cache has it. Need to be sure that aspects
        // and bpp match
        recreate |= cache_image.info.props.is_depth && !(stencil_match && bpp_match);
        break;
    default:
        break;
    }

    if (recreate) {
        auto new_info = requested_info;
        new_info.resources = std::max(requested_info.resources, cache_image.info.resources);
        new_info.UpdateSize();
        const auto new_image_id = slot_images.Insert(instance, runtime, slot_image_views, new_info);
        RegisterImage(new_image_id);

        // Inherit image usage
        auto& new_image = slot_images[new_image_id];
        new_image.usage = cache_image.usage;
        if (new_info.num_samples == 1 &&
            (new_info.resources.layers > cache_image.info.resources.layers ||
             new_info.resources.levels > cache_image.info.resources.levels)) {
            RefreshImage(new_image);
        }
        new_image.flags &= ~ImageFlagBits::Dirty;
        // When creating a depth buffer through overlap resolution don't clear it on first use.
        new_image.info.meta_info.htile_clear_mask = 0;
        runtime.CopyColorAndDepth(&cache_image, &new_image);

        // Free the cache image.
        FreeImage(cache_image_id);
        return new_image_id;
    }

    // Will be handled by view
    return cache_image_id;
}

std::tuple<ImageId, int, int> TextureCache::ResolveOverlap(const ImageInfo& image_info,
                                                           BindingType binding,
                                                           ImageId cache_image_id,
                                                           ImageId merged_image_id) {
    static constexpr u64 NUM_FRAMES_BEFORE_REMOVAL = 32;

    auto& cache_image = slot_images[cache_image_id];
    const bool safe_to_delete =
        gc_tick - cache_image.gc_tick_accessed_last > NUM_FRAMES_BEFORE_REMOVAL;

    // Equal address
    if (image_info.guest_address == cache_image.info.guest_address) {
        const u32 lhs_block_size = image_info.num_bits * image_info.num_samples;
        const u32 rhs_block_size = cache_image.info.num_bits * cache_image.info.num_samples;
        if (image_info.BlockDim() != cache_image.info.BlockDim() ||
            lhs_block_size != rhs_block_size) {
            // Very likely this kind of overlap is caused by allocation from a pool.
            if (safe_to_delete) {
                FreeImage(cache_image_id);
            }
            return {merged_image_id, -1, -1};
        }

        if (const auto depth_image_id = ResolveDepthOverlap(image_info, binding, cache_image_id)) {
            return {depth_image_id, -1, -1};
        }

        // Compressed view of uncompressed image with same block size.
        if (image_info.props.is_block && !cache_image.info.props.is_block) {
            return {ExpandImage(image_info, cache_image_id), -1, -1};
        }

        if (image_info.guest_size == cache_image.info.guest_size &&
            (image_info.type == AmdGpu::ImageType::Color3D ||
             cache_image.info.type == AmdGpu::ImageType::Color3D)) {
            return {ExpandImage(image_info, cache_image_id), -1, -1};
        }

        const bool guest_size_only =
            image_info.tile_mode == cache_image.info.tile_mode &&
            image_info.size == cache_image.info.size &&
            image_info.pitch == cache_image.info.pitch && image_info.resources.levels == 1 &&
            cache_image.info.resources.levels == 1 && image_info.resources.layers == 1 &&
            cache_image.info.resources.layers == 1;

        // Size and resources are less than or equal, use image view.
        if (image_info.pixel_format != cache_image.info.pixel_format ||
            image_info.guest_size <= cache_image.info.guest_size || guest_size_only) {
            auto result_id = merged_image_id ? merged_image_id : cache_image_id;
            const auto& result_image = slot_images[result_id];
            const bool is_compatible =
                IsVulkanFormatCompatible(result_image.info.pixel_format, image_info.pixel_format);
            return {is_compatible ? result_id : ImageId{}, -1, -1};
        }

        // Size and resources are greater, expand the image.
        if (image_info.type == cache_image.info.type &&
            !cache_image.info.resources.Contains(image_info.resources)) {
            return {ExpandImage(image_info, cache_image_id), -1, -1};
        }

        // Size is greater but resources are not, because the tiling mode is different.
        // Likely the address is reused for a image with a different tiling mode.
        if (image_info.tile_mode != cache_image.info.tile_mode) {
            if (safe_to_delete) {
                FreeImage(cache_image_id);
            }
            return {merged_image_id, -1, -1};
        }

        // Enhanced debug logging for unreachable case
        // Calculate expected size based on format and dimensions
        u64 expected_size =
            (static_cast<u64>(image_info.size.width) * static_cast<u64>(image_info.size.height) *
             static_cast<u64>(image_info.size.depth) * static_cast<u64>(image_info.num_bits) / 8);
        LOG_ERROR(Render_Vulkan,
                  "Unresolvable image overlap with equal memory address:\n"
                  "=== OLD IMAGE (cached) ===\n"
                  "  Address:        {:#x}\n"
                  "  Size:           {:#x} bytes\n"
                  "  Format:         {}\n"
                  "  Type:           {}\n"
                  "  Width:          {}\n"
                  "  Height:         {}\n"
                  "  Depth:          {}\n"
                  "  Pitch:          {}\n"
                  "  Mip levels:     {}\n"
                  "  Array layers:   {}\n"
                  "  Samples:        {}\n"
                  "  Tile mode:      {:#x}\n"
                  "  Block size:     {} bits\n"
                  "  Is block-comp:  {}\n"
                  "  Guest size:     {:#x}\n"
                  "  Last accessed:  tick {}\n"
                  "  Safe to delete: {}\n"
                  "  isPow2:         {}\n"
                  "  Alt tile:       {}\n"
                  "\n"
                  "=== NEW IMAGE (requested) ===\n"
                  "  Address:        {:#x}\n"
                  "  Size:           {:#x} bytes\n"
                  "  Format:         {}\n"
                  "  Type:           {}\n"
                  "  Width:          {}\n"
                  "  Height:         {}\n"
                  "  Depth:          {}\n"
                  "  Pitch:          {}\n"
                  "  Mip levels:     {}\n"
                  "  Array layers:   {}\n"
                  "  Samples:        {}\n"
                  "  Tile mode:      {:#x}\n"
                  "  Block size:     {} bits\n"
                  "  Is block-comp:  {}\n"
                  "  Guest size:     {:#x}\n"
                  "  isPow2:         {}\n"
                  "  Alt tile:       {}\n"
                  "\n"
                  "=== COMPARISON ===\n"
                  "  Same format:           {}\n"
                  "  Same type:             {}\n"
                  "  Same tile mode:        {}\n"
                  "  Same block size:       {}\n"
                  "  Same BlockDim:         {}\n"
                  "  Same pitch:            {}\n"
                  "  Same pow2:             {}\n"
                  "  Same alt tile:         {}\n"
                  "  Old resources <= new:  {} (old: {}, new: {})\n"
                  "  Old size <= new size:  {}\n"
                  "  Expected size (calc):  {} bytes\n"
                  "  Size ratio (new/expected): {:.2f}x\n"
                  "  Size ratio (new/old):  {:.2f}x\n"
                  "  Old vs expected diff:  {} bytes ({:+.2f}%)\n"
                  "  New vs expected diff:  {} bytes ({:+.2f}%)\n"
                  "  Merged image ID:       {}\n"
                  "  Binding type:          {}\n"
                  "  Current tick:          {}\n"
                  "  Age (ticks since last access): {}",

                  // Old image details
                  cache_image.info.guest_address, cache_image.info.guest_size,
                  vk::to_string(cache_image.info.pixel_format),
                  static_cast<int>(cache_image.info.type), cache_image.info.size.width,
                  cache_image.info.size.height, cache_image.info.size.depth, cache_image.info.pitch,
                  cache_image.info.resources.levels, cache_image.info.resources.layers,
                  cache_image.info.num_samples, static_cast<u32>(cache_image.info.tile_mode),
                  cache_image.info.num_bits, +cache_image.info.props.is_block,
                  cache_image.info.guest_size, cache_image.gc_tick_accessed_last, safe_to_delete,
                  bool(cache_image.info.props.is_pow2), cache_image.info.alt_tile,

                  // New image details
                  image_info.guest_address, image_info.guest_size,
                  vk::to_string(image_info.pixel_format), static_cast<int>(image_info.type),
                  image_info.size.width, image_info.size.height, image_info.size.depth,
                  image_info.pitch, image_info.resources.levels, image_info.resources.layers,
                  image_info.num_samples, static_cast<u32>(image_info.tile_mode),
                  image_info.num_bits, image_info.props.is_block, image_info.guest_size,
                  bool(image_info.props.is_pow2), image_info.alt_tile,

                  // Comparison
                  (image_info.pixel_format == cache_image.info.pixel_format),
                  (image_info.type == cache_image.info.type),
                  (image_info.tile_mode == cache_image.info.tile_mode),
                  (image_info.num_bits == cache_image.info.num_bits),
                  (image_info.BlockDim() == cache_image.info.BlockDim()),
                  (image_info.pitch == cache_image.info.pitch),
                  (image_info.props.is_pow2 == cache_image.info.props.is_pow2),
                  (image_info.alt_tile == cache_image.info.alt_tile),
                  (cache_image.info.resources <= image_info.resources),
                  cache_image.info.resources.levels, image_info.resources.levels,
                  (cache_image.info.guest_size <= image_info.guest_size), expected_size,

                  // Size ratios
                  static_cast<double>(image_info.guest_size) / expected_size,
                  static_cast<double>(image_info.guest_size) / cache_image.info.guest_size,

                  // Difference between actual and expected sizes with percentages
                  static_cast<s64>(cache_image.info.guest_size) - static_cast<s64>(expected_size),
                  (static_cast<double>(cache_image.info.guest_size) / expected_size - 1.0) * 100.0,

                  static_cast<s64>(image_info.guest_size) - static_cast<s64>(expected_size),
                  (static_cast<double>(image_info.guest_size) / expected_size - 1.0) * 100.0,

                  merged_image_id.index, static_cast<int>(binding), gc_tick,
                  gc_tick - cache_image.gc_tick_accessed_last);

        UNREACHABLE_MSG("Encountered unresolvable image overlap with equal memory address.");
    }

    // Right overlap, the image requested is a possible subresource of the image from cache.
    if (image_info.guest_address > cache_image.info.guest_address) {
        if (auto mip = image_info.MipOf(cache_image.info); mip >= 0) {
            if (auto slice = image_info.SliceOf(cache_image.info, mip); slice >= 0) {
                return {cache_image_id, mip, slice};
            }
        }

        // Image isn't a subresource but a chance overlap.
        if (safe_to_delete) {
            FreeImage(cache_image_id);
        }

        return {{}, -1, -1};
    } else {
        // Left overlap, the image from cache is a possible subresource of the image requested
        if (auto mip = cache_image.info.MipOf(image_info); mip >= 0) {
            if (auto slice = cache_image.info.SliceOf(image_info, mip); slice >= 0) {
                // We have a larger image created and a separate one, representing a subres of it
                // bound as render target. In this case we need to rebind render target.
                if (cache_image.binding.is_target) {
                    NoteRebind();
                    if (merged_image_id) {
                        Image& merged = slot_images[merged_image_id];
                        TouchImage(merged);
                        merged.binding.is_target = 1u;
                    }

                    FreeImage(cache_image_id);
                    return {merged_image_id, -1, -1};
                }

                // If we don't have an allocated image, we create one here
                // Otherwise it's later created from guest memory and the GPU data is lost
                // And reads/writes go to different images.
                if (!merged_image_id) {
                    merged_image_id =
                        slot_images.Insert(instance, runtime, slot_image_views, image_info);
                    RegisterImage(merged_image_id);
                    RefreshImage(slot_images[merged_image_id]);
                    TrackImage(merged_image_id);
                }
                auto& merged_image = slot_images[merged_image_id];
                runtime.CopyMip(&cache_image, &merged_image, mip, slice);
                FreeImage(cache_image_id);
            }
        }
    }

    return {merged_image_id, -1, -1};
}

ImageId TextureCache::ExpandImage(const ImageInfo& info, ImageId image_id) {
    const auto new_image_id = slot_images.Insert(instance, runtime, slot_image_views, info);
    RegisterImage(new_image_id);

    auto& src_image = slot_images[image_id];
    auto& new_image = slot_images[new_image_id];

    // Only carry over the old contents when they hold GPU-written data that guest memory lacks.
    // A CPU-dirty source is stale (e.g. a streamed texture rewritten in a reused pool slot);
    // copying it would overwrite the fresh upload with old data.
    const bool src_has_gpu_data = src_image.HasGpuValidData();

    RefreshImage(new_image);

    if (src_image.binding.is_bound || src_image.binding.is_target) {
        NoteRebind();
    }

    TrackImage(new_image_id);
    new_image.flags &= ~ImageFlagBits::Dirty;
    if (src_has_gpu_data) {
        runtime.CopyImage(&src_image, &new_image);
    }
    FreeImage(image_id);

    return new_image_id;
}

// The sampled guard timing, kept off the hot function's frame.
static SHAD_NO_INLINE void RecordGuardSample(VideoCore::Skipcache::Framework& sc,
                                             VideoCore::Skipcache::CacheCounters& ctr, u64 t0) {
    ctr.guard_ns += sc.CorrectSample(sc.Now() - t0);
    ++ctr.guard_samples;
}

// The generation the image memo certifies with: the range-scoped one under
// findimg_range_invalidate, where register and unregister clear the slots they
// intersect instead of bumping it, the global texture generation otherwise.
// The probe, the verify abort and the populate commit must all read the same
// one, or a wave misfiles divergences as aborts.
[[nodiscard]] static inline u64 MemoGenNow(VideoCore::Skipcache::Framework& sc,
                                           const std::atomic<u64>& img_memo_gen, bool range_inval) {
    return range_inval ? img_memo_gen.load(std::memory_order_acquire)
                       : sc.Gens().tex_gen.load(std::memory_order_acquire);
}

ImageId TextureCache::FindImageMemoized(ImageDesc& desc, const AmdGpu::Image& tsharp, u16* hint) {
    using namespace VideoCore::Skipcache;
    auto& sc = Framework::Instance();
    constexpr auto kCache = CacheId::FindImage;
    if (!sc.Active() || !sc.ShouldProbe(kCache)) {
        // The only writer of the memo fields on this configuration: a primed
        // desc (bind_image_lean) carries the previous binding's, and the
        // bind no-op memo indexes the slot unchecked.
        desc.ClearMemo();
        if (memo_first && !GateTsharp(tsharp)) [[unlikely]] {
            return ImageId{};
        }
        return FindImage(desc);
    }
    // Eager-view bindings carry a rewritten range the key does not cover;
    // they neither consume nor populate.
    const bool deferred = !desc.view_ready;
    auto& ctr = sc.Counters(kCache);
    ++ctr.eligible;
    const bool timed = sc.SampleTimer(kCache);
    const u64 t0 = timed ? sc.Now() : 0;
    const u64 tex_gen = MemoGenNow(sc, img_memo_gen_, findimg_range_inval);
    // Read word-at-a-time: no 32-byte copy of the sharp on the frame, and the
    // key compare cannot lower to a library call.
    const std::byte* const tp = reinterpret_cast<const std::byte*>(&tsharp);
    u64 w0;
    u64 w1;
    u64 w2;
    u64 w3;
    std::memcpy(&w0, tp, 8);
    std::memcpy(&w1, tp + 8, 8);
    std::memcpy(&w2, tp + 16, 8);
    std::memcpy(&w3, tp + 24, 8);
    const u8 view_key = ViewKeyOf(desc);
    const u8 type = static_cast<u8>(desc.type);
    const auto key_matches = [&](const FindImageMemoEntry& c) {
        return c.valid && c.tsharp_raw[0] == w0 && c.tsharp_raw[1] == w1 && c.tsharp_raw[2] == w2 &&
               c.tsharp_raw[3] == w3 && c.type == type && c.view_key == view_key;
    };
    FindImageMemoEntry* set = nullptr;
    const u32 ways = memo_ways == 0 ? 1u : memo_ways;
    u32 way = 0;
    bool matched = false;
    // findimg_slot_hint: the entry this binding ordinal last matched is tried
    // first. It is a probe-order choice, not a certificate: it must pass the
    // scan's full key compare, and since no two valid ways hold one key a
    // hinted match is the entry the scan would have returned.
    if (hint != nullptr) {
        ++findimg_hint_probes_;
        const u16 h = *hint;
        if (h == ImageDesc::NoMemoSlot) {
            ++findimg_hint_none_;
        } else {
            FindImageMemoEntry& c = find_image_memo_[h];
            if (key_matches(c)) {
                way = h & (ways - 1);
                set = &c - way;
                matched = true;
                ++findimg_hint_hits_;
            }
        }
    }
    if (!matched) {
        if (memo_ways == 0) {
            set = &find_image_memo_[((w0 >> 8) ^ (w0 >> 40) ^ w1 ^ view_key) & 1023];
        } else {
            // Each T# word gets its own odd multiplier; the top bits are taken
            // because a product's low bits see only the low input bits.
            const u64 mix = (w0 ^ view_key) * 0x9E3779B97F4A7C15ULL + w1 * 0xC2B2AE3D27D4EB4FULL +
                            (w2 ^ w3) * 0x165667B19E3779F9ULL;
            set = &find_image_memo_[(mix >> memo_set_shift) * memo_ways];
        }
        // Hit predicate: identical T#, same binding class, texture-cache structure
        // untouched since populate (tex_gen covers register/unregister/delete and
        // both rebind arms, so the slot provably was not reused), and the image
        // itself still carries the recorded identity. No two valid ways hold the
        // same key: a populate happens only after no valid way matched.
        while (way < ways && !key_matches(set[way])) {
            ++way;
        }
        matched = way < ways;
    }
    bool would_hit = false;
    if (!matched) {
        // No valid way holds the key: a free way makes this a cold miss,
        // otherwise the least recently used way is the conflict victim.
        way = MemoVictim(set, ways);
        if (set[way].valid) {
            ++ctr.miss_key;
        } else {
            ++ctr.miss_cold;
        }
    } else if (!deferred) {
        ++ctr.veto[1];
    } else if (set[way].tex_gen != tex_gen) {
        ++ctr.miss_gen[LaneTex];
    } else if (findimg_trust_gen) {
        // Register, unregister and slot delete all bump the generation, so an
        // equal one certifies the entry's image identity without the record.
        would_hit = true;
    } else {
        const Image& image = slot_images[set[way].image_id];
        if (image.image_uid != set[way].image_uid ||
            False(image.flags & ImageFlagBits::Registered)) {
            ++ctr.veto[0];
        } else {
            would_hit = true;
        }
    }
    FindImageMemoEntry& e = set[way];
    const size_t slot = static_cast<size_t>(&e - find_image_memo_.data());
    if (hint != nullptr) {
        // The entry a hit read or the slow arm will write: valid to hint at
        // either way, since the next probe re-checks the key.
        *hint = static_cast<u16>(slot);
    }
    if (matched && ways > 1) {
        e.touch_stamp = ++findimg_touch_seq_;
    }
    if (timed) {
        RecordGuardSample(sc, ctr, t0);
    }
    if (would_hit) {
        ++ctr.hits;
        if (memo_ways != 0) {
            ++findimg_way_hits_[way];
        }
        if (sc.MayConsume(kCache) && !sc.ShouldVerify(kCache)) {
            // Consumed hit: replicate the slow path's residual effects (access
            // stamps, LRU touch, overlap view rebase). With findimg_trust_gen they
            // run once per entry per gc tick.
            if (!findimg_trust_gen || e.lru_tick != gc_tick) {
                e.lru_tick = gc_tick;
                Image& image = slot_images[e.image_id];
                image.tick_accessed_last = scheduler.CurrentTick();
                image.gc_tick_accessed_last = gc_tick;
                TouchImage(image);
            }
            desc.view_info = e.view_info;
            desc.view_ready = true;
            if (view_memo) {
                desc.memo_view = e.view_handle;
                desc.memo_backing = e.view_backing;
                desc.memo_slot = static_cast<u16>(slot);
                if (bind_noop) {
                    desc.memo_bind_epoch = e.bind_epoch;
                    desc.memo_bind_layout = e.bind_layout;
                }
            }
            return e.image_id;
        }
    }
    return FindImageMemoizedSlow(desc, tsharp, e,
                                 u64{ways} | u64{matched} << 8 | u64{would_hit} << 9 |
                                     u64{deferred} << 10 | u64{timed} << 11,
                                 tex_gen);
}

SHAD_NO_INLINE bool TextureCache::GateTsharp(const AmdGpu::Image& tsharp) {
    ++tsgate_calls_;
    if (IsMeta(tsharp.Address())) [[unlikely]] {
        LOG_WARNING(Render_Vulkan, "Unexpected metadata read by a shader (texture)");
    }
    const auto data_fmt = tsharp.GetDataFmt();
    const auto num_fmt = tsharp.GetNumberFmt();
    if (data_fmt == AmdGpu::DataFormat::FormatInvalid) {
        ++tsgate_rejects_;
        return false;
    }
    if (!Core::Memory::Instance()->IsValidGpuMapping(tsharp.Address(), 0) ||
        !magic_enum::enum_contains(data_fmt) || !magic_enum::enum_contains(num_fmt)) {
        // Takes the whole sharp: pitch and width are bitfields and cannot bind
        // to a reference of their own.
        LOG_WARNING(Render_Vulkan,
                    "Rejecting invalid T# address={:#x}, pitch={}, width={}, "
                    "data_format={}, num_format={}",
                    tsharp.Address(), tsharp.pitch, tsharp.width, static_cast<u32>(data_fmt),
                    static_cast<u32>(num_fmt));
        ++tsgate_rejects_;
        return false;
    }
    return true;
}

ImageId TextureCache::FindImageMemoizedSlow(ImageDesc& desc, const AmdGpu::Image& tsharp,
                                            FindImageMemoEntry& e, u64 packed, u64 tex_gen) {
    using namespace VideoCore::Skipcache;
    auto& sc = Framework::Instance();
    constexpr auto kCache = CacheId::FindImage;
    auto& ctr = sc.Counters(kCache);
    const u32 ways = static_cast<u32>(packed & 0xFF);
    const bool matched = ((packed >> 8) & 1) != 0;
    const bool would_hit = ((packed >> 9) & 1) != 0;
    const bool deferred = ((packed >> 10) & 1) != 0;
    const bool timed = ((packed >> 11) & 1) != 0;
    // A primed desc (bind_image_lean) still carries the previous binding's memo
    // fields; the gate below must never let a stale slot reach the bind no-op
    // memo, which indexes it unchecked.
    desc.ClearMemo();
    // No valid way can hold a failing T#, so matched and would_hit are false
    // here and nothing the verify or populate would have counted is skipped.
    if (memo_first && !GateTsharp(tsharp)) [[unlikely]] {
        return ImageId{};
    }
    // Recomputed from the entry, never from set_index * ways: with one way the
    // index is masked, not multiplied.
    const size_t slot = static_cast<size_t>(&e - find_image_memo_.data());
    // The slot the bind no-op memo indexes; the consumed hit writes its own.
    if (view_memo) {
        desc.memo_slot = static_cast<u16>(slot);
    }
    const u8 view_key = ViewKeyOf(desc);
    // Authoritative path, exactly once; prediction is only compared, never
    // served, outside the consumed-hit flow above.
    const ImageId predicted = would_hit ? e.image_id : ImageId{};
    const u64 m0 = timed && !would_hit ? sc.Now() : 0;
    desc.EnsureViewInfo();
    const ImageId real = FindImage(desc);
    if (timed && !would_hit) {
        ctr.miss_ns += sc.CorrectSample(sc.Now() - m0);
        ++ctr.miss_samples;
    }
    if (would_hit && sc.GetState(kCache) != State::Learning) {
        if (predicted == real && e.view_info == desc.view_info) {
            sc.RecordVerifyClean(kCache);
            // A lost valid bit is the range-scoped form of a generation change:
            // FindImage above can register or free an image intersecting this T#
            // range and that walk clears the entry. Always false with the
            // setting off, where only a probe writes the bit.
        } else if (!e.valid || MemoGenNow(sc, img_memo_gen_, findimg_range_inval) != tex_gen) {
            sc.RecordVerifyAborted(kCache);
            e.valid = false;
        } else {
            sc.RecordDivergence(kCache, "memoized image id or view rebase mismatch");
            e.valid = false;
        }
    }
    if (!would_hit && deferred) {
        // Populate with commit re-check: a structural mutation racing the
        // build leaves the entry invalid. The previous occupant's handle
        // never carries over.
        if (memo_ways != 0 && !matched && e.valid) {
            ++findimg_evictions_;
        }
        e.valid = false;
        // A crop source binds through RefreshSubrect's copy, which a consumed hit would skip.
        if (desc.IsSubrectTexture(slot_images[real].info)) {
            return real;
        }
        e.tsharp_raw = std::bit_cast<std::array<u64, 4>>(tsharp);
        e.type = static_cast<u8>(desc.type);
        e.view_key = view_key;
        e.image_id = real;
        e.lru_tick = 0;
        e.view_info = desc.view_info;
        e.view_handle = vk::ImageView{};
        e.view_backing = nullptr;
        e.bind_epoch = 0;
        e.bind_layout = {};
        {
            const Image& image = slot_images[real];
            e.image_uid = image.image_uid;
        }
        e.tex_gen = tex_gen;
        if (findimg_range_inval) {
            // The range this entry answers for: every register or unregister
            // intersecting it clears the entry, which is what the equal
            // generation certifies under the setting. FindImage engaged the
            // info above, and a registered image's range never moves.
            const auto& info = desc.Info();
            memo_range_[slot] = MemoRangeOf(info.guest_address, info.guest_size);
        }
        if (MemoGenNow(sc, img_memo_gen_, findimg_range_inval) == tex_gen) {
            e.valid = true;
            sc.NotifyPopulated(kCache);
        }
        // Stamped on every populate, a failed commit included, so a written way
        // never outranks a valid one at the next victim scan.
        if (ways > 1) {
            e.touch_stamp = ++findimg_touch_seq_;
        }
    }
    return real;
}

ImageId TextureCache::FindImage(ImageDesc& desc, bool exact_fmt) {
    // Materialized first: the view is rebased below, so a deferred one is built first.
    desc.EnsureViewInfo();
    const auto& info = desc.Info();
    ASSERT(info.guest_address != 0);

    // Exact-address fast path over the bucket of the base page, which holds every image
    // based at the address. The filters below mirror the perfect-match loop exactly (last
    // match wins, in registration order); any demotion or exact-format miss falls through
    // to the walk.
    if (info.guest_size > 0) {
        if (const auto bucket = page_table.find(info.guest_address >> Traits::PAGE_BITS)) {
            u32 cands = 0;
            ImageId match{};
            AddrFilter match_rec{};
            const u32 want_type = static_cast<u32>(info.type);
            for (const BucketEntry& entry : bucket->entries) {
                if (entry.Address() != info.guest_address) {
                    continue;
                }
                ++cands;
                const AddrFilter rec = AddrFilterOf(entry.id.index);
                if (rec.guest_size != info.guest_size) {
                    continue;
                }
                if (rec.size != info.size) {
                    continue;
                }
                if (!IsVulkanFormatCompatible(rec.pixel_format, info.pixel_format) ||
                    (rec.type != want_type && info.size != Extent3D{1, 1, 1})) {
                    continue;
                }
                if (exact_fmt && info.pixel_format != rec.pixel_format) {
                    continue;
                }
                match = entry.id;
                match_rec = rec;
            }
            if (cands != 0) {
                ++addr_filter_calls_;
                addr_filter_cands_ += cands;
                if (match && match_rec.resources.Contains(info.resources)) {
                    Image& image = slot_images[match];
                    DEBUG_ASSERT(image.info.guest_size == match_rec.guest_size &&
                                 image.info.pixel_format == match_rec.pixel_format &&
                                 static_cast<u32>(image.info.type) == match_rec.type &&
                                 image.info.resources == match_rec.resources &&
                                 image.info.size == match_rec.size);
                    ++addr_filter_fast_;
                    image.tick_accessed_last = scheduler.CurrentTick();
                    image.gc_tick_accessed_last = gc_tick;
                    TouchImage(image);
                    return match;
                }
                ++addr_filter_walk_;
            }
        }
    }

    SmallVector<ImageId, 8> image_ids;
    ForEachImageInRegion(info.guest_address, info.guest_size,
                         [&](ImageId image_id, Image& image) { image_ids.push_back(image_id); });

    ImageId image_id{};

    ImageId subrect_source{};
    // Check for a perfect match first
    for (const auto& cache_id : image_ids) {
        auto& cache_image = slot_images[cache_id];
        if (cache_image.info.guest_address != info.guest_address) {
            continue;
        }
        if (desc.IsSubrectTexture(cache_image.info) && cache_image.HasGpuValidData()) {
            subrect_source = cache_id;
        }
        if (cache_image.info.guest_size != info.guest_size) {
            continue;
        }
        if (cache_image.info.size != info.size) {
            continue;
        }
        if (!IsVulkanFormatCompatible(cache_image.info.pixel_format, info.pixel_format) ||
            (cache_image.info.type != info.type && info.size != Extent3D{1, 1, 1})) {
            continue;
        }
        if (exact_fmt && info.pixel_format != cache_image.info.pixel_format) {
            continue;
        }
        image_id = cache_id;
    }

    if (!image_id) {
        image_id = subrect_source;
    }

    int view_mip{-1};
    int view_slice{-1};
    // Mirrors the validation FindImageSlow re-runs; side effect free, so double
    // evaluation on the slow route is safe. !image_id must stay the first
    // disjunct: the short circuit keeps a null id from indexing slot_images.
    if (!image_id || (exact_fmt && info.pixel_format != slot_images[image_id].info.pixel_format) ||
        !slot_images[image_id].info.resources.Contains(info.resources)) [[unlikely]] {
        image_id = FindImageSlow(desc, exact_fmt, image_id, image_ids, view_mip, view_slice);
    }

    Image& image = slot_images[image_id];
    image.tick_accessed_last = scheduler.CurrentTick();
    image.gc_tick_accessed_last = gc_tick;
    TouchImage(image);

    // If the image requested is a subresource of the image from cache record its location.
    if (view_mip > 0) {
        desc.view_info.range.base.level = view_mip;
    }
    if (view_slice > 0) {
        desc.view_info.range.base.layer = view_slice;
    }

    return image_id;
}

ImageId TextureCache::FindImageSlow(ImageDesc& desc, bool exact_fmt, ImageId image_id,
                                    const SmallVector<ImageId, 8>& image_ids, int& out_view_mip,
                                    int& out_view_slice) {
    const auto& info = desc.Info();

    // Try to resolve overlaps (if any)
    if (!image_id) {
        for (const auto& cache_id : image_ids) {
            out_view_mip = -1;
            out_view_slice = -1;

            const auto& merged_info = image_id ? slot_images[image_id].info : info;
            auto [overlap_image_id, overlap_view_mip, overlap_view_slice] =
                ResolveOverlap(merged_info, desc.type, cache_id, image_id);
            if (overlap_image_id) {
                image_id = overlap_image_id;
                out_view_mip = overlap_view_mip;
                out_view_slice = overlap_view_slice;
            }
        }
    }

    if (image_id) {
        Image& image_resolved = slot_images[image_id];
        if (exact_fmt && info.pixel_format != image_resolved.info.pixel_format) {
            // Cannot reuse this image as we need the exact requested format.
            image_id = {};
        } else if (!image_resolved.info.resources.Contains(info.resources)) {
            // The image was clearly picked up wrong.
            FreeImage(image_id);
            image_id = {};
            LOG_WARNING(Render_Vulkan, "Image overlap resolve failed");
        }
    }
    // Create and register a new image
    if (!image_id) {
        image_id = slot_images.Insert(instance, runtime, slot_image_views, info);
        RegisterImage(image_id);
    }
    return image_id;
}

ImageId TextureCache::FindImageFromRange(VAddr address, size_t size, bool ensure_valid) {
    SmallVector<ImageId, 4> image_ids;
    ForEachImageWithAddress(address, [&](ImageId image_id, Image& image) {
        if (ensure_valid && !image.HasGpuValidData()) {
            return;
        }
        image_ids.push_back(image_id);
    });
    if (image_ids.size() == 1) {
        // Sometimes image size might not exactly match with requested buffer size
        // If we only found 1 candidate image use it without too many questions.
        Image& image = slot_images[image_ids[0]];
        TouchImage(image);
        return image_ids.back();
    }
    if (!image_ids.empty()) {
        for (s32 i = 0; i < image_ids.size(); ++i) {
            Image& image = slot_images[image_ids[i]];
            if (image.info.guest_size == size) {
                TouchImage(image);
                return image_ids[i];
            }
        }
        LOG_WARNING(Render_Vulkan,
                    "Failed to find exact image match for copy addr={:#x}, size={:#x}", address,
                    size);
    }
    return {};
}

vk::ImageView TextureCache::FindTexture(ImageId image_id, const ImageDesc& desc) {
    Image& image = slot_images[image_id];
    if (desc.type == BindingType::Storage) {
        FindTextureStorage(image, image_id);
    } else if (image_update_direct) {
        UpdateImage(image, image_id);
    } else {
        MaybeUpdateImage(image_id);
    }
    // The update above can switch the backing, so the memoized handle is
    // taken only while its backing is the live one. A recorded handle is a
    // view of that backing for the image's lifetime: views die only in
    // DeleteImage, which bumps tex_gen, and backing_images only grows.
    if (desc.memo_view && desc.memo_backing == image.backing) {
        ++view_memo_hits_;
        return desc.memo_view;
    }
    return FindTextureSlow(image, image_id, desc);
}

void TextureCache::FindTextureStorage(Image& image, ImageId image_id) {
    image.flags |= ImageFlagBits::GpuModified;
    if (readback_linear_images && (!image.info.props.is_tiled || image.info.size.width <= 8) &&
        image.info.guest_address != 0) {
        std::unique_lock lk{download_images_mutex};
        download_images.emplace(image_id);
    }
    UpdateImage(image, image_id);
    PhotoReadback::Track(image, image_id);
}

vk::ImageView TextureCache::FindTextureSlow(Image& image, ImageId image_id, const ImageDesc& desc) {
    const vk::ImageView handle = image.FindViewHandle(desc.view_info);
    if (desc.memo_slot != ImageDesc::NoMemoSlot) {
        // Write-back under the full key: the binding passes run all probes
        // before any FindTexture, so the slot may have been repopulated by
        // another T# in between. tex_gen is left out: a stale-gen entry
        // getting a handle is dead-written and cleared on the next populate.
        ++view_memo_slow_;
        FindImageMemoEntry& e = find_image_memo_[desc.memo_slot];
        if (MemoEntryMatches(e, desc, image_id)) {
            if (e.view_handle && e.view_backing == image.backing && e.view_handle != handle) {
                VideoCore::Skipcache::Framework::Instance().RecordDivergence(
                    VideoCore::Skipcache::CacheId::FindImage, "memoized view handle mismatch");
                e.valid = false;
            } else {
                // Epochs are per backing and each starts at 1, so a recorded
                // no-op belongs to the backing recorded with it.
                e.view_handle = handle;
                e.view_backing = image.backing;
                e.bind_epoch = 0;
                ++view_memo_writebacks_;
            }
        }
    }
    return handle;
}

void TextureCache::RegisterMeta(VAddr address, MetaDataInfo info) {
    MetaBloomInsert(address);
    const auto it = surface_metas.find(address);
    if (it == surface_metas.end()) {
        surface_metas.emplace(address, info);
        return;
    }

    auto& registered = it->second;
    if (registered.type != info.type || registered.owner_uid != info.owner_uid) {
        if (registered.clear_mask != info.clear_mask) {
            VideoCore::Skipcache::Framework::Instance().BumpMetaGen();
        }
        registered = info;
        return;
    }

    // Preserve the current clear state when the same render target is rebound.
    registered.owner_id = info.owner_id;
    registered.num_samples = info.num_samples;
}

void TextureCache::UnregisterMeta(VAddr address, u64 owner_uid) {
    const auto it = surface_metas.find(address);
    if (it != surface_metas.end() && it->second.owner_uid == owner_uid) {
        surface_metas.erase(address);
    }
}

ImageView& TextureCache::FindRenderTarget(ImageId image_id, const ImageDesc& desc) {
    const ImageInfo& rt_info = desc.Info();
    Image& image = slot_images[image_id];
    image.flags |= ImageFlagBits::GpuModified;
    if (readback_linear_images && (!image.info.props.is_tiled || image.info.size.width <= 8)) {
        std::unique_lock lk{download_images_mutex};
        download_images.emplace(image_id);
    }
    image.usage.render_target = 1u;
    UpdateImage(image, image_id);
    PhotoReadback::Track(image, image_id);

    // Register meta data for this color buffer
    const VAddr cmask_addr = rt_info.meta_info.cmask_addr;
    if (image.info.meta_info.cmask_addr != cmask_addr) {
        UnregisterMeta(image.info.meta_info.cmask_addr, image.image_uid);
        image.info.meta_info.cmask_addr = cmask_addr;
    }
    if (cmask_addr) {
        RegisterMeta(cmask_addr, MetaDataInfo{
                                     .type = MetaType::CMask,
                                     .owner_id = image_id,
                                     .owner_uid = image.image_uid,
                                     .num_samples = image.info.num_samples,
                                 });
    }

    const VAddr fmask_addr = rt_info.meta_info.fmask_addr;
    if (image.info.meta_info.fmask_addr != fmask_addr) {
        UnregisterMeta(image.info.meta_info.fmask_addr, image.image_uid);
        image.info.meta_info.fmask_addr = fmask_addr;
    }
    if (fmask_addr) {
        RegisterMeta(fmask_addr, MetaDataInfo{
                                     .type = MetaType::FMask,
                                     .owner_id = image_id,
                                     .owner_uid = image.image_uid,
                                     .num_samples = image.info.num_samples,
                                 });
    }

    return image.FindView(desc.view_info, false);
}

ImageView& TextureCache::FindDepthTarget(ImageId image_id, const ImageDesc& desc) {
    const ImageInfo& dsc_info = desc.Info();
    Image& image = slot_images[image_id];
    image.flags |= ImageFlagBits::GpuModified;
    image.usage.depth_target = 1u;
    UpdateImage(image, image_id);

    // Register meta data for this depth buffer
    const VAddr htile_addr = dsc_info.meta_info.htile_addr;
    if (image.info.meta_info.htile_addr != htile_addr) {
        UnregisterMeta(image.info.meta_info.htile_addr, image.image_uid);
        image.info.meta_info.htile_addr = htile_addr;
    }
    if (htile_addr) {
        RegisterMeta(htile_addr, MetaDataInfo{
                                     .type = MetaType::HTile,
                                     .owner_id = image_id,
                                     .owner_uid = image.image_uid,
                                     .num_samples = image.info.num_samples,
                                     .clear_mask = image.info.meta_info.htile_clear_mask,
                                 });
    }

    AssociateStencil(image_id, dsc_info);

    return image.FindView(desc.view_info, false);
}

// The fast tier runs per image binding per draw; every path that dirties
// or untracks an image marks the fast state, so a clean read proves the full
// pass a no-op. The image_fast_state toggle latched at construction gates it.
void TextureCache::UpdateImage(Image& image, ImageId image_id) {
    const u64 now_tick = scheduler.CurrentTick();
    if (!image_fast_state || !UpdateImageFast(image, now_tick)) {
        UpdateImageSlow(image_id, now_tick);
    }
}

void TextureCache::UpdateImage(ImageId image_id) {
    const u64 now_tick = scheduler.CurrentTick();
    // Every caller has already dereferenced this id: Presenter::PrepareFrame
    // passes a FindImage result, and MaybeUpdateImage's callers (FindTexture,
    // Rasterizer::BeginRendering) hold a live Image& for it.
    if (image_fast_state && UpdateImageFast(slot_images[image_id], now_tick)) {
        return;
    }
    UpdateImageSlow(image_id, now_tick);
}

void TextureCache::UpdateImageSlow(ImageId image_id, u64 now_tick) {
    Image& image = slot_images[image_id];
    if (!image_fast_state) {
        TouchImage(image);
        TrackImage(image_id);
        RefreshImage(image);
        return;
    }
    // Verify tier: the check and the restamp hold the image mutex, which the fault
    // paths hold while they mark the image dirty, so no dirty mark is overwritten.
    const auto tracked_ok = [&] {
        const VAddr begin = image.info.guest_address;
        const VAddr end = begin + image.info.guest_size;
        return !image.IsUntracked() && begin == image.track_addr && end == image.track_addr_end;
    };
    {
        std::scoped_lock lk{image.mutex};
        const bool needs_refresh = True(image.flags & ImageFlagBits::Dirty) || !tracked_ok();
        const bool needs_touch = now_tick - image.tick_accessed_last > kTouchIntervalTicks;
        if (!needs_refresh && !needs_touch) {
            update_relock_ += image_update_direct;
            image.UpdateFastState(now_tick, true);
            return;
        }
    }
    update_full_ += image_update_direct;
    TrackImage(image_id);
    TouchImage(image);
    RefreshImage(image);
    image.tick_accessed_last = now_tick;
    image.gc_tick_accessed_last = gc_tick;
    std::scoped_lock lk{image.mutex};
    if (False(image.flags & ImageFlagBits::Dirty) && tracked_ok()) {
        image.UpdateFastState(now_tick, true);
    }
}

void TextureCache::MaybeUpdateImage(ImageId image_id) {
    using namespace VideoCore::Skipcache;
    auto& sc = Framework::Instance();
    constexpr auto kCache = CacheId::UpdateImageDedup;
    // The bool first: ShouldProbe advances the Learning burst counters.
    if (image_update_direct || !sc.Active() || !sc.ShouldProbe(kCache)) {
        UpdateImage(image_id);
        return;
    }
    auto& ctr = sc.Counters(kCache);
    ++ctr.eligible;
    const bool timed = sc.SampleTimer(kCache);
    const u64 t0 = timed ? sc.Now() : 0;
    const DrawToken t = sc.Capture(0, scheduler.CurrentTick());
    const u32 index = image_id.index;
    const bool would_hit = sc.DedupProbe(index, t);
    if (timed) {
        ctr.guard_ns += sc.CorrectSample(sc.Now() - t0);
        ++ctr.guard_samples;
    }
    if (!would_hit) {
        ++ctr.miss_key;
        const u64 m0 = timed ? sc.Now() : 0;
        UpdateImage(image_id);
        if (timed) {
            ctr.miss_ns += sc.CorrectSample(sc.Now() - m0);
            ++ctr.miss_samples;
        }
        sc.DedupCommit(index, t);
        return;
    }
    ++ctr.hits;
    if (sc.MayConsume(kCache) && !sc.ShouldVerify(kCache)) {
        return; // consumed hit: same image, same tick, all lanes unchanged
    }
    if (sc.GetState(kCache) == State::Learning) {
        // Observe-only: instruments never change behavior.
        UpdateImage(image_id);
        return;
    }
    // Predict-then-execute. Premise (read-only whitelist): the dirty flags a
    // redundant UpdateImage would find must be clear.
    const bool premise_clean = False(slot_images[image_id].flags & ImageFlagBits::Dirty);
    UpdateImage(image_id); // authoritative path, exactly once
    if (premise_clean) {
        sc.RecordVerifyClean(kCache);
    } else {
        // A racing CPU fault legitimately sets a dirty flag between the
        // hit-check and here; a moved lane means aborted, not divergence.
        const DrawToken t2 = sc.Capture(0, scheduler.CurrentTick());
        if (t2.mem_gen != t.mem_gen || t2.tex_gen != t.tex_gen) {
            sc.RecordVerifyAborted(kCache);
        } else {
            sc.RecordDivergence(kCache, "dirty flags set under equal lanes");
        }
    }
}

void TextureCache::AssociateStencil(ImageId depth_id, const ImageInfo& depth_info) {
    if (depth_info.stencil_addr == 0 || depth_info.stencil_addr == depth_info.guest_address ||
        !depth_info.props.has_stencil || depth_info.stencil_size == 0) {
        return;
    }
    ImageId stencil_id{};
    ForEachImageInRegion(
        depth_info.stencil_addr, depth_info.stencil_size, [&](ImageId image_id, Image& image) {
            if (image.info.guest_address != depth_info.stencil_addr) {
                return;
            }
            if (image.info.pixel_format == vk::Format::eUndefined ||
                Vulkan::LiverpoolToVK::IsFormatStencilCompatible(image.info.pixel_format)) {
                stencil_id = image_id;
            }
        });
    if (!stencil_id) {
        ImageInfo info{};
        info.guest_address = depth_info.stencil_addr;
        info.guest_size = depth_info.stencil_size;
        info.size = depth_info.size;
        stencil_id = slot_images.Insert(instance, runtime, slot_image_views, info);
        RegisterImage(stencil_id);
    }
    Image& stencil_image = slot_images[stencil_id];
    TouchImage(stencil_image);
    stencil_image.AssociateDepth(depth_id, slot_images[depth_id].image_uid);
}

void TextureCache::RefreshImage(Image& image) {
    if (False(image.flags & ImageFlagBits::Dirty) || image.info.num_samples > 1) {
        return;
    }

    RENDERER_TRACE;
    TRACE_HINT(fmt::format("{:x}:{:x}", image.info.guest_address, image.info.guest_size));

    if (True(image.flags & ImageFlagBits::MaybeCpuDirty) &&
        False(image.flags & ImageFlagBits::CpuDirty)) {
        // The image size should be less than page size to be considered MaybeCpuDirty
        // So this calculation should be very uncommon and reasonably fast
        // For now we'll just check up to 64 first pixels
        const auto addr = std::bit_cast<u8*>(image.info.guest_address);
        const u32 w = std::min(image.info.size.width, u32(8));
        const u32 h = std::min(image.info.size.height, u32(8));

        const u32 s_w = image.info.props.is_block ? Common::DivCeil(w, 4u) : w;
        const u32 s_h = image.info.props.is_block ? Common::DivCeil(h, 4u) : h;
        const u32 size = s_w * s_h * (image.info.num_bits / 8);
        const u64 hash = XXH3_64bits(addr, size);
        if (image.cpu_hash == hash) {
            image.flags &= ~ImageFlagBits::MaybeCpuDirty;
            return;
        }
        image.cpu_hash = hash;
    }

    image.gpu_hash = 0;

    const u32 num_layers = image.info.resources.layers;
    const u32 num_mips = image.info.resources.levels;

    SmallVector<vk::BufferImageCopy, 14> image_copies;
    for (u32 m = 0; m < num_mips; m++) {
        const u32 width = std::max(image.info.size.width >> m, 1u);
        const u32 height = std::max(image.info.size.height >> m, 1u);
        const u32 depth =
            image.info.props.is_volume ? std::max(image.info.size.depth >> m, 1u) : 1u;
        const auto [mip_size, mip_pitch, mip_height, mip_offset] = image.info.mips_layout[m];
        const u32 extent_width = mip_pitch ? std::min<u32>(mip_pitch, width) : width;
        const u32 extent_height = mip_height ? std::min<u32>(mip_height, height) : height;
        image_copies.push_back({
            .bufferOffset = mip_offset,
            .bufferRowLength = mip_pitch,
            .bufferImageHeight = mip_height,
            .imageSubresource{
                .aspectMask = image.aspect_mask & ~vk::ImageAspectFlagBits::eStencil,
                .mipLevel = m,
                .baseArrayLayer = 0,
                .layerCount = num_layers,
            },
            .imageOffset = {0, 0, 0},
            .imageExtent = {extent_width, extent_height, depth},
        });
    }

    if (image_copies.empty()) {
        image.flags &= ~ImageFlagBits::Dirty;
        return;
    }

    scheduler.EndRendering();

    const auto [in_buffer, in_offset] =
        buffer_cache.ObtainBufferForImage(image.info.guest_address, image.info.guest_size);
    const auto [buffer, offset] = tile_manager.DetileImage(in_buffer, in_offset, image.info);
    for (auto& copy : image_copies) {
        copy.bufferOffset += offset;
    }

    runtime.UploadImage(&image, buffer, image_copies);
}

vk::Sampler TextureCache::GetSampler(const AmdGpu::Sampler& sharp,
                                     AmdGpu::BorderColorBuffer border_color_base,
                                     const bool is_depth) {
    using namespace VideoCore::Skipcache;
    auto& sc = Framework::Instance();
    constexpr auto kCache = CacheId::Sampler;
    static_assert(sizeof(AmdGpu::Sampler) == 16);
    ++sampler_calls_;
    // Compare and plain uses of one S# need separate samplers, so the key carries
    // is_depth in the S#'s reserved word-3 bits 12..29 (raw1 bits 44..61, between
    // border_color_ptr and border_color_type), which are masked out.
    constexpr u64 kReservedBits = u64{0x3FFFF} << 44;
    auto raw = std::bit_cast<std::array<u64, 2>>(sharp);
    raw[1] = (raw[1] & ~kReservedBits) | (u64{is_depth} << 44);
    // Every S# field reaches the set index: the filters, max_lod, border color
    // and clamp modes all sit above the low bits of either word.
    const u64 mix = (raw[0] ^ (raw[1] * 0x9E3779B97F4A7C15ULL)) * 0xC2B2AE3D27D4EB4FULL;
    SamplerMemoEntry* const set = &sampler_memo_[(mix >> 56) * 2];
    SamplerMemoEntry* e = nullptr;
    // Word compares: the array compare spilled both key words to build one
    // vector test, and a vector load over two scalar stores cannot forward.
    if (set[0].handle && set[0].key[0] == raw[0] && set[0].key[1] == raw[1]) {
        e = &set[0];
    } else if (set[1].handle && set[1].key[0] == raw[0] && set[1].key[1] == raw[1]) {
        e = &set[1];
    }
    const bool fast_active = sc.ActiveMode() == Mode::Adaptive || sc.ActiveMode() == Mode::Forced;
    if (fast_active && e) {
        // An equal touch tick makes the LRU touch a no-op, so the hit reduces
        // to returning the memoized handle.
        if (e->touch_tick != static_cast<u32>(gc_tick)) {
            sampler_lru_cache.Touch(slot_samplers[e->id], gc_tick);
            e->touch_tick = static_cast<u32>(gc_tick);
            ++sampler_touches_;
        }
        return e->handle;
    }
    const bool probing = sc.Active() && sc.ShouldProbe(kCache);
    bool would_hit = false;
    bool timed = false;
    u64 t0 = 0;
    if (probing) {
        auto& ctr = sc.Counters(kCache);
        ++ctr.eligible;
        timed = sc.SampleTimer(kCache);
        t0 = timed ? sc.Now() : 0;
        // The memo mirrors the map key exactly (the S# bytes plus the compare flag).
        if (e) {
            would_hit = true;
            ++ctr.hits;
        } else if (!set[0].handle && !set[1].handle) {
            ++ctr.miss_cold;
        } else {
            ++ctr.miss_key;
        }
        if (timed) {
            ctr.guard_ns += sc.CorrectSample(sc.Now() - t0);
            ++ctr.guard_samples;
        }
        if (would_hit && sc.MayConsume(kCache) && !sc.ShouldVerify(kCache)) {
            // Consumed hit still touches the LRU: never starve the GC the
            // cache depends on.
            sampler_lru_cache.Touch(slot_samplers[e->id], gc_tick);
            e->touch_tick = static_cast<u32>(gc_tick);
            return e->handle;
        }
    }
    const u64 m0 = timed && !would_hit ? sc.Now() : 0;
    ++sampler_slow_;
    const u64 hash = XXH3_64bits(raw.data(), sizeof(raw));
    const auto [it, new_sampler] = samplers.try_emplace(hash);
    if (new_sampler) {
        it->second = slot_samplers.Insert(instance, sharp, border_color_base, is_depth);
        Sampler& sampler = slot_samplers[it->second];
        sampler.hash = hash;
        sampler_lru_cache.Insert(sampler, gc_tick);
    }
    Sampler& sampler = slot_samplers[it->second];
    sampler_lru_cache.Touch(sampler, gc_tick);
    const vk::Sampler handle = sampler.Handle();
    if (timed && !would_hit) {
        auto& ctr = sc.Counters(kCache);
        ctr.miss_ns += sc.CorrectSample(sc.Now() - m0);
        ++ctr.miss_samples;
    }
    if (probing && would_hit && sc.GetState(kCache) != State::Learning) {
        if (e->handle == handle) {
            sc.RecordVerifyClean(kCache);
        } else {
            sc.RecordDivergence(kCache, "sampler handle mismatch");
            e->handle = vk::Sampler{};
        }
    }
    if (!would_hit && (probing || fast_active)) {
        // e is null on every path that reaches here: the fast arm returned
        // whenever fast_active && e, and under probing would_hit == (e != nullptr).
        // The touch tick is stamped right after Insert/Touch at gc_tick, so an
        // equal stamp implies the LRU item tick equals gc_tick. Ticks tie
        // within a submit, so the eviction falls back to way 0.
        SamplerMemoEntry* victim;
        if (!set[0].handle) {
            victim = &set[0];
        } else if (!set[1].handle) {
            victim = &set[1];
        } else {
            victim = set[0].touch_tick <= set[1].touch_tick ? &set[0] : &set[1];
        }
        *victim = SamplerMemoEntry{
            .key = raw,
            .handle = handle,
            .id = it->second,
            .touch_tick = static_cast<u32>(gc_tick),
        };
        if (probing) {
            sc.NotifyPopulated(kCache);
        }
    }
    return handle;
}

bool TextureCache::MemoEntryMatches(const FindImageMemoEntry& e, const ImageDesc& desc,
                                    ImageId image_id) const {
    const u8 view_key = ViewKeyOf(desc);
    return e.valid && e.image_id == image_id && e.type == static_cast<u8>(desc.type) &&
           e.view_key == view_key &&
           e.tsharp_raw == std::bit_cast<std::array<u64, 4>>(desc.deferred_tsharp) &&
           e.view_info == desc.view_info;
}

void TextureCache::RecordBindNoop(ImageId image_id, const ImageDesc& desc,
                                  vk::ImageLayout dst_layout) {
    FindImageMemoEntry& e = find_image_memo_[desc.memo_slot];
    const Image& image = slot_images[image_id];
    if (!MemoEntryMatches(e, desc, image_id) || e.view_backing != image.backing) {
        return;
    }
    // A no-op answered now repeats until the backing's epoch moves; the layout
    // stored with it is the one the descriptor reads.
    const bool noop =
        image.BarriersNoop(*image.backing, dst_layout, vk::AccessFlagBits2::eShaderRead,
                           Image::kShaderReadStages, desc.view_info.range);
    e.bind_epoch = noop ? image.backing->state_epoch : 0;
    e.bind_layout = image.backing->state.layout;
    ++bind_noop_records_;
    bind_noop_zero_ += !noop;
}

void TextureCache::RegisterImage(ImageId image_id) {
    Image& image = slot_images[image_id];
    ASSERT_MSG(False(image.flags & ImageFlagBits::Registered),
               "Trying to register an already registered image");
    image.flags |= ImageFlagBits::Registered;
    image.memory_usage_counter = &total_used_memory;
    total_used_memory += Common::AlignUp(image.SizeBytes(), 1024);
    image_lru_cache.Insert(image, gc_tick);
    const auto& info = image.info;
    ASSERT_MSG((info.guest_address & 0xff) == 0, "Trying to register an unaligned image");
    // The record must exist before the id is reachable through the page table,
    // which unlocked readers walk.
    AddrFilterOf(image_id.index) = AddrFilter{
        .guest_size = image.info.guest_size,
        .pixel_format = image.info.pixel_format,
        .type = static_cast<u32>(image.info.type),
        .resources = image.info.resources,
        .size = image.info.size,
    };
    {
        // The coverage bit precedes the page table entry, which the unlocked
        // fault probe relies on.
        std::scoped_lock lk{cover_mutex_};
        CoverSet(info.guest_address, info.guest_size);
        ForEachPage(info.guest_address, info.guest_size, [this, image_id, info](u64 page) {
            page_table[page].entries.emplace_back(BucketEntry{
                .key = u32(info.guest_address >> 8),
                .size = info.guest_size,
                .id = image_id,
            });
        });
    }
    if (findimg_range_inval) {
        InvalidateMemoForImage(info);
    }
    Skipcache::Framework::Instance().BumpTexGen();
}

void TextureCache::UnregisterImage(ImageId image_id) {
    Image& image = slot_images[image_id];
    ASSERT_MSG(True(image.flags & ImageFlagBits::Registered),
               "Trying to unregister an already unregistered image");
    image.flags &= ~ImageFlagBits::Registered;
    image.memory_usage_counter = nullptr;
    image_lru_cache.Free(image);
    total_used_memory -= Common::AlignUp(image.SizeBytes(), 1024);
    {
        std::scoped_lock lk{cover_mutex_};
        ForEachPage(image.info.guest_address, image.info.guest_size, [this, image_id](u64 page) {
            const auto page_it = page_table.find(page);
            ASSERT_MSG(page_it, "Unregistering unregistered page={:#x}", page << Traits::PAGE_BITS);
            auto& entries = page_it->entries;
            const auto vector_it = std::ranges::find(entries, image_id, &BucketEntry::id);
            ASSERT_MSG(vector_it != entries.end(), "Unregistering unregistered image in page={:#x}",
                       page << Traits::PAGE_BITS);
            entries.erase(vector_it);
        });
        CoverRecompute(image.info.guest_address, image.info.guest_size);
    }
    if (findimg_range_inval) {
        InvalidateMemoForImage(image.info);
    }
    Skipcache::Framework::Instance().BumpTexGen();
}

TextureCache::MemoRange TextureCache::MemoRangeOf(VAddr addr, u64 size) noexcept {
    // The walk may over-invalidate, never miss; a zero-size image still owns one
    // page, matching FindImage's max(size, 1).
    constexpr u64 MaxPage = std::numeric_limits<u32>::max();
    constexpr u64 PageShift = 12;
    const u64 lo = static_cast<u64>(addr) >> PageShift;
    const u64 hi =
        (static_cast<u64>(addr) + std::max<u64>(size, 1) + ((1ULL << PageShift) - 1)) >> PageShift;
    const u32 lo_page = static_cast<u32>(std::min<u64>(lo, MaxPage - 1));
    return MemoRange{lo_page, static_cast<u32>(std::clamp<u64>(hi, lo_page + 1, MaxPage))};
}

void TextureCache::MemoRangeWalk(const MemoRange* ranges, u32 count) {
    if (count == 0) {
        return;
    }
    ++memo_range_walks_;
    // One pass for the whole burst: the union bound rejects the entries no
    // freed image can touch with a single compare.
    u32 lo_min = ranges[0].lo_page;
    u32 hi_max = ranges[0].hi_page;
    for (u32 b = 1; b < count; ++b) {
        lo_min = std::min(lo_min, ranges[b].lo_page);
        hi_max = std::max(hi_max, ranges[b].hi_page);
    }
    const size_t entries = memo_range_.size();
    for (size_t i = 0; i < entries; ++i) {
        const MemoRange e = memo_range_[i];
        if (e.lo_page >= hi_max || lo_min >= e.hi_page) {
            continue;
        }
        for (u32 b = 0; b < count; ++b) {
            const MemoRange& r = ranges[b];
            if (e.lo_page < r.hi_page && r.lo_page < e.hi_page) {
                // Only entries that were live count: the measured disjoint
                // fraction is inval versus the generation misses it replaces.
                memo_range_inval_ += find_image_memo_[i].valid ? 1 : 0;
                find_image_memo_[i].valid = false;
                memo_range_[i] = MemoRange{};
                break;
            }
        }
    }
}

SHAD_NO_INLINE void TextureCache::InvalidateMemoRange(VAddr addr, u64 size) {
    // The side array and the memo's valid bits are written by this walk and by
    // the populate, both on the GPU command thread; InvalidateMemoForImage
    // sends every other thread to a generation bump.
    DEBUG_ASSERT_MSG(liverpool == nullptr || liverpool->OnGpuThread(),
                     "image memo range invalidation off the GPU command thread");
    const MemoRange r = MemoRangeOf(addr, size);
    if (memo_range_batching_ && memo_range_batch_count_ < MemoRangeBatchMax) {
        // Queued: the batch is flushed when the garbage collector pass that
        // opened it ends, and no memo probe can run in between.
        memo_range_batch_[memo_range_batch_count_++] = r;
        return;
    }
    MemoRangeWalk(&r, 1);
}

void TextureCache::InvalidateMemoForImage(const ImageInfo& info) {
    // Registration and unregistration also run on guest threads (the video-out
    // registration route and UnmapMemory), which must not write the side array
    // the memo probe reads. They bump the generation instead, after the page
    // table edit, so no entry certified before the edit outlives it.
    if (liverpool != nullptr && liverpool->OnGpuThread()) {
        InvalidateMemoRange(info.guest_address, info.guest_size);
    } else {
        BumpImgMemoGen();
    }
}

SHAD_NO_INLINE void TextureCache::FlushMemoRangeBatch() {
    const u32 count = memo_range_batch_count_;
    memo_range_batch_count_ = 0;
    MemoRangeWalk(memo_range_batch_.data(), count);
}

void TextureCache::TrackImage(ImageId image_id) {
    auto& image = slot_images[image_id];
    if (False(image.flags & ImageFlagBits::Registered)) {
        return;
    }
    const auto image_begin = image.info.guest_address;
    const auto image_end = image.info.guest_address + image.info.guest_size;
    if (image_begin == image.track_addr && image_end == image.track_addr_end) {
        return;
    }

    std::scoped_lock lk{image.mutex};
    if (image.IsUntracked()) {
        page_manager.UpdatePageWatchers(image_begin, image.info.guest_size, PageOp::Track);
    } else {
        if (image_begin < image.track_addr) {
            page_manager.UpdatePageWatchers(image_begin, image.track_addr - image_begin,
                                            PageOp::Track);
        }
        if (image.track_addr_end < image_end) {
            page_manager.UpdatePageWatchers(image.track_addr_end, image_end - image.track_addr_end,
                                            PageOp::Track);
        }
    }
    image.track_addr = image_begin;
    image.track_addr_end = image_end;
    MarkDirtyIfEdgesModified(image);
    image.head_hash = 0;
    image.tail_hash = 0;
}

void TextureCache::UntrackImage(ImageId image_id) {
    auto& image = slot_images[image_id];
    image.MarkFastStateDirty();
    if (image.IsUntracked()) {
        return;
    }
    const auto addr = image.track_addr;
    const auto size = image.track_addr_end - image.track_addr;
    if (size != 0) {
        page_manager.UpdatePageWatchers(addr, size, PageOp::Untrack);
    }
    image.track_addr = 0;
    image.track_addr_end = 0;
}

void TextureCache::UntrackImageHead(ImageId image_id) {
    auto& image = slot_images[image_id];
    image.MarkFastStateDirty();
    const auto image_begin = image.info.guest_address;
    if (image.IsUntracked() || image_begin < image.track_addr) {
        return;
    }
    const auto addr = page_manager.GetNextPageAddr(image_begin);
    const auto size = addr - image_begin;
    image.head_hash = HashBackingMemory(image_begin, size);
    page_manager.UpdatePageWatchers(image_begin, size, PageOp::Untrack);

    image.track_addr = addr;
    if (image.track_addr == image.track_addr_end) {
        // This image spans only 2 pages and both are modified,
        // but the image itself was not directly affected.
        // Cehck its hash later.
        MarkAsMaybeDirty(image_id, image);
    }
}

void TextureCache::UntrackImageTail(ImageId image_id) {
    auto& image = slot_images[image_id];
    image.MarkFastStateDirty();
    const auto image_end = image.info.guest_address + image.info.guest_size;
    if (image.IsUntracked() || image.track_addr_end < image_end) {
        return;
    }
    ASSERT(image.track_addr_end != 0);
    const auto addr = page_manager.GetPageAddr(image_end);
    const auto size = image_end - addr;
    image.tail_hash = HashBackingMemory(addr, size);
    image.track_addr_end = addr;
    if (image.track_addr == image.track_addr_end) {
        // This image spans only 2 pages and both are modified,
        // but the image itself was not directly affected.
        // Cehck its hash later.
        MarkAsMaybeDirty(image_id, image);
    }
    page_manager.UpdatePageWatchers(addr, size, PageOp::Untrack);
}

void TextureCache::MarkDirtyIfEdgesModified(Image& image) {
    const auto image_begin = image.info.guest_address;
    const auto image_end = image.info.guest_address + image.info.guest_size;
    if (image.head_hash != 0) {
        const auto head_end = page_manager.GetNextPageAddr(image_begin);
        if (HashBackingMemory(image_begin, head_end - image_begin) != image.head_hash) {
            image.flags |= ImageFlagBits::CpuDirty;
        }
    }
    if (image.tail_hash != 0) {
        const auto tail_begin = page_manager.GetPageAddr(image_end);
        if (HashBackingMemory(tail_begin, image_end - tail_begin) != image.tail_hash) {
            image.flags |= ImageFlagBits::CpuDirty;
        }
    }
}

void TextureCache::GarbageCollectImages() {
    if (instance.CanReportMemoryUsage()) {
        total_used_memory = instance.GetDeviceMemoryUsage();
    }
    if (total_used_memory < trigger_gc_memory) {
        return;
    }
    lru_lazy_gc_runs_ += lru_lazy_touch;
    u64 lazy_visits = 0;
    bool lazy_hard = false;
    // Every free in this pass queues its range and the memo is cleared in one walk
    // when the pass ends; memo probes run on this thread, never inside the pass.
    memo_range_batching_ = findimg_range_inval;
    SCOPE_EXIT {
        FlushMemoRangeBatch();
        memo_range_batching_ = false;
    };
    bool pressured = false;
    bool aggresive = false;
    u64 memory_usage = total_used_memory;
    u64 ticks_to_destroy = 0;
    size_t num_deletions = 0;
    boost::container::small_vector<ImageId, 8> download_queue;
    boost::container::small_vector<ImageId, 8> maybe_download;

    const auto configure = [&](bool allow_aggressive) {
        pressured = memory_usage >= pressure_gc_memory;
        aggresive = allow_aggressive && memory_usage >= critical_gc_memory;
        ticks_to_destroy = aggresive ? 160 : pressured ? 80 : 16;
        ticks_to_destroy = std::min(ticks_to_destroy, gc_tick);
        num_deletions = aggresive ? 40 : pressured ? 20 : 10;
        lazy_hard |= pressured || aggresive;
    };
    const auto clean_up = [&](Image& image) {
        if (lru_lazy_touch) {
            ++lazy_visits;
            // The list tick is only a lower bound in lazy mode, so an entry touched inside
            // the walk window is relinked here, at gc_tick so the list stays sorted for
            // ForEachItemBelow's early-out.
            if (gc_tick - image.gc_tick_accessed_last < ticks_to_destroy) {
                image_lru_cache.Touch(image, gc_tick);
                ++lru_lazy_relinks_;
                return false;
            }
        }
        if (num_deletions == 0) {
            return true;
        }
        if (True(image.flags & ImageFlagBits::Collected)) {
            return false;
        }
        MarkDirtyIfEdgesModified(image);
        const bool download = image.HasGpuValidData();
        if (download && (!pressured || !image.CanBeDownloaded())) {
            return false;
        }
        --num_deletions;
        memory_usage -= Common::AlignUp(image.SizeBytes(), 1024);
        image.flags |= ImageFlagBits::Collected;
        const auto image_id = slot_images.GetSlotId(image);
        if (download) {
            if (image.gpu_hash != 0) {
                maybe_download.push_back(image_id);
            } else {
                download_queue.push_back(image_id);
            }
        } else {
            FreeImage(image_id);
        }
        lru_lazy_frees_ += lru_lazy_touch;
        if (memory_usage < critical_gc_memory) {
            if (aggresive) {
                num_deletions >>= 2;
                aggresive = false;
                return false;
            }
            if (pressured && memory_usage < pressure_gc_memory) {
                num_deletions >>= 1;
                pressured = false;
            }
        }
        return false;
    };

    // Try to remove anything old enough and not high priority.
    configure(false);
    image_lru_cache.ForEachItemBelow(gc_tick - ticks_to_destroy, clean_up);

    if (memory_usage >= critical_gc_memory) {
        // If we are still over the critical limit, run an aggressive GC
        configure(true);
        image_lru_cache.ForEachItemBelow(gc_tick - ticks_to_destroy, clean_up);
    }
    // Per-pass worst case: a per300f total cannot tell an amortised pass from a
    // one-off sweep of the whole live set after a long stretch below the trigger.
    lru_lazy_visits_ += lazy_visits;
    lru_lazy_maxvisit_ = std::max(lru_lazy_maxvisit_, lazy_visits);
    lru_lazy_hard_ += lru_lazy_touch && lazy_hard;

    // The images' readback memory is owned from the record of a download to its write-back, so
    // no faulting thread reads it back meanwhile. Ownership comes in whole lock units, so images
    // that share a unit own one range.
    using ImageRanges = boost::container::small_vector<std::pair<VAddr, VAddr>, 8>;
    const auto page_ranges = [&](const auto& image_ids) {
        ImageRanges ranges;
        for (const auto& image_id : image_ids) {
            const auto& info = slot_images[image_id].info;
            ranges.emplace_back(
                Common::AlignDown(info.guest_address, BufferCache::READBACK_LOCK_SIZE),
                Common::AlignUp(info.guest_address + info.guest_size,
                                BufferCache::READBACK_LOCK_SIZE));
        }
        std::ranges::sort(ranges);
        size_t num_merged = 0;
        for (const auto [start, end] : ranges) {
            if (num_merged != 0 && start <= ranges[num_merged - 1].second) {
                ranges[num_merged - 1].second = std::max(ranges[num_merged - 1].second, end);
            } else {
                ranges[num_merged++] = {start, end};
            }
        }
        ranges.resize(num_merged);
        return ranges;
    };
    const auto own = [&](const ImageRanges& ranges) {
        for (const auto& [start, end] : ranges) {
            buffer_cache.AcquireWindows(start, end - start);
        }
    };
    const auto release = [&](const ImageRanges& ranges) {
        for (const auto& [start, end] : ranges) {
            buffer_cache.ReleaseWindows(start, end - start);
        }
    };

    if (!maybe_download.empty()) {
        const auto owned = page_ranges(maybe_download);
        own(owned);
        for (const auto& image_id : maybe_download) {
            const auto& image = slot_images[image_id];
            buffer_cache.ReadMemory(image.info.guest_address, image.info.guest_size, false, true,
                                    true);
        }
        // wait for memory reads to finish
        scheduler.Finish();
        scheduler.DrainPendingOperations();
        release(owned);

        for (const auto& image_id : maybe_download) {
            const auto& image = slot_images[image_id];
            const u64 hash = HashBackingMemory(image.info.guest_address, image.info.guest_size);
            if (image.gpu_hash == hash) {
                download_queue.push_back(image_id);
            } else {
                FreeImage(image_id);
            }
        }
    }

    const auto owned = page_ranges(download_queue);
    own(owned);
    for (const auto& image_id : download_queue) {
        buffer_cache.ReadEdgeImagePages(slot_images[image_id]);
    }
    for (const auto& image_id : download_queue) {
        DownloadImageMemory(image_id, DownloadMemoryFlags::DiscardBufferCache);
    }

    if (!download_queue.empty()) {
        // We need to make downloads synchronous. It is possible that the contents
        // of the image are requested before they are downloaded in which case
        // outdated buffer cache contents are used instead.
        scheduler.Finish();
        scheduler.DrainPendingOperations();
    }

    release(owned);
    for (const auto& image_id : download_queue) {
        FreeImage(image_id);
    }

    ASSERT(memory_usage == total_used_memory);
}

void TextureCache::GarbageCollectSamplers() {
    total_used_samplers = samplers.size();
    if (total_used_samplers < trigger_gc_samplers) {
        return;
    }
    bool pressured = false;
    bool aggresive = false;
    bool erased = false;
    u64 ticks_to_destroy = 0;
    size_t num_deletions = 0;

    const auto configure = [&](bool allow_aggressive) {
        pressured = total_used_samplers >= pressure_gc_samplers;
        aggresive = allow_aggressive && total_used_samplers >= critical_gc_samplers;
        ticks_to_destroy = aggresive ? 160 : pressured ? 80 : 16;
        ticks_to_destroy = std::min(ticks_to_destroy, gc_tick);
        num_deletions = aggresive ? 40 : pressured ? 20 : 10;
    };
    const auto clean_up = [&](Sampler& sampler) {
        if (num_deletions == 0) {
            return true;
        }
        --num_deletions;
        sampler_lru_cache.Free(sampler);
        samplers.erase(sampler.hash);
        // Recorded descriptor pushes may still name the handle; it dies once the GPU passed them.
        scheduler.DeferOperation([handle = sampler.ReleaseHandle()] {});
        const auto sampler_id = slot_samplers.GetSlotId(sampler);
        slot_samplers.Erase(sampler_id);
        erased = true;
        return false;
    };

    // Try to remove anything old enough and not high priority.
    configure(false);
    sampler_lru_cache.ForEachItemBelow(gc_tick - ticks_to_destroy, clean_up);

    if (total_used_samplers >= critical_gc_samplers) {
        // If we are still over the critical limit, run an aggressive GC
        configure(true);
        sampler_lru_cache.ForEachItemBelow(gc_tick - ticks_to_destroy, clean_up);
    }
    if (erased) {
        sampler_memo_.fill({});
    }
}

void TextureCache::RunGarbageCollector() {
    GarbageCollectImages();
    GarbageCollectSamplers();
    ++gc_tick;
}

// The victim is the first invalid way, else the way with the smallest touch
// stamp; with one way the scan never reads the stamp line.
u32 TextureCache::MemoVictim(const FindImageMemoEntry* set, u32 ways) const {
    for (u32 w = 0; w < ways; ++w) {
        if (!set[w].valid) {
            return w;
        }
    }
    u32 victim = 0;
    for (u32 w = 1; w < ways; ++w) {
        if (set[w].touch_stamp < set[victim].touch_stamp) {
            victim = w;
        }
    }
    return victim;
}

void TextureCache::DeleteImage(ImageId image_id) {
    Image& image = slot_images[image_id];
    ASSERT_MSG(image.IsUntracked(), "Image was not untracked");
    ASSERT_MSG(False(image.flags & ImageFlagBits::Registered), "Image was not unregistered");

    // Remove any registered meta areas.
    const auto& meta_info = image.info.meta_info;
    if (meta_info.cmask_addr) {
        UnregisterMeta(meta_info.cmask_addr, image.image_uid);
    }
    if (meta_info.fmask_addr) {
        UnregisterMeta(meta_info.fmask_addr, image.image_uid);
    }
    if (meta_info.htile_addr) {
        UnregisterMeta(meta_info.htile_addr, image.image_uid);
    }

    {
        std::unique_lock lk{download_images_mutex};
        if (download_images.contains(image_id)) {
            download_images.erase(image_id);
        }
    }

    // Reclaim image and any image views it references.
    scheduler.DeferOperation([this, image_id] {
        Image& image = slot_images[image_id];
        for (auto& backing : image.backing_images) {
            for (const ImageViewId image_view_id : backing.image_view_ids) {
                slot_image_views.Erase(image_view_id);
            }
        }
        slot_images.Erase(image_id);
    });
    Skipcache::Framework::Instance().BumpTexGen();
    PhotoReadback::Forget(image_id);
}

} // namespace VideoCore
