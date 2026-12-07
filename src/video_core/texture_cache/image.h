// SPDX-FileCopyrightText: Copyright 2024 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <atomic>
#include <mutex>
#include <optional>

#include "common/enum.h"
#include "common/incremental_id.h"
#include "common/lru_cache.h"
#include "common/small_vector.h"
#include "common/types.h"
#include "video_core/renderer_vulkan/vk_common.h"
#include "video_core/texture_cache/host_compatibility.h"
#include "video_core/texture_cache/image_info.h"
#include "video_core/texture_cache/image_view.h"

namespace Vulkan {
class Instance;
class Runtime;
} // namespace Vulkan

VK_DEFINE_HANDLE(VmaAllocation)
VK_DEFINE_HANDLE(VmaAllocator)

namespace VideoCore {

enum ImageFlagBits : u32 {
    Empty = 0,
    MaybeCpuDirty = 1 << 0, ///< The page this image is in was touched before the image address
    CpuDirty = 1 << 1,      ///< Contents have been modified from the CPU
    GpuDirty = 1 << 2, ///< Image contents have been modified from the GPU (valid data in buffer
                       ///< cache)
    Dirty = MaybeCpuDirty | CpuDirty | GpuDirty,
    GpuModified = 1 << 3, ///< Contents have been modified from the GPU
    Registered = 1 << 6,  ///< True when the image is registered
    Collected = 1 << 7,   ///< Image is being garbage collected
};
DECLARE_ENUM_FLAG_OPERATORS(ImageFlagBits)

struct UniqueImage {
    explicit UniqueImage() = default;
    explicit UniqueImage(vk::Device device, VmaAllocator allocator)
        : device{device}, allocator{allocator} {}
    ~UniqueImage();

    UniqueImage(const UniqueImage&) = delete;
    UniqueImage& operator=(const UniqueImage&) = delete;

    UniqueImage(UniqueImage&& other)
        : allocator{std::exchange(other.allocator, VK_NULL_HANDLE)},
          allocation{std::exchange(other.allocation, VK_NULL_HANDLE)},
          image{std::exchange(other.image, VK_NULL_HANDLE)}, image_ci{std::move(other.image_ci)},
          size_bytes{std::exchange(other.size_bytes, 0)} {}
    UniqueImage& operator=(UniqueImage&& other) {
        image = std::exchange(other.image, VK_NULL_HANDLE);
        allocator = std::exchange(other.allocator, VK_NULL_HANDLE);
        allocation = std::exchange(other.allocation, VK_NULL_HANDLE);
        image_ci = std::move(other.image_ci);
        size_bytes = std::exchange(other.size_bytes, 0);
        return *this;
    }

    void Create(const vk::ImageCreateInfo& image_ci);

    void Destroy();

    operator vk::Image() const {
        return image;
    }

    operator bool() const {
        return image;
    }

public:
    vk::Device device{};
    VmaAllocator allocator{};
    VmaAllocation allocation{};
    vk::Image image{};
    vk::ImageCreateInfo image_ci{};
    vk::DeviceSize size_bytes{};
};

struct Image : public Common::LRUNode<> {
    explicit Image(const Vulkan::Instance& instance, Vulkan::Runtime& runtime,
                   Common::SlotVector<ImageView>& slot_image_views, const ImageInfo& info);
    ~Image();

    Image(const Image&) = delete;
    Image& operator=(const Image&) = delete;

    Image(Image&&) = delete;
    Image& operator=(Image&&) = delete;

    bool Overlaps(VAddr addr, size_t size) const noexcept {
        return info.guest_address < (addr + size) && addr < (info.guest_address + info.guest_size);
    }

    vk::Image GetImage() const {
        return backing->image.image;
    }

    bool IsUntracked() {
        return track_addr == 0 || track_addr_end == 0;
    }

    bool IsRegistered() const {
        return True(flags & ImageFlagBits::Registered);
    }

    bool HasGpuValidData() const {
        return True(flags & ImageFlagBits::GpuModified) && False(flags & ImageFlagBits::Dirty);
    }

    bool CanBeDownloaded() {
        return HasGpuValidData() && info.num_samples == 1 && !info.props.has_stencil &&
               IsVulkanFormatCompatible(info.pixel_format, backing->image.image_ci.format);
    }

    void AssociateDepth(ImageId depth_image_id, u64 depth_image_uid) {
        depth_id = depth_image_id;
        depth_uid = depth_image_uid;
    }

    void DisassociateDepth() {
        depth_id = {};
        depth_uid = {};
    }

    vk::DeviceSize SizeBytes() const {
        return std::accumulate(
            backing_images.begin(), backing_images.end(), vk::DeviceSize(0),
            [](vk::DeviceSize sum, const BackingImage& bi) { return sum + bi.image.size_bytes; });
    }

    struct BackingImage;

    ImageView& FindView(const ImageViewInfo& view_info, bool ensure_guest_samples = true);
    vk::ImageView FindViewHandle(const ImageViewInfo& view_info, bool ensure_guest_samples = true);
    ImageViewId InsertView(const ImageViewInfo& view_info, BackingImage& view_backing);

    using Barriers = SmallVector<vk::ImageMemoryBarrier2, 32>;
    /// Records that the given query needed no barriers, valid until the
    /// backing's state epoch changes.
    void RecordNoopBarrier(BackingImage& image_backing, vk::ImageLayout dst_layout,
                           vk::AccessFlags2 dst_mask, vk::PipelineStageFlags2 dst_stage,
                           const std::optional<SubresourceRange>& subres_range);

    /// Header fast path for GetBarriers' repeat no-op answer: the memo the
    /// outlined body maintains proves an identical query under an unchanged
    /// state epoch emits nothing. Probing it BEFORE the body's divergent
    /// collapse is sound because every path that makes the collapse
    /// applicable bumps state_epoch, which misses this memo.
    static constexpr vk::PipelineStageFlags2 kShaderReadStages =
        vk::PipelineStageFlagBits2::eAllGraphics | vk::PipelineStageFlagBits2::eComputeShader;
    static constexpr u64 RangeKey(const std::optional<SubresourceRange>& r) {
        return r ? (u64{r->base.level} | (u64{r->base.layer} << 16) |
                    (u64{r->extent.levels} << 32) | (u64{r->extent.layers} << 48))
                 : ~u64{0};
    }
    void BumpStateEpoch(BackingImage& image_backing) {
        ++image_backing.state_epoch;
        backing_epoch = backing->state_epoch;
    }
    bool BarriersNoop(const BackingImage& image_backing, vk::ImageLayout dst_layout,
                      vk::AccessFlags2 dst_mask, vk::PipelineStageFlags2 dst_stage,
                      const std::optional<SubresourceRange>& subres_range) const {
        const u64 range_key = RangeKey(subres_range);
        return image_backing.noop_epoch == image_backing.state_epoch &&
               image_backing.noop_layout == dst_layout && image_backing.noop_access == dst_mask &&
               image_backing.noop_stage == dst_stage && image_backing.noop_range == range_key;
    }

    void GetBarriers(Barriers& out_barriers, BackingImage& image_backing,
                     vk::ImageLayout dst_layout, vk::AccessFlags2 dst_mask,
                     vk::PipelineStageFlags2 dst_stage,
                     std::optional<SubresourceRange> subres_range = {}) {
        if (BarriersNoop(image_backing, dst_layout, dst_mask, dst_stage, subres_range)) {
            return;
        }
        GetBarriersSlow(out_barriers, image_backing, dst_layout, dst_mask, dst_stage, subres_range);
    }
    void GetBarriersSlow(Barriers& out_barriers, BackingImage& image_backing,
                         vk::ImageLayout dst_layout, vk::AccessFlags2 dst_mask,
                         vk::PipelineStageFlags2 dst_stage,
                         std::optional<SubresourceRange> subres_range);

public:
    Vulkan::Runtime* runtime;
    Common::SlotVector<ImageView>* slot_image_views;
    std::mutex mutex;
    ImageInfo info;
    vk::ImageAspectFlags aspect_mask = vk::ImageAspectFlagBits::eColor;
    vk::SampleCountFlags supported_samples = vk::SampleCountFlagBits::e1;
    ImageFlagBits flags = ImageFlagBits::Dirty;
    VAddr track_addr = 0;
    VAddr track_addr_end = 0;

    // Atomic fast state for the UpdateImage fast path: {dirty, tracked,
    // last_touch_tick} in one u64, so the common clean-and-tracked call skips
    // the touch, track and refresh pass.
    static constexpr u64 kFastStateDirty = 1ULL << 0;
    static constexpr u64 kFastStateTracked = 1ULL << 1;
    static constexpr u64 kFastStateTouchShift = 2;
    std::atomic<u64> fast_update_state{kFastStateDirty};

    void MarkFastStateDirty() noexcept {
        fast_update_state.fetch_or(kFastStateDirty, std::memory_order_release);
    }
    void UpdateFastState(u64 touch_tick, bool is_tracked) noexcept {
        u64 state = touch_tick << kFastStateTouchShift;
        if (is_tracked) {
            state |= kFastStateTracked;
        }
        fast_update_state.store(state, std::memory_order_release);
    }
    u64 ReadFastState() const noexcept {
        return fast_update_state.load(std::memory_order_acquire);
    }
    ImageId depth_id{};
    u64 depth_uid{};
    // Grouped with the depth link so a bind touches one or two record lines:
    // the access stamps, the identity checks and the binding bits.
    u64 image_uid{};
    u64 tick_accessed_last{};
    // The garbage collector period of the last access. ResolveOverlap must age
    // by this, not by the scheduler tick: a tick is a flush, so
    // NUM_FRAMES_BEFORE_REMOVAL ticks is about a frame and live targets were freed.
    u64 gc_tick_accessed_last{};
    struct {
        u32 is_bound : 1;
        u32 is_target : 1;
        u32 is_storage : 1;
        u32 force_general : 1;
    } binding{};

    vk::ImageUsageFlags usage_flags;
    vk::FormatFeatureFlags2 format_features;
    struct State {
        vk::PipelineStageFlags2 pl_stage = vk::PipelineStageFlagBits2::eAllCommands;
        vk::AccessFlags2 access_mask = vk::AccessFlagBits2::eNone;
        vk::ImageLayout layout = vk::ImageLayout::eUndefined;
    };
    struct BackingImage {
        UniqueImage image;
        // The draw path's reads cluster below, aligned so the barrier-noop
        // memo probe, the state compare and the descriptor write's layout pay
        // for one line instead of three scattered ones.
        alignas(64) State state;

        // Negative-result memo for GetBarriers. Transitioning an image to a
        // state it already holds is by far the common case (the same textures
        // are re-bound every draw), but proving it costs a scan over every
        // mip x layer. state_epoch changes whenever any tracked state does, so
        // a memo recorded under the current epoch for the same query is exactly
        // reproducible without the scan.
        u64 state_epoch{1};
        u64 noop_epoch{}; // 0 = no memo
        vk::ImageLayout noop_layout{};
        vk::AccessFlags2 noop_access{};
        vk::PipelineStageFlags2 noop_stage{};
        u64 noop_range{};
        std::vector<State> subresource_states;
        // Count of subresource_states entries whose layout or access differ from
        // `state`; GetBarriersSlow recounts it whenever `state` moves while the
        // vector is alive. Zero means the vector is equivalent to empty. Stages
        // are excluded (they do not affect the scan's skip condition);
        // subres_stage_union carries them instead.
        u32 subres_divergent{};
        vk::PipelineStageFlags2 subres_stage_union{};
        // The handle rides beside its key so a view hit ends here instead of
        // chasing the id through the slot vector. image_view_ids stays, pushed in
        // lockstep with view_records: FreeImage's deferred reclaim walks it, and an
        // entry in one vector but not the other leaks the view for the process life.
        struct ViewRecord {
            ImageViewInfo info;
            vk::ImageView handle{};
        };
        SmallVector<ViewRecord, 2> view_records;
        SmallVector<ImageViewId, 2> image_view_ids;
        u32 num_samples;
        bool subrect_valid{};
    };
    BackingImage& AddBacking(const vk::ImageCreateInfo& create_info, u32 num_samples);
    BackingImage& FindBacking(vk::Extent3D extent, u32 num_samples);
    ImageView& FindView(const ImageViewInfo& view_info, BackingImage& view_backing);
    void InvalidateSubrects() {
        for (auto& image_backing : backing_images) {
            image_backing.subrect_valid = false;
        }
    }

    SmallVector<BackingImage, 2> backing_images;
    BackingImage* backing{};
    // Mirror of backing->state_epoch: every bump and backing switch writes it,
    // so the bind path compares it on this line instead of the backing's.
    u64 backing_epoch{};
    // Mirror of backing->num_samples, off the backing's last cache line.
    // Update wherever backing or its sample count changes.
    u32 backing_num_samples{};
    u64* memory_usage_counter{};
    u64 cpu_hash{};
    u64 gpu_hash{};
    u64 head_hash{};
    u64 tail_hash{};

    struct {
        u32 texture : 1;
        u32 storage : 1;
        u32 render_target : 1;
        u32 depth_target : 1;
        u32 vo_surface : 1;
    } usage{};

private:
    static Common::IncrementalIdProvider<u64> global_image_uid;
};

} // namespace VideoCore
