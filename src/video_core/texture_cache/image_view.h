// SPDX-FileCopyrightText: Copyright 2024 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <array>
#include <cstring>
#include <type_traits>

#include "video_core/amdgpu/pixel_format.h"
#include "video_core/amdgpu/regs_depth.h"
#include "video_core/amdgpu/resource.h"
#include "video_core/renderer_vulkan/vk_common.h"
#include "video_core/texture_cache/types.h"

namespace AmdGpu {
struct ColorBuffer;
}

namespace Shader {
struct ImageResource;
}

namespace Vulkan {
class Instance;
class Scheduler;
} // namespace Vulkan

namespace VideoCore {

struct ImageViewInfo {
    ImageViewInfo() = default;
    ImageViewInfo(const AmdGpu::Image& image, const Shader::ImageResource& desc) noexcept;
    ImageViewInfo(const AmdGpu::Image& image, bool is_storage_, bool is_depth,
                  bool is_array) noexcept;
    ImageViewInfo(const AmdGpu::ColorBuffer& col_buffer) noexcept;
    ImageViewInfo(const AmdGpu::DepthBuffer& depth_buffer, AmdGpu::DepthView view,
                  AmdGpu::DepthControl ctl);

    AmdGpu::ImageType type = AmdGpu::ImageType::Color2D;
    vk::Format format = vk::Format::eR8G8B8A8Unorm;
    SubresourceRange range;
    AmdGpu::CompMapping mapping{AmdGpu::IdentityMapping};
    // CompMapping is two bytes; owned like the tail below for the memcmp.
    std::array<u8, 2> mapping_reserved{};
    u32 min_lod = 0;
    bool is_storage = false;
    // Explicit tail: with every byte owned, the equality below may legally be
    // one memcmp, which vectorizes where the memberwise walk did not.
    std::array<u8, 3> reserved{};

    bool operator==(const ImageViewInfo& other) const noexcept {
        static_assert(std::has_unique_object_representations_v<ImageViewInfo>);
        return std::memcmp(this, &other, sizeof(other)) == 0;
    }
};

struct Image;

struct ImageView {
    ImageView(const Vulkan::Instance& instance, const ImageViewInfo& info, const Image& image,
              vk::Image view_image);
    ~ImageView();

    ImageView(const ImageView&) = delete;
    ImageView& operator=(const ImageView&) = delete;

    ImageView(ImageView&&) = default;
    ImageView& operator=(ImageView&&) = default;

    ImageViewInfo info;
    vk::UniqueImageView image_view;
};

} // namespace VideoCore
