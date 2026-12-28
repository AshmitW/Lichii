// SPDX-FileCopyrightText: Copyright 2026 Lichii Project
// SPDX-License-Identifier: GPL-3.0-or-later

// NVIDIA DLSS Frame Generation on Linux through the driver's NGX library (libnvidia-ngx-dlssg.so).
// Unlike Windows (where NVIDIA Streamline hooks the swapchain), Linux NGX writes generated frames
// into Vulkan images that Lichii's FrameGen and PresentManager pace and present.

#pragma once

#include <atomic>
#include <cstddef>
#include <vector>

#include "common/common_types.h"
#include "video_core/vulkan_common/ngx.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {

class Device;
class MemoryAllocator;
class Scheduler;

class DlssgFrameGen {
public:
    DlssgFrameGen(const Device& device, MemoryAllocator& allocator, VkExtent2D extent,
                  VkFormat format, bool hdr, u32 max_outputs);
    ~DlssgFrameGen();

    DlssgFrameGen(const DlssgFrameGen&) = delete;
    DlssgFrameGen& operator=(const DlssgFrameGen&) = delete;

    /// Evaluates up to `wanted` generated frames for the current real frame `source`. Returns how
    /// many generated frames were actually produced (0 when the game gave no DLSS-G inputs, such
    /// as menus, movies or loading screens, or when NGX failed).
    [[nodiscard]] size_t Process(Scheduler& scheduler, VkImage source, VkRect2D guest_rect,
                                 size_t wanted, bool generate);

    /// Copies generated frame `generation` (0-based) into `destination`.
    void Generate(Scheduler& scheduler, VkImage destination, size_t generation);

    [[nodiscard]] bool Failed() const noexcept {
        return failed.load(std::memory_order_relaxed);
    }

    /// Returns and clears the count of generated frames whose deferred NGX evaluation succeeded,
    /// keeping FrameGen's generated-frame counter strictly monotonic.
    [[nodiscard]] u64 TakeCompletedGenerations() noexcept {
        return completed_generations.exchange(0, std::memory_order_relaxed);
    }

private:
    const Device& device;
    VkExtent2D extent{};
    VkFormat format{VK_FORMAT_UNDEFINED};
    bool hdr{};
    vk::Image backbuffer;
    vk::ImageView backbuffer_view;
    std::vector<vk::Image> outputs;
    std::vector<vk::ImageView> output_views;
    Ngx::Feature* feature{};
    VkExtent2D expected_render_extent{};
    bool has_feature{};
    bool produced{};
    u64 frame_id{};
    bool needs_reset{true};
    std::atomic<bool> failed{};
    std::atomic<u64> completed_generations{};
};

} // namespace Vulkan
