// SPDX-FileCopyrightText: Copyright 2026 Lichii Project
// SPDX-License-Identifier: GPL-3.0-or-later

// NVIDIA Reflex on Vulkan through VK_NV_low_latency2. Used on Linux alongside NGX DLSS Frame
// Generation (where NVIDIA Streamline's Reflex plugin does not exist).

#pragma once

#include <atomic>

#include "common/common_types.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {

class Device;

struct LowLatencyFrame {
    u64 id{};
    u64 generation{};
};

class LowLatency {
public:
    explicit LowLatency(const Device& device);
    ~LowLatency() = default;

    [[nodiscard]] bool IsSupported() const noexcept {
        return supported;
    }

    /// Configures low-latency sleep mode on `swapchain`. Safe to call on every swapchain
    /// creation or when toggling DLSS-G on/off.
    [[nodiscard]] bool ConfigureSwapchain(VkSwapchainKHR swapchain, bool enabled,
                                          bool boost = false, u32 minimum_interval_us = 0);

    /// Sleeps until the driver wants the next frame started (bounded wait, never deadlocks on a
    /// hidden window).
    void Sleep(VkSwapchainKHR swapchain);

    /// Records a Vulkan latency marker for `present_id`.
    void SetMarker(VkSwapchainKHR swapchain, u64 present_id, u32 marker);

    /// Marks the present queue as carrying an out-of-band (generated) present.
    void NotifyOutOfBandPresent(VkQueue queue);

    /// Marker values matching VkLatencyMarkerNV so callers do not need #ifdef guards.
    static constexpr u32 MARKER_SIMULATION_START = 0;
    static constexpr u32 MARKER_SIMULATION_END = 1;
    static constexpr u32 MARKER_RENDERSUBMIT_START = 2;
    static constexpr u32 MARKER_RENDERSUBMIT_END = 3;
    static constexpr u32 MARKER_PRESENT_START = 4;
    static constexpr u32 MARKER_PRESENT_END = 5;
    static constexpr u32 MARKER_OUT_OF_BAND_PRESENT_START = 10;
    static constexpr u32 MARKER_OUT_OF_BAND_PRESENT_END = 11;

private:
    const Device& device;
    bool supported{};
    vk::Semaphore sleep_semaphore;
    std::atomic<u64> sleep_value{};
#ifdef VK_NV_LOW_LATENCY_2_EXTENSION_NAME
    PFN_vkSetLatencySleepModeNV set_sleep_mode{};
    PFN_vkLatencySleepNV latency_sleep{};
    PFN_vkSetLatencyMarkerNV set_marker{};
    PFN_vkQueueNotifyOutOfBandNV notify_out_of_band{};
#endif
};

} // namespace Vulkan
