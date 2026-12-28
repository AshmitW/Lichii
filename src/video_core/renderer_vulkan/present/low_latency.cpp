// SPDX-FileCopyrightText: Copyright 2026 Lichii Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include "common/logging.h"
#include "video_core/renderer_vulkan/present/low_latency.h"
#include "video_core/vulkan_common/vk_enum_string_helper.h"
#include "video_core/vulkan_common/vulkan_device.h"

namespace Vulkan {

namespace {

// Never block forever if the compositor stops consuming frames (minimized or hidden window).
constexpr u64 SLEEP_TIMEOUT_NS = 250'000'000ULL;

} // Anonymous namespace

LowLatency::LowLatency(const Device& device_) : device{device_} {
#ifdef VK_NV_LOW_LATENCY_2_EXTENSION_NAME
    if (!device.IsNvLowLatency2Supported()) {
        return;
    }
    const auto& dld = device.GetDispatchLoader();
    const VkDevice logical = *device.GetLogical();
    set_sleep_mode = reinterpret_cast<PFN_vkSetLatencySleepModeNV>(
        dld.vkGetDeviceProcAddr(logical, "vkSetLatencySleepModeNV"));
    latency_sleep = reinterpret_cast<PFN_vkLatencySleepNV>(
        dld.vkGetDeviceProcAddr(logical, "vkLatencySleepNV"));
    set_marker = reinterpret_cast<PFN_vkSetLatencyMarkerNV>(
        dld.vkGetDeviceProcAddr(logical, "vkSetLatencyMarkerNV"));
    notify_out_of_band = reinterpret_cast<PFN_vkQueueNotifyOutOfBandNV>(
        dld.vkGetDeviceProcAddr(logical, "vkQueueNotifyOutOfBandNV"));
    if (!set_sleep_mode || !latency_sleep || !set_marker || !dld.vkWaitSemaphores) {
        return;
    }
    const VkSemaphoreTypeCreateInfo timeline_info{
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
        .pNext = nullptr,
        .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE,
        .initialValue = 0,
    };
    sleep_semaphore = device.GetLogical().CreateSemaphore({
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
        .pNext = &timeline_info,
        .flags = 0,
    });
    supported = true;
    LOG_INFO(Render_Vulkan, "NVIDIA Reflex (VK_NV_low_latency2) ready");
#endif
}

bool LowLatency::ConfigureSwapchain([[maybe_unused]] VkSwapchainKHR swapchain,
                                    [[maybe_unused]] bool enabled, [[maybe_unused]] bool boost,
                                    [[maybe_unused]] u32 minimum_interval_us) {
#ifdef VK_NV_LOW_LATENCY_2_EXTENSION_NAME
    if (!supported || !swapchain) {
        return false;
    }
    const VkLatencySleepModeInfoNV info{
        .sType = VK_STRUCTURE_TYPE_LATENCY_SLEEP_MODE_INFO_NV,
        .pNext = nullptr,
        .lowLatencyMode = enabled ? VK_TRUE : VK_FALSE,
        .lowLatencyBoost = boost ? VK_TRUE : VK_FALSE,
        .minimumIntervalUs = minimum_interval_us,
    };
    if (const VkResult result = set_sleep_mode(*device.GetLogical(), swapchain, &info);
        result != VK_SUCCESS) {
        LOG_WARNING(Render_Vulkan, "VK_NV_low_latency2: vkSetLatencySleepModeNV returned {}",
                    string_VkResult(result));
        return false;
    }
    return true;
#else
    return false;
#endif
}

void LowLatency::Sleep([[maybe_unused]] VkSwapchainKHR swapchain) {
#ifdef VK_NV_LOW_LATENCY_2_EXTENSION_NAME
    if (!supported || !swapchain || !sleep_semaphore) {
        return;
    }
    const u64 target = sleep_value.fetch_add(1, std::memory_order_relaxed) + 1;
    const VkLatencySleepInfoNV info{
        .sType = VK_STRUCTURE_TYPE_LATENCY_SLEEP_INFO_NV,
        .pNext = nullptr,
        .signalSemaphore = *sleep_semaphore,
        .value = target,
    };
    if (const VkResult result = latency_sleep(*device.GetLogical(), swapchain, &info);
        result != VK_SUCCESS) {
        return;
    }
    const VkSemaphore sem = *sleep_semaphore;
    const VkSemaphoreWaitInfo wait_info{
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
        .pNext = nullptr,
        .flags = 0,
        .semaphoreCount = 1,
        .pSemaphores = &sem,
        .pValues = &target,
    };
    void(device.GetDispatchLoader().vkWaitSemaphores(*device.GetLogical(), &wait_info,
                                                     SLEEP_TIMEOUT_NS));
#endif
}

void LowLatency::SetMarker([[maybe_unused]] VkSwapchainKHR swapchain,
                           [[maybe_unused]] u64 present_id, [[maybe_unused]] u32 marker) {
#ifdef VK_NV_LOW_LATENCY_2_EXTENSION_NAME
    if (!supported || !swapchain || present_id == 0) {
        return;
    }
    const VkSetLatencyMarkerInfoNV info{
        .sType = VK_STRUCTURE_TYPE_SET_LATENCY_MARKER_INFO_NV,
        .pNext = nullptr,
        .presentID = present_id,
        .marker = static_cast<VkLatencyMarkerNV>(marker),
    };
    set_marker(*device.GetLogical(), swapchain, &info);
#endif
}

void LowLatency::NotifyOutOfBandPresent([[maybe_unused]] VkQueue queue) {
#ifdef VK_NV_LOW_LATENCY_2_EXTENSION_NAME
    if (!supported || !notify_out_of_band || !queue) {
        return;
    }
    const VkOutOfBandQueueTypeInfoNV info{
        .sType = VK_STRUCTURE_TYPE_OUT_OF_BAND_QUEUE_TYPE_INFO_NV,
        .pNext = nullptr,
        .queueType = VK_OUT_OF_BAND_QUEUE_TYPE_PRESENT_NV,
    };
    notify_out_of_band(queue, &info);
#endif
}

} // namespace Vulkan
