// SPDX-FileCopyrightText: Copyright 2026 Lichii Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <stdexcept>

#include "common/logging.h"
#include "video_core/renderer_vulkan/present/dlssg_frame_gen.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/vulkan_common/ngx_frame_gen.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_memory_allocator.h"

namespace Vulkan {

namespace {

VkImageMemoryBarrier Transition(VkImage image, VkAccessFlags src_access, VkAccessFlags dst_access,
                                VkImageLayout old_layout, VkImageLayout new_layout) {
    return {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .pNext = nullptr,
        .srcAccessMask = src_access,
        .dstAccessMask = dst_access,
        .oldLayout = old_layout,
        .newLayout = new_layout,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = image,
        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
    };
}

void CopyImage(vk::CommandBuffer cmd, VkImage src, VkImage dst, VkExtent2D extent) {
    constexpr VkImageSubresourceLayers layers{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    const VkImageCopy region{
        .srcSubresource = layers,
        .srcOffset = {},
        .dstSubresource = layers,
        .dstOffset = {},
        .extent = {extent.width, extent.height, 1},
    };
    cmd.CopyImage(src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst,
                  VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, region);
}

vk::Image CreateColorImage(MemoryAllocator& allocator, VkExtent2D extent, VkFormat format,
                           VkImageUsageFlags usage) {
    return allocator.CreateImage(VkImageCreateInfo{
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = format,
        .extent = {extent.width, extent.height, 1},
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = 0,
        .pQueueFamilyIndices = nullptr,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    });
}

vk::ImageView CreateColorView(const Device& device, VkImage image, VkFormat format) {
    return device.GetLogical().CreateImageView(VkImageViewCreateInfo{
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .image = image,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = format,
        .components{},
        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
    });
}

} // Anonymous namespace

DlssgFrameGen::DlssgFrameGen(const Device& device_, MemoryAllocator& allocator, VkExtent2D extent_,
                             VkFormat format_, bool hdr_, u32 max_outputs)
    : device{device_}, extent{extent_}, format{format_}, hdr{hdr_} {
    if (extent.width == 0 || extent.height == 0 || max_outputs == 0) {
        throw std::runtime_error{"Invalid DLSS-G extent or output count"};
    }
    const VkFormatProperties props = device.GetPhysical().GetFormatProperties(format);
    if ((props.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) == 0) {
        throw std::runtime_error{"Swapchain format does not support storage image writes for DLSS-G"};
    }
    backbuffer = CreateColorImage(allocator, extent, format,
                                  VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                      VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
    backbuffer_view = CreateColorView(device, *backbuffer, format);

    outputs.reserve(max_outputs);
    output_views.reserve(max_outputs);
    for (u32 i = 0; i < max_outputs; ++i) {
        outputs.emplace_back(CreateColorImage(
            allocator, extent, format,
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT));
        output_views.emplace_back(CreateColorView(device, *outputs.back(), format));
    }
}

DlssgFrameGen::~DlssgFrameGen() {
    Streamline::ReleaseNgxFrameGenFeature(feature);
    feature = nullptr;
}

size_t DlssgFrameGen::Process(Scheduler& scheduler, VkImage source, VkRect2D guest_rect,
                              size_t wanted, bool generate) {
    const auto inputs = Streamline::TakeNgxFrameGenInputs();
    if (failed.load(std::memory_order_relaxed)) {
        return 0;
    }
    if (!inputs) {
        // Menus, loading screens and cutscenes run without DLSS: pause and reset on resume.
        needs_reset = true;
        return 0;
    }
    const size_t count = std::min(wanted, outputs.size());
    if (!generate || count == 0) {
        needs_reset = true;
        return 0;
    }
    const bool recreate = !has_feature ||
                          expected_render_extent.width != inputs->render_extent.width ||
                          expected_render_extent.height != inputs->render_extent.height;
    if (recreate && has_feature) {
        scheduler.Finish();
        Streamline::ReleaseNgxFrameGenFeature(feature);
        feature = nullptr;
        has_feature = false;
    }
    const bool reset_this_frame = needs_reset || recreate || inputs->camera.reset;
    expected_render_extent = inputs->render_extent;
    has_feature = true;
    const u64 current_frame_id = ++frame_id;
    const VkRect2D rect = guest_rect.extent.width != 0 && guest_rect.extent.height != 0
                              ? guest_rect
                              : VkRect2D{.offset = {0, 0}, .extent = extent};

    std::vector<VkImage> out_images;
    std::vector<VkImageView> out_views;
    out_images.reserve(count);
    out_views.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        out_images.push_back(*outputs[i]);
        out_views.push_back(*output_views[i]);
    }

    scheduler.RequestOutsideRenderPassOperationContext();
    scheduler.Record([this, source, rect, count, reset_this_frame, current_frame_id,
                      inputs = *inputs, out_images = std::move(out_images),
                      out_views = std::move(out_views)](vk::CommandBuffer cmd) {
        produced = false;
        const std::array copy_before{
            Transition(source, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                       VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL),
            Transition(*backbuffer, VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                       VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL),
        };
        cmd.PipelineBarrier(VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            VK_PIPELINE_STAGE_TRANSFER_BIT, 0, {}, {}, copy_before);
        CopyImage(cmd, source, *backbuffer, extent);

        std::vector<VkImageMemoryBarrier> eval_before;
        eval_before.reserve(2 + count);
        eval_before.push_back(Transition(source, VK_ACCESS_TRANSFER_READ_BIT,
                                         VK_ACCESS_TRANSFER_READ_BIT,
                                         VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                         VK_IMAGE_LAYOUT_GENERAL));
        eval_before.push_back(Transition(*backbuffer, VK_ACCESS_TRANSFER_WRITE_BIT,
                                         VK_ACCESS_SHADER_READ_BIT,
                                         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL));
        for (VkImage out_image : out_images) {
            eval_before.push_back(Transition(out_image, VK_ACCESS_TRANSFER_READ_BIT,
                                             VK_ACCESS_SHADER_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                                             VK_IMAGE_LAYOUT_GENERAL));
        }
        cmd.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                            0, {}, {}, eval_before);

        if (inputs.snapshot_ready && !*inputs.snapshot_ready) {
            failed_generations.fetch_add(count, std::memory_order_relaxed);
            return;
        }

        if (!feature) {
            feature = Streamline::CreateNgxFrameGenFeature(*cmd, extent, format,
                                                           inputs.render_extent);
            if (!feature) {
                failed.store(true, std::memory_order_relaxed);
                failed_generations.fetch_add(count, std::memory_order_relaxed);
                return;
            }
        }

        const Ngx::ImageResource backbuffer_res{
            .view = *backbuffer_view,
            .image = *backbuffer,
            .range = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
            .format = format,
            .width = extent.width,
            .height = extent.height,
            .type = 0,
            .writable = false,
        };
        // Evaluate all 1..count outputs in order so NGX always completes the multi-frame set.
        for (size_t i = 0; i < count; ++i) {
            const Ngx::ImageResource out_res{
                .view = out_views[i],
                .image = out_images[i],
                .range = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
                .format = format,
                .width = extent.width,
                .height = extent.height,
                .type = 0,
                .writable = true,
            };
            const Streamline::NgxFrameGenEval eval{
                .backbuffer = backbuffer_res,
                .output = out_res,
                .depth = inputs.depth,
                .motion = inputs.motion,
                .backbuffer_rect = rect,
                .output_rect = rect,
                .render_extent = inputs.render_extent,
                .camera = inputs.camera,
                .frame_id = current_frame_id,
                .multi_frame_index = static_cast<u32>(i + 1),
                .multi_frame_count = static_cast<u32>(count),
                .hdr = hdr,
                .reset = reset_this_frame,
            };
            if (!Streamline::EvaluateNgxFrameGen(*cmd, feature, eval)) {
                failed.store(true, std::memory_order_relaxed);
                failed_generations.fetch_add(count, std::memory_order_relaxed);
                return;
            }
            if (i + 1 < count) {
                const VkMemoryBarrier between{
                    .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                    .pNext = nullptr,
                    .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
                    .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                };
                cmd.PipelineBarrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, between);
            }
        }
        produced = true;
    });
    scheduler.InvalidateState();
    needs_reset = false;
    return count;
}

void DlssgFrameGen::Generate(Scheduler& scheduler, VkImage destination, size_t generation) {
    const VkImage output = *outputs.at(generation);
    scheduler.RequestOutsideRenderPassOperationContext();
    scheduler.Record([this, output, destination, size = extent](vk::CommandBuffer cmd) {
        // Fall back to the real frame snapshot if NGX creation or evaluation failed for this frame.
        const VkImage src_image = produced ? output : *backbuffer;
        const VkImageLayout src_layout =
            produced ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        const std::array before{
            Transition(src_image, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT,
                       VK_ACCESS_TRANSFER_READ_BIT, src_layout,
                       VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL),
            Transition(destination, 0, VK_ACCESS_TRANSFER_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL),
        };
        cmd.PipelineBarrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                            {}, {}, before);
        CopyImage(cmd, src_image, destination, size);
        const std::array after{
            Transition(src_image, VK_ACCESS_TRANSFER_READ_BIT,
                       produced ? VK_ACCESS_SHADER_WRITE_BIT : VK_ACCESS_SHADER_READ_BIT,
                       VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, src_layout),
            Transition(destination, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL),
        };
        cmd.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                            0, {}, {}, after);
    });
}

} // namespace Vulkan
