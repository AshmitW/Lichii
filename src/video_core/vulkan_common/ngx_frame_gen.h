// SPDX-FileCopyrightText: Copyright 2026 Lichii Project
// SPDX-License-Identifier: GPL-3.0-or-later

// Linux NVIDIA NGX DLSS Frame Generation (libnvidia-ngx-dlssg.so) interface used by
// StreamlineDlssUpscaler (to hand off Ocarina's depth, motion vectors and camera) and
// DlssgFrameGen (to create, evaluate and release the NGX feature).

#pragma once

#include <array>
#include <memory>
#include <optional>

#include "common/common_types.h"
#include "video_core/vulkan_common/ngx.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan::Streamline {

/// Camera, jitter and motion metadata captured during Ocarina's DLSS evaluation.
/// Matrices are 4x4 row-major taking a row vector (matching Streamline's sl::Constants).
struct NgxFrameGenCamera {
    std::array<f32, 16> view_to_clip{};
    std::array<f32, 16> clip_to_view{};
    std::array<f32, 16> clip_to_lens_clip{};
    std::array<f32, 16> clip_to_prev_clip{};
    std::array<f32, 16> prev_clip_to_clip{};
    std::array<f32, 2> jitter{};
    std::array<f32, 2> mvec_scale{1.0f, 1.0f}; ///< Normalization scale into [-1, 1] (matches sl::Constants::mvecScale)
    std::array<f32, 2> pinhole_offset{};
    std::array<f32, 3> pos{};
    std::array<f32, 3> up{0.0f, 1.0f, 0.0f};
    std::array<f32, 3> right{1.0f, 0.0f, 0.0f};
    std::array<f32, 3> fwd{0.0f, 0.0f, 1.0f};
    f32 near_plane{0.1f};
    f32 far_plane{1000.0f};
    f32 fov{1.0f};
    f32 aspect_ratio{16.0f / 9.0f};
    bool depth_inverted{};
    bool camera_motion_included{true};
    bool reset{};
};

/// Snapshot of one rendered frame's DLSS-G inputs, valid until the next frame's upscale overwrites
/// the snapshot images (ordered on the same Vulkan scheduler queue).
struct NgxFrameGenInputs {
    Ngx::ImageResource depth{};
    Ngx::ImageResource motion{};
    VkExtent2D render_extent{};
    NgxFrameGenCamera camera{};
    /// Set to true on the Vulkan worker thread only after the depth/motion snapshot copy is
    /// recorded; null when inputs were populated outside the upscaler (e.g. unit tests).
    std::shared_ptr<bool> snapshot_ready;
};

/// Parameters for one NGX DLSS-G evaluation (producing generated frame `multi_frame_index` of
/// `multi_frame_count`, 1-based).
struct NgxFrameGenEval {
    Ngx::ImageResource backbuffer{};
    Ngx::ImageResource output{};
    Ngx::ImageResource depth{};
    Ngx::ImageResource motion{};
    VkRect2D backbuffer_rect{};
    VkRect2D output_rect{};
    VkExtent2D render_extent{};
    NgxFrameGenCamera camera{};
    u64 frame_id{};
    u32 multi_frame_index{1};
    u32 multi_frame_count{1};
    bool hdr{};
    bool reset{};
};

/// Stores the current frame's DLSS-G snapshot from StreamlineDlssUpscaler::Upscale.
void StoreNgxFrameGenInputs(const NgxFrameGenInputs& inputs);

/// Consumes and clears the latest frame's DLSS-G snapshot inside FrameGen::Process.
[[nodiscard]] std::optional<NgxFrameGenInputs> TakeNgxFrameGenInputs();

/// Clears any pending snapshot (on reset or teardown).
void ResetNgxFrameGenInputs();

/// Creates an NGX FrameGeneration feature on the active device and command buffer.
[[nodiscard]] Ngx::Feature* CreateNgxFrameGenFeature(VkCommandBuffer cmdbuf, VkExtent2D backbuffer,
                                                     VkFormat format, VkExtent2D render_extent);

/// Evaluates one generated frame into `eval.output`.
[[nodiscard]] bool EvaluateNgxFrameGen(VkCommandBuffer cmdbuf, Ngx::Feature* feature,
                                       const NgxFrameGenEval& eval);

/// Releases an NGX FrameGeneration feature (GPU must be idle with respect to it).
void ReleaseNgxFrameGenFeature(Ngx::Feature* feature);

} // namespace Vulkan::Streamline
