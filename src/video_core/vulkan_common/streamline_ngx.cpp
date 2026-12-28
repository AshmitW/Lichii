// SPDX-FileCopyrightText: Copyright 2026 Lichii Project
// SPDX-License-Identifier: GPL-3.0-or-later

// NVIDIA DLSS on Linux, where NVIDIA has no Streamline. This takes its place under the renderer:
// streamline.h, and the Streamline calls StreamlineDlssUpscaler makes, on the NGX library of
// NVIDIA's driver. NGX is given what Streamline's DLSS plugin gives it on Windows
// (source/plugins/sl.dlss/dlssEntry.cpp in NVIDIA-RTX/Streamline, MIT).

#include <algorithm>
#include <array>
#include <cfloat>
#include <chrono>
#include <cstdlib>
#include <map>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <fmt/format.h>
#include <vulkan/utility/vk_format_utils.h>

#include "common/fs/fs_util.h"
#include "common/fs/path_util.h"
#include "common/logging.h"
#include "common/settings.h"
#include "video_core/frame_gen_choice.h"
#include "video_core/vulkan_common/ngx.h"
#include "video_core/vulkan_common/ngx_frame_gen.h"
#include "video_core/vulkan_common/streamline.h"
#include "video_core/vulkan_common/streamline_api.h"
#include "video_core/vulkan_common/streamline_frame_gen.h"

namespace Vulkan::Streamline {
namespace {

// The same as on Windows (streamline.cpp): the driver may key behaviour off it.
constexpr const char* PROJECT_ID = "8d3e2f9a-6b41-4c7e-9a52-1f0c3b7d5e64";
// NVIDIA's names for the DLSS files, up to their versions. NGX looks for them.
constexpr std::string_view MODEL_PREFIX = "libnvidia-ngx-dlss.so.";
constexpr std::string_view FG_MODEL_PREFIX = "libnvidia-ngx-dlssg.so.";

constexpr std::array PRESET_HINTS{
    "DLSS.Hint.Render.Preset.DLAA",
    "DLSS.Hint.Render.Preset.Quality",
    "DLSS.Hint.Render.Preset.Balanced",
    "DLSS.Hint.Render.Preset.Performance",
    "DLSS.Hint.Render.Preset.UltraPerformance",
};

/// What a feature is made for: a change of any of it takes a new feature.
struct FeatureSettings {
    u32 output_width{};
    u32 output_height{};
    s32 quality{};
    s32 flags{};
    std::array<u32, PRESET_HINTS.size()> presets{};

    bool operator==(const FeatureSettings&) const = default;
};

struct Viewport {
    sl::DLSSOptions options{};
    sl::Constants constants{};
    Ngx::Feature* feature{};
    FeatureSettings feature_settings{};
};

struct State {
    std::optional<Ngx::Api> ngx;
    std::vector<std::string> instance_extensions;
    std::vector<std::string> device_extensions;
    bool started{};
    VkDevice device{}; ///< Set while NGX runs on it
    // NGX reads these until it is shut down.
    std::wstring folder;
    std::array<const wchar_t*, 1> folders{};
    Ngx::FeatureInfo feature_info{};
    Ngx::Parameters* capabilities{}; ///< Also for the queries, which leave their answers in it
    Ngx::Parameters* parameters{};   ///< Of the super-resolution features
    Ngx::Parameters* fg_parameters{}; ///< Of the frame-generation feature
    bool frame_gen_available{};
    u32 frame_gen_max_generated{};
    std::string frame_gen_reason;
    std::mutex fg_inputs_mutex;
    std::optional<NgxFrameGenInputs> fg_inputs;
    std::map<u32, Viewport> viewports;
};

State& GetState() {
    static State state;
    return state;
}

int LogLevel() {
    const char* const value = std::getenv("EDEN_NX2_DLSS_LOG");
    return value ? std::atoi(value) : 0;
}

void LogFromNgx(const char* message, s32, s32) {
    std::string_view text{message ? message : ""};
    while (!text.empty() && (text.back() == '\n' || text.back() == '\r')) {
        text.remove_suffix(1);
    }
    LOG_INFO(Render_Vulkan, "NGX: {}", text);
}

/// How NGX gets a folder. It looks behind links and only opens ASCII paths, so there is nothing for
/// a folder with other letters.
std::optional<std::wstring> NgxPath(const std::filesystem::path& folder) {
    std::error_code ec;
    std::filesystem::path real = std::filesystem::weakly_canonical(folder, ec);
    if (ec) {
        real = folder;
    }
    const std::string& path = real.native();
    if (std::ranges::any_of(path, [](char letter) { return static_cast<u8>(letter) > 0x7F; })) {
        return std::nullopt;
    }
    return std::wstring{path.begin(), path.end()};
}

/// Why NGX has no DLSS for the device it runs on, for the log.
std::string UnavailableReason(const Ngx::Parameters& capabilities) {
    int needs_driver{};
    capabilities.Get("SuperSampling.NeedsUpdatedDriver", &needs_driver);
    if (needs_driver != 0) {
        int major{};
        int minor{};
        capabilities.Get("SuperSampling.MinDriverVersionMajor", &major);
        capabilities.Get("SuperSampling.MinDriverVersionMinor", &minor);
        return fmt::format("it needs NVIDIA driver {}.{:02} or newer", major, minor);
    }
    if (const DlssFiles files = FindDlssFiles(); files.model.empty()) {
        return fmt::format("there is no {}* in {} (the Graphics settings can download it)",
                           MODEL_PREFIX, Common::FS::PathToUTF8String(files.folder));
    }
    int result{};
    capabilities.Get("SuperSampling.FeatureInitResult", &result);
    return fmt::format("this GPU, driver or DLSS file doesn't support it (NGX result {:#x})",
                       static_cast<u32>(result));
}

/// Why NGX has no DLSS Frame Generation on the device it runs on, for the log.
std::string FrameGenReason(const Ngx::Parameters& capabilities, const DlssFiles& files) {
    int needs_driver{};
    capabilities.Get("FrameGeneration.NeedsUpdatedDriver", &needs_driver);
    if (needs_driver != 0) {
        int major{};
        int minor{};
        capabilities.Get("FrameGeneration.MinDriverVersionMajor", &major);
        capabilities.Get("FrameGeneration.MinDriverVersionMinor", &minor);
        return fmt::format("it needs NVIDIA driver {}.{:02} or newer", major, minor);
    }
    if (files.frame_gen_model.empty()) {
        return fmt::format("there is no {}* in {} (the Graphics settings can download it)",
                           FG_MODEL_PREFIX, Common::FS::PathToUTF8String(files.folder));
    }
    int result{};
    capabilities.Get("FrameGeneration.FeatureInitResult", &result);
    return fmt::format("this GPU, driver or DLSS-G file doesn't support it (NGX result {:#x})",
                       static_cast<u32>(result));
}

FeatureSettings SettingsFor(const sl::DLSSOptions& options, const sl::Constants& constants) {
    // Lichii has no exposure texture to give, and Streamline turns auto exposure on then.
    s32 flags = Ngx::MOTION_AT_RENDER_SIZE | Ngx::AUTO_EXPOSURE;
    if (options.colorBuffersHDR == sl::eTrue) {
        flags |= Ngx::HDR_COLOR;
    }
    if (constants.depthInverted == sl::eTrue) {
        flags |= Ngx::DEPTH_INVERTED;
    }
    if (constants.motionVectorsJittered == sl::eTrue) {
        flags |= Ngx::MOTION_JITTERED;
    }
    return {
        .output_width = options.outputWidth,
        .output_height = options.outputHeight,
        // Streamline's modes are NGX's with "off" in front.
        .quality = static_cast<s32>(options.mode) - 1,
        .flags = flags,
        .presets{
            static_cast<u32>(options.dlaaPreset),
            static_cast<u32>(options.qualityPreset),
            static_cast<u32>(options.balancedPreset),
            static_cast<u32>(options.performancePreset),
            static_cast<u32>(options.ultraPerformancePreset),
        },
    };
}

Ngx::ImageResource Image(const sl::ResourceTag& tag, bool writable) {
    const sl::Resource& resource = *tag.resource;
    const VkFormat format = static_cast<VkFormat>(resource.nativeFormat);
    const VkImageAspectFlags aspect =
        vkuFormatHasDepth(format) ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
    return {
        .view = static_cast<VkImageView>(resource.view),
        .image = static_cast<VkImage>(resource.native),
        .range = {aspect, 0, resource.mipLevels, 0, resource.arrayLayers},
        .format = format,
        .width = resource.width,
        .height = resource.height,
        .writable = writable,
    };
}

void ReleaseFeature(Viewport& viewport) {
    if (viewport.feature) {
        GetState().ngx->release_feature(viewport.feature);
        viewport.feature = nullptr;
    }
}

sl::Result GetOptimalSettings(const sl::DLSSOptions& options, sl::DLSSOptimalSettings& settings) {
    Ngx::Parameters& query = *GetState().capabilities;
    void* callback{};
    query.Get("DLSSOptimalSettingsCallback", &callback);
    if (!callback) {
        return sl::Result::eErrorNGXFailed;
    }
    query.Set("Width", options.outputWidth);
    query.Set("Height", options.outputHeight);
    query.Set("PerfQualityValue", static_cast<int>(options.mode) - 1);
    query.Set("RTXValue", 0);
    if (!Ngx::Succeeded(reinterpret_cast<Ngx::Result (*)(Ngx::Parameters*)>(callback)(&query))) {
        return sl::Result::eErrorNGXFailed;
    }
    query.Get("OutWidth", &settings.optimalRenderWidth);
    query.Get("OutHeight", &settings.optimalRenderHeight);
    query.Get("DLSS.Get.Dynamic.Min.Render.Width", &settings.renderWidthMin);
    query.Get("DLSS.Get.Dynamic.Min.Render.Height", &settings.renderHeightMin);
    query.Get("DLSS.Get.Dynamic.Max.Render.Width", &settings.renderWidthMax);
    query.Get("DLSS.Get.Dynamic.Max.Render.Height", &settings.renderHeightMax);
    // No size: the DLSS file doesn't have the mode.
    return settings.optimalRenderWidth != 0 && settings.optimalRenderHeight != 0
               ? sl::Result::eOk
               : sl::Result::eErrorInvalidParameter;
}

sl::Result SetOptions(const sl::ViewportHandle& viewport, const sl::DLSSOptions& options) {
    GetState().viewports[viewport].options = options;
    return sl::Result::eOk;
}

sl::Result GetFeatureState(const sl::ViewportHandle&, sl::DLSSState& dlss) {
    Ngx::Parameters& query = *GetState().capabilities;
    void* callback{};
    query.Get("DLSSGetStatsCallback", &callback);
    if (!callback ||
        !Ngx::Succeeded(reinterpret_cast<Ngx::Result (*)(Ngx::Parameters*)>(callback)(&query))) {
        return sl::Result::eErrorNGXFailed;
    }
    unsigned long long bytes{};
    query.Get("SizeInBytes", &bytes);
    dlss.estimatedVRAMUsageInBytes = bytes;
    return sl::Result::eOk;
}

sl::Result GetFeatureFunction(sl::Feature, const char* name, void*& function) {
    const std::string_view wanted{name};
    if (wanted == "slDLSSSetOptions") {
        function = reinterpret_cast<void*>(&SetOptions);
    } else if (wanted == "slDLSSGetOptimalSettings") {
        function = reinterpret_cast<void*>(&GetOptimalSettings);
    } else if (wanted == "slDLSSGetState") {
        function = reinterpret_cast<void*>(&GetFeatureState);
    } else {
        return sl::Result::eErrorFeatureNotSupported;
    }
    return sl::Result::eOk;
}

sl::Result GetNewFrameToken(sl::FrameToken*& token, const uint32_t* index) {
    struct Token final : sl::FrameToken {
        operator uint32_t() const override {
            return index;
        }
        u32 index{};
    };
    static Token current;
    current.index = index ? *index : current.index + 1;
    token = &current;
    return sl::Result::eOk;
}

sl::Result SetConstants(const sl::Constants& constants, const sl::FrameToken&,
                        const sl::ViewportHandle& viewport) {
    GetState().viewports[viewport].constants = constants;
    return sl::Result::eOk;
}

/// Makes the viewport's feature, or keeps the one it has while that still fits.
sl::Result PrepareFeature(Viewport& viewport, VkCommandBuffer cmdbuf) {
    const FeatureSettings settings = SettingsFor(viewport.options, viewport.constants);
    if (viewport.feature && viewport.feature_settings == settings) {
        return sl::Result::eOk;
    }
    sl::DLSSOptimalSettings optimal{};
    if (const sl::Result result = GetOptimalSettings(viewport.options, optimal);
        result != sl::Result::eOk) {
        return result;
    }
    // The upscaler has waited for the GPU: it does before it changes any of the settings.
    ReleaseFeature(viewport);
    State& state = GetState();
    Ngx::Parameters& parameters = *state.parameters;
    parameters.Reset();
    parameters.Set("CreationNodeMask", 1);
    parameters.Set("VisibilityNodeMask", 1);
    parameters.Set("Width", optimal.optimalRenderWidth);
    parameters.Set("Height", optimal.optimalRenderHeight);
    parameters.Set("OutWidth", settings.output_width);
    parameters.Set("OutHeight", settings.output_height);
    parameters.Set("PerfQualityValue", settings.quality);
    parameters.Set("DLSS.Feature.Create.Flags", settings.flags);
    parameters.Set("FreeMemOnReleaseFeature", 1);
    for (size_t i = 0; i < PRESET_HINTS.size(); ++i) {
        parameters.Set(PRESET_HINTS[i], settings.presets[i]);
    }
    const auto start = std::chrono::steady_clock::now();
    if (const Ngx::Result result = state.ngx->create_feature(
            state.device, cmdbuf, Ngx::SUPER_SAMPLING, &parameters, &viewport.feature);
        !Ngx::Succeeded(result)) {
        LOG_ERROR(Render_Vulkan, "NVIDIA DLSS: NGX can't make the feature for {}x{} ({:#x})",
                  settings.output_width, settings.output_height, result);
        viewport.feature = nullptr;
        return sl::Result::eErrorNGXFailed;
    }
    viewport.feature_settings = settings;
    LOG_INFO(Render_Vulkan, "NVIDIA DLSS: NGX made the feature in {} ms",
             std::chrono::duration_cast<std::chrono::milliseconds>(
                 std::chrono::steady_clock::now() - start)
                 .count());
    return sl::Result::eOk;
}

sl::Result EvaluateFeature(sl::Feature, const sl::FrameToken&, const sl::BaseStructure** inputs,
                           uint32_t num_inputs, sl::CommandBuffer* command_buffer) {
    const sl::ViewportHandle* id{};
    const sl::ResourceTag* color{};
    const sl::ResourceTag* depth{};
    const sl::ResourceTag* motion{};
    const sl::ResourceTag* output{};
    for (const sl::BaseStructure* const input : std::span{inputs, num_inputs}) {
        if (input->structType == sl::ViewportHandle::s_structType) {
            id = static_cast<const sl::ViewportHandle*>(input);
        } else if (input->structType == sl::ResourceTag::s_structType) {
            const auto* const tag = static_cast<const sl::ResourceTag*>(input);
            switch (tag->type) {
            case sl::kBufferTypeScalingInputColor:
                color = tag;
                break;
            case sl::kBufferTypeDepth:
                depth = tag;
                break;
            case sl::kBufferTypeMotionVectors:
                motion = tag;
                break;
            case sl::kBufferTypeScalingOutputColor:
                output = tag;
                break;
            }
        }
    }
    if (!id || !color || !depth || !motion || !output) {
        return sl::Result::eErrorMissingInputParameter;
    }
    State& state = GetState();
    Viewport& viewport = state.viewports[*id];
    const auto cmdbuf = reinterpret_cast<VkCommandBuffer>(command_buffer);
    if (const sl::Result result = PrepareFeature(viewport, cmdbuf); result != sl::Result::eOk) {
        return result;
    }

    Ngx::ImageResource color_image = Image(*color, false);
    Ngx::ImageResource depth_image = Image(*depth, false);
    Ngx::ImageResource motion_image = Image(*motion, false);
    Ngx::ImageResource output_image = Image(*output, true);
    const sl::Extent& render = color->extent;
    const sl::Constants& constants = viewport.constants;
    Ngx::Parameters& parameters = *state.parameters;
    parameters.Set("Color", static_cast<void*>(&color_image));
    parameters.Set("Depth", static_cast<void*>(&depth_image));
    parameters.Set("MotionVectors", static_cast<void*>(&motion_image));
    parameters.Set("Output", static_cast<void*>(&output_image));
    parameters.Set("Reset", constants.reset == sl::eTrue ? 1 : 0);
    parameters.Set("Jitter.Offset.X", constants.jitterOffset.x);
    parameters.Set("Jitter.Offset.Y", constants.jitterOffset.y);
    // Streamline's motion is in screens, NGX's in render pixels.
    parameters.Set("MV.Scale.X", constants.mvecScale.x * static_cast<f32>(render.width));
    parameters.Set("MV.Scale.Y", constants.mvecScale.y * static_cast<f32>(render.height));
    parameters.Set("DLSS.Pre.Exposure", viewport.options.preExposure);
    parameters.Set("DLSS.Exposure.Scale", viewport.options.exposureScale);
    parameters.Set("Sharpness", 0.0f);
    parameters.Set("DLSS.Input.Color.Subrect.Base.X", render.left);
    parameters.Set("DLSS.Input.Color.Subrect.Base.Y", render.top);
    parameters.Set("DLSS.Input.Depth.Subrect.Base.X", depth->extent.left);
    parameters.Set("DLSS.Input.Depth.Subrect.Base.Y", depth->extent.top);
    parameters.Set("DLSS.Input.MV.Subrect.Base.X", motion->extent.left);
    parameters.Set("DLSS.Input.MV.Subrect.Base.Y", motion->extent.top);
    parameters.Set("DLSS.Output.Subrect.Base.X", output->extent.left);
    parameters.Set("DLSS.Output.Subrect.Base.Y", output->extent.top);
    parameters.Set("DLSS.Render.Subrect.Dimensions.Width", render.width);
    parameters.Set("DLSS.Render.Subrect.Dimensions.Height", render.height);
    if (const Ngx::Result result =
            state.ngx->evaluate_feature(cmdbuf, viewport.feature, &parameters, nullptr);
        !Ngx::Succeeded(result)) {
        LOG_ERROR(Render_Vulkan, "NVIDIA DLSS: NGX can't evaluate the frame ({:#x})", result);
        return sl::Result::eErrorNGXFailed;
    }
    return sl::Result::eOk;
}

sl::Result FreeResources(sl::Feature, const sl::ViewportHandle& viewport) {
    State& state = GetState();
    if (const auto it = state.viewports.find(viewport); it != state.viewports.end()) {
        ReleaseFeature(it->second);
        state.viewports.erase(it);
    }
    return sl::Result::eOk;
}

} // Anonymous namespace

std::filesystem::path UserFolder() {
    return Common::FS::GetEdenPath(Common::FS::EdenPath::StreamlineDir);
}

DlssFiles FindDlssFiles() {
    DlssFiles files;
    files.folder = UserFolder();
    std::vector<std::filesystem::path> folders{files.folder};
    if (const char* const folder = std::getenv("EDEN_STREAMLINE_DIR"); folder && *folder) {
        folders.insert(folders.begin(), folder);
    }
    std::optional<DlssFiles> fg_only_fallback;
    for (const std::filesystem::path& folder : folders) {
        DlssFiles candidate;
        candidate.folder = folder;
        std::error_code ec;
        // Stepped by hand: a range-for's step throws when the folder can't be read further.
        for (std::filesystem::directory_iterator it{folder, ec}, end; !ec && it != end;
             it.increment(ec)) {
            const auto& entry = *it;
            const std::string name = Common::FS::PathToUTF8String(entry.path().filename());
            std::error_code file_ec;
            if (!entry.is_regular_file(file_ec)) {
                continue;
            }
            const auto match_version = [&](std::string_view prefix, std::filesystem::path& out_path,
                                           std::string& out_version) {
                if (!name.starts_with(prefix)) {
                    return;
                }
                // What a download that was cut short leaves has more than digits and points. NGX
                // tries the names in the order of their text, 310.9 before 310.10.
                const std::string version = name.substr(prefix.size());
                if (version.find_first_not_of("0123456789.") == std::string::npos &&
                    version > out_version) {
                    out_path = entry.path();
                    out_version = version;
                }
            };
            match_version(MODEL_PREFIX, candidate.model, candidate.model_version);
            match_version(FG_MODEL_PREFIX, candidate.frame_gen_model,
                          candidate.frame_gen_model_version);
        }
        if (!candidate.model.empty()) {
            files = std::move(candidate);
            break;
        }
        if (!candidate.frame_gen_model.empty() && !fg_only_fallback && NgxPath(candidate.folder)) {
            fg_only_fallback = std::move(candidate);
        }
    }
    if (files.model.empty() && fg_only_fallback) {
        files = std::move(*fg_only_fallback);
    }
    if (files.frame_gen_model.empty()) {
        files.frame_gen_missing.emplace_back("libnvidia-ngx-dlssg.so");
    }
    files.unusable_folder = !NgxPath(files.folder);
    return files;
}

bool Start(void*) {
    if (!Settings::values.nvidia_dlss.GetValue()) {
        Stop(); // after a renderer that never got its device
        return false;
    }
    State& state = GetState();
    if (state.started) {
        return true;
    }
    if (!state.ngx) {
        state.ngx = Ngx::Load();
    }
    if (!state.ngx) {
        LOG_WARNING(Render_Vulkan, "NVIDIA DLSS is on, but there is no NVIDIA driver with NGX; "
                                   "using FSR 3.1");
        return false;
    }
    u32 num_instance{};
    u32 num_device{};
    const char** instance_names{};
    const char** device_names{};
    if (const Ngx::Result result = state.ngx->required_extensions(&num_instance, &instance_names,
                                                                  &num_device, &device_names);
        !Ngx::Succeeded(result)) {
        LOG_WARNING(Render_Vulkan,
                    "NVIDIA DLSS is off: NGX doesn't name its Vulkan extensions ({:#x}); using FSR "
                    "3.1",
                    result);
        return false;
    }
    state.instance_extensions.assign(instance_names, instance_names + num_instance);
    state.device_extensions.assign(device_names, device_names + num_device);
    state.started = true;
    return true;
}

bool WantsDevice() {
    const State& state = GetState();
    return state.started && !state.device;
}

std::vector<std::string> InstanceExtensions() {
    const State& state = GetState();
    return state.started ? state.instance_extensions : std::vector<std::string>{};
}

std::vector<std::string> DeviceExtensions() {
    const State& state = GetState();
    return state.started ? state.device_extensions : std::vector<std::string>{};
}

bool AttachDevice(VkInstance instance, VkPhysicalDevice physical, VkDevice device, u32, u32,
                  vk::DeviceDispatch& dld) {
    State& state = GetState();
    if (!WantsDevice()) {
        return false;
    }
    const auto fail = [](std::string_view reason) {
        LOG_WARNING(Render_Vulkan, "NVIDIA DLSS is off: {}; using FSR 3.1", reason);
        Stop();
        return false;
    };
    const DlssFiles files = FindDlssFiles();
    std::optional<std::wstring> folder = NgxPath(files.folder);
    if (!folder) {
        return fail(
            fmt::format("NVIDIA's driver can't open {}, whose real path has letters outside ASCII",
                        Common::FS::PathToUTF8String(files.folder)));
    }
    state.folder = std::move(*folder);
    state.folders = {state.folder.c_str()};
    state.feature_info = {
        .paths = state.folders.data(),
        .path_count = static_cast<u32>(state.folders.size()),
        .log = LogLevel() > 0 ? LogFromNgx : nullptr,
        .log_level = std::clamp(LogLevel(), 0, 2),
        .log_only_to_callback = true,
    };
    if (const Ngx::Result result =
            state.ngx->init(PROJECT_ID, Ngx::CUSTOM_ENGINE, "1.0", state.folder.c_str(), instance,
                            physical, device, dld.vkGetInstanceProcAddr, dld.vkGetDeviceProcAddr,
                            Ngx::SDK_VERSION, &state.feature_info);
        !Ngx::Succeeded(result)) {
        return fail(fmt::format("NGX didn't start ({:#x})", result));
    }
    state.device = device;
    if (const Ngx::Result result = state.ngx->get_capability_parameters(&state.capabilities);
        !Ngx::Succeeded(result) || !state.capabilities) {
        return fail(fmt::format("NGX doesn't say what it can do ({:#x})", result));
    }
    int available{};
    state.capabilities->Get("SuperSampling.Available", &available);
    if (available == 0) {
        return fail(UnavailableReason(*state.capabilities));
    }
    if (const Ngx::Result result = state.ngx->allocate_parameters(&state.parameters);
        !Ngx::Succeeded(result) || !state.parameters) {
        return fail(fmt::format("NGX has no parameters for it ({:#x})", result));
    }
    int fg_available{};
    state.capabilities->Get("FrameGeneration.Available", &fg_available);
    if (fg_available != 0 && !files.frame_gen_model.empty()) {
        if (const Ngx::Result result = state.ngx->allocate_parameters(&state.fg_parameters);
            Ngx::Succeeded(result) && state.fg_parameters) {
            unsigned int max_gen{};
            state.capabilities->Get("DLSSG.MultiFrameCountMax", &max_gen);
            state.frame_gen_max_generated = std::max(max_gen, 1u);
            state.frame_gen_available = true;
            state.frame_gen_reason.clear();
            LOG_INFO(Render_Vulkan,
                     "NVIDIA DLSS Frame Generation is available through the driver's NGX "
                     "(DLSS-G file: {}, up to {} generated frames per real frame)",
                     files.frame_gen_model_version, state.frame_gen_max_generated);
        } else {
            state.frame_gen_reason =
                fmt::format("NGX could not allocate DLSS-G parameters ({:#x})", result);
        }
    } else {
        state.frame_gen_reason = FrameGenReason(*state.capabilities, files);
    }
    LOG_INFO(Render_Vulkan, "NVIDIA DLSS is available through the driver's NGX (DLSS file: {})",
             files.model.empty() ? "none" : files.model_version);
    return true;
}

bool IsDlssAvailable() {
    return GetState().parameters != nullptr;
}

void Stop() {
    State& state = GetState();
    if (!state.started) {
        return;
    }
    for (auto& [id, viewport] : state.viewports) {
        ReleaseFeature(viewport);
    }
    state.viewports.clear();
    for (Ngx::Parameters** const parameters :
         {&state.fg_parameters, &state.parameters, &state.capabilities}) {
        if (*parameters) {
            state.ngx->destroy_parameters(*parameters);
            *parameters = nullptr;
        }
    }
    state.frame_gen_available = false;
    state.frame_gen_max_generated = 0;
    state.frame_gen_reason.clear();
    ResetNgxFrameGenInputs();
    if (state.device) {
        s32 in_use{};
        const Ngx::Result result = state.ngx->shutdown(state.device, &in_use);
        LOG_INFO(Render_Vulkan, "NVIDIA DLSS: NGX stopped ({:#x})", result);
        state.device = nullptr;
    }
    state.started = false;
}

const Api& GetApi() {
    static constexpr Api api{
        .get_feature_function = GetFeatureFunction,
        .get_new_frame_token = GetNewFrameToken,
        .set_constants = SetConstants,
        .evaluate_feature = EvaluateFeature,
        .free_resources = FreeResources,
    };
    return api;
}

// Streamline swapchain hooking is Windows-only; Linux runs DLSS-G inside Vulkan::FrameGen.

bool FrameGenPending() {
    return false;
}

void DropFrameGen(std::string_view) {}

QueueCounts ExtraQueues() {
    return {};
}

std::vector<std::string> FrameGenDeviceFeatures() {
    return {};
}

bool FrameGenSession() {
    return false;
}

bool FrameGenActive() {
    return false;
}

std::string FrameGenUnavailableReason() {
    const State& state = GetState();
    if (!state.started) {
        return "NVIDIA NGX did not start";
    }
    return state.frame_gen_reason;
}

bool FrameGenNgxSession() {
    const State& state = GetState();
    return state.frame_gen_available &&
           Settings::GetCurrentProgramID() == VideoCore::OCARINA_PROGRAM_ID;
}

bool FrameGenNgxActive() {
    return FrameGenNgxSession() && Settings::values.frame_gen.GetValue() &&
           Settings::values.frame_gen_type.GetValue() == Settings::FrameGenType::NvidiaDlssG;
}

u32 FrameGenNgxMaxGenerated() {
    const State& state = GetState();
    return state.frame_gen_available ? state.frame_gen_max_generated : 0;
}

void StoreNgxFrameGenInputs(const NgxFrameGenInputs& inputs) {
    State& state = GetState();
    std::scoped_lock lock{state.fg_inputs_mutex};
    state.fg_inputs = inputs;
}

std::optional<NgxFrameGenInputs> TakeNgxFrameGenInputs() {
    State& state = GetState();
    std::scoped_lock lock{state.fg_inputs_mutex};
    std::optional<NgxFrameGenInputs> taken = std::move(state.fg_inputs);
    state.fg_inputs.reset();
    return taken;
}

void ResetNgxFrameGenInputs() {
    State& state = GetState();
    std::scoped_lock lock{state.fg_inputs_mutex};
    state.fg_inputs.reset();
}

Ngx::Feature* CreateNgxFrameGenFeature(VkCommandBuffer cmdbuf, VkExtent2D backbuffer,
                                       VkFormat format, VkExtent2D render_extent) {
    const auto lock = LockStreamline();
    State& state = GetState();
    if (!state.frame_gen_available || !state.ngx || !state.fg_parameters || !state.device) {
        return nullptr;
    }
    Ngx::Parameters& parameters = *state.fg_parameters;
    parameters.Reset();
    parameters.Set("CreationNodeMask", 1u);
    parameters.Set("VisibilityNodeMask", 1u);
    parameters.Set("Width", backbuffer.width);
    parameters.Set("Height", backbuffer.height);
    parameters.Set("DLSSG.Width", backbuffer.width);
    parameters.Set("DLSSG.Height", backbuffer.height);
    parameters.Set("DLSSG.BackbufferFormat", static_cast<u32>(format));
    parameters.Set("DLSSG.InternalWidth", render_extent.width);
    parameters.Set("DLSSG.InternalHeight", render_extent.height);
    parameters.Set("DLSSG.DynamicResolution", 0u);
    Ngx::Feature* handle{};
    const auto start = std::chrono::steady_clock::now();
    if (const Ngx::Result result = state.ngx->create_feature(
            state.device, cmdbuf, Ngx::FRAME_GENERATION, &parameters, &handle);
        !Ngx::Succeeded(result) || !handle) {
        LOG_ERROR(Render_Vulkan,
                  "NVIDIA DLSS-G: NGX could not create frame generation for {}x{} (format {}, "
                  "render {}x{}, NGX result {:#x})",
                  backbuffer.width, backbuffer.height, static_cast<u32>(format),
                  render_extent.width, render_extent.height, result);
        return nullptr;
    }
    LOG_INFO(Render_Vulkan, "NVIDIA DLSS-G: NGX created frame generation feature in {} ms",
             std::chrono::duration_cast<std::chrono::milliseconds>(
                 std::chrono::steady_clock::now() - start)
                 .count());
    return handle;
}

bool EvaluateNgxFrameGen(VkCommandBuffer cmdbuf, Ngx::Feature* feature,
                         const NgxFrameGenEval& eval) {
    const auto lock = LockStreamline();
    State& state = GetState();
    if (!feature || !state.ngx || !state.fg_parameters) {
        return false;
    }
    Ngx::Parameters& parameters = *state.fg_parameters;
    Ngx::ImageResource backbuffer = eval.backbuffer;
    Ngx::ImageResource output = eval.output;
    Ngx::ImageResource depth = eval.depth;
    Ngx::ImageResource motion = eval.motion;
    NgxFrameGenCamera cam = eval.camera;

    parameters.Set("DLSSG.Backbuffer", static_cast<void*>(&backbuffer));
    parameters.Set("DLSSG.OutputInterpolated", static_cast<void*>(&output));
    parameters.Set("DLSSG.Depth", static_cast<void*>(&depth));
    parameters.Set("DLSSG.MVecs", static_cast<void*>(&motion));
    parameters.Set("DLSSG.HUDLess", static_cast<void*>(nullptr));
    parameters.Set("DLSSG.UI", static_cast<void*>(nullptr));
    parameters.Set("DLSSG.UIAlpha", static_cast<void*>(nullptr));
    parameters.Set("DLSSG.BidirectionalDistortionField", static_cast<void*>(nullptr));
    parameters.Set("DLSSG.OutputReal", static_cast<void*>(nullptr));
    parameters.Set("DLSSG.OutputDisableInterpolation", static_cast<void*>(nullptr));

    parameters.Set("DLSSG.MultiFrameCount", eval.multi_frame_count);
    parameters.Set("DLSSG.MultiFrameIndex", eval.multi_frame_index);
    parameters.Set("DLSSG.BackbufferFrameID", static_cast<unsigned long long>(eval.frame_id));

    parameters.Set("DLSSG.CameraViewToClip", static_cast<void*>(cam.view_to_clip.data()));
    parameters.Set("DLSSG.ClipToCameraView", static_cast<void*>(cam.clip_to_view.data()));
    parameters.Set("DLSSG.ClipToLensClip", static_cast<void*>(cam.clip_to_lens_clip.data()));
    parameters.Set("DLSSG.ClipToPrevClip", static_cast<void*>(cam.clip_to_prev_clip.data()));
    parameters.Set("DLSSG.PrevClipToClip", static_cast<void*>(cam.prev_clip_to_clip.data()));

    parameters.Set("DLSSG.JitterOffsetX", cam.jitter[0]);
    parameters.Set("DLSSG.JitterOffsetY", cam.jitter[1]);
    parameters.Set("DLSSG.MvecScaleX", cam.mvec_scale[0]);
    parameters.Set("DLSSG.MvecScaleY", cam.mvec_scale[1]);
    parameters.Set("DLSSG.CameraPinholeOffsetX", cam.pinhole_offset[0]);
    parameters.Set("DLSSG.CameraPinholeOffsetY", cam.pinhole_offset[1]);
    parameters.Set("DLSSG.CameraPosX", cam.pos[0]);
    parameters.Set("DLSSG.CameraPosY", cam.pos[1]);
    parameters.Set("DLSSG.CameraPosZ", cam.pos[2]);
    parameters.Set("DLSSG.CameraUpX", cam.up[0]);
    parameters.Set("DLSSG.CameraUpY", cam.up[1]);
    parameters.Set("DLSSG.CameraUpZ", cam.up[2]);
    parameters.Set("DLSSG.CameraRightX", cam.right[0]);
    parameters.Set("DLSSG.CameraRightY", cam.right[1]);
    parameters.Set("DLSSG.CameraRightZ", cam.right[2]);
    parameters.Set("DLSSG.CameraFwdX", cam.fwd[0]);
    parameters.Set("DLSSG.CameraFwdY", cam.fwd[1]);
    parameters.Set("DLSSG.CameraFwdZ", cam.fwd[2]);
    parameters.Set("DLSSG.CameraNear", cam.near_plane);
    parameters.Set("DLSSG.CameraFar", cam.far_plane);
    parameters.Set("DLSSG.CameraFOV", cam.fov);
    parameters.Set("DLSSG.CameraAspectRatio", cam.aspect_ratio);

    parameters.Set("DLSSG.ColorBuffersHDR", eval.hdr ? 1u : 0u);
    parameters.Set("DLSSG.DepthInverted", cam.depth_inverted ? 1u : 0u);
    parameters.Set("DLSSG.CameraMotionIncluded", cam.camera_motion_included ? 1u : 0u);
    parameters.Set("DLSSG.Reset", eval.reset ? 1u : 0u);
    parameters.Set("DLSSG.AutomodeOverrideReset", 0u);
    parameters.Set("DLSSG.NotRenderingGameFrames", 0u);
    parameters.Set("DLSSG.OrthoProjection", 0u);
    parameters.Set("DLSSG.MvecInvalidValue", FLT_MAX);
    parameters.Set("DLSSG.MvecDilated", 0u);
    parameters.Set("DLSSG.MenuDetectionEnabled", 0u);

    parameters.Set("DLSSG.MVecsSubrectBaseX", 0u);
    parameters.Set("DLSSG.MVecsSubrectBaseY", 0u);
    parameters.Set("DLSSG.MVecsSubrectWidth", eval.render_extent.width);
    parameters.Set("DLSSG.MVecsSubrectHeight", eval.render_extent.height);
    parameters.Set("DLSSG.DepthSubrectBaseX", 0u);
    parameters.Set("DLSSG.DepthSubrectBaseY", 0u);
    parameters.Set("DLSSG.DepthSubrectWidth", eval.render_extent.width);
    parameters.Set("DLSSG.DepthSubrectHeight", eval.render_extent.height);
    parameters.Set("DLSSG.InputBackbufferSubrectBaseX", static_cast<u32>(eval.backbuffer_rect.offset.x));
    parameters.Set("DLSSG.InputBackbufferSubrectBaseY", static_cast<u32>(eval.backbuffer_rect.offset.y));
    parameters.Set("DLSSG.InputBackbufferSubrectWidth", eval.backbuffer_rect.extent.width);
    parameters.Set("DLSSG.InputBackbufferSubrectHeight", eval.backbuffer_rect.extent.height);
    parameters.Set("DLSSG.OutputInterpolatedSubrectBaseX", static_cast<u32>(eval.output_rect.offset.x));
    parameters.Set("DLSSG.OutputInterpolatedSubrectBaseY", static_cast<u32>(eval.output_rect.offset.y));
    parameters.Set("DLSSG.OutputInterpolatedSubrectWidth", eval.output_rect.extent.width);
    parameters.Set("DLSSG.OutputInterpolatedSubrectHeight", eval.output_rect.extent.height);

    const Ngx::Result result =
        state.ngx->evaluate_feature(cmdbuf, feature, &parameters, nullptr);

    // Clear all pointers to stack-local structs so NGX does not retain dangling pointers.
    for (const char* name : {"DLSSG.Backbuffer", "DLSSG.OutputInterpolated", "DLSSG.Depth",
                             "DLSSG.MVecs", "DLSSG.CameraViewToClip", "DLSSG.ClipToCameraView",
                             "DLSSG.ClipToLensClip", "DLSSG.ClipToPrevClip",
                             "DLSSG.PrevClipToClip"}) {
        parameters.Set(name, static_cast<void*>(nullptr));
    }
    if (!Ngx::Succeeded(result)) {
        LOG_ERROR(Render_Vulkan, "NVIDIA DLSS-G: NGX evaluation failed ({:#x})", result);
        return false;
    }
    return true;
}

void ReleaseNgxFrameGenFeature(Ngx::Feature* feature) {
    if (!feature) {
        return;
    }
    const auto lock = LockStreamline();
    State& state = GetState();
    if (state.ngx) {
        state.ngx->release_feature(feature);
    }
}

VkSurfaceKHR CreateFrameGenSurface(VkInstance, void*) {
    return VK_NULL_HANDLE;
}

void DisableFrameGen(std::string_view) {}

} // namespace Vulkan::Streamline
