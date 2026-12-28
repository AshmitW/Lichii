// SPDX-FileCopyrightText: Copyright 2026 Lichii Project
// SPDX-License-Identifier: GPL-3.0-or-later

// The NVIDIA DLSS panel on Linux, where DLSS is one file besides NVIDIA's driver. Windows needs
// NVIDIA Streamline's files too (nvidia_dlss_panel.cpp).

#if defined(EGLANTINE_STREAMLINE) && defined(__linux__)

#include "common/httplib.h"

#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <system_error>

#include <QApplication>
#include <QCryptographicHash>
#include <QDesktopServices>
#include <QSaveFile>
#include <QUrl>
#include <fmt/format.h>

#include "common/common_types.h"
#include "common/fs/path_util.h"
#include "common/logging.h"
#include "common/net/ca_store.h"
#include "common/scope_exit.h"
#include "lichii/configuration/graphics_panel_widgets.h"
#include "lichii/configuration/nvidia_dlss_panel.h"
#include "lichii/configuration/runtime_fetch.h"
#include "video_core/vulkan_common/streamline.h"

namespace {

namespace Streamline = Vulkan::Streamline;

constexpr const char* PROJECT_PAGE = "https://github.com/NVIDIA/DLSS";
constexpr const char* DOWNLOAD_HOST = "https://raw.githubusercontent.com";
// The commit of NVIDIA's 310.9.16 release
constexpr const char* DOWNLOAD_PATH = "/NVIDIA/DLSS/9981c6350dc58c0ce21f024fd65e31e851c31689/";
constexpr const char* LICENSE_ENTRY = "LICENSE.txt";
constexpr const char* LICENSE_FILE = "NVIDIA-DLSS-LICENSE.txt";
// The licence text has about 27 KB.
constexpr u64 LICENSE_LIMIT = 1 << 20;
constexpr const char* MODEL_ENTRY = "lib/Linux_x86_64/rel/libnvidia-ngx-dlss.so.310.9.16";
constexpr const char* MODEL_FILE = "libnvidia-ngx-dlss.so.310.9.16";
constexpr u64 MODEL_SIZE = 59481944;
constexpr const char* MODEL_SHA256 =
    "30982c937afed85c96b8d313323de9a650a2eec6de1bb0f714b21750f4ce98f6";
constexpr const char* FG_MODEL_ENTRY = "lib/Linux_x86_64/rel/libnvidia-ngx-dlssg.so.310.9.16";
constexpr const char* FG_MODEL_FILE = "libnvidia-ngx-dlssg.so.310.9.16";
constexpr u64 FG_MODEL_SIZE = 7391232;
constexpr const char* FG_MODEL_SHA256 =
    "574839cae01c835de4d5845c36ca9cf75361f8160bd52397142c36a24e29e6f7";

QString Tr(const char* text) {
    return QCoreApplication::translate("NvidiaDlssPanel", text);
}

QString PathText(const std::filesystem::path& path) {
    return QString::fromStdString(Common::FS::PathToUTF8String(path));
}

QString UnusableFolder(const std::filesystem::path& folder) {
    return Tr("NVIDIA's driver can't open this folder, because its path has letters outside ASCII, "
              "such as é: %1\nMove Lichii's user folder, or put NVIDIA's file in another folder "
              "and set EDEN_STREAMLINE_DIR to it.")
        .arg(PathText(folder));
}

/// GETs one file of NVIDIA's repository, of `limit` bytes at most. `progress` gets the bytes
/// received so far and returns false to cancel. Empty with `error` set on failure.
std::optional<std::string> Fetch(const char* entry, u64 limit, std::string& error,
                                 const std::function<bool(u64)>& progress) {
    httplib::Client client{DOWNLOAD_HOST};
    client.set_connection_timeout(30);
    client.set_read_timeout(30);
    Common::Net::ConfigureCaStore(client);
    return GraphicsPanel::FetchResponsive(client, fmt::format("{}{}", DOWNLOAD_PATH, entry), error,
                                          progress, limit);
}

/// Whether the request behind `dialog` goes on: until the dialog is dismissed. A cancelled request
/// still has to end, and the dialog shows again for that time, so that the window behind it
/// stays blocked and nothing starts a second download.
bool GoOn(GraphicsPanel::RuntimeProgress& dialog) {
    if (!dialog.WasCanceled()) {
        return true;
    }
    dialog.show();
    return false;
}

bool Save(const std::filesystem::path& path, const std::string& contents, std::string& error) {
    QSaveFile file(PathText(path));
    const auto size = static_cast<qint64>(contents.size());
    if (!file.open(QIODevice::WriteOnly) || file.write(contents.data(), size) != size ||
        !file.commit()) {
        error = fmt::format("could not save {}: {}", Common::FS::PathToUTF8String(path),
                            file.errorString().toStdString());
        return false;
    }
    return true;
}

} // Anonymous namespace

NvidiaDlssPanel::NvidiaDlssPanel(QWidget* parent) : QWidget(parent) {
    using namespace GraphicsPanel;
    RuntimeCard card(this, Tr("NVIDIA DLSS"), Tr("Linux · NVIDIA driver"),
                     QStringLiteral("graphics-card"));
    status = card.status;
    auto* options = new QVBoxLayout;
    options->setObjectName(QStringLiteral("dlssRuntimeOptions"));
    options->setSpacing(8);
    card.body->addLayout(options);
    card.ProjectLink(Tr("DLSS project"), QUrl(QString::fromLatin1(PROJECT_PAGE)))
        ->setToolTip(Tr("NVIDIA's DLSS repository on GitHub. The file is in "
                        "lib/Linux_x86_64/rel."));
    auto* folder_button = new PillButton(Tr("Open Folder"), QStringLiteral("folder-open"),
                                         PillButton::Kind::Control, 34);
    card.actions->addWidget(folder_button);
    card.actions->addStretch();
    download_button = new PillButton(Tr("Download"), QStringLiteral("download-simple"),
                                     PillButton::Kind::Accent, 34);
    download_button->setToolTip(Tr("Download from NVIDIA (59 MB)"));
    card.actions->addWidget(download_button);
    connect(download_button, &QAbstractButton::clicked, this, [this] { Download(); });
    connect(folder_button, &QAbstractButton::clicked, this, [] {
        const std::filesystem::path folder = Streamline::FindDlssFiles().folder;
        std::error_code ec;
        std::filesystem::create_directories(folder, ec);
        QDesktopServices::openUrl(QUrl::fromLocalFile(PathText(folder)));
    });
    Refresh();
}

void NvidiaDlssPanel::showEvent(QShowEvent* event) {
    Refresh();
    QWidget::showEvent(event);
}

void NvidiaDlssPanel::Refresh() {
    using GraphicsPanel::Tone;
    const Streamline::DlssFiles files = Streamline::FindDlssFiles();
    const bool has_dlss = !files.model.empty();
    const bool has_fg = !files.frame_gen_model.empty();
    const bool need_fg = frame_gen_wanted;
    const bool ready = has_dlss && (!need_fg || has_fg) && !files.unusable_folder;
    if (files.unusable_folder) {
        status->SetMessage(Tr("NVIDIA's driver can't open the DLSS folder."), Tone::Warning,
                           UnusableFolder(files.folder));
    } else if (ready) {
        const QString details =
            need_fg
                ? Tr("Found DLSS %1 and DLSS Frame Generation %2. NVIDIA's driver starts them with "
                     "the game, and the log says why if either can't run.")
                      .arg(QString::fromStdString(files.model_version),
                           QString::fromStdString(files.frame_gen_model_version))
                : Tr("Found DLSS %1. NVIDIA's driver starts it with the game, and the log says "
                     "why if it can't. DLSS and the settings below apply only when a game uses "
                     "its own DLSS. While DLSS runs, the status bar shows DLSS, its mode and its "
                     "preset.")
                      .arg(QString::fromStdString(files.model_version));
        status->SetMessage(need_fg ? Tr("Installed · DLSS and Frame Generation files found")
                                   : Tr("Installed · DLSS file found"),
                           Tone::Ready,
                           details + QLatin1Char('\n') + Tr("Folder: %1").arg(PathText(files.folder)));
    } else {
        QString details;
        if (!has_dlss && need_fg && !has_fg) {
            details = Tr("Two files needed: NVIDIA DLSS (%1) and DLSS Frame Generation (%2).")
                          .arg(QString::fromLatin1(MODEL_FILE), QString::fromLatin1(FG_MODEL_FILE));
        } else if (!has_dlss) {
            details = Tr("One file needed: NVIDIA DLSS (%1). Until then, games use AMD FSR 3.1.")
                          .arg(QString::fromLatin1(MODEL_FILE));
        } else {
            details = Tr("Found DLSS %1. One more file needed for DLSS Frame Generation: %2 "
                         "(RTX 40 or newer). Until then, frame generation uses Optical Flow.")
                          .arg(QString::fromStdString(files.model_version),
                               QString::fromLatin1(FG_MODEL_FILE));
        }
        status->SetMessage(has_dlss ? Tr("NVIDIA DLSS Frame Generation file missing.")
                                    : Tr("NVIDIA DLSS file missing."),
                           Tone::Warning,
                           details + QLatin1Char('\n') + Tr("Folder: %1").arg(PathText(files.folder)));
    }
    const u64 missing_mb = ((!has_dlss ? MODEL_SIZE : 0) + (need_fg && !has_fg ? FG_MODEL_SIZE : 0)) /
                           (1024 * 1024);
    download_button->setToolTip(
        Tr("Download from NVIDIA (%1 MB)").arg(std::max<u64>(missing_mb, 1)));
    download_button->setEnabled(!ready);
}

void NvidiaDlssPanel::SetFrameGenWanted(bool wanted) {
    if (frame_gen_wanted == wanted) {
        return;
    }
    frame_gen_wanted = wanted;
    Refresh();
}

void NvidiaDlssPanel::Download() {
    // A click that was waiting behind Cancel arrives while the cancelled request still ends.
    static bool downloading{};
    if (downloading) {
        return;
    }
    downloading = true;
    SCOPE_EXIT {
        downloading = false;
    };
    const Streamline::DlssFiles existing = Streamline::FindDlssFiles();
    if (existing.unusable_folder) {
        GraphicsPanel::ShowResult(this, Tr("NVIDIA DLSS"), UnusableFolder(existing.folder),
                                  GraphicsPanel::Tone::Error);
        return;
    }
    struct WantedFile {
        const char* entry;
        const char* filename;
        u64 size;
        const char* sha256;
    };
    std::vector<WantedFile> wanted;
    if (existing.model.empty()) {
        wanted.push_back({MODEL_ENTRY, MODEL_FILE, MODEL_SIZE, MODEL_SHA256});
    }
    if (frame_gen_wanted && existing.frame_gen_model.empty()) {
        wanted.push_back({FG_MODEL_ENTRY, FG_MODEL_FILE, FG_MODEL_SIZE, FG_MODEL_SHA256});
    }
    if (wanted.empty()) {
        Refresh();
        return;
    }
    QStringList names;
    u64 total_size = 0;
    for (const auto& item : wanted) {
        names.push_back(QString::fromLatin1(item.filename));
        total_size += item.size;
    }
    // Install alongside an existing SR model (e.g. EDEN_STREAMLINE_DIR); otherwise install into
    // the writable user folder so a read-only DLSS-G-only override cannot block ordinary DLSS.
    const std::filesystem::path folder =
        !existing.model.empty() ? existing.folder : Streamline::UserFolder();
    const auto fail = [this](const std::string& error) {
        LOG_ERROR(Frontend, "NVIDIA DLSS download failed: {}", error);
        GraphicsPanel::ShowResult(
            this, Tr("NVIDIA DLSS"),
            Tr("Could not download NVIDIA's files: %1").arg(QString::fromStdString(error)),
            GraphicsPanel::Tone::Error);
        Refresh();
    };

    std::string error;
    std::optional<std::string> licence;
    {
        GraphicsPanel::RuntimeProgress busy(this, Tr("NVIDIA DLSS"),
                                            Tr("Contacting NVIDIA's download..."));
        busy.show();
        QApplication::processEvents();
        licence = Fetch(LICENSE_ENTRY, LICENSE_LIMIT, error, [&busy](u64) { return GoOn(busy); });
        if (busy.WasCanceled()) {
            return;
        }
    }
    if (!licence || licence->empty()) {
        fail(error.empty() ? "could not retrieve NVIDIA's licence text" : error);
        return;
    }
    if (!GraphicsPanel::ConfirmDownload(
            this, Tr("Download NVIDIA DLSS"),
            Tr("Lichii will download %1 from NVIDIA's DLSS repository on GitHub into %2.\n\n"
               "The files are NVIDIA's, under NVIDIA's licence terms below.")
                .arg(names.join(QStringLiteral(", ")), PathText(folder)),
            QString::fromStdString(*licence), Tr("Cancel"), Tr("Accept and Download"))) {
        return;
    }

    GraphicsPanel::RuntimeProgress progress(this, Tr("NVIDIA DLSS"),
                                            Tr("Downloading NVIDIA's DLSS files..."), Tr("Cancel"));
    progress.show();
    QApplication::processEvents();
    std::vector<std::pair<const char*, std::string>> downloaded;
    downloaded.reserve(wanted.size());
    u64 done_bytes = 0;
    for (const auto& item : wanted) {
        const std::optional<std::string> payload =
            Fetch(item.entry, item.size, error, [&](u64 received) {
                progress.SetValue(static_cast<int>((done_bytes + received) * 1000 / total_size));
                return GoOn(progress);
            });
        if (progress.WasCanceled()) {
            return;
        }
        if (!payload) {
            progress.close();
            fail(error);
            return;
        }
        if (payload->size() != item.size ||
            QCryptographicHash::hash(QByteArrayView{*payload}, QCryptographicHash::Sha256)
                    .toHex() != QByteArrayView{item.sha256}) {
            progress.close();
            fail(fmt::format("{} is not the file NVIDIA released", item.filename));
            return;
        }
        done_bytes += item.size;
        downloaded.emplace_back(item.filename, *payload);
    }
    progress.close();
    std::error_code ec;
    std::filesystem::create_directories(folder, ec);
    if (!Save(folder / LICENSE_FILE, *licence, error)) {
        fail(error);
        return;
    }
    for (const auto& [filename, payload] : downloaded) {
        if (!Save(folder / filename, payload, error)) {
            fail(error);
            return;
        }
        LOG_INFO(Frontend, "Downloaded {} from NVIDIA's DLSS repository",
                 Common::FS::PathToUTF8String(folder / filename));
    }
    Refresh();
    GraphicsPanel::ShowResult(this, Tr("NVIDIA DLSS"),
                              Tr("NVIDIA's DLSS files are installed in %1. NVIDIA's driver decides "
                                 "at the next game start whether DLSS runs on this PC.")
                                  .arg(PathText(folder)),
                              GraphicsPanel::Tone::Ready);
}

#endif
