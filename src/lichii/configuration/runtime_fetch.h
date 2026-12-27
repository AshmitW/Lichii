// SPDX-FileCopyrightText: Copyright 2026 Lichii Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <atomic>
#include <chrono>
#include <functional>
#include <future>
#include <optional>
#include <string>

#include <QApplication>
#include <fmt/format.h>

#include "common/common_types.h"
#include "common/httplib.h"

namespace GraphicsPanel {

/// GETs `path` with `client` on another thread, so that the window keeps drawing and answering
/// while the server is slow. Call it on the window's thread: it runs Qt's events until the answer
/// is in. `tick` gets the bytes received so far and returns false to cancel. Returns the body, or
/// nothing with `error` set.
inline std::optional<std::string> FetchResponsive(httplib::Client& client, const std::string& path,
                                                  std::string& error,
                                                  const std::function<bool(u64)>& tick = {}) {
    std::string body;
    std::string refused;
    std::atomic<u64> received{};
    std::atomic<bool> cancelled{};
    std::future<httplib::Result> request = std::async(std::launch::async, [&] {
        return client.Get(
            path,
            [&refused](const httplib::Response& response) {
                if (response.status != 200) {
                    refused = fmt::format("HTTP {}", response.status);
                }
                return response.status == 200;
            },
            [&](const char* data, size_t length) {
                body.append(data, length);
                received = body.size();
                return !cancelled;
            });
    });
    while (request.wait_for(std::chrono::milliseconds{15}) != std::future_status::ready) {
        QApplication::processEvents();
        if (tick && !cancelled && !tick(received)) {
            cancelled = true;
            // Ends a read that waits for the server. A connection that is still being made
            // runs into its own timeout. TLS then writes to the closed connection, which
            // Common::Net::IgnoreBrokenPipes() (called by main) turns from a signal into an error.
            client.stop();
        }
    }
    const httplib::Result result = request.get();
    if (cancelled) {
        error = "cancelled";
        return std::nullopt;
    }
    if (!result) {
        error = refused.empty() ? httplib::to_string(result.error()) : refused;
        return std::nullopt;
    }
    return body;
}

} // namespace GraphicsPanel
