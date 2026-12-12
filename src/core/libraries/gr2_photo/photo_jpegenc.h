// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

namespace Libraries {
struct HleModuleDefinition;
}

namespace Libraries::Gr2Photo::JpegEnc {

/// libSceJpegEnc with an encoder that takes a photo from the render target and files it in the
/// gallery.
void RegisterLib(HleModuleDefinition& module);

} // namespace Libraries::Gr2Photo::JpegEnc
