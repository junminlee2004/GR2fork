// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

namespace Libraries {
struct HleModuleDefinition;
}

namespace Libraries::Gr2Photo {

/// Photo mode and album of Gravity Rush 2. Registers nothing for any other title.
void RegisterLib(HleModuleDefinition& module);

} // namespace Libraries::Gr2Photo
