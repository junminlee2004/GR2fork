// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

namespace Libraries {
struct HleModuleDefinition;
}

namespace Libraries::Gr2Online::Save {

/// sceSaveDataMount2, which also empties the announcements the game kept from the last session:
/// the server lists them again.
void RegisterLib(HleModuleDefinition& module);

} // namespace Libraries::Gr2Online::Save
