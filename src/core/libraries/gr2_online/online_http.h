// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

namespace Libraries {
struct HleModuleDefinition;
}

namespace Libraries::Gr2Online::Http {

/// libSceHttp as Gravity Rush 2 uses it: every request goes to the server of the game, as plain
/// HTTP, with the headers that identify the player.
void RegisterLib(HleModuleDefinition& module);

} // namespace Libraries::Gr2Online::Http
