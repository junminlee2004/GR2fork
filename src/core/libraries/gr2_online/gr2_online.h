// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

namespace Libraries {
struct HleModuleDefinition;
}

namespace Libraries::Gr2Online {

/// Online play of Gravity Rush 2 against its own server. Registers nothing for any other title.
void RegisterLib(HleModuleDefinition& module);

} // namespace Libraries::Gr2Online
