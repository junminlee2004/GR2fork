// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

namespace Libraries {
struct HleModuleDefinition;
}

namespace Libraries::Gr2Online::Stat {

/// lstat, fstatat and _fstat, which the emulator leaves unresolved.
void RegisterLib(HleModuleDefinition& module);

} // namespace Libraries::Gr2Online::Stat
