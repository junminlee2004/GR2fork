// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include "core/libraries/gr2_online/online_stat.h"
#include "core/libraries/kernel/file_system.h"
#include "core/libraries/libs.h"

namespace Libraries::Kernel {
// The emulator's stat and fstat. Its header does not declare them.
s32 PS4_SYSV_ABI posix_stat(const char* path, OrbisKernelStat* sb);
s32 PS4_SYSV_ABI posix_fstat(s32 fd, OrbisKernelStat* sb);
} // namespace Libraries::Kernel

namespace Libraries::Gr2Online::Stat {

using Kernel::OrbisKernelStat;

// The guest file system has no symbolic links, so lstat is stat.
s32 PS4_SYSV_ABI posix_lstat(const char* path, OrbisKernelStat* sb) {
    return Kernel::posix_stat(path, sb);
}

// The game names files by absolute paths, so the directory and the flags have no say.
s32 PS4_SYSV_ABI posix_fstatat(s32 dirfd, const char* path, OrbisKernelStat* sb, s32 flags) {
    return Kernel::posix_stat(path, sb);
}

s32 PS4_SYSV_ABI posix_fstat(s32 fd, OrbisKernelStat* sb) {
    return Kernel::posix_fstat(fd, sb);
}

void RegisterLib(HleModuleDefinition& module) {
    auto& lib_posix = module.AddLibrary("libScePosix", 1, "libkernel");
    auto& lib_kernel = module.AddLibrary("libkernel", 1, "libkernel");
    lib_posix.Export<&posix_lstat>("DRGXpDDh8Ng");
    lib_kernel.Export<&posix_lstat>("DRGXpDDh8Ng");
    lib_posix.Export<&posix_fstatat>("t6haf4s-eE0");
    lib_kernel.Export<&posix_fstatat>("t6haf4s-eE0");
    lib_kernel.Export<&posix_fstat>("A0O5kF5x4LQ");
}

} // namespace Libraries::Gr2Online::Stat
