//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file provides internal utility functions for the ArcRuntime.
//
//===----------------------------------------------------------------------===//

#ifndef CIRCT_DIALECT_ARC_RUNTIME_INTERNAL_H
#define CIRCT_DIALECT_ARC_RUNTIME_INTERNAL_H

#include "llvm/ADT/APInt.h"
#include "llvm/ADT/STLFunctionalExtras.h"

#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <iostream>

namespace circt::arc::runtime::impl {

/// Raise an irrecoverable error
[[noreturn]] inline static void fatalError(const char *message) {
  std::cerr << "[ArcRuntime] Internal Error: " << message << std::endl;
  assert(false && "ArcRuntime Internal Error");
  abort();
}

/// Parse a `$readmemh` or `$readmemb` file and call `callback` for every word
/// in it, with its address. The first word is at `startAddress`, unless the
/// file specifies an address. The callback updates the address for the next
/// word, and returns false to stop. Returns false if the file could not be
/// read.
bool forEachMemWord(
    const char *fileName, bool isBinary, uint32_t wordBits,
    int64_t startAddress,
    llvm::function_ref<bool(int64_t &address, const llvm::APInt &word)>
        callback);

} // namespace circt::arc::runtime::impl

#endif // CIRCT_DIALECT_ARC_RUNTIME_INTERNAL_H
