//===- AssocArrays.cpp - Associative arrays for the Arc runtime -----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Implements the associative arrays of the Arc runtime.
//
// A `!sim.assoc_array` value is a pointer to a handle, which refers to a map
// from keys to values. A null pointer is the empty array. Keys and values are
// integers of up to a few hundred bits, passed as arrays of 64-bit words in
// little-endian order. Keys are stored as big-endian byte strings, such that
// the order of the map is the unsigned numeric order of the keys.
//
// The operations of the IR have value semantics: setting or deleting an entry
// produces a new array. The runtime implements this by copying the map, which
// is expensive for large arrays. The common case of updating an entry of an
// array held in a state and writing the result back to that state updates the
// map in place instead (`arcRuntimeIR_assocSetInPlace`). Such an update returns
// a new handle to the same map, such that comparing handles detects the change.
// A handle that has been stored into a state is "owned"; storing it into
// another state copies the map (`arcRuntimeIR_assocOwn`), such that a map is
// only ever updated in place through the one state that owns it.
//
// Maps and handles are not freed, since handles to them may remain in states
// that only compare handles, such as snapshots taken for change detection.
//
//===----------------------------------------------------------------------===//

#include "circt/Dialect/Arc/Runtime/IRInterface.h"
#include "circt/Dialect/Arc/Runtime/Internal.h"
#include "llvm/ADT/STLExtras.h"

#include <algorithm>
#include <map>
#include <string>
#include <vector>

namespace {
/// A map from keys to values, both as big-endian byte strings of fixed size.
struct AssocMap {
  std::map<std::string, std::string> entries;
};

/// A handle to a map. See the file header.
struct AssocHandle {
  AssocMap *map;
  bool owned;
};
} // namespace

static unsigned numBytes(uint32_t numBits) { return (numBits + 7) / 8; }

/// Convert an integer passed as little-endian 64-bit words into a big-endian
/// byte string.
static std::string toBytes(const uint64_t *words, uint32_t numBits) {
  unsigned n = numBytes(numBits);
  std::string bytes(n, '\0');
  for (unsigned i = 0; i < n; ++i) {
    uint8_t byte = words[i / 8] >> ((i % 8) * 8);
    if (i == n - 1 && numBits % 8)
      byte &= (1u << (numBits % 8)) - 1;
    bytes[n - 1 - i] = static_cast<char>(byte);
  }
  return bytes;
}

/// Convert a big-endian byte string back into little-endian 64-bit words.
static void fromBytes(const std::string &bytes, uint64_t *words,
                      uint32_t numBits) {
  unsigned numWords = (numBits + 63) / 64;
  for (unsigned i = 0; i < numWords; ++i)
    words[i] = 0;
  unsigned n = numBytes(numBits);
  for (unsigned i = 0; i < n && i < bytes.size(); ++i)
    words[i / 8] |= uint64_t(static_cast<uint8_t>(bytes[bytes.size() - 1 - i]))
                    << ((i % 8) * 8);
}

static AssocHandle *newHandle(AssocMap *map, bool owned = false) {
  return new AssocHandle{map, owned};
}

static AssocMap *copyMap(const AssocHandle *handle) {
  auto *map = new AssocMap();
  if (handle)
    map->entries = handle->map->entries;
  return map;
}

static const std::map<std::string, std::string> &getEntries(const void *array) {
  static const std::map<std::string, std::string> empty;
  if (!array)
    return empty;
  return static_cast<const AssocHandle *>(array)->map->entries;
}

void *arcRuntimeIR_assocSet(void *array, const uint64_t *key, uint32_t keyBits,
                            const uint64_t *value, uint32_t valueBits) {
  auto *map = copyMap(static_cast<AssocHandle *>(array));
  map->entries[toBytes(key, keyBits)] = toBytes(value, valueBits);
  return newHandle(map);
}

void *arcRuntimeIR_assocSetInPlace(void *array, const uint64_t *key,
                                   uint32_t keyBits, const uint64_t *value,
                                   uint32_t valueBits) {
  auto *handle = static_cast<AssocHandle *>(array);
  auto keyBytes = toBytes(key, keyBits);
  auto valueBytes = toBytes(value, valueBits);
  if (!handle)
    handle = newHandle(new AssocMap(), /*owned=*/true);
  auto [it, inserted] = handle->map->entries.insert({keyBytes, valueBytes});
  if (!inserted) {
    if (it->second == valueBytes)
      return handle;
    it->second = std::move(valueBytes);
  }
  return newHandle(handle->map, /*owned=*/true);
}

void *arcRuntimeIR_assocDelete(void *array, const uint64_t *key,
                               uint32_t keyBits) {
  auto *handle = static_cast<AssocHandle *>(array);
  auto keyBytes = toBytes(key, keyBits);
  if (!getEntries(handle).count(keyBytes))
    return handle;
  auto *map = copyMap(handle);
  map->entries.erase(keyBytes);
  return newHandle(map);
}

void *arcRuntimeIR_assocOwn(void *array) {
  auto *handle = static_cast<AssocHandle *>(array);
  if (!handle)
    return nullptr;
  if (!handle->owned) {
    handle->owned = true;
    return handle;
  }
  return newHandle(copyMap(handle), /*owned=*/true);
}

void arcRuntimeIR_assocGet(const void *array, const uint64_t *key,
                           uint32_t keyBits, uint64_t *value,
                           uint32_t valueBits) {
  auto &entries = getEntries(array);
  auto it = entries.find(toBytes(key, keyBits));
  fromBytes(it == entries.end() ? std::string() : it->second, value,
            valueBits);
}

int32_t arcRuntimeIR_assocExists(const void *array, const uint64_t *key,
                                 uint32_t keyBits) {
  return getEntries(array).count(toBytes(key, keyBits)) ? 1 : 0;
}

int32_t arcRuntimeIR_assocSize(const void *array) {
  return static_cast<int32_t>(getEntries(array).size());
}

int32_t arcRuntimeIR_assocFirst(const void *array, uint64_t *key,
                                uint32_t keyBits) {
  auto &entries = getEntries(array);
  if (entries.empty())
    return 0;
  fromBytes(entries.begin()->first, key, keyBits);
  return 1;
}

int32_t arcRuntimeIR_assocLast(const void *array, uint64_t *key,
                               uint32_t keyBits) {
  auto &entries = getEntries(array);
  if (entries.empty())
    return 0;
  fromBytes(entries.rbegin()->first, key, keyBits);
  return 1;
}

int32_t arcRuntimeIR_assocNext(const void *array, const uint64_t *key,
                               uint64_t *nextKey, uint32_t keyBits) {
  auto &entries = getEntries(array);
  auto it = entries.upper_bound(toBytes(key, keyBits));
  if (it == entries.end())
    return 0;
  fromBytes(it->first, nextKey, keyBits);
  return 1;
}

int32_t arcRuntimeIR_assocPrev(const void *array, const uint64_t *key,
                               uint64_t *prevKey, uint32_t keyBits) {
  auto &entries = getEntries(array);
  auto it = entries.lower_bound(toBytes(key, keyBits));
  if (it == entries.begin())
    return 0;
  --it;
  fromBytes(it->first, prevKey, keyBits);
  return 1;
}

uint8_t arcRuntimeIR_assocEqual(const void *lhs, const void *rhs) {
  if (lhs == rhs)
    return 1;
  return getEntries(lhs) == getEntries(rhs) ? 1 : 0;
}

void *arcRuntimeIR_assocReadMem(void *array, const char *fileName,
                                uint32_t keyBits, uint32_t valueBits,
                                uint8_t isBinary, int64_t startAddress,
                                int64_t finishAddress) {
  auto *map = copyMap(static_cast<AssocHandle *>(array));
  int64_t firstAddress = std::max<int64_t>(startAddress, 0);
  int64_t step = finishAddress >= 0 && finishAddress < firstAddress ? -1 : 1;
  std::vector<uint64_t> keyWords(std::max((keyBits + 63) / 64, 1u));
  std::vector<uint64_t> valueWords(std::max((valueBits + 63) / 64, 1u));
  circt::arc::runtime::impl::forEachMemWord(
      fileName, isBinary, valueBits, firstAddress,
      [&](int64_t &address, const llvm::APInt &word) {
        llvm::fill(keyWords, 0);
        keyWords[0] = static_cast<uint64_t>(address);
        auto extWord = word.zextOrTrunc(valueWords.size() * 64);
        std::copy_n(extWord.getRawData(), valueWords.size(),
                    valueWords.begin());
        map->entries[toBytes(keyWords.data(), keyBits)] =
            toBytes(valueWords.data(), valueBits);
        if (address == finishAddress)
          return false;
        address += step;
        return true;
      });
  return newHandle(map);
}
