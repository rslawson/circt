//===- Queues.cpp - Queues for the Arc runtime ----------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Implements the queues of the Arc runtime.
//
// A `!sim.queue` value is a pointer to an immutable list of elements managed
// by the runtime library. A null pointer is the empty queue. Elements are
// passed as the bytes of their in-memory representation.
//
// The operations of the IR have value semantics: every update produces a new
// queue, which the runtime implements by copying the elements. This is
// expensive for large queues, but keeps the values held in states, snapshots,
// and coroutine frames independent. Queues are not freed, since they may
// remain referenced from any of these.
//
//===----------------------------------------------------------------------===//

#include "circt/Dialect/Arc/Runtime/IRInterface.h"

#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

namespace {
struct Queue {
  std::vector<std::string> elements;
};
} // namespace

static const std::vector<std::string> &getElements(const void *queue) {
  static const std::vector<std::string> empty;
  return queue ? static_cast<const Queue *>(queue)->elements : empty;
}

static void *makeQueue(std::vector<std::string> elements) {
  if (elements.empty())
    return nullptr;
  return new Queue{std::move(elements)};
}

static std::string toElement(const void *element, uint32_t elementSize) {
  return std::string(static_cast<const char *>(element), elementSize);
}

static void fromElement(const std::string &bytes, void *element,
                        uint32_t elementSize) {
  std::memset(element, 0, elementSize);
  std::memcpy(element, bytes.data(), std::min<size_t>(bytes.size(), elementSize));
}

int64_t arcRuntimeIR_queueSize(const void *queue) {
  return getElements(queue).size();
}

void *arcRuntimeIR_queuePush(const void *queue, const void *element,
                             uint32_t elementSize, uint8_t front) {
  auto elements = getElements(queue);
  auto bytes = toElement(element, elementSize);
  if (front)
    elements.insert(elements.begin(), std::move(bytes));
  else
    elements.push_back(std::move(bytes));
  return makeQueue(std::move(elements));
}

void *arcRuntimeIR_queuePop(const void *queue, void *element,
                            uint32_t elementSize, uint8_t front) {
  auto elements = getElements(queue);
  if (elements.empty()) {
    std::memset(element, 0, elementSize);
    return nullptr;
  }
  if (front) {
    fromElement(elements.front(), element, elementSize);
    elements.erase(elements.begin());
  } else {
    fromElement(elements.back(), element, elementSize);
    elements.pop_back();
  }
  return makeQueue(std::move(elements));
}

void arcRuntimeIR_queueGet(const void *queue, int32_t index, void *element,
                           uint32_t elementSize) {
  auto &elements = getElements(queue);
  if (index < 0 || size_t(index) >= elements.size()) {
    std::memset(element, 0, elementSize);
    return;
  }
  fromElement(elements[index], element, elementSize);
}

void *arcRuntimeIR_queueSet(const void *queue, int32_t index,
                            const void *element, uint32_t elementSize) {
  auto &elements = getElements(queue);
  if (index < 0 || size_t(index) >= elements.size())
    return const_cast<void *>(queue);
  auto copy = elements;
  copy[index] = toElement(element, elementSize);
  return makeQueue(std::move(copy));
}

void *arcRuntimeIR_queueInsert(const void *queue, int32_t index,
                               const void *element, uint32_t elementSize) {
  auto &elements = getElements(queue);
  if (index < 0 || size_t(index) > elements.size())
    return const_cast<void *>(queue);
  auto copy = elements;
  copy.insert(copy.begin() + index, toElement(element, elementSize));
  return makeQueue(std::move(copy));
}

void *arcRuntimeIR_queueDelete(const void *queue, int32_t index) {
  auto &elements = getElements(queue);
  if (index < 0 || size_t(index) >= elements.size())
    return const_cast<void *>(queue);
  auto copy = elements;
  copy.erase(copy.begin() + index);
  return makeQueue(std::move(copy));
}

void *arcRuntimeIR_queueSlice(const void *queue, int32_t low, int32_t high,
                              uint32_t elementSize) {
  auto &elements = getElements(queue);
  std::vector<std::string> slice;
  for (int64_t index = low; index <= high; ++index) {
    if (index >= 0 && size_t(index) < elements.size())
      slice.push_back(elements[index]);
    else
      slice.push_back(std::string(elementSize, '\0'));
  }
  return makeQueue(std::move(slice));
}

void *arcRuntimeIR_queueConcat(const void *lhs, const void *rhs) {
  if (!lhs)
    return const_cast<void *>(rhs);
  if (!rhs)
    return const_cast<void *>(lhs);
  auto elements = getElements(lhs);
  auto &rhsElements = getElements(rhs);
  elements.insert(elements.end(), rhsElements.begin(), rhsElements.end());
  return makeQueue(std::move(elements));
}

void *arcRuntimeIR_queueFromArray(const void *data, uint32_t count,
                                  uint32_t elementSize) {
  std::vector<std::string> elements;
  elements.reserve(count);
  for (uint32_t index = count; index > 0; --index)
    elements.push_back(toElement(static_cast<const char *>(data) +
                                     size_t(index - 1) * elementSize,
                                 elementSize));
  return makeQueue(std::move(elements));
}

void *arcRuntimeIR_queueTruncate(const void *queue, uint32_t maxSize) {
  auto &elements = getElements(queue);
  if (elements.size() <= maxSize)
    return const_cast<void *>(queue);
  return makeQueue(
      std::vector<std::string>(elements.begin(), elements.begin() + maxSize));
}

uint8_t arcRuntimeIR_queueEqual(const void *lhs, const void *rhs) {
  return lhs == rhs || getElements(lhs) == getElements(rhs);
}
