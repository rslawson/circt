//===- IRInterface.h - ArcRuntime internal API ----------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Declares the runtime functions called from the MLIR model.
//
// This file defines the runtime's internal API. Changes to the internal API
// must be reflected in the lowering passes of the MLIR model.
//
//===----------------------------------------------------------------------===//

#ifndef CIRCT_DIALECT_ARC_RUNTIME_IRINTERFACE_H
#define CIRCT_DIALECT_ARC_RUNTIME_IRINTERFACE_H

// NOLINTBEGIN(readability-identifier-naming)

#ifndef ARC_IR_EXPORT
#ifndef ARC_RUNTIME_JIT_BIND

// Marco definition for the shipped version of the library:
// Symbols have to be visible to allow linking of the precompiled hardware
// model against the static or dynamic runtime library.

#ifdef _WIN32
#define ARC_IR_EXPORT extern "C" __declspec(dllexport)
#else
#define ARC_IR_EXPORT extern "C" __attribute__((visibility("default")))
#endif

#else // #ifndef ARC_RUNTIME_JIT_BIND

// Marco definition for the JIT runner version of the library:
// Symbols are deliberately hidden in the executable's symbol table and
// instead explicitly bound at runtime. This avoids issues due to linker GC
// and internalization.

#ifdef _WIN32
#define ARC_IR_EXPORT extern "C"
#else
#define ARC_IR_EXPORT extern "C" __attribute__((visibility("hidden")))
#endif

#endif // #ifndef ARC_RUNTIME_JIT_BIND
#endif // #ifndef ARC_IR_EXPORT

#include "circt/Dialect/Arc/Runtime/Common.h"

#include <stdint.h>

// Forward-declare.
namespace circt {
namespace arc {
namespace runtime {
struct FmtDescriptor;
} // namespace runtime
} // namespace arc
} // namespace circt

/// Allocate and initialize the state for a new instance of the given hardware
/// model.
///
/// This function must allocate an `ArcState` struct with at least
/// `model->numStateBytes` bytes provided for the `modelState` array.
/// It must return the pointer to the zero initialized model state which is
/// required to be 16-byte-aligned.
///
/// `args` is a zero terminated string containing implementation specific
/// options for the new instance or `null`.
ARC_IR_EXPORT uint8_t *
arcRuntimeIR_allocInstance(const ArcRuntimeModelInfo *model, const char *args);

/// Destroy and deallocate the state of a model instance.
///
/// This function is responsible for releasing all resources that previously
/// have been allocated by `arcRuntimeIR_allocInstance`.
ARC_IR_EXPORT void arcRuntimeIR_deleteInstance(uint8_t *modelState);

/// Pre-Eval hook of the runtime library.
///
/// Simulation drivers must call this once before every invocation of the
/// model's `eval` function.
ARC_IR_EXPORT void arcRuntimeIR_onEval(uint8_t *modelState);

/// Post-initialization hook of the runtime library.
///
/// Simulation drivers must call this once after the invocation of the model's
/// `initial` function.
ARC_IR_EXPORT void arcRuntimeIR_onInitialized(uint8_t *modelState);

/// Prints a formatted string to stdout.
///
/// `fmt` is an array of `FmtDescriptor` objects, ending in a descriptor with
/// action `Action_End`.
///
/// The values to format are passed as variadic arguments.
ARC_IR_EXPORT void
arcRuntimeIR_format(const circt::arc::runtime::FmtDescriptor *fmt, ...);

/// Prints a formatted string to the given stream.
///
/// `fmt` is an array of `FmtDescriptor` objects, ending in a descriptor with
/// action `Action_End`.
///
/// The values to format are passed as variadic arguments.
ARC_IR_EXPORT void
arcRuntimeIR_formatToStream(uint8_t *stream,
                            const circt::arc::runtime::FmtDescriptor *fmt, ...);

/// Return the standard output stream.
ARC_IR_EXPORT uint8_t *arcRuntimeIR_getStdoutStream();

/// Return the standard error stream.
ARC_IR_EXPORT uint8_t *arcRuntimeIR_getStderrStream();

/// Release the active trace buffer and request an empty new buffer.
///
/// Invoked by the model to signal that the currently active trace buffer,
/// referenced by `modelState->traceBuffer` is ready for processing and
/// contains `modelState->traceBufferSize` valid uint64_t words.
///
/// The runtime must return a pointer to a valid storage of at least
/// `traceBufferCapacity` x uint64_t size, which will become the new active
/// trace buffer.
ARC_IR_EXPORT uint64_t *arcRuntimeIR_swapTraceBuffer(const uint8_t *modelState);

/// Set the name of the file that `arcRuntimeIR_dumpVars` writes the trace of
/// the model instance to. Corresponds to the `$dumpfile` system task.
ARC_IR_EXPORT void arcRuntimeIR_dumpFile(uint8_t *modelState,
                                         const char *fileName);

/// Check whether a plusarg starting with the given prefix has been passed to
/// the simulation. Corresponds to the `$test$plusargs` system function.
/// Returns 1 if a matching plusarg was found, and 0 otherwise.
ARC_IR_EXPORT uint8_t arcRuntimeIR_testPlusArgs(const char *prefix);

/// Parse the value of the first plusarg matching the given format, which
/// consists of a prefix followed by a single format specifier. The value is
/// written to `value` as an integer of `numBits` bits, stored as 64 bit words
/// starting with the least significant one. Corresponds to the
/// `$value$plusargs` system function. Returns 1 if a matching plusarg was
/// found, and 0 otherwise, in which case `value` is left unmodified.
ARC_IR_EXPORT uint8_t arcRuntimeIR_valuePlusArgs(const char *format,
                                                 uint64_t *value,
                                                 uint32_t numBits);

/// Load the words of a memory from a file, following the format of the
/// `$readmemh` and `$readmemb` system tasks. The memory consists of `numWords`
/// words of `wordBits` bits each, stored `wordStride` bytes apart. If
/// `descending` is set, the memory's address range is descending and the word
/// at the lowest address is stored first. Otherwise the word at the highest
/// address is stored first. `lowAddress` is the memory's lowest address. Unless
/// `startAddress` is negative, loading starts at that address; unless
/// `finishAddress` is negative, it stops at that address. Words not contained
/// in the file keep their value.
ARC_IR_EXPORT void arcRuntimeIR_readMem(const char *fileName, uint8_t *memory,
                                        uint64_t numWords, uint32_t wordBits,
                                        uint32_t wordStride, uint8_t isBinary,
                                        uint8_t descending, int64_t lowAddress,
                                        int64_t startAddress,
                                        int64_t finishAddress);

/// Open a file, following the `$fopen` system function. A `mode` of -1 opens
/// the file as a multichannel descriptor. Modes 0 to 5 correspond to "r", "w",
/// "a", "r+", "w+", and "a+", respectively. Files opened with "r+" can only be
/// read from. Returns the file or multichannel descriptor, or 0 on failure.
ARC_IR_EXPORT int32_t arcRuntimeIR_fopen(const char *fileName, int32_t mode);

/// Close a file or multichannel descriptor, following the `$fclose` system
/// task.
ARC_IR_EXPORT void arcRuntimeIR_fclose(int32_t descriptor);

/// Write the words of a memory to a file, one per line, following the
/// `$writememh` and `$writememb` system tasks. The memory is laid out as for
/// `arcRuntimeIR_readMem`. Unless `startAddress` is negative, writing starts at
/// that address; unless `finishAddress` is negative, it stops at that address.
ARC_IR_EXPORT void arcRuntimeIR_writeMem(const char *fileName, uint8_t *memory,
                                         uint64_t numWords, uint32_t wordBits,
                                         uint32_t wordStride, uint8_t isBinary,
                                         uint8_t descending, int64_t lowAddress,
                                         int64_t startAddress,
                                         int64_t finishAddress);

/// Return a random number between `minVal` and `maxVal`, inclusive, following
/// the `$urandom_range` system function, whose bounds may be in any order.
/// If `seed` is not null, the random number is derived from and updates the
/// seed. Calls of this function are emitted by MooreToCore.
ARC_IR_EXPORT uint32_t __circt_urandom_range(uint32_t maxVal, uint32_t minVal,
                                             uint32_t *seed);

/// Execute a command in the shell, following the `$system` system function.
/// Returns the command's exit status, or whether a shell is available if the
/// command is empty.
ARC_IR_EXPORT int32_t arcRuntimeIR_system(const char *command);

/// Read binary data from a file into an integral value, following the
/// `$fread` system function. Reads up to `numBits / 8` bytes, rounded up, most
/// significant first, into `value`, an integer of `numBits` bits stored as 64
/// bit words starting with the least significant one. Bytes beyond the end of
/// the file are zero. Returns the number of bytes read, which is 0 at the end
/// of the file or for an invalid descriptor, in which case `value` is left
/// unmodified.
ARC_IR_EXPORT int32_t arcRuntimeIR_fread(int32_t descriptor, uint64_t *value,
                                         uint32_t numBits);

/// Read a line from a file, following the `$fgets` system function. Reads up to
/// and including the next newline character. Stores the number of characters
/// read in `count` and returns the line, or `str` if nothing could be read.
ARC_IR_EXPORT const char *arcRuntimeIR_fgets(int32_t descriptor,
                                             const char *str, int32_t *count);

/// Return nonzero if a read from a file has reached its end, following the
/// `$feof` system function. Invalid descriptors are at their end.
ARC_IR_EXPORT int32_t arcRuntimeIR_feof(int32_t descriptor);

/// Begin a scan of formatted input from a string, as done by `$sscanf`. The
/// returned scanner is passed to the `arcRuntimeIR_scan*` functions matching
/// the fields of the format, and freed by `arcRuntimeIR_scanEnd`.
ARC_IR_EXPORT void *arcRuntimeIR_scanBeginString(const char *str);

/// Begin a scan of formatted input from a file, as done by `$fscanf`.
ARC_IR_EXPORT void *arcRuntimeIR_scanBeginFile(int32_t descriptor);

/// Match literal text of a format. Whitespace matches any amount of whitespace.
ARC_IR_EXPORT void arcRuntimeIR_scanLiteral(void *scanner, const char *literal);

/// Scan an integer in the given base into `value`, an integer of `numBits` bits
/// stored as 64 bit words starting with the least significant one. A
/// `maxWidth` of 0 does not limit the number of characters. Returns 1 if an
/// integer was read, and 0 otherwise, in which case `value` is unmodified.
ARC_IR_EXPORT uint8_t arcRuntimeIR_scanInt(void *scanner, int32_t base,
                                           int32_t maxWidth, uint64_t *value,
                                           uint32_t numBits);

/// Scan a whitespace-delimited string. Sets `matched` to 1 if a string was
/// read, and 0 otherwise.
ARC_IR_EXPORT const char *arcRuntimeIR_scanStr(void *scanner, int32_t maxWidth,
                                               uint8_t *matched);

/// Scan a single character. Returns 1 if a character was read.
ARC_IR_EXPORT uint8_t arcRuntimeIR_scanChar(void *scanner, uint8_t *value);

/// End a scan and free the scanner. Returns the number of matched items, or -1
/// if the input ended before the first item matched.
ARC_IR_EXPORT int32_t arcRuntimeIR_scanEnd(void *scanner);

/// Get the output stream for a file or multichannel descriptor. Writing to a
/// closed or invalid descriptor discards the output. For multichannel
/// descriptors with more than one channel, only the lowest channel is used.
ARC_IR_EXPORT uint8_t *arcRuntimeIR_getFileStream(int32_t descriptor);

/// Flush an output stream.
ARC_IR_EXPORT void arcRuntimeIR_flushStream(uint8_t *stream);

/// Flush all open files, following the `$fflush` system task without
/// arguments.
ARC_IR_EXPORT void arcRuntimeIR_flushAll();

/// Start tracing the model instance, beginning with its current state.
/// Corresponds to the `$dumpvars` system task. Has no effect if tracing has
/// already started.
ARC_IR_EXPORT void arcRuntimeIR_dumpVars(uint8_t *modelState);

//===----------------------------------------------------------------------===//
// Dynamic Strings
//===----------------------------------------------------------------------===//
//
// Dynamic strings are represented as pointers to immutable, NUL-terminated
// character arrays. Strings created by the runtime are interned and remain
// valid for the lifetime of the program. A null pointer is an empty string.

/// Return an interned copy of the given string.
ARC_IR_EXPORT const char *arcRuntimeIR_stringIntern(const char *str);

/// Format the given arguments into a string, like `arcRuntimeIR_format`.
ARC_IR_EXPORT const char *
arcRuntimeIR_stringFormat(const circt::arc::runtime::FmtDescriptor *fmt, ...);

/// Concatenate two strings.
ARC_IR_EXPORT const char *arcRuntimeIR_stringConcat(const char *lhs,
                                                    const char *rhs);

/// Return the length of a string.
ARC_IR_EXPORT int32_t arcRuntimeIR_stringLength(const char *str);

/// Compare two strings lexicographically, like `strcmp`.
ARC_IR_EXPORT int32_t arcRuntimeIR_stringCompare(const char *lhs,
                                                 const char *rhs);

/// Convert an integer of `numBits` bits, stored as 64 bit words starting with
/// the least significant one, to a string. Each byte is interpreted as a
/// character, with the most significant byte first. NUL bytes are skipped.
ARC_IR_EXPORT const char *arcRuntimeIR_stringFromInt(const uint64_t *value,
                                                     uint32_t numBits);

/// Convert a string to an integer of `numBits` bits, stored as 64 bit words
/// starting with the least significant one. The last character of the string
/// forms the least significant byte.
ARC_IR_EXPORT void arcRuntimeIR_stringToInt(const char *str, uint64_t *value,
                                            uint32_t numBits);

/// Return the character at the given index of a string, or 0 if the index is
/// out of bounds.
ARC_IR_EXPORT uint8_t arcRuntimeIR_stringGet(const char *str, int32_t index);

/// Return the characters in the range `[start, end)` of a string, clamped to
/// the bounds of the string.
ARC_IR_EXPORT const char *arcRuntimeIR_stringSubstr(const char *str,
                                                    int32_t start, int32_t end);

/// Convert a string to upper case if `upper` is non-zero, or to lower case
/// otherwise.
ARC_IR_EXPORT const char *arcRuntimeIR_stringChangeCase(const char *str,
                                                        uint8_t upper);

/// Like `arcRuntimeIR_valuePlusArgs`, but for a format with a `%s` specifier
/// and a dynamic string result.
ARC_IR_EXPORT uint8_t arcRuntimeIR_valuePlusArgsString(const char *format,
                                                       const char **value);

// --- Associative arrays ---

/// Return a copy of an associative array with `value` stored at `key`. Keys and
/// values are integers of the given number of bits, stored as 64 bit words
/// starting with the least significant one. A null array is the empty array.
ARC_IR_EXPORT void *arcRuntimeIR_assocSet(void *array, const uint64_t *key,
                                          uint32_t keyBits,
                                          const uint64_t *value,
                                          uint32_t valueBits);

/// Store `value` at `key` in an associative array, updating the array in place.
/// Returns a new handle to the array if it changed, or the given handle
/// otherwise.
ARC_IR_EXPORT void *
arcRuntimeIR_assocSetInPlace(void *array, const uint64_t *key, uint32_t keyBits,
                             const uint64_t *value, uint32_t valueBits);

/// Return a copy of an associative array without the entry at `key`.
ARC_IR_EXPORT void *arcRuntimeIR_assocDelete(void *array, const uint64_t *key,
                                             uint32_t keyBits);

/// Take ownership of an associative array. Returns the array if it has not
/// been owned before, or a copy of it otherwise.
ARC_IR_EXPORT void *arcRuntimeIR_assocOwn(void *array);

/// Load the value stored at `key` in an associative array, or zero if there is
/// no such entry.
ARC_IR_EXPORT void arcRuntimeIR_assocGet(const void *array, const uint64_t *key,
                                         uint32_t keyBits, uint64_t *value,
                                         uint32_t valueBits);

/// Return 1 if an associative array has an entry at `key`, and 0 otherwise.
ARC_IR_EXPORT int32_t arcRuntimeIR_assocExists(const void *array,
                                               const uint64_t *key,
                                               uint32_t keyBits);

/// Return the number of entries of an associative array.
ARC_IR_EXPORT int32_t arcRuntimeIR_assocSize(const void *array);

/// Store the smallest key of an associative array in `key`. Returns 0 if the
/// array is empty, and 1 otherwise.
ARC_IR_EXPORT int32_t arcRuntimeIR_assocFirst(const void *array, uint64_t *key,
                                              uint32_t keyBits);

/// Store the largest key of an associative array in `key`. Returns 0 if the
/// array is empty, and 1 otherwise.
ARC_IR_EXPORT int32_t arcRuntimeIR_assocLast(const void *array, uint64_t *key,
                                             uint32_t keyBits);

//===----------------------------------------------------------------------===//
// Queues
//===----------------------------------------------------------------------===//

// A queue is a pointer to an immutable list of elements managed by the runtime
// library, where null is the empty queue. Elements are passed as the bytes of
// their in-memory representation, `elementSize` bytes each. Updates return a
// new queue. See `Queues.cpp`.

/// Return the number of elements of a queue.
ARC_IR_EXPORT int64_t arcRuntimeIR_queueSize(const void *queue);

/// Return a queue with an element added at the front or back.
ARC_IR_EXPORT void *arcRuntimeIR_queuePush(const void *queue,
                                           const void *element,
                                           uint32_t elementSize, uint8_t front);

/// Return a queue with the front or back element removed, which is stored in
/// `element`. An empty queue stores zero.
ARC_IR_EXPORT void *arcRuntimeIR_queuePop(const void *queue, void *element,
                                          uint32_t elementSize, uint8_t front);

/// Store the element at an index of a queue in `element`, or zero if the
/// index is out of bounds.
ARC_IR_EXPORT void arcRuntimeIR_queueGet(const void *queue, int32_t index,
                                         void *element, uint32_t elementSize);

/// Return a queue with the element at an index replaced. Out of bounds indices
/// leave the queue unchanged.
ARC_IR_EXPORT void *arcRuntimeIR_queueSet(const void *queue, int32_t index,
                                          const void *element,
                                          uint32_t elementSize);

/// Return a queue with an element inserted before an index. Out of bounds
/// indices leave the queue unchanged.
ARC_IR_EXPORT void *arcRuntimeIR_queueInsert(const void *queue, int32_t index,
                                             const void *element,
                                             uint32_t elementSize);

/// Return a queue with the element at an index removed. Out of bounds indices
/// leave the queue unchanged.
ARC_IR_EXPORT void *arcRuntimeIR_queueDelete(const void *queue, int32_t index);

/// Return a queue with the elements from index `low` to `high` inclusive.
/// Out of bounds elements are zero.
ARC_IR_EXPORT void *arcRuntimeIR_queueSlice(const void *queue, int32_t low,
                                            int32_t high, uint32_t elementSize);

/// Return the concatenation of two queues.
ARC_IR_EXPORT void *arcRuntimeIR_queueConcat(const void *lhs, const void *rhs);

/// Return a queue with the `count` elements of `elementSize` bytes each of the
/// array at `data`. The elements of an unpacked array are ordered from its
/// highest index to its lowest, as in `hw.array_create`, so the queue's first
/// element is the array's last.
ARC_IR_EXPORT void *arcRuntimeIR_queueFromArray(const void *data,
                                                uint32_t count,
                                                uint32_t elementSize);

/// Return a queue with the elements beyond the first `maxSize` removed.
ARC_IR_EXPORT void *arcRuntimeIR_queueTruncate(const void *queue,
                                               uint32_t maxSize);

/// Return 1 if two queues hold the same elements, and 0 otherwise.
ARC_IR_EXPORT uint8_t arcRuntimeIR_queueEqual(const void *lhs, const void *rhs);

/// Store the smallest key greater than `key` in `nextKey`. Returns 0 if there
/// is no such key, and 1 otherwise.
ARC_IR_EXPORT int32_t arcRuntimeIR_assocNext(const void *array,
                                             const uint64_t *key,
                                             uint64_t *nextKey,
                                             uint32_t keyBits);

/// Store the largest key smaller than `key` in `prevKey`. Returns 0 if there is
/// no such key, and 1 otherwise.
ARC_IR_EXPORT int32_t arcRuntimeIR_assocPrev(const void *array,
                                             const uint64_t *key,
                                             uint64_t *prevKey,
                                             uint32_t keyBits);

/// Return 1 if two associative arrays have the same entries, and 0 otherwise.
ARC_IR_EXPORT uint8_t arcRuntimeIR_assocEqual(const void *lhs, const void *rhs);

/// Return a copy of an associative array with the words of a `$readmemh` or
/// `$readmemb` file stored at their addresses. A negative start or finish
/// address is not specified.
ARC_IR_EXPORT void *
arcRuntimeIR_assocReadMem(void *array, const char *fileName, uint32_t keyBits,
                          uint32_t valueBits, uint8_t isBinary,
                          int64_t startAddress, int64_t finishAddress);

// NOLINTEND(readability-identifier-naming)
#endif // CIRCT_DIALECT_ARC_RUNTIME_IRINTERFACE_H
