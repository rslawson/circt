//===- JITBind.h - ArcRuntime JIT symbol binding helper -------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Declares the helper struct used to bind the IR interface to the MLIR
// Execution Engine without relying on the linker.
//
// This file is specific to the runtime implementation statically linked into
// the arcilator tool and not part of the runtime's API.
//
//===----------------------------------------------------------------------===//

#ifndef CIRCT_DIALECT_ARC_RUNTIME_JITBIND_H
#define CIRCT_DIALECT_ARC_RUNTIME_JITBIND_H

#include "circt/Dialect/Arc/Runtime/Common.h"

namespace circt {
namespace arc {
namespace runtime {

// Forward-declare.
struct FmtDescriptor;

struct APICallbacks {
  uint8_t *(*fnAllocInstance)(const ArcRuntimeModelInfo *model,
                              const char *args);
  void (*fnDeleteInstance)(uint8_t *simState);
  void (*fnOnEval)(uint8_t *simState);
  void (*fnOnInitialized)(uint8_t *simState);
  void (*fnFormat)(const FmtDescriptor *fmt, ...);
  void (*fnFormatToStream)(uint8_t *stream, const FmtDescriptor *fmt, ...);
  uint8_t *(*fnGetStdoutStream)();
  uint8_t *(*fnGetStderrStream)();
  uint64_t *(*fnSwapTraceBuffer)(const uint8_t *simState);
  void (*fnDumpFile)(uint8_t *simState, const char *fileName);
  void (*fnDumpVars)(uint8_t *simState);
  uint8_t (*fnTestPlusArgs)(const char *prefix);
  uint8_t (*fnValuePlusArgs)(const char *format, uint64_t *value,
                             uint32_t numBits);
  void (*fnReadMem)(const char *fileName, uint8_t *memory, uint64_t numWords,
                    uint32_t wordBits, uint32_t wordStride, uint8_t isBinary,
                    uint8_t descending, int64_t lowAddress,
                    int64_t startAddress, int64_t finishAddress);
  int32_t (*fnFopen)(const char *fileName, int32_t mode);
  void (*fnFclose)(int32_t descriptor);
  int32_t (*fnFread)(int32_t descriptor, uint64_t *value, uint32_t numBits);
  int32_t (*fnSystem)(const char *command);
  uint32_t (*fnUrandomRange)(uint32_t maxVal, uint32_t minVal, uint32_t *seed);
  void (*fnWriteMem)(const char *fileName, uint8_t *memory, uint64_t numWords,
                     uint32_t wordBits, uint32_t wordStride, uint8_t isBinary,
                     uint8_t descending, int64_t lowAddress,
                     int64_t startAddress, int64_t finishAddress);
  uint8_t *(*fnGetFileStream)(int32_t descriptor);
  void (*fnFlushStream)(uint8_t *stream);
  void (*fnFlushAll)();
  const char *(*fnStringIntern)(const char *str);
  const char *(*fnStringFormat)(const FmtDescriptor *fmt, ...);
  const char *(*fnStringConcat)(const char *lhs, const char *rhs);
  int32_t (*fnStringLength)(const char *str);
  int32_t (*fnStringCompare)(const char *lhs, const char *rhs);
  const char *(*fnStringFromInt)(const uint64_t *value, uint32_t numBits);
  void (*fnStringToInt)(const char *str, uint64_t *value, uint32_t numBits);
  uint8_t (*fnStringGet)(const char *str, int32_t index);
  const char *(*fnStringSubstr)(const char *str, int32_t start, int32_t end);
  const char *(*fnStringChangeCase)(const char *str, uint8_t upper);
  uint8_t (*fnValuePlusArgsString)(const char *format, const char **value);
  void *(*fnAssocSet)(void *array, const uint64_t *key, uint32_t keyBits,
                      const uint64_t *value, uint32_t valueBits);
  void *(*fnAssocSetInPlace)(void *array, const uint64_t *key, uint32_t keyBits,
                             const uint64_t *value, uint32_t valueBits);
  void *(*fnAssocDelete)(void *array, const uint64_t *key, uint32_t keyBits);
  void *(*fnAssocOwn)(void *array);
  void (*fnAssocGet)(const void *array, const uint64_t *key, uint32_t keyBits,
                     uint64_t *value, uint32_t valueBits);
  int32_t (*fnAssocExists)(const void *array, const uint64_t *key,
                           uint32_t keyBits);
  int32_t (*fnAssocSize)(const void *array);
  int32_t (*fnAssocFirst)(const void *array, uint64_t *key, uint32_t keyBits);
  int32_t (*fnAssocLast)(const void *array, uint64_t *key, uint32_t keyBits);
  int32_t (*fnAssocNext)(const void *array, const uint64_t *key,
                         uint64_t *nextKey, uint32_t keyBits);
  int32_t (*fnAssocPrev)(const void *array, const uint64_t *key,
                         uint64_t *prevKey, uint32_t keyBits);
  uint8_t (*fnAssocEqual)(const void *lhs, const void *rhs);
  void *(*fnAssocReadMem)(void *array, const char *fileName, uint32_t keyBits,
                          uint32_t valueBits, uint8_t isBinary,
                          int64_t startAddress, int64_t finishAddress);
  int64_t (*fnQueueSize)(const void *queue);
  void *(*fnQueuePush)(const void *queue, const void *element,
                       uint32_t elementSize, uint8_t front);
  void *(*fnQueuePop)(const void *queue, void *element, uint32_t elementSize,
                      uint8_t front);
  void (*fnQueueGet)(const void *queue, int32_t index, void *element,
                     uint32_t elementSize);
  void *(*fnQueueSet)(const void *queue, int32_t index, const void *element,
                      uint32_t elementSize);
  void *(*fnQueueInsert)(const void *queue, int32_t index, const void *element,
                         uint32_t elementSize);
  void *(*fnQueueDelete)(const void *queue, int32_t index);
  uint8_t (*fnQueueEqual)(const void *lhs, const void *rhs);
  void *(*fnQueueSlice)(const void *queue, int32_t low, int32_t high,
                        uint32_t elementSize);
  void *(*fnQueueConcat)(const void *lhs, const void *rhs);
  void *(*fnQueueFromArray)(const void *data, uint32_t count,
                            uint32_t elementSize);
  void *(*fnQueueTruncate)(const void *queue, uint32_t maxSize);
  const char *(*fnFgets)(int32_t descriptor, const char *str, int32_t *count);
  int32_t (*fnFeof)(int32_t descriptor);
  void *(*fnScanBeginString)(const char *str);
  void *(*fnScanBeginFile)(int32_t descriptor);
  void (*fnScanLiteral)(void *scanner, const char *literal);
  uint8_t (*fnScanInt)(void *scanner, int32_t base, int32_t maxWidth,
                       uint64_t *value, uint32_t numBits);
  const char *(*fnScanStr)(void *scanner, int32_t maxWidth, uint8_t *matched);
  uint8_t (*fnScanChar)(void *scanner, uint8_t *value);
  int32_t (*fnScanEnd)(void *scanner);

  static constexpr char symNameAllocInstance[] = "arcRuntimeIR_allocInstance";
  static constexpr char symNameDeleteInstance[] = "arcRuntimeIR_deleteInstance";
  static constexpr char symNameOnEval[] = "arcRuntimeIR_onEval";
  static constexpr char symNameOnInitialized[] = "arcRuntimeIR_onInitialized";
  static constexpr char symNameFormat[] = "arcRuntimeIR_format";
  static constexpr char symNameFormatToStream[] = "arcRuntimeIR_formatToStream";
  static constexpr char symNameGetStdoutStream[] =
      "arcRuntimeIR_getStdoutStream";
  static constexpr char symNameGetStderrStream[] =
      "arcRuntimeIR_getStderrStream";
  static constexpr char symNameSwapTraceBuffer[] =
      "arcRuntimeIR_swapTraceBuffer";
  static constexpr char symNameDumpFile[] = "arcRuntimeIR_dumpFile";
  static constexpr char symNameDumpVars[] = "arcRuntimeIR_dumpVars";
  static constexpr char symNameTestPlusArgs[] = "arcRuntimeIR_testPlusArgs";
  static constexpr char symNameValuePlusArgs[] = "arcRuntimeIR_valuePlusArgs";
  static constexpr char symNameReadMem[] = "arcRuntimeIR_readMem";
  static constexpr char symNameFopen[] = "arcRuntimeIR_fopen";
  static constexpr char symNameFclose[] = "arcRuntimeIR_fclose";
  static constexpr char symNameFread[] = "arcRuntimeIR_fread";
  static constexpr char symNameSystem[] = "arcRuntimeIR_system";
  static constexpr char symNameUrandomRange[] = "__circt_urandom_range";
  static constexpr char symNameWriteMem[] = "arcRuntimeIR_writeMem";
  static constexpr char symNameGetFileStream[] = "arcRuntimeIR_getFileStream";
  static constexpr char symNameFlushStream[] = "arcRuntimeIR_flushStream";
  static constexpr char symNameFlushAll[] = "arcRuntimeIR_flushAll";
  static constexpr char symNameStringIntern[] = "arcRuntimeIR_stringIntern";
  static constexpr char symNameStringFormat[] = "arcRuntimeIR_stringFormat";
  static constexpr char symNameStringConcat[] = "arcRuntimeIR_stringConcat";
  static constexpr char symNameStringLength[] = "arcRuntimeIR_stringLength";
  static constexpr char symNameStringCompare[] = "arcRuntimeIR_stringCompare";
  static constexpr char symNameStringFromInt[] = "arcRuntimeIR_stringFromInt";
  static constexpr char symNameStringToInt[] = "arcRuntimeIR_stringToInt";
  static constexpr char symNameStringGet[] = "arcRuntimeIR_stringGet";
  static constexpr char symNameStringSubstr[] = "arcRuntimeIR_stringSubstr";
  static constexpr char symNameStringChangeCase[] =
      "arcRuntimeIR_stringChangeCase";
  static constexpr char symNameValuePlusArgsString[] =
      "arcRuntimeIR_valuePlusArgsString";
  static constexpr char symNameAssocSet[] = "arcRuntimeIR_assocSet";
  static constexpr char symNameAssocSetInPlace[] =
      "arcRuntimeIR_assocSetInPlace";
  static constexpr char symNameAssocDelete[] = "arcRuntimeIR_assocDelete";
  static constexpr char symNameAssocOwn[] = "arcRuntimeIR_assocOwn";
  static constexpr char symNameAssocGet[] = "arcRuntimeIR_assocGet";
  static constexpr char symNameAssocExists[] = "arcRuntimeIR_assocExists";
  static constexpr char symNameAssocSize[] = "arcRuntimeIR_assocSize";
  static constexpr char symNameAssocFirst[] = "arcRuntimeIR_assocFirst";
  static constexpr char symNameAssocLast[] = "arcRuntimeIR_assocLast";
  static constexpr char symNameAssocNext[] = "arcRuntimeIR_assocNext";
  static constexpr char symNameAssocPrev[] = "arcRuntimeIR_assocPrev";
  static constexpr char symNameAssocEqual[] = "arcRuntimeIR_assocEqual";
  static constexpr char symNameAssocReadMem[] = "arcRuntimeIR_assocReadMem";
  static constexpr char symNameQueueSize[] = "arcRuntimeIR_queueSize";
  static constexpr char symNameQueuePush[] = "arcRuntimeIR_queuePush";
  static constexpr char symNameQueuePop[] = "arcRuntimeIR_queuePop";
  static constexpr char symNameQueueGet[] = "arcRuntimeIR_queueGet";
  static constexpr char symNameQueueSet[] = "arcRuntimeIR_queueSet";
  static constexpr char symNameQueueInsert[] = "arcRuntimeIR_queueInsert";
  static constexpr char symNameQueueDelete[] = "arcRuntimeIR_queueDelete";
  static constexpr char symNameQueueEqual[] = "arcRuntimeIR_queueEqual";
  static constexpr char symNameQueueSlice[] = "arcRuntimeIR_queueSlice";
  static constexpr char symNameQueueConcat[] = "arcRuntimeIR_queueConcat";
  static constexpr char symNameQueueFromArray[] = "arcRuntimeIR_queueFromArray";
  static constexpr char symNameQueueTruncate[] = "arcRuntimeIR_queueTruncate";
  static constexpr char symNameFgets[] = "arcRuntimeIR_fgets";
  static constexpr char symNameFeof[] = "arcRuntimeIR_feof";
  static constexpr char symNameScanBeginString[] =
      "arcRuntimeIR_scanBeginString";
  static constexpr char symNameScanBeginFile[] = "arcRuntimeIR_scanBeginFile";
  static constexpr char symNameScanLiteral[] = "arcRuntimeIR_scanLiteral";
  static constexpr char symNameScanInt[] = "arcRuntimeIR_scanInt";
  static constexpr char symNameScanStr[] = "arcRuntimeIR_scanStr";
  static constexpr char symNameScanChar[] = "arcRuntimeIR_scanChar";
  static constexpr char symNameScanEnd[] = "arcRuntimeIR_scanEnd";
};

#ifdef ARC_RUNTIME_JITBIND_FNDECL
const APICallbacks &getArcRuntimeAPICallbacks();
#endif // ARC_RUNTIME_JITBIND_FNDECL

} // namespace runtime
} // namespace arc
} // namespace circt

#endif // CIRCT_DIALECT_ARC_RUNTIME_JITBIND_H
