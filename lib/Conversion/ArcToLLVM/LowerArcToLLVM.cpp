//===- LowerArcToLLVM.cpp -------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "circt/Conversion/ArcToLLVM.h"
#include "circt/Conversion/CombToArith.h"
#include "circt/Conversion/CombToLLVM.h"
#include "circt/Conversion/HWToLLVM.h"
#include "circt/Dialect/Arc/ArcConstants.h"
#include "circt/Dialect/Arc/ArcOps.h"
#include "circt/Dialect/Arc/ArcTypes.h"
#include "circt/Dialect/Arc/ModelInfo.h"
#include "circt/Dialect/Arc/Runtime/Common.h"
#include "circt/Dialect/Arc/Runtime/FmtDescriptor.h"
#include "circt/Dialect/Arc/Runtime/JITBind.h"
#include "circt/Dialect/Arc/Runtime/TraceTaps.h"
#include "circt/Dialect/Comb/CombOps.h"
#include "circt/Dialect/LLHD/LLHDOps.h"
#include "circt/Dialect/LLHD/LLHDTypes.h"
#include "circt/Dialect/Seq/SeqOps.h"
#include "circt/Dialect/Sim/SimOps.h"
#include "circt/Support/ConversionPatternSet.h"
#include "circt/Support/Namespace.h"
#include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"
#include "mlir/Conversion/ControlFlowToLLVM/ControlFlowToLLVM.h"
#include "mlir/Conversion/FuncToLLVM/ConvertFuncToLLVM.h"
#include "mlir/Conversion/IndexToLLVM/IndexToLLVM.h"
#include "mlir/Conversion/LLVMCommon/ConversionTarget.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Conversion/SCFToControlFlow/SCFToControlFlow.h"
#include "mlir/Conversion/UBToLLVM/UBToLLVM.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Index/IR/IndexOps.h"
#include "mlir/Dialect/LLVMIR/FunctionCallUtils.h"
#include "mlir/Dialect/LLVMIR/LLVMAttrs.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinDialect.h"
#include "mlir/Interfaces/DataLayoutInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/FormatVariadic.h"

#include <cstddef>
#include <limits>

#define DEBUG_TYPE "lower-arc-to-llvm"

namespace circt {
#define GEN_PASS_DEF_LOWERARCTOLLVM
#include "circt/Conversion/Passes.h.inc"
} // namespace circt

using namespace mlir;
using namespace circt;
using namespace arc;
using namespace hw;
using namespace runtime;

//===----------------------------------------------------------------------===//
// Lowering Patterns
//===----------------------------------------------------------------------===//

namespace {

/// Removes `arc.model` ops. The model's behavior lives in its initial, eval,
/// and final functions, and its storage layout has already been collected into
/// the model info, so nothing in the model body is needed anymore.
struct ModelOpLowering : public OpConversionPattern<arc::ModelOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(arc::ModelOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    rewriter.eraseOp(op);
    return success();
  }
};

/// Create a GEP index for a byte offset into the model storage. Constant GEP
/// indices only hold a limited number of bits, which the storage of models
/// with large memories exceeds. Such offsets are passed as a value instead.
static LLVM::GEPArg getStorageOffset(OpBuilder &builder, Location loc,
                                     int64_t offset) {
  if (offset >= -(int64_t(1) << 20) && offset < (int64_t(1) << 20))
    return LLVM::GEPArg(static_cast<int32_t>(offset));
  return LLVM::ConstantOp::create(builder, loc, builder.getI64Type(),
                                  builder.getI64IntegerAttr(offset))
      .getResult();
}

struct AllocStorageOpLowering
    : public OpConversionPattern<arc::AllocStorageOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(arc::AllocStorageOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    auto type = typeConverter->convertType(op.getType());
    if (!op.getOffset().has_value())
      return failure();
    rewriter.replaceOpWithNewOp<LLVM::GEPOp>(
        op, type, rewriter.getI8Type(), adaptor.getInput(),
        getStorageOffset(rewriter, op.getLoc(), *op.getOffset()));
    return success();
  }
};

template <class ConcreteOp>
struct AllocStateLikeOpLowering : public OpConversionPattern<ConcreteOp> {
  using OpConversionPattern<ConcreteOp>::OpConversionPattern;
  using OpConversionPattern<ConcreteOp>::typeConverter;
  using OpAdaptor = typename ConcreteOp::Adaptor;

  LogicalResult
  matchAndRewrite(ConcreteOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    // Get a pointer to the correct offset in the storage.
    auto offsetAttr = op->template getAttrOfType<IntegerAttr>("offset");
    if (!offsetAttr)
      return failure();
    Value ptr = LLVM::GEPOp::create(
        rewriter, op->getLoc(), adaptor.getStorage().getType(),
        rewriter.getI8Type(), adaptor.getStorage(),
        getStorageOffset(rewriter, op->getLoc(),
                         offsetAttr.getValue().getZExtValue()));
    rewriter.replaceOp(op, ptr);
    return success();
  }
};

struct StateReadOpLowering : public OpConversionPattern<arc::StateReadOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(arc::StateReadOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    // Loading an ArrayRef is a no-op as ArrayRefs are accessed by reference.
    if (isa<ArrayRefType>(op.getType())) {
      rewriter.replaceOp(op, adaptor.getState());
      return success();
    }

    auto type = typeConverter->convertType(op.getType());
    rewriter.replaceOpWithNewOp<LLVM::LoadOp>(op, type, adaptor.getState());
    return success();
  }
};

} // namespace

/// Compute the address of an element of an array state, and whether the index
/// is within the bounds of the array.
static std::pair<Value, Value> prepareStateElementAccess(
    Location loc, Value state, Value index, StateType stateType,
    const TypeConverter *typeConverter, ConversionPatternRewriter &rewriter) {
  uint64_t numElements;
  Type elementType;
  if (auto hwType = dyn_cast<hw::ArrayType>(stateType.getType())) {
    numElements = hwType.getNumElements();
    elementType = hwType.getElementType();
  } else {
    auto refType = cast<ArrayRefType>(stateType.getType());
    numElements = refType.getNumElements();
    elementType = refType.getElementType();
  }
  auto arrayType = LLVM::LLVMArrayType::get(
      typeConverter->convertType(elementType), numElements);
  auto indexType = cast<IntegerType>(index.getType());
  auto i64Type = rewriter.getI64Type();
  if (indexType.getWidth() < 64)
    index = LLVM::ZExtOp::create(rewriter, loc, i64Type, index);
  else if (indexType.getWidth() > 64)
    index = LLVM::TruncOp::create(rewriter, loc, i64Type, index);
  Value withinBounds;
  if (indexType.getWidth() >= 64 ||
      (uint64_t(1) << indexType.getWidth()) > numElements) {
    auto bound = LLVM::ConstantOp::create(
        rewriter, loc, i64Type, rewriter.getI64IntegerAttr(numElements));
    withinBounds = LLVM::ICmpOp::create(rewriter, loc, LLVM::ICmpPredicate::ult,
                                        index, bound);
  }
  auto ptrType = LLVM::LLVMPointerType::get(rewriter.getContext());

  // Array references are stored with the padded element stride computed by
  // `computeLLVMBitWidth`, which may differ from the stride of the
  // corresponding LLVM array type. Compute the element address from that
  // stride, as the other operations on array references do.
  if (auto refType = dyn_cast<ArrayRefType>(stateType.getType())) {
    auto arrayBitWidth = computeLLVMBitWidth(refType);
    assert(arrayBitWidth && numElements > 0);
    auto elementByteWidth =
        llvm::divideCeil(*arrayBitWidth / numElements, uint64_t(8));
    Value stride = LLVM::ConstantOp::create(
        rewriter, loc, i64Type, rewriter.getI64IntegerAttr(elementByteWidth));
    Value offset = LLVM::MulOp::create(rewriter, loc, index, stride);
    Value ptr =
        LLVM::GEPOp::create(rewriter, loc, ptrType, rewriter.getI8Type(), state,
                            ArrayRef<LLVM::GEPArg>{offset});
    return {ptr, withinBounds};
  }

  Value ptr = LLVM::GEPOp::create(rewriter, loc, ptrType, arrayType, state,
                                  ArrayRef<LLVM::GEPArg>{0, index});
  return {ptr, withinBounds};
}

// Bounds-checked accesses select a valid address instead of branching around
// the access: lowering a branch splits the block, and the dialect conversion
// splitting the large blocks of a model at every access takes time quadratic
// in the size of the block.

/// Load a value from `ptr` if `withinBounds` holds, and produce zero
/// otherwise. `base` is a valid address to read instead.
static Value loadWithinBounds(OpBuilder &builder, Location loc, Type type,
                              Value ptr, Value base, Value withinBounds) {
  auto safePtr = LLVM::SelectOp::create(builder, loc, withinBounds, ptr, base);
  Value value = LLVM::LoadOp::create(builder, loc, type, safePtr);
  Value zero = LLVM::ZeroOp::create(builder, loc, type);
  return LLVM::SelectOp::create(builder, loc, withinBounds, value, zero);
}

/// Store a value to `ptr` if `withinBounds` holds. Otherwise store the value
/// at `base`, a valid address, back to it.
static void storeWithinBounds(OpBuilder &builder, Location loc, Value value,
                              Value ptr, Value base, Value withinBounds) {
  auto safePtr = LLVM::SelectOp::create(builder, loc, withinBounds, ptr, base);
  Value oldValue = LLVM::LoadOp::create(builder, loc, value.getType(), safePtr);
  Value newValue =
      LLVM::SelectOp::create(builder, loc, withinBounds, value, oldValue);
  LLVM::StoreOp::create(builder, loc, newValue, safePtr);
}

namespace {
struct StateReadElementOpLowering
    : public OpConversionPattern<arc::StateReadElementOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(arc::StateReadElementOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    auto type = typeConverter->convertType(op.getType());
    Value ptr, withinBounds;
    std::tie(ptr, withinBounds) = prepareStateElementAccess(
        op.getLoc(), adaptor.getState(), adaptor.getIndex(),
        op.getState().getType(), typeConverter, rewriter);
    if (!withinBounds) {
      rewriter.replaceOpWithNewOp<LLVM::LoadOp>(op, type, ptr);
      return success();
    }
    // Only read the element if the index is within bounds, otherwise produce
    // a zero value.
    rewriter.replaceOp(op, loadWithinBounds(rewriter, op.getLoc(), type, ptr,
                                            adaptor.getState(), withinBounds));
    return success();
  }
};

struct StateWriteElementOpLowering
    : public OpConversionPattern<arc::StateWriteElementOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(arc::StateWriteElementOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    Value ptr, withinBounds;
    std::tie(ptr, withinBounds) = prepareStateElementAccess(
        op.getLoc(), adaptor.getState(), adaptor.getIndex(),
        op.getState().getType(), typeConverter, rewriter);
    if (!withinBounds) {
      rewriter.replaceOpWithNewOp<LLVM::StoreOp>(op, adaptor.getValue(), ptr);
      return success();
    }
    // Only write the element if the index is within bounds.
    storeWithinBounds(rewriter, op.getLoc(), adaptor.getValue(), ptr,
                      adaptor.getState(), withinBounds);
    rewriter.eraseOp(op);
    return success();
  }
};

struct StateWriteOpLowering : public OpConversionPattern<arc::StateWriteOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(arc::StateWriteOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    if (!isa<ArrayRefType>(op.getValue().getType())) {
      rewriter.replaceOpWithNewOp<LLVM::StoreOp>(op, adaptor.getValue(),
                                                 adaptor.getState());
      return success();
    }

    int numBytes = op.getState().getType().getByteWidth();
    Value size = LLVM::ConstantOp::create(rewriter, op.getLoc(),
                                          rewriter.getI64Type(), numBytes);
    rewriter.replaceOpWithNewOp<LLVM::MemcpyOp>(
        op, adaptor.getState(), adaptor.getValue(), size, /*volatile=*/false);
    return success();
  }
};

struct AsContextOpLowering : public OpConversionPattern<arc::AsContextOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(arc::AsContextOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    // Context, root storage and instances resolve to the same pointer
    rewriter.replaceOp(op, adaptor.getInput());
    return llvm::success();
  }
};

//===----------------------------------------------------------------------===//
// Time Operations Lowering
//===----------------------------------------------------------------------===//

struct CurrentTimeOpLowering : public OpConversionPattern<arc::CurrentTimeOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(arc::CurrentTimeOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    // Time is stored at offset 0 in storage (no offset needed).
    Value ptr = adaptor.getArcContext();
    rewriter.replaceOpWithNewOp<LLVM::LoadOp>(op, rewriter.getI64Type(), ptr);
    return success();
  }
};

// Lower `llhd.constant_time` to an `i64` LLVM constant holding the time in
// femtoseconds. Time attributes with non-zero delta, units smaller
// than `fs`, or values that overflow `i64` femtoseconds are rejected.
struct ConstantTimeOpLowering
    : public OpConversionPattern<llhd::ConstantTimeOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(llhd::ConstantTimeOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    auto attr = op.getValue();
    if (attr.getDelta() != 0)
      return rewriter.notifyMatchFailure(
          op, "non-zero delta time component is not supported");
    uint64_t value = attr.getTime();
    StringRef unit = attr.getTimeUnit();
    uint64_t scale;
    if (unit == "fs")
      scale = 1;
    else if (unit == "ps")
      scale = 1'000ULL;
    else if (unit == "ns")
      scale = 1'000'000ULL;
    else if (unit == "us")
      scale = 1'000'000'000ULL;
    else if (unit == "ms")
      scale = 1'000'000'000'000ULL;
    else if (unit == "s")
      scale = 1'000'000'000'000'000ULL;
    else
      return rewriter.notifyMatchFailure(
          op, "time units smaller than `fs` are not supported");
    if (value > std::numeric_limits<uint64_t>::max() / scale)
      return rewriter.notifyMatchFailure(
          op, "time value does not fit into `i64` femtoseconds");
    rewriter.replaceOpWithNewOp<LLVM::ConstantOp>(op, rewriter.getI64Type(),
                                                  value * scale);
    return success();
  }
};

// `llhd.int_to_time` is a no-op
struct IntToTimeOpLowering : public OpConversionPattern<llhd::IntToTimeOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(llhd::IntToTimeOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    rewriter.replaceOp(op, adaptor.getInput());
    return success();
  }
};

// `llhd.time_to_int` is a no-op
struct TimeToIntOpLowering : public OpConversionPattern<llhd::TimeToIntOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(llhd::TimeToIntOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    rewriter.replaceOp(op, adaptor.getInput());
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Memory and Storage Lowering
//===----------------------------------------------------------------------===//

struct AllocMemoryOpLowering : public OpConversionPattern<arc::AllocMemoryOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(arc::AllocMemoryOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    auto offsetAttr = op->getAttrOfType<IntegerAttr>("offset");
    if (!offsetAttr)
      return failure();
    Value ptr = LLVM::GEPOp::create(
        rewriter, op.getLoc(), adaptor.getStorage().getType(),
        rewriter.getI8Type(), adaptor.getStorage(),
        getStorageOffset(rewriter, op.getLoc(),
                         offsetAttr.getValue().getZExtValue()));

    rewriter.replaceOp(op, ptr);
    return success();
  }
};

struct StorageGetOpLowering : public OpConversionPattern<arc::StorageGetOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(arc::StorageGetOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    Value offset = LLVM::ConstantOp::create(
        rewriter, op.getLoc(), rewriter.getI32Type(), op.getOffsetAttr());
    Value ptr = LLVM::GEPOp::create(
        rewriter, op.getLoc(), adaptor.getStorage().getType(),
        rewriter.getI8Type(), adaptor.getStorage(), offset);
    rewriter.replaceOp(op, ptr);
    return success();
  }
};

struct MemoryAccess {
  Value ptr;
  Value withinBounds;
};

static MemoryAccess prepareMemoryAccess(Location loc, Value memory,
                                        Value address, MemoryType type,
                                        ConversionPatternRewriter &rewriter) {
  auto zextAddrType = rewriter.getIntegerType(
      cast<IntegerType>(address.getType()).getWidth() + 1);
  Value addr = LLVM::ZExtOp::create(rewriter, loc, zextAddrType, address);
  Value addrLimit = LLVM::ConstantOp::create(
      rewriter, loc, zextAddrType,
      rewriter.getIntegerAttr(zextAddrType, type.getNumWords()));
  Value withinBounds = LLVM::ICmpOp::create(
      rewriter, loc, LLVM::ICmpPredicate::ult, addr, addrLimit);
  Value ptr = LLVM::GEPOp::create(
      rewriter, loc, LLVM::LLVMPointerType::get(memory.getContext()),
      rewriter.getIntegerType(type.getStride() * 8), memory, ValueRange{addr});
  return {ptr, withinBounds};
}

struct MemoryReadOpLowering : public OpConversionPattern<arc::MemoryReadOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(arc::MemoryReadOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    auto type = typeConverter->convertType(op.getType());
    auto memoryType = cast<MemoryType>(op.getMemory().getType());
    auto access =
        prepareMemoryAccess(op.getLoc(), adaptor.getMemory(),
                            adaptor.getAddress(), memoryType, rewriter);

    // Only attempt to read the memory if the address is within bounds,
    // otherwise produce a zero value.
    rewriter.replaceOp(op, loadWithinBounds(rewriter, op.getLoc(), type,
                                            access.ptr, adaptor.getMemory(),
                                            access.withinBounds));
    return success();
  }
};

struct MemoryWriteOpLowering : public OpConversionPattern<arc::MemoryWriteOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(arc::MemoryWriteOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    auto access = prepareMemoryAccess(
        op.getLoc(), adaptor.getMemory(), adaptor.getAddress(),
        cast<MemoryType>(op.getMemory().getType()), rewriter);
    // Only attempt to write the memory if the address is within bounds.
    storeWithinBounds(rewriter, op.getLoc(), adaptor.getData(), access.ptr,
                      adaptor.getMemory(), access.withinBounds);
    rewriter.eraseOp(op);
    return success();
  }
};

/// A dummy lowering for clock gates to an AND gate.
struct ClockGateOpLowering : public OpConversionPattern<seq::ClockGateOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(seq::ClockGateOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    rewriter.replaceOpWithNewOp<LLVM::AndOp>(op, adaptor.getInput(),
                                             adaptor.getEnable());
    return success();
  }
};

/// Lower 'seq.clock_inv x' to 'llvm.xor x true'
struct ClockInvOpLowering : public OpConversionPattern<seq::ClockInverterOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(seq::ClockInverterOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    auto constTrue = LLVM::ConstantOp::create(rewriter, op->getLoc(),
                                              rewriter.getI1Type(), 1);
    rewriter.replaceOpWithNewOp<LLVM::XOrOp>(op, adaptor.getInput(), constTrue);
    return success();
  }
};

struct ZeroCountOpLowering : public OpConversionPattern<arc::ZeroCountOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(arc::ZeroCountOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // Use poison when input is zero.
    IntegerAttr isZeroPoison = rewriter.getBoolAttr(true);

    if (op.getPredicate() == arc::ZeroCountPredicate::leading) {
      rewriter.replaceOpWithNewOp<LLVM::CountLeadingZerosOp>(
          op, adaptor.getInput().getType(), adaptor.getInput(), isZeroPoison);
      return success();
    }

    rewriter.replaceOpWithNewOp<LLVM::CountTrailingZerosOp>(
        op, adaptor.getInput().getType(), adaptor.getInput(), isZeroPoison);
    return success();
  }
};

struct SeqConstClockLowering : public OpConversionPattern<seq::ConstClockOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(seq::ConstClockOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<LLVM::ConstantOp>(
        op, rewriter.getI1Type(), static_cast<int64_t>(op.getValue()));
    return success();
  }
};

template <typename OpTy>
struct ReplaceOpWithInputPattern : public OpConversionPattern<OpTy> {
  using OpConversionPattern<OpTy>::OpConversionPattern;
  using OpAdaptor = typename OpTy::Adaptor;
  LogicalResult
  matchAndRewrite(OpTy op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOp(op, adaptor.getInput());
    return success();
  }
};

} // namespace

//===----------------------------------------------------------------------===//
// Simulation Orchestration Lowering Patterns
//===----------------------------------------------------------------------===//

namespace {

struct ModelInfoMap {
  size_t numStateBytes;
  llvm::DenseMap<StringRef, StateInfo> states;
  mlir::FlatSymbolRefAttr initialFnSymbol;
  mlir::FlatSymbolRefAttr evalFnSymbol;
  mlir::FlatSymbolRefAttr finalFnSymbol;
};

template <typename OpTy>
struct ModelAwarePattern : public OpConversionPattern<OpTy> {
  ModelAwarePattern(const TypeConverter &typeConverter, MLIRContext *context,
                    llvm::DenseMap<StringRef, ModelInfoMap> &modelInfo)
      : OpConversionPattern<OpTy>(typeConverter, context),
        modelInfo(modelInfo) {}

protected:
  /// Returns the info for the model behind an instance, or null if there is
  /// none, for example because the instance refers to a non-Arc module.
  const ModelInfoMap *lookupModel(Value instance) const {
    auto it = modelInfo.find(
        cast<SimModelInstanceType>(instance.getType()).getModel().getValue());
    return it == modelInfo.end() ? nullptr : &it->second;
  }

  Value createPtrToPortState(ConversionPatternRewriter &rewriter, Location loc,
                             Value state, const StateInfo &port) const {
    MLIRContext *ctx = rewriter.getContext();
    return LLVM::GEPOp::create(rewriter, loc, LLVM::LLVMPointerType::get(ctx),
                               IntegerType::get(ctx, 8), state,
                               LLVM::GEPArg(port.offset));
  }

  llvm::DenseMap<StringRef, ModelInfoMap> &modelInfo;
};

/// Lowers SimInstantiateOp to a malloc and memset call. This pattern will
/// mutate the global module.
struct SimInstantiateOpLowering
    : public ModelAwarePattern<arc::SimInstantiateOp> {
  using ModelAwarePattern::ModelAwarePattern;

  LogicalResult
  matchAndRewrite(arc::SimInstantiateOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    auto *model = lookupModel(op.getBody().getArgument(0));
    if (!model)
      return rewriter.notifyMatchFailure(op, "model info not found");

    bool useRuntime = op.getRuntimeModel().has_value();

    ModuleOp moduleOp = op->getParentOfType<ModuleOp>();
    if (!moduleOp)
      return failure();

    ConversionPatternRewriter::InsertionGuard guard(rewriter);

    // FIXME: like the rest of MLIR, this assumes sizeof(intptr_t) ==
    // sizeof(size_t) on the target architecture.
    Type convertedIndex = typeConverter->convertType(rewriter.getIndexType());
    Location loc = op.getLoc();
    Value allocated;

    if (useRuntime) {
      // The instance is using the runtime library
      auto ptrTy = LLVM::LLVMPointerType::get(getContext());

      Value runtimeArgs;
      // If present, materialize the runtime argument string on the stack
      if (op.getRuntimeArgs().has_value()) {
        SmallVector<int8_t> argStringVec(op.getRuntimeArgsAttr().begin(),
                                         op.getRuntimeArgsAttr().end());
        argStringVec.push_back('\0');
        auto strAttr = mlir::DenseElementsAttr::get(
            mlir::RankedTensorType::get({(int64_t)argStringVec.size()},
                                        rewriter.getI8Type()),
            llvm::ArrayRef(argStringVec));

        auto arrayCst = LLVM::ConstantOp::create(
            rewriter, loc,
            LLVM::LLVMArrayType::get(rewriter.getI8Type(), argStringVec.size()),
            strAttr);
        auto cst1 = LLVM::ConstantOp::create(rewriter, loc,
                                             rewriter.getI32IntegerAttr(1));
        runtimeArgs = LLVM::AllocaOp::create(rewriter, loc, ptrTy,
                                             arrayCst.getType(), cst1);
        LLVM::LifetimeStartOp::create(rewriter, loc, runtimeArgs);
        LLVM::StoreOp::create(rewriter, loc, arrayCst, runtimeArgs);
      } else {
        runtimeArgs = LLVM::ZeroOp::create(rewriter, loc, ptrTy).getResult();
      }
      // Call the state allocation function
      auto rtModelPtr = LLVM::AddressOfOp::create(rewriter, loc, ptrTy,
                                                  op.getRuntimeModelAttr())
                            .getResult();
      allocated =
          LLVM::CallOp::create(rewriter, loc, {ptrTy},
                               runtime::APICallbacks::symNameAllocInstance,
                               {rtModelPtr, runtimeArgs})
              .getResult();

      if (op.getRuntimeArgs().has_value())
        LLVM::LifetimeEndOp::create(rewriter, loc, runtimeArgs);

    } else {
      // The instance is not using the runtime library
      FailureOr<LLVM::LLVMFuncOp> mallocFunc =
          LLVM::lookupOrCreateMallocFn(rewriter, moduleOp, convertedIndex);
      if (failed(mallocFunc))
        return mallocFunc;

      Value numStateBytes = LLVM::ConstantOp::create(
          rewriter, loc, convertedIndex, model->numStateBytes);
      allocated = LLVM::CallOp::create(rewriter, loc, mallocFunc.value(),
                                       ValueRange{numStateBytes})
                      .getResult();
      Value zero =
          LLVM::ConstantOp::create(rewriter, loc, rewriter.getI8Type(), 0);
      LLVM::MemsetOp::create(rewriter, loc, allocated, zero, numStateBytes,
                             false);
    }

    // Call the model's 'initial' function if present.
    if (model->initialFnSymbol) {
      auto initialFnType = LLVM::LLVMFunctionType::get(
          LLVM::LLVMVoidType::get(op.getContext()),
          {LLVM::LLVMPointerType::get(op.getContext())});
      LLVM::CallOp::create(rewriter, loc, initialFnType, model->initialFnSymbol,
                           ValueRange{allocated});
    }

    // Call the runtime's 'onInitialized' function if present.
    if (useRuntime)
      LLVM::CallOp::create(rewriter, loc, TypeRange{},
                           runtime::APICallbacks::symNameOnInitialized,
                           {allocated});

    // Execute the body.
    rewriter.inlineBlockBefore(&adaptor.getBody().getBlocks().front(), op,
                               {allocated});

    // Call the model's 'final' function if present.
    if (model->finalFnSymbol) {
      auto finalFnType = LLVM::LLVMFunctionType::get(
          LLVM::LLVMVoidType::get(op.getContext()),
          {LLVM::LLVMPointerType::get(op.getContext())});
      LLVM::CallOp::create(rewriter, loc, finalFnType, model->finalFnSymbol,
                           ValueRange{allocated});
    }

    if (useRuntime) {
      LLVM::CallOp::create(rewriter, loc, TypeRange{},
                           runtime::APICallbacks::symNameDeleteInstance,
                           {allocated});
    } else {
      FailureOr<LLVM::LLVMFuncOp> freeFunc =
          LLVM::lookupOrCreateFreeFn(rewriter, moduleOp);
      if (failed(freeFunc))
        return freeFunc;

      LLVM::CallOp::create(rewriter, loc, freeFunc.value(),
                           ValueRange{allocated});
    }

    rewriter.eraseOp(op);
    return success();
  }
};

struct SimSetInputOpLowering : public ModelAwarePattern<arc::SimSetInputOp> {
  using ModelAwarePattern::ModelAwarePattern;

  LogicalResult
  matchAndRewrite(arc::SimSetInputOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    auto *model = lookupModel(op.getInstance());
    if (!model)
      return rewriter.notifyMatchFailure(op, "model info not found");

    auto portIt = model->states.find(op.getInput());
    if (portIt == model->states.end()) {
      // If the port is not found in the state, it means the model does not
      // actually use it. Thus this operation is a no-op.
      rewriter.eraseOp(op);
      return success();
    }

    const StateInfo &port = portIt->second;
    Value statePtr = createPtrToPortState(rewriter, op.getLoc(),
                                          adaptor.getInstance(), port);
    rewriter.replaceOpWithNewOp<LLVM::StoreOp>(op, adaptor.getValue(),
                                               statePtr);

    return success();
  }
};

struct SimGetPortOpLowering : public ModelAwarePattern<arc::SimGetPortOp> {
  using ModelAwarePattern::ModelAwarePattern;

  LogicalResult
  matchAndRewrite(arc::SimGetPortOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    auto *model = lookupModel(op.getInstance());
    if (!model)
      return rewriter.notifyMatchFailure(op, "model info not found");

    auto type = typeConverter->convertType(op.getValue().getType());
    if (!type)
      return failure();
    auto portIt = model->states.find(op.getPort());
    if (portIt == model->states.end()) {
      // If the port is not found in the state, it means the model does not
      // actually set it. Thus this operation returns 0.
      rewriter.replaceOpWithNewOp<LLVM::ConstantOp>(op, type, 0);
      return success();
    }

    const StateInfo &port = portIt->second;
    Value statePtr = createPtrToPortState(rewriter, op.getLoc(),
                                          adaptor.getInstance(), port);
    rewriter.replaceOpWithNewOp<LLVM::LoadOp>(op, type, statePtr);

    return success();
  }
};

/// Lowers `arc.sim.step` to a call of the model's eval function.
struct SimStepOpLowering : public ModelAwarePattern<arc::SimStepOp> {
  using ModelAwarePattern::ModelAwarePattern;

  LogicalResult
  matchAndRewrite(arc::SimStepOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    auto *model = lookupModel(op.getInstance());
    if (!model || !model->evalFnSymbol)
      return rewriter.notifyMatchFailure(op, "model has no eval function");

    if (adaptor.getTimePostIncrement()) {
      // Increment time after step
      OpBuilder::InsertionGuard g(rewriter);
      rewriter.setInsertionPointAfter(op);
      auto arcContext =
          arc::AsContextOp::create(rewriter, op.getLoc(), op.getInstance());
      auto oldTime =
          arc::CurrentTimeOp::create(rewriter, op.getLoc(), arcContext);
      auto newTime = LLVM::AddOp::create(rewriter, op.getLoc(), oldTime,
                                         adaptor.getTimePostIncrement());
      arc::SimSetTimeOp::create(rewriter, op.getLoc(), op.getInstance(),
                                newTime);
    }

    rewriter.replaceOpWithNewOp<LLVM::CallOp>(op, mlir::TypeRange(),
                                              model->evalFnSymbol.getAttr(),
                                              adaptor.getInstance());

    return success();
  }
};

// Stores the simulation time (i64 femtoseconds) to byte offset 0 in the
// model instance's state storage.
struct SimSetTimeOpLowering : public OpConversionPattern<arc::SimSetTimeOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arc::SimSetTimeOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    // Time is stored at offset 0 in the instance storage.
    rewriter.replaceOpWithNewOp<LLVM::StoreOp>(op, adaptor.getTime(),
                                               adaptor.getInstance());
    return success();
  }
};

// Global string constants in the module.
class StringCache {
public:
  Value getOrCreate(OpBuilder &b, StringRef formatStr) {
    auto it = cache.find(formatStr);
    if (it != cache.end()) {
      return LLVM::AddressOfOp::create(b, b.getUnknownLoc(), it->second);
    }

    Location loc = b.getUnknownLoc();
    LLVM::GlobalOp global;
    {
      OpBuilder::InsertionGuard guard(b);
      ModuleOp m =
          b.getInsertionBlock()->getParent()->getParentOfType<ModuleOp>();
      b.setInsertionPointToStart(m.getBody());

      SmallVector<char> strVec(formatStr.begin(), formatStr.end());
      strVec.push_back(0);

      auto name = llvm::formatv("_arc_str_{0}", cache.size()).str();
      auto globalType = LLVM::LLVMArrayType::get(b.getI8Type(), strVec.size());
      global = LLVM::GlobalOp::create(b, loc, globalType, /*isConstant=*/true,
                                      LLVM::Linkage::Internal,
                                      /*name=*/name, b.getStringAttr(strVec),
                                      /*alignment=*/0);
    }

    cache[formatStr] = global;
    return LLVM::AddressOfOp::create(b, loc, global);
  }

private:
  llvm::StringMap<LLVM::GlobalOp> cache;
};

FailureOr<LLVM::CallOp> emitPrintfCall(OpBuilder &builder, Location loc,
                                       StringCache &cache, StringRef formatStr,
                                       ValueRange args) {
  ModuleOp moduleOp =
      builder.getInsertionBlock()->getParent()->getParentOfType<ModuleOp>();
  // Lookup or create printf function symbol.
  MLIRContext *ctx = builder.getContext();
  auto printfFunc = LLVM::lookupOrCreateFn(builder, moduleOp, "printf",
                                           LLVM::LLVMPointerType::get(ctx),
                                           LLVM::LLVMVoidType::get(ctx), true);
  if (failed(printfFunc))
    return printfFunc;

  Value formatStrPtr = cache.getOrCreate(builder, formatStr);
  SmallVector<Value> argsVec(1, formatStrPtr);
  argsVec.append(args.begin(), args.end());
  return LLVM::CallOp::create(builder, loc, printfFunc.value(), argsVec);
}

/// Lowers SimEmitValueOp to a printf call. The integer will be printed in its
/// entirety if it is of size up to size_t, and explicitly truncated otherwise.
/// This pattern will mutate the global module.
struct SimEmitValueOpLowering
    : public OpConversionPattern<arc::SimEmitValueOp> {
  SimEmitValueOpLowering(const TypeConverter &typeConverter,
                         MLIRContext *context, StringCache &formatStringCache)
      : OpConversionPattern(typeConverter, context),
        formatStringCache(formatStringCache) {}

  LogicalResult
  matchAndRewrite(arc::SimEmitValueOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    auto valueType = dyn_cast<IntegerType>(adaptor.getValue().getType());
    if (!valueType)
      return failure();

    Location loc = op.getLoc();

    ModuleOp moduleOp = op->getParentOfType<ModuleOp>();
    if (!moduleOp)
      return failure();

    SmallVector<Value> printfVariadicArgs;
    SmallString<16> printfFormatStr;
    int remainingBits = valueType.getWidth();
    Value value = adaptor.getValue();

    // Assumes the target platform uses 64bit for long long ints (%llx
    // formatter).
    constexpr llvm::StringRef intFormatter = "llx";
    auto intType = IntegerType::get(getContext(), 64);
    Value shiftValue = LLVM::ConstantOp::create(
        rewriter, loc, rewriter.getIntegerAttr(valueType, intType.getWidth()));

    if (valueType.getWidth() < intType.getWidth()) {
      int width = llvm::divideCeil(valueType.getWidth(), 4);
      printfFormatStr = llvm::formatv("%0{0}{1}", width, intFormatter);
      printfVariadicArgs.push_back(
          LLVM::ZExtOp::create(rewriter, loc, intType, value));
    } else {
      // Process the value in 64 bit chunks, starting from the least significant
      // bits. Since we append chunks in low-to-high order, we reverse the
      // vector to print them in the correct high-to-low order.
      int otherChunkWidth = intType.getWidth() / 4;
      int firstChunkWidth =
          llvm::divideCeil(valueType.getWidth() % intType.getWidth(), 4);
      if (firstChunkWidth == 0) { // print the full 64-bit hex or a subset.
        firstChunkWidth = otherChunkWidth;
      }

      std::string firstChunkFormat =
          llvm::formatv("%0{0}{1}", firstChunkWidth, intFormatter);
      std::string otherChunkFormat =
          llvm::formatv("%0{0}{1}", otherChunkWidth, intFormatter);

      for (int i = 0; remainingBits > 0; ++i) {
        // Append 64-bit chunks to the printf arguments, in low-to-high
        // order. The integer is printed in hex format with zero padding.
        printfVariadicArgs.push_back(
            LLVM::TruncOp::create(rewriter, loc, intType, value));

        // Zero-padded format specifier for fixed width, e.g. %01llx for 4 bits.
        printfFormatStr.append(i == 0 ? firstChunkFormat : otherChunkFormat);

        value =
            LLVM::LShrOp::create(rewriter, loc, value, shiftValue).getResult();
        remainingBits -= intType.getWidth();
      }
    }

    std::reverse(printfVariadicArgs.begin(), printfVariadicArgs.end());

    SmallString<16> formatStr = adaptor.getValueName();
    formatStr.append(" = ");
    formatStr.append(printfFormatStr);
    formatStr.append("\n");

    auto callOp = emitPrintfCall(rewriter, op->getLoc(), formatStringCache,
                                 formatStr, printfVariadicArgs);
    if (failed(callOp))
      return failure();
    rewriter.replaceOp(op, *callOp);

    return success();
  }

  StringCache &formatStringCache;
};

//===----------------------------------------------------------------------===//
// `sim` dialect lowerings
//===----------------------------------------------------------------------===//

// Helper struct to hold the format string and arguments for arcRuntimeFormat.
struct FormatInfo {
  SmallVector<FmtDescriptor> descriptors;
  SmallVector<Value> args;
};

// Copies the given integer value into an alloca, returning a pointer to it.
//
// The alloca is rounded up to a 64-bit boundary and is written as little-endian
// words of size 64-bits, to be compatible with the constructor of APInt.
static Value reg2mem(ConversionPatternRewriter &rewriter, Location loc,
                     Value value) {
  // Round up the type size to a 64-bit boundary.
  int64_t origBitwidth = cast<IntegerType>(value.getType()).getWidth();
  int64_t bitwidth = llvm::divideCeil(origBitwidth, 64) * 64;
  int64_t numWords = bitwidth / 64;

  // Create an alloca for the rounded up type.
  LLVM::ConstantOp alloca_size =
      LLVM::ConstantOp::create(rewriter, loc, rewriter.getI32Type(), numWords);
  auto ptrType = LLVM::LLVMPointerType::get(rewriter.getContext());
  auto allocaOp = LLVM::AllocaOp::create(rewriter, loc, ptrType,
                                         rewriter.getI64Type(), alloca_size);
  LLVM::LifetimeStartOp::create(rewriter, loc, allocaOp);

  // Copy `value` into the alloca, 64-bits at a time from the least significant
  // bits first.
  for (int64_t wordIdx = 0; wordIdx < numWords; ++wordIdx) {
    Value cst = LLVM::ConstantOp::create(
        rewriter, loc, rewriter.getIntegerType(origBitwidth), wordIdx * 64);
    Value v = LLVM::LShrOp::create(rewriter, loc, value, cst);
    if (origBitwidth > 64) {
      v = LLVM::TruncOp::create(rewriter, loc, rewriter.getI64Type(), v);
    } else if (origBitwidth < 64) {
      v = LLVM::ZExtOp::create(rewriter, loc, rewriter.getI64Type(), v);
    }
    Value gep = LLVM::GEPOp::create(rewriter, loc, ptrType,
                                    rewriter.getI64Type(), allocaOp, {wordIdx});
    LLVM::StoreOp::create(rewriter, loc, v, gep);
  }

  return allocaOp;
}

// Statically folds a value of type sim::FormatStringType to a FormatInfo.
static FailureOr<FormatInfo>
foldFormatString(ConversionPatternRewriter &rewriter, Value fstringValue,
                 StringCache &cache) {
  Operation *op = fstringValue.getDefiningOp();
  return llvm::TypeSwitch<Operation *, FailureOr<FormatInfo>>(op)
      .Case<sim::FormatCharOp>(
          [&](sim::FormatCharOp op) -> FailureOr<FormatInfo> {
            FmtDescriptor d = FmtDescriptor::createChar();
            return FormatInfo{{d}, {op.getValue()}};
          })
      .Case<sim::FormatDecOp>([&](sim::FormatDecOp op)
                                  -> FailureOr<FormatInfo> {
        FmtDescriptor d = FmtDescriptor::createInt(
            op.getValue().getType().getWidth(), 10, op.getIsLeftAligned(),
            op.getSpecifierWidth().value_or(-1), op.getPaddingChar(), false,
            op.getIsSigned());
        return FormatInfo{{d}, {reg2mem(rewriter, op.getLoc(), op.getValue())}};
      })
      .Case<sim::FormatHexOp>([&](sim::FormatHexOp op)
                                  -> FailureOr<FormatInfo> {
        FmtDescriptor d = FmtDescriptor::createInt(
            op.getValue().getType().getWidth(), 16, op.getIsLeftAligned(),
            op.getSpecifierWidth().value_or(-1), op.getPaddingChar(),
            op.getIsHexUppercase(), false);
        return FormatInfo{{d}, {reg2mem(rewriter, op.getLoc(), op.getValue())}};
      })
      .Case<sim::FormatOctOp>([&](sim::FormatOctOp op)
                                  -> FailureOr<FormatInfo> {
        FmtDescriptor d = FmtDescriptor::createInt(
            op.getValue().getType().getWidth(), 8, op.getIsLeftAligned(),
            op.getSpecifierWidth().value_or(-1), op.getPaddingChar(), false,
            false);
        return FormatInfo{{d}, {reg2mem(rewriter, op.getLoc(), op.getValue())}};
      })
      .Case<sim::FormatBinOp>([&](sim::FormatBinOp op)
                                  -> FailureOr<FormatInfo> {
        FmtDescriptor d = FmtDescriptor::createInt(
            op.getValue().getType().getWidth(), 2, op.getIsLeftAligned(),
            op.getSpecifierWidth().value_or(-1), op.getPaddingChar(), false,
            false);
        return FormatInfo{{d}, {reg2mem(rewriter, op.getLoc(), op.getValue())}};
      })
      .Case([&](sim::FormatStringOp op) -> FailureOr<FormatInfo> {
        FmtDescriptor d = FmtDescriptor::createString(
            op.getIsLeftAligned(), op.getSpecifierWidth().value_or(0),
            op.getPaddingChar());
        // The string is converted to a pointer, but the format ops are
        // not converted themselves. Look through the materialization of
        // the original string, or cast the string to its converted type.
        auto ptrType = LLVM::LLVMPointerType::get(rewriter.getContext());
        Value value = op.getValue();
        if (auto castOp = value.getDefiningOp<UnrealizedConversionCastOp>();
            castOp && castOp.getInputs().size() == 1 &&
            castOp.getInputs()[0].getType() == ptrType)
          value = castOp.getInputs()[0];
        else
          value = UnrealizedConversionCastOp::create(rewriter, op.getLoc(),
                                                     ptrType, value)
                      .getResult(0);
        return FormatInfo{{d}, {value}};
      })
      .Case<sim::FormatLiteralOp>(
          [&](sim::FormatLiteralOp op) -> FailureOr<FormatInfo> {
            if (op.getLiteral().size() < 8 &&
                op.getLiteral().find('\0') == StringRef::npos) {
              // We can use the small string optimization.
              FmtDescriptor d =
                  FmtDescriptor::createSmallLiteral(op.getLiteral());
              return FormatInfo{{d}, {}};
            }
            FmtDescriptor d =
                FmtDescriptor::createLiteral(op.getLiteral().size());
            Value value = cache.getOrCreate(rewriter, op.getLiteral());
            return FormatInfo{{d}, {value}};
          })
      .Case<sim::FormatStringConcatOp>(
          [&](sim::FormatStringConcatOp op) -> FailureOr<FormatInfo> {
            auto fmt = foldFormatString(rewriter, op.getInputs()[0], cache);
            if (failed(fmt))
              return failure();
            for (auto input : op.getInputs().drop_front()) {
              auto next = foldFormatString(rewriter, input, cache);
              if (failed(next))
                return failure();
              fmt->descriptors.append(next->descriptors);
              fmt->args.append(next->args);
            }
            return fmt;
          })
      .Default(
          [](Operation *op) -> FailureOr<FormatInfo> { return failure(); });
}

FailureOr<LLVM::CallOp> emitFmtCall(OpBuilder &builder, Location loc,
                                    StringCache &stringCache,
                                    ArrayRef<FmtDescriptor> descriptors,
                                    ValueRange args, Value stream = {},
                                    bool toString = false) {
  ModuleOp moduleOp =
      builder.getInsertionBlock()->getParent()->getParentOfType<ModuleOp>();
  MLIRContext *ctx = builder.getContext();
  auto ptrType = LLVM::LLVMPointerType::get(ctx);
  SmallVector<Type, 2> paramTypes;
  StringRef symbolName = runtime::APICallbacks::symNameFormat;
  Type resultType = LLVM::LLVMVoidType::get(ctx);
  if (stream) {
    symbolName = runtime::APICallbacks::symNameFormatToStream;
    paramTypes.push_back(ptrType);
  } else if (toString) {
    symbolName = runtime::APICallbacks::symNameStringFormat;
    resultType = ptrType;
  }
  paramTypes.push_back(ptrType);

  auto func = LLVM::lookupOrCreateFn(builder, moduleOp, symbolName, paramTypes,
                                     resultType, true);
  if (failed(func))
    return func;

  StringRef rawDescriptors(reinterpret_cast<const char *>(descriptors.data()),
                           descriptors.size() * sizeof(FmtDescriptor));
  Value fmtPtr = stringCache.getOrCreate(builder, rawDescriptors);

  SmallVector<Value> argsVec;
  if (stream)
    argsVec.push_back(stream);
  argsVec.push_back(fmtPtr);
  argsVec.append(args.begin(), args.end());
  auto result = LLVM::CallOp::create(builder, loc, func.value(), argsVec);

  for (Value arg : args) {
    Operation *definingOp = arg.getDefiningOp();
    if (auto alloca = dyn_cast_if_present<LLVM::AllocaOp>(definingOp)) {
      LLVM::LifetimeEndOp::create(builder, loc, arg);
    }
  }

  return result;
}

template <typename SourceOp>
struct SimStreamOpLowering : public OpConversionPattern<SourceOp> {
  SimStreamOpLowering(const TypeConverter &typeConverter, MLIRContext *context,
                      StringRef symbolName)
      : OpConversionPattern<SourceOp>(typeConverter, context),
        symbolName(symbolName) {}

  LogicalResult
  matchAndRewrite(SourceOp op, typename SourceOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    ModuleOp moduleOp = op->template getParentOfType<ModuleOp>();
    if (!moduleOp)
      return failure();

    auto ptrType = LLVM::LLVMPointerType::get(rewriter.getContext());
    auto func =
        LLVM::lookupOrCreateFn(rewriter, moduleOp, symbolName, {}, ptrType);
    if (failed(func))
      return failure();

    auto call =
        LLVM::CallOp::create(rewriter, op.getLoc(), func.value(), ValueRange{});
    rewriter.replaceOp(op, call.getResults());
    return success();
  }

  StringRef symbolName;
};

struct SimPrintFormattedProcOpLowering
    : public OpConversionPattern<sim::PrintFormattedProcOp> {
  SimPrintFormattedProcOpLowering(const TypeConverter &typeConverter,
                                  MLIRContext *context,
                                  StringCache &stringCache)
      : OpConversionPattern<sim::PrintFormattedProcOp>(typeConverter, context),
        stringCache(stringCache) {}

  LogicalResult
  matchAndRewrite(sim::PrintFormattedProcOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto formatInfo = foldFormatString(rewriter, op.getInput(), stringCache);
    if (failed(formatInfo))
      return rewriter.notifyMatchFailure(op, "unsupported format string");

    // Add the end descriptor.
    formatInfo->descriptors.push_back(FmtDescriptor());

    auto result =
        emitFmtCall(rewriter, op.getLoc(), stringCache, formatInfo->descriptors,
                    formatInfo->args, adaptor.getStream());
    if (failed(result))
      return failure();
    rewriter.replaceOp(op, result.value());

    return success();
  }

  StringCache &stringCache;
};

// Lowers `arc.dump_file` to a call of the runtime library, passing the file
// name as a global string constant.
struct DumpFileOpLowering : public OpConversionPattern<arc::DumpFileOp> {
  DumpFileOpLowering(const TypeConverter &typeConverter, MLIRContext *context,
                     StringCache &stringCache)
      : OpConversionPattern(typeConverter, context), stringCache(stringCache) {}

  LogicalResult
  matchAndRewrite(arc::DumpFileOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto moduleOp = op->getParentOfType<ModuleOp>();
    auto ptrType = LLVM::LLVMPointerType::get(rewriter.getContext());
    auto func = LLVM::lookupOrCreateFn(
        rewriter, moduleOp, runtime::APICallbacks::symNameDumpFile,
        {ptrType, ptrType}, LLVM::LLVMVoidType::get(rewriter.getContext()));
    if (failed(func))
      return failure();
    Value fileName = stringCache.getOrCreate(rewriter, op.getFilename());
    rewriter.replaceOpWithNewOp<LLVM::CallOp>(
        op, *func, ValueRange{adaptor.getArcContext(), fileName});
    return success();
  }

  StringCache &stringCache;
};

// Lowers `sim.plusargs.test` to a call of the runtime library.
struct PlusArgsTestOpLowering
    : public OpConversionPattern<sim::PlusArgsTestOp> {
  PlusArgsTestOpLowering(const TypeConverter &typeConverter,
                         MLIRContext *context, StringCache &stringCache)
      : OpConversionPattern(typeConverter, context), stringCache(stringCache) {}

  LogicalResult
  matchAndRewrite(sim::PlusArgsTestOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto moduleOp = op->getParentOfType<ModuleOp>();
    auto ptrType = LLVM::LLVMPointerType::get(rewriter.getContext());
    auto i8Type = rewriter.getI8Type();
    auto func = LLVM::lookupOrCreateFn(
        rewriter, moduleOp, runtime::APICallbacks::symNameTestPlusArgs,
        {ptrType}, i8Type);
    if (failed(func))
      return failure();
    Value prefix = stringCache.getOrCreate(rewriter, op.getFormatString());
    auto call = LLVM::CallOp::create(rewriter, loc, *func, ValueRange{prefix});
    auto zero = LLVM::ConstantOp::create(rewriter, loc, i8Type,
                                         rewriter.getI8IntegerAttr(0));
    rewriter.replaceOpWithNewOp<LLVM::ICmpOp>(op, LLVM::ICmpPredicate::ne,
                                              call.getResult(), zero);
    return success();
  }

  StringCache &stringCache;
};

// Lowers `sim.plusargs.value` to a call of the runtime library, which writes
// the parsed value to a stack slot if a matching plusarg is found.
struct PlusArgsValueOpLowering
    : public OpConversionPattern<sim::PlusArgsValueOp> {
  PlusArgsValueOpLowering(const TypeConverter &typeConverter,
                          MLIRContext *context, StringCache &stringCache)
      : OpConversionPattern(typeConverter, context), stringCache(stringCache) {}

  LogicalResult
  matchAndRewrite(sim::PlusArgsValueOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto moduleOp = op->getParentOfType<ModuleOp>();
    auto ptrType = LLVM::LLVMPointerType::get(rewriter.getContext());
    auto i8Type = rewriter.getI8Type();
    auto i32Type = rewriter.getI32Type();
    Value format = stringCache.getOrCreate(rewriter, op.getFormatString());
    auto zero = LLVM::ConstantOp::create(rewriter, loc, i8Type,
                                         rewriter.getI8IntegerAttr(0));

    // Dynamic strings are returned through a pointer-sized stack slot.
    if (isa<sim::DynamicStringType>(op.getResult().getType())) {
      auto func = LLVM::lookupOrCreateFn(
          rewriter, moduleOp, runtime::APICallbacks::symNameValuePlusArgsString,
          {ptrType, ptrType}, i8Type);
      if (failed(func))
        return failure();
      auto one = LLVM::ConstantOp::create(rewriter, loc, i32Type,
                                          rewriter.getI32IntegerAttr(1));
      auto slot = LLVM::AllocaOp::create(rewriter, loc, ptrType, ptrType, one);
      auto null = LLVM::ZeroOp::create(rewriter, loc, ptrType);
      LLVM::StoreOp::create(rewriter, loc, null, slot);
      auto call =
          LLVM::CallOp::create(rewriter, loc, *func, ValueRange{format, slot});
      Value found = LLVM::ICmpOp::create(rewriter, loc, LLVM::ICmpPredicate::ne,
                                         call.getResult(), zero);
      Value value = LLVM::LoadOp::create(rewriter, loc, ptrType, slot);
      rewriter.replaceOp(op, {found, value});
      return success();
    }

    auto resultType = dyn_cast<IntegerType>(op.getResult().getType());
    if (!resultType)
      return rewriter.notifyMatchFailure(op, "unsupported result type");
    auto func = LLVM::lookupOrCreateFn(
        rewriter, moduleOp, runtime::APICallbacks::symNameValuePlusArgs,
        {ptrType, ptrType, i32Type}, i8Type);
    if (failed(func))
      return failure();

    // Allocate zero-initialized storage for the parsed value.
    unsigned numBits = resultType.getWidth();
    auto numWords = std::max<int64_t>(llvm::divideCeil(numBits, 64), 1);
    auto wordsType = rewriter.getIntegerType(numWords * 64);
    auto one = LLVM::ConstantOp::create(rewriter, loc, i32Type,
                                        rewriter.getI32IntegerAttr(1));
    auto slot = LLVM::AllocaOp::create(rewriter, loc, ptrType, wordsType, one);
    auto zeroWords = LLVM::ConstantOp::create(
        rewriter, loc, wordsType, rewriter.getIntegerAttr(wordsType, 0));
    LLVM::StoreOp::create(rewriter, loc, zeroWords, slot);

    // Call the runtime and read back the parsed value.
    auto bits = LLVM::ConstantOp::create(rewriter, loc, i32Type,
                                         rewriter.getI32IntegerAttr(numBits));
    auto call = LLVM::CallOp::create(rewriter, loc, *func,
                                     ValueRange{format, slot, bits});
    Value found = LLVM::ICmpOp::create(rewriter, loc, LLVM::ICmpPredicate::ne,
                                       call.getResult(), zero);
    Value value = LLVM::LoadOp::create(rewriter, loc, wordsType, slot);
    if (numBits != wordsType.getWidth())
      value = LLVM::TruncOp::create(rewriter, loc, resultType, value);
    rewriter.replaceOp(op, {found, value});
    return success();
  }

  StringCache &stringCache;
};

// Lowers `sim.string.literal` to the address of a global string constant.
struct StringConstantOpLowering
    : public OpConversionPattern<sim::StringConstantOp> {
  StringConstantOpLowering(const TypeConverter &typeConverter,
                           MLIRContext *context, StringCache &stringCache)
      : OpConversionPattern(typeConverter, context), stringCache(stringCache) {}

  LogicalResult
  matchAndRewrite(sim::StringConstantOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOp(op, stringCache.getOrCreate(rewriter, op.getLiteral()));
    return success();
  }

  StringCache &stringCache;
};

// Lowers unclocked `sim.func.dpi.call` ops, such as those in processes, to a
// call of the function implementing the DPI function.
struct DPICallOpLowering : public OpConversionPattern<sim::DPICallOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(sim::DPICallOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (op.getClock() || op.getEnable())
      return rewriter.notifyMatchFailure(op, "clocked or enabled DPI call");
    SmallVector<Type> resultTypes;
    if (failed(
            getTypeConverter()->convertTypes(op.getResultTypes(), resultTypes)))
      return failure();
    if (resultTypes.size() > 1)
      return rewriter.notifyMatchFailure(op, "multiple results");
    rewriter.replaceOpWithNewOp<LLVM::CallOp>(op, resultTypes, op.getCallee(),
                                              adaptor.getInputs());
    return success();
  }
};

// Lowers `sim.string.format_to_string` to a call of the runtime library, which
// formats the arguments into a new string.
struct FormatToStringOpLowering
    : public OpConversionPattern<sim::FormatToStringOp> {
  FormatToStringOpLowering(const TypeConverter &typeConverter,
                           MLIRContext *context, StringCache &stringCache)
      : OpConversionPattern(typeConverter, context), stringCache(stringCache) {}

  LogicalResult
  matchAndRewrite(sim::FormatToStringOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto formatInfo =
        foldFormatString(rewriter, op.getFmtstring(), stringCache);
    if (failed(formatInfo))
      return rewriter.notifyMatchFailure(op, "unsupported format string");
    formatInfo->descriptors.push_back(FmtDescriptor());
    auto result =
        emitFmtCall(rewriter, op.getLoc(), stringCache, formatInfo->descriptors,
                    formatInfo->args, {}, /*toString=*/true);
    if (failed(result))
      return failure();
    rewriter.replaceOp(op, result->getResults());
    return success();
  }

  StringCache &stringCache;
};

// Lowers `sim.string.concat` to a sequence of calls of the runtime library,
// each concatenating two strings.
struct StringConcatOpLowering
    : public OpConversionPattern<sim::StringConcatOp> {
  StringConcatOpLowering(const TypeConverter &typeConverter,
                         MLIRContext *context, StringCache &stringCache)
      : OpConversionPattern(typeConverter, context), stringCache(stringCache) {}

  LogicalResult
  matchAndRewrite(sim::StringConcatOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto inputs = adaptor.getInputs();
    if (inputs.empty()) {
      rewriter.replaceOp(op, stringCache.getOrCreate(rewriter, ""));
      return success();
    }
    auto ptrType = LLVM::LLVMPointerType::get(rewriter.getContext());
    auto func =
        LLVM::lookupOrCreateFn(rewriter, op->getParentOfType<ModuleOp>(),
                               runtime::APICallbacks::symNameStringConcat,
                               {ptrType, ptrType}, ptrType);
    if (failed(func))
      return failure();
    Value result = inputs.front();
    for (auto input : inputs.drop_front())
      result = LLVM::CallOp::create(rewriter, op.getLoc(), *func,
                                    ValueRange{result, input})
                   .getResult();
    rewriter.replaceOp(op, result);
    return success();
  }

  StringCache &stringCache;
};

// Lowers `sim.string.cmp` to a call of the runtime library comparing the two
// strings, followed by a comparison of the result against zero.
struct StringCmpOpLowering : public OpConversionPattern<sim::StringCmpOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(sim::StringCmpOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto ptrType = LLVM::LLVMPointerType::get(rewriter.getContext());
    auto i32Type = rewriter.getI32Type();
    auto func =
        LLVM::lookupOrCreateFn(rewriter, op->getParentOfType<ModuleOp>(),
                               runtime::APICallbacks::symNameStringCompare,
                               {ptrType, ptrType}, i32Type);
    if (failed(func))
      return failure();
    auto call =
        LLVM::CallOp::create(rewriter, op.getLoc(), *func,
                             ValueRange{adaptor.getLhs(), adaptor.getRhs()});
    auto zero = LLVM::ConstantOp::create(rewriter, op.getLoc(), i32Type,
                                         rewriter.getI32IntegerAttr(0));
    LLVM::ICmpPredicate predicate;
    switch (op.getPredicate()) {
    case sim::StringCmpPredicate::eq:
      predicate = LLVM::ICmpPredicate::eq;
      break;
    case sim::StringCmpPredicate::ne:
      predicate = LLVM::ICmpPredicate::ne;
      break;
    case sim::StringCmpPredicate::lt:
      predicate = LLVM::ICmpPredicate::slt;
      break;
    case sim::StringCmpPredicate::le:
      predicate = LLVM::ICmpPredicate::sle;
      break;
    case sim::StringCmpPredicate::gt:
      predicate = LLVM::ICmpPredicate::sgt;
      break;
    case sim::StringCmpPredicate::ge:
      predicate = LLVM::ICmpPredicate::sge;
      break;
    }
    rewriter.replaceOpWithNewOp<LLVM::ICmpOp>(op, predicate, call.getResult(),
                                              zero);
    return success();
  }
};

// Lowers `sim.string.int_to_string` to a call of the runtime library, passing
// the integer through a stack slot.
struct IntToStringOpLowering : public OpConversionPattern<sim::IntToStringOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(sim::IntToStringOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto ptrType = LLVM::LLVMPointerType::get(rewriter.getContext());
    auto i32Type = rewriter.getI32Type();
    auto func =
        LLVM::lookupOrCreateFn(rewriter, op->getParentOfType<ModuleOp>(),
                               runtime::APICallbacks::symNameStringFromInt,
                               {ptrType, i32Type}, ptrType);
    if (failed(func))
      return failure();
    auto numBits = op.getInput().getType().getIntOrFloatBitWidth();
    Value slot = reg2mem(rewriter, loc, adaptor.getInput());
    auto bits = LLVM::ConstantOp::create(rewriter, loc, i32Type,
                                         rewriter.getI32IntegerAttr(numBits));
    auto call =
        LLVM::CallOp::create(rewriter, loc, *func, ValueRange{slot, bits});
    LLVM::LifetimeEndOp::create(rewriter, loc, slot);
    rewriter.replaceOp(op, call.getResults());
    return success();
  }
};

// Lowers `sim.string.string_to_int` to a call of the runtime library, which
// writes the integer to a stack slot.
struct StringToIntOpLowering : public OpConversionPattern<sim::StringToIntOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(sim::StringToIntOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto resultType = op.getResult().getType();
    auto ptrType = LLVM::LLVMPointerType::get(rewriter.getContext());
    auto i32Type = rewriter.getI32Type();
    auto func = LLVM::lookupOrCreateFn(
        rewriter, op->getParentOfType<ModuleOp>(),
        runtime::APICallbacks::symNameStringToInt, {ptrType, ptrType, i32Type},
        LLVM::LLVMVoidType::get(rewriter.getContext()));
    if (failed(func))
      return failure();
    unsigned numBits = resultType.getWidth();
    auto numWords = std::max<int64_t>(llvm::divideCeil(numBits, 64), 1);
    auto wordsType = rewriter.getIntegerType(numWords * 64);
    auto one = LLVM::ConstantOp::create(rewriter, loc, i32Type,
                                        rewriter.getI32IntegerAttr(1));
    auto slot = LLVM::AllocaOp::create(rewriter, loc, ptrType, wordsType, one);
    auto bits = LLVM::ConstantOp::create(rewriter, loc, i32Type,
                                         rewriter.getI32IntegerAttr(numBits));
    LLVM::CallOp::create(rewriter, loc, *func,
                         ValueRange{adaptor.getInput(), slot, bits});
    Value value = LLVM::LoadOp::create(rewriter, loc, wordsType, slot);
    if (numBits != wordsType.getWidth())
      value = LLVM::TruncOp::create(rewriter, loc, resultType, value);
    rewriter.replaceOp(op, value);
    return success();
  }
};

// Lowers `sim.string.substr` to a call of the runtime library. A missing end
// index selects the remainder of the string.
struct StringSubstrOpLowering
    : public OpConversionPattern<sim::StringSubstrOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(sim::StringSubstrOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto ptrType = LLVM::LLVMPointerType::get(rewriter.getContext());
    auto i32Type = rewriter.getI32Type();
    auto func =
        LLVM::lookupOrCreateFn(rewriter, op->getParentOfType<ModuleOp>(),
                               runtime::APICallbacks::symNameStringSubstr,
                               {ptrType, i32Type, i32Type}, ptrType);
    if (failed(func))
      return failure();
    Value end = adaptor.getEnd();
    if (!end)
      end = LLVM::ConstantOp::create(
          rewriter, op.getLoc(), i32Type,
          rewriter.getI32IntegerAttr(std::numeric_limits<int32_t>::max()));
    rewriter.replaceOpWithNewOp<LLVM::CallOp>(
        op, *func, ValueRange{adaptor.getStr(), adaptor.getStart(), end});
    return success();
  }
};

// Lowers `sim.string.toupper` and `sim.string.tolower` to a call of the runtime
// library.
template <typename SourceOp, bool upper>
struct StringChangeCaseOpLowering : public OpConversionPattern<SourceOp> {
  using OpConversionPattern<SourceOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(SourceOp op, typename SourceOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto ptrType = LLVM::LLVMPointerType::get(rewriter.getContext());
    auto i8Type = rewriter.getI8Type();
    auto func = LLVM::lookupOrCreateFn(
        rewriter, op->template getParentOfType<ModuleOp>(),
        runtime::APICallbacks::symNameStringChangeCase, {ptrType, i8Type},
        ptrType);
    if (failed(func))
      return failure();
    auto flag = LLVM::ConstantOp::create(rewriter, op.getLoc(), i8Type,
                                         rewriter.getI8IntegerAttr(upper));
    rewriter.replaceOpWithNewOp<LLVM::CallOp>(
        op, *func, ValueRange{adaptor.getInput(), flag});
    return success();
  }
};
} // namespace

/// Emit a call of the runtime library loading the words of a memory of
/// `numElements` integers of type `elementType`, located at `memory`, from a
/// file.
static LogicalResult
emitReadMemCall(ConversionPatternRewriter &rewriter, Operation *op,
                const TypeConverter *typeConverter, Value filename,
                Value memory, IntegerType elementType, uint64_t numElements,
                bool isBinary, bool descending, int64_t lowAddress,
                Value startAddr, Value finishAddr,
                StringRef symbolName = runtime::APICallbacks::symNameReadMem) {
  auto loc = op->getLoc();
  auto *context = rewriter.getContext();
  auto ptrType = LLVM::LLVMPointerType::get(context);
  auto i8Type = rewriter.getI8Type();
  auto i32Type = rewriter.getI32Type();
  auto i64Type = rewriter.getI64Type();
  auto func = LLVM::lookupOrCreateFn(
      rewriter, op->getParentOfType<ModuleOp>(), symbolName,
      {ptrType, ptrType, i64Type, i32Type, i32Type, i8Type, i8Type, i64Type,
       i64Type, i64Type},
      LLVM::LLVMVoidType::get(context));
  if (failed(func))
    return failure();

  // Compute the distance between consecutive words.
  auto llvmArrayType = LLVM::LLVMArrayType::get(
      typeConverter->convertType(elementType), numElements);
  auto secondWord = LLVM::GEPOp::create(rewriter, loc, ptrType, llvmArrayType,
                                        memory, ArrayRef<LLVM::GEPArg>{0, 1});
  Value stride = LLVM::SubOp::create(
      rewriter, loc,
      LLVM::PtrToIntOp::create(rewriter, loc, i64Type, secondWord),
      LLVM::PtrToIntOp::create(rewriter, loc, i64Type, memory));
  stride = LLVM::TruncOp::create(rewriter, loc, i32Type, stride);

  // Call the runtime library.
  auto constI64 = [&](int64_t value) -> Value {
    return LLVM::ConstantOp::create(rewriter, loc, i64Type,
                                    rewriter.getI64IntegerAttr(value));
  };
  auto constI32 = [&](int32_t value) -> Value {
    return LLVM::ConstantOp::create(rewriter, loc, i32Type,
                                    rewriter.getI32IntegerAttr(value));
  };
  auto constI8 = [&](int8_t value) -> Value {
    return LLVM::ConstantOp::create(rewriter, loc, i8Type,
                                    rewriter.getI8IntegerAttr(value));
  };
  auto address = [&](Value addr) -> Value {
    if (!addr)
      return constI64(-1);
    return LLVM::SExtOp::create(rewriter, loc, i64Type, addr);
  };
  SmallVector<Value> args{filename,
                          memory,
                          constI64(numElements),
                          constI32(elementType.getWidth()),
                          stride,
                          constI8(isBinary),
                          constI8(descending),
                          constI64(lowAddress),
                          address(startAddr),
                          address(finishAddr)};
  LLVM::CallOp::create(rewriter, loc, *func, args);
  return success();
}

//===----------------------------------------------------------------------===//
// Queue Lowering
//===----------------------------------------------------------------------===//

// Queues are pointers to immutable lists managed by the runtime library, with
// null as the empty queue. Elements are passed through stack slots holding
// their in-memory representation. See `Queues.cpp` in the runtime library.

namespace {
/// Helpers shared by the queue lowerings.
template <typename OpTy>
struct QueueLowering : public OpConversionPattern<OpTy> {
  using OpConversionPattern<OpTy>::OpConversionPattern;
  using OpAdaptor = typename OpConversionPattern<OpTy>::OpAdaptor;

  Type ptrType() const {
    return LLVM::LLVMPointerType::get(this->getContext());
  }
  Type i32Type() const { return IntegerType::get(this->getContext(), 32); }
  Type i8Type() const { return IntegerType::get(this->getContext(), 8); }

  FailureOr<LLVM::LLVMFuncOp> getFunc(OpBuilder &builder, Operation *op,
                                      StringRef name, ArrayRef<Type> argTypes,
                                      Type resultType) const {
    return LLVM::lookupOrCreateFn(builder, op->getParentOfType<ModuleOp>(),
                                  name, argTypes, resultType);
  }

  Value constInt(OpBuilder &builder, Location loc, Type type,
                 int64_t value) const {
    return LLVM::ConstantOp::create(builder, loc, type,
                                    builder.getIntegerAttr(type, value));
  }

  /// Allocate a stack slot for an element of the given IR type, and return the
  /// slot and its size in bytes.
  std::pair<Value, Value> allocElement(OpBuilder &builder, Location loc,
                                       Type type) const {
    auto llvmType = this->getTypeConverter()->convertType(type);
    auto slot = LLVM::AllocaOp::create(builder, loc, ptrType(), llvmType,
                                       constInt(builder, loc, i32Type(), 1));
    auto null = LLVM::ZeroOp::create(builder, loc, ptrType());
    auto end = LLVM::GEPOp::create(builder, loc, ptrType(), llvmType, null,
                                   ArrayRef<LLVM::GEPArg>{1});
    Value size = LLVM::PtrToIntOp::create(builder, loc, i32Type(), end);
    return {slot, size};
  }
};

struct QueueEmptyOpLowering : public QueueLowering<sim::QueueEmptyOp> {
  using QueueLowering::QueueLowering;
  LogicalResult
  matchAndRewrite(sim::QueueEmptyOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<LLVM::ZeroOp>(op, ptrType());
    return success();
  }
};

struct QueueSizeOpLowering : public QueueLowering<sim::QueueSizeOp> {
  using QueueLowering::QueueLowering;
  LogicalResult
  matchAndRewrite(sim::QueueSizeOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto func = getFunc(rewriter, op, runtime::APICallbacks::symNameQueueSize,
                        {ptrType()}, rewriter.getI64Type());
    if (failed(func))
      return failure();
    rewriter.replaceOpWithNewOp<LLVM::CallOp>(op, *func,
                                              ValueRange{adaptor.getQueue()});
    return success();
  }
};

template <typename OpTy, bool front>
struct QueuePushOpLowering : public QueueLowering<OpTy> {
  using QueueLowering<OpTy>::QueueLowering;
  using OpAdaptor = typename QueueLowering<OpTy>::OpAdaptor;
  LogicalResult
  matchAndRewrite(OpTy op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto ptr = this->ptrType();
    auto func =
        this->getFunc(rewriter, op, runtime::APICallbacks::symNameQueuePush,
                      {ptr, ptr, this->i32Type(), this->i8Type()}, ptr);
    if (failed(func))
      return failure();
    auto [slot, size] =
        this->allocElement(rewriter, loc, op.getElement().getType());
    LLVM::StoreOp::create(rewriter, loc, adaptor.getElement(), slot);
    rewriter.replaceOpWithNewOp<LLVM::CallOp>(
        op, *func,
        ValueRange{adaptor.getQueue(), slot, size,
                   this->constInt(rewriter, loc, this->i8Type(), front)});
    return success();
  }
};

template <typename OpTy, bool front>
struct QueuePopOpLowering : public QueueLowering<OpTy> {
  using QueueLowering<OpTy>::QueueLowering;
  using OpAdaptor = typename QueueLowering<OpTy>::OpAdaptor;
  LogicalResult
  matchAndRewrite(OpTy op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto ptr = this->ptrType();
    auto func =
        this->getFunc(rewriter, op, runtime::APICallbacks::symNameQueuePop,
                      {ptr, ptr, this->i32Type(), this->i8Type()}, ptr);
    if (failed(func))
      return failure();
    auto elementType = op.getPopped().getType();
    auto [slot, size] = this->allocElement(rewriter, loc, elementType);
    auto call = LLVM::CallOp::create(
        rewriter, loc, *func,
        ValueRange{adaptor.getQueue(), slot, size,
                   this->constInt(rewriter, loc, this->i8Type(), front)});
    Value element = LLVM::LoadOp::create(
        rewriter, loc, this->getTypeConverter()->convertType(elementType),
        slot);
    rewriter.replaceOp(op, {call.getResult(), element});
    return success();
  }
};

struct QueueGetOpLowering : public QueueLowering<sim::QueueGetOp> {
  using QueueLowering::QueueLowering;
  LogicalResult
  matchAndRewrite(sim::QueueGetOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto ptr = ptrType();
    auto func = getFunc(rewriter, op, runtime::APICallbacks::symNameQueueGet,
                        {ptr, i32Type(), ptr, i32Type()},
                        LLVM::LLVMVoidType::get(getContext()));
    if (failed(func))
      return failure();
    auto [slot, size] = allocElement(rewriter, loc, op.getType());
    LLVM::CallOp::create(
        rewriter, loc, *func,
        ValueRange{adaptor.getQueue(), adaptor.getIndex(), slot, size});
    rewriter.replaceOpWithNewOp<LLVM::LoadOp>(
        op, getTypeConverter()->convertType(op.getType()), slot);
    return success();
  }
};

template <typename OpTy>
struct QueueSetOpLowering : public QueueLowering<OpTy> {
  QueueSetOpLowering(const TypeConverter &converter, MLIRContext *context,
                     StringRef symbolName)
      : QueueLowering<OpTy>(converter, context), symbolName(symbolName) {}
  using OpAdaptor = typename QueueLowering<OpTy>::OpAdaptor;
  LogicalResult
  matchAndRewrite(OpTy op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto ptr = this->ptrType();
    auto func =
        this->getFunc(rewriter, op, symbolName,
                      {ptr, this->i32Type(), ptr, this->i32Type()}, ptr);
    if (failed(func))
      return failure();
    auto [slot, size] =
        this->allocElement(rewriter, loc, op.getItem().getType());
    LLVM::StoreOp::create(rewriter, loc, adaptor.getItem(), slot);
    rewriter.replaceOpWithNewOp<LLVM::CallOp>(
        op, *func,
        ValueRange{adaptor.getQueue(), adaptor.getIndex(), slot, size});
    return success();
  }
  StringRef symbolName;
};

struct QueueDeleteOpLowering : public QueueLowering<sim::QueueDeleteOp> {
  using QueueLowering::QueueLowering;
  LogicalResult
  matchAndRewrite(sim::QueueDeleteOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto ptr = ptrType();
    auto func = getFunc(rewriter, op, runtime::APICallbacks::symNameQueueDelete,
                        {ptr, i32Type()}, ptr);
    if (failed(func))
      return failure();
    rewriter.replaceOpWithNewOp<LLVM::CallOp>(
        op, *func, ValueRange{adaptor.getQueue(), adaptor.getIndex()});
    return success();
  }
};

/// Limit a queue to the bound of its type. A bound of N allows N + 1 elements;
/// a bound of 0 means the queue is unbounded.
template <typename OpTy>
static Value truncateQueue(const QueueLowering<OpTy> &lowering,
                           OpBuilder &builder, Operation *op, Value queue,
                           sim::QueueType type) {
  if (type.getBound() == 0)
    return queue;
  auto func = lowering.getFunc(
      builder, op, runtime::APICallbacks::symNameQueueTruncate,
      {lowering.ptrType(), lowering.i32Type()}, lowering.ptrType());
  if (failed(func))
    return {};
  auto maxSize = lowering.constInt(builder, op->getLoc(), lowering.i32Type(),
                                   type.getBound() + 1);
  return LLVM::CallOp::create(builder, op->getLoc(), *func,
                              ValueRange{queue, maxSize})
      .getResult();
}

struct QueueSliceOpLowering : public QueueLowering<sim::QueueSliceOp> {
  using QueueLowering::QueueLowering;
  LogicalResult
  matchAndRewrite(sim::QueueSliceOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto ptr = ptrType();
    auto func = getFunc(rewriter, op, runtime::APICallbacks::symNameQueueSlice,
                        {ptr, i32Type(), i32Type(), i32Type()}, ptr);
    if (failed(func))
      return failure();
    auto elementType = cast<sim::QueueType>(op.getType()).getElementType();
    auto [slot, size] = allocElement(rewriter, loc, elementType);
    (void)slot;
    rewriter.replaceOpWithNewOp<LLVM::CallOp>(
        op, *func,
        ValueRange{adaptor.getQueue(), adaptor.getLowIdx(),
                   adaptor.getHighIdx(), size});
    return success();
  }
};

struct QueueConcatOpLowering : public QueueLowering<sim::QueueConcatOp> {
  using QueueLowering::QueueLowering;
  LogicalResult
  matchAndRewrite(sim::QueueConcatOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto ptr = ptrType();
    auto func = getFunc(rewriter, op, runtime::APICallbacks::symNameQueueConcat,
                        {ptr, ptr}, ptr);
    if (failed(func))
      return failure();
    Value result;
    for (auto input : adaptor.getInputs())
      result = result ? LLVM::CallOp::create(rewriter, loc, *func,
                                             ValueRange{result, input})
                            .getResult()
                      : input;
    if (!result)
      result = LLVM::ZeroOp::create(rewriter, loc, ptr);
    result = truncateQueue(*this, rewriter, op, result,
                           cast<sim::QueueType>(op.getType()));
    if (!result)
      return failure();
    rewriter.replaceOp(op, result);
    return success();
  }
};

struct QueueResizeOpLowering : public QueueLowering<sim::QueueResizeOp> {
  using QueueLowering::QueueLowering;
  LogicalResult
  matchAndRewrite(sim::QueueResizeOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto result = truncateQueue(*this, rewriter, op, adaptor.getInput(),
                                cast<sim::QueueType>(op.getType()));
    if (!result)
      return failure();
    rewriter.replaceOp(op, result);
    return success();
  }
};

/// The elements of the array are added to the queue from the highest index to
/// the lowest, which is the order of the elements in an unpacked array.
struct QueueFromArrayOpLowering : public QueueLowering<sim::QueueFromArrayOp> {
  using QueueLowering::QueueLowering;
  LogicalResult
  matchAndRewrite(sim::QueueFromArrayOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto ptr = ptrType();
    auto func =
        getFunc(rewriter, op, runtime::APICallbacks::symNameQueueFromArray,
                {ptr, i32Type(), i32Type()}, ptr);
    if (failed(func))
      return failure();
    auto arrayType = cast<hw::ArrayType>(op.getInput().getType());
    auto [slot, arraySize] = allocElement(rewriter, loc, arrayType);
    (void)arraySize;
    LLVM::StoreOp::create(rewriter, loc, adaptor.getInput(), slot);
    auto elementSize =
        allocElement(rewriter, loc, arrayType.getElementType()).second;
    auto count = constInt(rewriter, loc, i32Type(), arrayType.getNumElements());
    Value result = LLVM::CallOp::create(rewriter, loc, *func,
                                        ValueRange{slot, count, elementSize})
                       .getResult();
    result = truncateQueue(*this, rewriter, op, result,
                           cast<sim::QueueType>(op.getType()));
    if (!result)
      return failure();
    rewriter.replaceOp(op, result);
    return success();
  }
};

struct QueueCmpOpLowering : public QueueLowering<sim::QueueCmpOp> {
  using QueueLowering::QueueLowering;
  LogicalResult
  matchAndRewrite(sim::QueueCmpOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto ptr = ptrType();
    auto func = getFunc(rewriter, op, runtime::APICallbacks::symNameQueueEqual,
                        {ptr, ptr}, i8Type());
    if (failed(func))
      return failure();
    auto call = LLVM::CallOp::create(
        rewriter, loc, *func, ValueRange{adaptor.getLhs(), adaptor.getRhs()});
    auto pred = op.getPredicate() == sim::UArrayCmpPredicate::eq
                    ? LLVM::ICmpPredicate::ne
                    : LLVM::ICmpPredicate::eq;
    rewriter.replaceOpWithNewOp<LLVM::ICmpOp>(
        op, pred, call.getResult(), constInt(rewriter, loc, i8Type(), 0));
    return success();
  }
};
} // namespace

//===----------------------------------------------------------------------===//
// Associative Array Lowering
//===----------------------------------------------------------------------===//

// Associative arrays are pointers to runtime-managed handles. Their keys and
// values are integers passed to the runtime through stack slots of 64-bit
// words. See `AssocArrays.cpp` in the runtime library.

namespace {
/// Helpers shared by the associative array lowerings.
struct AssocArrayLoweringBase {
  static unsigned getNumBits(Type type) {
    return cast<IntegerType>(type).getWidth();
  }

  /// Store an integer into a fresh stack slot of 64-bit words.
  static Value toSlot(ConversionPatternRewriter &rewriter, Location loc,
                      Value value) {
    auto type = cast<IntegerType>(value.getType());
    auto slot = allocSlot(rewriter, loc, type);
    if (type.getWidth() == 0) {
      LLVM::StoreOp::create(
          rewriter, loc,
          LLVM::ConstantOp::create(rewriter, loc, rewriter.getI64Type(),
                                   rewriter.getI64IntegerAttr(0)),
          slot);
      return slot;
    }
    auto wordsType =
        rewriter.getIntegerType(llvm::divideCeil(type.getWidth(), 64) * 64);
    if (wordsType != type)
      value = LLVM::ZExtOp::create(rewriter, loc, wordsType, value);
    LLVM::StoreOp::create(rewriter, loc, value, slot);
    return slot;
  }

  /// Allocate a stack slot of 64-bit words for an integer of the given type.
  /// The slot is allocated in the entry block of the function, such that
  /// operations in loops do not grow the stack.
  static Value allocSlot(ConversionPatternRewriter &rewriter, Location loc,
                         Type type) {
    auto numBits = std::max(getNumBits(type), 1u);
    auto wordsType =
        rewriter.getIntegerType(llvm::divideCeil(numBits, 64) * 64);
    auto ptrType = LLVM::LLVMPointerType::get(rewriter.getContext());
    OpBuilder::InsertionGuard guard(rewriter);
    auto *parentOp = rewriter.getInsertionBlock()->getParentOp();
    auto funcOp = dyn_cast<FunctionOpInterface>(parentOp);
    if (!funcOp)
      funcOp = parentOp->getParentOfType<FunctionOpInterface>();
    if (funcOp && !funcOp.getFunctionBody().empty())
      rewriter.setInsertionPointToStart(&funcOp.getFunctionBody().front());
    auto one = LLVM::ConstantOp::create(rewriter, loc, rewriter.getI32Type(),
                                        rewriter.getI32IntegerAttr(1));
    return LLVM::AllocaOp::create(rewriter, loc, ptrType, wordsType, one);
  }

  /// Load an integer of the given type from a stack slot of 64-bit words.
  static Value fromSlot(ConversionPatternRewriter &rewriter, Location loc,
                        Value slot, Type type) {
    auto numBits = getNumBits(type);
    if (numBits == 0)
      return LLVM::ConstantOp::create(rewriter, loc, type,
                                      rewriter.getIntegerAttr(type, 0));
    auto wordsType =
        rewriter.getIntegerType(llvm::divideCeil(numBits, 64) * 64);
    Value value = LLVM::LoadOp::create(rewriter, loc, wordsType, slot);
    if (numBits != wordsType.getWidth())
      value = LLVM::TruncOp::create(rewriter, loc, type, value);
    return value;
  }

  static Value constI32(ConversionPatternRewriter &rewriter, Location loc,
                        unsigned value) {
    return LLVM::ConstantOp::create(rewriter, loc, rewriter.getI32Type(),
                                    rewriter.getI32IntegerAttr(value));
  }

  static FailureOr<LLVM::LLVMFuncOp>
  getFunc(ConversionPatternRewriter &rewriter, Operation *op, StringRef name,
          ArrayRef<Type> argTypes, Type resultType) {
    return LLVM::lookupOrCreateFn(rewriter, op->getParentOfType<ModuleOp>(),
                                  name, argTypes, resultType);
  }
};
} // namespace

namespace {
struct AssocArrayEmptyOpLowering
    : public OpConversionPattern<sim::AssocArrayEmptyOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(sim::AssocArrayEmptyOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<LLVM::ZeroOp>(
        op, LLVM::LLVMPointerType::get(rewriter.getContext()));
    return success();
  }
};

struct AssocArrayGetOpLowering
    : public OpConversionPattern<sim::AssocArrayGetOp>,
      AssocArrayLoweringBase {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(sim::AssocArrayGetOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto ptrType = LLVM::LLVMPointerType::get(rewriter.getContext());
    auto i32Type = rewriter.getI32Type();
    auto func = getFunc(rewriter, op, runtime::APICallbacks::symNameAssocGet,
                        {ptrType, ptrType, i32Type, ptrType, i32Type},
                        LLVM::LLVMVoidType::get(rewriter.getContext()));
    if (failed(func))
      return failure();
    auto key = toSlot(rewriter, loc, adaptor.getIndex());
    auto value = allocSlot(rewriter, loc, op.getType());
    LLVM::CallOp::create(
        rewriter, loc, *func,
        ValueRange{adaptor.getArray(), key,
                   constI32(rewriter, loc, getNumBits(op.getIndex().getType())),
                   value, constI32(rewriter, loc, getNumBits(op.getType()))});
    rewriter.replaceOp(op, fromSlot(rewriter, loc, value, op.getType()));
    return success();
  }
};

/// Lowers `sim.assoc_array.set` and `sim.assoc_array.set_in_place`.
template <typename OpTy>
struct AssocArraySetOpLowering : public OpConversionPattern<OpTy>,
                                 AssocArrayLoweringBase {
  using OpConversionPattern<OpTy>::OpConversionPattern;
  using OpAdaptor = typename OpConversionPattern<OpTy>::OpAdaptor;
  AssocArraySetOpLowering(const TypeConverter &typeConverter,
                          MLIRContext *context, StringRef funcName)
      : OpConversionPattern<OpTy>(typeConverter, context), funcName(funcName) {}
  LogicalResult
  matchAndRewrite(OpTy op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto ptrType = LLVM::LLVMPointerType::get(rewriter.getContext());
    auto i32Type = rewriter.getI32Type();
    auto func = getFunc(rewriter, op, funcName,
                        {ptrType, ptrType, i32Type, ptrType, i32Type}, ptrType);
    if (failed(func))
      return failure();
    auto key = toSlot(rewriter, loc, adaptor.getIndex());
    auto value = toSlot(rewriter, loc, adaptor.getValue());
    auto call = LLVM::CallOp::create(
        rewriter, loc, *func,
        ValueRange{
            adaptor.getArray(), key,
            constI32(rewriter, loc, getNumBits(op.getIndex().getType())), value,
            constI32(rewriter, loc, getNumBits(op.getValue().getType()))});
    rewriter.replaceOp(op, call.getResults());
    return success();
  }
  StringRef funcName;
};

struct AssocArrayDeleteOpLowering
    : public OpConversionPattern<sim::AssocArrayDeleteOp>,
      AssocArrayLoweringBase {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(sim::AssocArrayDeleteOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto ptrType = LLVM::LLVMPointerType::get(rewriter.getContext());
    auto func = getFunc(rewriter, op, runtime::APICallbacks::symNameAssocDelete,
                        {ptrType, ptrType, rewriter.getI32Type()}, ptrType);
    if (failed(func))
      return failure();
    auto key = toSlot(rewriter, loc, adaptor.getIndex());
    auto call = LLVM::CallOp::create(
        rewriter, loc, *func,
        ValueRange{
            adaptor.getArray(), key,
            constI32(rewriter, loc, getNumBits(op.getIndex().getType()))});
    rewriter.replaceOp(op, call.getResults());
    return success();
  }
};

struct AssocArrayExistsOpLowering
    : public OpConversionPattern<sim::AssocArrayExistsOp>,
      AssocArrayLoweringBase {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(sim::AssocArrayExistsOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto ptrType = LLVM::LLVMPointerType::get(rewriter.getContext());
    auto i32Type = rewriter.getI32Type();
    auto func = getFunc(rewriter, op, runtime::APICallbacks::symNameAssocExists,
                        {ptrType, ptrType, i32Type}, i32Type);
    if (failed(func))
      return failure();
    auto key = toSlot(rewriter, loc, adaptor.getIndex());
    auto call = LLVM::CallOp::create(
        rewriter, loc, *func,
        ValueRange{
            adaptor.getArray(), key,
            constI32(rewriter, loc, getNumBits(op.getIndex().getType()))});
    rewriter.replaceOp(op, call.getResults());
    return success();
  }
};

struct AssocArraySizeOpLowering
    : public OpConversionPattern<sim::AssocArraySizeOp>,
      AssocArrayLoweringBase {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(sim::AssocArraySizeOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto ptrType = LLVM::LLVMPointerType::get(rewriter.getContext());
    auto func = getFunc(rewriter, op, runtime::APICallbacks::symNameAssocSize,
                        {ptrType}, rewriter.getI32Type());
    if (failed(func))
      return failure();
    rewriter.replaceOpWithNewOp<LLVM::CallOp>(op, *func,
                                              ValueRange{adaptor.getArray()});
    return success();
  }
};

/// Lowers `sim.assoc_array.first` and `sim.assoc_array.last`.
template <typename OpTy>
struct AssocArrayEndpointOpLowering : public OpConversionPattern<OpTy>,
                                      AssocArrayLoweringBase {
  using OpAdaptor = typename OpConversionPattern<OpTy>::OpAdaptor;
  AssocArrayEndpointOpLowering(const TypeConverter &typeConverter,
                               MLIRContext *context, StringRef funcName)
      : OpConversionPattern<OpTy>(typeConverter, context), funcName(funcName) {}
  LogicalResult
  matchAndRewrite(OpTy op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto ptrType = LLVM::LLVMPointerType::get(rewriter.getContext());
    auto i32Type = rewriter.getI32Type();
    auto func =
        getFunc(rewriter, op, funcName, {ptrType, ptrType, i32Type}, i32Type);
    if (failed(func))
      return failure();
    auto keyType = op.getIndex().getType();
    auto key = allocSlot(rewriter, loc, keyType);
    auto call = LLVM::CallOp::create(
        rewriter, loc, *func,
        ValueRange{adaptor.getArray(), key,
                   constI32(rewriter, loc, getNumBits(keyType))});
    rewriter.replaceOp(
        op, {call.getResult(), fromSlot(rewriter, loc, key, keyType)});
    return success();
  }
  StringRef funcName;
};

/// Lowers `sim.assoc_array.next` and `sim.assoc_array.prev`. The key slot
/// keeps the input key if there is no next or previous key.
template <typename OpTy>
struct AssocArrayStepOpLowering : public OpConversionPattern<OpTy>,
                                  AssocArrayLoweringBase {
  using OpAdaptor = typename OpConversionPattern<OpTy>::OpAdaptor;
  AssocArrayStepOpLowering(const TypeConverter &typeConverter,
                           MLIRContext *context, StringRef funcName)
      : OpConversionPattern<OpTy>(typeConverter, context), funcName(funcName) {}
  LogicalResult
  matchAndRewrite(OpTy op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto ptrType = LLVM::LLVMPointerType::get(rewriter.getContext());
    auto i32Type = rewriter.getI32Type();
    auto func = getFunc(rewriter, op, funcName,
                        {ptrType, ptrType, ptrType, i32Type}, i32Type);
    if (failed(func))
      return failure();
    auto keyType = op.getIndex().getType();
    auto key = toSlot(rewriter, loc, adaptor.getIndex());
    auto call = LLVM::CallOp::create(
        rewriter, loc, *func,
        ValueRange{adaptor.getArray(), key, key,
                   constI32(rewriter, loc, getNumBits(keyType))});
    rewriter.replaceOp(
        op, {call.getResult(), fromSlot(rewriter, loc, key, keyType)});
    return success();
  }
  StringRef funcName;
};

struct AssocArrayCmpOpLowering
    : public OpConversionPattern<sim::AssocArrayCmpOp>,
      AssocArrayLoweringBase {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(sim::AssocArrayCmpOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto ptrType = LLVM::LLVMPointerType::get(rewriter.getContext());
    auto i8Type = rewriter.getI8Type();
    auto func = getFunc(rewriter, op, runtime::APICallbacks::symNameAssocEqual,
                        {ptrType, ptrType}, i8Type);
    if (failed(func))
      return failure();
    auto call = LLVM::CallOp::create(
        rewriter, loc, *func, ValueRange{adaptor.getLhs(), adaptor.getRhs()});
    auto zero = LLVM::ConstantOp::create(rewriter, loc, i8Type,
                                         rewriter.getI8IntegerAttr(0));
    auto predicate = op.getPredicate() == sim::UArrayCmpPredicate::eq
                         ? LLVM::ICmpPredicate::ne
                         : LLVM::ICmpPredicate::eq;
    rewriter.replaceOpWithNewOp<LLVM::ICmpOp>(op, predicate, call.getResult(),
                                              zero);
    return success();
  }
};

struct AssocArrayOwnOpLowering
    : public OpConversionPattern<arc::AssocArrayOwnOp>,
      AssocArrayLoweringBase {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(arc::AssocArrayOwnOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto ptrType = LLVM::LLVMPointerType::get(rewriter.getContext());
    auto func = getFunc(rewriter, op, runtime::APICallbacks::symNameAssocOwn,
                        {ptrType}, ptrType);
    if (failed(func))
      return failure();
    rewriter.replaceOpWithNewOp<LLVM::CallOp>(op, *func,
                                              ValueRange{adaptor.getArray()});
    return success();
  }
};
} // namespace

namespace {
struct AssocArrayIdenticalOpLowering
    : public OpConversionPattern<arc::AssocArrayIdenticalOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(arc::AssocArrayIdenticalOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<LLVM::ICmpOp>(
        op, LLVM::ICmpPredicate::eq, adaptor.getLhs(), adaptor.getRhs());
    return success();
  }
};
} // namespace

namespace {
// Lowers `sim.sv.readmem` to a call of the runtime library, which updates a
// copy of the memory on the stack.
struct SVReadMemOpLowering : public OpConversionPattern<sim::SVReadMemOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(sim::SVReadMemOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    if (auto assocType =
            dyn_cast<sim::AssocArrayType>(op.getMemory().getType()))
      return lowerAssocArray(op, adaptor, rewriter, assocType);
    auto arrayType = dyn_cast<hw::ArrayType>(op.getMemory().getType());
    if (!arrayType || !isa<IntegerType>(arrayType.getElementType()))
      return rewriter.notifyMatchFailure(op, "only arrays of integers");
    if (op.getDimLows().size() != 1 || op.getSliceLeft() || op.getEnumValues())
      return rewriter.notifyMatchFailure(op, "unsupported memory");

    // Spill the memory to the stack.
    auto ptrType = LLVM::LLVMPointerType::get(rewriter.getContext());
    auto llvmArrayType = typeConverter->convertType(arrayType);
    auto one = LLVM::ConstantOp::create(rewriter, loc, rewriter.getI32Type(),
                                        rewriter.getI32IntegerAttr(1));
    auto slot =
        LLVM::AllocaOp::create(rewriter, loc, ptrType, llvmArrayType, one);
    LLVM::StoreOp::create(rewriter, loc, adaptor.getMemory(), slot);
    if (failed(
            emitReadMemCall(rewriter, op, typeConverter, adaptor.getFilename(),
                            slot, cast<IntegerType>(arrayType.getElementType()),
                            arrayType.getNumElements(), op.getIsBinary(),
                            op.getDimDescending()[0], op.getDimLows()[0],
                            adaptor.getStartAddr(), adaptor.getFinishAddr())))
      return failure();
    rewriter.replaceOpWithNewOp<LLVM::LoadOp>(op, llvmArrayType, slot);
    return success();
  }

  /// Load the words of the file into an associative array, keyed by their
  /// addresses.
  LogicalResult lowerAssocArray(sim::SVReadMemOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter,
                                sim::AssocArrayType assocType) const {
    auto loc = op.getLoc();
    auto keyType = dyn_cast<IntegerType>(assocType.getIndexType());
    auto valueType = dyn_cast<IntegerType>(assocType.getElementType());
    if (!keyType || !valueType)
      return rewriter.notifyMatchFailure(op, "only integer keys and values");
    auto ptrType = LLVM::LLVMPointerType::get(rewriter.getContext());
    auto i8Type = rewriter.getI8Type();
    auto i32Type = rewriter.getI32Type();
    auto i64Type = rewriter.getI64Type();
    auto func = LLVM::lookupOrCreateFn(
        rewriter, op->getParentOfType<ModuleOp>(),
        runtime::APICallbacks::symNameAssocReadMem,
        {ptrType, ptrType, i32Type, i32Type, i8Type, i64Type, i64Type},
        ptrType);
    if (failed(func))
      return failure();
    auto toI64 = [&](Value value) -> Value {
      if (!value)
        return LLVM::ConstantOp::create(rewriter, loc, i64Type,
                                        rewriter.getI64IntegerAttr(-1));
      return LLVM::SExtOp::create(rewriter, loc, i64Type, value);
    };
    auto call = LLVM::CallOp::create(
        rewriter, loc, *func,
        ValueRange{adaptor.getMemory(), adaptor.getFilename(),
                   LLVM::ConstantOp::create(
                       rewriter, loc, i32Type,
                       rewriter.getI32IntegerAttr(keyType.getWidth())),
                   LLVM::ConstantOp::create(
                       rewriter, loc, i32Type,
                       rewriter.getI32IntegerAttr(valueType.getWidth())),
                   LLVM::ConstantOp::create(
                       rewriter, loc, i8Type,
                       rewriter.getI8IntegerAttr(op.getIsBinary() ? 1 : 0)),
                   toI64(adaptor.getStartAddr()),
                   toI64(adaptor.getFinishAddr())});
    rewriter.replaceOp(op, call.getResults());
    return success();
  }
};

// Lowers `arc.arrayref.read_memory_file` to a call of the runtime library,
// which updates the array in place.
struct ArrayRefReadMemoryFileOpLowering
    : public OpConversionPattern<arc::ArrayRefReadMemoryFileOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arc::ArrayRefReadMemoryFileOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto arrayType = op.getMemory().getType();
    auto elementType = dyn_cast<IntegerType>(arrayType.getElementType());
    if (!elementType)
      return rewriter.notifyMatchFailure(op, "only arrays of integers");
    if (failed(emitReadMemCall(
            rewriter, op, typeConverter, adaptor.getFilename(),
            adaptor.getMemory(), elementType, arrayType.getNumElements(),
            op.getIsBinary(), op.getDescending(), op.getLowAddress(),
            adaptor.getStartAddr(), adaptor.getFinishAddr())))
      return failure();
    rewriter.eraseOp(op);
    return success();
  }
};

// Lowers `sim.sv.writemem` on an array reference to a call of the runtime
// library, which writes the words of the array to a file.
struct SVWriteMemOpLowering : public OpConversionPattern<sim::SVWriteMemOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(sim::SVWriteMemOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto arrayType = dyn_cast<arc::ArrayRefType>(op.getMemory().getType());
    if (!arrayType)
      return rewriter.notifyMatchFailure(op, "memory is not an array ref");
    auto elementType = dyn_cast<IntegerType>(arrayType.getElementType());
    if (!elementType)
      return rewriter.notifyMatchFailure(op, "only arrays of integers");
    if (failed(emitReadMemCall(
            rewriter, op, typeConverter, adaptor.getFilename(),
            adaptor.getMemory(), elementType, arrayType.getNumElements(),
            op.getIsBinary(), op.getDimDescending(), op.getDimLow(),
            adaptor.getStartAddr(), adaptor.getFinishAddr(),
            runtime::APICallbacks::symNameWriteMem)))
      return failure();
    rewriter.eraseOp(op);
    return success();
  }
};

// Lowers an op to a call of a runtime library function, passing the op's
// operands as arguments and returning the function's result as the op's
// result, if any.
template <typename SourceOp>
struct RuntimeCallLowering : public OpConversionPattern<SourceOp> {
  RuntimeCallLowering(const TypeConverter &typeConverter, MLIRContext *context,
                      StringRef symbolName)
      : OpConversionPattern<SourceOp>(typeConverter, context),
        symbolName(symbolName) {}

  LogicalResult
  matchAndRewrite(SourceOp op, typename SourceOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type resultType = LLVM::LLVMVoidType::get(rewriter.getContext());
    if (op->getNumResults() == 1)
      resultType =
          this->getTypeConverter()->convertType(op->getResult(0).getType());
    if (!resultType)
      return failure();
    auto operands = adaptor.getOperands();
    auto func = LLVM::lookupOrCreateFn(
        rewriter, op->template getParentOfType<ModuleOp>(), symbolName,
        llvm::to_vector(ValueRange(operands).getTypes()), resultType);
    if (failed(func))
      return failure();
    auto callOp = LLVM::CallOp::create(rewriter, op.getLoc(), *func, operands);
    rewriter.replaceOp(op, callOp.getResults());
    return success();
  }

  StringRef symbolName;
};

// Lowers `sim.sv.fopen` to a call of the runtime library. The mode is passed
// as an integer, with -1 indicating a multichannel descriptor.
struct SVFOpenOpLowering : public OpConversionPattern<sim::SVFOpenOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(sim::SVFOpenOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto ptrType = LLVM::LLVMPointerType::get(rewriter.getContext());
    auto i32Type = rewriter.getI32Type();
    auto func = LLVM::lookupOrCreateFn(
        rewriter, op->getParentOfType<ModuleOp>(),
        runtime::APICallbacks::symNameFopen, {ptrType, i32Type}, i32Type);
    if (failed(func))
      return failure();
    int32_t mode = -1;
    if (auto modeAttr = op.getMode())
      mode = static_cast<int32_t>(*modeAttr);
    auto modeValue = LLVM::ConstantOp::create(rewriter, op.getLoc(), i32Type,
                                              rewriter.getI32IntegerAttr(mode));
    rewriter.replaceOpWithNewOp<LLVM::CallOp>(
        op, *func, ValueRange{adaptor.getFileName(), modeValue});
    return success();
  }
};

// Lowers `sim.system` to a call of the runtime library.
struct SystemOpLowering : public OpConversionPattern<sim::SystemOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(sim::SystemOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto ptrType = LLVM::LLVMPointerType::get(rewriter.getContext());
    auto func = LLVM::lookupOrCreateFn(
        rewriter, op->getParentOfType<ModuleOp>(),
        runtime::APICallbacks::symNameSystem, {ptrType}, rewriter.getI32Type());
    if (failed(func))
      return failure();
    rewriter.replaceOpWithNewOp<LLVM::CallOp>(op, *func,
                                              ValueRange{adaptor.getCommand()});
    return success();
  }
};

// Lowers `sim.sv.fread` to a call of the runtime library, which shifts the
// bytes read into a copy of the value on the stack.
struct SVFReadOpLowering : public OpConversionPattern<sim::SVFReadOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(sim::SVFReadOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto ptrType = LLVM::LLVMPointerType::get(rewriter.getContext());
    auto i32Type = rewriter.getI32Type();
    auto valueType = cast<IntegerType>(op.getValue().getType());
    auto func =
        LLVM::lookupOrCreateFn(rewriter, op->getParentOfType<ModuleOp>(),
                               runtime::APICallbacks::symNameFread,
                               {i32Type, ptrType, i32Type}, i32Type);
    if (failed(func))
      return failure();

    // Store the value in 64 bit words on the stack.
    unsigned numBits = valueType.getWidth();
    auto numWords = std::max<int64_t>(llvm::divideCeil(numBits, 64), 1);
    auto wordsType = rewriter.getIntegerType(numWords * 64);
    auto one = LLVM::ConstantOp::create(rewriter, loc, i32Type,
                                        rewriter.getI32IntegerAttr(1));
    auto slot = LLVM::AllocaOp::create(rewriter, loc, ptrType, wordsType, one);
    Value words = adaptor.getValue();
    if (numBits != wordsType.getWidth())
      words = LLVM::ZExtOp::create(rewriter, loc, wordsType, words);
    LLVM::StoreOp::create(rewriter, loc, words, slot);

    auto bits = LLVM::ConstantOp::create(rewriter, loc, i32Type,
                                         rewriter.getI32IntegerAttr(numBits));
    auto call = LLVM::CallOp::create(rewriter, loc, *func,
                                     ValueRange{adaptor.getFd(), slot, bits});
    Value value = LLVM::LoadOp::create(rewriter, loc, wordsType, slot);
    if (numBits != wordsType.getWidth())
      value = LLVM::TruncOp::create(rewriter, loc, valueType, value);
    rewriter.replaceOp(op, {call.getResult(), value});
    return success();
  }
};

/// Allocate a stack slot of the given type for a value returned by the runtime
/// library through a pointer.
static Value allocResultSlot(OpBuilder &builder, Location loc, Type type) {
  auto one = LLVM::ConstantOp::create(builder, loc, builder.getI32Type(),
                                      builder.getI32IntegerAttr(1));
  return LLVM::AllocaOp::create(
      builder, loc, LLVM::LLVMPointerType::get(builder.getContext()), type,
      one);
}

// Lowers `sim.sv.fgets` to a call of the runtime library, which returns the
// number of characters read through a pointer.
struct SVFGetsOpLowering : public OpConversionPattern<sim::SVFGetsOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(sim::SVFGetsOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto ptrType = LLVM::LLVMPointerType::get(rewriter.getContext());
    auto i32Type = rewriter.getI32Type();
    auto func =
        LLVM::lookupOrCreateFn(rewriter, op->getParentOfType<ModuleOp>(),
                               runtime::APICallbacks::symNameFgets,
                               {i32Type, ptrType, ptrType}, ptrType);
    if (failed(func))
      return failure();
    auto countSlot = allocResultSlot(rewriter, loc, i32Type);
    auto call = LLVM::CallOp::create(
        rewriter, loc, *func,
        ValueRange{adaptor.getFd(), adaptor.getStr(), countSlot});
    Value count = LLVM::LoadOp::create(rewriter, loc, i32Type, countSlot);
    rewriter.replaceOp(op, {count, call.getResult()});
    return success();
  }
};

// Lowers `sim.scan.literal` to a call of the runtime library. The scanner is
// updated in place.
struct ScanLiteralOpLowering : public OpConversionPattern<sim::ScanLiteralOp> {
  ScanLiteralOpLowering(const TypeConverter &typeConverter,
                        MLIRContext *context, StringCache &stringCache)
      : OpConversionPattern(typeConverter, context), stringCache(stringCache) {}

  LogicalResult
  matchAndRewrite(sim::ScanLiteralOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto ptrType = LLVM::LLVMPointerType::get(rewriter.getContext());
    auto func = LLVM::lookupOrCreateFn(
        rewriter, op->getParentOfType<ModuleOp>(),
        runtime::APICallbacks::symNameScanLiteral, {ptrType, ptrType},
        LLVM::LLVMVoidType::get(rewriter.getContext()));
    if (failed(func))
      return failure();
    Value literal = stringCache.getOrCreate(rewriter, op.getLiteral());
    LLVM::CallOp::create(rewriter, op.getLoc(), *func,
                         ValueRange{adaptor.getCursor(), literal});
    rewriter.replaceOp(op, adaptor.getCursor());
    return success();
  }

  StringCache &stringCache;
};

// Lowers `sim.scan.int` to a call of the runtime library, which stores the
// value in 64 bit words on the stack.
struct ScanIntOpLowering : public OpConversionPattern<sim::ScanIntOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(sim::ScanIntOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto ptrType = LLVM::LLVMPointerType::get(rewriter.getContext());
    auto i32Type = rewriter.getI32Type();
    auto i8Type = rewriter.getI8Type();
    auto func = LLVM::lookupOrCreateFn(
        rewriter, op->getParentOfType<ModuleOp>(),
        runtime::APICallbacks::symNameScanInt,
        {ptrType, i32Type, i32Type, ptrType, i32Type}, i8Type);
    if (failed(func))
      return failure();

    auto valueType = cast<IntegerType>(op.getValue().getType());
    unsigned numBits = valueType.getWidth();
    auto numWords = std::max<int64_t>(llvm::divideCeil(numBits, 64), 1);
    auto wordsType = rewriter.getIntegerType(numWords * 64);
    auto slot = allocResultSlot(rewriter, loc, wordsType);
    LLVM::StoreOp::create(
        rewriter, loc,
        LLVM::ConstantOp::create(rewriter, loc, wordsType,
                                 rewriter.getIntegerAttr(wordsType, 0)),
        slot);
    auto constI32 = [&](int64_t value) {
      return LLVM::ConstantOp::create(rewriter, loc, i32Type,
                                      rewriter.getI32IntegerAttr(value));
    };
    auto call = LLVM::CallOp::create(
        rewriter, loc, *func,
        ValueRange{adaptor.getCursor(), constI32(op.getBase()),
                   constI32(op.getMaxWidth().value_or(0)), slot,
                   constI32(numBits)});
    Value value = LLVM::LoadOp::create(rewriter, loc, wordsType, slot);
    if (numBits != wordsType.getWidth())
      value = LLVM::TruncOp::create(rewriter, loc, valueType, value);
    Value matched = LLVM::ICmpOp::create(
        rewriter, loc, LLVM::ICmpPredicate::ne, call.getResult(),
        LLVM::ConstantOp::create(rewriter, loc, i8Type,
                                 rewriter.getI8IntegerAttr(0)));
    rewriter.replaceOp(op, {adaptor.getCursor(), value, matched});
    return success();
  }
};

// Lowers `sim.scan.str` to a call of the runtime library.
struct ScanStrOpLowering : public OpConversionPattern<sim::ScanStrOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(sim::ScanStrOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto ptrType = LLVM::LLVMPointerType::get(rewriter.getContext());
    auto i32Type = rewriter.getI32Type();
    auto i8Type = rewriter.getI8Type();
    auto func =
        LLVM::lookupOrCreateFn(rewriter, op->getParentOfType<ModuleOp>(),
                               runtime::APICallbacks::symNameScanStr,
                               {ptrType, i32Type, ptrType}, ptrType);
    if (failed(func))
      return failure();
    auto matchedSlot = allocResultSlot(rewriter, loc, i8Type);
    auto maxWidth = LLVM::ConstantOp::create(
        rewriter, loc, i32Type,
        rewriter.getI32IntegerAttr(op.getMaxWidth().value_or(0)));
    auto call = LLVM::CallOp::create(
        rewriter, loc, *func,
        ValueRange{adaptor.getCursor(), maxWidth, matchedSlot});
    Value matched = LLVM::LoadOp::create(rewriter, loc, i8Type, matchedSlot);
    matched =
        LLVM::TruncOp::create(rewriter, loc, rewriter.getI1Type(), matched);
    rewriter.replaceOp(op, {adaptor.getCursor(), call.getResult(), matched});
    return success();
  }
};

// Lowers `sim.scan.char` to a call of the runtime library.
struct ScanCharOpLowering : public OpConversionPattern<sim::ScanCharOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(sim::ScanCharOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto ptrType = LLVM::LLVMPointerType::get(rewriter.getContext());
    auto i8Type = rewriter.getI8Type();
    auto func = LLVM::lookupOrCreateFn(
        rewriter, op->getParentOfType<ModuleOp>(),
        runtime::APICallbacks::symNameScanChar, {ptrType, ptrType}, i8Type);
    if (failed(func))
      return failure();
    auto valueSlot = allocResultSlot(rewriter, loc, i8Type);
    LLVM::StoreOp::create(
        rewriter, loc,
        LLVM::ConstantOp::create(rewriter, loc, i8Type,
                                 rewriter.getI8IntegerAttr(0)),
        valueSlot);
    auto call = LLVM::CallOp::create(
        rewriter, loc, *func, ValueRange{adaptor.getCursor(), valueSlot});
    Value value = LLVM::LoadOp::create(rewriter, loc, i8Type, valueSlot);
    auto valueType = cast<IntegerType>(op.getValue().getType());
    if (valueType.getWidth() > 8)
      value = LLVM::ZExtOp::create(rewriter, loc, valueType, value);
    else if (valueType.getWidth() < 8)
      value = LLVM::TruncOp::create(rewriter, loc, valueType, value);
    Value matched = LLVM::ICmpOp::create(
        rewriter, loc, LLVM::ICmpPredicate::ne, call.getResult(),
        LLVM::ConstantOp::create(rewriter, loc, i8Type,
                                 rewriter.getI8IntegerAttr(0)));
    rewriter.replaceOp(op, {adaptor.getCursor(), value, matched});
    return success();
  }
};

// Lowers `arc.dump_vars` to a call of the runtime library.
struct DumpVarsOpLowering : public OpConversionPattern<arc::DumpVarsOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arc::DumpVarsOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto moduleOp = op->getParentOfType<ModuleOp>();
    auto ptrType = LLVM::LLVMPointerType::get(rewriter.getContext());
    auto func = LLVM::lookupOrCreateFn(
        rewriter, moduleOp, runtime::APICallbacks::symNameDumpVars, {ptrType},
        LLVM::LLVMVoidType::get(rewriter.getContext()));
    if (failed(func))
      return failure();
    rewriter.replaceOpWithNewOp<LLVM::CallOp>(
        op, *func, ValueRange{adaptor.getArcContext()});
    return success();
  }
};

struct TerminateOpLowering : public OpConversionPattern<arc::TerminateOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arc::TerminateOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();

    auto i8Type = rewriter.getI8Type();
    auto ptrType = LLVM::LLVMPointerType::get(rewriter.getContext());

    Value flagPtr = LLVM::GEPOp::create(
        rewriter, loc, ptrType, i8Type, adaptor.getArcContext(),
        ArrayRef<LLVM::GEPArg>{arc::kTerminateFlagOffset});

    uint8_t statusCode = op.getSuccess() ? 1 : 2;
    Value codeVal = LLVM::ConstantOp::create(
        rewriter, loc, i8Type, rewriter.getI8IntegerAttr(statusCode));

    LLVM::StoreOp::create(rewriter, loc, codeVal, flagPtr);

    rewriter.eraseOp(op);
    return success();
  }
};

// Loads the termination flag from the model's storage at
// `kTerminateFlagOffset` and checks whether it is set.
struct IsTerminatedOpLowering
    : public OpConversionPattern<arc::IsTerminatedOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arc::IsTerminatedOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto i8Type = rewriter.getI8Type();
    auto ptrType = LLVM::LLVMPointerType::get(rewriter.getContext());
    Value flagPtr = LLVM::GEPOp::create(
        rewriter, loc, ptrType, i8Type, adaptor.getArcContext(),
        ArrayRef<LLVM::GEPArg>{arc::kTerminateFlagOffset});
    Value flag = LLVM::LoadOp::create(rewriter, loc, i8Type, flagPtr);
    Value zero = LLVM::ConstantOp::create(rewriter, loc, i8Type,
                                          rewriter.getI8IntegerAttr(0));
    rewriter.replaceOpWithNewOp<LLVM::ICmpOp>(op, LLVM::ICmpPredicate::ne, flag,
                                              zero);
    return success();
  }
};

// Loads the next wakeup time (i64 femtoseconds) from the model's storage at
// `kNextWakeupOffset`.
struct GetNextWakeupOpLowering
    : public OpConversionPattern<arc::GetNextWakeupOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arc::GetNextWakeupOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto ptrType = LLVM::LLVMPointerType::get(rewriter.getContext());
    Value slotPtr = LLVM::GEPOp::create(
        rewriter, loc, ptrType, rewriter.getI8Type(), adaptor.getArcContext(),
        ArrayRef<LLVM::GEPArg>{arc::kNextWakeupOffset});
    rewriter.replaceOpWithNewOp<LLVM::LoadOp>(op, rewriter.getI64Type(),
                                              slotPtr);
    return success();
  }
};

// Stores the next wakeup time (i64 femtoseconds) to the model's storage at
// `kNextWakeupOffset`.
struct SetNextWakeupOpLowering
    : public OpConversionPattern<arc::SetNextWakeupOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arc::SetNextWakeupOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto ptrType = LLVM::LLVMPointerType::get(rewriter.getContext());
    Value slotPtr = LLVM::GEPOp::create(
        rewriter, loc, ptrType, rewriter.getI8Type(), adaptor.getArcContext(),
        ArrayRef<LLVM::GEPArg>{arc::kNextWakeupOffset});
    rewriter.replaceOpWithNewOp<LLVM::StoreOp>(op, adaptor.getTime(), slotPtr);
    return success();
  }
};

} // namespace

namespace {
/// Inline the body of an `arc.execute` op between the parts of its block, like
/// the conversion of the op below, but without converting any types. Used to
/// lower the ops ahead of the dialect conversion.
struct ExecuteOpToCF : public OpRewritePattern<arc::ExecuteOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(arc::ExecuteOp op,
                                PatternRewriter &rewriter) const override {
    auto *blockBefore = op->getBlock();
    auto *blockAfter = rewriter.splitBlock(blockBefore, op->getIterator());
    rewriter.setInsertionPointToEnd(blockBefore);
    mlir::cf::BranchOp::create(rewriter, op.getLoc(), &op.getBody().front(),
                               op.getInputs());
    for (auto &block : op.getBody()) {
      auto outputOp = dyn_cast<arc::OutputOp>(block.getTerminator());
      if (!outputOp)
        continue;
      rewriter.setInsertionPointToEnd(&block);
      rewriter.replaceOpWithNewOp<mlir::cf::BranchOp>(outputOp, blockAfter,
                                                      outputOp.getOperands());
    }
    rewriter.inlineRegionBefore(op.getBody(), blockAfter);
    SmallVector<Value> args;
    for (auto result : op.getResults())
      args.push_back(
          blockAfter->addArgument(result.getType(), result.getLoc()));
    rewriter.replaceOp(op, args);
    return success();
  }
};
} // namespace

static LogicalResult convert(arc::ExecuteOp op, arc::ExecuteOp::Adaptor adaptor,
                             ConversionPatternRewriter &rewriter,
                             const TypeConverter &converter) {
  // Convert the argument types in the body blocks.
  if (failed(rewriter.convertRegionTypes(&op.getBody(), converter)))
    return failure();

  // Split the block at the current insertion point such that we can branch into
  // the `arc.execute` body region, and have `arc.output` branch back to the
  // point after the `arc.execute`.
  auto *blockBefore = rewriter.getInsertionBlock();
  auto *blockAfter =
      rewriter.splitBlock(blockBefore, rewriter.getInsertionPoint());

  // Branch to the entry block.
  rewriter.setInsertionPointToEnd(blockBefore);
  mlir::cf::BranchOp::create(rewriter, op.getLoc(), &op.getBody().front(),
                             adaptor.getInputs());

  // Make all `arc.output` terminators branch to the block after the
  // `arc.execute` op.
  for (auto &block : op.getBody()) {
    auto outputOp = dyn_cast<arc::OutputOp>(block.getTerminator());
    if (!outputOp)
      continue;
    rewriter.setInsertionPointToEnd(&block);
    rewriter.replaceOpWithNewOp<mlir::cf::BranchOp>(outputOp, blockAfter,
                                                    outputOp.getOperands());
  }

  // Inline the body region between the before and after blocks.
  rewriter.inlineRegionBefore(op.getBody(), blockAfter);

  // Add arguments to the block after the `arc.execute`, replace the op's
  // results with the arguments, then perform block signature conversion.
  SmallVector<Value> args;
  args.reserve(op.getNumResults());
  for (auto result : op.getResults())
    args.push_back(blockAfter->addArgument(result.getType(), result.getLoc()));
  rewriter.replaceOp(op, args);
  auto conversion = converter.convertBlockSignature(blockAfter);
  if (!conversion)
    return failure();
  rewriter.applySignatureConversion(blockAfter, *conversion, &converter);
  return success();
}

//===----------------------------------------------------------------------===//
// Runtime Implementation
//===----------------------------------------------------------------------===//

template <typename T, typename = std::enable_if_t<std::is_integral<T>::value>>
static LLVM::GlobalOp
buildGlobalConstantIntArray(OpBuilder &builder, Location loc, Twine symName,
                            SmallVectorImpl<T> &data,
                            unsigned alignment = alignof(T)) {
  auto intType = builder.getIntegerType(8 * sizeof(T));
  Attribute denseAttr = mlir::DenseElementsAttr::get(
      mlir::RankedTensorType::get({(int64_t)data.size()}, intType),
      llvm::ArrayRef(data));
  auto globalOp = LLVM::GlobalOp::create(
      builder, loc, LLVM::LLVMArrayType::get(intType, data.size()),
      /*isConstant=*/true, LLVM::Linkage::Internal,
      builder.getStringAttr(symName), denseAttr);
  globalOp.setAlignmentAttr(builder.getI64IntegerAttr(alignment));
  return globalOp;
}

// Construct a raw constant byte array from a vector of struct values
template <typename T>
static LLVM::GlobalOp
buildGlobalConstantRuntimeStructArray(OpBuilder &builder, Location loc,
                                      Twine symName,
                                      SmallVectorImpl<T> &array) {
  assert(!array.empty());
  static_assert(std::is_standard_layout<T>(),
                "Runtime struct must have standard layout");
  int64_t numBytes = sizeof(T) * array.size();
  Attribute denseAttr = mlir::DenseElementsAttr::get(
      mlir::RankedTensorType::get({numBytes}, builder.getI8Type()),
      llvm::ArrayRef(reinterpret_cast<uint8_t *>(array.data()), numBytes));
  auto globalOp = LLVM::GlobalOp::create(
      builder, loc, LLVM::LLVMArrayType::get(builder.getI8Type(), numBytes),
      /*isConstant=*/true, LLVM::Linkage::Internal,
      builder.getStringAttr(symName), denseAttr, alignof(T));
  return globalOp;
}

struct RuntimeModelOpLowering
    : public OpConversionPattern<arc::RuntimeModelOp> {
  using OpConversionPattern::OpConversionPattern;

  static constexpr uint64_t runtimeApiVersion = ARC_RUNTIME_API_VERSION;

  // Build the constant ArcModelTraceInfo struct and its members
  LLVM::GlobalOp
  buildTraceInfoStruct(arc::RuntimeModelOp &op,
                       ConversionPatternRewriter &rewriter) const {
    if (!op.getTraceTaps().has_value() || op.getTraceTaps()->empty())
      return {};
    // Construct the array of tap names/aliases
    SmallVector<char> namesArray;
    SmallVector<ArcTraceTap> tapArray;
    tapArray.reserve(op.getTraceTaps()->size());
    for (auto attr : op.getTraceTapsAttr()) {
      auto tap = cast<TraceTapAttr>(attr);
      assert(!tap.getNames().empty() &&
             "Expected trace tap to have at least one name");
      for (auto alias : tap.getNames()) {
        auto aliasStr = cast<StringAttr>(alias);
        namesArray.append(aliasStr.begin(), aliasStr.end());
        namesArray.push_back('\0');
      }
      ArcTraceTap tapStruct;
      tapStruct.stateOffset = tap.getStateOffset();
      tapStruct.nameOffset = namesArray.size() - 1;
      tapStruct.typeBits = tap.getSigType().getValue().getIntOrFloatBitWidth();
      tapStruct.reserved = 0;
      tapArray.emplace_back(tapStruct);
    }
    auto ptrTy = LLVM::LLVMPointerType::get(getContext());
    auto namesGlobal = buildGlobalConstantIntArray(
        rewriter, op.getLoc(), "_arc_tap_names_" + op.getModelName(),
        namesArray);
    auto traceTapsArrayGlobal = buildGlobalConstantRuntimeStructArray(
        rewriter, op.getLoc(), "_arc_trace_taps_" + op.getModelName(),
        tapArray);

    //
    //  struct ArcModelTraceInfo {
    //    uint64_t numTraceTaps;
    //    struct ArcTraceTap *traceTaps;
    //    const char *traceTapNames;
    //    uint64_t traceBufferCapacity;
    //  };
    //
    auto traceInfoStructType = LLVM::LLVMStructType::getLiteral(
        getContext(),
        {rewriter.getI64Type(), ptrTy, ptrTy, rewriter.getI64Type()});
    static_assert(sizeof(ArcModelTraceInfo) == 32 &&
                  "Unexpected size of ArcModelTraceInfo struct");

    auto globalSymName =
        rewriter.getStringAttr("_arc_trace_info_" + op.getModelName());
    auto traceInfoGlobalOp = LLVM::GlobalOp::create(
        rewriter, op.getLoc(), traceInfoStructType,
        /*isConstant=*/false, LLVM::Linkage::Internal, globalSymName,
        Attribute{}, alignof(ArcModelTraceInfo));
    OpBuilder::InsertionGuard g(rewriter);

    // Struct Initializer
    Region &initRegion = traceInfoGlobalOp.getInitializerRegion();
    Block *initBlock = rewriter.createBlock(&initRegion);
    rewriter.setInsertionPointToStart(initBlock);

    auto numTraceTapsCst = LLVM::ConstantOp::create(
        rewriter, op.getLoc(), rewriter.getI64IntegerAttr(tapArray.size()));
    auto traceTapArrayAddr =
        LLVM::AddressOfOp::create(rewriter, op.getLoc(), traceTapsArrayGlobal);
    auto tapNameArrayAddr =
        LLVM::AddressOfOp::create(rewriter, op.getLoc(), namesGlobal);
    auto bufferCapacityCst = LLVM::ConstantOp::create(
        rewriter, op.getLoc(),
        rewriter.getI64IntegerAttr(runtime::defaultTraceBufferCapacity));

    Value initStruct =
        LLVM::PoisonOp::create(rewriter, op.getLoc(), traceInfoStructType);

    // Field: uint64_t numTraceTaps
    initStruct =
        LLVM::InsertValueOp::create(rewriter, op.getLoc(), initStruct,
                                    numTraceTapsCst, ArrayRef<int64_t>{0});
    static_assert(offsetof(ArcModelTraceInfo, numTraceTaps) == 0,
                  "Unexpected offset of field numTraceTaps");
    // Field: struct ArcTraceTap *traceTaps
    initStruct =
        LLVM::InsertValueOp::create(rewriter, op.getLoc(), initStruct,
                                    traceTapArrayAddr, ArrayRef<int64_t>{1});
    static_assert(offsetof(ArcModelTraceInfo, traceTaps) == 8,
                  "Unexpected offset of field traceTaps");
    // Field: const char *traceTapNames
    initStruct =
        LLVM::InsertValueOp::create(rewriter, op.getLoc(), initStruct,
                                    tapNameArrayAddr, ArrayRef<int64_t>{2});
    static_assert(offsetof(ArcModelTraceInfo, traceTapNames) == 16,
                  "Unexpected offset of field traceTapNames");
    // Field: uint64_t traceBufferCapacity
    initStruct =
        LLVM::InsertValueOp::create(rewriter, op.getLoc(), initStruct,
                                    bufferCapacityCst, ArrayRef<int64_t>{3});
    static_assert(offsetof(ArcModelTraceInfo, traceBufferCapacity) == 24,
                  "Unexpected offset of field traceBufferCapacity");
    LLVM::ReturnOp::create(rewriter, op.getLoc(), initStruct);

    return traceInfoGlobalOp;
  }

  // Create a global LLVM struct containing the RuntimeModel metadata
  LogicalResult
  matchAndRewrite(arc::RuntimeModelOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {

    auto ptrTy = LLVM::LLVMPointerType::get(getContext());
    auto modelInfoStructType = LLVM::LLVMStructType::getLiteral(
        getContext(),
        {rewriter.getI64Type(), rewriter.getI64Type(), ptrTy, ptrTy});
    static_assert(sizeof(ArcRuntimeModelInfo) == 32 &&
                  "Unexpected size of ArcRuntimeModelInfo struct");

    rewriter.setInsertionPoint(op);
    auto traceInfoGlobal = buildTraceInfoStruct(op, rewriter);

    // Construct the Model Name String GlobalOp
    SmallVector<char, 16> modNameArray(op.getModelName().begin(),
                                       op.getModelName().end());
    modNameArray.push_back('\0');
    auto nameGlobalType =
        LLVM::LLVMArrayType::get(rewriter.getI8Type(), modNameArray.size());
    auto globalSymName =
        rewriter.getStringAttr("_arc_mod_name_" + op.getModelName());
    auto nameGlobal = LLVM::GlobalOp::create(
        rewriter, op.getLoc(), nameGlobalType, /*isConstant=*/true,
        LLVM::Linkage::Internal,
        /*name=*/globalSymName, rewriter.getStringAttr(modNameArray),
        /*alignment=*/0);

    // Construct the Model Info Struct GlobalOp
    // Note: The struct is supposed to be constant at runtime, but contains the
    // relocatable address of another symbol, so it should not be placed in the
    // "rodata" section.
    auto modInfoGlobalOp =
        LLVM::GlobalOp::create(rewriter, op.getLoc(), modelInfoStructType,
                               /*isConstant=*/false, LLVM::Linkage::External,
                               op.getSymName(), Attribute{});

    // Struct Initializer
    Region &initRegion = modInfoGlobalOp.getInitializerRegion();
    Block *initBlock = rewriter.createBlock(&initRegion);
    rewriter.setInsertionPointToStart(initBlock);
    auto apiVersionCst = LLVM::ConstantOp::create(
        rewriter, op.getLoc(), rewriter.getI64IntegerAttr(runtimeApiVersion));
    auto numStateBytesCst = LLVM::ConstantOp::create(rewriter, op.getLoc(),
                                                     op.getNumStateBytesAttr());
    auto nameAddr =
        LLVM::AddressOfOp::create(rewriter, op.getLoc(), nameGlobal);
    Value traceInfoPtr;
    if (traceInfoGlobal)
      traceInfoPtr =
          LLVM::AddressOfOp::create(rewriter, op.getLoc(), traceInfoGlobal);
    else
      traceInfoPtr = LLVM::ZeroOp::create(rewriter, op.getLoc(), ptrTy);

    Value initStruct =
        LLVM::PoisonOp::create(rewriter, op.getLoc(), modelInfoStructType);

    // Field: uint64_t apiVersion
    initStruct = LLVM::InsertValueOp::create(
        rewriter, op.getLoc(), initStruct, apiVersionCst, ArrayRef<int64_t>{0});
    static_assert(offsetof(ArcRuntimeModelInfo, apiVersion) == 0,
                  "Unexpected offset of field apiVersion");
    // Field: uint64_t numStateBytes
    initStruct =
        LLVM::InsertValueOp::create(rewriter, op.getLoc(), initStruct,
                                    numStateBytesCst, ArrayRef<int64_t>{1});
    static_assert(offsetof(ArcRuntimeModelInfo, numStateBytes) == 8,
                  "Unexpected offset of field numStateBytes");
    // Field: const char *modelName
    initStruct = LLVM::InsertValueOp::create(rewriter, op.getLoc(), initStruct,
                                             nameAddr, ArrayRef<int64_t>{2});
    static_assert(offsetof(ArcRuntimeModelInfo, modelName) == 16,
                  "Unexpected offset of field modelName");
    // Field: struct ArcModelTraceInfo *traceInfo
    initStruct = LLVM::InsertValueOp::create(
        rewriter, op.getLoc(), initStruct, traceInfoPtr, ArrayRef<int64_t>{3});
    static_assert(offsetof(ArcRuntimeModelInfo, traceInfo) == 24,
                  "Unexpected offset of field traceInfo");

    LLVM::ReturnOp::create(rewriter, op.getLoc(), initStruct);

    rewriter.replaceOp(op, modInfoGlobalOp);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// ArrayRef patterns
//===----------------------------------------------------------------------===//

size_t computeByteWidth(ArrayRefType type) {
  auto bitWidth = computeLLVMBitWidth(type);
  assert(bitWidth.has_value());
  return llvm::divideCeil(*bitWidth, 8);
}

// Computes the padded bytewidth (stride) of each element.
size_t computeElementByteWidth(ArrayRefType arrayRefType) {
  auto arrayBitWidth = computeLLVMBitWidth(arrayRefType);
  assert(arrayBitWidth.has_value());
  assert(arrayRefType.getNumElements() > 0 &&
         "Cannot compute stride for zero sized array");
  size_t elementBitWidth = *arrayBitWidth / arrayRefType.getNumElements();
  return llvm::divideCeil(elementBitWidth, 8);
}

struct ArrayRefAllocOpLowering : public OpConversionPattern<ArrayRefAllocOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(ArrayRefAllocOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto ptrTy = LLVM::LLVMPointerType::get(getContext());
    auto i8Ty = rewriter.getI8Type();
    ArrayRefType arrayRefType = op.getType();
    size_t byteWidth = computeByteWidth(arrayRefType);
    auto size = LLVM::ConstantOp::create(rewriter, op.getLoc(),
                                         rewriter.getI64Type(), byteWidth);

    size_t alignment = computeAllocaAlignment(arrayRefType, op);
    auto alloc = LLVM::AllocaOp::create(rewriter, op.getLoc(), ptrTy, i8Ty,
                                        size, alignment);

    if (op.getInitAttr()) {
      ArrayAttr initAttr = op.getInitAttr();
      if (isZero(initAttr)) {
        auto i8Ty = rewriter.getI8Type();
        auto zero = LLVM::ConstantOp::create(rewriter, op.getLoc(), i8Ty, 0);
        LLVM::MemsetOp::create(rewriter, op.getLoc(), alloc, zero, size,
                               /*isVolatile=*/false);
      } else {
        initializeArray(rewriter, op.getLoc(), alloc, initAttr, arrayRefType);
      }
    }

    rewriter.replaceOp(op, alloc);
    return success();
  }

  // Computes the required alignment for an AllocaOp of the given type.
  // c.f. HWToLLVM.cpp.
  size_t computeAllocaAlignment(ArrayRefType type, Operation *op) const {
    if (alignmentCache.count(type)) {
      return alignmentCache[type];
    }
    auto dl = DataLayout::closest(op);
    auto hwType =
        hw::ArrayType::get(type.getElementType(), type.getNumElements());
    auto llvmType = getTypeConverter()->convertType(hwType);
    auto alignment =
        static_cast<unsigned>(dl.getTypePreferredAlignment(llvmType));
    alignment = std::max(4u, alignment);
    alignmentCache[type] = alignment;
    return alignment;
  }

  static bool isZero(Attribute attr) {
    if (auto intAttr = dyn_cast<IntegerAttr>(attr))
      return intAttr.getValue().isZero();
    if (auto arrayAttr = dyn_cast<ArrayAttr>(attr))
      return llvm::all_of(arrayAttr, [](Attribute a) { return isZero(a); });
    return false;
  }

  void initializeArray(ConversionPatternRewriter &rewriter, Location loc,
                       Value alloc, ArrayAttr initAttr,
                       ArrayRefType arrayRefType) const {
    size_t elemByteWidth = computeElementByteWidth(arrayRefType);
    Type ptrTy = LLVM::LLVMPointerType::get(getContext());
    Type i8Ty = rewriter.getI8Type();
    for (unsigned i = 0; i < arrayRefType.getNumElements(); ++i) {
      unsigned elemIndex = arrayRefType.getNumElements() - i - 1;
      Value elemOffset = LLVM::ConstantOp::create(
          rewriter, loc, rewriter.getI64Type(), elemIndex * elemByteWidth);
      auto elemAddr =
          LLVM::GEPOp::create(rewriter, loc, ptrTy, i8Ty, alloc, elemOffset);
      // Elements of aggregate types, such as structs, are created as aggregate
      // constants, which are lowered to LLVM by their own pattern.
      Value elem;
      auto elementType = arrayRefType.getElementType();
      if (isa<IntegerType>(elementType)) {
        elem =
            LLVM::ConstantOp::create(rewriter, loc, elementType, initAttr[i]);
      } else {
        auto aggregate = hw::AggregateConstantOp::create(
            rewriter, loc, elementType, cast<ArrayAttr>(initAttr[i]));
        elem = UnrealizedConversionCastOp::create(
                   rewriter, loc, getTypeConverter()->convertType(elementType),
                   aggregate.getResult())
                   .getResult(0);
      }
      LLVM::StoreOp::create(rewriter, loc, elem, elemAddr);
    }
  }

private:
  mutable DenseMap<ArrayRefType, size_t> alignmentCache;
};

struct ArrayRefCreateOpLowering : public OpConversionPattern<ArrayRefCreateOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(ArrayRefCreateOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    ArrayRefType arrayRefType = cast<ArrayRefType>(op.getType());
    Value alloc = adaptor.getInput();
    auto ptrTy = LLVM::LLVMPointerType::get(getContext());
    auto i8Ty = rewriter.getI8Type();
    size_t elemByteWidth = computeElementByteWidth(arrayRefType);
    auto elements = adaptor.getElements();
    for (unsigned i = 0; i < elements.size(); ++i) {
      // Note: hardcoded for little endian targets.
      unsigned elemIndex = arrayRefType.getNumElements() - i - 1;
      Value elemOffset =
          LLVM::ConstantOp::create(rewriter, op.getLoc(), rewriter.getI64Type(),
                                   elemIndex * elemByteWidth);
      auto elemAddr = LLVM::GEPOp::create(rewriter, op.getLoc(), ptrTy, i8Ty,
                                          alloc, elemOffset);
      LLVM::StoreOp::create(rewriter, op.getLoc(), elements[i], elemAddr);
    }
    rewriter.replaceOp(op, alloc);
    return success();
  }
};

struct ArrayRefGetOpLowering : public OpConversionPattern<ArrayRefGetOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(ArrayRefGetOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    ArrayRefType arrayRefType = cast<ArrayRefType>(op.getInput().getType());
    auto ptrTy = LLVM::LLVMPointerType::get(getContext());
    auto i8Ty = rewriter.getI8Type();
    auto i64Ty = rewriter.getI64Type();
    size_t elemByteWidth = computeElementByteWidth(arrayRefType);
    assert(!isa<ArrayRefType>(arrayRefType.getElementType()));

    Value stride =
        LLVM::ConstantOp::create(rewriter, loc, i64Ty, elemByteWidth);
    Value byteOffset =
        LLVM::MulOp::create(rewriter, loc, adaptor.getIndex(), stride);
    // Defend against out-of-bounds accesses. What we return is undefined in the
    // case of OOB.
    size_t lastElementByteOffset =
        elemByteWidth * (arrayRefType.getNumElements() - 1);
    Value lastElementByteOffsetVal =
        LLVM::ConstantOp::create(rewriter, loc, i64Ty, lastElementByteOffset);
    Value clampedOffset = LLVM::UMinOp::create(rewriter, loc, i64Ty, byteOffset,
                                               lastElementByteOffsetVal);
    auto elemAddr = LLVM::GEPOp::create(rewriter, loc, ptrTy, i8Ty,
                                        adaptor.getInput(), clampedOffset);
    Value loaded = LLVM::LoadOp::create(
        rewriter, loc, typeConverter->convertType(op.getValue().getType()),
        elemAddr);
    rewriter.replaceOp(op, loaded);
    return success();
  }
};

struct ArrayRefInjectOpLowering : public OpConversionPattern<ArrayRefInjectOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(ArrayRefInjectOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    ArrayRefType arrayRefType = cast<ArrayRefType>(op.getInput().getType());
    assert(!isa<ArrayRefType>(arrayRefType.getElementType()));
    auto ptrTy = LLVM::LLVMPointerType::get(getContext());
    auto i8Ty = rewriter.getI8Type();
    auto i64Ty = rewriter.getI64Type();
    size_t byteWidth = computeByteWidth(arrayRefType);
    size_t elemByteWidth = computeElementByteWidth(arrayRefType);

    Value stride =
        LLVM::ConstantOp::create(rewriter, loc, i64Ty, elemByteWidth);
    Value byteOffset =
        LLVM::MulOp::create(rewriter, loc, adaptor.getIndex(), stride);
    Value totalSize = LLVM::ConstantOp::create(rewriter, loc, i64Ty, byteWidth);
    // Defend against out-of-bounds accesses. We must avoid corrupting the
    // array.
    Value isInbounds = LLVM::ICmpOp::create(
        rewriter, loc, LLVM::ICmpPredicate::ult, byteOffset, totalSize);
    scf::IfOp::create(rewriter, loc, isInbounds, [&](OpBuilder &b, Location) {
      auto elemAddr = LLVM::GEPOp::create(b, loc, ptrTy, i8Ty,
                                          adaptor.getInput(), byteOffset);
      LLVM::StoreOp::create(b, loc, adaptor.getElement(), elemAddr);
      scf::YieldOp::create(b, loc);
    });

    // Inject is pure; returns the same pointer (input buffer is modified
    // in-place and the pointer is forwarded as the result).
    rewriter.replaceOp(op, adaptor.getInput());
    return success();
  }
};

struct ArrayRefSliceOpLowering : public OpConversionPattern<ArrayRefSliceOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(ArrayRefSliceOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    // The result type is the sub-array type; use its element size.
    ArrayRefType inputType = cast<ArrayRefType>(op.getInput().getType());
    ArrayRefType resultType = cast<ArrayRefType>(op.getOutput().getType());
    auto ptrTy = LLVM::LLVMPointerType::get(getContext());
    auto i8Ty = rewriter.getI8Type();
    auto i64Ty = rewriter.getI64Type();
    size_t elemByteWidth = computeElementByteWidth(resultType);

    // Ensure the slice doesn't go out of bounds.
    size_t maxLowIndex =
        inputType.getNumElements() - resultType.getNumElements();
    Value maxLowIndexVal =
        LLVM::ConstantOp::create(rewriter, loc, i64Ty, maxLowIndex);
    Value clampedLowIndex = LLVM::UMinOp::create(
        rewriter, loc, i64Ty, adaptor.getLowIndex(), maxLowIndexVal);

    // Byte offset = lowIndex * elemByteWidth.
    Value stride =
        LLVM::ConstantOp::create(rewriter, loc, i64Ty, elemByteWidth);
    Value byteOffset =
        LLVM::MulOp::create(rewriter, loc, clampedLowIndex, stride);
    auto sliceAddr = LLVM::GEPOp::create(rewriter, loc, ptrTy, i8Ty,
                                         adaptor.getInput(), byteOffset);
    rewriter.replaceOp(op, sliceAddr);
    return success();
  }
};

struct ArrayRefCopyOpLowering : public OpConversionPattern<ArrayRefCopyOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(ArrayRefCopyOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    ArrayRefType arrayRefType = cast<ArrayRefType>(op.getInput().getType());
    auto i64Ty = rewriter.getI64Type();
    size_t byteWidth = computeByteWidth(arrayRefType);
    Value size = LLVM::ConstantOp::create(rewriter, loc, i64Ty, byteWidth);
    // Use a memmove rather than a memcpy just in case the arrays alias.
    LLVM::MemmoveOp::create(rewriter, loc, adaptor.getInput(),
                            adaptor.getSource(), size,
                            /*isVolatile=*/false);
    rewriter.replaceOp(op, adaptor.getInput());
    return success();
  }
};

static Value loadArrayRefAsArray(ImplicitLocOpBuilder &builder, Value arrayRef,
                                 ArrayRefType arrayRefType,
                                 LLVM::LLVMArrayType llvmType) {
  auto i8Ty = builder.getI8Type();
  auto ptrTy = LLVM::LLVMPointerType::get(builder.getContext());
  size_t elemByteWidth = computeElementByteWidth(arrayRefType);
  Value v = LLVM::PoisonOp::create(builder, llvmType);
  int32_t size = arrayRefType.getNumElements();
  for (int32_t i = 0; i < size; i++) {
    int32_t byteOffset = i * elemByteWidth;
    Value gep = LLVM::GEPOp::create(builder, ptrTy, i8Ty, arrayRef,
                                    LLVM::GEPArg{byteOffset});
    Value load = LLVM::LoadOp::create(builder, llvmType.getElementType(), gep);
    v = LLVM::InsertValueOp::create(builder, v, load, i);
  }
  return v;
}

static void storeArrayAsArrayRef(ImplicitLocOpBuilder &builder, Value array,
                                 Value arrayRef, ArrayRefType arrayRefType) {
  auto i8Ty = builder.getI8Type();
  auto ptrTy = LLVM::LLVMPointerType::get(builder.getContext());
  size_t elemByteWidth = computeElementByteWidth(arrayRefType);
  int32_t size = arrayRefType.getNumElements();
  for (int32_t i = 0; i < size; i++) {
    int32_t byteOffset = i * elemByteWidth;
    Value gep = LLVM::GEPOp::create(builder, ptrTy, i8Ty, arrayRef,
                                    LLVM::GEPArg{byteOffset});
    Value val = LLVM::ExtractValueOp::create(builder, array, i);
    LLVM::StoreOp::create(builder, val, gep);
  }
}

struct ArrayRefToLLVMArrayOpLowering
    : public OpConversionPattern<UnrealizedConversionCastOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(UnrealizedConversionCastOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!isa<ArrayRefType>(op.getOperand(0).getType()) ||
        !isa<LLVM::LLVMArrayType>(op.getResult(0).getType())) {
      return failure();
    }

    ImplicitLocOpBuilder b(op.getLoc(), rewriter);
    Value loaded = loadArrayRefAsArray(
        b, adaptor.getInputs().front(),
        cast<ArrayRefType>(op.getOperand(0).getType()),
        cast<LLVM::LLVMArrayType>(op.getResult(0).getType()));
    rewriter.replaceOp(op, loaded);
    return success();
  }
};

struct ArrayRefToArrayOpLowering
    : public OpConversionPattern<ArrayRefToArrayOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(ArrayRefToArrayOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type resultType = getTypeConverter()->convertType(op.getResult().getType());
    ImplicitLocOpBuilder b(op.getLoc(), rewriter);
    Value loaded = loadArrayRefAsArray(
        b, adaptor.getInput(), cast<ArrayRefType>(op.getInput().getType()),
        cast<LLVM::LLVMArrayType>(resultType));
    rewriter.replaceOp(op, loaded);
    return success();
  }
};

struct ArrayRefFromArrayOpLowering
    : public OpConversionPattern<ArrayRefFromArrayOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(ArrayRefFromArrayOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    ImplicitLocOpBuilder b(op.getLoc(), rewriter);
    storeArrayAsArrayRef(b, adaptor.getArray(), adaptor.getInput(),
                         cast<ArrayRefType>(op.getInput().getType()));
    rewriter.replaceOp(op, adaptor.getInput());
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Pass Implementation
//===----------------------------------------------------------------------===//

namespace {
struct LowerArcToLLVMPass
    : public circt::impl::LowerArcToLLVMBase<LowerArcToLLVMPass> {
  void runOnOperation() override;
};
} // namespace

void LowerArcToLLVMPass::runOnOperation() {
  // Add `dereferenceable(<N>)` attributes to all function arguments that take
  // ArrayRefTypes.
  for (func::FuncOp func : getOperation().getOps<func::FuncOp>()) {
    for (int i = 0, e = func.getNumArguments(); i != e; ++i) {
      if (auto arrayRefType =
              dyn_cast<ArrayRefType>(func.getArgumentTypes()[i])) {
        size_t byteWidth = computeByteWidth(arrayRefType);
        Builder builder(&getContext());
        func.setArgAttr(i, LLVM::LLVMDialect::getDereferenceableAttrName(),
                        builder.getI64IntegerAttr(byteWidth));
      }
    }
  }

  // Lower `scf.if`, `scf.for`, and `arc.execute` ops to CF ahead of the
  // dialect conversion. Lowering such an op splits its block, which moves all
  // operations after it into a new block. The conversion visits operations in
  // pre-order, such that a block with N such ops moves O(N^2) operations, which
  // dominates the lowering of large models. Lowering them in reverse pre-order
  // instead, the last op of a block first, only moves the operations up to the
  // next op already lowered. Only ops nested in nothing but other such ops are
  // lowered here; the conversion lowers the others in the order their patterns
  // expect.
  {
    SmallVector<Operation *> scfOps;
    for (auto &bodyOp : getOperation().getOps()) {
      if (!isa<FunctionOpInterface, arc::ModelOp>(bodyOp))
        continue;
      for (auto &region : bodyOp.getRegions())
        region.walk<WalkOrder::PreOrder>([&](Operation *op) {
          if (!isa<scf::IfOp, scf::ForOp, arc::ExecuteOp>(op))
            return WalkResult::skip();
          scfOps.push_back(op);
          return WalkResult::advance();
        });
    }
    RewritePatternSet scfPatterns(&getContext());
    populateSCFToControlFlowConversionPatterns(scfPatterns);
    scfPatterns.add<ExecuteOpToCF>(&getContext());
    // The driver processes the ops starting with the last one in the list.
    GreedyRewriteConfig config;
    config.setStrictness(GreedyRewriteStrictness::ExistingOps)
        .enableFolding(false);
    (void)applyOpPatternsGreedily(scfOps, std::move(scfPatterns), config);
  }

  // Collect the symbols in the root op such that the HW-to-LLVM lowering can
  // create LLVM globals with non-colliding names.
  Namespace globals;
  SymbolCache cache;
  cache.addDefinitions(getOperation());
  globals.add(cache);

  // Setup the conversion target. Explicitly mark `scf.yield` legal since it
  // does not have a conversion itself, which would cause it to fail
  // legalization and for the conversion to abort. (It relies on its parent op's
  // conversion to remove it.)
  LLVMConversionTarget target(getContext());
  target.addLegalOp<mlir::ModuleOp>();
  target.addLegalOp<scf::YieldOp>(); // quirk of SCF dialect conversion

  // Mark sim::Format*Op as legal. These are not converted to LLVM, but the
  // lowering of sim::PrintFormattedOp walks them to build up its format string.
  // They are all marked Pure so are removed after the conversion.
  target.addLegalOp<sim::FormatLiteralOp, sim::FormatDecOp, sim::FormatHexOp,
                    sim::FormatBinOp, sim::FormatOctOp, sim::FormatCharOp,
                    sim::FormatStringOp, sim::FormatStringConcatOp>();

  // Setup the arc dialect type conversion.
  LLVMTypeConverter converter(&getContext());
  converter.addConversion([&](seq::ClockType type) {
    return IntegerType::get(type.getContext(), 1);
  });
  converter.addConversion([&](StorageType type) {
    return LLVM::LLVMPointerType::get(type.getContext());
  });
  // Dynamic strings are represented as a pointer to an immutable,
  // NUL-terminated string. A null pointer represents the empty string.
  converter.addConversion([&](sim::DynamicStringType type) {
    return LLVM::LLVMPointerType::get(type.getContext());
  });
  // Scans are represented as a pointer to a scanner managed by the runtime
  // library.
  converter.addConversion([&](sim::ScanCursorType type) {
    return LLVM::LLVMPointerType::get(type.getContext());
  });
  // Associative arrays are represented as a pointer to a handle managed by the
  // runtime library. A null pointer represents the empty array.
  converter.addConversion([&](sim::AssocArrayType type) {
    return LLVM::LLVMPointerType::get(type.getContext());
  });
  // Queues are represented as a pointer to a list managed by the runtime
  // library. A null pointer represents the empty queue.
  converter.addConversion([&](sim::QueueType type) {
    return LLVM::LLVMPointerType::get(type.getContext());
  });
  converter.addConversion([&](ContextType type) {
    return LLVM::LLVMPointerType::get(type.getContext());
  });
  converter.addConversion([&](MemoryType type) {
    return LLVM::LLVMPointerType::get(type.getContext());
  });
  converter.addConversion([&](StateType type) {
    return LLVM::LLVMPointerType::get(type.getContext());
  });
  converter.addConversion([&](SimModelInstanceType type) {
    return LLVM::LLVMPointerType::get(type.getContext());
  });
  converter.addConversion([&](sim::FormatStringType type) {
    return LLVM::LLVMPointerType::get(type.getContext());
  });
  converter.addConversion([&](sim::OutputStreamType type) {
    return LLVM::LLVMPointerType::get(type.getContext());
  });
  converter.addConversion([&](llhd::TimeType type) {
    // LLHD time is represented as i64 femtoseconds.
    return IntegerType::get(type.getContext(), 64);
  });
  converter.addConversion([&](ArrayRefType type) {
    return LLVM::LLVMPointerType::get(type.getContext());
  });

  // Convert an UnrealizedConversionCastOp from !arc.arrayref<T> to
  // !llvm.array<T>. These are inserted by the InsertRuntime pass.
  target.addDynamicallyLegalOp<UnrealizedConversionCastOp>([&](Operation *op) {
    Type src = op->getOperand(0).getType();
    Type dst = op->getResult(0).getType();
    bool needsConvert = isa<ArrayRefType>(src) && isa<LLVM::LLVMArrayType>(dst);
    return !needsConvert;
  });

  // Setup the conversion patterns.
  ConversionPatternSet patterns(&getContext(), converter);

  // MLIR patterns.
  populateSCFToControlFlowConversionPatterns(patterns);
  populateFuncToLLVMConversionPatterns(converter, patterns);
  cf::populateControlFlowToLLVMConversionPatterns(converter, patterns);
  arith::populateArithToLLVMConversionPatterns(converter, patterns);
  index::populateIndexToLLVMConversionPatterns(converter, patterns);
  ub::populateUBToLLVMConversionPatterns(converter, patterns);
  populateAnyFunctionOpInterfaceTypeConversionPattern(patterns, converter);

  // CIRCT patterns.
  DataLayout layout = DataLayout::closest(getOperation());
  DenseMap<std::pair<Type, ArrayAttr>, LLVM::GlobalOp> constAggregateGlobalsMap;
  populateHWToLLVMTypeConversions(converter, layout);
  std::optional<HWToLLVMArraySpillCache> spillCacheOpt =
      HWToLLVMArraySpillCache();
  {
    OpBuilder spillBuilder(getOperation());
    spillCacheOpt->spillNonHWOps(spillBuilder, converter, getOperation());
  }
  populateHWToLLVMConversionPatterns(converter, patterns, globals,
                                     constAggregateGlobalsMap, spillCacheOpt);

  populateCombToArithConversionPatterns(converter, patterns);
  populateCombToLLVMConversionPatterns(converter, patterns);

  // Arc patterns.
  // clang-format off
  patterns.add<
    AllocMemoryOpLowering,
    AllocStateLikeOpLowering<arc::AllocStateOp>,
    AllocStateLikeOpLowering<arc::RootInputOp>,
    AllocStateLikeOpLowering<arc::RootOutputOp>,
    AllocStorageOpLowering,
    AsContextOpLowering,
    ClockGateOpLowering,
    ClockInvOpLowering,
    ConstantTimeOpLowering,
    CurrentTimeOpLowering,
    DumpVarsOpLowering,
    SVFOpenOpLowering,
    SVFReadOpLowering,
    SVFGetsOpLowering,
    ScanIntOpLowering,
    ScanStrOpLowering,
    ScanCharOpLowering,
    SystemOpLowering,
    SVReadMemOpLowering,
    SVWriteMemOpLowering,
    ArrayRefReadMemoryFileOpLowering,
    GetNextWakeupOpLowering,
    IsTerminatedOpLowering,
    IntToTimeOpLowering,
    MemoryReadOpLowering,
    MemoryWriteOpLowering,
    ModelOpLowering,
    ReplaceOpWithInputPattern<seq::ToClockOp>,
    ReplaceOpWithInputPattern<seq::FromClockOp>,
    RuntimeModelOpLowering,
    SeqConstClockLowering,
    SetNextWakeupOpLowering,
    SimSetTimeOpLowering,
    StateReadOpLowering,
    StateWriteOpLowering,
    StateReadElementOpLowering,
    StateWriteElementOpLowering,
    StorageGetOpLowering,
    TerminateOpLowering,
    TimeToIntOpLowering,
    ZeroCountOpLowering,
    ArrayRefCreateOpLowering,
    ArrayRefAllocOpLowering,
    ArrayRefGetOpLowering,
    ArrayRefInjectOpLowering,
    ArrayRefSliceOpLowering,
    ArrayRefCopyOpLowering,
    ArrayRefToLLVMArrayOpLowering,
    ArrayRefToArrayOpLowering,
    ArrayRefFromArrayOpLowering
  >(converter, &getContext());
  // clang-format on
  patterns.add<ExecuteOp>(convert);

  StringCache stringCache;
  patterns.add<DumpFileOpLowering, PlusArgsTestOpLowering,
               PlusArgsValueOpLowering, SimEmitValueOpLowering,
               SimPrintFormattedProcOpLowering, StringConstantOpLowering,
               FormatToStringOpLowering, StringConcatOpLowering>(
      converter, &getContext(), stringCache);
  patterns.add<QueueEmptyOpLowering, QueueSizeOpLowering,
               QueuePushOpLowering<sim::QueuePushBackOp, false>,
               QueuePushOpLowering<sim::QueuePushFrontOp, true>,
               QueuePopOpLowering<sim::QueuePopBackOp, false>,
               QueuePopOpLowering<sim::QueuePopFrontOp, true>,
               QueueGetOpLowering, QueueDeleteOpLowering, QueueCmpOpLowering,
               QueueSliceOpLowering, QueueConcatOpLowering,
               QueueResizeOpLowering, QueueFromArrayOpLowering>(converter,
                                                                &getContext());
  patterns.add<QueueSetOpLowering<sim::QueueSetOp>>(
      converter, &getContext(), runtime::APICallbacks::symNameQueueSet);
  patterns.add<QueueSetOpLowering<sim::QueueInsertOp>>(
      converter, &getContext(), runtime::APICallbacks::symNameQueueInsert);
  patterns.add<AssocArrayEmptyOpLowering, AssocArrayGetOpLowering,
               AssocArrayDeleteOpLowering, AssocArrayExistsOpLowering,
               AssocArraySizeOpLowering, AssocArrayCmpOpLowering,
               AssocArrayOwnOpLowering, AssocArrayIdenticalOpLowering>(
      converter, &getContext());
  patterns.add<AssocArraySetOpLowering<sim::AssocArraySetOp>>(
      converter, &getContext(), runtime::APICallbacks::symNameAssocSet);
  patterns.add<AssocArraySetOpLowering<arc::AssocArraySetInPlaceOp>>(
      converter, &getContext(), runtime::APICallbacks::symNameAssocSetInPlace);
  patterns.add<AssocArrayEndpointOpLowering<sim::AssocArrayFirstOp>>(
      converter, &getContext(), runtime::APICallbacks::symNameAssocFirst);
  patterns.add<AssocArrayEndpointOpLowering<sim::AssocArrayLastOp>>(
      converter, &getContext(), runtime::APICallbacks::symNameAssocLast);
  patterns.add<AssocArrayStepOpLowering<sim::AssocArrayNextOp>>(
      converter, &getContext(), runtime::APICallbacks::symNameAssocNext);
  patterns.add<AssocArrayStepOpLowering<sim::AssocArrayPrevOp>>(
      converter, &getContext(), runtime::APICallbacks::symNameAssocPrev);
  patterns.add<DPICallOpLowering, StringCmpOpLowering, IntToStringOpLowering,
               StringToIntOpLowering, StringSubstrOpLowering,
               StringChangeCaseOpLowering<sim::StringToUpperOp, true>,
               StringChangeCaseOpLowering<sim::StringToLowerOp, false>>(
      converter, &getContext());
  patterns.add<RuntimeCallLowering<sim::StringLengthOp>>(
      converter, &getContext(), runtime::APICallbacks::symNameStringLength);
  patterns.add<RuntimeCallLowering<sim::StringCompareOp>>(
      converter, &getContext(), runtime::APICallbacks::symNameStringCompare);
  patterns.add<RuntimeCallLowering<sim::StringGetOp>>(
      converter, &getContext(), runtime::APICallbacks::symNameStringGet);
  patterns.add<RuntimeCallLowering<sim::SVFCloseOp>>(
      converter, &getContext(), runtime::APICallbacks::symNameFclose);
  patterns.add<RuntimeCallLowering<sim::SVFEofOp>>(
      converter, &getContext(), runtime::APICallbacks::symNameFeof);
  patterns.add<RuntimeCallLowering<sim::ScanBeginStringOp>>(
      converter, &getContext(), runtime::APICallbacks::symNameScanBeginString);
  patterns.add<RuntimeCallLowering<sim::ScanBeginFileOp>>(
      converter, &getContext(), runtime::APICallbacks::symNameScanBeginFile);
  patterns.add<RuntimeCallLowering<sim::ScanEndOp>>(
      converter, &getContext(), runtime::APICallbacks::symNameScanEnd);
  patterns.add<ScanLiteralOpLowering>(converter, &getContext(), stringCache);
  patterns.add<RuntimeCallLowering<sim::SVChannelToOutputStreamOp>>(
      converter, &getContext(), runtime::APICallbacks::symNameGetFileStream);
  patterns.add<RuntimeCallLowering<sim::FlushOp>>(
      converter, &getContext(), runtime::APICallbacks::symNameFlushStream);
  patterns.add<RuntimeCallLowering<sim::SVFFlushAllOp>>(
      converter, &getContext(), runtime::APICallbacks::symNameFlushAll);
  patterns.add<SimStreamOpLowering<sim::StdoutStreamOp>>(
      converter, &getContext(), runtime::APICallbacks::symNameGetStdoutStream);
  patterns.add<SimStreamOpLowering<sim::StderrStreamOp>>(
      converter, &getContext(), runtime::APICallbacks::symNameGetStderrStream);

  auto &modelInfo = getAnalysis<ModelInfoAnalysis>();
  llvm::DenseMap<StringRef, ModelInfoMap> modelMap(modelInfo.infoMap.size());
  for (auto &[_, modelInfo] : modelInfo.infoMap) {
    llvm::DenseMap<StringRef, StateInfo> states(modelInfo.states.size());
    for (StateInfo &stateInfo : modelInfo.states)
      states.insert({stateInfo.name, stateInfo});
    modelMap.insert({modelInfo.name,
                     ModelInfoMap{modelInfo.numStateBytes, std::move(states),
                                  modelInfo.initialFnSym, modelInfo.evalFnSym,
                                  modelInfo.finalFnSym}});
  }

  patterns.add<SimInstantiateOpLowering, SimSetInputOpLowering,
               SimGetPortOpLowering, SimStepOpLowering>(
      converter, &getContext(), modelMap);

  // Apply the conversion.
  ConversionConfig config;
  config.allowPatternRollback = false;
  if (failed(applyFullConversion(getOperation(), target, std::move(patterns),
                                 config)))
    signalPassFailure();
}

std::unique_ptr<OperationPass<ModuleOp>> circt::createLowerArcToLLVMPass() {
  return std::make_unique<LowerArcToLLVMPass>();
}
