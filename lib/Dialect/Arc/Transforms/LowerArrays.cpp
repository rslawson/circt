//===- LowerArrays.cpp ----------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include <cassert>
#include <utility>

#include "circt/Dialect/Arc/ArcOps.h"
#include "circt/Dialect/Arc/ArcPasses.h"
#include "circt/Dialect/Arc/ArcTypes.h"
#include "circt/Dialect/Comb/CombOps.h"
#include "circt/Dialect/HW/HWOps.h"
#include "circt/Dialect/HW/HWTypes.h"
#include "circt/Dialect/Sim/SimOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/Transforms/StructuralTypeConversions.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Value.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#define DEBUG_TYPE "arc-lower-arrays"

namespace circt {
namespace arc {
#define GEN_PASS_DEF_LOWERARRAYS
#include "circt/Dialect/Arc/ArcPasses.h.inc"
} // namespace arc
} // namespace circt

using namespace mlir;
using namespace circt;
using namespace arc;
using namespace hw;
using ::llvm::enumerate;

//===----------------------------------------------------------------------===//
// Pass Implementation
//===----------------------------------------------------------------------===//

namespace {
struct LowerArraysPass : public arc::impl::LowerArraysBase<LowerArraysPass> {
  LowerArraysPass() = default;
  LowerArraysPass(const LowerArraysPass &pass) : LowerArraysPass() {}

  void runOnOperation() override;
};

Value asIndex(Value value, OpBuilder &builder) {
  Location loc = builder.getUnknownLoc();
  if (Operation *parent = value.getDefiningOp()) {
    loc = parent->getLoc();
  }
  return arith::IndexCastUIOp::create(builder, loc, builder.getIndexType(),
                                      value);
}

Value cloneArrayRef(Value value, OpBuilder &builder, Location loc) {
  Value newAlloc = ArrayRefAllocOp::create(builder, loc, value.getType(), {});
  return ArrayRefCopyOp::create(builder, loc, newAlloc, value);
}

struct ConvertFunc : public OpConversionPattern<func::FuncOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(func::FuncOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    const TypeConverter &converter = *getTypeConverter();
    TypeConverter::SignatureConversion conversion(op.getNumArguments());

    SmallVector<Type> newArgTypes;
    SmallVector<Type> newResultTypes;

    // Any results that become array references also become parameters.
    // Nested arrays remain arrays.
    for (Type resultType : op.getResultTypes()) {
      Type newType = converter.convertType(resultType);
      if (isa<ArrayRefType>(newType)) {
        conversion.addInputs(newType);
        newArgTypes.push_back(newType);
      }
    }

    if (failed(converter.convertTypes(op.getArgumentTypes(), newArgTypes)) ||
        failed(converter.convertTypes(op.getResultTypes(), newResultTypes))) {
      return failure();
    }

    if (failed(converter.convertSignatureArgs(op.getArgumentTypes(),
                                              conversion)) ||
        failed(rewriter.convertRegionTypes(&op.getBody(), converter,
                                           &conversion))) {
      return failure();
    }

    rewriter.modifyOpInPlace(op, [&] {
      op.setType(FunctionType::get(getContext(), newArgTypes, newResultTypes));
    });

    return success();
  }
};

struct ConvertReturn : public OpConversionPattern<func::ReturnOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(func::ReturnOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    func::FuncOp func = op->getParentOfType<func::FuncOp>();
    int sretIndex = 0;
    SmallVector<Value> newOperands;
    for (Value operand : adaptor.getOperands()) {
      if (isa<ArrayRefType>(operand.getType())) {
        Value arg = func.getArgument(sretIndex++);
        Value copy =
            ArrayRefCopyOp::create(rewriter, op.getLoc(), arg, operand);
        newOperands.push_back(copy);
      } else {
        newOperands.push_back(operand);
      }
    }
    rewriter.modifyOpInPlace(op, [&] { op->setOperands(newOperands); });
    return success();
  }
};

struct ConvertCall : public OpConversionPattern<func::CallOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(func::CallOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    SmallVector<Value> newOperands;
    for (Type resultType : op.getResultTypes()) {
      // Nested arrays remain arrays and are returned by value.
      auto arrayRefType =
          dyn_cast<ArrayRefType>(getTypeConverter()->convertType(resultType));
      if (!arrayRefType)
        continue;
      Value alloc =
          ArrayRefAllocOp::create(rewriter, op.getLoc(), arrayRefType, {});
      newOperands.push_back(alloc);
    }
    for (Value operand : adaptor.getOperands()) {
      newOperands.push_back(operand);
    }

    SmallVector<Type> resultTypes;
    if (failed(getTypeConverter()->convertTypes(op.getResultTypes(),
                                                resultTypes))) {
      return failure();
    }

    auto newCall = func::CallOp::create(rewriter, op.getLoc(), op.getCallee(),
                                        resultTypes, newOperands);
    newCall->setDiscardableAttrs(op->getDiscardableAttrDictionary());

    rewriter.replaceOp(op, newCall);
    return success();
  }
};

struct ConvertAggregateConstant
    : public OpConversionPattern<AggregateConstantOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(AggregateConstantOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto newType =
        cast<ArrayRefType>(getTypeConverter()->convertType(op.getType()));
    Value newOp = ArrayRefAllocOp::create(rewriter, op.getLoc(), newType,
                                          op.getFieldsAttr());
    rewriter.replaceOp(op, newOp);
    return success();
  }
};

struct ConvertArrayGet : public OpConversionPattern<ArrayGetOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(hw::ArrayGetOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type resultType = getTypeConverter()->convertType(op.getType());
    Value index = asIndex(op.getIndex(), rewriter);
    Value newOp = ArrayRefGetOp::create(rewriter, op.getLoc(), resultType,
                                        adaptor.getInput(), index);
    rewriter.replaceOp(op, newOp);
    return success();
  }
};

struct ConvertArrayInject : public OpConversionPattern<ArrayInjectOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(ArrayInjectOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value index = asIndex(op.getIndex(), rewriter);
    Value dest = cloneArrayRef(adaptor.getInput(), rewriter, op.getLoc());
    Value newOp =
        ArrayRefInjectOp::create(rewriter, op.getLoc(), dest.getType(), dest,
                                 index, adaptor.getElement());
    rewriter.replaceOp(op, newOp);
    return success();
  }
};

/// Lower loading a memory from a file to an in-place update of a copy of the
/// memory, instead of passing the memory by value. Memories read from a state
/// and written back to it are updated in place in the state.
struct ConvertSVReadMem : public OpConversionPattern<sim::SVReadMemOp> {
  ConvertSVReadMem(const TypeConverter &converter, MLIRContext *context,
                   const DenseSet<Operation *> &inPlaceOps)
      : OpConversionPattern(converter, context), inPlaceOps(inPlaceOps) {}

  LogicalResult
  matchAndRewrite(sim::SVReadMemOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!isa<ArrayRefType>(adaptor.getMemory().getType()))
      return failure();
    Value dest = adaptor.getMemory();
    if (!inPlaceOps.contains(op))
      dest = cloneArrayRef(dest, rewriter, op.getLoc());
    ArrayRefReadMemoryFileOp::create(
        rewriter, op.getLoc(), adaptor.getFilename(), dest, op.getIsBinary(),
        op.getDimDescending()[0], op.getDimLows()[0], adaptor.getStartAddr(),
        adaptor.getFinishAddr());
    rewriter.replaceOp(op, dest);
    return success();
  }

  const DenseSet<Operation *> &inPlaceOps;
};

struct ConvertArraySlice : public OpConversionPattern<ArraySliceOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(ArraySliceOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // Because we're converting from value semantics we can assume that the
    // input buffer is immutable, so we don't need to copy it.
    Value index = asIndex(op.getLowIndex(), rewriter);
    Type destType = getTypeConverter()->convertType(op.getType());
    Value newOp = ArrayRefSliceOp::create(rewriter, op.getLoc(), destType,
                                          adaptor.getInput(), index);
    rewriter.replaceOp(op, newOp);
    return success();
  }
};

struct ConvertArrayConcat : public OpConversionPattern<ArrayConcatOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(ArrayConcatOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type destType = getTypeConverter()->convertType(op.getType());
    Value dest = ArrayRefAllocOp::create(rewriter, op.getLoc(), destType, {});

    // ArrayConcatOp's operands are ordered from most significant to least
    // significant.
    int offset = cast<ArrayRefType>(destType).getNumElements();
    for (Value operand : adaptor.getOperands()) {
      offset -= cast<ArrayRefType>(operand.getType()).getNumElements();
      Value index =
          arith::ConstantIndexOp::create(rewriter, op.getLoc(), offset);
      Value destSlice = ArrayRefSliceOp::create(rewriter, op.getLoc(),
                                                operand.getType(), dest, index);
      ArrayRefCopyOp::create(rewriter, op.getLoc(), destSlice, operand);
    }
    assert(offset == 0);
    rewriter.replaceOp(op, dest);
    return success();
  }
};

struct ConvertArrayCreate : public OpConversionPattern<ArrayCreateOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(ArrayCreateOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type newType = getTypeConverter()->convertType(op.getType());
    Value alloc = ArrayRefAllocOp::create(rewriter, op.getLoc(), newType, {});
    Value create = ArrayRefCreateOp::create(rewriter, op.getLoc(), newType,
                                            alloc, adaptor.getInputs());
    rewriter.replaceOp(op, create);
    return success();
  }
};

struct ConvertStorageGet : public OpConversionPattern<StorageGetOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(StorageGetOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto result = convertOpResultTypes(op, adaptor.getOperands(),
                                       *getTypeConverter(), rewriter);
    if (failed(result))
      return failure();

    rewriter.replaceOp(op, *result);
    return success();
  }
};

struct ConvertMux : public OpConversionPattern<comb::MuxOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(comb::MuxOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type newType = getTypeConverter()->convertType(op.getType());
    Value newOp = arith::SelectOp::create(
        rewriter, op.getLoc(), newType, adaptor.getCond(),
        adaptor.getTrueValue(), adaptor.getFalseValue());
    rewriter.replaceOp(op, newOp);
    return success();
  }
};

// Identifies a return of an ArrayRef that is defined by an ArrayRefAllocOp,
// and replaces the alloc with the sret buffer. Also removes the copy.
struct OptimizeReturnOfAlloc : public OpRewritePattern<func::ReturnOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(func::ReturnOp op,
                                PatternRewriter &rewriter) const override {
    auto funcOp = op->getParentOfType<func::FuncOp>();
    bool changed = false;

    // Iterate over all pairs of (result, sret-buffer). The sret buffers are
    // always the initial function arguments, and every !arc.arrayref<T>
    // result has one sret buffer associated with it.
    auto args = funcOp.getArguments();
    auto results =
        llvm::make_filter_range(op->getOpOperands(), [](OpOperand &operand) {
          return isa<ArrayRefType>(operand.get().getType());
        });

    for (auto [arg, result] : llvm::zip(args, results)) {
      Value resultValue = result.get();
      auto copy = resultValue.getDefiningOp<ArrayRefCopyOp>();
      if (!copy || copy.getInput() != arg)
        continue;
      ArrayRefAllocOp alloc = getUltimatelyDefiningAlloc(copy.getSource());
      if (!alloc || alloc.getInit())
        continue;
      // Note that `result` is a structured binding, which cannot be implicitly
      // captured until C++20.
      rewriter.modifyOpInPlace(
          op, [&, &result = result] { result.set(copy.getSource()); });
      rewriter.replaceAllUsesWith(alloc, arg);
      rewriter.eraseOp(alloc);
      rewriter.eraseOp(copy);
      changed = true;
    }
    return success(changed);
  }

  ArrayRefAllocOp getUltimatelyDefiningAlloc(Value value) const {
    if (!isa<ArrayRefType>(value.getType()))
      return nullptr;
    while (value) {
      Operation *op = value.getDefiningOp();
      if (!op)
        return nullptr;

      if (auto alloc = dyn_cast<ArrayRefAllocOp>(op))
        return alloc;

      value =
          TypeSwitch<Operation *, Value>(op)
              .Case<ArrayRefCopyOp>([&](auto copy) { return copy.getInput(); })
              .Case<ArrayRefInjectOp>(
                  [&](auto inject) { return inject.getInput(); })
              .Case<ArrayRefFromArrayOp>(
                  [&](auto fromArray) { return fromArray.getInput(); })
              .Case<func::CallOp>([&](auto call) {
                OpResult result = cast<OpResult>(value);
                return call.getOperand(result.getResultNumber());
              })
              .Default([&](Operation *) { return nullptr; });
    }
    return nullptr;
  }
};

struct ConvertStateRead : public OpConversionPattern<StateReadOp> {
  ConvertStateRead(const TypeConverter &converter, MLIRContext *context,
                   const DenseSet<Operation *> &inPlaceOps)
      : OpConversionPattern(converter, context), inPlaceOps(inPlaceOps) {}

  LogicalResult
  matchAndRewrite(StateReadOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto result = convertOpResultTypes(op, adaptor.getOperands(),
                                       *this->getTypeConverter(), rewriter);
    if (failed(result))
      return failure();

    // For correctness we need to copy the read state into a local array,
    // unless it is updated in place.
    Value resultValue = result.value()->getResult(0);
    if (!inPlaceOps.contains(op))
      resultValue = cloneArrayRef(resultValue, rewriter, op.getLoc());
    rewriter.replaceOp(op, resultValue);
    return success();
  }

  const DenseSet<Operation *> &inPlaceOps;
};

/// Writes of a state updated in place are redundant.
struct ConvertStateWrite : public OpConversionPattern<StateWriteOp> {
  ConvertStateWrite(const TypeConverter &converter, MLIRContext *context,
                    const DenseSet<Operation *> &inPlaceOps)
      : OpConversionPattern(converter, context), inPlaceOps(inPlaceOps) {}

  LogicalResult
  matchAndRewrite(StateWriteOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (inPlaceOps.contains(op)) {
      rewriter.eraseOp(op);
      return success();
    }
    auto result = convertOpResultTypes(op, adaptor.getOperands(),
                                       *this->getTypeConverter(), rewriter);
    if (failed(result))
      return failure();
    rewriter.replaceOp(op, *result);
    return success();
  }

  const DenseSet<Operation *> &inPlaceOps;
};

/// Read individual elements of a state directly, where an array read from the
/// state is only used to extract elements, with nothing in between accessing
/// memory. Otherwise the entire array is copied, which for large memories may
/// not fit on the stack.
static void readStateElements(Operation *root) {
  SmallVector<StateReadOp> readOps;
  root->walk([&](StateReadOp op) {
    if (auto type = dyn_cast<ArrayType>(op.getType()))
      if (!isa<ArrayType>(type.getElementType()))
        readOps.push_back(op);
  });
  for (auto readOp : readOps) {
    for (auto *user : llvm::make_early_inc_range(readOp->getUsers())) {
      auto getOp = dyn_cast<ArrayGetOp>(user);
      if (!getOp || getOp->getBlock() != readOp->getBlock() ||
          getOp->isBeforeInBlock(readOp))
        continue;
      bool accessesMemory = false;
      for (auto *between = readOp->getNextNode(); between != getOp;
           between = between->getNextNode())
        if (!isMemoryEffectFree(between)) {
          accessesMemory = true;
          break;
        }
      if (accessesMemory)
        continue;
      OpBuilder builder(getOp);
      auto elementOp =
          StateReadElementOp::create(builder, getOp.getLoc(), getOp.getType(),
                                     readOp.getState(), getOp.getIndex());
      getOp.replaceAllUsesWith(elementOp.getResult());
      getOp.erase();
    }
    if (readOp->use_empty())
      readOp.erase();
  }
}

/// Find memories loaded from a file that are read from a state and written back
/// to the same state, with nothing in between accessing memory. These can be
/// loaded in place in the state, rather than in a copy of the memory, which for
/// large memories may not fit on the stack. Adds the state read, the load, and
/// the state write to `inPlaceOps`.
static void findInPlaceReadMems(Operation *root,
                                DenseSet<Operation *> &inPlaceOps) {
  root->walk([&](sim::SVReadMemOp op) {
    auto readOp = op.getMemory().getDefiningOp<StateReadOp>();
    if (!readOp || !readOp->hasOneUse() || !op->hasOneUse())
      return;
    auto writeOp = dyn_cast<StateWriteOp>(*op->user_begin());
    if (!writeOp || writeOp.getState() != readOp.getState() ||
        writeOp.getTraceTapModel() || readOp->getBlock() != op->getBlock() ||
        writeOp->getBlock() != op->getBlock() || writeOp->isBeforeInBlock(op) ||
        op->isBeforeInBlock(readOp))
      return;
    for (auto *between = readOp->getNextNode(); between != writeOp;
         between = between->getNextNode())
      if (between != op && !isMemoryEffectFree(between))
        return;
    inPlaceOps.insert(readOp);
    inPlaceOps.insert(op);
    inPlaceOps.insert(writeOp);
  });
}

template <typename Op>
struct ConvertTrivially : public OpConversionPattern<Op> {
  using OpConversionPattern<Op>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(Op op, typename Op::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto result = convertOpResultTypes(op, adaptor.getOperands(),
                                       *this->getTypeConverter(), rewriter);
    if (failed(result))
      return failure();
    rewriter.replaceOp(op, *result);
    return success();
  }
};

using ConvertAllocState = ConvertTrivially<arc::AllocStateOp>;
using ConvertSVWriteMem = ConvertTrivially<sim::SVWriteMemOp>;
using ConvertOutput = ConvertTrivially<arc::OutputOp>;

/// Convert the inputs, results, and body of an `arc.execute`, such as those
/// created for combinational processes with side effects.
struct ConvertExecute : public OpConversionPattern<ExecuteOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(ExecuteOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    SmallVector<Type> resultTypes;
    if (failed(
            getTypeConverter()->convertTypes(op.getResultTypes(), resultTypes)))
      return failure();
    auto newOp = ExecuteOp::create(rewriter, op.getLoc(), resultTypes,
                                   adaptor.getInputs());
    rewriter.inlineRegionBefore(op.getBody(), newOp.getBody(),
                                newOp.getBody().end());
    if (failed(
            rewriter.convertRegionTypes(&newOp.getBody(), *getTypeConverter())))
      return failure();
    rewriter.replaceOp(op, newOp.getResults());
    return success();
  }
};

/// Get the element type of a state holding an array, after conversion.
static Type getStateElementType(Value state) {
  auto type = cast<StateType>(state.getType()).getType();
  if (auto arrayType = dyn_cast<ArrayType>(type))
    return arrayType.getElementType();
  return cast<ArrayRefType>(type).getElementType();
}

/// Elements of states holding nested arrays remain arrays. Convert them from
/// and to array references for the users and producers of the element.
struct ConvertStateReadElement
    : public OpConversionPattern<StateReadElementOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(StateReadElementOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto elementType = getStateElementType(adaptor.getState());
    Value value =
        StateReadElementOp::create(rewriter, op.getLoc(), elementType,
                                   adaptor.getState(), adaptor.getIndex());
    auto resultType = getTypeConverter()->convertType(op.getType());
    if (auto refType = dyn_cast<ArrayRefType>(resultType);
        refType && resultType != elementType) {
      Value alloc = ArrayRefAllocOp::create(rewriter, op.getLoc(), refType, {});
      value = ArrayRefFromArrayOp::create(rewriter, op.getLoc(), refType, alloc,
                                          value);
    }
    rewriter.replaceOp(op, value);
    return success();
  }
};

struct ConvertStateWriteElement
    : public OpConversionPattern<StateWriteElementOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(StateWriteElementOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto elementType = getStateElementType(adaptor.getState());
    Value value = adaptor.getValue();
    if (value.getType() != elementType && isa<ArrayRefType>(value.getType()))
      value =
          ArrayRefToArrayOp::create(rewriter, op.getLoc(), elementType, value);
    rewriter.replaceOpWithNewOp<StateWriteElementOp>(op, adaptor.getState(),
                                                     adaptor.getIndex(), value);
    return success();
  }
};
using ConvertRootInput = ConvertTrivially<arc::RootInputOp>;
using ConvertRootOutput = ConvertTrivially<arc::RootOutputOp>;
using ConvertUnrealizedConversionCast =
    ConvertTrivially<UnrealizedConversionCastOp>;

} // namespace

void LowerArraysPass::runOnOperation() {
  TypeConverter converter;
  ConversionTarget target(getContext());
  RewritePatternSet patterns(&getContext());

  converter.addConversion([](Type type) { return type; });
  converter.addConversion([&converter](ArrayType type) -> Type {
    Type newElem = converter.convertType(type.getElementType());
    // Don't convert nested array types.
    if (newElem != type.getElementType())
      return type;
    return ArrayRefType::get(newElem, type.getNumElements());
  });
  converter.addConversion([&converter](StateType type) {
    return StateType::get(converter.convertType(type.getType()));
  });

  target.addLegalOp<ArrayRefFromArrayOp, ArrayRefToArrayOp>();
  // Memories of integers loaded from files are updated in place. Other memories
  // are lowered from their array value.
  target.addDynamicallyLegalOp<sim::SVReadMemOp>([](sim::SVReadMemOp op) {
    auto arrayType = dyn_cast<ArrayType>(op.getMemory().getType());
    return !arrayType || !isa<IntegerType>(arrayType.getElementType()) ||
           op.getDimLows().size() != 1 || op.getSliceLeft() ||
           op.getEnumValues();
  });
  // Queues are created from array values.
  target.addLegalOp<sim::QueueFromArrayOp>();
  // Arrays within structs or unions always use !hw.array.
  target.addLegalOp<StructCreateOp, StructInjectOp, StructExtractOp,
                    StructExplodeOp, UnionCreateOp, UnionExtractOp>();
  target.markUnknownOpDynamicallyLegal(
      [&](Operation *op) { return converter.isLegal(op); });
  target.addDynamicallyLegalOp<func::FuncOp>([&](func::FuncOp func) {
    FunctionType fty = func.getFunctionType();
    return converter.isLegal(fty.getInputs()) &&
           converter.isLegal(fty.getResults());
  });
  // An ArrayGetOp may legally return an array if the input type was a nested
  // array. Similarly for ArrayCreateOp and ArrayInjectOp.
  target.addDynamicallyLegalOp<ArrayGetOp>([&](ArrayGetOp op) {
    return converter.isLegal(op.getInput().getType());
  });
  // Elements of states holding nested arrays are arrays.
  target.addDynamicallyLegalOp<StateReadElementOp>([&](StateReadElementOp op) {
    return converter.isLegal(op.getState().getType()) &&
           op.getType() == getStateElementType(op.getState());
  });
  target.addDynamicallyLegalOp<StateWriteElementOp>(
      [&](StateWriteElementOp op) {
        return converter.isLegal(op.getState().getType()) &&
               op.getValue().getType() == getStateElementType(op.getState());
      });
  target.addDynamicallyLegalOp<ArrayCreateOp, ArrayInjectOp>(
      [&](Operation *op) {
        return converter.isLegal(op->getResult(0).getType());
      });

  // Produces an ArrayRefType from an ArrayType.
  converter.addTargetMaterialization([&](OpBuilder &b, ArrayRefType type,
                                         ValueRange values, Location loc,
                                         Type fromType) -> Value {
    assert(isa<ArrayType>(fromType));
    Value alloc = ArrayRefAllocOp::create(b, loc, type, {});
    return ArrayRefFromArrayOp::create(b, loc, type, alloc, values.front());
  });

  // Produces an ArrayType from an ArrayRefType.
  converter.addSourceMaterialization([&](OpBuilder &b, ArrayType type,
                                         ValueRange values,
                                         Location loc) -> Value {
    assert(isa<ArrayRefType>(values.front().getType()));
    return ArrayRefToArrayOp::create(b, loc, type, values.front());
  });

  // States are pointers regardless of whether they hold arrays or array
  // references. States nested in aggregates, such as the persisted state of a
  // coroutine, keep their original type and are cast as needed.
  auto castState = [](OpBuilder &b, StateType type, ValueRange values,
                      Location loc) -> Value {
    if (values.size() != 1 || !isa<StateType>(values.front().getType()))
      return {};
    return UnrealizedConversionCastOp::create(b, loc, type, values)
        .getResult(0);
  };
  converter.addSourceMaterialization(castState);
  converter.addTargetMaterialization(castState);
  target.addDynamicallyLegalOp<UnrealizedConversionCastOp>(
      [&](UnrealizedConversionCastOp op) {
        auto isState = [](Type type) { return isa<StateType>(type); };
        return converter.isLegal(op) ||
               (llvm::all_of(op->getOperandTypes(), isState) &&
                llvm::all_of(op->getResultTypes(), isState));
      });

  // Functions may consist of multiple blocks, for example after coroutines
  // have been lowered. Convert the arrays passed between blocks.
  cf::populateCFStructuralTypeConversionsAndLegality(converter, patterns,
                                                     target);

  readStateElements(getOperation());
  DenseSet<Operation *> inPlaceOps;
  findInPlaceReadMems(getOperation(), inPlaceOps);
  patterns.add<
      ConvertFunc, ConvertReturn, ConvertCall, ConvertAggregateConstant,
      ConvertArrayGet, ConvertArrayInject, ConvertArraySlice,
      ConvertArrayConcat, ConvertArrayCreate, ConvertStorageGet, ConvertMux,
      ConvertAllocState, ConvertStateReadElement, ConvertStateWriteElement,
      ConvertSVWriteMem, ConvertExecute, ConvertOutput, ConvertRootInput,
      ConvertRootOutput, ConvertUnrealizedConversionCast>(converter,
                                                          &getContext());
  patterns.add<ConvertSVReadMem, ConvertStateRead, ConvertStateWrite>(
      converter, &getContext(), inPlaceOps);

  ConversionConfig config;
  config.allowPatternRollback = false;
  if (failed(applyPartialConversion(getOperation(), target, std::move(patterns),
                                    config))) {
    return signalPassFailure();
  }

  // Apply some cleanup patterns to optimize away ArrayRefAllocOps. Don't merge
  // identical blocks, which would replace operands that differ between the
  // blocks with block arguments, such as the format strings of prints that
  // can only be lowered if they are known statically.
  RewritePatternSet cleanupPatterns(&getContext());
  cleanupPatterns.add<OptimizeReturnOfAlloc>(&getContext());
  GreedyRewriteConfig cleanupConfig;
  cleanupConfig.setRegionSimplificationLevel(GreedySimplifyRegionLevel::Normal);
  if (failed(applyPatternsGreedily(getOperation(), std::move(cleanupPatterns),
                                   cleanupConfig))) {
    return signalPassFailure();
  }
}
