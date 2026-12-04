//===- SplitFuncs.cpp -----------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "circt/Dialect/Arc/ArcOps.h"
#include "circt/Dialect/Arc/ArcPasses.h"
#include "mlir/Analysis/Liveness.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Value.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/RegionUtils.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/Support/MathExtras.h"
#include <string>

#define DEBUG_TYPE "arc-split-funcs"

namespace circt {
namespace arc {
#define GEN_PASS_DEF_SPLITFUNCS
#include "circt/Dialect/Arc/ArcPasses.h.inc"
} // namespace arc
} // namespace circt

using namespace mlir;
using namespace circt;
using namespace func;

//===----------------------------------------------------------------------===//
// Pass Implementation
//===----------------------------------------------------------------------===//

namespace {
struct SplitFuncsPass : public arc::impl::SplitFuncsBase<SplitFuncsPass> {
  using arc::impl::SplitFuncsBase<SplitFuncsPass>::SplitFuncsBase;
  void runOnOperation() override;
  LogicalResult lowerFunc(FuncOp funcOp);
  void splitEvalFunc(arc::ModelOp modelOp, FuncOp evalFunc);
  void outlineEvalOps(FuncOp evalFunc, ArrayRef<Operation *> ops,
                      unsigned index);

  SymbolTable *symbolTable;
};
} // namespace

void SplitFuncsPass::runOnOperation() {
  symbolTable = &getAnalysis<SymbolTable>();
  if (splitBound == 0) {
    getOperation().emitError(
        "Cannot split functions into functions of size 0.");
    return signalPassFailure();
  }
  // The eval functions of models are split separately, since they access the
  // model's storage.
  DenseMap<FuncOp, arc::ModelOp> evalFuncs;
  for (auto modelOp : getOperation().getOps<arc::ModelOp>())
    if (auto evalFn = modelOp.getEvalFnAttr())
      if (auto funcOp = symbolTable->lookup<FuncOp>(evalFn.getAttr()))
        evalFuncs.insert({funcOp, modelOp});
  for (auto op : llvm::make_early_inc_range(getOperation().getOps<FuncOp>())) {
    // Ignore extern functions
    if (op.isExternal())
      continue;
    if (auto modelOp = evalFuncs.lookup(op)) {
      splitEvalFunc(modelOp, op);
      continue;
    }
    if (failed(lowerFunc(op)))
      return signalPassFailure();
  }
}

//===----------------------------------------------------------------------===//
// Model Eval Functions
//===----------------------------------------------------------------------===//

/// Check whether an op in an eval function only computes the address of a
/// state, memory, or storage, or the context, or a constant. Such ops are
/// recreated in each function split off the eval function rather than passed
/// to it.
static bool isRematerializable(Operation *op) {
  return op->hasTrait<OpTrait::ConstantLike>() ||
         isa<arc::StorageGetOp, arc::AsContextOp>(op);
}

/// Split the eval function of a model into functions with about `splitBound`
/// ops each. A model of a large design results in an eval function that
/// compilers like Clang take a very long time to optimize. The function body is
/// split into consecutive ranges of operations, each of which is moved to a
/// function called in its place. Values used across the ranges are passed
/// through additional states at the end of the model's storage, rather than as
/// arguments and results, of which there would be many.
void SplitFuncsPass::splitEvalFunc(arc::ModelOp modelOp, FuncOp evalFunc) {
  if (!evalFunc.getBody().hasOneBlock())
    return;
  auto &body = evalFunc.getBody().front();
  auto storageArg = body.getArgument(0);

  // Partition the operations into ranges. Storage accesses and constants stay
  // in the eval function, since they are recreated in each function.
  SmallVector<SmallVector<Operation *>> ranges(1);
  DenseMap<Operation *, unsigned> rangeIndices;
  unsigned numOps = 0;
  for (auto &op : body.without_terminator()) {
    if (isRematerializable(&op))
      continue;
    unsigned weight = 0;
    op.walk([&](Operation *) { ++weight; });
    if (numOps + weight > splitBound && !ranges.back().empty()) {
      ranges.emplace_back();
      numOps = 0;
    }
    rangeIndices.insert({&op, ranges.size() - 1});
    ranges.back().push_back(&op);
    numOps += weight;
  }
  // Leave the function alone if it fits into a single function anyway.
  if (ranges.size() < 2)
    return;

  // Find the range an op in the function body or nested in it belongs to.
  auto getRangeIndex = [&](Operation *op) -> std::optional<unsigned> {
    while (op && op->getBlock() != &body)
      op = op->getParentOp();
    auto it = rangeIndices.find(op);
    if (it == rangeIndices.end())
      return std::nullopt;
    return it->second;
  };

  // Allocate states for the values used across ranges at the end of the
  // model's storage, write them at the end of the range defining them, and
  // read them at the beginning of the ranges using them.
  unsigned storageBytes = modelOp.getStorageBytes().value_or(0);
  auto allocBytes = [&](unsigned numBytes) {
    storageBytes = llvm::alignToPowerOf2(
        storageBytes, llvm::bit_ceil(std::min(numBytes, 16U)));
    unsigned offset = storageBytes;
    storageBytes += numBytes;
    return offset;
  };
  OpBuilder builder(modelOp.getContext());
  for (auto [index, range] : llvm::enumerate(ranges)) {
    SmallVector<Operation *> writes;
    for (auto *op : range) {
      for (auto result : op->getResults()) {
        // Group the uses outside this range by the range they are in.
        SmallMapVector<unsigned, SmallVector<OpOperand *>, 4> usesByRange;
        for (auto &use : result.getUses())
          if (auto useIndex = getRangeIndex(use.getOwner());
              useIndex && *useIndex != index)
            usesByRange[*useIndex].push_back(&use);
        if (usesByRange.empty())
          continue;
        // Values without a known size are passed as arguments and results
        // instead.
        auto stateType = arc::StateType::getChecked(
            [] { return InFlightDiagnostic(); }, result.getType());
        if (!stateType || isa<arc::CoroutinePCType, arc::CoroutineStateType>(
                              result.getType()))
          continue;
        auto offset = allocBytes(stateType.getByteWidth());
        builder.setInsertionPointToStart(&body);
        auto state = arc::StorageGetOp::create(
            builder, result.getLoc(), stateType, storageArg,
            builder.getI32IntegerAttr(offset));
        builder.setInsertionPointAfter(range.back());
        writes.push_back(
            arc::StateWriteOp::create(builder, result.getLoc(), state, result));
        for (auto &[useIndex, uses] : usesByRange) {
          builder.setInsertionPoint(ranges[useIndex].front());
          auto read = arc::StateReadOp::create(builder, result.getLoc(), state);
          ranges[useIndex].insert(ranges[useIndex].begin(), read);
          rangeIndices.insert({read, useIndex});
          for (auto *use : uses)
            use->set(read);
        }
      }
    }
    for (auto *write : writes) {
      range.push_back(write);
      rangeIndices.insert({write, index});
    }
  }
  modelOp.setStorageBytes(storageBytes);

  for (auto [index, range] : llvm::enumerate(ranges))
    outlineEvalOps(evalFunc, range, index);
}

/// Move the given consecutive operations of an eval function to a new
/// function, and call it in their place.
void SplitFuncsPass::outlineEvalOps(FuncOp evalFunc, ArrayRef<Operation *> ops,
                                    unsigned index) {
  auto &body = evalFunc.getBody().front();
  auto storageArg = body.getArgument(0);
  DenseSet<Operation *> opSet(ops.begin(), ops.end());

  // Find the op in the function body that contains an op.
  auto getBodyOp = [&](Operation *op) -> Operation * {
    while (op && op->getBlock() != &body)
      op = op->getParentOp();
    return op;
  };
  auto isInside = [&](Value value) {
    Operation *op;
    if (auto arg = dyn_cast<BlockArgument>(value))
      op = arg.getOwner()->getParentOp();
    else
      op = value.getDefiningOp();
    if (op == evalFunc)
      return false;
    return opSet.contains(getBodyOp(op));
  };

  // Collect the values used by the operations that are defined outside of
  // them, and the results of the operations used outside of them.
  SetVector<Value> inputs;
  SetVector<Operation *> rematerialized;
  for (auto *op : ops) {
    op->walk([&](Operation *nestedOp) {
      for (auto operand : nestedOp->getOperands()) {
        if (isInside(operand))
          continue;
        if (auto *defOp = operand.getDefiningOp();
            defOp && isRematerializable(defOp))
          rematerialized.insert(defOp);
        else if (operand != storageArg)
          inputs.insert(operand);
      }
    });
  }
  SmallVector<Value> outputs;
  for (auto *op : ops)
    for (auto result : op->getResults())
      if (llvm::any_of(result.getUsers(), [&](Operation *user) {
            return !opSet.contains(getBodyOp(user));
          }))
        outputs.push_back(result);

  // Create the function.
  OpBuilder builder(evalFunc);
  auto loc = ops.front()->getLoc();
  SmallVector<Type> inputTypes;
  inputTypes.push_back(storageArg.getType());
  for (auto input : inputs)
    inputTypes.push_back(input.getType());
  SmallVector<Type> outputTypes;
  for (auto output : outputs)
    outputTypes.push_back(output.getType());
  auto funcOp =
      FuncOp::create(builder, loc, (evalFunc.getSymName() + Twine(index)).str(),
                     builder.getFunctionType(inputTypes, outputTypes));
  funcOp.setPrivate();
  symbolTable->insert(funcOp); // uniquifies the name
  ++numFuncsCreated;
  auto *funcBlock = funcOp.addEntryBlock();

  // Recreate the storage accesses and constants used by the operations in the
  // function, and map the inputs to its arguments.
  IRMapping mapping;
  mapping.map(storageArg, funcBlock->getArgument(0));
  for (auto [input, arg] :
       llvm::zip(inputs, funcBlock->getArguments().drop_front()))
    mapping.map(input, arg);
  builder.setInsertionPointToStart(funcBlock);
  std::function<void(Operation *)> rematerialize = [&](Operation *defOp) {
    if (mapping.contains(defOp->getResult(0)))
      return;
    for (auto operand : defOp->getOperands())
      if (auto *operandOp = operand.getDefiningOp())
        rematerialize(operandOp);
    auto *newOp = builder.clone(*defOp, mapping);
    mapping.map(defOp->getResults(), newOp->getResults());
  };
  for (auto *defOp : rematerialized)
    rematerialize(defOp);

  // Move the operations to the function, and call it in their place. The
  // first op in the list is also the first one in the block.
  Operation *insertionPoint = ops.front()->getPrevNode();
  for (auto *op : ops) {
    op->remove();
    funcBlock->push_back(op);
  }
  for (auto [from, to] : mapping.getValueMap())
    from.replaceUsesWithIf(to, [&](OpOperand &use) {
      return use.getOwner()->getParentOfType<FuncOp>() == funcOp;
    });
  builder.setInsertionPointToEnd(funcBlock);
  ReturnOp::create(builder, loc, outputs);

  if (insertionPoint)
    builder.setInsertionPointAfter(insertionPoint);
  else
    builder.setInsertionPointToStart(&body);
  SmallVector<Value> callArgs;
  callArgs.push_back(storageArg);
  llvm::append_range(callArgs, inputs);
  auto callOp = CallOp::create(builder, loc, funcOp, callArgs);
  for (auto [output, result] : llvm::zip(outputs, callOp.getResults()))
    output.replaceUsesWithIf(result, [&](OpOperand &use) {
      return use.getOwner()->getParentOfType<FuncOp>() != funcOp;
    });
}

LogicalResult SplitFuncsPass::lowerFunc(FuncOp funcOp) {
  unsigned numOps = 0;
  for (Block &block : funcOp.getBody())
    numOps += block.getOperations().size();
  if (numOps < splitBound)
    return success();
  // SplitFuncs can only split a single-block region. Leave functions with
  // multiple blocks untouched rather than failing the pass; splitting is a
  // performance optimization, so bailing out benignly is preferable to
  // erroring.
  if (funcOp.getBody().getBlocks().size() > 1)
    return success();
  assert(funcOp->getNumRegions() == 1);
  int numBlocks = llvm::divideCeil(numOps, splitBound);
  OpBuilder opBuilder(funcOp->getContext());
  SmallVector<Block *> blocks;
  Block *frontBlock = &(funcOp.getBody().front());
  blocks.push_back(frontBlock);
  for (int i = 0; i < numBlocks - 1; ++i) {
    SmallVector<Location> locs(frontBlock->getNumArguments(), funcOp.getLoc());
    auto *block = opBuilder.createBlock(&(funcOp.getBody()), {},
                                        frontBlock->getArgumentTypes(), locs);
    blocks.push_back(block);
  }

  unsigned numOpsInBlock = 0;
  SmallVector<Block *>::iterator blockIter = blocks.begin();
  for (auto &op : llvm::make_early_inc_range(*frontBlock)) {
    if (numOpsInBlock >= splitBound) {
      ++blockIter;
      numOpsInBlock = 0;
      opBuilder.setInsertionPointToEnd(*blockIter);
    }
    ++numOpsInBlock;
    // Don't bother moving ops to the original block
    if (*blockIter == (frontBlock))
      continue;
    // Remove op from original block and insert in new block
    op.remove();
    (*blockIter)->push_back(&op);
  }
  MapVector<Value, Value> argMap;
  // Move function arguments to the block that will stay in the function
  for (unsigned argIndex = 0; argIndex < frontBlock->getNumArguments();
       ++argIndex) {
    auto oldArg = frontBlock->getArgument(argIndex);
    auto newArg = blocks.back()->getArgument(argIndex);
    replaceAllUsesInRegionWith(oldArg, newArg, funcOp.getBody());
  }
  Liveness liveness(funcOp);
  auto argTypes = blocks.back()->getArgumentTypes();
  auto args = blocks.back()->getArguments();

  // We need to sort our liveness sets to avoid nondeterminism
  auto sortFunc = [](Value a, Value b) {
    auto *opA = a.getDefiningOp();
    auto *opB = b.getDefiningOp();
    if (opA == opB)
      return cast<OpResult>(a).getResultNumber() <
             cast<OpResult>(b).getResultNumber();
    if (opA->getBlock() == opB->getBlock())
      return opA->isBeforeInBlock(opB);
    return false;
  };

  // Create return ops
  for (int i = blocks.size() - 2; i >= 0; --i) {
    liveness = Liveness(funcOp);
    Block *currentBlock = blocks[i];
    Liveness::ValueSetT liveOut = liveness.getLiveIn(blocks[i + 1]);
    SmallVector<Value> outValues;
    llvm::for_each(liveOut, [&outValues](auto el) {
      if (!isa<BlockArgument>(el))
        outValues.push_back(el);
    });
    llvm::stable_sort(outValues, sortFunc);
    opBuilder.setInsertionPointToEnd(currentBlock);
    ReturnOp::create(opBuilder, funcOp->getLoc(), outValues);
  }
  // Create and populate new FuncOps
  for (long unsigned i = 0; i < blocks.size() - 1; ++i) {
    Block *currentBlock = blocks[i];
    Liveness::ValueSetT liveOut = liveness.getLiveIn(blocks[i + 1]);
    SmallVector<Value> outValues;
    llvm::for_each(liveOut, [&outValues](auto el) {
      if (!isa<BlockArgument>(el))
        outValues.push_back(el);
    });
    llvm::stable_sort(outValues, sortFunc);
    auto outTypes = llvm::to_vector(
        llvm::map_range(outValues, [](Value v) { return v.getType(); }));
    opBuilder.setInsertionPoint(funcOp);
    SmallString<64> funcName;
    funcName.append(funcOp.getName());
    funcName.append("_split_func");
    funcName.append(std::to_string(i));
    auto newFunc =
        FuncOp::create(opBuilder, funcOp->getLoc(), funcName,
                       opBuilder.getFunctionType(argTypes, outTypes));
    ++numFuncsCreated;
    symbolTable->insert(newFunc);
    auto *funcBlock = newFunc.addEntryBlock();
    for (auto &op : make_early_inc_range(currentBlock->getOperations())) {
      op.remove();
      funcBlock->push_back(&op);
    }
    currentBlock->erase();

    opBuilder.setInsertionPointToEnd(funcBlock);
    for (auto [j, el] : llvm::enumerate(args))
      replaceAllUsesInRegionWith(el, newFunc.getArgument(j),
                                 newFunc.getRegion());
    for (auto pair : argMap)
      replaceAllUsesInRegionWith(pair.first, pair.second, newFunc.getRegion());
    opBuilder.setInsertionPointToStart(blocks[i + 1]);
    Operation *callOp = func::CallOp::create(opBuilder, funcOp->getLoc(),
                                             outTypes, funcName, args);
    auto callResults = callOp->getResults();
    argMap.clear();
    for (unsigned long k = 0; k < outValues.size(); ++k)
      argMap.insert(std::pair(outValues[k], callResults[k]));
  }
  for (auto pair : argMap)
    replaceAllUsesInRegionWith(pair.first, pair.second, funcOp.getRegion());
  return success();
}
