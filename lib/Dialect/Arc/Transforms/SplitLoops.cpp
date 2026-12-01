//===- SplitLoops.cpp -----------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "circt/Dialect/Arc/ArcOps.h"
#include "circt/Dialect/Arc/ArcPasses.h"
#include "circt/Dialect/Comb/CombOps.h"
#include "circt/Dialect/HW/HWOps.h"
#include "circt/Dialect/LLHD/LLHDOps.h"
#include "circt/Dialect/Sim/SimOps.h"
#include "circt/Support/Namespace.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/ImplicitLocOpBuilder.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/Support/Debug.h"
#include <map>

#define DEBUG_TYPE "arc-split-loops"

namespace circt {
namespace arc {
#define GEN_PASS_DEF_SPLITLOOPS
#include "circt/Dialect/Arc/ArcPasses.h.inc"
} // namespace arc
} // namespace circt

using namespace circt;
using namespace arc;
using namespace hw;
using mlir::CallOpInterface;

using llvm::SmallSetVector;

//===----------------------------------------------------------------------===//
// Arc Splitter
//===----------------------------------------------------------------------===//

namespace {
/// A value imported into a split.
struct ImportedValue {
  /// Indicates where this value originates from. If true, the value is an input
  /// of the original arc. If false the value is exported from a different
  /// split.
  bool isInput : 1;
  /// The original arc's input number, or the result number of the split that
  /// exports this value.
  unsigned index : 15;
  /// If this value is exported from a different split, this is that split's
  /// index.
  unsigned split : 16;
};

/// A single arc split out from another arc.
struct Split {
  Split(MLIRContext *context, unsigned index, const APInt &color)
      : index(index), color(color), block(std::make_unique<Block>()),
        builder(context) {
    builder.setInsertionPointToStart(block.get());
  }

  /// Map an input of the original arc into this split.
  void importInput(BlockArgument arg) {
    importedValues.push_back({true, arg.getArgNumber(), 0});
    mapping.map(arg, block->addArgument(arg.getType(), arg.getLoc()));
  }

  /// Map a value in a different split into this split.
  void importFromOtherSplit(Value value, Split &otherSplit) {
    auto resultIdx = otherSplit.exportValue(value);
    importedValues.push_back({false, resultIdx, otherSplit.index});
    mapping.map(value, block->addArgument(value.getType(), value.getLoc()));
  }

  /// Export a value in this split as an output. Returns result number this
  /// value will have.
  unsigned exportValue(Value value) {
    value = mapping.lookup(value);
    auto result = exportedValueIndices.insert({value, exportedValues.size()});
    if (result.second)
      exportedValues.push_back(value);
    return result.first->second;
  }

  unsigned index;
  APInt color;

  std::unique_ptr<Block> block;
  OpBuilder builder;
  IRMapping mapping;

  /// Where each value mapped to a block argument is coming from.
  SmallVector<ImportedValue> importedValues;
  /// Which values of this split are exposed as outputs.
  SmallVector<Value> exportedValues;
  SmallDenseMap<Value, unsigned> exportedValueIndices;
};

/// Helper structure to split one arc into multiple ones.
struct Splitter {
  Splitter(MLIRContext *context, Location loc) : context(context), loc(loc) {}
  void run(Block &block, DenseMap<Operation *, APInt> &coloring);
  Split &getSplit(const APInt &color);

  MLIRContext *context;
  Location loc;

  /// A split for each distinct operation coloring in the original arc.
  SmallVector<Split *> splits;
  SmallDenseMap<APInt, std::unique_ptr<Split>> splitsByColor;

  /// Where each of the original arc's outputs come from after splitting.
  SmallVector<ImportedValue> outputs;
};
} // namespace

/// Create a separate arc body block for every unique coloring of operations.
void Splitter::run(Block &block, DenseMap<Operation *, APInt> &coloring) {
  for (auto &op : block.without_terminator()) {
    auto color = coloring.lookup(&op);
    auto &split = getSplit(color);

    // Collect the operands of the current operation.
    SmallSetVector<Value, 4> operands;
    op.walk([&](Operation *op) {
      for (auto operand : op->getOperands())
        if (operand.getParentBlock() == &block)
          operands.insert(operand);
    });

    // Each operand that is either an input of the original arc or that is
    // defined by an operation that got moved to a different split, create an
    // input to the current split for that value.
    for (auto operand : operands) {
      if (split.mapping.contains(operand))
        continue;
      if (auto blockArg = dyn_cast<BlockArgument>(operand)) {
        split.importInput(blockArg);
        continue;
      }
      auto *operandOp = operand.getDefiningOp();
      auto operandColor = coloring.lookup(operandOp);
      assert(operandOp && color != operandColor);
      auto &operandSplit = getSplit(operandColor);
      split.importFromOtherSplit(operand, operandSplit);
    }

    // Move the operation into the split.
    split.builder.clone(op, split.mapping);
  }

  // Reconstruct where each of the original arc outputs got mapped to.
  for (auto operand : block.getTerminator()->getOperands()) {
    if (auto blockArg = dyn_cast<BlockArgument>(operand)) {
      outputs.push_back({true, blockArg.getArgNumber(), 0});
      continue;
    }
    auto &operandSplit = getSplit(coloring.lookup(operand.getDefiningOp()));
    auto resultIdx = operandSplit.exportValue(operand);
    outputs.push_back({false, resultIdx, operandSplit.index});
  }

  // Create the final `arc.output` op for each of the splits.
  for (auto &split : splits)
    arc::OutputOp::create(split->builder, loc, split->exportedValues);
}

/// Get or create the split for a given operation color.
Split &Splitter::getSplit(const APInt &color) {
  auto &split = splitsByColor[color];
  if (!split) {
    auto index = splits.size();
    LLVM_DEBUG(llvm::dbgs()
               << "- Creating split " << index << " for " << color << "\n");
    split = std::make_unique<Split>(context, index, color);
    splits.push_back(split.get());
  }
  return *split;
}

//===----------------------------------------------------------------------===//
// Pass Implementation
//===----------------------------------------------------------------------===//

namespace {
struct SplitLoopsPass : public arc::impl::SplitLoopsBase<SplitLoopsPass> {
  using SplitLoopsBase::SplitLoopsBase;
  void runOnOperation() override;
  LogicalResult splitArcs();
  void splitArc(Namespace &arcNamespace, DefineOp defOp,
                ArrayRef<CallOpInterface> arcUses);
  void replaceArcUse(CallOpInterface arcUse, ArrayRef<DefineOp> splitDefs,
                     ArrayRef<Split *> splits, ArrayRef<ImportedValue> outputs);
  bool refineArcs();
  bool refineArc(DefineOp defOp, ArrayRef<CallOp> calls);
  void simplifyCallSites();
  LogicalResult ensureNoLoops(bool emitDiagnostics = true);
  bool breakLoop(ArrayRef<Value> loop);

  /// The values on the loop found by the last failed `ensureNoLoops`.
  SmallVector<Value> loop;

  DenseSet<mlir::CallOpInterface> allArcUses;
  /// The extractions and concatenations created at call sites by `refineArc`.
  SmallVector<Operation *> callSiteOps;
};
} // namespace

void SplitLoopsPass::runOnOperation() {
  allArcUses.clear();
  if (failed(splitArcs()))
    return signalPassFailure();

  // Splitting arcs by their results may not be enough to break all loops. A
  // loop may also pass through different bits of the same value, for example
  // if an arc computes a concatenation of an input-dependent value and a
  // register, and another arc only uses the register bits of it. Expose these
  // bits as separate arc results and arguments, simplify the extractions and
  // concatenations between the arcs, and split again.
  if (succeeded(ensureNoLoops(/*emitDiagnostics=*/false))) {
    // Also check for loops through arcs which were not split.
    getOperation().walk([&](CallOp callOp) { allArcUses.insert(callOp); });
    if (succeeded(ensureNoLoops(/*emitDiagnostics=*/false)))
      return;
  }
  // Refining the results of an arc can expose arguments that are only used
  // through extractions, so refine twice.
  bool refined = false;
  for (unsigned i = 0; i < 2 && refineArcs(); ++i) {
    simplifyCallSites();
    refined = true;
  }
  if (refined) {
    // Check all arc uses, since the simplification may have removed some.
    allArcUses.clear();
    getOperation().walk([&](CallOp callOp) { allArcUses.insert(callOp); });
    if (failed(splitArcs()))
      return signalPassFailure();
  }

  // Ensure that there are no loops through arcs remaining. Loops can also pass
  // through operations other than arcs, such as `arc.execute`, which
  // ConvertToArcs does not look through. If requested, break them through a
  // signal. Limit the number of attempts, in case breaking does not converge.
  if (breakLoops) {
    // Check the loops through all arcs, not only the ones that were split.
    getOperation().walk([&](CallOp callOp) { allArcUses.insert(callOp); });
    for (unsigned attempt = 0; attempt < 1000; ++attempt) {
      if (succeeded(ensureNoLoops(/*emitDiagnostics=*/false)))
        return;
      if (!breakLoop(loop))
        break;
    }
  }
  if (failed(ensureNoLoops()))
    return signalPassFailure();
}

LogicalResult SplitLoopsPass::splitArcs() {
  auto module = getOperation();

  // Collect all arc definitions.
  Namespace arcNamespace;
  DenseMap<StringAttr, DefineOp> arcDefs;
  for (auto arcDef : module.getOps<DefineOp>()) {
    arcNamespace.newName(arcDef.getSymName());
    arcDefs[arcDef.getSymNameAttr()] = arcDef;
  }

  // Collect all arc uses and determine which arcs we should split.
  SetVector<DefineOp> arcsToSplit;
  DenseMap<DefineOp, SmallVector<CallOpInterface>> arcUses;
  SetVector<CallOpInterface> allArcUses;

  auto result = module.walk([&](CallOpInterface callOp) -> WalkResult {
    auto refSym = dyn_cast<SymbolRefAttr>(callOp.getCallableForCallee());

    // If this call is not to an arc, skip it.
    if (!refSym)
      return WalkResult::advance();
    StringAttr leafRef = refSym.getLeafReference();
    if (!arcDefs.contains(leafRef))
      return WalkResult::advance();

    auto defOp = arcDefs.lookup(leafRef);
    arcUses[defOp].push_back(callOp);
    allArcUses.insert(callOp);

    auto clockedOp = dyn_cast<ClockedOpInterface>(callOp.getOperation());
    auto dpiCallOp = dyn_cast<sim::DPICallOp>(callOp.getOperation());
    if ((!clockedOp || clockedOp.getLatency() == 0) &&
        (!dpiCallOp || !dpiCallOp.getClock()) && callOp->getNumResults() > 1)
      arcsToSplit.insert(defOp);

    return WalkResult::advance();
  });

  if (result.wasInterrupted())
    return failure();

  // Split all arcs with more than one result.
  // TODO: This is ugly and we should only split arcs that are truly involved in
  // a loop. But detecting the minimal split among the arcs is fairly
  // non-trivial and needs a dedicated implementation effort.
  for (auto defOp : arcsToSplit)
    splitArc(arcNamespace, defOp, arcUses[defOp]);
  return success();
}

/// Refine all arcs that are only used by `arc.call` ops. Returns true if any
/// arc was changed.
bool SplitLoopsPass::refineArcs() {
  auto module = getOperation();
  DenseMap<StringAttr, DefineOp> arcDefs;
  for (auto arcDef : module.getOps<DefineOp>())
    arcDefs[arcDef.getSymNameAttr()] = arcDef;

  // Collect the calls of each arc. Arcs used by anything other than an
  // `arc.call` are left untouched.
  MapVector<DefineOp, SmallVector<CallOp>> calls;
  DenseSet<DefineOp> otherUses;
  module.walk([&](CallOpInterface callOp) {
    auto refSym = dyn_cast<SymbolRefAttr>(callOp.getCallableForCallee());
    if (!refSym)
      return;
    auto defOp = arcDefs.lookup(refSym.getLeafReference());
    if (!defOp)
      return;
    if (auto call = dyn_cast<CallOp>(callOp.getOperation()))
      calls[defOp].push_back(call);
    else
      otherUses.insert(defOp);
  });

  bool changed = false;
  for (auto &[defOp, defCalls] : calls)
    if (!otherUses.contains(defOp))
      changed |= refineArc(defOp, defCalls);
  return changed;
}

/// If result `resultIdx` of the calls of an arc is only used through
/// extractions of disjoint bit ranges, return the pieces of the result covering
/// these ranges and the gaps between them, as pairs of offset and width, most
/// significant piece first. Otherwise return an empty list.
static SmallVector<std::pair<unsigned, unsigned>>
getExtractedPieces(Value output, unsigned resultIdx, ArrayRef<CallOp> calls) {
  auto type = dyn_cast<IntegerType>(output.getType());
  if (!type || type.getWidth() <= 1)
    return {};
  std::map<unsigned, unsigned> ranges;
  for (auto callOp : calls) {
    for (auto *user : callOp.getResult(resultIdx).getUsers()) {
      auto extractOp = dyn_cast<comb::ExtractOp>(user);
      if (!extractOp)
        return {};
      unsigned width = extractOp.getType().getIntOrFloatBitWidth();
      auto [it, inserted] = ranges.insert({extractOp.getLowBit(), width});
      if (!inserted && it->second != width)
        return {};
    }
  }
  // Check that the ranges are disjoint, and fill in the gaps.
  SmallVector<std::pair<unsigned, unsigned>> pieces;
  unsigned offset = 0;
  for (auto [lo, width] : ranges) {
    if (lo < offset)
      return {};
    if (lo > offset)
      pieces.push_back({offset, lo - offset});
    pieces.push_back({lo, width});
    offset = lo + width;
  }
  if (offset < type.getWidth())
    pieces.push_back({offset, type.getWidth() - offset});
  std::reverse(pieces.begin(), pieces.end());
  return pieces;
}

/// Expose the operands of `comb.concat` results of an arc as separate results,
/// and narrow arguments that are only used through `comb.extract` ops to the
/// bits that are actually used. Concatenations and extractions are created at
/// the call sites instead, where they can be simplified across arcs. Returns
/// true if the arc was changed.
bool SplitLoopsPass::refineArc(DefineOp defOp, ArrayRef<CallOp> calls) {
  auto *block = &defOp.getBodyBlock();
  auto *terminator = block->getTerminator();

  // Determine which results are concatenations to be split up.
  SmallVector<Value> newOutputs;
  SmallVector<std::pair<unsigned, unsigned>> resultRanges;
  bool splitResults = false;
  for (auto [resultIdx, output] : llvm::enumerate(terminator->getOperands())) {
    auto concatOp = output.getDefiningOp<comb::ConcatOp>();
    if (concatOp && concatOp.getNumOperands() > 1) {
      resultRanges.push_back({newOutputs.size(), concatOp.getNumOperands()});
      llvm::append_range(newOutputs, concatOp.getOperands());
      splitResults = true;
      continue;
    }

    // Split results that are only used through extractions of disjoint bit
    // ranges at the call sites into these ranges.
    auto pieces = getExtractedPieces(output, resultIdx, calls);
    if (pieces.size() > 1) {
      resultRanges.push_back({newOutputs.size(), pieces.size()});
      OpBuilder builder(terminator);
      for (auto [lo, width] : pieces) {
        auto extractOp =
            comb::ExtractOp::create(builder, output.getLoc(),
                                    builder.getIntegerType(width), output, lo);
        callSiteOps.push_back(extractOp);
        newOutputs.push_back(extractOp);
      }
      splitResults = true;
    } else {
      resultRanges.push_back({newOutputs.size(), 1});
      newOutputs.push_back(output);
    }
  }

  // Determine which arguments are only used through extractions of a smaller
  // range of bits.
  SmallVector<std::pair<unsigned, unsigned>> argRanges;
  bool narrowArgs = false;
  for (auto arg : block->getArguments()) {
    auto type = dyn_cast<IntegerType>(arg.getType());
    unsigned lo = 0, hi = type ? type.getWidth() : 0;
    if (type && !arg.use_empty() &&
        llvm::all_of(arg.getUsers(),
                     [](auto *user) { return isa<comb::ExtractOp>(user); })) {
      lo = hi;
      hi = 0;
      for (auto *user : arg.getUsers()) {
        auto extractOp = cast<comb::ExtractOp>(user);
        lo = std::min(lo, extractOp.getLowBit());
        hi = std::max(hi, extractOp.getLowBit() +
                              extractOp.getType().getIntOrFloatBitWidth());
      }
      narrowArgs |= lo != 0 || hi != type.getWidth();
    }
    argRanges.push_back({lo, hi - lo});
  }

  if (!splitResults && !narrowArgs)
    return false;
  LLVM_DEBUG(llvm::dbgs() << "Refining arc " << defOp.getSymNameAttr() << "\n");

  // Update the arc definition. Update the outputs first, such that they are
  // updated when narrowing the arguments replaces extractions.
  terminator->setOperands(newOutputs);
  for (auto [arg, range] : llvm::zip(block->getArguments(), argRanges)) {
    auto type = dyn_cast<IntegerType>(arg.getType());
    if (!type || (range.first == 0 && range.second == type.getWidth()))
      continue;
    arg.setType(IntegerType::get(type.getContext(), range.second));
    for (auto *user : llvm::make_early_inc_range(arg.getUsers())) {
      auto extractOp = cast<comb::ExtractOp>(user);
      if (extractOp.getType() == arg.getType()) {
        extractOp.replaceAllUsesWith(arg);
        extractOp.erase();
        continue;
      }
      OpBuilder builder(extractOp);
      auto newExtract = comb::ExtractOp::create(
          builder, extractOp.getLoc(), extractOp.getType(), arg,
          extractOp.getLowBit() - range.first);
      extractOp.replaceAllUsesWith(newExtract.getResult());
      extractOp.erase();
    }
  }
  defOp.setFunctionType(FunctionType::get(defOp.getContext(),
                                          block->getArgumentTypes(),
                                          terminator->getOperandTypes()));

  // Update the calls.
  for (auto callOp : calls) {
    ImplicitLocOpBuilder builder(callOp.getLoc(), callOp);
    SmallVector<Value> operands;
    for (auto [operand, range, arg] :
         llvm::zip(callOp.getInputs(), argRanges, block->getArguments())) {
      if (operand.getType() == arg.getType())
        operands.push_back(operand);
      else {
        auto extractOp = comb::ExtractOp::create(builder, arg.getType(),
                                                 operand, range.first);
        callSiteOps.push_back(extractOp);
        operands.push_back(extractOp);
      }
    }
    auto newCall = CallOp::create(builder, defOp, operands);
    for (auto [result, range] : llvm::zip(callOp.getResults(), resultRanges)) {
      auto newResults = newCall.getResults().slice(range.first, range.second);
      if (range.second == 1)
        result.replaceAllUsesWith(newResults[0]);
      else {
        auto concatOp = comb::ConcatOp::create(builder, newResults);
        callSiteOps.push_back(concatOp);
        result.replaceAllUsesWith(concatOp.getResult());
      }
    }
    if (allArcUses.erase(callOp))
      allArcUses.insert(newCall);
    callOp.erase();
  }
  return true;
}

/// Split a single arc into a separate arc for each result.
void SplitLoopsPass::splitArc(Namespace &arcNamespace, DefineOp defOp,
                              ArrayRef<CallOpInterface> arcUses) {
  LLVM_DEBUG(llvm::dbgs() << "Splitting arc " << defOp.getSymNameAttr()
                          << "\n");

  // Mark the operations in the arc according to which result they contribute
  // to.
  auto numResults = defOp.getNumResults();
  DenseMap<Value, APInt> valueColoring;
  DenseMap<Operation *, APInt> opColoring;

  for (auto &operand : defOp.getBodyBlock().getTerminator()->getOpOperands())
    valueColoring.insert(
        {operand.get(),
         APInt::getOneBitSet(numResults, operand.getOperandNumber())});

  for (auto &op : llvm::reverse(defOp.getBodyBlock().without_terminator())) {
    auto coloring = APInt::getZero(numResults);
    for (auto result : op.getResults())
      if (auto it = valueColoring.find(result); it != valueColoring.end())
        coloring |= it->second;
    opColoring.insert({&op, coloring});
    op.walk([&](Operation *op) {
      for (auto &operand : op->getOpOperands())
        valueColoring.try_emplace(operand.get(), numResults, 0).first->second |=
            coloring;
    });
  }

  // Determine the splits for this arc.
  Splitter splitter(&getContext(), defOp.getLoc());
  splitter.run(defOp.getBodyBlock(), opColoring);

  // Materialize the split arc definitions.
  ImplicitLocOpBuilder builder(defOp.getLoc(), defOp);
  SmallVector<DefineOp> splitArcs;
  splitArcs.reserve(splitter.splits.size());
  for (auto &split : splitter.splits) {
    auto splitName = defOp.getSymName();
    if (splitter.splits.size() > 1)
      splitName = arcNamespace.newName(defOp.getSymName() + "_split_" +
                                       Twine(split->index));
    auto splitArc =
        DefineOp::create(builder, splitName,
                         builder.getFunctionType(
                             split->block->getArgumentTypes(),
                             split->block->getTerminator()->getOperandTypes()));
    splitArc.getBody().push_back(split->block.release());
    splitArcs.push_back(splitArc);
    ++numArcsCreated;
  }

  // Replace all uses with the new splits and remove the old definition.
  for (auto arcUse : arcUses)
    replaceArcUse(arcUse, splitArcs, splitter.splits, splitter.outputs);
  defOp.erase();
  ++numArcsRemoved;
}

/// Replace a use of the original arc with new uses for the splits.
void SplitLoopsPass::replaceArcUse(CallOpInterface arcUse,
                                   ArrayRef<DefineOp> splitDefs,
                                   ArrayRef<Split *> splits,
                                   ArrayRef<ImportedValue> outputs) {
  ImplicitLocOpBuilder builder(arcUse.getLoc(), arcUse);
  SmallVector<CallOp> newUses(splits.size());

  // Resolve an `ImportedValue` to either an operand of the original arc or the
  // result of another split.
  auto getMappedValue = [&](ImportedValue value) {
    if (value.isInput)
      return arcUse.getArgOperands()[value.index];
    return newUses[value.split].getResult(value.index);
  };

  // Collect the operands for each split and create a new use for each. These
  // are either operands of the original arc, or values from other splits
  // exported as results.
  DenseMap<unsigned, unsigned> splitIdxMap;
  for (auto [i, split] : llvm::enumerate(splits))
    splitIdxMap[split->index] = i;

  DenseSet<unsigned> splitsDone;
  SmallVector<std::pair<const DefineOp, const Split *>> worklist;

  auto getMappedValuesOrSchedule = [&](ArrayRef<ImportedValue> importedValues,
                                       SmallVector<Value> &operands) {
    for (auto importedValue : importedValues) {
      if (!importedValue.isInput && !splitsDone.contains(importedValue.split)) {
        unsigned idx = splitIdxMap[importedValue.split];
        worklist.push_back({splitDefs[idx], splits[idx]});
        return false;
      }

      operands.push_back(getMappedValue(importedValue));
    }

    return true;
  };

  // Initialize worklist
  for (auto [splitDef, split] : llvm::reverse(llvm::zip(splitDefs, splits)))
    worklist.push_back({splitDef, split});

  // Process worklist
  while (!worklist.empty()) {
    auto [splitDef, split] = worklist.back();

    if (splitsDone.contains(split->index)) {
      worklist.pop_back();
      continue;
    }

    SmallVector<Value> operands;
    if (!getMappedValuesOrSchedule(split->importedValues, operands))
      continue;

    auto newUse = CallOp::create(builder, splitDef, operands);
    allArcUses.insert(newUse);
    newUses[split->index] = newUse;

    splitsDone.insert(split->index);
    worklist.pop_back();
  }

  // Update the users of the original arc results.
  for (auto [result, importedValue] : llvm::zip(arcUse->getResults(), outputs))
    result.replaceAllUsesWith(getMappedValue(importedValue));
  allArcUses.erase(arcUse);
  arcUse.erase();
}

namespace {
/// Push an extraction through a bitwise operation or a multiplexer, such that
/// only the extracted bits of its operands are used:
/// `extract(or(a, b))` -> `or(extract(a), extract(b))`.
struct PushExtractDown : public OpRewritePattern<comb::ExtractOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(comb::ExtractOp op,
                                PatternRewriter &rewriter) const override {
    auto *inputOp = op.getInput().getDefiningOp();
    if (!inputOp ||
        !isa<comb::AndOp, comb::OrOp, comb::XorOp, comb::MuxOp>(inputOp))
      return failure();
    auto extract = [&](Value value) -> Value {
      return comb::ExtractOp::create(rewriter, op.getLoc(), op.getType(), value,
                                     op.getLowBit());
    };
    if (auto muxOp = dyn_cast<comb::MuxOp>(inputOp)) {
      rewriter.replaceOpWithNewOp<comb::MuxOp>(
          op, muxOp.getCond(), extract(muxOp.getTrueValue()),
          extract(muxOp.getFalseValue()), muxOp.getTwoState());
      return success();
    }
    SmallVector<Value> operands;
    for (auto operand : inputOp->getOperands())
      operands.push_back(extract(operand));
    OperationState state(op.getLoc(), inputOp->getName(), operands,
                         op.getType(), inputOp->getAttrs());
    rewriter.replaceOp(op, rewriter.create(state)->getResults());
    return success();
  }
};
} // namespace

/// Simplify the extractions and concatenations created at the call sites of
/// refined arcs, together with the extractions using the concatenations. Only
/// these ops are rewritten, to leave the rest of the IR untouched.
void SplitLoopsPass::simplifyCallSites() {
  SetVector<Operation *> ops;
  for (auto *op : callSiteOps) {
    ops.insert(op);
    if (isa<comb::ConcatOp>(op))
      for (auto *user : op->getUsers())
        if (isa<comb::ExtractOp>(user))
          ops.insert(user);
  }
  callSiteOps.clear();
  RewritePatternSet patterns(&getContext());
  comb::ConcatOp::getCanonicalizationPatterns(patterns, &getContext());
  comb::ExtractOp::getCanonicalizationPatterns(patterns, &getContext());
  patterns.add<PushExtractDown>(&getContext());
  mlir::GreedyRewriteConfig config;
  config.setStrictness(mlir::GreedyRewriteStrictness::ExistingAndNewOps);
  (void)applyOpPatternsGreedily(ops.getArrayRef(), std::move(patterns), config);
}

/// Break a loop through a signal. One value on the loop is driven onto the
/// signal with a delta delay, and its users read the signal instead. A change
/// of the value thus re-evaluates the model in a delta cycle, which iterates
/// the loop until it settles, as in an event-driven simulator. Returns false if
/// the loop cannot be broken.
bool SplitLoopsPass::breakLoop(ArrayRef<Value> loop) {
  // Break the loop at the narrowest value on it.
  Value value;
  int64_t valueWidth = 0;
  for (auto candidate : loop) {
    auto width = hw::getBitWidth(candidate.getType());
    if (width <= 0 || !candidate.getDefiningOp())
      continue;
    if (!value || width < valueWidth) {
      value = candidate;
      valueWidth = width;
    }
  }
  if (!value)
    return false;

  auto *defOp = value.getDefiningOp();
  auto loc = defOp->getLoc();
  LLVM_DEBUG(llvm::dbgs() << "Breaking loop at " << value << "\n");
  mlir::emitWarning(loc) << "combinational loop broken through a signal "
                            "updated in delta cycles";

  OpBuilder builder(defOp);
  builder.setInsertionPointAfter(defOp);
  auto type = value.getType();
  Value init = hw::ConstantOp::create(builder, loc, APInt::getZero(valueWidth));
  if (init.getType() != type)
    init = hw::BitcastOp::create(builder, loc, type, init);
  auto signal = llhd::SignalOp::create(builder, loc, llhd::RefType::get(type),
                                       StringAttr{}, init);
  auto probe = llhd::ProbeOp::create(builder, loc, signal);
  value.replaceAllUsesWith(probe.getResult());
  auto delay = llhd::ConstantTimeOp::create(builder, loc, 0, "ns", 1);
  llhd::DriveOp::create(builder, loc, signal, value, delay, Value{});
  return true;
}

/// Check that there are no more zero-latency loops through arcs.
LogicalResult SplitLoopsPass::ensureNoLoops(bool emitDiagnostics) {
  SmallVector<std::pair<Operation *, unsigned>, 0> worklist;
  DenseSet<Operation *> finished;
  DenseSet<Operation *> seen;
  for (auto op : allArcUses) {
    if (finished.contains(op))
      continue;
    assert(seen.empty());
    worklist.push_back({op, 0});
    while (!worklist.empty()) {
      auto [op, idx] = worklist.back();
      ++worklist.back().second;
      if (idx == op->getNumOperands()) {
        seen.erase(op);
        finished.insert(op);
        worklist.pop_back();
        continue;
      }
      auto operand = op->getOperand(idx);
      auto *def = operand.getDefiningOp();
      if (!def || finished.contains(def))
        continue;
      if (auto clockedOp = dyn_cast<ClockedOpInterface>(def);
          clockedOp && clockedOp.getLatency() > 0)
        continue;
      if (auto dpiCallOp = dyn_cast<sim::DPICallOp>(def))
        if (dpiCallOp.getClock())
          continue;
      // The results of a coroutine instance only change when the coroutine
      // runs, and remain stable otherwise. Feeding them back into the
      // coroutine does not create a zero-latency loop.
      if (isa<CoroutineInstanceOp>(def))
        continue;
      if (!seen.insert(def).second) {
        // The values on the loop are the operands currently visited by the
        // operations on the worklist from `def` onwards.
        loop.clear();
        for (auto [op, idx] : llvm::reverse(worklist)) {
          loop.push_back(op->getOperand(idx - 1));
          if (op == def)
            break;
        }
        if (!emitDiagnostics)
          return failure();
        auto d = def->emitError(
            "loop splitting did not eliminate all loops; loop detected");
        for (auto [op, idx] : llvm::reverse(worklist)) {
          d.attachNote(op->getLoc())
              << "through operand " << (idx - 1) << " here:";
          if (op == def)
            break;
        }
        return failure();
      }
      worklist.push_back({def, 0});
    }
  }
  return success();
}
