//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "circt/Dialect/Comb/CombOps.h"
#include "circt/Dialect/HW/HWOps.h"
#include "circt/Dialect/LLHD/LLHDOps.h"
#include "circt/Dialect/LLHD/LLHDPasses.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/PostOrderIterator.h"
#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "llhd-remove-control-flow"

namespace circt {
namespace llhd {
#define GEN_PASS_DEF_REMOVECONTROLFLOWPASS
#include "circt/Dialect/LLHD/LLHDPasses.h.inc"
} // namespace llhd
} // namespace circt

using namespace mlir;
using namespace circt;
using namespace llhd;

//===----------------------------------------------------------------------===//
// Control Flow Removal
//===----------------------------------------------------------------------===//

namespace {
/// The main helper struct implementing control flow removal for a region.
struct CFRemover {
  CFRemover(Region &region) : region(region) {}
  void run();
  SmallVector<Value> mergeArgs(Block *block, Block *domBlock);

  /// The region within which we are removing control flow.
  Region &region;
  /// The blocks in the region, sorted such that a block's predecessors appear
  /// in the list before the block itself.
  SmallVector<Block *> sortedBlocks;
  /// The index of each block in `sortedBlocks`.
  DenseMap<Block *, unsigned> blockIndices;
  /// The dominance information for the region.
  DominanceInfo domInfo;
};
} // namespace

void CFRemover::run() {
  LLVM_DEBUG(llvm::dbgs() << "Removing control flow in " << region.getLoc()
                          << "\n");

  // Establish a topological order of the blocks in the region. Give up if we
  // detect a control flow cycle. Also take note of all YieldOps, such that we
  // can combine them into a single yield block later.
  SmallVector<YieldOp, 2> yieldOps;
  SmallPtrSet<Block *, 8> visitedBlocks, ipoSet;
  for (auto &block : region) {
    for (auto *ipoBlock : llvm::inverse_post_order_ext(&block, ipoSet)) {
      if (!llvm::all_of(ipoBlock->getPredecessors(), [&](auto *pred) {
            return visitedBlocks.contains(pred);
          })) {
        LLVM_DEBUG(llvm::dbgs() << "- Loop detected, giving up\n");
        return;
      }
      visitedBlocks.insert(ipoBlock);
      sortedBlocks.push_back(ipoBlock);
    }

    // Give up if there are any side-effecting ops in the region.
    for (auto &op : block) {
      if (!isMemoryEffectFree(&op)) {
        LLVM_DEBUG(llvm::dbgs() << "- Has side effects, giving up\n");
        return;
      }
    }

    // Check that we know what to do with all terminators.
    if (!isa<YieldOp, cf::BranchOp, cf::CondBranchOp>(block.getTerminator())) {
      LLVM_DEBUG(llvm::dbgs()
                 << "- Has unsupported terminator "
                 << block.getTerminator()->getName() << ", giving up\n");
      return;
    }

    // Keep track of yield ops.
    if (auto yieldOp = dyn_cast<YieldOp>(block.getTerminator()))
      yieldOps.push_back(yieldOp);
  }

  // If there are multiple yield ops, factor them out into a single yield block.
  auto yieldOp = yieldOps[0];
  if (yieldOps.size() > 1) {
    LLVM_DEBUG(llvm::dbgs() << "- Creating single yield block\n");
    OpBuilder builder(region.getContext());
    SmallVector<Location> locs(yieldOps[0].getNumOperands(), region.getLoc());
    auto *yieldBlock = builder.createBlock(&region, region.end(),
                                           yieldOps[0].getOperandTypes(), locs);
    sortedBlocks.push_back(yieldBlock);
    yieldOp =
        YieldOp::create(builder, region.getLoc(), yieldBlock->getArguments());
    for (auto yieldOp : yieldOps) {
      builder.setInsertionPoint(yieldOp);
      cf::BranchOp::create(builder, yieldOp.getLoc(), yieldBlock,
                           yieldOp.getOperands());
      yieldOp.erase();
    }
  }

  // Compute the dominance info for this region.
  domInfo = DominanceInfo(region.getParentOp());
  for (auto [idx, block] : llvm::enumerate(sortedBlocks))
    blockIndices[block] = idx;

  // Move operations into the entry block, replacing block arguments with
  // multiplexers as we go. The block order guarantees that we visit a block's
  // predecessors before we visit the block itself.
  auto *entryBlock = sortedBlocks.front();
  for (auto *block : sortedBlocks) {
    if (!domInfo.isReachableFromEntry(block))
      continue;
    LLVM_DEBUG({
      llvm::dbgs() << "- Merging block ";
      block->printAsOperand(llvm::dbgs());
      llvm::dbgs() << "\n";
    });

    // Find the nearest common dominator block of all predecessors. Any block
    // arguments reaching the current block will only depend on control flow
    // decisions between this dominator block and the current block.
    auto *domBlock = block;
    for (auto *pred : block->getPredecessors())
      if (domInfo.isReachableFromEntry(pred))
        domBlock = domInfo.findNearestCommonDominator(domBlock, pred);
    LLVM_DEBUG({
      llvm::dbgs() << "  - Common dominator: ";
      domBlock->printAsOperand(llvm::dbgs());
      llvm::dbgs() << "\n";
    });

    // Convert the block arguments into multiplexers. Starting at the dominator
    // block, follow the branches towards the current block and create a
    // multiplexer for every conditional branch where the two destinations lead
    // to different values being passed to the current block. Values that are
    // the same regardless of a branch decision therefore do not depend on that
    // decision. This avoids creating false dependencies, which can show up as
    // false combinational loops later. Paths that do not lead to the current
    // block do not contribute a value.
    SmallVector<Value> mergedArgs;
    if (block->getNumArguments() > 0)
      mergedArgs = mergeArgs(block, domBlock);
    LLVM_DEBUG(llvm::dbgs()
               << "  - Merged " << mergedArgs.size() << " block arguments\n");
    for (auto [blockArg, mergedArg] :
         llvm::zip(block->getArguments(), mergedArgs))
      blockArg.replaceAllUsesWith(mergedArg);

    // Move all ops except for the terminator into the entry block.
    if (block != entryBlock)
      entryBlock->getOperations().splice(--entryBlock->end(),
                                         block->getOperations(), block->begin(),
                                         --block->end());
  }

  // Move the yield op into the entry block, replacing the original terminator.
  if (yieldOp != entryBlock->getTerminator()) {
    yieldOp->moveBefore(entryBlock->getTerminator());
    entryBlock->getTerminator()->erase();
  }

  // Remove all blocks except for the entry block. We first clear all operations
  // in the blocks such that the blocks have no more uses in branch ops. Then we
  // remove the blocks themselves in a second pass.
  for (auto *block : sortedBlocks)
    if (block != entryBlock)
      block->clear();
  for (auto *block : sortedBlocks)
    if (block != entryBlock)
      block->erase();

  return;
}

/// Compute the values passed to the arguments of `block`, as multiplexers over
/// the branch decisions between `domBlock` and `block`. The ops of all blocks
/// in between must already have been moved into the entry block.
SmallVector<Value> CFRemover::mergeArgs(Block *block, Block *domBlock) {
  auto *entryBlock = sortedBlocks.front();
  OpBuilder builder(entryBlock->getTerminator());
  unsigned blockIdx = blockIndices.lookup(block);

  // Collect the blocks between the dominator and the current block. Since the
  // blocks are sorted topologically, only blocks before the current block can
  // lead to it.
  SmallVector<Block *> worklist({domBlock});
  SmallPtrSet<Block *, 16> seen({domBlock});
  SmallVector<Block *> between;
  while (!worklist.empty()) {
    auto *current = worklist.pop_back_val();
    between.push_back(current);
    for (auto *succ : current->getSuccessors())
      if (blockIndices.lookup(succ) < blockIdx && seen.insert(succ).second)
        worklist.push_back(succ);
  }
  llvm::sort(between, [&](Block *a, Block *b) {
    return blockIndices.lookup(a) > blockIndices.lookup(b);
  });

  // Compute the values that reach the current block from each of the blocks in
  // between, visiting a block's successors before the block itself. A null
  // value indicates that the current block is not reachable.
  DenseMap<Block *, SmallVector<Value>> blockValues;
  auto numArgs = block->getNumArguments();
  auto getSuccessorValues = [&](Block *succ,
                                OperandRange operands) -> SmallVector<Value> {
    if (succ == block)
      return SmallVector<Value>(operands);
    if (auto it = blockValues.find(succ); it != blockValues.end())
      return it->second;
    return SmallVector<Value>(numArgs, Value{});
  };
  auto createMux = [&](Value cond, Value trueValue, Value falseValue) {
    if (!trueValue || trueValue == falseValue)
      return falseValue;
    if (!falseValue)
      return trueValue;
    return builder.createOrFold<comb::MuxOp>(trueValue.getLoc(), cond,
                                             trueValue, falseValue);
  };
  for (auto *current : between) {
    auto *terminator = current->getTerminator();
    SmallVector<Value> values;
    if (auto brOp = dyn_cast<cf::BranchOp>(terminator)) {
      values = getSuccessorValues(brOp.getDest(), brOp.getDestOperands());
    } else if (auto condBrOp = dyn_cast<cf::CondBranchOp>(terminator)) {
      auto trueValues = getSuccessorValues(condBrOp.getTrueDest(),
                                           condBrOp.getTrueDestOperands());
      auto falseValues = getSuccessorValues(condBrOp.getFalseDest(),
                                            condBrOp.getFalseDestOperands());
      for (auto [trueValue, falseValue] : llvm::zip(trueValues, falseValues))
        values.push_back(
            createMux(condBrOp.getCondition(), trueValue, falseValue));
    } else {
      values.resize(numArgs);
    }
    blockValues[current] = std::move(values);
  }

  auto mergedArgs = blockValues.lookup(domBlock);
  assert(llvm::all_of(mergedArgs, [](Value value) { return value; }) &&
         "block must be reachable from its dominator");
  return mergedArgs;
}

//===----------------------------------------------------------------------===//
// Pass Infrastructure
//===----------------------------------------------------------------------===//

namespace {
struct RemoveControlFlowPass
    : public llhd::impl::RemoveControlFlowPassBase<RemoveControlFlowPass> {
  void runOnOperation() override;
};
} // namespace

void RemoveControlFlowPass::runOnOperation() {
  for (auto op : getOperation().getOps<CombinationalOp>())
    CFRemover(op.getBody()).run();
}
