//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "ObservationUtils.h"
#include "circt/Dialect/LLHD/LLHDOps.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

using namespace mlir;
using namespace circt;
using namespace llhd;

void ObservationTracker::addUsers(Value value) {
  for (auto *user : value.getUsers()) {
    if (user->hasTrait<OpTrait::IsTerminator>() || !isMemoryEffectFree(user))
      continue;
    auto processOp = user->getParentOfType<ProcessOp>();
    if (!processOp)
      continue;
    auto &region = processOp.getBody();
    if (auto *op = region.findAncestorOpInRegion(*user))
      userOps[&region].insert(op);
  }
}

/// A point at which a process resumes execution. This is either the start of a
/// block, or the point after a coroutine call.
using ResumePoint = PointerUnion<Block *, Operation *>;

/// Find the last coroutine call in `block` before `op`, or in the entire block
/// if `op` is null.
static Operation *findLastCoroutineCall(Block *block, Operation *op) {
  auto it = op ? op->getIterator() : block->end();
  while (it != block->begin()) {
    --it;
    if (isa<CallCoroutineOp>(*it))
      return &*it;
  }
  return nullptr;
}

/// Collect the points at which execution resumes and from which `op` is
/// reached without suspending. These are the entry block, the destinations of
/// `llhd.wait` ops, and the points after `llhd.call_coroutine` ops.
static void collectResumePoints(Operation *op,
                                SmallPtrSetImpl<ResumePoint> &resumePoints) {
  if (auto *callOp = findLastCoroutineCall(op->getBlock(), op)) {
    resumePoints.insert(callOp);
    return;
  }
  SmallPtrSet<Block *, 8> visited;
  SmallVector<Block *> worklist{op->getBlock()};
  while (!worklist.empty()) {
    auto *current = worklist.pop_back_val();
    if (!visited.insert(current).second)
      continue;
    if (current->isEntryBlock())
      resumePoints.insert(current);
    for (auto *predecessor : current->getPredecessors()) {
      if (isa<WaitOp>(predecessor->getTerminator()))
        resumePoints.insert(current);
      else if (auto *callOp = findLastCoroutineCall(predecessor, nullptr))
        resumePoints.insert(callOp);
      else
        worklist.push_back(predecessor);
    }
  }
}

bool ObservationTracker::observedAtMultipleTimes() {
  for (auto &[region, ops] : userOps) {
    if (ops.size() < 2)
      continue;
    SmallPtrSet<ResumePoint, 4> resumePoints;
    for (auto *op : ops) {
      collectResumePoints(op, resumePoints);
      if (resumePoints.size() > 1)
        return true;
    }
  }
  return false;
}
