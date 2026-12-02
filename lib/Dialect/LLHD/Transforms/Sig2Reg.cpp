//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Promote LLHD signals and nets to SSA values.
//
//===----------------------------------------------------------------------===//

#include "ObservationUtils.h"
#include "circt/Dialect/Comb/CombDialect.h"
#include "circt/Dialect/HW/HWOps.h"
#include "circt/Dialect/LLHD/LLHDOps.h"
#include "circt/Dialect/LLHD/LLHDPasses.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Transforms/RegionUtils.h"
#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "llhd-sig2reg"

namespace circt {
namespace llhd {
#define GEN_PASS_DEF_SIG2REGPASS
#include "circt/Dialect/LLHD/LLHDPasses.h.inc"
} // namespace llhd
} // namespace circt

using namespace mlir;
using namespace circt;
using namespace llhd;

namespace {
struct Sig2RegPass : public llhd::impl::Sig2RegPassBase<Sig2RegPass> {
  void runOnOperation() override;
  void promote(Operation *op);
  SmallVector<Operation *> signalsToErase;
};
} // namespace

void Sig2RegPass::runOnOperation() {
  LLVM_DEBUG(llvm::dbgs() << "Promoting signals to values in "
                          << getOperation().getModuleName() << "\n");
  for (auto &op : getOperation().getOps())
    if (isa<SignalOp, NetOp>(op))
      promote(&op);
  for (auto *op : signalsToErase)
    op->erase();
  signalsToErase.clear();
}

/// Check whether `value` depends on a probe of `signal` combinationally or
/// through a process. A combinational dependency forms a loop through the
/// signal, which promotion would turn into a cycle of values. The results of a
/// process only become defined once it runs, at which point it may have
/// observed the signal's previous value, such as its initial value. Replacing
/// the probe with the process result would lose that value.
static bool dependsOnOwnProbe(Value value, Operation *signal) {
  // Track whether the path to a value goes through a process, and whether it
  // is purely combinational.
  struct Item {
    Value value;
    bool throughProcess;
    bool combinational;
  };
  SmallVector<Item> worklist{{value, false, true}};
  DenseSet<Value> seen[2][2];
  SetVector<Value> usedAbove;
  while (!worklist.empty()) {
    auto [value, throughProcess, combinational] = worklist.pop_back_val();
    if (!seen[throughProcess][combinational].insert(value).second)
      continue;
    auto *defOp = value.getDefiningOp();
    if (!defOp || defOp->getBlock() != signal->getBlock())
      continue;
    if (isa<ProbeOp, ProbeNetOp>(defOp)) {
      if ((throughProcess || combinational) &&
          defOp->getOperand(0).getDefiningOp() == signal)
        return true;
      continue;
    }
    if (isa<ProcessOp>(defOp)) {
      usedAbove.clear();
      getUsedValuesDefinedAbove(defOp->getRegions(), usedAbove);
      for (auto used : usedAbove)
        worklist.push_back({used, true, false});
    }
    bool isCombinational =
        isa<comb::CombDialect, hw::HWDialect>(defOp->getDialect()) &&
        !isa<hw::InstanceOp>(defOp);
    for (auto operand : defOp->getOperands())
      worklist.push_back(
          {operand, throughProcess, combinational && isCombinational});
  }
  return false;
}

/// Check if `signal` is an alias of another signal, which is the case if its
/// only drive is an unconditional assignment without delay of a probe of the
/// other signal. Returns the other signal, or null.
static Value getAliasedSignal(SignalOp signal, DriveLikeOp drive) {
  if (!drive || drive.getTime() || drive.getEnable())
    return {};
  auto probeOp = drive.getValue().getDefiningOp<ProbeOp>();
  if (!probeOp || probeOp->getBlock() != signal->getBlock())
    return {};
  auto aliased = probeOp.getSignal();
  if (aliased == signal.getResult() ||
      aliased.getType() != signal.getResult().getType())
    return {};
  if (auto *defOp = aliased.getDefiningOp();
      defOp && defOp->getBlock() != signal->getBlock())
    return {};
  return aliased;
}

void Sig2RegPass::promote(Operation *op) {
  auto signalOp = dyn_cast<SignalOp>(op);
  auto netOp = dyn_cast<NetOp>(op);

  // Not all net kinds are safe to promote with a single driver
  if (netOp) {
    switch (netOp.getKind()) {
    case NetKind::Tri:
    case NetKind::TriAnd:
    case NetKind::TriOr:
    case NetKind::UWire:
    case NetKind::Wire:
    case NetKind::WAnd:
    case NetKind::WOr:
      break;
    default:
      LLVM_DEBUG(llvm::dbgs()
                 << "- Skipping " << *op << " (unsupported net kind)\n");
      ++numSkipped;
      return;
    }
  }

  // Find the single drive, and check if there are any probes or multiple drives
  // of this signal. Bail on unknown users.
  DriveLikeOp drive;
  bool multipleDrives = false;
  bool anyProbe = false;
  for (auto *user : op->getUsers()) {
    if (isa<ProbeLikeOp>(user)) {
      anyProbe = true;
      continue;
    }

    if (auto driveOp = dyn_cast<DriveLikeOp>(user)) {
      if (driveOp->getBlock() != op->getBlock()) {
        LLVM_DEBUG(llvm::dbgs() << "- Skipping " << *op
                                << " (driven from different block)\n");
        ++numSkipped;
        return;
      }
      if (drive)
        multipleDrives = true;
      drive = driveOp;
      continue;
    }

    // Unknown user.
    LLVM_DEBUG(llvm::dbgs() << "- Skipping " << *op << " (unsupported user "
                            << user->getName() << ")\n");
    ++numSkipped;
    return;
  }

  // Remove unprobed signals.
  if (!anyProbe) {
    LLVM_DEBUG(llvm::dbgs() << "- Removing unprobed " << *op << "\n");
    ++numUnused;
    SmallPtrSet<Operation *, 8> erased;
    for (auto *user : llvm::make_early_inc_range(op->getUsers()))
      if (erased.insert(user).second)
        user->erase();
    signalsToErase.push_back(op);
    return;
  }

  // If there are multiple drives, we cannot come up with a clean replacement
  // value.
  if (multipleDrives) {
    LLVM_DEBUG(llvm::dbgs() << "- Skipping " << *op << " (multiple drives)\n");
    ++numSkipped;
    return;
  }

  // We can't promote conditional drives.
  if (drive && drive.getEnable()) {
    LLVM_DEBUG(llvm::dbgs()
               << "- Skipping " << *op << " (conditional drive)\n");
    ++numSkipped;
    return;
  }

  // We can't promote signals if processes would observe the replacement value
  // at multiple points in time, since CSE could then merge computations on
  // the value. See `ObservationUtils.h`.
  ObservationTracker tracker;
  for (auto *user : op->getUsers())
    if (auto probeOp = dyn_cast<ProbeOp>(user))
      tracker.addUsers(probeOp);
  if (tracker.observedAtMultipleTimes()) {
    // If the signal is an alias of another signal, probe that signal instead.
    // This keeps the observation behavior of the probes the same, but removes
    // the indirection through this signal. For example, a register clocked by
    // a signal assigned from a clock would otherwise see the clock edge later
    // than a register clocked by the original clock.
    Value aliased;
    if (signalOp)
      aliased = getAliasedSignal(signalOp, drive);
    if (aliased) {
      LLVM_DEBUG(llvm::dbgs() << "- Replacing alias " << *op << "\n");
      for (auto *user : llvm::make_early_inc_range(op->getUsers()))
        if (auto probeOp = dyn_cast<ProbeOp>(user))
          probeOp.getSignalMutable().assign(aliased);
      drive->erase();
      signalsToErase.push_back(op);
      ++numPromoted;
      return;
    }

    LLVM_DEBUG(llvm::dbgs()
               << "- Skipping " << *op << " (observed at multiple times)\n");
    ++numSkipped;
    return;
  }

  // We can't promote signals whose driven value depends on the signal itself,
  // directly or through a process that observes the signal.
  if (drive && dependsOnOwnProbe(drive.getValue(), op)) {
    LLVM_DEBUG(llvm::dbgs() << "- Skipping " << *op
                            << " (driven value depends on signal)\n");
    ++numSkipped;
    return;
  }

  // Determine the value to replace the signal with.
  Value value;
  if (drive) {
    value = drive.getValue();
    if (drive.getTime()) {
      if (signalOp && signalOp.getInit()) {
        LLVM_DEBUG(llvm::dbgs()
                   << "- Skipping " << *op
                   << " (delayed drive to signal with initializer)\n");
        ++numSkipped;
        return;
      }
      OpBuilder builder(drive);
      value = DelayOp::create(builder, drive.getLoc(), value, drive.getTime());
    }
  } else {
    if (signalOp)
      value = signalOp.getInit();
    if (!value) {
      LLVM_DEBUG(llvm::dbgs() << "- Skipping " << *op
                              << " (undriven with no initializer)\n");
      ++numSkipped;
      return;
    }

    // The signal captures its initial value once. Only a constant initializer
    // is guaranteed to equal the signal's value at all times.
    if (!matchPattern(value, m_Constant())) {
      LLVM_DEBUG(llvm::dbgs() << "- Skipping " << *op
                              << " (undriven with non-constant initializer)\n");
      ++numSkipped;
      return;
    }
  }

  // Replace all probes with this value, and remove all users, which are only
  // probes and drives at this point.
  LLVM_DEBUG({
    llvm::dbgs() << "- Replacing " << *op << " with ";
    value.printAsOperand(llvm::dbgs(), OpPrintingFlags());
    llvm::dbgs() << "\n";
  });
  SmallPtrSet<Operation *, 8> erased;
  for (auto *user : llvm::make_early_inc_range(op->getUsers())) {
    if (isa<ProbeLikeOp>(user))
      user->getResult(0).replaceAllUsesWith(value);
    if (erased.insert(user).second)
      user->erase();
  }
  signalsToErase.push_back(op);
  ++numPromoted;
}
