//===- LowerState.cpp -----------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "SignalUtils.h"
#include "circt/Dialect/Arc/ArcOps.h"
#include "circt/Dialect/Arc/ArcPasses.h"
#include "circt/Dialect/Comb/CombDialect.h"
#include "circt/Dialect/Comb/CombOps.h"
#include "circt/Dialect/HW/HWDialect.h"
#include "circt/Dialect/HW/HWOps.h"
#include "circt/Dialect/LLHD/LLHDOps.h"
#include "circt/Dialect/Seq/SeqOps.h"
#include "circt/Dialect/Sim/SimOps.h"
#include "circt/Support/BackedgeBuilder.h"
#include "mlir/Analysis/TopologicalSortUtils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMAttrs.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/ImplicitLocOpBuilder.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "arc-lower-state"

namespace circt {
namespace arc {
#define GEN_PASS_DEF_LOWERSTATEPASS
#include "circt/Dialect/Arc/ArcPasses.h.inc"
} // namespace arc
} // namespace circt

using namespace circt;
using namespace arc;
using namespace hw;
using namespace mlir;
using llvm::SmallDenseSet;
using signals::SignalStorage;

namespace {
enum class Phase { Initial, Old, New, Clock, Final };

template <class OS>
OS &operator<<(OS &os, Phase phase) {
  switch (phase) {
  case Phase::Initial:
    return os << "initial";
  case Phase::Old:
    return os << "old";
  case Phase::New:
    return os << "new";
  case Phase::Clock:
    return os << "clock";
  case Phase::Final:
    return os << "final";
  }
}

struct ModuleLowering;

/// All state associated with lowering a single operation. Instances of this
/// struct are kept on a worklist to perform a depth-first traversal of the
/// module being lowered.
///
/// The actual lowering occurs in `lower()`. This function is called exactly
/// twice. A first time with `initial` being true, where other values and
/// operations that have to be lowered first may be marked with `addPending`. No
/// actual lowering or error reporting should occur when `initial` is true. The
/// worklist then ensures that all `pending` ops are lowered before `lower()` is
/// called a second time with `initial` being false. At this point the actual
/// lowering and error reporting should occur.
///
/// The `initial` variable is used to allow for a single block of code to mark
/// values and ops as dependencies and actually do the lowering based on them.
struct OpLowering {
  Operation *op;
  Phase phase;
  ModuleLowering &module;

  bool initial = true;
  SmallVector<std::pair<Operation *, Phase>, 2> pending;

  OpLowering(Operation *op, Phase phase, ModuleLowering &module)
      : op(op), phase(phase), module(module) {}

  // Operation Lowering.
  LogicalResult lower();
  LogicalResult lowerDefault();
  LogicalResult lower(StateOp op);
  LogicalResult lower(sim::DPICallOp op);
  LogicalResult
  lowerStateful(Value clock, Value enable, Value reset, ValueRange inputs,
                ResultRange results,
                llvm::function_ref<ValueRange(ValueRange)> createMapping);
  LogicalResult lower(MemoryOp op);
  LogicalResult lower(TapOp op);
  LogicalResult lower(InstanceOp op);
  LogicalResult lower(CoroutineInstanceOp op);
  LogicalResult lower(hw::TriggeredOp op);
  LogicalResult lower(hw::OutputOp op);
  LogicalResult lower(seq::InitialOp op);
  LogicalResult lower(llhd::FinalOp op);
  LogicalResult lower(sim::ClockedTerminateOp op);
  LogicalResult lower(llhd::SignalOp op);
  LogicalResult lower(llhd::ProbeOp op);
  LogicalResult lower(llhd::AssignOp op);
  LogicalResult lower(llhd::DriveOp op);
  LogicalResult lowerDrive(Operation *op, Value signal, Value value,
                           Value enable, Value delay);
  LogicalResult lowerRef(Value ref, Phase phase, llhd::SignalOp &rootOp,
                         SmallVectorImpl<signals::Projection> &projections);

  scf::IfOp createIfClockOp(Value clock);
  void lowerClock(Value clock);

  // Value Lowering. These functions are called from the `lower()` functions
  // above. They handle values used by the `op`. This can generate reads from
  // state and memory storage on-the-fly, or mark other ops as dependencies to
  // be lowered first.
  Value lowerValue(Value value, Phase phase);
  Value lowerValue(InstanceOp op, OpResult result, Phase phase);
  Value lowerValue(CoroutineInstanceOp op, OpResult result, Phase phase);
  Value lowerValue(StateOp op, OpResult result, Phase phase);
  Value lowerValue(sim::DPICallOp op, OpResult result, Phase phase);
  Value lowerValue(MemoryReadPortOp op, OpResult result, Phase phase);
  Value lowerValue(seq::InitialOp op, OpResult result, Phase phase);
  Value lowerValue(seq::FromImmutableOp op, OpResult result, Phase phase);

  void addPending(Value value, Phase phase);
  void addPending(Operation *op, Phase phase);
};

/// All state associated with lowering a single module.
struct ModuleLowering {
  /// The module being lowered.
  HWModuleOp moduleOp;
  /// The builder for the main body of the model.
  OpBuilder builder;
  /// The builder for state allocation ops.
  OpBuilder allocBuilder;
  /// The builder for the initial phase.
  OpBuilder initialBuilder;
  /// The builder for the final phase.
  OpBuilder finalBuilder;

  /// The storage value that can be used for `arc.alloc_state` and friends.
  Value storageArg;
  Value arcContext;

  /// The symbol table of the enclosing top-level module. Used to resolve
  /// coroutine callees without walking the entire IR.
  SymbolTable &symbolTable;

  /// A worklist of pending op lowerings.
  SmallVector<OpLowering> opsWorklist;
  /// The set of ops currently in the worklist. Used to detect cycles.
  SmallDenseSet<std::pair<Operation *, Phase>> opsSeen;
  /// The ops that have already been lowered.
  DenseSet<std::pair<Operation *, Phase>> loweredOps;
  /// The values that have already been lowered.
  DenseMap<std::pair<Value, Phase>, Value> loweredValues;

  /// The allocated input ports.
  SmallVector<Value> allocatedInputs;
  /// The allocated states as a mapping from op results to `arc.alloc_state`
  /// results.
  DenseMap<Value, Value> allocatedStates;
  /// The allocated storage for instance inputs and top module outputs.
  DenseMap<OpOperand *, Value> allocatedOutputs;
  /// The allocated storage for values computed during the initial phase.
  DenseMap<Value, Value> allocatedInitials;
  /// The allocated storage for taps.
  DenseMap<Operation *, Value> allocatedTaps;
  /// The allocated storage for LLHD signals.
  MapVector<Operation *, SignalStorage> allocatedSignals;

  /// The values continuously assigned to signals, as determined by
  /// `getContinuousAssignValue`. A null value indicates that a signal's initial
  /// value is not taken from a continuous assignment.
  DenseMap<Operation *, Value> continuousAssignValues;
  /// Assignments of constants to signals with multiple drivers, which are
  /// applied once as the initial value of the signal. See
  /// `getContinuousAssignValue`.
  DenseSet<Operation *> initialAssigns;
  /// A mapping from unlowered clocks to a value indicating a posedge. This is
  /// used to not create an excessive number of posedge detectors.
  DenseMap<Value, Value> loweredPosedges;
  /// The previous enable and the value it was lowered to. This is used to reuse
  /// previous if ops for the same enable value.
  std::pair<Value, Value> prevEnable;
  /// The previous reset and the value it was lowered to. This is used to reuse
  /// previous if ops for the same reset value.
  std::pair<Value, Value> prevReset;

  /// The coroutines whose signal reference arguments have already been
  /// lowered. Shared across all modules.
  DenseSet<Operation *> &loweredCoroutines;
  /// Whether the module contains any coroutine instances.
  bool hasCoroutines = false;
  /// The instances of each coroutine in this module, and the coroutines that
  /// are also used outside of instances in this module. Collected on first use
  /// by `getLocalCoroutineInstances`.
  DenseMap<StringAttr, SmallVector<CoroutineInstanceOp>>
      localCoroutineInstances;
  DenseSet<StringAttr> nonLocalCoroutines;
  bool coroutineUsesCollected = false;
  /// A builder that inserts ops at the beginning of the model's evaluation.
  /// Used to snapshot the values of signals and coroutine results.
  OpBuilder snapshotBuilder;
  /// The snapshots of the values of signals and coroutine results.
  DenseMap<Value, Value> snapshots;
  /// A state indicating whether a signal or coroutine result has changed in
  /// the current evaluation, which corresponds to the active region of the
  /// SystemVerilog scheduling semantics. Pending updates of signals, such as
  /// nonblocking assignments, are only applied once there are no further
  /// active changes. Null if the module has neither signals nor coroutines.
  Value activeChangeFlag;
  /// Whether values can be lowered in the `Clock` phase. See
  /// `canLowerInClockPhase`.
  DenseMap<Value, bool> clockPhaseLowerable;
  /// The clocks lowered in the `Clock` phase, which observe the values of
  /// states and signals at the beginning of the evaluation. A change of their
  /// value by the end of the evaluation requests another evaluation in the same
  /// time step, in which the clock observes the new value. See
  /// `lowerClockChecks`.
  SmallVector<Value> clockPhaseClocks;
  /// The values coroutines are sensitive to that are checked for changes at
  /// the end of the evaluation, like `clockPhaseClocks`.
  SmallVector<Value> checkedValues;
  /// The values and signals that something observes within a time step, such
  /// as coroutines, clocks, and the outputs of the model. Only changes of
  /// these request another evaluation of the model in the same time step.
  /// Other changes become visible in the next evaluation, in which registers
  /// and coroutines sample the values. See `collectObservedValues`.
  DenseSet<Value> observedValues;
  DenseSet<Operation *> observedSignals;

  ModuleLowering(HWModuleOp moduleOp, SymbolTable &symbolTable,
                 DenseSet<Operation *> &loweredCoroutines)
      : moduleOp(moduleOp), builder(moduleOp), allocBuilder(moduleOp),
        initialBuilder(moduleOp), finalBuilder(moduleOp),
        symbolTable(symbolTable), loweredCoroutines(loweredCoroutines),
        snapshotBuilder(moduleOp) {}
  LogicalResult run();
  LogicalResult lowerOp(Operation *op);
  Value getAllocatedState(OpResult result);
  Value detectPosedge(Value clock, Value initialClock);
  Value getContinuousAssignValue(llhd::SignalOp op);
  OpBuilder &getBuilder(Phase phase);
  Value requireLoweredValue(Value value, Phase phase, Location useLoc);
  SignalStorage &getSignalStorage(llhd::SignalOp op);
  Value getSnapshot(Value state);
  void markActiveChange(OpBuilder &builder, Location loc);
  void allocateSignalShadow(llhd::SignalOp op);
  void requestDelta(OpBuilder &builder, Location loc);
  bool canLowerInClockPhase(Value value);
  Phase getClockPhase(Value clock);
  LogicalResult lowerClockChecks();
  Value recomputeFromCurrentStates(Value value, DenseMap<Value, Value> &cache);
  void collectObservedValues();
  bool isObserved(Value value) const { return observedValues.contains(value); }
  bool isObserved(Operation *signalOp) const {
    return observedSignals.contains(signalOp);
  }
  LogicalResult lowerPendingSignalUpdates();
  LogicalResult lowerCoroutineSignals(CoroutineDefineOp defineOp);
  ArrayRef<CoroutineInstanceOp>
  getLocalCoroutineInstances(CoroutineDefineOp defineOp, bool &onlyLocal);
  LogicalResult
  lowerCoroutineSignalArgs(CoroutineDefineOp defineOp,
                           SmallVectorImpl<CoroutineDefineOp> &callees);
};
} // namespace

//===----------------------------------------------------------------------===//
// Module Lowering
//===----------------------------------------------------------------------===//

/// Convert a constant time to an integer number of femtoseconds. Returns
/// `std::nullopt` if the unit is unsupported or the time does not fit into 64
/// bits. The delta and epsilon components are ignored.
static std::optional<uint64_t> getTimeInFemtoseconds(llhd::TimeAttr attr) {
  auto scale = llvm::StringSwitch<uint64_t>(attr.getTimeUnit())
                   .Case("fs", 1)
                   .Case("ps", 1'000ULL)
                   .Case("ns", 1'000'000ULL)
                   .Case("us", 1'000'000'000ULL)
                   .Case("ms", 1'000'000'000'000ULL)
                   .Case("s", 1'000'000'000'000'000ULL)
                   .Default(0);
  if (scale == 0 ||
      attr.getTime() > std::numeric_limits<uint64_t>::max() / scale)
    return std::nullopt;
  return attr.getTime() * scale;
}

LogicalResult ModuleLowering::run() {
  LLVM_DEBUG(llvm::dbgs() << "Lowering module `" << moduleOp.getModuleName()
                          << "`\n");

  // Create the replacement `ModelOp`.
  auto modelOp = ModelOp::create(
      builder, moduleOp.getLoc(), moduleOp.getModuleNameAttr(),
      /*sym_visibility=*/{}, TypeAttr::get(moduleOp.getModuleType()),
      IntegerAttr{}, FlatSymbolRefAttr{}, FlatSymbolRefAttr{},
      FlatSymbolRefAttr{}, ArrayAttr{});
  auto &modelBlock = modelOp.getBody().emplaceBlock();
  storageArg = modelBlock.addArgument(StorageType::get(builder.getContext()),
                                      modelOp.getLoc());
  builder.setInsertionPointToStart(&modelBlock);
  arcContext = AsContextOp::create(builder, moduleOp.getLoc(), storageArg);

  // Reset the next wakeup slot to `UINT64_MAX` ("no wakeup pending") at the
  // start of every eval. Process suspension code lowers the value to the
  // earliest scheduled wakeup over the course of the evaluation.
  auto noWakeup = hw::ConstantOp::create(builder, moduleOp.getLoc(),
                                         builder.getI64Type(), -1);
  SetNextWakeupOp::create(builder, moduleOp.getLoc(), arcContext, noWakeup);

  // Create the `arc.initial` op to contain the ops for the initialization
  // phase.
  auto initialOp = InitialOp::create(builder, moduleOp.getLoc());
  initialBuilder.setInsertionPointToStart(&initialOp.getBody().emplaceBlock());

  // Create the `arc.final` op to contain the ops for the finalization phase.
  auto finalOp = FinalOp::create(builder, moduleOp.getLoc());
  finalBuilder.setInsertionPointToStart(&finalOp.getBody().emplaceBlock());

  // Position the alloc builder such that allocation ops get inserted above the
  // initial op.
  allocBuilder.setInsertionPoint(initialOp);

  hasCoroutines = !moduleOp.getOps<CoroutineInstanceOp>().empty();

  // Position the snapshot builder at the beginning of the evaluation, after the
  // initial and final ops. Use a placeholder op as an anchor, which is removed
  // once the module has been lowered.
  auto snapshotAnchor = hw::ConstantOp::create(builder, moduleOp.getLoc(),
                                               builder.getI1Type(), 0);
  snapshotBuilder.setInsertionPoint(snapshotAnchor);

  // Allocate the flag that tracks active changes in an evaluation, and clear
  // it at the beginning of every evaluation.
  if (hasCoroutines || !moduleOp.getOps<llhd::SignalOp>().empty()) {
    activeChangeFlag =
        AllocStateOp::create(allocBuilder, moduleOp.getLoc(),
                             StateType::get(builder.getI1Type()), storageArg);
    auto falseValue = hw::ConstantOp::create(snapshotBuilder, moduleOp.getLoc(),
                                             builder.getI1Type(), 0);
    StateWriteOp::create(snapshotBuilder, moduleOp.getLoc(), activeChangeFlag,
                         falseValue);
  }

  // Allocate storage for the inputs.
  for (auto arg : moduleOp.getBodyBlock()->getArguments()) {
    auto name = moduleOp.getArgName(arg.getArgNumber());
    auto state =
        RootInputOp::create(allocBuilder, arg.getLoc(),
                            StateType::get(arg.getType()), name, storageArg);
    allocatedInputs.push_back(state);
  }

  // Lower the ops. Drives of LLHD signals are deferred until the end of the
  // evaluation, such that all other ops observe the signal values of the
  // previous evaluation. A changing signal triggers a re-evaluation of the
  // model in the same time step (a delta cycle), which propagates the new
  // value to its readers.
  //
  // Taps that observe signals are lowered at the very end of the evaluation,
  // such that they trace the signal's final value after all drives and pending
  // updates. This matters if no further evaluation follows, for example after
  // termination of the simulation.
  collectObservedValues();

  SmallVector<Operation *> signalDrives;
  SmallVector<Operation *> signalTaps;
  for (auto &op : moduleOp.getOps()) {
    if (mlir::isMemoryEffectFree(&op) &&
        !isa<hw::OutputOp, sim::ClockedTerminateOp>(op))
      continue;
    if (isa<MemoryReadPortOp, MemoryWritePortOp>(op))
      continue; // handled as part of `MemoryOp`
    if (isa<llhd::AssignOp, llhd::DriveOp>(op)) {
      signalDrives.push_back(&op);
      continue;
    }
    if (auto tapOp = dyn_cast<TapOp>(op);
        tapOp && tapOp.getValue().getDefiningOp<llhd::ProbeOp>()) {
      signalTaps.push_back(&op);
      continue;
    }
    if (failed(lowerOp(&op)))
      return failure();
  }
  for (auto *op : signalDrives)
    if (failed(lowerOp(op)))
      return failure();

  // Apply pending signal updates scheduled by delayed drives.
  if (failed(lowerPendingSignalUpdates()))
    return failure();

  for (auto *op : signalTaps)
    if (failed(lowerOp(op)))
      return failure();

  // Request another evaluation if clocks derived from states, signals, or
  // coroutine results changed in this evaluation.
  if (failed(lowerClockChecks()))
    return failure();

  // Clean up any dead ops. The lowering inserts a few defensive
  // `arc.state_read` ops that may remain unused. This cleans them up.
  snapshotAnchor.erase();
  for (auto &op : llvm::make_early_inc_range(llvm::reverse(modelBlock)))
    if (mlir::isOpTriviallyDead(&op))
      op.erase();

  return success();
}

/// Lower an op and its entire fan-in cone.
LogicalResult ModuleLowering::lowerOp(Operation *op) {
  LLVM_DEBUG(llvm::dbgs() << "- Handling " << *op << "\n");

  // Pick in which phases the given operation has to perform some work.
  SmallVector<Phase, 2> phases = {Phase::New};
  if (isa<seq::InitialOp, llhd::SignalOp>(op))
    phases = {Phase::Initial};
  if (isa<llhd::FinalOp>(op))
    phases = {Phase::Final};
  if (isa<StateOp>(op))
    phases = {Phase::Initial, Phase::New};

  for (auto phase : phases) {
    // Phases may have been lowered already as part of the fan-in of another
    // op, for example the initial value of a state that acts as a clock.
    if (loweredOps.contains({op, phase}))
      continue;
    opsWorklist.push_back(OpLowering(op, phase, *this));
    opsSeen.insert({op, phase});
  }

  auto dumpWorklist = [&] {
    for (auto &opLowering : llvm::reverse(opsWorklist))
      opLowering.op->emitRemark()
          << "computing " << opLowering.phase << " phase here";
  };

  while (!opsWorklist.empty()) {
    auto &opLowering = opsWorklist.back();

    // Collect an initial list of operands that need to be lowered.
    if (opLowering.initial) {
      if (failed(opLowering.lower())) {
        dumpWorklist();
        return failure();
      }
      std::reverse(opLowering.pending.begin(), opLowering.pending.end());
      opLowering.initial = false;
    }

    // Push operands onto the worklist.
    if (!opLowering.pending.empty()) {
      auto [defOp, phase] = opLowering.pending.pop_back_val();
      if (loweredOps.contains({defOp, phase}))
        continue;
      if (!opsSeen.insert({defOp, phase}).second) {
        defOp->emitOpError("is on a combinational loop");
        dumpWorklist();
        return failure();
      }
      opsWorklist.push_back(OpLowering(defOp, phase, *this));
      continue;
    }

    // At this point all operands are available and the op itself can be
    // lowered.
    LLVM_DEBUG(llvm::dbgs() << "  - Lowering " << opLowering.phase << " "
                            << *opLowering.op << "\n");
    if (failed(opLowering.lower())) {
      dumpWorklist();
      return failure();
    }
    loweredOps.insert({opLowering.op, opLowering.phase});
    opsSeen.erase({opLowering.op, opLowering.phase});
    opsWorklist.pop_back();
  }

  return success();
}

/// Return the `arc.alloc_state` associated with the given state op result.
/// Creates the allocation op if it does not yet exist.
Value ModuleLowering::getAllocatedState(OpResult result) {
  if (auto alloc = allocatedStates.lookup(result))
    return alloc;

  // Handle memories.
  if (auto memOp = dyn_cast<MemoryOp>(result.getOwner())) {
    auto alloc =
        AllocMemoryOp::create(allocBuilder, memOp.getLoc(), memOp.getType(),
                              storageArg, memOp->getAttrs());
    allocatedStates.insert({result, alloc});
    return alloc;
  }

  // Create the allocation op.
  auto alloc =
      AllocStateOp::create(allocBuilder, result.getLoc(),
                           StateType::get(result.getType()), storageArg);
  allocatedStates.insert({result, alloc});

  // HACK: If the result comes from an instance op, add the instance and port
  // name as an attribute to the allocation. This will make it show up in the C
  // headers later. Get rid of this once we have proper debug dialect support.
  if (auto instOp = dyn_cast<InstanceOp>(result.getOwner()))
    alloc->setAttr(
        "name", builder.getStringAttr(
                    instOp.getInstanceName() + "/" +
                    instOp.getOutputName(result.getResultNumber()).getValue()));

  // HACK: If the result comes from an op that has a "names" attribute, use that
  // as a name for the allocation. This should no longer be necessary once we
  // properly support the Debug dialect.
  if (isa<StateOp, sim::DPICallOp>(result.getOwner()))
    if (auto names = result.getOwner()->getAttrOfType<ArrayAttr>("names"))
      if (result.getResultNumber() < names.size())
        alloc->setAttr("name", names[result.getResultNumber()]);

  return alloc;
}

/// Allocate the necessary storage, reads, writes, and comparisons to detect a
/// rising edge on a clock value. The previous clock value starts out as the
/// clock's value in the initial phase, such that a clock initialized to 1, for
/// example through a variable initializer, has no rising edge at time zero.
Value ModuleLowering::detectPosedge(Value clock, Value initialClock) {
  auto loc = clock.getLoc();
  if (isa<seq::ClockType>(clock.getType()))
    clock = seq::FromClockOp::create(builder, loc, clock);

  // Allocate storage to store the previous clock value.
  auto oldStorage = AllocStateOp::create(
      allocBuilder, loc, StateType::get(builder.getI1Type()), storageArg);
  if (isa<seq::ClockType>(initialClock.getType()))
    initialClock = seq::FromClockOp::create(initialBuilder, loc, initialClock);
  StateWriteOp::create(initialBuilder, loc, oldStorage, initialClock);

  // Read the old clock value from storage and write the new clock value to
  // storage.
  auto oldClock = StateReadOp::create(builder, loc, oldStorage);
  StateWriteOp::create(builder, loc, oldStorage, clock);

  // Detect a rising edge.
  auto edge = comb::XorOp::create(builder, loc, oldClock, clock);
  return comb::AndOp::create(builder, loc, edge, clock);
}

/// Get the storage allocated for an LLHD signal. Allocates the storage if it
/// does not yet exist.
SignalStorage &ModuleLowering::getSignalStorage(llhd::SignalOp op) {
  auto &storage = allocatedSignals[op];
  if (!storage.value) {
    auto type = op.getType().getNestedType();
    // The signal is traced through taps added by `arc-add-taps`, so the state
    // does not carry the signal's name. Writes to the state from coroutines
    // could not be traced anyway.
    storage.value = AllocStateOp::create(allocBuilder, op.getLoc(),
                                         StateType::get(type), storageArg);
  }
  return storage;
}

/// Get the value of a state at the beginning of the evaluation. Signals and
/// the results of coroutines are read through such snapshots, such that all
/// readers observe the same values within one evaluation, regardless of
/// whether they execute before or after the value is updated. Updates request
/// another evaluation in the same time step, akin to a delta cycle, in which
/// the readers observe the new values.
Value ModuleLowering::getSnapshot(Value state) {
  auto &snapshot = snapshots[state];
  if (!snapshot)
    snapshot = StateReadOp::create(snapshotBuilder, state.getLoc(), state);
  return snapshot;
}

/// Record that a signal or coroutine result has changed in the current
/// evaluation.
void ModuleLowering::markActiveChange(OpBuilder &builder, Location loc) {
  if (!activeChangeFlag)
    return;
  StateWriteOp::create(
      builder, loc, activeChangeFlag,
      hw::ConstantOp::create(builder, loc, builder.getI1Type(), 1));
}

/// Allocate the shadow storage for an LLHD signal that is driven with a delay.
void ModuleLowering::allocateSignalShadow(llhd::SignalOp op) {
  auto &storage = getSignalStorage(op);
  if (storage.next)
    return;
  auto loc = op.getLoc();
  auto types = signals::getStorageTypes(op.getType().getNestedType());
  SmallVector<Value, 6> states{storage.value};
  for (auto type : ArrayRef(types).drop_front())
    states.push_back(AllocStateOp::create(allocBuilder, loc,
                                          cast<StateType>(type), storageArg));
  storage = SignalStorage::fromStates(states);
}

/// Request a re-evaluation of the model in the current time step.
void ModuleLowering::requestDelta(OpBuilder &builder, Location loc) {
  auto now = CurrentTimeOp::create(builder, loc, arcContext);
  signals::emitScheduleWakeup(builder, loc, arcContext, now);
}

/// Check whether a value can be lowered in the `Clock` phase, which computes
/// the value from the values of states, signals, and inputs at the beginning
/// of the evaluation. This applies to values computed by side-effect free ops
/// from such values.
bool ModuleLowering::canLowerInClockPhase(Value value) {
  // Decide a value without looking at its operands, if possible. Returns
  // `std::nullopt` for values computed by side-effect free ops, which can be
  // lowered if all their operands can.
  auto classify = [&](Value value) -> std::optional<bool> {
    if (auto arg = dyn_cast<BlockArgument>(value))
      return arg.getOwner() == moduleOp.getBodyBlock();
    if (isa<llhd::RefType>(value.getType()))
      return false;
    auto *op = value.getDefiningOp();
    if (isa<StateOp, InstanceOp, CoroutineInstanceOp, llhd::ProbeOp>(op))
      return true;
    if (auto dpiOp = dyn_cast<sim::DPICallOp>(op))
      return bool(dpiOp.getClock());
    if (isa<MemoryReadPortOp, seq::InitialOp, seq::FromImmutableOp,
            llhd::CurrentTimeOp>(op) ||
        op->getNumRegions() != 0 || !mlir::isMemoryEffectFree(op))
      return false;
    return std::nullopt;
  };

  // Visit the values in post-order, such that the operands of a value are
  // decided before the value itself. A value is marked as not lowerable while
  // its operands are visited, which guards against cycles.
  SmallVector<std::pair<Value, bool>> worklist; // value, operands visited
  worklist.push_back({value, false});
  while (!worklist.empty()) {
    auto [current, operandsVisited] = worklist.back();
    if (operandsVisited) {
      worklist.pop_back();
      clockPhaseLowerable[current] = llvm::all_of(
          current.getDefiningOp()->getOperands(),
          [&](auto operand) { return clockPhaseLowerable.lookup(operand); });
      continue;
    }
    if (clockPhaseLowerable.contains(current)) {
      worklist.pop_back();
      continue;
    }
    if (auto lowerable = classify(current)) {
      worklist.pop_back();
      clockPhaseLowerable[current] = *lowerable;
      continue;
    }
    worklist.back().second = true;
    clockPhaseLowerable[current] = false; // guard against cycles
    for (auto operand : current.getDefiningOp()->getOperands())
      if (!clockPhaseLowerable.contains(operand))
        worklist.push_back({operand, false});
  }
  return clockPhaseLowerable.lookup(value);
}

/// Get the phase in which a clock is lowered. Clocks observe the values of
/// states at the beginning of the evaluation, such that states updated in this
/// evaluation do not act as a clock source before the next evaluation, akin to
/// a delta cycle after the nonblocking assignment region. Clocks that cannot be
/// computed at the beginning of the evaluation observe the updated values.
Phase ModuleLowering::getClockPhase(Value clock) {
  return canLowerInClockPhase(clock) ? Phase::Clock : Phase::New;
}

/// Compute a value lowered in the `Clock` phase again from the current values
/// of the states it was computed from, rather than their values at the
/// beginning of the evaluation.
Value ModuleLowering::recomputeFromCurrentStates(
    Value value, DenseMap<Value, Value> &cache) {
  // Visit the values in post-order, such that the operands of a value are
  // recomputed before the value itself.
  SmallVector<std::pair<Value, bool>> worklist; // value, operands visited
  worklist.push_back({value, false});
  while (!worklist.empty()) {
    auto [current, operandsVisited] = worklist.back();
    if (cache.contains(current)) {
      worklist.pop_back();
      continue;
    }
    auto *op = current.getDefiningOp();
    Value result = current;
    if (auto readOp = dyn_cast_or_null<StateReadOp>(op)) {
      // Inputs of the model do not change within an evaluation.
      if (!readOp.getState().getDefiningOp<RootInputOp>())
        result =
            StateReadOp::create(builder, readOp.getLoc(), readOp.getState());
    } else if (op && !op->hasTrait<OpTrait::ConstantLike>()) {
      if (!operandsVisited) {
        worklist.back().second = true;
        for (auto operand : llvm::reverse(op->getOperands()))
          if (!cache.contains(operand))
            worklist.push_back({operand, false});
        continue;
      }
      IRMapping mapping;
      bool changed = false;
      for (auto operand : op->getOperands()) {
        auto newOperand = cache.lookup(operand);
        mapping.map(operand, newOperand);
        changed |= newOperand != operand;
      }
      if (changed) {
        auto *clonedOp = builder.clone(*op, mapping);
        result = clonedOp->getResult(cast<OpResult>(current).getResultNumber());
      }
    }
    worklist.pop_back();
    cache[current] = result;
  }
  return cache.lookup(value);
}

/// Clocks lowered in the `Clock` phase observe the values of states, signals,
/// and coroutine results at the beginning of the evaluation, such that states
/// updated in this evaluation do not act as a clock source before the next
/// evaluation, akin to a delta cycle after the nonblocking assignment region.
/// Compute these clocks again at the end of the evaluation, and request another
/// evaluation in the same time step if any of them changed. This detects edges
/// of clocks derived from registers in the same time step, but only requests
/// another evaluation if a clock actually changes, rather than whenever a state
/// it is derived from changes.
LogicalResult ModuleLowering::lowerClockChecks() {
  DenseMap<Value, Value> cache;
  Value anyChanged;
  for (auto value : llvm::concat<Value>(clockPhaseClocks, checkedValues)) {
    auto loc = value.getLoc();
    Value newValue = recomputeFromCurrentStates(value, cache);
    if (newValue == value)
      continue; // only depends on inputs
    Value oldValue = value;
    if (isa<seq::ClockType>(value.getType())) {
      oldValue = seq::FromClockOp::create(builder, loc, oldValue);
      newValue = seq::FromClockOp::create(builder, loc, newValue);
    }
    Value changed = signals::emitChanged(builder, loc, oldValue, newValue);
    anyChanged = anyChanged
                     ? comb::OrOp::create(builder, loc, anyChanged, changed)
                     : changed;
  }
  if (!anyChanged)
    return success();
  auto ifOp =
      scf::IfOp::create(builder, anyChanged.getLoc(), anyChanged, false);
  OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPoint(ifOp.thenYield());
  requestDelta(builder, anyChanged.getLoc());
  return success();
}

/// Get the signal a reference refers to, or null if it cannot be resolved.
static Operation *getRootSignalOp(Value ref) {
  SmallVector<signals::Projection> projections;
  auto root = signals::getRootRef(ref, projections);
  return root ? root.getDefiningOp<llhd::SignalOp>() : nullptr;
}

/// Collect the values and signals that are observed within a time step. A
/// change of such a value requests another evaluation of the model in the same
/// time step, akin to a delta cycle. These are the values that coroutines are
/// sensitive to, the clocks and triggers of states and other clocked ops, the
/// values driven onto signals in the module, the outputs of the model, taps,
/// and the operands of other ops with side effects that execute in every
/// evaluation. Their fan-in cones are observed as well, up to states and
/// coroutine results. Changes of values outside of these cones, such as
/// registers that only feed other registers, take effect in the next
/// evaluation, in which registers and coroutines read them from the beginning
/// of the evaluation anyway.
void ModuleLowering::collectObservedValues() {
  SmallVector<Value> worklist;
  auto observeSignal = [&](Value ref) {
    auto *signalOp = getRootSignalOp(ref);
    if (!signalOp) {
      // Conservatively observe all values if a reference does not resolve to
      // a signal.
      return false;
    }
    observedSignals.insert(signalOp);
    return true;
  };

  // Collect the roots of the observed values.
  bool observeAll = false;
  SmallVector<Value> roots;
  // Clocks lowered in the `Clock` phase are checked for changes at the end of
  // the evaluation instead. See `lowerClockChecks`.
  auto addClockRoot = [&](Value clock) {
    if (clock && getClockPhase(clock) != Phase::Clock)
      roots.push_back(clock);
  };
  for (auto &op : moduleOp.getOps()) {
    // Drives in the module are only applied at the end of an evaluation, and
    // may use the values of signals and coroutine results from the beginning
    // of the evaluation. All readers of the signal, including registers and
    // coroutines, would observe an outdated value if no further evaluation
    // followed. Hence the driven values are observed, or checked for changes
    // at the end of the evaluation if they can be computed again then.
    if (isa<llhd::DriveOp, llhd::AssignOp>(op)) {
      if (!getRootSignalOp(op.getOperand(0)))
        observeAll = true;
      for (auto operand : op.getOperands().drop_front())
        if (!signals::isSupportedType(operand.getType()) ||
            !canLowerInClockPhase(operand))
          roots.push_back(operand);
      continue;
    }
    if (auto stateOp = dyn_cast<StateOp>(op)) {
      addClockRoot(stateOp.getClock());
      continue;
    }
    if (auto dpiOp = dyn_cast<sim::DPICallOp>(op)) {
      if (dpiOp.getClock())
        addClockRoot(dpiOp.getClock());
      else
        llvm::append_range(roots, dpiOp->getOperands());
      continue;
    }
    if (auto writeOp = dyn_cast<MemoryWritePortOp>(op)) {
      addClockRoot(writeOp.getClock());
      continue;
    }
    if (auto triggeredOp = dyn_cast<hw::TriggeredOp>(op)) {
      addClockRoot(triggeredOp.getTrigger());
      continue;
    }
    if (auto terminateOp = dyn_cast<sim::ClockedTerminateOp>(op)) {
      addClockRoot(terminateOp.getClock());
      continue;
    }
    // Coroutines observe the arguments they are sensitive to. Other arguments
    // are only read when the coroutine runs, and coroutines only run when
    // woken up by their sensitivity or their wakeup time.
    // Values that coroutines are sensitive to are checked for changes at the
    // end of the evaluation, like clocks, if they can be computed again from
    // the states and signals. See `lowerClockChecks`.
    if (auto instanceOp = dyn_cast<CoroutineInstanceOp>(op)) {
      auto mask = instanceOp.getSensitivityMask();
      for (auto [index, arg] : llvm::enumerate(instanceOp.getArgs()))
        if ((index >= mask.size() || mask[index]) &&
            (isa<llhd::RefType>(arg.getType()) || !canLowerInClockPhase(arg)))
          roots.push_back(arg);
      continue;
    }
    if (isa<hw::OutputOp, TapOp>(op)) {
      llvm::append_range(roots, op.getOperands());
      continue;
    }
    // Other ops with side effects execute in every evaluation and observe all
    // of their operands.
    if (!mlir::isMemoryEffectFree(&op) &&
        !isa<llhd::SignalOp, MemoryOp, MemoryReadPortOp>(op))
      llvm::append_range(roots, op.getOperands());
  }

  if (observeAll) {
    moduleOp.walk([&](Operation *op) {
      for (auto result : op->getResults())
        observedValues.insert(result);
      if (isa<llhd::SignalOp>(op))
        observedSignals.insert(op);
    });
    return;
  }

  // Propagate observation through the fan-in cones of the roots.
  worklist = std::move(roots);
  while (!worklist.empty()) {
    auto value = worklist.pop_back_val();
    if (!value || !observedValues.insert(value).second)
      continue;
    if (isa<llhd::RefType>(value.getType())) {
      if (!observeSignal(value))
        observeAll = true;
      continue;
    }
    auto *op = value.getDefiningOp();
    if (!op || isa<StateOp, CoroutineInstanceOp>(op))
      continue;
    if (auto probeOp = dyn_cast<llhd::ProbeOp>(op)) {
      if (!observeSignal(probeOp.getSignal()))
        observeAll = true;
      continue;
    }
    worklist.append(op->operand_begin(), op->operand_end());
  }
  if (observeAll) {
    observedValues.clear();
    observedSignals.clear();
    moduleOp.walk([&](Operation *op) {
      for (auto result : op->getResults())
        observedValues.insert(result);
      if (isa<llhd::SignalOp>(op))
        observedSignals.insert(op);
    });
  }
}

/// Apply the pending values of signals driven with a delay once their
/// scheduled time has been reached. If the time has not been reached yet,
/// schedule a wakeup of the model at that time.
LogicalResult ModuleLowering::lowerPendingSignalUpdates() {
  for (auto &[op, storage] : allocatedSignals) {
    if (!storage.next)
      continue;
    auto loc = op->getLoc();
    auto type = cast<StateType>(storage.value.getType()).getType();
    bool isElementwise = signals::isElementwise(type);

    // Check if an update is pending. Elementwise signals track the range of
    // elements with pending bits, which is empty if its end is zero.
    Value mask, zeroMask, pending;
    if (isElementwise) {
      auto high = StateReadOp::create(builder, loc, storage.high);
      auto zero = hw::ConstantOp::create(builder, loc, high.getType(), 0);
      pending = comb::ICmpOp::create(builder, loc, comb::ICmpPredicate::ne,
                                     high, zero);
    } else {
      mask = StateReadOp::create(builder, loc, storage.mask);
      zeroMask = hw::ConstantOp::create(builder, loc, mask.getType(), 0);
      pending = comb::ICmpOp::create(builder, loc, comb::ICmpPredicate::ne,
                                     mask, zeroMask);
    }
    auto ifPendingOp = scf::IfOp::create(builder, loc, pending, false);
    OpBuilder::InsertionGuard guard(builder);
    builder.setInsertionPoint(ifPendingOp.thenYield());

    // Check if the update is due.
    auto now = CurrentTimeOp::create(builder, loc, arcContext);
    auto time = StateReadOp::create(builder, loc, storage.time);
    auto due =
        comb::ICmpOp::create(builder, loc, comb::ICmpPredicate::uge, now, time);
    auto ifDueOp = scf::IfOp::create(builder, loc, due, true);

    // If the update is not due yet, schedule a wakeup.
    builder.setInsertionPoint(ifDueOp.elseYield());
    signals::emitScheduleWakeup(builder, loc, arcContext, time);

    // Otherwise apply the pending bits and clear the mask, unless there were
    // active changes in this evaluation. Pending updates of signals, such as
    // nonblocking assignments, only take effect once no further active
    // changes occur, as in the SystemVerilog scheduling semantics. The active
    // changes have requested another evaluation in the same time step, which
    // applies the update eventually.
    builder.setInsertionPoint(ifDueOp.thenYield());
    auto activeChange = StateReadOp::create(builder, loc, activeChangeFlag);
    auto noActiveChange = comb::XorOp::create(
        builder, loc, activeChange,
        hw::ConstantOp::create(builder, loc, builder.getI1Type(), 1));
    auto ifApplyOp = scf::IfOp::create(builder, loc, noActiveChange, false);
    builder.setInsertionPoint(ifApplyOp.thenYield());
    if (isElementwise) {
      auto changed = signals::emitApplyPendingElements(builder, loc, storage);
      if (!isObserved(op))
        continue;
      auto ifChangedOp = scf::IfOp::create(builder, loc, changed, false);
      builder.setInsertionPoint(ifChangedOp.thenYield());
      requestDelta(builder, loc);
      continue;
    }
    auto oldValue = StateReadOp::create(builder, loc, storage.value);
    auto nextValue = StateReadOp::create(builder, loc, storage.next);
    Value newValue = nextValue;
    if (!signals::isOpaque(type)) {
      auto oldBits = signals::toBits(builder, loc, oldValue);
      auto nextBits = signals::toBits(builder, loc, nextValue);
      auto allOnes = hw::ConstantOp::create(
          builder, loc, APInt::getAllOnes(hw::getBitWidth(type)));
      auto invMask = comb::XorOp::create(builder, loc, mask, allOnes);
      auto keptBits = comb::AndOp::create(builder, loc, oldBits, invMask);
      auto newBits = comb::AndOp::create(builder, loc, nextBits, mask);
      auto bits = comb::OrOp::create(builder, loc, keptBits, newBits);
      newValue = signals::fromBits(builder, loc, bits, type);
    }
    StateWriteOp::create(builder, loc, storage.value, newValue);
    StateWriteOp::create(builder, loc, storage.mask, zeroMask);
    if (!isObserved(op))
      continue;
    auto changed = signals::emitChanged(builder, loc, oldValue, newValue);
    auto ifChangedOp = scf::IfOp::create(builder, loc, changed, false);
    builder.setInsertionPoint(ifChangedOp.thenYield());
    requestDelta(builder, loc);
  }
  return success();
}

/// Get the types of the states that hold a signal's value and shadow storage,
/// in the order of the fields of `SignalStorage`.
static SmallVector<Type, 6> getSignalStorageTypes(llhd::RefType type) {
  return signals::getStorageTypes(type.getNestedType());
}

/// Collect the values a block argument may receive from its predecessors.
/// Returns false if the argument is not forwarded by all predecessors, as is
/// the case for the coroutine arguments passed to resume blocks.
static bool getIncomingValues(BlockArgument arg,
                              SmallVectorImpl<Value> &incoming) {
  for (auto &use : arg.getOwner()->getUses()) {
    auto branchOp = dyn_cast<BranchOpInterface>(use.getOwner());
    if (!branchOp)
      return false;
    auto operands = branchOp.getSuccessorOperands(use.getOperandNumber());
    if (arg.getArgNumber() < operands.getProducedOperandCount() ||
        arg.getArgNumber() >= operands.size())
      return false;
    incoming.push_back(operands[arg.getArgNumber()]);
  }
  return true;
}

/// Move the projection ops defining `value` into the entry block, if their
/// operands are available there. Projections have no side effects, so this
/// makes them available throughout the body.
static bool hoistIntoEntryBlock(Value value, Block *entryBlock) {
  // Visit the values in post-order, such that the operands of an op are moved
  // into the entry block before the op itself.
  SmallVector<std::pair<Value, bool>> worklist; // value, operands visited
  worklist.push_back({value, false});
  while (!worklist.empty()) {
    auto [current, operandsVisited] = worklist.back();
    if (current.getParentBlock() == entryBlock) {
      worklist.pop_back();
      continue;
    }
    auto *op = current.getDefiningOp();
    if (!op || !signals::isProjection(op))
      return false;
    if (operandsVisited) {
      worklist.pop_back();
      op->moveBefore(entryBlock->getTerminator());
      continue;
    }
    worklist.back().second = true;
    for (auto operand : llvm::reverse(op->getOperands()))
      worklist.push_back({operand, false});
  }
  return true;
}

/// Replace block arguments of reference type that receive the same reference
/// on all paths with that reference, defined in the entry block. Process
/// lowering may carry projections of signal arguments, such as an element of
/// an array, across suspension points this way.
static void forwardInvariantRefBlockArgs(Region &body) {
  auto *entryBlock = &body.front();

  // Find the reference each argument receives, following other arguments.
  SmallVector<std::pair<BlockArgument, Value>> replacements;
  for (auto &block : body) {
    if (&block == entryBlock)
      continue;
    for (auto arg : block.getArguments()) {
      if (!isa<llhd::RefType>(arg.getType()))
        continue;
      Value leaf;
      bool invariant = true;
      SmallVector<Value> worklist({arg});
      DenseSet<Value> visited;
      while (invariant && !worklist.empty()) {
        auto value = worklist.pop_back_val();
        if (!visited.insert(value).second)
          continue;
        auto blockArg = dyn_cast<BlockArgument>(value);
        if (blockArg && blockArg.getOwner() != entryBlock) {
          invariant = getIncomingValues(blockArg, worklist);
          continue;
        }
        if ((leaf && leaf != value) || !hoistIntoEntryBlock(value, entryBlock))
          invariant = false;
        leaf = value;
      }
      if (invariant && leaf)
        replacements.push_back({arg, leaf});
    }
  }
  if (replacements.empty())
    return;

  // Replace the arguments and remove them along with their incoming values.
  for (auto [arg, leaf] : replacements)
    arg.replaceAllUsesWith(leaf);
  for (auto [arg, leaf] : llvm::reverse(replacements)) {
    auto *block = arg.getOwner();
    for (auto &use : block->getUses()) {
      auto branchOp = cast<BranchOpInterface>(use.getOwner());
      auto operands = branchOp.getSuccessorOperands(use.getOperandNumber());
      operands.erase(arg.getArgNumber());
    }
    block->eraseArgument(arg.getArgNumber());
  }
}

/// Lower the signal reference arguments of a coroutine. Each `!llhd.ref<T>`
/// argument is expanded into arguments holding the states of the signal's
/// value and shadow storage, and probes and drives of the signal in the body
/// are lowered to reads and writes of these states.
///
/// Since the caller always passes the same signal, uses of the argument refer
/// to the entry block's argument throughout the body. The coroutine lowering
/// persists these values across suspension points. The corresponding
/// arguments of resume blocks are expanded as well, but remain unused.
///
/// The coroutines called with signal arguments are lowered as well, since the
/// states of the signals are passed on to them.
LogicalResult
ModuleLowering::lowerCoroutineSignals(CoroutineDefineOp defineOp) {
  SmallVector<CoroutineDefineOp> worklist;
  worklist.push_back(defineOp);
  while (!worklist.empty())
    if (failed(lowerCoroutineSignalArgs(worklist.pop_back_val(), worklist)))
      return failure();
  return success();
}

/// Get the instances of a coroutine in this module. Sets `onlyLocal` to whether
/// the coroutine is only used by these instances. The uses of all coroutines
/// are collected in one walk on first use, since looking up the uses of each
/// coroutine individually walks the entire IR for every coroutine.
ArrayRef<CoroutineInstanceOp>
ModuleLowering::getLocalCoroutineInstances(CoroutineDefineOp defineOp,
                                           bool &onlyLocal) {
  if (!coroutineUsesCollected) {
    coroutineUsesCollected = true;
    moduleOp->getParentOp()->walk([&](Operation *op) {
      if (auto instanceOp = dyn_cast<CoroutineInstanceOp>(op)) {
        auto name = instanceOp.getCalleeAttr().getAttr();
        if (instanceOp->getParentOp() == moduleOp)
          localCoroutineInstances[name].push_back(instanceOp);
        else
          nonLocalCoroutines.insert(name);
      } else if (auto callOp = dyn_cast<CoroutineCallOp>(op)) {
        nonLocalCoroutines.insert(callOp.getCalleeAttr().getAttr());
      }
    });
  }
  auto name = defineOp.getSymNameAttr();
  onlyLocal = !nonLocalCoroutines.contains(name);
  auto it = localCoroutineInstances.find(name);
  if (it == localCoroutineInstances.end())
    return {};
  return it->second;
}

/// Lower the signal arguments of a single coroutine. See
/// `lowerCoroutineSignals`. Adds the coroutines called with signal arguments to
/// `callees`, which must be lowered as well.
LogicalResult ModuleLowering::lowerCoroutineSignalArgs(
    CoroutineDefineOp defineOp, SmallVectorImpl<CoroutineDefineOp> &callees) {
  if (!loweredCoroutines.insert(defineOp).second)
    return success();
  auto argTypes = defineOp.getArgumentTypes();
  if (!llvm::any_of(argTypes,
                    [](Type type) { return isa<llhd::RefType>(type); }))
    return success();

  for (auto type : argTypes)
    if (auto refType = dyn_cast<llhd::RefType>(type))
      if (!signals::isSupportedType(refType.getNestedType()))
        return defineOp.emitOpError()
               << "has signal argument of unsupported type " << refType;
  forwardInvariantRefBlockArgs(defineOp.getBody());

  // Compute the new argument types.
  SmallVector<Type> newArgTypes;
  for (auto type : argTypes) {
    if (auto refType = dyn_cast<llhd::RefType>(type))
      llvm::append_range(newArgTypes, getSignalStorageTypes(refType));
    else
      newArgTypes.push_back(type);
  }

  // Collect the blocks that receive the coroutine's arguments.
  auto &body = defineOp.getBody();
  SetVector<Block *> argBlocks;
  argBlocks.insert(&body.front());
  defineOp.walk(
      [&](CoroutineYieldOp yieldOp) { argBlocks.insert(yieldOp.getDest()); });

  // Determine the signal arguments whose changes no one observes within a
  // time step, if the coroutine is only used by instances in this module. Their
  // drives do not request another evaluation of the model.
  SmallVector<bool> quietArgs(argTypes.size(), false);
  bool onlyLocal;
  auto instanceOps = getLocalCoroutineInstances(defineOp, onlyLocal);
  if (onlyLocal) {
    for (auto [index, type] : llvm::enumerate(argTypes))
      quietArgs[index] = isa<llhd::RefType>(type);
    for (auto instanceOp : instanceOps) {
      for (auto [index, arg] : llvm::enumerate(instanceOp.getArgs())) {
        if (index >= quietArgs.size() || !quietArgs[index])
          continue;
        auto *signalOp = getRootSignalOp(arg);
        if (!signalOp || isObserved(signalOp))
          quietArgs[index] = false;
      }
    }
  }

  // Expand the signal arguments of these blocks.
  DenseMap<Value, SignalStorage> expandedArgs;
  DenseSet<Value> quietExpandedArgs;
  SmallVector<BlockArgument> oldArgs;
  for (auto *block : argBlocks) {
    unsigned pos = 0;
    for (auto [argIndex, type] : llvm::enumerate(argTypes)) {
      auto refType = dyn_cast<llhd::RefType>(type);
      if (!refType) {
        ++pos;
        continue;
      }
      auto oldArg = block->getArgument(pos);
      if (quietArgs[argIndex])
        quietExpandedArgs.insert(oldArg);
      auto loc = oldArg.getLoc();
      auto types = getSignalStorageTypes(refType);
      SmallVector<Value, 6> states;
      for (auto [index, type] : llvm::enumerate(types))
        states.push_back(block->insertArgument(pos + 1 + index, type, loc));
      expandedArgs[oldArg] = SignalStorage::fromStates(states);
      oldArgs.push_back(oldArg);
      pos += 1 + types.size();
    }
  }

  // Expand the signal operands of branches to these blocks. Yields do not
  // forward any operands for the coroutine's arguments.
  for (auto *block : argBlocks) {
    for (auto &use : llvm::make_early_inc_range(block->getUses())) {
      auto branchOp = dyn_cast<BranchOpInterface>(use.getOwner());
      if (!branchOp || isa<CoroutineYieldOp>(use.getOwner()))
        continue;
      auto succOperands = branchOp.getSuccessorOperands(use.getOperandNumber());
      SmallVector<Value> newOperands;
      for (auto operand : succOperands.getForwardedOperands()) {
        newOperands.push_back(operand);
        if (auto it = expandedArgs.find(operand); it != expandedArgs.end())
          llvm::append_range(newOperands, it->second.getStates());
      }
      succOperands.getMutableForwardedOperands().assign(newOperands);
    }
  }

  // Find or create the context of the model executing the coroutine.
  Value arcContext;
  for (auto contextOp : body.front().getOps<InferredContextOp>()) {
    arcContext = contextOp;
    break;
  }
  if (!arcContext) {
    auto builder = OpBuilder::atBlockBegin(&body.front());
    arcContext = InferredContextOp::create(builder, defineOp.getLoc());
  }

  // Lower the probes and drives of the signal arguments.
  SmallVector<Operation *> accessOps;
  defineOp.walk([&](Operation *op) {
    if (isa<llhd::ProbeOp, llhd::AssignOp, llhd::DriveOp>(op))
      accessOps.push_back(op);
  });
  for (auto *op : accessOps) {
    SmallVector<signals::Projection> projections;
    auto root = signals::getRootRef(op->getOperand(0), projections);
    auto it = expandedArgs.find(root);
    if (it == expandedArgs.end())
      return op->emitOpError()
             << "accesses unsupported signal reference in coroutine";
    auto &storage = it->second;
    auto loc = op->getLoc();
    OpBuilder builder(op);

    if (auto probeOp = dyn_cast<llhd::ProbeOp>(op)) {
      auto value = signals::emitProbe(builder, loc, storage, projections);
      probeOp.replaceAllUsesWith(value);
      probeOp.erase();
      continue;
    }

    Value value, enable, delay;
    if (auto assignOp = dyn_cast<llhd::AssignOp>(op)) {
      value = assignOp.getValue();
      enable = assignOp.getEnable();
    } else {
      auto driveOp = cast<llhd::DriveOp>(op);
      value = driveOp.getValue();
      enable = driveOp.getEnable();
      if (auto constOp =
              driveOp.getTime().getDefiningOp<llhd::ConstantTimeOp>()) {
        auto fs = getTimeInFemtoseconds(constOp.getValue());
        if (!fs)
          return driveOp.emitOpError() << "has unsupported delay";
        if (*fs != 0 || constOp.getValue().getDelta() != 0)
          delay =
              hw::ConstantOp::create(builder, loc, builder.getI64Type(), *fs);
      } else {
        delay = llhd::TimeToIntOp::create(builder, loc, driveOp.getTime());
      }
    }
    if (!signals::isSupportedType(value.getType()))
      return op->emitOpError()
             << "drives signal of unsupported type " << value.getType();
    if (enable) {
      auto ifOp = scf::IfOp::create(builder, loc, enable, false);
      builder.setInsertionPoint(ifOp.thenYield());
    }
    signals::emitDrive(builder, loc, arcContext, storage, projections, value,
                       delay, /*changeFlag=*/{},
                       /*notifyChange=*/!quietExpandedArgs.contains(root));
    op->erase();
  }

  // Pass the states of signal arguments on to called coroutines, whose
  // signal arguments are expanded in the same way.
  SmallVector<CoroutineCallOp> callOps;
  defineOp.walk([&](CoroutineCallOp callOp) { callOps.push_back(callOp); });
  for (auto callOp : callOps) {
    if (!llvm::any_of(callOp.getArgs().getTypes(),
                      [](Type type) { return isa<llhd::RefType>(type); }))
      continue;
    auto calleeOp =
        symbolTable.lookup<CoroutineDefineOp>(callOp.getCalleeAttr().getAttr());
    if (!calleeOp)
      return callOp.emitOpError() << "calls unknown coroutine";
    callees.push_back(calleeOp);
    SmallVector<Value> newArgs;
    for (auto arg : callOp.getArgs()) {
      if (!isa<llhd::RefType>(arg.getType())) {
        newArgs.push_back(arg);
        continue;
      }
      auto it = expandedArgs.find(arg);
      if (it == expandedArgs.end())
        return callOp.emitOpError()
               << "passes unsupported signal reference to coroutine; only "
                  "entire signals are supported";
      llvm::append_range(newArgs, it->second.getStates());
    }
    callOp.getArgsMutable().assign(newArgs);
  }

  // Remove the projections, which should now be unused, and the old arguments.
  SmallVector<Operation *> projectionOps;
  defineOp.walk([&](Operation *op) {
    if (signals::isProjection(op))
      projectionOps.push_back(op);
  });
  for (auto *op : llvm::reverse(projectionOps))
    if (op->use_empty())
      op->erase();
  for (auto arg : llvm::reverse(oldArgs)) {
    // Remove the old argument from the forwarded operands of branches.
    auto *block = arg.getOwner();
    for (auto &use : llvm::make_early_inc_range(block->getUses())) {
      auto branchOp = dyn_cast<BranchOpInterface>(use.getOwner());
      if (!branchOp || isa<CoroutineYieldOp>(use.getOwner()))
        continue;
      branchOp.getSuccessorOperands(use.getOperandNumber())
          .erase(arg.getArgNumber());
    }
    if (!arg.use_empty()) {
      auto d = defineOp.emitOpError()
               << "has unsupported use of signal argument";
      d.attachNote(arg.getUses().begin()->getOwner()->getLoc()) << "used here";
      return d;
    }
    arg.getOwner()->eraseArgument(arg.getArgNumber());
  }

  defineOp.setFunctionType(FunctionType::get(defineOp.getContext(), newArgTypes,
                                             defineOp.getResultTypes()));
  return success();
}

/// Get the builder appropriate for the given phase.
OpBuilder &ModuleLowering::getBuilder(Phase phase) {
  switch (phase) {
  case Phase::Initial:
    return initialBuilder;
  case Phase::Old:
  case Phase::New:
    return builder;
  case Phase::Clock:
    return snapshotBuilder;
  case Phase::Final:
    return finalBuilder;
  }
}

/// Get the lowered value, or emit a diagnostic and return null.
Value ModuleLowering::requireLoweredValue(Value value, Phase phase,
                                          Location useLoc) {
  if (auto lowered = loweredValues.lookup({value, phase}))
    return lowered;
  auto d = emitError(value.getLoc()) << "value has not been lowered";
  d.attachNote(useLoc) << "value used here";
  return {};
}

//===----------------------------------------------------------------------===//
// Operation Lowering
//===----------------------------------------------------------------------===//

/// Create a new `scf.if` operation with the given builder, or reuse a previous
/// `scf.if` if the builder's insertion point is located right after it.
static scf::IfOp createOrReuseIf(OpBuilder &builder, Value condition,
                                 bool withElse) {
  if (auto ip = builder.getInsertionPoint(); ip != builder.getBlock()->begin())
    if (auto ifOp = dyn_cast<scf::IfOp>(*std::prev(ip)))
      if (ifOp.getCondition() == condition)
        return ifOp;
  return scf::IfOp::create(builder, condition.getLoc(), condition, withElse);
}

// Operation and value lowering intentionally recurse to handle nested operation
// bodies and values such as signal probes and immutable casts.
// NOLINTBEGIN(misc-no-recursion)

/// This function is called from the lowering worklist in order to perform a
/// depth-first traversal of the surrounding module. These functions call
/// `lowerValue` to mark their operands as dependencies in the depth-first
/// traversal, and to map them to the lowered value in one go.
LogicalResult OpLowering::lower() {
  return TypeSwitch<Operation *, LogicalResult>(op)
      // Operations with special lowering.
      .Case<StateOp, sim::DPICallOp, MemoryOp, TapOp, InstanceOp,
            CoroutineInstanceOp, hw::TriggeredOp, hw::OutputOp, seq::InitialOp,
            llhd::FinalOp, sim::ClockedTerminateOp, llhd::SignalOp,
            llhd::ProbeOp, llhd::AssignOp, llhd::DriveOp>(
          [&](auto op) { return lower(op); })

      // Operations that should be skipped entirely and never land on the
      // worklist to be lowered.
      .Case<MemoryWritePortOp, MemoryReadPortOp>([&](auto op) {
        assert(false && "ports must be lowered by memory op");
        return failure();
      })

      // All other ops are simply cloned into the lowered model.
      .Default([&](auto) { return lowerDefault(); });
}

/// Called for all operations for which there is no special lowering. Simply
/// clones the operation.
LogicalResult OpLowering::lowerDefault() {
  // Make sure that all operand values are lowered first.
  IRMapping mapping;
  auto anyFailed = false;
  op->walk([&](Operation *nestedOp) {
    for (auto operand : nestedOp->getOperands()) {
      if (op->isAncestor(operand.getParentBlock()->getParentOp()))
        continue;
      auto lowered = lowerValue(operand, phase);
      if (!lowered)
        anyFailed = true;
      mapping.map(operand, lowered);
    }
  });
  if (initial)
    return success();
  if (anyFailed)
    return failure();

  // Clone the operation.
  auto *clonedOp = module.getBuilder(phase).clone(*op, mapping);

  // Keep track of the results.
  for (auto [oldResult, newResult] :
       llvm::zip(op->getResults(), clonedOp->getResults()))
    module.loweredValues[{oldResult, phase}] = newResult;

  return success();
}

/// Lower a state to a corresponding storage allocation and `write` of the
/// state's new value to it. This function uses the `Old` phase to get the
/// values at the state input before the current update, and then uses them to
/// compute the `New` value.
LogicalResult OpLowering::lower(StateOp op) {
  // Handle initialization.
  if (phase == Phase::Initial) {
    // Ensure the initial values of the register have been lowered before.
    if (initial) {
      for (auto initial : op.getInitials())
        lowerValue(initial, Phase::Initial);
      return success();
    }

    // Write the initial values to the allocated storage in the initial block.
    if (op.getInitials().empty())
      return success();
    for (auto [initial, result] :
         llvm::zip(op.getInitials(), op.getResults())) {
      auto value = lowerValue(initial, Phase::Initial);
      if (!value)
        return failure();
      auto state = module.getAllocatedState(result);
      if (!state)
        return failure();
      StateWriteOp::create(module.initialBuilder, value.getLoc(), state, value);
    }
    return success();
  }

  assert(phase == Phase::New);

  if (!initial) {
    if (!op.getClock())
      return op.emitOpError() << "must have a clock";
    if (op.getLatency() > 1)
      return op.emitOpError("latencies > 1 not supported yet");
  }

  return lowerStateful(op.getClock(), op.getEnable(), op.getReset(),
                       op.getInputs(), op.getResults(), [&](ValueRange inputs) {
                         return CallOp::create(module.builder, op.getLoc(),
                                               op.getResultTypes(), op.getArc(),
                                               inputs)
                             .getResults();
                       });
}

/// Lower a DPI call to a corresponding storage allocation and write of the
/// state's new value to it. This function uses the `Old` phase to get the
/// values at the state input before the current update, and then uses them to
/// compute the `New` value.
LogicalResult OpLowering::lower(sim::DPICallOp op) {
  // Handle unclocked DPI calls.
  if (!op.getClock()) {
    // Make sure that all operands have been lowered.
    SmallVector<Value> inputs;
    for (auto operand : op.getInputs())
      inputs.push_back(lowerValue(operand, phase));
    if (initial)
      return success();
    if (llvm::is_contained(inputs, Value{}))
      return failure();
    if (op.getEnable())
      return op.emitOpError() << "without clock cannot have an enable";

    // Lower the op to a regular function call.
    auto callOp =
        func::CallOp::create(module.getBuilder(phase), op.getLoc(),
                             op.getCalleeAttr(), op.getResultTypes(), inputs);
    for (auto [oldResult, newResult] :
         llvm::zip(op.getResults(), callOp.getResults()))
      module.loweredValues[{oldResult, phase}] = newResult;
    return success();
  }

  assert(phase == Phase::New);

  return lowerStateful(op.getClock(), op.getEnable(), /*reset=*/{},
                       op.getInputs(), op.getResults(), [&](ValueRange inputs) {
                         return func::CallOp::create(
                                    module.builder, op.getLoc(),
                                    op.getCalleeAttr(), op.getResultTypes(),
                                    inputs)
                             .getResults();
                       });
}

/// Lower a state to a corresponding storage allocation and `write` of the
/// state's new value to it. This function uses the `Old` phase to get the
/// values at the state input before the current update, and then uses them to
/// compute the `New` value.
LogicalResult OpLowering::lowerStateful(
    Value clock, Value enable, Value reset, ValueRange inputs,
    ResultRange results,
    llvm::function_ref<ValueRange(ValueRange)> createMapping) {
  // Ensure all operands are lowered before we lower the op itself. State ops
  // are special in that they require the "old" value of their inputs and
  // enable, in order to compute the updated "new" value. The clock needs to be
  // the "new" value though, such that other states can act as a clock source.
  if (initial) {
    lowerClock(clock);
    if (enable)
      lowerValue(enable, Phase::Old);
    if (reset)
      lowerValue(reset, Phase::Old);
    for (auto input : inputs)
      lowerValue(input, Phase::Old);
    return success();
  }

  // Check if we're inserting right after an `if` op for the same clock edge, in
  // which case we can reuse that op. Otherwise, create the new `if` op.
  auto ifClockOp = createIfClockOp(clock);
  if (!ifClockOp)
    return failure();
  OpBuilder::InsertionGuard guard(module.builder);
  module.builder.setInsertionPoint(ifClockOp.thenYield());

  // Make sure we have the state storage available such that we can read and
  // write from and to them.
  SmallVector<Value> states;
  for (auto result : results) {
    auto state = module.getAllocatedState(result);
    if (!state)
      return failure();
    states.push_back(state);
  }

  // Handle the reset.
  if (reset) {
    // Check if we can reuse a previous reset value.
    auto &[unloweredReset, loweredReset] = module.prevReset;
    if (unloweredReset != reset ||
        loweredReset.getParentBlock() != module.builder.getBlock()) {
      unloweredReset = reset;
      loweredReset = lowerValue(reset, Phase::Old);
      if (!loweredReset)
        return failure();
    }

    // Check if we're inserting right after an if op for the same reset, in
    // which case we can reuse that op. Otherwise create the new if op.
    auto ifResetOp = createOrReuseIf(module.builder, loweredReset, true);
    module.builder.setInsertionPoint(ifResetOp.thenYield());

    // Generate the zero value writes.
    for (auto state : states) {
      auto type = cast<StateType>(state.getType()).getType();
      Value value = ConstantOp::create(
          module.builder, loweredReset.getLoc(),
          module.builder.getIntegerType(hw::getBitWidth(type)), 0);
      if (value.getType() != type)
        value = BitcastOp::create(module.builder, loweredReset.getLoc(), type,
                                  value);
      StateWriteOp::create(module.builder, loweredReset.getLoc(), state, value);
    }
    module.builder.setInsertionPoint(ifResetOp.elseYield());
  }

  // Handle the enable.
  if (enable) {
    // Check if we can reuse a previous enable value.
    auto &[unloweredEnable, loweredEnable] = module.prevEnable;
    if (unloweredEnable != enable ||
        loweredEnable.getParentBlock() != module.builder.getBlock()) {
      unloweredEnable = enable;
      loweredEnable = lowerValue(enable, Phase::Old);
      if (!loweredEnable)
        return failure();
    }

    // Check if we're inserting right after an if op for the same enable, in
    // which case we can reuse that op. Otherwise create the new if op.
    auto ifEnableOp = createOrReuseIf(module.builder, loweredEnable, false);
    module.builder.setInsertionPoint(ifEnableOp.thenYield());
  }

  // Get the transfer function inputs. This potentially inserts read ops.
  SmallVector<Value> loweredInputs;
  for (auto input : inputs) {
    auto lowered = lowerValue(input, Phase::Old);
    if (!lowered)
      return failure();
    loweredInputs.push_back(lowered);
  }

  // Compute the transfer function and write its results to the state's storage.
  // Clocks derived from the state observe the new value in another evaluation,
  // which `lowerClockChecks` requests if the clock changes.
  auto loweredResults = createMapping(loweredInputs);
  for (auto [state, value] : llvm::zip(states, loweredResults))
    StateWriteOp::create(module.builder, value.getLoc(), state, value);

  // Coroutines observe the values of states before they are updated. Request
  // another evaluation in the same time step, such that they observe the
  // updated values.
  if (module.hasCoroutines && llvm::any_of(results, [&](Value result) {
        return module.isObserved(result);
      }))
    module.requestDelta(module.builder, ifClockOp.getLoc());

  // Since we just wrote the new state value to storage, insert read ops just
  // before the if op that keep the old value around for any later ops that
  // still need it.
  module.builder.setInsertionPoint(ifClockOp);
  for (auto [state, result] : llvm::zip(states, results)) {
    auto oldValue = StateReadOp::create(module.builder, result.getLoc(), state);
    module.loweredValues[{result, Phase::Old}] = oldValue;
  }

  return success();
}

/// Lower a memory and its read and write ports to corresponding
/// `arc.memory_write` operations. Reads are also executed at this point and
/// stored in `loweredValues` for later operations to pick up.
LogicalResult OpLowering::lower(MemoryOp op) {
  assert(phase == Phase::New);

  // Collect all the reads and writes.
  SmallVector<MemoryReadPortOp> reads;
  SmallVector<MemoryWritePortOp> writes;

  for (auto *user : op->getUsers()) {
    if (auto read = dyn_cast<MemoryReadPortOp>(user)) {
      reads.push_back(read);
    } else if (auto write = dyn_cast<MemoryWritePortOp>(user)) {
      writes.push_back(write);
    } else {
      auto d = op.emitOpError()
               << "users must all be memory read or write port ops";
      d.attachNote(user->getLoc())
          << "but found " << user->getName() << " user here";
      return d;
    }
  }

  // Ensure all operands are lowered before we lower the memory itself.
  if (initial) {
    for (auto read : reads)
      lowerValue(read, Phase::Old);
    for (auto write : writes) {
      if (write.getClock())
        lowerClock(write.getClock());
      for (auto input : write.getInputs())
        lowerValue(input, Phase::Old);
    }
    return success();
  }

  // Get the allocated storage for the memory.
  auto state = module.getAllocatedState(op->getResult(0));

  // Since we are going to write new values into storage, insert read ops that
  // keep the old values around for any later ops that still need them.
  for (auto read : reads) {
    auto oldValue = lowerValue(read, Phase::Old);
    if (!oldValue)
      return failure();
    module.loweredValues[{read, Phase::Old}] = oldValue;
  }

  // Lower the writes.
  for (auto write : writes) {
    if (!write.getClock())
      return write.emitOpError() << "must have a clock";
    if (write.getLatency() > 1)
      return write.emitOpError("latencies > 1 not supported yet");

    // Create the if op for the clock edge.
    auto ifClockOp = createIfClockOp(write.getClock());
    if (!ifClockOp)
      return failure();
    OpBuilder::InsertionGuard guard(module.builder);
    module.builder.setInsertionPoint(ifClockOp.thenYield());

    // Call the arc that computes the address, data, and enable.
    SmallVector<Value> inputs;
    for (auto input : write.getInputs()) {
      auto lowered = lowerValue(input, Phase::Old);
      if (!lowered)
        return failure();
      inputs.push_back(lowered);
    }
    auto callOp =
        CallOp::create(module.builder, write.getLoc(),
                       write.getArcResultTypes(), write.getArc(), inputs);

    // If the write has an enable, wrap the remaining logic in an if op.
    if (write.getEnable()) {
      auto ifEnableOp = createOrReuseIf(
          module.builder, callOp.getResult(write.getEnableIdx()), false);
      module.builder.setInsertionPoint(ifEnableOp.thenYield());
    }

    // If the write is masked, read the current
    // value in the memory and merge it with the updated value.
    auto address = callOp.getResult(write.getAddressIdx());
    auto data = callOp.getResult(write.getDataIdx());
    if (write.getMask()) {
      auto mask = callOp.getResult(write.getMaskIdx(write.getEnable()));
      auto maskInv = module.builder.createOrFold<comb::XorOp>(
          write.getLoc(), mask,
          ConstantOp::create(module.builder, write.getLoc(), mask.getType(),
                             -1),
          true);
      auto oldData =
          MemoryReadOp::create(module.builder, write.getLoc(), state, address);
      auto oldMasked = comb::AndOp::create(module.builder, write.getLoc(),
                                           maskInv, oldData, true);
      auto newMasked =
          comb::AndOp::create(module.builder, write.getLoc(), mask, data, true);
      data = comb::OrOp::create(module.builder, write.getLoc(), oldMasked,
                                newMasked, true);
    }

    // Actually write to the memory.
    MemoryWriteOp::create(module.builder, write.getLoc(), state, address, data);
  }

  return success();
}

/// Lower a tap by allocating state storage for it and writing the current value
/// observed by the tap to it.
LogicalResult OpLowering::lower(TapOp op) {
  assert(phase == Phase::New);

  // Taps of signals observe the signal's current value, instead of its value
  // at the beginning of the evaluation.
  Value value;
  if (auto probeOp = op.getValue().getDefiningOp<llhd::ProbeOp>()) {
    llhd::SignalOp rootOp;
    SmallVector<signals::Projection> projections;
    if (failed(lowerRef(probeOp.getSignal(), phase, rootOp, projections)))
      return failure();
    if (initial)
      return success();
    value = signals::emitProbe(module.builder, op.getLoc(),
                               module.getSignalStorage(rootOp), projections);
  } else {
    value = lowerValue(op.getValue(), phase);
  }
  if (initial)
    return success();
  if (!value)
    return failure();

  auto &state = module.allocatedTaps[op];
  if (!state) {
    auto alloc = AllocStateOp::create(module.allocBuilder, op.getLoc(),
                                      StateType::get(value.getType()),
                                      module.storageArg, true);
    alloc->setAttr("names", op.getNamesAttr());
    state = alloc;
  }
  StateWriteOp::create(module.builder, op.getLoc(), state, value);
  return success();
}

/// Lower an instance by allocating state storage for each of its inputs and
/// writing the current value into that storage. This makes instance inputs
/// behave like outputs of the top-level module.
LogicalResult OpLowering::lower(InstanceOp op) {
  assert(phase == Phase::New);

  // Get the current values flowing into the instance's inputs.
  SmallVector<Value> values;
  for (auto operand : op.getOperands())
    values.push_back(lowerValue(operand, Phase::New));
  if (initial)
    return success();
  if (llvm::is_contained(values, Value{}))
    return failure();

  // Then allocate storage for each instance input and assign the corresponding
  // value.
  for (auto [value, name] : llvm::zip(values, op.getArgNames())) {
    auto state = AllocStateOp::create(module.allocBuilder, value.getLoc(),
                                      StateType::get(value.getType()),
                                      module.storageArg);
    state->setAttr("name", module.builder.getStringAttr(
                               op.getInstanceName() + "/" +
                               cast<StringAttr>(name).getValue()));
    StateWriteOp::create(module.builder, value.getLoc(), state, value);
  }

  // HACK: Also ensure that storage has been allocated for all outputs.
  // Otherwise only the actually used instance outputs would be allocated, which
  // would make the optimization user-visible. Remove this once we use the debug
  // dialect.
  for (auto result : op.getResults())
    module.getAllocatedState(result);

  return success();
}

/// Lower a coroutine instance.
///
/// An `arc.coroutine.instance` runs a top-level coroutine continuously inside a
/// model. The coroutine's program counter, local state, and next wakeup time
/// are kept in persistent state slots, and the values it yields are latched
/// into result slots so they remain readable on evaluations where the coroutine
/// does not run. On every evaluation the instance re-enters the coroutine if
/// its scheduled wakeup time has been reached, stores the resulting program
/// counter, state, and yielded values, and folds the next wakeup time into the
/// model's global wakeup schedule.
///
/// A coroutine that has halted or returned must never be re-entered. Instead of
/// inspecting the program counter on entry, the lowering forces the stored
/// wakeup time to `UINT64_MAX` ("never") as soon as the coroutine reports a
/// halt or return, so the time guard alone keeps it suspended.
LogicalResult OpLowering::lower(CoroutineInstanceOp op) {
  assert(phase == Phase::New);

  // A coroutine samples its arguments in the Old phase, before any states are
  // updated in this evaluation. This matches the semantics of processes in
  // SystemVerilog, which execute before the nonblocking assignments of
  // registers triggered by the same clock edge take effect. State updates
  // request another evaluation in the same time step, in which the coroutine
  // observes the updated values.
  //
  // Signal references are passed as the states holding the signal's value and
  // shadow storage. For the purpose of change detection, the argument's value
  // is the current value of the signal.
  SmallVector<Value> inputs;
  SmallVector<Value> callArgs;
  SmallVector<std::pair<Value, Value>> signalSnapshots;
  // The value states of elementwise signal arguments by input index. Their
  // changes are detected element by element on the states, rather than on a
  // snapshot of the entire array.
  DenseMap<unsigned, Value> elementwiseInputs;
  bool anyFailed = false;
  for (auto input : op.getArgs()) {
    if (isa<llhd::RefType>(input.getType())) {
      auto sigOp = input.getDefiningOp<llhd::SignalOp>();
      if (!sigOp) {
        if (!initial)
          op.emitOpError() << "has unsupported signal reference argument";
        anyFailed = true;
        continue;
      }
      if (initial)
        continue;
      module.allocateSignalShadow(sigOp);
      auto &storage = module.getSignalStorage(sigOp);
      if (signals::isElementwise(sigOp.getType().getNestedType())) {
        elementwiseInputs.insert({inputs.size(), storage.value});
        inputs.push_back(storage.value);
        llvm::append_range(callArgs, storage.getStates());
        continue;
      }
      inputs.push_back(module.getSnapshot(storage.value));
      // Comparing elementwise signals after every call would copy and compare
      // the entire signal. Drives of such signals by the coroutine request a
      // re-evaluation themselves, but are not marked as active changes.
      if (!signals::isElementwise(sigOp.getType().getNestedType()))
        if (module.isObserved(sigOp.getOperation()))
          signalSnapshots.push_back({storage.value, inputs.back()});
      llvm::append_range(callArgs, storage.getStates());
      continue;
    }
    inputs.push_back(lowerValue(input, Phase::Old));
    callArgs.push_back(inputs.back());
    auto index = inputs.size() - 1;
    if (!initial && inputs.back() && module.canLowerInClockPhase(input) &&
        (index >= op.getSensitivityMask().size() ||
         op.getSensitivityMask()[index]))
      module.checkedValues.push_back(inputs.back());
  }
  if (initial)
    return success();
  if (anyFailed || llvm::is_contained(inputs, Value{}))
    return failure();

  // Resolve the callee to obtain its state, program counter, and result types.
  // The callee's last result is the next wakeup time; it is consumed for
  // scheduling and not exposed as a result of the instance.
  auto callee = op.getCalleeAttr();
  auto defineOp =
      module.symbolTable.lookup<CoroutineDefineOp>(callee.getAttr());
  assert(defineOp && "verified by CoroutineInstanceOp::verifySymbolUses");
  if (failed(module.lowerCoroutineSignals(defineOp)))
    return failure();
  auto loc = op.getLoc();
  auto *context = op.getContext();
  auto stateType = CoroutineStateType::get(context, callee);
  auto pcType = CoroutinePCType::get(context, callee);
  auto i64Type = module.builder.getI64Type();

  // Allocate the persistent program counter, state, and wakeup slots. Their
  // zero-initialized contents represent the coroutine's start program counter,
  // an unread initial state, and a wakeup time of zero ("run immediately").
  auto pcSlot = AllocStateOp::create(module.allocBuilder, loc,
                                     StateType::get(pcType), module.storageArg);
  auto stateSlot = AllocStateOp::create(
      module.allocBuilder, loc, StateType::get(stateType), module.storageArg);
  auto wakeupSlot = AllocStateOp::create(
      module.allocBuilder, loc, StateType::get(i64Type), module.storageArg);

  // Allocate a slot for each yielded value so that it persists across
  // evaluations where the coroutine does not run.
  SmallVector<Value> resultSlots;
  for (auto result : op.getResults()) {
    auto slot = module.getAllocatedState(result);
    if (!slot)
      return failure();
    resultSlots.push_back(slot);
  }

  // Detect changes on the observed arguments: each argument's value from the
  // previous evaluation is held in a state slot, and a change is an inequality
  // against the freshly sampled value. The observe bitmask reported by the
  // coroutine on its last run selects which arguments matter; unobserved
  // changes are ignored. The previous-value slots are updated unconditionally
  // so they always track the latest value.
  //
  // Elementwise signals are large arrays, which would be copied and compared
  // as a whole in every evaluation. Their previous value is only recorded when
  // the coroutine starts observing them, and only compared while it observes
  // them, which detects the same changes.
  SmallVector<std::tuple<unsigned, Value, Value>> elementwiseObserved;
  Value maskSlot;
  Value anyChange = hw::ConstantOp::create(module.builder, loc,
                                           module.builder.getI1Type(), 0);
  if (!inputs.empty()) {
    auto maskType = module.builder.getIntegerType(inputs.size());
    maskSlot = AllocStateOp::create(
        module.allocBuilder, loc, StateType::get(maskType), module.storageArg);
    auto mask = StateReadOp::create(module.builder, loc, maskSlot);
    for (auto [index, input] : llvm::enumerate(inputs)) {
      if (!op.getSensitivityMask()[index])
        continue;
      if (auto it = elementwiseInputs.find(index);
          it != elementwiseInputs.end()) {
        auto valueState = it->second;
        auto maskBit = comb::ExtractOp::create(module.builder, loc, mask,
                                               static_cast<unsigned>(index),
                                               /*bitWidth=*/1);
        auto prevSlot = AllocStateOp::create(
            module.allocBuilder, loc, valueState.getType(), module.storageArg);
        elementwiseObserved.push_back(
            {static_cast<unsigned>(index), prevSlot.getResult(), valueState});
        auto ifOp = scf::IfOp::create(module.builder, loc,
                                      module.builder.getI1Type(), maskBit,
                                      /*withElseRegion=*/true);
        {
          OpBuilder::InsertionGuard guard(module.builder);
          module.builder.setInsertionPointToStart(ifOp.thenBlock());
          scf::YieldOp::create(module.builder, loc,
                               signals::emitElementsChanged(
                                   module.builder, loc, valueState, prevSlot));
          module.builder.setInsertionPointToStart(ifOp.elseBlock());
          Value unchanged = hw::ConstantOp::create(
              module.builder, loc, module.builder.getI1Type(), 0);
          scf::YieldOp::create(module.builder, loc, unchanged);
        }
        anyChange = comb::OrOp::create(module.builder, loc, anyChange,
                                       ifOp.getResult(0));
        continue;
      }
      auto prevSlot = AllocStateOp::create(module.allocBuilder, loc,
                                           StateType::get(input.getType()),
                                           module.storageArg);
      auto prev = StateReadOp::create(module.builder, loc, prevSlot);
      StateWriteOp::create(module.builder, loc, prevSlot, input);
      Value changed;
      if (signals::isSupportedType(input.getType()))
        changed = signals::emitChanged(module.builder, loc, input, prev);
      else
        return op.emitOpError() << "cannot detect changes of argument of type "
                                << input.getType();
      auto maskBit =
          comb::ExtractOp::create(module.builder, loc, mask,
                                  static_cast<unsigned>(index), /*bitWidth=*/1);
      auto masked = comb::AndOp::create(module.builder, loc, changed, maskBit);
      anyChange = comb::OrOp::create(module.builder, loc, anyChange, masked);
    }
  }

  // Re-enter the coroutine if its scheduled wakeup time has been reached or if
  // an observed argument changed.
  auto now = CurrentTimeOp::create(module.builder, loc, module.arcContext);
  auto wakeup = StateReadOp::create(module.builder, loc, wakeupSlot);
  auto timeReady = comb::ICmpOp::create(module.builder, loc,
                                        comb::ICmpPredicate::uge, now, wakeup);
  auto ready = comb::OrOp::create(module.builder, loc, timeReady, anyChange);
  auto ifOp =
      scf::IfOp::create(module.builder, loc, ready, /*withElseRegion=*/false);
  {
    OpBuilder::InsertionGuard guard(module.builder);
    module.builder.setInsertionPoint(ifOp.thenYield());

    auto oldState = StateReadOp::create(module.builder, loc, stateSlot);
    auto oldPc = StateReadOp::create(module.builder, loc, pcSlot);

    // The call returns the resume state and program counter followed by the
    // coroutine's own results, the last of which is the next wakeup time.
    SmallVector<Type> callResultTypes;
    callResultTypes.push_back(stateType);
    callResultTypes.push_back(pcType);
    llvm::append_range(callResultTypes, defineOp.getResultTypes());
    auto call = CoroutineCallOp::create(module.builder, loc, callResultTypes,
                                        callee, oldState, oldPc, callArgs);
    auto newState = call.getResult(0);
    auto newPc = call.getResult(1);
    auto wakeupNew = call.getResults().back();
    auto maskNew = call.getResult(2 + op.getNumResults());

    // Force the wakeup time to "never" once the coroutine halts or returns, so
    // the time guard above prevents it from ever being re-entered.
    auto isHalt = CoroutinePCIsHaltOp::create(module.builder, loc, newPc);
    auto isReturn = CoroutinePCIsReturnOp::create(module.builder, loc, newPc);
    auto isDone = comb::OrOp::create(module.builder, loc, isHalt, isReturn);
    auto never = hw::ConstantOp::create(module.builder, loc, i64Type, -1);
    auto wakeupEff =
        comb::MuxOp::create(module.builder, loc, isDone, never, wakeupNew);

    StateWriteOp::create(module.builder, loc, stateSlot, newState);
    StateWriteOp::create(module.builder, loc, pcSlot, newPc);
    StateWriteOp::create(module.builder, loc, wakeupSlot, wakeupEff);
    if (maskSlot)
      StateWriteOp::create(module.builder, loc, maskSlot, maskNew);

    // Record the value of the elementwise signals the coroutine observes from
    // now on.
    for (auto [index, prevSlot, valueState] : elementwiseObserved) {
      auto observes = comb::ExtractOp::create(module.builder, loc, maskNew,
                                              index, /*bitWidth=*/1);
      auto ifObserves = scf::IfOp::create(module.builder, loc, observes,
                                          /*withElseRegion=*/false);
      OpBuilder::InsertionGuard guard(module.builder);
      module.builder.setInsertionPoint(ifObserves.thenYield());
      signals::emitCopyElements(module.builder, loc, prevSlot, valueState);
    }

    // Update the yielded values, and request a re-evaluation of the model if
    // any of them changed.
    Value anyResultChanged;
    for (auto [index, slot] : llvm::enumerate(resultSlots)) {
      auto newValue = call.getResult(2 + index);
      auto oldValue = StateReadOp::create(module.builder, loc, slot);
      StateWriteOp::create(module.builder, loc, slot, newValue);
      if (!signals::isSupportedType(newValue.getType()) ||
          !module.isObserved(op.getResult(index)))
        continue;
      Value changed =
          signals::emitChanged(module.builder, loc, oldValue, newValue);
      anyResultChanged = anyResultChanged
                             ? comb::OrOp::create(module.builder, loc,
                                                  anyResultChanged, changed)
                             : changed;
    }

    // Signals passed to the coroutine may have been changed by it. The
    // coroutine requests a re-evaluation itself in that case. Changes of
    // results and signals are active changes.
    Value anySignalChanged;
    for (auto [state, snapshot] : signalSnapshots) {
      auto current = StateReadOp::create(module.builder, loc, state);
      Value changed =
          signals::emitChanged(module.builder, loc, current, snapshot);
      anySignalChanged = anySignalChanged
                             ? comb::OrOp::create(module.builder, loc,
                                                  anySignalChanged, changed)
                             : changed;
    }
    if (anyResultChanged) {
      auto ifChangedOp =
          scf::IfOp::create(module.builder, loc, anyResultChanged, false);
      OpBuilder::InsertionGuard guard(module.builder);
      module.builder.setInsertionPoint(ifChangedOp.thenYield());
      module.requestDelta(module.builder, loc);
      module.markActiveChange(module.builder, loc);
    }
    if (anySignalChanged) {
      auto ifChangedOp =
          scf::IfOp::create(module.builder, loc, anySignalChanged, false);
      OpBuilder::InsertionGuard guard(module.builder);
      module.builder.setInsertionPoint(ifChangedOp.thenYield());
      module.markActiveChange(module.builder, loc);
    }
  }

  // Fold the coroutine's pending wakeup time into the model's wakeup schedule.
  // This runs unconditionally: even when the coroutine did not execute this
  // evaluation, its stored wakeup must keep the model scheduled.
  auto curWakeup = StateReadOp::create(module.builder, loc, wakeupSlot);
  auto nextWakeup =
      GetNextWakeupOp::create(module.builder, loc, module.arcContext);
  auto minWakeup =
      arith::MinUIOp::create(module.builder, loc, curWakeup, nextWakeup);
  SetNextWakeupOp::create(module.builder, loc, module.arcContext, minWakeup);

  return success();
}

/// Lower `hw.triggered` by inlining its body under a posedge check.
LogicalResult OpLowering::lower(hw::TriggeredOp op) {
  assert(phase == Phase::New);

  if (op.getEvent() != hw::EventControl::AtPosEdge) {
    if (!initial)
      return op.emitOpError("only posedge triggers are supported");
    return success();
  }

  if (initial)
    lowerClock(op.getTrigger());
  SmallVector<Value> inputs;
  for (auto input : op.getInputs())
    inputs.push_back(lowerValue(input, Phase::Old));
  if (initial)
    return success();
  if (llvm::is_contained(inputs, Value{}))
    return failure();

  auto ifClockOp = createIfClockOp(op.getTrigger());
  if (!ifClockOp)
    return failure();

  OpBuilder::InsertionGuard guard(module.builder);
  module.builder.setInsertionPoint(ifClockOp.thenYield());

  // Expose the trigger inputs as values for the body block arguments.
  for (auto [arg, input] : llvm::zip(op.getBodyBlock()->getArguments(), inputs))
    module.loweredValues[{arg, Phase::New}] = input;
  for (auto &bodyOp : llvm::make_early_inc_range(*op.getBodyBlock())) {
    OpLowering bodyLowering(&bodyOp, Phase::New, module);
    bodyLowering.initial = false;
    if (failed(bodyLowering.lower()))
      return failure();
  }

  return success();
}

/// Lower the main module's outputs by allocating storage for each and then
/// writing the current value into that storage.
LogicalResult OpLowering::lower(hw::OutputOp op) {
  assert(phase == Phase::New);

  // First get the current value of all outputs.
  SmallVector<Value> values;
  for (auto operand : op.getOperands())
    values.push_back(lowerValue(operand, Phase::New));
  if (initial)
    return success();
  if (llvm::is_contained(values, Value{}))
    return failure();

  // Then allocate storage for each output and assign the corresponding value.
  for (auto [value, name] :
       llvm::zip(values, module.moduleOp.getOutputNames())) {
    auto state = RootOutputOp::create(
        module.allocBuilder, value.getLoc(), StateType::get(value.getType()),
        cast<StringAttr>(name), module.storageArg);
    StateWriteOp::create(module.builder, value.getLoc(), state, value);
  }
  return success();
}

/// Lower `seq.initial` ops by inlining them into the `arc.initial` op.
LogicalResult OpLowering::lower(seq::InitialOp op) {
  assert(phase == Phase::Initial);

  // First get the initial value of all operands.
  SmallVector<Value> operands;
  for (auto operand : op.getOperands())
    operands.push_back(lowerValue(operand, Phase::Initial));
  if (initial)
    return success();
  if (llvm::is_contained(operands, Value{}))
    return failure();

  // Expose the `seq.initial` operands as values for the block arguments.
  for (auto [arg, operand] : llvm::zip(op.getBody().getArguments(), operands))
    module.loweredValues[{arg, Phase::Initial}] = operand;

  // Lower each op in the body. We maintain a mapping from original values
  // defined in the body to their cloned counterparts.
  IRMapping bodyMapping;
  auto *initialBlock = module.initialBuilder.getBlock();

  for (auto &bodyOp : op.getOps()) {
    if (isa<seq::YieldOp>(bodyOp))
      continue;

    // Clone the operation.
    auto *clonedOp = module.initialBuilder.clone(bodyOp, bodyMapping);
    auto result = clonedOp->walk([&](Operation *nestedClonedOp) {
      for (auto &operand : nestedClonedOp->getOpOperands()) {
        // Skip operands defined within the cloned tree.
        if (clonedOp->isAncestor(operand.get().getParentBlock()->getParentOp()))
          continue;
        // Skip operands defined within the initial block (e.g., results of
        // previously lowered ops like our zeroTime).
        if (auto *defOp = operand.get().getDefiningOp())
          if (defOp->getBlock() == initialBlock)
            continue;
        auto value = module.requireLoweredValue(operand.get(), Phase::Initial,
                                                nestedClonedOp->getLoc());
        if (!value)
          return WalkResult::interrupt();
        operand.set(value);
      }
      return WalkResult::advance();
    });
    if (result.wasInterrupted())
      return failure();

    // Keep track of the results in both mappings.
    for (auto [result, lowered] :
         llvm::zip(bodyOp.getResults(), clonedOp->getResults())) {
      bodyMapping.map(result, lowered);
      module.loweredValues[{result, Phase::Initial}] = lowered;
    }
  }

  // Expose the operands of `seq.yield` as results from the initial op.
  auto *terminator = op.getBodyBlock()->getTerminator();
  for (auto [result, operand] :
       llvm::zip(op.getResults(), terminator->getOperands())) {
    auto value = module.requireLoweredValue(operand, Phase::Initial,
                                            terminator->getLoc());
    if (!value)
      return failure();
    module.loweredValues[{result, Phase::Initial}] = value;
  }

  return success();
}

/// Lower `llhd.final` ops into `scf.execute_region` ops in the `arc.final` op.
LogicalResult OpLowering::lower(llhd::FinalOp op) {
  assert(phase == Phase::Final);

  // Determine the uses of values defined outside the op.
  SmallVector<Value> externalOperands;
  op.walk([&](Operation *nestedOp) {
    for (auto value : nestedOp->getOperands())
      if (!op->isAncestor(value.getParentBlock()->getParentOp()))
        externalOperands.push_back(value);
  });

  // Make sure that all uses of external values are lowered first.
  IRMapping mapping;
  for (auto operand : externalOperands) {
    auto lowered = lowerValue(operand, Phase::Final);
    if (!initial && !lowered)
      return failure();
    mapping.map(operand, lowered);
  }
  if (initial)
    return success();

  // Handle the simple case where the final op contains only one block, which we
  // can inline directly.
  if (op.getBody().hasOneBlock()) {
    for (auto &bodyOp : op.getBody().front().without_terminator())
      module.finalBuilder.clone(bodyOp, mapping);
    return success();
  }

  // Create a new `scf.execute_region` op and clone the entire `llhd.final` body
  // region into it. Replace `llhd.halt` ops with `scf.yield`.
  auto executeOp = scf::ExecuteRegionOp::create(module.finalBuilder,
                                                op.getLoc(), TypeRange{});
  module.finalBuilder.cloneRegionBefore(op.getBody(), executeOp.getRegion(),
                                        executeOp.getRegion().begin(), mapping);
  executeOp.walk([&](llhd::HaltOp haltOp) {
    auto builder = OpBuilder(haltOp);
    scf::YieldOp::create(builder, haltOp.getLoc());
    haltOp.erase();
  });

  return success();
}

LogicalResult OpLowering::lower(sim::ClockedTerminateOp op) {
  if (phase != Phase::New)
    return success();

  if (initial) {
    lowerClock(op.getClock());
    lowerValue(op.getCondition(), phase);
    return success();
  }

  auto ifClockOp = createIfClockOp(op.getClock());
  if (!ifClockOp)
    return failure();

  OpBuilder::InsertionGuard guard(module.builder);
  module.builder.setInsertionPoint(ifClockOp.thenYield());

  auto loc = op.getLoc();
  Value cond = lowerValue(op.getCondition(), phase);
  if (!cond)
    return op.emitOpError("Failed to lower condition");

  auto ifOp = createOrReuseIf(module.builder, cond, false);
  if (!ifOp)
    return op.emitOpError("Failed to create condition block");

  module.builder.setInsertionPoint(ifOp.thenYield());
  arc::TerminateOp::create(module.builder, loc, module.arcContext,
                           op.getSuccessAttr());

  return success();
}

/// Get the value continuously assigned to a signal, if the signal's only
/// driver is an unconditional `llhd.assign` of the entire signal in the module,
/// and the value does not depend on the signal itself. Continuous assignments
/// are evaluated as part of the initialization of the design, so such a signal
/// starts out with the assigned value computed from the initial values of
/// other signals and states, rather than the signal's own initial value. This
/// avoids spurious changes in the first evaluation, such as a rising edge of a
/// clock that is continuously assigned from a clock initialized to 1.
Value ModuleLowering::getContinuousAssignValue(llhd::SignalOp op) {
  if (auto it = continuousAssignValues.find(op);
      it != continuousAssignValues.end())
    return it->second;
  // Insert a null value first, which also terminates the recursion below for
  // signals that depend on themselves.
  continuousAssignValues[op] = {};

  // Check whether an op is an unconditional assignment of the entire signal in
  // the module.
  auto isWholeAssign = [&](Operation *user) {
    auto userAssign = dyn_cast<llhd::AssignOp>(user);
    return userAssign && !userAssign.getEnable() &&
           userAssign.getSignal() == op.getResult() &&
           userAssign->getParentOp() == op->getParentOp();
  };

  // Find the single driver. Coroutines may receive the signal to read it, for
  // example through a hierarchical reference. A variable that is continuously
  // assigned cannot be written by procedures, so they do not drive it.
  llhd::AssignOp assignOp;
  bool multipleDrivers = false;
  for (auto *user : op->getUsers()) {
    if (isa<llhd::ProbeOp, CoroutineInstanceOp>(user))
      continue;
    if (!isWholeAssign(user) || assignOp)
      multipleDrivers = true;
    else
      assignOp = cast<llhd::AssignOp>(user);
  }

  // An assignment of a constant only changes the signal once, at the beginning
  // of the simulation. For example, an initial procedure that assigns a
  // constant is lowered to such an assignment. Other drivers, such as
  // coroutines of later initial procedures, may overwrite the value. Apply the
  // assignment as the initial value of the signal, rather than in the first
  // evaluation, which would overwrite the values assigned by coroutines in that
  // evaluation.
  Value constValue;
  for (auto *user : op->getUsers()) {
    if (!isWholeAssign(user))
      continue;
    auto value = cast<llhd::AssignOp>(user).getValue();
    if (!value.getDefiningOp<hw::ConstantOp>())
      continue;
    initialAssigns.insert(user);
    constValue = value;
  }
  if (multipleDrivers || !assignOp) {
    continuousAssignValues[op] = constValue;
    return constValue;
  }

  // Make sure that the assigned value does not depend on the signal, through
  // combinational ops and other continuously assigned signals. Give up on
  // large fan-in cones.
  SmallVector<Value> worklist{assignOp.getValue()};
  DenseSet<Value> visited;
  while (!worklist.empty()) {
    auto value = worklist.pop_back_val();
    if (!visited.insert(value).second)
      continue;
    if (visited.size() > 10000)
      return {};
    auto *defOp = value.getDefiningOp();
    if (!defOp)
      continue;
    if (auto probeOp = dyn_cast<llhd::ProbeOp>(defOp)) {
      auto signalOp = probeOp.getSignal().getDefiningOp<llhd::SignalOp>();
      if (signalOp == op)
        return {};
      if (signalOp)
        if (auto otherValue = getContinuousAssignValue(signalOp))
          worklist.push_back(otherValue);
      continue;
    }
    if (isa<CallOp, seq::ToClockOp, seq::FromClockOp>(defOp) ||
        isa<comb::CombDialect, hw::HWDialect>(defOp->getDialect())) {
      worklist.append(defOp->operand_begin(), defOp->operand_end());
      continue;
    }
    // Only use values computed from states, which hold their initial values
    // in the initial phase. Coroutines have not run yet, so their results are
    // not meaningful, and procedures may assign the signal later on.
    if (!isa<StateOp>(defOp))
      return {};
  }
  continuousAssignValues[op] = assignOp.getValue();
  return assignOp.getValue();
}

/// Lower an LLHD signal to an allocated state, and store its initial value
/// into the state in the initial phase.
LogicalResult OpLowering::lower(llhd::SignalOp op) {
  if (phase != Phase::Initial)
    return op.emitOpError("must be lowered in initial phase");
  Value source = module.getContinuousAssignValue(op);
  if (!source)
    source = op.getInit();
  Value init;
  if (source)
    init = lowerValue(source, Phase::Initial);
  if (initial)
    return success();
  if (source && !init)
    return failure();

  auto &storage = module.getSignalStorage(op);
  if (init)
    StateWriteOp::create(module.initialBuilder, op.getLoc(), storage.value,
                         init);
  return success();
}

/// Resolve a reference to the LLHD signal it is derived from, and the chain of
/// projections that select a part of that signal. The dynamic indices of the
/// projections are lowered in the given phase.
LogicalResult
OpLowering::lowerRef(Value ref, Phase phase, llhd::SignalOp &rootOp,
                     SmallVectorImpl<signals::Projection> &projections) {
  auto root = signals::getRootRef(ref, projections);
  rootOp = root.getDefiningOp<llhd::SignalOp>();
  bool anyFailed = false;
  for (auto &proj : projections) {
    if (!proj.index)
      continue;
    proj.index = lowerValue(proj.index, phase);
    if (!proj.index)
      anyFailed = true;
  }
  if (initial)
    return success();
  if (!rootOp)
    return emitError(ref.getLoc())
           << "unsupported reference; must be derived from an `llhd.sig`";
  return failure(anyFailed);
}

/// Lower an LLHD signal probe to a read of the signal's storage.
LogicalResult OpLowering::lower(llhd::ProbeOp op) {
  llhd::SignalOp rootOp;
  SmallVector<signals::Projection> projections;
  if (failed(lowerRef(op.getSignal(), phase, rootOp, projections)))
    return failure();
  if (initial) {
    // Reading a signal during the initial phase requires its initial value to
    // have been stored first.
    if (phase == Phase::Initial && rootOp)
      addPending(rootOp.getOperation(), Phase::Initial);
    return success();
  }

  // Elements of elementwise signals are read directly from the signal's
  // storage, rather than taking a snapshot of the entire signal. Since drives
  // in a module are deferred until the end of the evaluation, this still
  // observes the value of the previous evaluation, unless a coroutine has
  // changed the element in the meantime.
  auto &storage = module.getSignalStorage(rootOp);
  if (signals::isElementwise(rootOp.getType().getNestedType()) &&
      !projections.empty() &&
      isa<llhd::SigArrayGetOp>(projections.front().op)) {
    module.loweredValues[{op.getResult(), phase}] = signals::emitProbe(
        module.getBuilder(phase), op.getLoc(), storage, projections);
    return success();
  }

  // Outside of the initial and final phase, read the signal's value at the
  // beginning of the evaluation.
  Value value;
  if (phase == Phase::Initial || phase == Phase::Final)
    value = StateReadOp::create(module.getBuilder(phase), op.getLoc(),
                                storage.value);
  else
    value = module.getSnapshot(storage.value);
  value = signals::project(module.getBuilder(phase), op.getLoc(), value,
                           projections);
  module.loweredValues[{op.getResult(), phase}] = value;
  return success();
}

LogicalResult OpLowering::lower(llhd::AssignOp op) {
  if (auto signalOp = op.getSignal().getDefiningOp<llhd::SignalOp>()) {
    module.getContinuousAssignValue(signalOp);
    if (module.initialAssigns.contains(op))
      return success();
  }
  return lowerDrive(op, op.getSignal(), op.getValue(), op.getEnable(), {});
}

LogicalResult OpLowering::lower(llhd::DriveOp op) {
  return lowerDrive(op, op.getSignal(), op.getValue(), op.getEnable(),
                    op.getTime());
}

/// Lower an LLHD signal drive. Drives without a delay immediately update the
/// signal's storage. Drives with a delay update the signal's shadow storage,
/// which is applied to the signal once the scheduled time is reached. In both
/// cases, a change of the signal's value requests a re-evaluation of the model
/// in the current time step.
LogicalResult OpLowering::lowerDrive(Operation *op, Value signal, Value value,
                                     Value enable, Value delay) {
  assert(phase == Phase::New);
  auto loc = op->getLoc();

  // Determine the delay of the drive. Constant delays are evaluated directly,
  // since the delta component of the time cannot be represented at runtime.
  // A drive is immediate if it has no delay or a zero delay without a delta
  // component.
  std::optional<uint64_t> constDelay;
  bool immediate = false;
  if (!delay) {
    constDelay = 0;
    immediate = true;
  } else if (auto constOp = delay.getDefiningOp<llhd::ConstantTimeOp>()) {
    constDelay = getTimeInFemtoseconds(constOp.getValue());
    if (!constDelay) {
      if (!initial)
        return op->emitOpError() << "has unsupported delay";
      return success();
    }
    immediate = *constDelay == 0 && constOp.getValue().getDelta() == 0;
  }

  // Make sure all operands are lowered. Operands that are results of
  // coroutines are read after the coroutine has been executed in this
  // evaluation, instead of through the snapshot at the beginning of the
  // evaluation. This applies drives hoisted out of processes in the same
  // evaluation as the drives the process performs itself.
  auto lowerOperand = [&](Value operand) -> Value {
    auto instanceOp = operand.getDefiningOp<CoroutineInstanceOp>();
    if (!instanceOp)
      return lowerValue(operand, phase);
    if (initial) {
      addPending(instanceOp, phase);
      return {};
    }
    return StateReadOp::create(
        module.builder, operand.getLoc(),
        module.getAllocatedState(cast<OpResult>(operand)));
  };
  llhd::SignalOp rootOp;
  SmallVector<signals::Projection> projections;
  auto refResult = lowerRef(signal, phase, rootOp, projections);
  auto loweredValue = lowerOperand(value);
  Value loweredEnable, loweredDelay;
  if (enable)
    loweredEnable = lowerOperand(enable);
  if (!constDelay)
    loweredDelay = lowerOperand(delay);
  if (initial)
    return success();
  if (failed(refResult) || !loweredValue || (enable && !loweredEnable) ||
      (!constDelay && !loweredDelay))
    return failure();

  // The driven value and enable may depend on the values of signals and
  // coroutine results at the beginning of the evaluation. Check them for
  // changes at the end of the evaluation, which requests another evaluation
  // that drives the signal again. See `lowerClockChecks`.
  for (auto [operand, lowered] :
       {std::pair{value, loweredValue}, std::pair{enable, loweredEnable}})
    if (operand && signals::isSupportedType(operand.getType()) &&
        module.canLowerInClockPhase(operand))
      module.checkedValues.push_back(lowered);

  auto type = rootOp.getType().getNestedType();
  if (!signals::isSupportedType(type) ||
      !signals::isSupportedType(loweredValue.getType()))
    return op->emitOpError() << "drives signal of unsupported type " << type;

  // Drives in a module are executed whenever any of their operands change, as
  // well as on the first evaluation. This matters if a signal has multiple
  // drivers, such as a continuous assignment and a process, where the last
  // driver to change determines the value of the signal.
  auto &builder = module.builder;
  OpBuilder::InsertionGuard guard(builder);
  SmallVector<Value> operands{loweredValue};
  if (loweredEnable)
    operands.push_back(loweredEnable);
  if (loweredDelay)
    operands.push_back(llhd::TimeToIntOp::create(builder, loc, loweredDelay));
  for (auto &proj : projections)
    if (proj.index)
      operands.push_back(proj.index);
  auto i1Type = builder.getI1Type();
  auto seenState = AllocStateOp::create(
      module.allocBuilder, loc, StateType::get(i1Type), module.storageArg);
  Value changed = comb::XorOp::create(
      builder, loc, StateReadOp::create(builder, loc, seenState),
      hw::ConstantOp::create(builder, loc, i1Type, 1));
  StateWriteOp::create(builder, loc, seenState,
                       hw::ConstantOp::create(builder, loc, i1Type, 1));
  for (auto operand : operands) {
    auto prevState = AllocStateOp::create(module.allocBuilder, loc,
                                          StateType::get(operand.getType()),
                                          module.storageArg);
    auto prev = StateReadOp::create(builder, loc, prevState);
    StateWriteOp::create(builder, loc, prevState, operand);
    auto operandChanged = signals::emitChanged(builder, loc, operand, prev);
    changed = comb::OrOp::create(builder, loc, changed, operandChanged);
  }
  auto ifChangedOp = scf::IfOp::create(builder, loc, changed, false);
  builder.setInsertionPoint(ifChangedOp.thenYield());

  // Only perform the drive if it is enabled.
  if (loweredEnable) {
    auto ifOp = scf::IfOp::create(builder, loc, loweredEnable, false);
    builder.setInsertionPoint(ifOp.thenYield());
  }

  // Delayed drives require shadow storage for the signal.
  Value delayInt;
  if (!immediate) {
    module.allocateSignalShadow(rootOp);
    if (constDelay)
      delayInt = hw::ConstantOp::create(builder, loc, builder.getI64Type(),
                                        *constDelay);
    else
      delayInt = llhd::TimeToIntOp::create(builder, loc, loweredDelay);
  }
  signals::emitDrive(builder, loc, module.arcContext,
                     module.getSignalStorage(rootOp), projections, loweredValue,
                     delayInt, module.activeChangeFlag,
                     /*notifyChange=*/module.isObserved(rootOp.getOperation()));
  return success();
}

/// Lower a clock in the phases needed by `createIfClockOp`: the phase in which
/// its edges are detected, and the initial phase, which provides the clock's
/// value before the first evaluation.
void OpLowering::lowerClock(Value clock) {
  lowerValue(clock, module.getClockPhase(clock));
  lowerValue(clock, Phase::Initial);
}

/// Create the operations necessary to detect a posedge on the given clock,
/// potentially reusing a previous posedge detection, and create an `scf.if`
/// operation for that posedge. This also tries to reuse an `scf.if` operation
/// immediately before the builder's insertion point if possible.
scf::IfOp OpLowering::createIfClockOp(Value clock) {
  auto &posedge = module.loweredPosedges[clock];
  if (!posedge) {
    auto phase = module.getClockPhase(clock);
    auto loweredClock = lowerValue(clock, phase);
    auto initialClock = lowerValue(clock, Phase::Initial);
    if (!loweredClock || !initialClock)
      return {};
    if (phase == Phase::Clock)
      module.clockPhaseClocks.push_back(loweredClock);
    posedge = module.detectPosedge(loweredClock, initialClock);
  }
  return createOrReuseIf(module.builder, posedge, false);
}

//===----------------------------------------------------------------------===//
// Value Lowering
//===----------------------------------------------------------------------===//

/// Lower a value being used by the current operation. This will mark the
/// defining operation as to be lowered first (through `addPending`) in most
/// cases. Some operations and values have special handling though. For example,
/// states and memory reads are immediately materialized as a new read op.
Value OpLowering::lowerValue(Value value, Phase phase) {
  // Check if the value has already been lowered.
  if (auto lowered = module.loweredValues.lookup({value, phase}))
    return lowered;

  // Handle module inputs. They read the same in all phases.
  if (auto arg = dyn_cast<BlockArgument>(value)) {
    if (arg.getOwner() != module.moduleOp.getBodyBlock()) {
      if (!initial)
        emitError(arg.getLoc()) << "block argument has not been lowered";
      return {};
    }
    if (initial)
      return {};
    auto state = module.allocatedInputs[arg.getArgNumber()];
    return StateReadOp::create(module.getBuilder(phase), arg.getLoc(), state);
  }

  // At this point the value is the result of an op. (Block arguments are
  // handled above.)
  auto result = cast<OpResult>(value);
  auto *op = result.getOwner();

  // References to LLHD signals are resolved by the ops using them.
  if (isa<llhd::RefType>(value.getType())) {
    if (!initial)
      emitError(result.getLoc()) << "unsupported use of signal reference";
    return {};
  }

  // Special handling for some ops.
  if (auto instOp = dyn_cast<InstanceOp>(op))
    return lowerValue(instOp, result, phase);
  if (auto instOp = dyn_cast<CoroutineInstanceOp>(op))
    return lowerValue(instOp, result, phase);
  if (auto stateOp = dyn_cast<StateOp>(op))
    return lowerValue(stateOp, result, phase);
  if (auto dpiOp = dyn_cast<sim::DPICallOp>(op); dpiOp && dpiOp.getClock())
    return lowerValue(dpiOp, result, phase);
  if (auto readOp = dyn_cast<MemoryReadPortOp>(op))
    return lowerValue(readOp, result, phase);
  if (auto initialOp = dyn_cast<seq::InitialOp>(op))
    return lowerValue(initialOp, result, phase);
  if (auto castOp = dyn_cast<seq::FromImmutableOp>(op))
    return lowerValue(castOp, result, phase);

  // Otherwise we mark the defining operation as to be lowered first. This will
  // cause the lookup in `loweredValues` above to return a value the next time
  // (i.e. when initial is false).
  if (initial) {
    addPending(op, phase);
    return {};
  }
  emitError(result.getLoc()) << "value has not been lowered";
  return {};
}

/// Handle instance outputs. They behave essentially like a top-level module
/// input, and read the same in all phases.
Value OpLowering::lowerValue(InstanceOp op, OpResult result, Phase phase) {
  if (initial)
    return {};
  auto state = module.getAllocatedState(result);
  return StateReadOp::create(module.getBuilder(phase), result.getLoc(), state);
}

/// Handle the yielded values of a coroutine instance. The values are latched
/// into a result slot by the instance lowering, and are read from the slot
/// without ordering the read with respect to the instance. This allows
/// coroutines to depend on their own results or the results of other
/// coroutines that depend on them. Whenever the yielded values change, the
/// instance requests a re-evaluation of the model in the same time step, such
/// that all readers observe the new values eventually, akin to a delta cycle.
Value OpLowering::lowerValue(CoroutineInstanceOp op, OpResult result,
                             Phase phase) {
  if (initial)
    return {};
  auto state = module.getAllocatedState(result);
  if (phase == Phase::Initial || phase == Phase::Final)
    return StateReadOp::create(module.getBuilder(phase), result.getLoc(),
                               state);
  return module.getSnapshot(state);
}

/// Handle uses of a state. This creates an `arc.state_read` op to read from the
/// state's storage. If the new value after all updates is requested, marks the
/// state as to be lowered first (which will perform the writes). If the old
/// value is requested, asserts that no new values have been written.
Value OpLowering::lowerValue(StateOp op, OpResult result, Phase phase) {
  if (initial) {
    // Ensure that the new or initial value has been written by the lowering of
    // the state op before we attempt to read it.
    if (phase == Phase::New || phase == Phase::Initial)
      addPending(op, phase);
    return {};
  }

  // If we want to read the old value, no writes must have been lowered yet.
  if (phase == Phase::Old)
    assert(!module.loweredOps.contains({op, Phase::New}) &&
           "need old value but new value already written");

  auto state = module.getAllocatedState(result);
  if (phase == Phase::Clock)
    return module.getSnapshot(state);
  return StateReadOp::create(module.getBuilder(phase), result.getLoc(), state);
}

/// Handle uses of a DPI call. This creates an `arc.state_read` op to read from
/// the state's storage. If the new value after all updates is requested, marks
/// the state as to be lowered first (which will perform the writes). If the old
/// value is requested, asserts that no new values have been written.
Value OpLowering::lowerValue(sim::DPICallOp op, OpResult result, Phase phase) {
  if (initial) {
    // Ensure that the new or initial value has been written by the lowering of
    // the state op before we attempt to read it.
    if (phase == Phase::New || phase == Phase::Initial)
      addPending(op, phase);
    return {};
  }

  // If we want to read the old value, no writes must have been lowered yet.
  if (phase == Phase::Old)
    assert(!module.loweredOps.contains({op, Phase::New}) &&
           "need old value but new value already written");

  auto state = module.getAllocatedState(result);
  return StateReadOp::create(module.getBuilder(phase), result.getLoc(), state);
}

/// Handle uses of a memory read operation. This creates an `arc.memory_read` op
/// to read from the memory's storage. Similar to the `StateOp` handling
/// otherwise.
Value OpLowering::lowerValue(MemoryReadPortOp op, OpResult result,
                             Phase phase) {
  auto memOp = op.getMemory().getDefiningOp<MemoryOp>();
  if (!memOp) {
    if (!initial)
      op->emitOpError() << "memory must be defined locally";
    return {};
  }

  auto address = lowerValue(op.getAddress(), phase);
  if (initial) {
    // Ensure that all new values are written before we attempt to read them.
    if (phase == Phase::New)
      addPending(memOp.getOperation(), Phase::New);
    return {};
  }
  if (!address)
    return {};

  if (phase == Phase::Old) {
    // If we want to read the old value, no writes must have been lowered yet.
    assert(!module.loweredOps.contains({memOp, Phase::New}) &&
           "need old memory value but new value already written");
  } else {
    // In the initial phase, the memory holds its initial contents.
    assert(phase == Phase::New || phase == Phase::Initial);
  }

  auto state = module.getAllocatedState(memOp->getResult(0));
  return MemoryReadOp::create(module.getBuilder(phase), result.getLoc(), state,
                              address);
}

/// Handle uses of `seq.initial` values computed during the initial phase. This
/// ensures that the interesting value is stored into storage during the initial
/// phase, and then reads it back using an `arc.state_read` op.
Value OpLowering::lowerValue(seq::InitialOp op, OpResult result, Phase phase) {
  // Ensure the op has been lowered first.
  if (initial) {
    addPending(op, Phase::Initial);
    return {};
  }
  auto value = module.loweredValues.lookup({result, Phase::Initial});
  if (!value) {
    emitError(result.getLoc()) << "value has not been lowered";
    return {};
  }

  // If we are using the value of `seq.initial` in the initial phase directly,
  // there is no need to write it so any temporary storage.
  if (phase == Phase::Initial)
    return value;

  // If necessary, allocate storage for the computed value and store it in the
  // initial phase.
  auto &state = module.allocatedInitials[result];
  if (!state) {
    state = AllocStateOp::create(module.allocBuilder, value.getLoc(),
                                 StateType::get(value.getType()),
                                 module.storageArg);
    OpBuilder::InsertionGuard guard(module.initialBuilder);
    module.initialBuilder.setInsertionPointAfterValue(value);
    StateWriteOp::create(module.initialBuilder, value.getLoc(), state, value);
  }

  // Read back the value computed during the initial phase.
  return StateReadOp::create(module.getBuilder(phase), state.getLoc(), state);
}

/// The `seq.from_immutable` cast is just a passthrough.
Value OpLowering::lowerValue(seq::FromImmutableOp op, OpResult result,
                             Phase phase) {
  return lowerValue(op.getInput(), phase);
}

// NOLINTEND(misc-no-recursion)

/// Mark a value as to be lowered before the current op.
void OpLowering::addPending(Value value, Phase phase) {
  auto *defOp = value.getDefiningOp();
  assert(defOp && "block args should never be marked as a dependency");
  addPending(defOp, phase);
}

/// Mark an operation as to be lowered before the current op. This adds that
/// operation to the `pending` list if the operation has not yet been lowered.
void OpLowering::addPending(Operation *op, Phase phase) {
  auto pair = std::make_pair(op, phase);
  if (!module.loweredOps.contains(pair))
    if (!llvm::is_contained(pending, pair))
      pending.push_back(pair);
}

//===----------------------------------------------------------------------===//
// Pass Infrastructure
//===----------------------------------------------------------------------===//

namespace {
struct LowerStatePass : public arc::impl::LowerStatePassBase<LowerStatePass> {
  using LowerStatePassBase::LowerStatePassBase;
  void runOnOperation() override;
};
} // namespace

void LowerStatePass::runOnOperation() {
  auto op = getOperation();
  auto &symbolTable = getAnalysis<SymbolTable>();
  DenseSet<Operation *> loweredCoroutines;
  for (auto moduleOp : llvm::make_early_inc_range(op.getOps<HWModuleOp>())) {
    if (failed(ModuleLowering(moduleOp, symbolTable, loweredCoroutines).run()))
      return signalPassFailure();
    moduleOp.erase();
  }

  for (auto extModuleOp :
       llvm::make_early_inc_range(op.getOps<HWModuleExternOp>())) {
    // Make sure that we're not leaving behind a dangling reference to this
    // module
    auto uses = symbolTable.getSymbolUses(extModuleOp, op);
    if (!uses->empty()) {
      extModuleOp->emitError("Failed to remove external module because it is "
                             "still referenced/instantiated");
      return signalPassFailure();
    }
    extModuleOp.erase();
  }
}
