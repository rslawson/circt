//===- ConvertToArcs.cpp --------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "circt/Conversion/ConvertToArcs.h"
#include "circt/Dialect/Arc/ArcOps.h"
#include "circt/Dialect/Comb/CombOps.h"
#include "circt/Dialect/HW/HWOps.h"
#include "circt/Dialect/LLHD/LLHDOps.h"
#include "circt/Dialect/Seq/SeqOps.h"
#include "circt/Dialect/Sim/SimOps.h"
#include "circt/Support/ConversionPatternSet.h"
#include "circt/Support/Namespace.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/RegionUtils.h"
#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "convert-to-arcs"

using namespace circt;
using namespace arc;
using namespace hw;
using llvm::SmallSetVector;
using mlir::ConversionConfig;

static bool isArcBreakingOp(Operation *op) {
  if (isa<TapOp>(op))
    return false;
  // Ops producing references to signals, such as projections of a signal,
  // have to remain in the module where LowerState can resolve them.
  if (llvm::any_of(op->getResultTypes(),
                   [](Type type) { return isa<llhd::RefType>(type); }))
    return true;
  return op->hasTrait<OpTrait::ConstantLike>() ||
         llvm::any_of(op->getResultTypes(), llvm::IsaPred<ContextType>) ||
         isa<hw::InstanceOp, seq::CompRegOp, MemoryOp, MemoryReadPortOp,
             ClockedOpInterface, seq::InitialOp, seq::ClockGateOp,
             sim::DPICallOp, llhd::ProbeOp>(op) ||
         op->getNumResults() > 1 || op->getNumRegions() > 0 ||
         !mlir::isMemoryEffectFree(op);
}

static LogicalResult convertInitialValue(seq::CompRegOp reg,
                                         SmallVectorImpl<Value> &values) {
  if (!reg.getInitialValue())
    return values.push_back({}), success();

  // Use from_immutable cast to convert the seq.immutable type to the reg's
  // type.
  OpBuilder builder(reg);
  auto init = seq::FromImmutableOp::create(builder, reg.getLoc(), reg.getType(),
                                           reg.getInitialValue());

  values.push_back(init);
  return success();
}

/// Narrow an extract of a bitwise or arithmetic operation, a mux, a concat, or
/// another extract, such that it only depends on the extracted bits of the
/// operation's operands. For example, `extract(or(a, b))` becomes
/// `or(extract(a), extract(b))`. Returns the narrowed value, or a null value if
/// the extract cannot be narrowed.
static Value narrowExtract(comb::ExtractOp op) {
  auto *inputOp = op.getInput().getDefiningOp();
  if (!inputOp)
    return {};
  auto loc = op.getLoc();
  auto type = op.getType();
  unsigned lowBit = op.getLowBit();
  unsigned width = type.getIntOrFloatBitWidth();
  OpBuilder builder(op);
  auto extract = [&](Value value) -> Value {
    return builder.createOrFold<comb::ExtractOp>(loc, type, value, lowBit);
  };

  // extract(extract(x)) -> extract(x)
  if (auto innerExtract = dyn_cast<comb::ExtractOp>(inputOp))
    return comb::ExtractOp::create(builder, loc, type, innerExtract.getInput(),
                                   innerExtract.getLowBit() + lowBit);

  // extract(concat(a, b, c)) -> concat(extract(a), b, extract(c))
  if (auto concat = dyn_cast<comb::ConcatOp>(inputOp)) {
    SmallVector<Value> parts;
    unsigned offset = 0;
    for (auto operand : llvm::reverse(concat.getInputs())) {
      unsigned operandWidth = operand.getType().getIntOrFloatBitWidth();
      unsigned begin = std::max(offset, lowBit);
      unsigned end = std::min(offset + operandWidth, lowBit + width);
      if (begin < end)
        parts.push_back(builder.createOrFold<comb::ExtractOp>(
            loc, builder.getIntegerType(end - begin), operand, begin - offset));
      offset += operandWidth;
    }
    std::reverse(parts.begin(), parts.end());
    return builder.createOrFold<comb::ConcatOp>(loc, parts);
  }

  // extract(mux(c, a, b)) -> mux(c, extract(a), extract(b))
  if (auto mux = dyn_cast<comb::MuxOp>(inputOp))
    return comb::MuxOp::create(builder, loc, mux.getCond(),
                               extract(mux.getTrueValue()),
                               extract(mux.getFalseValue()), mux.getTwoState());

  // Each bit of a bitwise operation, and the low bits of an addition,
  // subtraction, or multiplication only depend on the same or lower bits of
  // the operands.
  if (isa<comb::AndOp, comb::OrOp, comb::XorOp>(inputOp) ||
      (lowBit == 0 && isa<comb::AddOp, comb::SubOp, comb::MulOp>(inputOp))) {
    SmallVector<Value> operands;
    for (auto operand : inputOp->getOperands())
      operands.push_back(lowBit == 0 ? builder.createOrFold<comb::ExtractOp>(
                                           loc, type, operand, 0)
                                     : extract(operand));
    OperationState state(loc, inputOp->getName(), operands, {type},
                         inputOp->getAttrs());
    return builder.create(state)->getResult(0);
  }

  return {};
}

/// Extract a field of a struct, looking through struct creations and
/// injections.
static Value extractField(OpBuilder &builder, Location loc, Value value,
                          StringAttr fieldName, unsigned fieldIndex) {
  while (true) {
    if (auto create = value.getDefiningOp<hw::StructCreateOp>())
      return create.getInput()[fieldIndex];
    auto inject = value.getDefiningOp<hw::StructInjectOp>();
    if (!inject)
      break;
    if (inject.getFieldIndex() == fieldIndex)
      return inject.getNewValue();
    value = inject.getInput();
  }
  return builder.createOrFold<hw::StructExtractOp>(loc, value, fieldName);
}

/// Narrow an extract of a struct field or a constant array element, such that
/// it only depends on that field or element of the operation's operands. For
/// example, `struct_extract(mux(c, a, b))` becomes
/// `mux(c, struct_extract(a), struct_extract(b))`. Returns the narrowed value,
/// or a null value if the extract cannot be narrowed.
static Value narrowAggregateExtract(Operation *op) {
  OpBuilder builder(op);
  auto loc = op->getLoc();

  std::function<Value(Value)> extract;
  if (auto extractOp = dyn_cast<hw::StructExtractOp>(op)) {
    auto fieldName = extractOp.getFieldNameAttr();
    auto fieldIndex = extractOp.getFieldIndex();
    extract = [&, fieldName, fieldIndex](Value value) {
      return extractField(builder, loc, value, fieldName, fieldIndex);
    };
  } else if (auto getOp = dyn_cast<hw::ArrayGetOp>(op)) {
    if (!getOp.getIndex().getDefiningOp<hw::ConstantOp>())
      return {};
    auto index = getOp.getIndex();
    extract = [&, index](Value value) {
      return builder.createOrFold<hw::ArrayGetOp>(loc, value, index);
    };
  } else {
    return {};
  }

  auto input = op->getOperand(0);
  if (auto mux = input.getDefiningOp<comb::MuxOp>())
    return builder.createOrFold<comb::MuxOp>(
        loc, mux.getCond(), extract(mux.getTrueValue()),
        extract(mux.getFalseValue()), mux.getTwoState());
  if (input.getDefiningOp<hw::StructCreateOp>() ||
      input.getDefiningOp<hw::StructInjectOp>() ||
      input.getDefiningOp<hw::ArrayCreateOp>())
    return extract(input);
  return {};
}

//===----------------------------------------------------------------------===//
// Conversion
//===----------------------------------------------------------------------===//

namespace {
struct Converter {
  LogicalResult run(ModuleOp module);
  LogicalResult runOnModule(HWModuleOp module);
  LogicalResult analyzeFanIn();
  bool narrowLoop();
  void breakLoop();
  void extractArcs(HWModuleOp module);
  LogicalResult absorbRegs(HWModuleOp module);

  /// The global namespace used to create unique definition names.
  Namespace globalNamespace;

  /// All arc-breaking operations in the current module.
  SmallVector<Operation *> arcBreakers;
  SmallDenseMap<Operation *, unsigned> arcBreakerIndices;

  /// A post-order traversal of the operations in the current module.
  SmallVector<Operation *> postOrder;

  /// The group of each operation in `postOrder`. Operations are in the same
  /// group if they contribute to the same set of arc-breaking ops.
  DenseMap<Operation *, uint64_t> faninGroupIds;

  /// The operations of each group, in post-order.
  MapVector<uint64_t, SmallVector<Operation *>> faninGroups;

  /// The operations on a combinational loop found by `analyzeFanIn`, ordered
  /// from users to the operations defining their operands.
  SmallVector<Operation *> loop;

  /// The arc uses generated by `extractArcs`.
  SmallVector<mlir::CallOpInterface> arcUses;

  /// Whether registers should be made observable by assigning their arcs a
  /// "name" attribute.
  bool tapRegisters;

  /// Whether combinational loops that cannot be narrowed are broken through a
  /// signal, rather than reported as an error.
  bool breakLoops;
};
} // namespace

LogicalResult Converter::run(ModuleOp module) {
  for (auto &op : module.getOps())
    if (auto sym = dyn_cast<mlir::SymbolOpInterface>(&op))
      globalNamespace.newName(sym.getName());
  for (auto module : module.getOps<HWModuleOp>())
    if (failed(runOnModule(module)))
      return failure();
  return success();
}

/// Probe the individual elements of arrays held in signals, if the probed
/// array is only used to extract elements. Otherwise the entire array would be
/// passed to the arcs extracting the elements, which for large memories means
/// copying the entire memory in every evaluation.
static void probeArrayElements(HWModuleOp module) {
  SmallVector<llhd::ProbeOp> probeOps;
  for (auto probeOp : module.getBodyBlock()->getOps<llhd::ProbeOp>()) {
    // Arrays of arrays, and arrays projected from other signals, are not
    // stored elementwise.
    auto arrayType = dyn_cast<hw::ArrayType>(probeOp.getType());
    if (!arrayType || isa<hw::ArrayType>(arrayType.getElementType()))
      continue;
    auto *signalOp = probeOp.getSignal().getDefiningOp();
    if (signalOp && !isa<llhd::SignalOp>(signalOp))
      continue;
    if (probeOp->use_empty() ||
        !llvm::all_of(probeOp->getUses(), [](OpOperand &use) {
          return isa<hw::ArrayGetOp>(use.getOwner()) &&
                 use.getOperandNumber() == 0;
        }))
      continue;
    probeOps.push_back(probeOp);
  }
  for (auto probeOp : probeOps) {
    for (auto *user : llvm::make_early_inc_range(probeOp->getUsers())) {
      auto getOp = cast<hw::ArrayGetOp>(user);
      OpBuilder builder(getOp);
      auto elementRef = llhd::SigArrayGetOp::create(
          builder, getOp.getLoc(), probeOp.getSignal(), getOp.getIndex());
      auto value = llhd::ProbeOp::create(builder, getOp.getLoc(), elementRef);
      getOp.replaceAllUsesWith(value.getResult());
      getOp.erase();
    }
    probeOp.erase();
  }
}

LogicalResult Converter::runOnModule(HWModuleOp module) {
  probeArrayElements(module);

  // Find all arc-breaking operations in this module and assign them an index.
  arcBreakers.clear();
  arcBreakerIndices.clear();
  for (Operation &op : *module.getBodyBlock()) {
    if (isa<seq::InitialOp>(&op))
      continue;
    if (!isArcBreakingOp(&op) && !isa<hw::OutputOp>(&op))
      continue;
    arcBreakerIndices[&op] = arcBreakers.size();
    arcBreakers.push_back(&op);
  }
  // Skip modules with only `OutputOp`.
  if (module.getBodyBlock()->without_terminator().empty() &&
      isa<hw::OutputOp>(module.getBodyBlock()->getTerminator()))
    return success();
  LLVM_DEBUG(llvm::dbgs() << "Analyzing " << module.getModuleNameAttr() << " ("
                          << arcBreakers.size() << " breakers)\n");

  // For each operation, figure out the set of breaker ops it contributes to,
  // and group operations together that contribute to the same set of breaker
  // ops.
  //
  // A loop may only exist at the level of entire values, while no bit of a
  // value depends on itself; for example, if the bits of a concatenation are
  // extracted and fed back into different bits of it. Such loops commonly
  // appear when flattening modules. Narrow the extracts on such loops to the
  // bits they actually use, until no loop is left or the remaining loop cannot
  // be narrowed further. Limit the number of attempts, in case narrowing does
  // not converge.
  for (unsigned attempt = 0; failed(analyzeFanIn()); ++attempt) {
    if (attempt == 1000 || !narrowLoop()) {
      if (breakLoops) {
        breakLoop();
        continue;
      }
      auto diag = loop.front()->emitError("combinational loop detected");
      for (auto *op : llvm::drop_begin(loop))
        diag.attachNote(op->getLoc()) << "through " << op->getName() << " here";
      return failure();
    }
  }

  // Extract the fanin mask groups into separate combinational arcs and
  // combine them with the registers in the design.
  extractArcs(module);
  if (failed(absorbRegs(module)))
    return failure();

  return success();
}

LogicalResult Converter::analyzeFanIn() {
  SmallVector<std::tuple<Operation *, SmallVector<Value, 2>>> worklist;
  SetVector<Value> seenOperands;
  auto addToWorklist = [&](Operation *op) {
    seenOperands.clear();
    for (auto operand : op->getOperands())
      seenOperands.insert(operand);
    mlir::getUsedValuesDefinedAbove(op->getRegions(), seenOperands);
    if (auto probe = dyn_cast<llhd::ProbeOp>(op))
      for (auto *user : probe.getSignal().getUsers())
        if (!isa<llhd::ProbeOp>(user))
          seenOperands.insert(user->operand_begin(), user->operand_end());
    worklist.emplace_back(op, seenOperands.getArrayRef());
  };

  // Seed the worklist with the arc breaking operations.
  for (auto *op : arcBreakers)
    addToWorklist(op);

  // Establish a post-order among the operations.
  DenseSet<Operation *> seen;
  DenseSet<Operation *> finished;
  postOrder.clear();
  while (!worklist.empty()) {
    auto &[op, operands] = worklist.back();
    if (operands.empty()) {
      if (!isArcBreakingOp(op) && !isa<hw::OutputOp>(op))
        postOrder.push_back(op);
      finished.insert(op);
      seen.erase(op);
      worklist.pop_back();
      continue;
    }
    auto operand = operands.pop_back_val(); // advance to next operand
    auto *definingOp = operand.getDefiningOp();
    if (!definingOp || isArcBreakingOp(definingOp) ||
        finished.contains(definingOp))
      continue;
    if (!seen.insert(definingOp).second) {
      // The operations on the loop are the ones on the worklist from the
      // defining op onwards, since an op is only on the worklist while its
      // operands are being visited.
      loop.clear();
      auto *it = llvm::find_if(worklist, [&](auto &entry) {
        return std::get<0>(entry) == definingOp;
      });
      for (; it != worklist.end(); ++it)
        loop.push_back(std::get<0>(*it));
      return failure();
    }
    addToWorklist(definingOp);
  }
  LLVM_DEBUG(llvm::dbgs() << "- Sorted " << postOrder.size() << " ops\n");

  // Determine the operations in `postOrder` whose results an operation uses,
  // directly or within its regions.
  DenseMap<Operation *, unsigned> opIndices;
  for (auto [index, op] : llvm::enumerate(postOrder))
    opIndices.insert({op, index});
  auto collectInputOps = [&](Operation *op, SmallVectorImpl<unsigned> &ops) {
    seenOperands.clear();
    for (auto operand : op->getOperands())
      seenOperands.insert(operand);
    mlir::getUsedValuesDefinedAbove(op->getRegions(), seenOperands);
    for (auto operand : seenOperands)
      if (auto it = opIndices.find(operand.getDefiningOp());
          it != opIndices.end())
        ops.push_back(it->second);
  };
  SmallVector<SmallVector<unsigned, 2>> inputOps(postOrder.size());
  for (auto [index, op] : llvm::enumerate(postOrder))
    collectInputOps(op, inputOps[index]);

  // Partition the operations by the set of arc breakers they contribute to.
  // All operations start out in the same group. For each breaker, the
  // operations in its fan-in move to a new group for each group they are in,
  // which splits the groups into the operations that contribute to the
  // breaker and the ones that do not. Storing the sets themselves, for example
  // as bit masks, would take memory proportional to the number of operations
  // times the number of breakers, which is prohibitive for large modules.
  SmallVector<uint64_t> groupIds(postOrder.size(), 0);
  SmallVector<unsigned> visitedEpochs(postOrder.size(), 0);
  DenseMap<uint64_t, uint64_t> splitGroupIds;
  SmallVector<unsigned> fanIn;
  uint64_t nextGroupId = 1;
  unsigned epoch = 0;
  for (auto *breaker : arcBreakers) {
    ++epoch;
    splitGroupIds.clear();
    collectInputOps(breaker, fanIn);
    while (!fanIn.empty()) {
      auto index = fanIn.pop_back_val();
      if (visitedEpochs[index] == epoch)
        continue;
      visitedEpochs[index] = epoch;
      auto [it, inserted] =
          splitGroupIds.insert({groupIds[index], nextGroupId});
      if (inserted)
        ++nextGroupId;
      groupIds[index] = it->second;
      fanIn.append(inputOps[index]);
    }
  }

  // Collect the operations of each group in post-order. Order the groups by
  // their first operation in reverse post-order.
  faninGroupIds.clear();
  faninGroups.clear();
  for (auto groupId : llvm::reverse(groupIds))
    faninGroups[groupId];
  for (auto [op, groupId] : llvm::zip(postOrder, groupIds)) {
    faninGroups[groupId].push_back(op);
    faninGroupIds.insert({op, groupId});
  }
  LLVM_DEBUG(llvm::dbgs() << "- Found " << faninGroups.size()
                          << " fanin groups\n");

  return success();
}

/// Narrow the extract ops on the loop found by `analyzeFanIn` to the bits,
/// fields, or elements of their input they actually use. Returns false if none
/// of them can be narrowed.
bool Converter::narrowLoop() {
  SmallVector<Operation *> extractOps;
  for (auto *op : loop)
    if (isa<comb::ExtractOp, hw::StructExtractOp, hw::ArrayGetOp>(op))
      extractOps.push_back(op);

  bool changed = false;
  SmallSetVector<Operation *, 8> inputOps;
  for (auto *extractOp : extractOps) {
    Value narrowed;
    if (auto combExtractOp = dyn_cast<comb::ExtractOp>(extractOp))
      narrowed = narrowExtract(combExtractOp);
    else
      narrowed = narrowAggregateExtract(extractOp);
    if (!narrowed)
      continue;
    LLVM_DEBUG(llvm::dbgs() << "- Narrowing " << *extractOp << " on loop\n");
    if (auto *inputOp = extractOp->getOperand(0).getDefiningOp())
      inputOps.insert(inputOp);
    inputOps.remove(extractOp);
    extractOp->getResult(0).replaceAllUsesWith(narrowed);
    extractOp->erase();
    changed = true;
  }

  // Remove the inputs of the narrowed extracts that are no longer used.
  for (auto *inputOp : inputOps)
    if (isOpTriviallyDead(inputOp))
      inputOp->erase();
  return changed;
}

/// Break the loop found by `analyzeFanIn` through a signal. The result of one
/// operation on the loop is driven onto the signal with a delta delay, and its
/// users read the signal instead. A change of the result thus re-evaluates the
/// model in a delta cycle, in which the users observe the new value, which
/// iterates the loop until it settles, as in an event-driven simulator.
void Converter::breakLoop() {
  // Break the loop at the narrowest integer value on it.
  Operation *breakOp = nullptr;
  unsigned breakWidth = 0;
  for (auto *op : loop) {
    if (op->getNumResults() != 1)
      continue;
    auto type = dyn_cast<IntegerType>(op->getResult(0).getType());
    if (!type)
      continue;
    if (!breakOp || type.getWidth() < breakWidth) {
      breakOp = op;
      breakWidth = type.getWidth();
    }
  }
  if (!breakOp)
    breakOp = loop.front();
  auto value = breakOp->getResult(0);
  auto loc = breakOp->getLoc();
  LLVM_DEBUG(llvm::dbgs() << "- Breaking loop at " << *breakOp << "\n");
  mlir::emitWarning(loc) << "combinational loop broken through a signal "
                            "updated in delta cycles";

  OpBuilder builder(breakOp);
  builder.setInsertionPointAfter(breakOp);
  auto type = value.getType();
  Value init = hw::ConstantOp::create(builder, loc,
                                      APInt::getZero(hw::getBitWidth(type)));
  if (init.getType() != type)
    init = hw::BitcastOp::create(builder, loc, type, init);
  auto signal = llhd::SignalOp::create(builder, loc, llhd::RefType::get(type),
                                       StringAttr{}, init);
  auto probe = llhd::ProbeOp::create(builder, loc, signal);
  value.replaceAllUsesWith(probe.getResult());
  auto delay = llhd::ConstantTimeOp::create(builder, loc, 0, "ns", 1);
  llhd::DriveOp::create(builder, loc, signal, value, delay, Value{});
}

void Converter::extractArcs(HWModuleOp module) {
  DenseMap<Value, Value> valueMapping;
  SmallVector<Value> inputs;
  SmallVector<Value> outputs;
  SmallVector<Type> inputTypes;
  SmallVector<Type> outputTypes;
  SmallVector<std::pair<OpOperand *, unsigned>> externalUses;

  arcUses.clear();
  for (auto &[groupId, groupOps] : faninGroups) {
    auto inGroup = [&, groupId = groupId](Operation *op) {
      auto it = faninGroupIds.find(op);
      return it != faninGroupIds.end() && it->second == groupId;
    };
    OpBuilder builder(module);

    auto block = std::make_unique<Block>();
    builder.setInsertionPointToStart(block.get());
    valueMapping.clear();
    inputs.clear();
    outputs.clear();
    inputTypes.clear();
    outputTypes.clear();
    externalUses.clear();

    Operation *lastOp = nullptr;
    for (auto *op : groupOps) {
      lastOp = op;
      op->remove();
      builder.insert(op);
      for (auto &operand : op->getOpOperands()) {
        if (inGroup(operand.get().getDefiningOp()))
          continue;
        auto &mapped = valueMapping[operand.get()];
        if (!mapped) {
          mapped = block->addArgument(operand.get().getType(),
                                      operand.get().getLoc());
          inputs.push_back(operand.get());
          inputTypes.push_back(mapped.getType());
        }
        operand.set(mapped);
      }
      for (auto result : op->getResults()) {
        bool anyExternal = false;
        for (auto &use : result.getUses()) {
          if (!inGroup(use.getOwner())) {
            anyExternal = true;
            externalUses.push_back({&use, outputs.size()});
          }
        }
        if (anyExternal) {
          outputs.push_back(result);
          outputTypes.push_back(result.getType());
        }
      }
    }
    assert(lastOp);
    arc::OutputOp::create(builder, lastOp->getLoc(), outputs);

    // Create the arc definition.
    builder.setInsertionPoint(module);
    auto defOp =
        DefineOp::create(builder, lastOp->getLoc(),
                         builder.getStringAttr(globalNamespace.newName(
                             module.getModuleName() + "_arc")),
                         builder.getFunctionType(inputTypes, outputTypes));
    defOp.getBody().push_back(block.release());

    // Create the call to the arc definition to replace the operations that
    // we have just extracted.
    builder.setInsertionPoint(module.getBodyBlock()->getTerminator());
    auto arcOp = CallOp::create(builder, lastOp->getLoc(), defOp, inputs);
    arcUses.push_back(arcOp);
    for (auto [use, resultIdx] : externalUses)
      use->set(arcOp.getResult(resultIdx));
  }
}

LogicalResult Converter::absorbRegs(HWModuleOp module) {
  // Handle the trivial cases where all of an arc's results are used by
  // exactly one register each.
  unsigned outIdx = 0;
  unsigned numTrivialRegs = 0;
  for (auto callOp : arcUses) {
    auto stateOp = dyn_cast<StateOp>(callOp.getOperation());
    Value clock = stateOp ? stateOp.getClock() : Value{};
    Value reset;
    SmallVector<Value> initialValues;
    SmallVector<seq::CompRegOp> absorbedRegs;
    SmallVector<Attribute> absorbedNames(
        callOp->getNumResults(), StringAttr::get(module.getContext(), ""));
    if (auto names = callOp->getAttrOfType<ArrayAttr>("names"))
      absorbedNames.assign(names.getValue().begin(), names.getValue().end());

    // Go through all every arc result and collect the single register that uses
    // it. If a result has multiple uses or is used by something other than a
    // register, skip the arc for now and handle it later.
    bool isTrivial = true;
    for (auto result : callOp->getResults()) {
      if (!result.hasOneUse()) {
        isTrivial = false;
        break;
      }
      auto regOp = dyn_cast<seq::CompRegOp>(result.use_begin()->getOwner());
      if (!regOp || regOp.getInput() != result ||
          (clock && clock != regOp.getClk())) {
        isTrivial = false;
        break;
      }

      clock = regOp.getClk();
      reset = regOp.getReset();

      // Check that if the register has a reset, it is to a constant zero
      if (reset) {
        Value resetValue = regOp.getResetValue();
        Operation *op = resetValue.getDefiningOp();
        if (!op)
          return regOp->emitOpError(
              "is reset by an input; not supported by ConvertToArcs");
        if (auto constant = dyn_cast<hw::ConstantOp>(op)) {
          if (constant.getValue() != 0)
            return regOp->emitOpError("is reset to a constant non-zero value; "
                                      "not supported by ConvertToArcs");
        } else {
          return regOp->emitOpError("is reset to a value that is not clearly "
                                    "constant; not supported by ConvertToArcs");
        }
      }

      if (failed(convertInitialValue(regOp, initialValues)))
        return failure();

      absorbedRegs.push_back(regOp);
      // If we absorb a register into the arc, the arc effectively produces that
      // register's value. So if the register had a name, ensure that we assign
      // that name to the arc's output.
      if (auto name = regOp.getNameAttr())
        absorbedNames[result.getResultNumber()] = name;
    }

    // If this wasn't a trivial case keep the arc around for a second iteration.
    if (!isTrivial) {
      arcUses[outIdx++] = callOp;
      continue;
    }
    ++numTrivialRegs;

    // Set the arc's clock to the clock of the registers we've absorbed, bump
    // the latency up by one to account for the registers, add the reset if
    // present and update the output names. Then replace the registers.

    auto arc = dyn_cast<StateOp>(callOp.getOperation());
    if (arc) {
      arc.getClockMutable().assign(clock);
      arc.setLatency(arc.getLatency() + 1);
    } else {
      mlir::IRRewriter rewriter(module->getContext());
      rewriter.setInsertionPoint(callOp);
      arc = rewriter.replaceOpWithNewOp<StateOp>(
          callOp.getOperation(),
          llvm::cast<SymbolRefAttr>(callOp.getCallableForCallee()),
          callOp->getResultTypes(), clock, Value{}, 1, callOp.getArgOperands());
    }

    if (reset) {
      if (arc.getReset())
        return arc.emitError(
            "StateOp tried to infer reset from CompReg, but already "
            "had a reset.");
      arc.getResetMutable().assign(reset);
    }

    bool onlyDefaultInitializers =
        llvm::all_of(initialValues, [](auto val) -> bool { return !val; });

    if (!onlyDefaultInitializers) {
      if (!arc.getInitials().empty()) {
        return arc.emitError(
            "StateOp tried to infer initial values from CompReg, but already "
            "had an initial value.");
      }
      // Create 0 constants for default initialization
      for (unsigned i = 0; i < initialValues.size(); ++i) {
        if (!initialValues[i]) {
          OpBuilder zeroBuilder(arc);
          initialValues[i] = zeroBuilder.createOrFold<hw::ConstantOp>(
              arc.getLoc(),
              zeroBuilder.getIntegerAttr(arc.getResult(i).getType(), 0));
        }
      }
      arc.getInitialsMutable().assign(initialValues);
    }

    if (tapRegisters && llvm::any_of(absorbedNames, [](auto name) {
          return !cast<StringAttr>(name).getValue().empty();
        }))
      arc->setAttr("names", ArrayAttr::get(module.getContext(), absorbedNames));
    for (auto [arcResult, reg] : llvm::zip(arc.getResults(), absorbedRegs)) {
      auto it = arcBreakerIndices.find(reg);
      arcBreakers[it->second] = {};
      arcBreakerIndices.erase(it);
      reg.replaceAllUsesWith(arcResult);
      reg.erase();
    }
  }
  if (numTrivialRegs > 0)
    LLVM_DEBUG(llvm::dbgs() << "- Trivially converted " << numTrivialRegs
                            << " regs to arcs\n");
  arcUses.truncate(outIdx);

  // Group the remaining registers by their clock, their reset and the operation
  // they use as input. This will allow us to generally collapse registers
  // derived from the same arc into one shuffling arc.
  MapVector<std::tuple<Value, Value, Operation *>, SmallVector<seq::CompRegOp>>
      regsByInput;
  for (auto *op : arcBreakers)
    if (auto regOp = dyn_cast_or_null<seq::CompRegOp>(op)) {
      regsByInput[{regOp.getClk(), regOp.getReset(),
                   regOp.getInput().getDefiningOp()}]
          .push_back(regOp);
    }

  unsigned numMappedRegs = 0;
  // The reset values in the `regsByInput` keys may be results of registers
  // that are themselves converted in this loop. Defer replacing and erasing the
  // registers until all shuffling arcs exist, so that no key refers to an
  // erased value when it is assigned as a reset operand.
  SmallVector<std::pair<seq::CompRegOp, Value>> regReplacements;
  for (auto [clockAndResetAndOp, regOps] : regsByInput) {
    numMappedRegs += regOps.size();
    OpBuilder builder(module);
    auto block = std::make_unique<Block>();
    builder.setInsertionPointToStart(block.get());

    SmallVector<Value> inputs;
    SmallVector<Value> outputs;
    SmallVector<Attribute> names;
    SmallVector<Type> types;
    SmallVector<Value> initialValues;
    SmallDenseMap<Value, unsigned> mapping;
    SmallVector<unsigned> regToOutputMapping;
    for (auto regOp : regOps) {
      auto it = mapping.find(regOp.getInput());
      if (it == mapping.end()) {
        it = mapping.insert({regOp.getInput(), inputs.size()}).first;
        inputs.push_back(regOp.getInput());
        types.push_back(regOp.getType());
        outputs.push_back(block->addArgument(regOp.getType(), regOp.getLoc()));
        if (auto name = regOp.getNameAttr())
          names.push_back(name);
        else
          names.push_back(builder.getStringAttr(""));
        if (failed(convertInitialValue(regOp, initialValues)))
          return failure();
      }
      regToOutputMapping.push_back(it->second);
    }

    auto loc = regOps.back().getLoc();
    arc::OutputOp::create(builder, loc, outputs);

    builder.setInsertionPoint(module);
    auto defOp = DefineOp::create(builder, loc,
                                  builder.getStringAttr(globalNamespace.newName(
                                      module.getModuleName() + "_arc")),
                                  builder.getFunctionType(types, types));
    defOp.getBody().push_back(block.release());

    builder.setInsertionPoint(module.getBodyBlock()->getTerminator());

    bool onlyDefaultInitializers =
        llvm::all_of(initialValues, [](auto val) -> bool { return !val; });

    if (onlyDefaultInitializers)
      initialValues.clear();
    else
      for (unsigned i = 0; i < initialValues.size(); ++i) {
        if (!initialValues[i])
          initialValues[i] = builder.createOrFold<hw::ConstantOp>(
              loc, builder.getIntegerAttr(types[i], 0));
      }

    auto arcOp =
        StateOp::create(builder, loc, defOp, std::get<0>(clockAndResetAndOp),
                        /*enable=*/Value{}, 1, inputs, initialValues);
    auto reset = std::get<1>(clockAndResetAndOp);
    if (reset)
      arcOp.getResetMutable().assign(reset);
    if (tapRegisters && llvm::any_of(names, [](auto name) {
          return !cast<StringAttr>(name).getValue().empty();
        }))
      arcOp->setAttr("names", builder.getArrayAttr(names));
    for (auto [reg, resultIdx] : llvm::zip(regOps, regToOutputMapping))
      regReplacements.push_back({reg, arcOp.getResult(resultIdx)});
  }
  for (auto [reg, arcResult] : regReplacements)
    reg.replaceAllUsesWith(arcResult);
  for (auto [reg, arcResult] : regReplacements)
    reg.erase();

  if (numMappedRegs > 0)
    LLVM_DEBUG(llvm::dbgs() << "- Mapped " << numMappedRegs << " regs to "
                            << regsByInput.size() << " shuffling arcs\n");

  return success();
}

//===----------------------------------------------------------------------===//
// LLHD Conversion
//===----------------------------------------------------------------------===//

/// `llhd.combinational` -> `arc.execute`
static LogicalResult convert(llhd::CombinationalOp op,
                             llhd::CombinationalOp::Adaptor adaptor,
                             ConversionPatternRewriter &rewriter,
                             const TypeConverter &converter) {
  // Convert the result types.
  SmallVector<Type> resultTypes;
  if (failed(converter.convertTypes(op.getResultTypes(), resultTypes)))
    return failure();

  // Collect the SSA values defined outside but used inside the body region.
  auto cloneIntoBody = [](Operation *op) {
    return op->hasTrait<OpTrait::ConstantLike>();
  };
  auto operands =
      mlir::makeRegionIsolatedFromAbove(rewriter, op.getBody(), cloneIntoBody);

  // Create a replacement `arc.execute` op.
  auto executeOp =
      ExecuteOp::create(rewriter, op.getLoc(), resultTypes, operands);
  executeOp.getBody().takeBody(op.getBody());
  rewriter.replaceOp(op, executeOp.getResults());
  return success();
}

/// `llhd.delay` -> `llhd.sig` + `llhd.drv` + `llhd.prb`
///
/// The delayed value is held in a signal, which is driven with the input after
/// the delay. LowerState lowers the signal to state that is updated once the
/// delay has elapsed. Until then, the signal holds zero.
static LogicalResult convert(llhd::DelayOp op, llhd::DelayOp::Adaptor adaptor,
                             ConversionPatternRewriter &rewriter) {
  auto loc = op.getLoc();
  auto type = op.getType();
  auto width = hw::getBitWidth(type);
  if (width < 0)
    return rewriter.notifyMatchFailure(op, "type has unknown bit width");
  Value init = hw::ConstantOp::create(rewriter, loc, APInt::getZero(width));
  if (init.getType() != type)
    init = hw::BitcastOp::create(rewriter, loc, type, init);
  auto signal = llhd::SignalOp::create(rewriter, loc, llhd::RefType::get(type),
                                       StringAttr{}, init);
  llhd::DriveOp::create(rewriter, loc, signal, adaptor.getInput(),
                        adaptor.getDelay(), Value{});
  rewriter.replaceOpWithNewOp<llhd::ProbeOp>(op, signal);
  return success();
}

/// `llhd.yield` -> `arc.output`
static LogicalResult convert(llhd::YieldOp op, llhd::YieldOp::Adaptor adaptor,
                             ConversionPatternRewriter &rewriter) {
  rewriter.replaceOpWithNewOp<arc::OutputOp>(op, adaptor.getOperands());
  return success();
}

//===----------------------------------------------------------------------===//
// Pass Infrastructure
//===----------------------------------------------------------------------===//

namespace circt {
#define GEN_PASS_DEF_CONVERTTOARCSPASS
#include "circt/Conversion/Passes.h.inc"
} // namespace circt

namespace {
struct ConvertToArcsPass
    : public circt::impl::ConvertToArcsPassBase<ConvertToArcsPass> {
  using ConvertToArcsPassBase::ConvertToArcsPassBase;
  void runOnOperation() override;
};
} // namespace

void ConvertToArcsPass::runOnOperation() {
  // Pass-through type converter; this pass does not change any types.
  TypeConverter converter;
  converter.addConversion([](Type type) { return type; });

  // Gather the conversion patterns.
  ConversionPatternSet patterns(&getContext(), converter);
  patterns.add<llhd::CombinationalOp>(convert);
  patterns.add<llhd::YieldOp>(convert);
  patterns.add<llhd::DelayOp>(convert);

  // `llhd.combinational`, `llhd.yield`, and `llhd.delay` are the only LLHD ops
  // rewritten by this pass; all other ops are left untouched for subsequent
  // lowering passes to handle. Delays are only rewritten at the module level,
  // where LowerState supports the signals they are rewritten to.
  ConversionTarget target(getContext());
  target.addIllegalOp<llhd::CombinationalOp, llhd::YieldOp>();
  target.addDynamicallyLegalOp<llhd::DelayOp>(
      [](llhd::DelayOp op) { return !isa<hw::HWModuleOp>(op->getParentOp()); });
  target.markUnknownOpDynamicallyLegal([](Operation *) { return true; });

  // Disable pattern rollback to use the faster one-shot dialect conversion.
  ConversionConfig config;
  config.allowPatternRollback = false;

  // Apply the dialect conversion patterns.
  if (failed(applyPartialConversion(getOperation(), target, std::move(patterns),
                                    config))) {
    emitError(getOperation().getLoc()) << "conversion to arcs failed";
    return signalPassFailure();
  }

  // Outline operations into arcs.
  Converter outliner;
  outliner.tapRegisters = tapRegisters;
  outliner.breakLoops = breakLoops;
  if (failed(outliner.run(getOperation())))
    return signalPassFailure();
}
