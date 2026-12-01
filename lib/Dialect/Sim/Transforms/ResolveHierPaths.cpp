//===- ResolveHierPaths.cpp - Resolve hierarchical path specifiers --------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This pass replaces `sim.fmt.hier_path` ops with literals of the hierarchical
// path of their module instance, duplicating modules with multiple instances.
//
//===----------------------------------------------------------------------===//

#include "circt/Dialect/HW/HWInstanceGraph.h"
#include "circt/Dialect/HW/HWOps.h"
#include "circt/Dialect/Sim/SimOps.h"
#include "circt/Dialect/Sim/SimPasses.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/PostOrderIterator.h"

namespace circt {
namespace sim {
#define GEN_PASS_DEF_RESOLVEHIERPATHS
#include "circt/Dialect/Sim/SimPasses.h.inc"
} // namespace sim
} // namespace circt

using namespace circt;
using namespace sim;

namespace {
struct ResolveHierPathsPass
    : public impl::ResolveHierPathsBase<ResolveHierPathsPass> {
  void runOnOperation() override;
  void resolve(hw::HWModuleOp moduleOp, const Twine &path);

  SymbolTable *symbolTable;
  /// The modules containing hierarchical path ops, or instantiating such
  /// modules.
  DenseSet<Operation *> affectedModules;
  /// The copies of each affected module, and the instance of each copy.
  DenseMap<Operation *, SmallVector<std::pair<hw::HWModuleOp, hw::InstanceOp>>>
      copies;
};
} // namespace

void ResolveHierPathsPass::runOnOperation() {
  auto &instanceGraph = getAnalysis<hw::InstanceGraph>();
  SymbolTable symbolTable(getOperation());
  this->symbolTable = &symbolTable;
  affectedModules.clear();
  copies.clear();

  // Find the modules containing hierarchical path ops, and the modules
  // instantiating them, by visiting each module after its instances.
  for (auto *node : llvm::post_order(&instanceGraph)) {
    if (!node->getModule())
      continue;
    auto moduleOp = dyn_cast<hw::HWModuleOp>(node->getModule().getOperation());
    if (!moduleOp)
      continue;
    bool affected = llvm::any_of(*node, [&](auto *record) {
      return affectedModules.contains(
          record->getTarget()->getModule().getOperation());
    });
    if (!affected)
      affected = moduleOp
                     .walk([](FormatHierPathOp) { return WalkResult::interrupt(); })
                     .wasInterrupted();
    if (affected)
      affectedModules.insert(moduleOp);
  }
  if (affectedModules.empty())
    return markAllAnalysesPreserved();

  // Resolve the paths from each top-level module, duplicating the affected
  // modules for each of their instances.
  SmallVector<hw::HWModuleOp> originals;
  for (auto *op : affectedModules)
    originals.push_back(cast<hw::HWModuleOp>(op));
  auto topLevelNodes = instanceGraph.getInferredTopLevelNodes();
  if (failed(topLevelNodes))
    return signalPassFailure();
  DenseSet<Operation *> topLevelModules;
  for (auto *node : *topLevelNodes) {
    if (!node->getModule())
      continue;
    auto moduleOp = dyn_cast<hw::HWModuleOp>(node->getModule().getOperation());
    if (!moduleOp || !affectedModules.contains(moduleOp))
      continue;
    topLevelModules.insert(moduleOp);
    resolve(moduleOp, moduleOp.getModuleName());
  }

  // Remove the original modules, which have been replaced by their copies.
  // Modules with a single copy keep their name.
  for (auto moduleOp : originals) {
    if (topLevelModules.contains(moduleOp))
      continue;
    auto name = moduleOp.getModuleNameAttr();
    auto &moduleCopies = copies[moduleOp];
    symbolTable.erase(moduleOp);
    if (moduleCopies.size() != 1)
      continue;
    auto [copy, instanceOp] = moduleCopies.front();
    symbolTable.setSymbolName(copy, name);
    instanceOp.setModuleName(name);
  }
}

/// Replace the hierarchical path ops in a module with the given path, and
/// resolve the paths in the affected modules it instantiates.
void ResolveHierPathsPass::resolve(hw::HWModuleOp moduleOp, const Twine &path) {
  auto pathAttr = StringAttr::get(&getContext(), path);
  moduleOp.walk([&](FormatHierPathOp op) {
    OpBuilder builder(op);
    auto literal = FormatLiteralOp::create(builder, op.getLoc(), pathAttr);
    op.replaceAllUsesWith(literal.getResult());
    op.erase();
  });

  SmallVector<hw::InstanceOp> instanceOps;
  moduleOp.walk([&](hw::InstanceOp op) { instanceOps.push_back(op); });
  for (auto instanceOp : instanceOps) {
    auto *target = symbolTable->lookup(instanceOp.getModuleNameAttr().getAttr());
    if (!affectedModules.contains(target))
      continue;
    auto copy = cast<hw::HWModuleOp>(target->clone());
    symbolTable->insert(copy, std::next(Block::iterator(target)));
    instanceOp.setModuleName(copy.getModuleNameAttr());
    copies[target].push_back({copy, instanceOp});
    resolve(copy, pathAttr.getValue() + "." + instanceOp.getInstanceName());
  }
}
