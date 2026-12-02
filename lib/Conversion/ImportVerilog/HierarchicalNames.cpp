//===- Expressions.cpp - Slang expression conversion ----------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "ImportVerilogInternals.h"

using namespace circt;
using namespace ImportVerilog;

/// Traverse the instance body. Statements marked as bad are visited as well,
/// since they are converted if they only contain warnings, such as a force of a
/// select of a variable.
namespace {
struct InstBodyVisitor
    : public slang::ast::ASTVisitor<InstBodyVisitor,
                                    slang::ast::VisitFlags::AllGood |
                                        slang::ast::VisitFlags::Bad> {
  InstBodyVisitor(
      Context &context, const slang::ast::Symbol &outermostModule,
      DenseSet<const slang::ast::InstanceBodySymbol *> &visitedBodies)
      : context(context), outermostModule(outermostModule),
        visitedBodies(visitedBodies) {}

  void handle(const slang::ast::InstanceSymbol &instNode) {
    traverseInstanceBody(context, instNode, visitedBodies);
    // Also visit port connection expressions to find hier refs used as
    // port arguments (e.g., .in_val(b_inst.local_val)).
    for (auto *conn : instNode.getPortConnections())
      if (auto *connExpr = conn->getExpression())
        connExpr->visit(*this);
  }

  void handle(const slang::ast::InvalidStatement &stmt) {
    if (stmt.child)
      stmt.child->visit(*this);
  }

  void handle(const slang::ast::HierarchicalValueExpression &expr) {
    // References resolved via an interface port (e.g. `bus.member` where `bus`
    // is an `Iface.modport` port) are not cross-instance hierarchical accesses;
    // they are handled by the interface port lowering machinery in
    // Structure.cpp. Recording them here would add a spurious hierPath input
    // to the module signature that nothing fills in at the instance site.
    if (expr.ref.isViaIfacePort())
      return;
    handleSymbol(expr.symbol);
  }

  /// Calls of functions and tasks of other module instances, such as
  /// `top.monitor.fail()`, pass the variables captured by the function from
  /// its module. These are referenced hierarchically by the calling module.
  void handle(const slang::ast::CallExpression &expr) {
    if (!expr.isSystemCall()) {
      const auto *subroutine =
          std::get<const slang::ast::SubroutineSymbol *>(expr.subroutine);
      auto it = context.functionCaptures.find(subroutine);
      if (it != context.functionCaptures.end())
        for (const auto *symbol : it->second) {
          // The signals of interfaces captured by their tasks and functions
          // are flattened into the instantiating module or passed through
          // interface ports, and are not referenced hierarchically.
          auto *body = symbol->getParentScope()->getContainingInstance();
          if (body && body->getDefinition().definitionKind ==
                          slang::ast::DefinitionKind::Interface)
            continue;
          handleSymbol(*symbol);
        }
    }
    visitDefault(expr);
  }

  void handleSymbol(const slang::ast::ValueSymbol &symbol) {
    auto builder = context.builder;
    auto *currentInstBody = symbol.getParentScope()->getContainingInstance();
    auto *outermostInstBody =
        outermostModule.as_if<slang::ast::InstanceBodySymbol>();

    // Like module Foo; int a; Foo.a; endmodule.
    // Ignore "Foo.a" invoked by this module itself.
    if (!currentInstBody || currentInstBody == outermostInstBody)
      return;

    if (isCompileTimeConstant(symbol.kind))
      return;

    auto hierName = builder.getStringAttr(symbol.name);
    const slang::ast::InstanceBodySymbol *parentInstBody = nullptr;

    // Record `name` on `body`, or add this symbol as an alias if another
    // instance already recorded the same path.
    auto addHierPath = [&](const slang::ast::InstanceBodySymbol *body,
                           mlir::StringAttr name,
                           slang::ast::ArgumentDirection direction) {
      for (auto &path : context.hierPaths[body])
        if (path.hierName == name) {
          if (!llvm::any_of(path.valueSyms, [&](auto &alias) {
                return alias.first == &symbol;
              }))
            path.valueSyms.push_back({&symbol, currentInstBody});
          return;
        }
      context.hierPaths[body].push_back(
          HierPathInfo{name, {}, direction, {{&symbol, currentInstBody}}});
    };

    auto parentOf = [](const slang::ast::InstanceBodySymbol *body)
        -> const slang::ast::InstanceBodySymbol * {
      return body->parentInstance->getParentScope()->getContainingInstance();
    };

    // Find the closest common ancestor of the module containing the symbol and
    // the referencing module. If the symbol's module is an ancestor of the
    // referencing module, the value flows downward only. If the referencing
    // module is an ancestor, the value flows upward only. Otherwise, as for a
    // reference into a sibling's subtree, it flows upward to the common
    // ancestor and from there downward to the referencing module.
    SmallPtrSet<const slang::ast::InstanceBodySymbol *, 8> referencingAncestors;
    for (auto *b = outermostInstBody; b; b = parentOf(b))
      referencingAncestors.insert(b);
    const slang::ast::InstanceBodySymbol *commonInstBody = nullptr;
    for (auto *b = currentInstBody; b; b = parentOf(b))
      if (referencingAncestors.contains(b)) {
        commonInstBody = b;
        break;
      }

    // The value flows upward: expose it as an output port on every module
    // boundary between the symbol and the common ancestor.
    if (commonInstBody && commonInstBody != currentInstBody) {
      SmallVector<const slang::ast::InstanceSymbol *> instChain;
      for (auto *b = currentInstBody; b && b != commonInstBody; b = parentOf(b))
        instChain.push_back(b->parentInstance);
      // Map each level of the chain to the body that module conversion will
      // actually visit, descending from the common ancestor: slang's
      // getCanonicalBody only relates instances elaborated within the same
      // parent body, so a body forced into existence by this reference does
      // not defer to its equivalent in the canonical sibling subtree. The
      // by-name lookup only happens at levels that left the canonical
      // subtree, references on the canonical path skip it entirely.
      SmallVector<const slang::ast::InstanceBodySymbol *> canonChain(
          instChain.size());
      const slang::ast::InstanceBodySymbol *parentCanon = commonInstBody;
      for (size_t i = instChain.size(); i-- > 0;) {
        const slang::ast::InstanceSymbol *inst = instChain[i];
        if (inst->getParentScope()->getContainingInstance() != parentCanon)
          if (auto *resolved = parentCanon->find(inst->name))
            if (auto *resolvedInst =
                    resolved->as_if<slang::ast::InstanceSymbol>())
              inst = resolvedInst;
        canonChain[i] = getCanonicalBody(*inst);
        parentCanon = canonChain[i];
      }
      for (size_t i = 0; i < instChain.size(); ++i) {
        addHierPath(canonChain[i], hierName,
                    slang::ast::ArgumentDirection::Out);
        hierName =
            builder.getStringAttr(getInstancePathName(*instChain[i]) +
                                  llvm::Twine(".") + hierName.getValue());
      }
      if (commonInstBody == outermostInstBody)
        return;
    }

    // The value flows downward: route it as an input port from the common
    // ancestor down to the referencing module.
    std::function<void(const slang::ast::InstanceBodySymbol *)>
        collectHierarchicalPaths = [&](auto sym) {
          addHierPath(getCanonicalBody(*sym->parentInstance), hierName,
                      slang::ast::ArgumentDirection::In);
          parentInstBody = parentOf(sym);
          if (parentInstBody && parentInstBody != commonInstBody)
            collectHierarchicalPaths(parentInstBody);
        };
    if (!commonInstBody || commonInstBody == currentInstBody)
      hierName = builder.getStringAttr(
          getInstancePathName(*currentInstBody->parentInstance) +
          llvm::Twine(".") + hierName.getValue());
    collectHierarchicalPaths(outermostInstBody);
  }

  Context &context;
  const slang::ast::Symbol &outermostModule;
  DenseSet<const slang::ast::InstanceBodySymbol *> &visitedBodies;

  static void traverseInstanceBody(
      Context &context, const slang::ast::InstanceSymbol &symbol,
      DenseSet<const slang::ast::InstanceBodySymbol *> &visitedBodies) {
    const slang::ast::InstanceBodySymbol *body = getCanonicalBody(symbol);
    if (visitedBodies.insert(body).second) {
      for (auto &member : body->members()) {
        auto &outermostModule = member.getParentScope()->asSymbol();
        InstBodyVisitor visitor(context, outermostModule, visitedBodies);
        member.visit(visitor);
      }
    }
  }
};

} // namespace

void Context::traverseInstanceBody(const slang::ast::InstanceSymbol &symbol) {
  // Top-level entry point: create a fresh visitedBodies set to prevent
  // infinite recursion and to skip identical module bodies.
  DenseSet<const slang::ast::InstanceBodySymbol *> visitedBodies;
  InstBodyVisitor::traverseInstanceBody(*this, symbol, visitedBodies);
}
