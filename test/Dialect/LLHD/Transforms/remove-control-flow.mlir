// RUN: circt-opt --llhd-remove-control-flow %s | FileCheck %s

// CHECK-LABEL: @Basic
hw.module @Basic(in %a: i42, in %b: i42, in %c: i1) {
  // CHECK-NEXT: llhd.combinational
  llhd.combinational -> i42 {
    // CHECK-NEXT: [[TMP0:%.+]] = comb.icmp eq %a, %b
    %0 = comb.icmp eq %a, %b : i42
    // CHECK-NEXT: [[TMP1:%.+]] = comb.add %a, %b
    %1 = comb.add %a, %b : i42
    // CHECK-NOT: cf.br
    cf.br ^bb1
  ^bb1:
    // CHECK-NEXT: [[TMP2:%.+]] = comb.sub %a, %b
    %2 = comb.sub %a, %b : i42
    // CHECK-NOT: cf.cond_br
    cf.cond_br %0, ^bb2(%1 : i42), ^bb3(%2 : i42)
  ^bb2(%3: i42):
    // CHECK-NEXT: [[TMP4:%.+]] = comb.mul [[TMP1]], [[TMP2]]
    %4 = comb.mul %3, %2 : i42
    // CHECK-NEXT: [[TMP5:%.+]] = comb.icmp eq [[TMP4]], %b
    %5 = comb.icmp eq %4, %b : i42
    // CHECK-NOT: cf.cond_br
    cf.cond_br %5, ^bb3(%4 : i42), ^bb4(%3 : i42)
  ^bb3(%6: i42):
    // CHECK-NEXT: [[TMP6:%.+]] = comb.mux [[TMP0]], [[TMP4]], [[TMP2]]
    // CHECK-NEXT: [[TMP7:%.+]] = comb.xor [[TMP1]], [[TMP6]]
    %7 = comb.xor %1, %6 : i42
    // CHECK-NOT: cf.br
    cf.br ^bb4(%7 : i42)
  ^bb4(%8: i42):
    // CHECK-NEXT: [[TMP8A:%.+]] = comb.mux [[TMP5]], [[TMP7]], [[TMP1]]
    // CHECK-NEXT: [[TMP8:%.+]] = comb.mux [[TMP0]], [[TMP8A]], [[TMP7]]
    // CHECK-NEXT: llhd.yield [[TMP8]]
    llhd.yield %8 : i42
  }
}

// CHECK-LABEL: @SkipWhenSideEffectsPresent
hw.module @SkipWhenSideEffectsPresent() {
  // CHECK-NEXT: llhd.combinational
  llhd.combinational {
    // CHECK: cf.br
    cf.br ^bb1
  ^bb1:
    func.call @someFunc() : () -> ()
    llhd.yield
  }
}

// CHECK-LABEL: @SkipWhenLoopsPresent
hw.module @SkipWhenLoopsPresent(in %a: i1) {
  // CHECK-NEXT: llhd.combinational
  llhd.combinational {
    // CHECK: cf.br
    cf.br ^bb1
  ^bb1:
    // CHECK: cf.cond_br
    cf.cond_br %a, ^bb1, ^bb2
  ^bb2:
    llhd.yield
  }
}

// CHECK-LABEL: @IgnoreValuesComingFromUnreachableBlock
hw.module @IgnoreValuesComingFromUnreachableBlock(in %a: i42, in %b: i42) {
  // CHECK-NEXT: llhd.combinational
  llhd.combinational -> i42 {
    // CHECK-NEXT: llhd.yield %a
    cf.br ^bb1(%a : i42)
  ^bb1(%0: i42):
    llhd.yield %0 : i42
  ^bb2:
    cf.br ^bb1(%b : i42)
  }
}

// CHECK-LABEL: @MultipleYields
hw.module @MultipleYields(in %a: i42, in %b: i42, in %c: i1) {
  // CHECK-NEXT: llhd.combinational
  llhd.combinational -> i42 {
    // CHECK-NEXT: [[TMP:%.+]] = comb.mux %c, %a, %b
    // CHECK-NEXT: llhd.yield [[TMP]]
    cf.cond_br %c, ^bb1, ^bb2
  ^bb1:
    llhd.yield %a : i42
  ^bb2:
    llhd.yield %b : i42
  }
}

// CHECK-LABEL: @HandleCondBranchToSameBlock
hw.module @HandleCondBranchToSameBlock(in %a: i42, in %b: i42, in %c: i1) {
  // CHECK-NEXT: llhd.combinational
  llhd.combinational -> i42 {
    // CHECK-NEXT: [[TMP:%.+]] = comb.mux %c, %a, %b
    // CHECK-NEXT: llhd.yield [[TMP]]
    cf.cond_br %c, ^bb1(%a : i42), ^bb1(%b : i42)
  ^bb1(%0: i42):
    llhd.yield %0 : i42
  }
}

// Values that are the same on both sides of a branch do not depend on the
// branch condition, even if the two sides only merge again later.
// CHECK-LABEL: @IgnoreIrrelevantDecisions
hw.module @IgnoreIrrelevantDecisions(in %a: i42, in %b: i42, in %c: i1, in %d: i1) {
  // CHECK-NEXT: llhd.combinational
  llhd.combinational -> i42, i42 {
    // CHECK-NEXT: [[TMP0:%.+]] = comb.mux %d, %a, %b
    // CHECK-NEXT: [[TMP1:%.+]] = comb.mux %c, [[TMP0]], %b
    // CHECK-NEXT: llhd.yield %a, [[TMP1]]
    cf.cond_br %c, ^bb1, ^bb2
  ^bb1:
    cf.cond_br %d, ^bb3, ^bb4
  ^bb2:
    cf.br ^bb5(%a, %b : i42, i42)
  ^bb3:
    cf.br ^bb5(%a, %a : i42, i42)
  ^bb4:
    cf.br ^bb5(%a, %b : i42, i42)
  ^bb5(%0: i42, %1: i42):
    llhd.yield %0, %1 : i42, i42
  }
}

func.func private @someFunc()
