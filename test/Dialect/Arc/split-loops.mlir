// RUN: circt-opt %s --arc-split-loops | FileCheck %s

// CHECK-LABEL: hw.module @Simple(
hw.module @Simple(in %clock: !seq.clock, in %a: i4, in %b: i4, out x: i4, out y: i4) {
  // CHECK-NEXT: %0 = arc.call @SimpleArc_split_0(%a, %b)
  // CHECK-NEXT: %1 = arc.call @SimpleArc_split_1(%0, %a)
  // CHECK-NEXT: %2 = arc.call @SimpleArc_split_2(%0, %b)
  // CHECK-NEXT: hw.output %1, %2
  %0:2 = arc.call @SimpleArc(%a, %b) : (i4, i4) -> (i4, i4)
  hw.output %0#0, %0#1 : i4, i4
}
// CHECK-NEXT: }

// CHECK-LABEL: arc.define @SimpleArc_split_0(%arg0: i4, %arg1: i4)
// CHECK-NEXT:    %0 = comb.and %arg0, %arg1
// CHECK-NEXT:    arc.output %0
// CHECK-NEXT:  }
// CHECK-LABEL: arc.define @SimpleArc_split_1(%arg0: i4, %arg1: i4)
// CHECK-NEXT:    %0 = comb.add %arg0, %arg1
// CHECK-NEXT:    arc.output %0
// CHECK-NEXT:  }
// CHECK-LABEL: arc.define @SimpleArc_split_2(%arg0: i4, %arg1: i4)
// CHECK-NEXT:    %0 = comb.mul %arg0, %arg1
// CHECK-NEXT:    arc.output %0
// CHECK-NEXT:  }
// CHECK-NOT:   arc.define @SimplerArc(
arc.define @SimpleArc(%arg0: i4, %arg1: i4) -> (i4, i4) {
  %0 = comb.and %arg0, %arg1 : i4
  %1 = comb.add %0, %arg0 : i4
  %2 = comb.mul %0, %arg1 : i4
  arc.output %1, %2 : i4, i4
}

//===----------------------------------------------------------------------===//

// CHECK-LABEL: hw.module @Unchanged(
hw.module @Unchanged(in %a: i4, out x: i4, out y0: i4, out y1: i4) {
  // CHECK-NEXT: %0 = arc.call @UnchangedArc1(%a)
  // CHECK-NEXT: %1:2 = arc.call @UnchangedArc2(%a)
  // CHECK-NEXT: hw.output %0, %1#0, %1#1
  %0 = arc.call @UnchangedArc1(%a) : (i4) -> i4
  %1:2 = arc.call @UnchangedArc2(%a) : (i4) -> (i4, i4)
  hw.output %0, %1#0, %1#1 : i4, i4, i4
}
// CHECK-NEXT: }

// CHECK-LABEL: arc.define @UnchangedArc1(%arg0: i4)
arc.define @UnchangedArc1(%arg0: i4) -> i4 {
  %0 = comb.mul %arg0, %arg0 : i4
  arc.output %0 : i4
}

// CHECK-LABEL: arc.define @UnchangedArc2(%arg0: i4)
arc.define @UnchangedArc2(%arg0: i4) -> (i4, i4) {
  %true = hw.constant true
  %0, %1 = scf.if %true -> (i4, i4) {
    scf.yield %arg0, %arg0 : i4, i4
  } else {
    scf.yield %arg0, %arg0 : i4, i4
  }
  arc.output %0, %1 : i4, i4
}

//===----------------------------------------------------------------------===//

// CHECK-LABEL: hw.module @Passthrough(
hw.module @Passthrough(in %a: i4, in %b: i4, out x0: i4, out x1: i4, out y0: i4, out y1: i4) {
  // CHECK-NEXT: %0 = arc.call @PassthroughArc2(%a)
  // CHECK-NEXT: hw.output %a, %b, %0, %b
  %0:2 = arc.call @PassthroughArc1(%a, %b) : (i4, i4) -> (i4, i4)
  %1:2 = arc.call @PassthroughArc2(%a, %b) : (i4, i4) -> (i4, i4)
  hw.output %0#0, %0#1, %1#0, %1#1 : i4, i4, i4, i4
}
// CHECK-NEXT: }

// CHECK-NOT: arc.define @PassthroughArc1(
arc.define @PassthroughArc1(%arg0: i4, %arg1: i4) -> (i4, i4) {
  arc.output %arg0, %arg1 : i4, i4
}

// CHECK-LABEL: arc.define @PassthroughArc2(%arg0: i4)
// CHECK-NEXT:    %0 = comb.mul %arg0, %arg0
// CHECK-NEXT:    arc.output %0
// CHECK-NEXT:  }
arc.define @PassthroughArc2(%arg0: i4, %arg1: i4) -> (i4, i4) {
  %0 = comb.mul %arg0, %arg0 : i4
  arc.output %0, %arg1 : i4, i4
}

//===----------------------------------------------------------------------===//

// CHECK-LABEL: hw.module @NestedRegions(
hw.module @NestedRegions(in %a: i4, in %b: i4, in %c: i4, out x: i4, out y: i4) {
  // CHECK-NEXT: %0:3 = arc.call @NestedRegionsArc_split_0(%a, %b, %c)
  // CHECK-NEXT: %1 = arc.call @NestedRegionsArc_split_1(%0#0, %0#1)
  // CHECK-NEXT: %2 = arc.call @NestedRegionsArc_split_2(%0#2)
  // CHECK-NEXT: hw.output %1, %2
  %0, %1 = arc.call @NestedRegionsArc(%a, %b, %c) : (i4, i4, i4) -> (i4, i4)
  hw.output %0, %1 : i4, i4
}
// CHECK-NEXT: }

// CHECK-LABEL: arc.define @NestedRegionsArc_split_0(%arg0: i4, %arg1: i4, %arg2: i4)
// CHECK-NEXT:    %true = hw.constant true
// CHECK-NEXT:    %0:3 = scf.if %true -> (i4, i4, i4) {
// CHECK-NEXT:      scf.yield %arg0, %arg1, %arg2
// CHECK-NEXT:    } else {
// CHECK-NEXT:      scf.yield %arg2, %arg1, %arg0
// CHECK-NEXT:    }
// CHECK-NEXT:    arc.output %0#0, %0#1, %0#2
// CHECK-NEXT:  }
// CHECK-LABEL: arc.define @NestedRegionsArc_split_1(%arg0: i4, %arg1: i4)
// CHECK-NEXT:    %0 = comb.add %arg0, %arg1
// CHECK-NEXT:    arc.output %0
// CHECK-NEXT:  }
// CHECK-LABEL: arc.define @NestedRegionsArc_split_2(%arg0: i4)
// CHECK-NEXT:    %0 = comb.mul %arg0, %arg0
// CHECK-NEXT:    arc.output %0
// CHECK-NEXT:  }
// CHECK-NOT:   arc.define @NestedRegionsArc(
arc.define @NestedRegionsArc(%arg0: i4, %arg1: i4, %arg2: i4) -> (i4, i4) {
  %true = hw.constant true
  %0, %1, %2 = scf.if %true -> (i4, i4, i4) {
    scf.yield %arg0, %arg1, %arg2 : i4, i4, i4
  } else {
    scf.yield %arg2, %arg1, %arg0 : i4, i4, i4
  }
  %3 = comb.add %0, %1 : i4
  %4 = comb.mul %2, %2 : i4
  arc.output %3, %4 : i4, i4
}

//===----------------------------------------------------------------------===//

// CHECK-LABEL: hw.module @BreakFalseLoops(
hw.module @BreakFalseLoops(in %a: i4, out x: i4, out y: i4) {
  // CHECK-NEXT: %0 = arc.call @BreakFalseLoopsArc_split_0(%a)
  // CHECK-NEXT: %1 = arc.call @BreakFalseLoopsArc_split_1(%0)
  // CHECK-NEXT: %2 = arc.call @BreakFalseLoopsArc_split_0(%3)
  // CHECK-NEXT: %3 = arc.call @BreakFalseLoopsArc_split_1(%a)
  // CHECK-NEXT: hw.output %1, %2
  %0, %1 = arc.call @BreakFalseLoopsArc(%a, %0) : (i4, i4) -> (i4, i4)
  %2, %3 = arc.call @BreakFalseLoopsArc(%3, %a) : (i4, i4) -> (i4, i4)
  hw.output %1, %2 : i4, i4
}
// CHECK-NEXT: }

// CHECK-LABEL: arc.define @BreakFalseLoopsArc_split_0(%arg0: i4)
// CHECK-NEXT:    %0 = comb.add %arg0, %arg0
// CHECK-NEXT:    arc.output %0
// CHECK-NEXT:  }
// CHECK-LABEL: arc.define @BreakFalseLoopsArc_split_1(%arg0: i4)
// CHECK-NEXT:    %0 = comb.mul %arg0, %arg0
// CHECK-NEXT:    arc.output %0
// CHECK-NEXT:  }
// CHECK-NOT:   arc.define @BreakFalseLoopsArc(
arc.define @BreakFalseLoopsArc(%arg0: i4, %arg1: i4) -> (i4, i4) {
  %0 = comb.add %arg0, %arg0 : i4
  %1 = comb.mul %arg1, %arg1 : i4
  arc.output %0, %1 : i4, i4
}

//===----------------------------------------------------------------------===//
// COM: https://github.com/llvm/circt/issues/4862

// CHECK-LABEL: @SplitDependencyModule
hw.module @SplitDependencyModule(in %a: i1, out x: i1, out y: i1) {
  // CHECK-NEXT: %0 = arc.call @SplitDependency_split_1(%a, %a) : (i1, i1) -> i1
  // CHECK-NEXT: %1 = arc.call @SplitDependency_split_0(%a, %a, %0) : (i1, i1, i1) -> i1
  // CHECK-NEXT: hw.output %0, %1 : i1, i1
  %0, %1 = arc.call @SplitDependency(%a, %a, %a) : (i1, i1, i1) -> (i1, i1)
  hw.output %0, %1 : i1, i1
}
// CHECK-NEXT: }

// CHECK-NEXT: arc.define @SplitDependency_split_0(%arg0: i1, %arg1: i1, %arg2: i1) -> i1 {
// CHECK-NEXT:   %0 = comb.xor %arg0, %arg1 : i1
// CHECK-NEXT:   %1 = comb.xor %0, %arg2 : i1
// CHECK-NEXT:   arc.output %1 : i1
// CHECK-NEXT: }
// CHECK-NEXT: arc.define @SplitDependency_split_1(%arg0: i1, %arg1: i1) -> i1 {
// CHECK-NEXT:   %0 = comb.xor %arg0, %arg1 : i1
// CHECK-NEXT:   arc.output %0 : i1
// CHECK-NEXT: }
// CHECK-NOT:  arc.define @SplitDependency(
arc.define @SplitDependency(%arg0: i1, %arg1: i1, %arg2: i1) -> (i1, i1) {
  %0 = comb.xor %arg0, %arg1 : i1
  %1 = comb.xor %arg2, %arg1 : i1
  %2 = comb.xor %0, %1 : i1
  arc.output %1, %2 : i1, i1
}

//===----------------------------------------------------------------------===//
// This test ensures unrelated calls do not confuse splitting.

// CHECK-LABEL: func.func @UnrelatedCallee() -> (i1, i1) {
// CHECK-NEXT:    %[[FALSE:.*]] = arith.constant false
// CHECK-NEXT:    return %[[FALSE]], %[[FALSE]] : i1, i1
// CHECK-NEXT:  }
func.func @UnrelatedCallee() -> (i1, i1) {
  %1 = arith.constant false
  return %1, %1 : i1, i1
}

// CHECK-LABEL: func.func @UnrelatedCaller() {
// CHECK-NEXT:    {{.*}} = call @UnrelatedCallee() : () -> (i1, i1)
// CHECK-NEXT:    return
// CHECK-NEXT:  }
func.func @UnrelatedCaller() {
  %res:2 = call @UnrelatedCallee() : () -> (i1, i1)
  return
}

//===----------------------------------------------------------------------===//
// A clocked `sim.func.dpi.call` is arc-breaking and should be allowed to sit
// on a feedback path between split arcs without triggering loop detection.

sim.func.dpi @ClockedDpi(in %arg0: i4, return ret: i4)

// CHECK-LABEL: hw.module @ClockedDpiBreaksLoop(
hw.module @ClockedDpiBreaksLoop(in %clk: !seq.clock, in %a: i4, out x: i4, out y: i4) {
  // CHECK-NEXT: [[X:%.+]] = arc.call @ClockedDpiArc_split_0(%a, [[D:%.+]]) :
  // CHECK-NEXT: [[Y:%.+]] = arc.call @ClockedDpiArc_split_1([[D]], %a) :
  // CHECK-NEXT: [[D]] = sim.func.dpi.call @ClockedDpi([[X]]) clock %clk
  // CHECK-NEXT: hw.output [[X]], [[Y]]
  %0:2 = arc.call @ClockedDpiArc(%a, %1) : (i4, i4) -> (i4, i4)
  %1 = sim.func.dpi.call @ClockedDpi(%0#0) clock %clk : (i4) -> i4
  hw.output %0#0, %0#1 : i4, i4
}
// CHECK-NEXT: }

// CHECK-LABEL: arc.define @ClockedDpiArc_split_0
// CHECK-LABEL: arc.define @ClockedDpiArc_split_1
// CHECK-NOT:   arc.define @ClockedDpiArc(
arc.define @ClockedDpiArc(%arg0: i4, %arg1: i4) -> (i4, i4) {
  %0 = comb.add %arg0, %arg1 : i4
  %1 = comb.mul %arg1, %arg0 : i4
  arc.output %0, %1 : i4, i4
}

// The results of coroutine instances only change when the coroutine runs.
// Feeding them back into the coroutine is not a zero-latency loop.
// CHECK-LABEL: hw.module @CoroutineFeedback
// CHECK: [[X:%[0-9]+]] = arc.coroutine.instance @FeedbackCoroutine([[Y:%[0-9]+]])
// CHECK: [[Y]] = arc.call @FeedbackArc([[X]])
hw.module @CoroutineFeedback(out z: i4) {
  %0 = arc.coroutine.instance @FeedbackCoroutine(%1) sensitive [true] : (i4) -> i4
  %1 = arc.call @FeedbackArc(%0) : (i4) -> i4
  hw.output %0 : i4
}
arc.define @FeedbackArc(%arg0: i4) -> i4 {
  %c1_i4 = hw.constant 1 : i4
  %0 = comb.add %arg0, %c1_i4 : i4
  arc.output %0 : i4
}
arc.coroutine.define @FeedbackCoroutine(%arg0: i4) -> (i4, i1, i64) {
  %mask = hw.constant 1 : i1
  %never = hw.constant -1 : i64
  arc.coroutine.yield (%arg0, %mask, %never : i4, i1, i64), ^bb1
^bb1(%arg1: i4):
  arc.coroutine.halt %arg1, %mask, %never : i4, i1, i64
}

// A loop through different bits of the same value: @ConcatArc concatenates a
// register and the output of @MuxArc, and @HiArc only uses the register bits.
// The concatenation becomes separate results, the argument of @HiArc is
// narrowed to the bits it uses, and the extraction of the concatenation folds
// at the call site. This is what XuanTie-C906 does with `pcgen_btb_ifpc`.
// CHECK-LABEL: hw.module @LoopThroughBits(
hw.module @LoopThroughBits(in %clock: !seq.clock, in %a: i8, in %c: i1, out x: i16) {
  // CHECK-NEXT: [[R:%.+]] = seq.compreg %a
  // CHECK-NEXT: arc.call @ConcatArc([[R]], [[M:%.+]]) : (i8, i8) -> ()
  // CHECK-NEXT: [[X:%.+]] = comb.concat [[R]], [[M]] : i8, i8
  // CHECK-NEXT: [[HI:%.+]] = arc.call @HiArc([[R]]) : (i8) -> i8
  // CHECK-NEXT: [[M]] = arc.call @MuxArc(%c, [[HI]], %a)
  // CHECK-NEXT: hw.output [[X]]
  %r = seq.compreg %a, %clock : i8
  %0 = arc.call @ConcatArc(%r, %m) : (i8, i8) -> i16
  %1 = arc.call @HiArc(%0) : (i16) -> i8
  %m = arc.call @MuxArc(%c, %1, %a) : (i1, i8, i8) -> i8
  hw.output %0 : i16
}
// CHECK-LABEL: arc.define @HiArc(%arg0: i8) -> i8
// CHECK-NEXT:    [[TMP:%.+]] = comb.xor %arg0, %arg0
// CHECK-NEXT:    arc.output [[TMP]]
arc.define @ConcatArc(%arg0: i8, %arg1: i8) -> i16 {
  %0 = comb.concat %arg0, %arg1 : i8, i8
  arc.output %0 : i16
}
arc.define @HiArc(%arg0: i16) -> i8 {
  %0 = comb.extract %arg0 from 8 : (i16) -> i8
  %1 = comb.xor %0, %0 : i8
  arc.output %1 : i8
}
arc.define @MuxArc(%arg0: i1, %arg1: i8, %arg2: i8) -> i8 {
  %0 = comb.mux %arg0, %arg1, %arg2 : i8
  arc.output %0 : i8
}

// A loop through different bits of a bitwise operation: @OrArc computes a
// value whose upper bit only depends on %a, and @InvArc only uses that bit.
// The result is split into the extracted bits, and the extractions are pushed
// through the operation, which leaves the arguments as the bits.
// CHECK-LABEL: hw.module @LoopThroughResultBits(
hw.module @LoopThroughResultBits(in %a: i1, out x: i1) {
  // CHECK-NEXT: arc.call @OrArc(%a, [[Y:%.+]]) : (i1, i1) -> ()
  // CHECK-NEXT: [[Y]] = arc.call @InvArc(%a) : (i1) -> i1
  // CHECK-NEXT: hw.output [[Y]]
  %0 = arc.call @OrArc(%a, %y) : (i1, i1) -> i2
  %1 = comb.extract %0 from 1 : (i2) -> i1
  %y = arc.call @InvArc(%1) : (i1) -> i1
  %2 = comb.extract %0 from 0 : (i2) -> i1
  hw.output %2 : i1
}
arc.define @OrArc(%arg0: i1, %arg1: i1) -> i2 {
  %false = hw.constant false
  %0 = comb.concat %arg0, %false : i1, i1
  %1 = comb.concat %false, %arg1 : i1, i1
  %2 = comb.or %0, %1 : i2
  arc.output %2 : i2
}
arc.define @InvArc(%arg0: i1) -> i1 {
  %true = hw.constant true
  %0 = comb.xor %arg0, %true : i1
  arc.output %0 : i1
}
