// RUN: circt-opt %s --arc-lower-state | FileCheck %s

func.func private @VoidFunc()
func.func private @RandomI42() -> i42
func.func private @ConsumeI42(i42)
func.func private @ConsumeI64(i64)
func.func private @IdI42(i42) -> i42

arc.define @Not(%arg0: !seq.clock) -> !seq.clock {
  %0 = seq.clock_inv %arg0
  arc.output %0 : !seq.clock
}

arc.define @IdI42Arc(%arg0: i42) -> i42 {
  arc.output %arg0 : i42
}

arc.define @IdI64Arc(%arg0: i64) -> i64 {
  arc.output %arg0 : i64
}

arc.define @IdI2AndI42Arc(%arg0: i2, %arg1: i42) -> (i2, i42) {
  arc.output %arg0, %arg1 : i2, i42
}

arc.define @IdI2AndI42AndI1Arc(%arg0: i2, %arg1: i42, %arg2: i1) -> (i2, i42, i1) {
  arc.output %arg0, %arg1, %arg2 : i2, i42, i1
}

arc.define @IdI2AndI42AndI1AndI42Arc(%arg0: i2, %arg1: i42, %arg2: i1, %arg3: i42) -> (i2, i42, i1, i42) {
  arc.output %arg0, %arg1, %arg2, %arg3 : i2, i42, i1, i42
}

arc.define @RandomI42Arc() -> i42 {
  %0 = hw.constant 42 : i42
  arc.output %0 : i42
}

arc.define @RandomI42AndI19Arc() -> (i42, i19) {
  %0 = hw.constant 42 : i42
  %1 = hw.constant 1337 : i19
  arc.output %0, %1 : i42, i19
}

// CHECK-LABEL: arc.model @Empty
// CHECK-NEXT:  ^bb0(%arg0: !arc.storage):
// CHECK-NEXT:    [[CTX:%.+]] = arc.as_context %arg0 : !arc.storage
// CHECK-NEXT:    [[NWK:%.+]] = hw.constant -1 : i64
// CHECK-NEXT:    arc.set_next_wakeup [[CTX]], [[NWK]]
// CHECK-NEXT:  }
hw.module @Empty() {}

// CHECK-LABEL: arc.model @InputToOutput
hw.module @InputToOutput(in %a: i42, out b: i42) {
  // CHECK:      [[TMP1:%.+]] = arc.state_read %in_a
  // CHECK-NEXT: [[TMP2:%.+]] = comb.xor [[TMP1]]
  // CHECK-NEXT: [[TMP3:%.+]] = func.call @IdI42([[TMP2]])
  %2 = comb.xor %1 : i42
  %1 = func.call @IdI42(%0) : (i42) -> i42
  %0 = comb.xor %a : i42
  // CHECK-NEXT: func.call @ConsumeI42([[TMP2]])
  func.call @ConsumeI42(%0) : (i42) -> ()
  // CHECK-NEXT: [[TMP4:%.+]] = comb.xor [[TMP3]]
  // CHECK-NEXT: arc.state_write %out_b = [[TMP4]]
  hw.output %2 : i42
}

// CHECK-LABEL: arc.model @ReadsBeforeUpdate
hw.module @ReadsBeforeUpdate(in %clock: !seq.clock, in %a: i42, out b: i42) {
  // CHECK: [[Q1:%.+]] = arc.alloc_state %arg0 {name = "q1"}
  // CHECK: [[Q0:%.+]] = arc.alloc_state %arg0 {name = "q0"}
  // CHECK:      scf.if {{%.+}} {
  // CHECK-NEXT:   [[TMP1:%.+]] = arc.state_read [[Q0]]
  // CHECK-NEXT:   [[TMP2:%.+]] = arc.call @IdI42Arc([[TMP1]])
  // CHECK-NEXT:   arc.state_write [[Q1]] = [[TMP2]]
  // CHECK-NEXT:   [[TMP1:%.+]] = arc.state_read %in_a
  // CHECK-NEXT:   [[TMP2:%.+]] = arc.call @IdI42Arc([[TMP1]])
  // CHECK-NEXT:   arc.state_write [[Q0]] = [[TMP2]]
  // CHECK-NEXT: }
  %q1 = arc.state @IdI42Arc(%q0) clock %clock latency 1 {names = ["q1"]} : (i42) -> i42
  %q0 = arc.state @IdI42Arc(%a) clock %clock latency 1 {names = ["q0"]} : (i42) -> i42
  // CHECK-NEXT: [[TMP:%.+]] = arc.state_read [[Q1]]
  // CHECK-NEXT: arc.state_write %out_b = [[TMP]]
  hw.output %q1 : i42
}

// CHECK-LABEL: arc.model @ReadsAfterUpdate
hw.module @ReadsAfterUpdate(in %clock: !seq.clock, in %a: i42, out b: i42) {
  // CHECK: [[Q0:%.+]] = arc.alloc_state %arg0 {name = "q0"}
  // CHECK: [[Q1:%.+]] = arc.alloc_state %arg0 {name = "q1"}
  // CHECK: [[Q0_OLD:%.+]] = arc.state_read [[Q0]]
  // CHECK:      scf.if {{%.+}} {
  // CHECK-NEXT:   [[TMP1:%.+]] = arc.state_read %in_a
  // CHECK-NEXT:   [[TMP2:%.+]] = arc.call @IdI42Arc([[TMP1]])
  // CHECK-NEXT:   arc.state_write [[Q0]] = [[TMP2]]
  // CHECK-NEXT:   [[TMP:%.+]] = arc.call @IdI42Arc([[Q0_OLD]])
  // CHECK-NEXT:   arc.state_write [[Q1]] = [[TMP]]
  // CHECK-NEXT: }
  %q0 = arc.state @IdI42Arc(%a) clock %clock latency 1 {names = ["q0"]} : (i42) -> i42
  %q1 = arc.state @IdI42Arc(%q0) clock %clock latency 1 {names = ["q1"]} : (i42) -> i42
  // CHECK-NEXT: [[TMP:%.+]] = arc.state_read [[Q1]]
  // CHECK-NEXT: arc.state_write %out_b = [[TMP]]
  hw.output %q1 : i42
}

// Clocks derived from states observe the value of the state at the beginning of
// the evaluation. The clock is computed again at the end of the evaluation, and
// a change requests another evaluation in the same time step, in which the
// clock observes the new value.
// CHECK-LABEL: arc.model @ClockDivBy4
hw.module @ClockDivBy4(in %clock: !seq.clock, out z: !seq.clock) {
  // CHECK: [[Q0:%.+]] = arc.alloc_state %arg0 {name = "q0"}
  // CHECK: [[Q1:%.+]] = arc.alloc_state %arg0 {name = "q1"}
  // The previous values of the clocks start out as their initial values.
  // CHECK:      arc.initial {
  // CHECK-NEXT:   [[INIT_CLOCK:%.+]] = arc.state_read %in_clock
  // CHECK-NEXT:   [[INIT_CLOCK_I1:%.+]] = seq.from_clock [[INIT_CLOCK]]
  // CHECK-NEXT:   arc.state_write {{%.+}} = [[INIT_CLOCK_I1]]
  // CHECK-NEXT:   [[INIT_Q0:%.+]] = arc.state_read [[Q0]]
  // CHECK-NEXT:   [[INIT_Q0_I1:%.+]] = seq.from_clock [[INIT_Q0]]
  // CHECK-NEXT:   arc.state_write {{%.+}} = [[INIT_Q0_I1]]
  // CHECK-NEXT: }
  // CHECK: [[TMP1:%.+]] = arc.state_read %in_clock
  // CHECK: [[Q0_START:%.+]] = arc.state_read [[Q0]]
  // CHECK: [[TMP2:%.+]] = seq.from_clock [[TMP1]]
  // CHECK: [[CLOCK_EDGE:%.+]] = comb.and {{%.+}}, [[TMP2]]
  // CHECK: scf.if [[CLOCK_EDGE]] {
  // CHECK-NOT: arc.set_next_wakeup
  // CHECK:   arc.state_write [[Q0]]
  // CHECK: }
  %q0 = arc.state @Not(%q0) clock %clock latency 1 {names = ["q0"]} : (!seq.clock) -> !seq.clock
  // CHECK: [[TMP2:%.+]] = seq.from_clock [[Q0_START]]
  // CHECK: [[Q0_EDGE:%.+]] = comb.and {{%.+}}, [[TMP2]]
  // CHECK: scf.if [[Q0_EDGE]] {
  // CHECK-NOT: arc.set_next_wakeup
  // CHECK:   arc.state_write [[Q1]]
  // CHECK-NEXT: }
  %q1 = arc.state @Not(%q1) clock %q0 latency 1 {names = ["q1"]} : (!seq.clock) -> !seq.clock
  // CHECK: [[Q1_NEW:%.+]] = arc.state_read [[Q1]]
  // CHECK: arc.state_write %out_z = [[Q1_NEW]]
  // CHECK: [[Q0_END:%.+]] = arc.state_read [[Q0]]
  // CHECK: [[OLD:%.+]] = seq.from_clock [[Q0_START]]
  // CHECK: [[NEW:%.+]] = seq.from_clock [[Q0_END]]
  // CHECK: [[CHANGED:%.+]] = comb.icmp ne [[OLD]], [[NEW]]
  // CHECK: scf.if [[CHANGED]] {
  // CHECK:   arc.set_next_wakeup
  // CHECK: }
  hw.output %q1 : !seq.clock
}

// A state used as a clock is still updated if its initial value is lowered as
// part of the posedge detection of a state defined before it.
// CHECK-LABEL: arc.model @ClockDivBy4Reversed
hw.module @ClockDivBy4Reversed(in %clock: !seq.clock, out z: !seq.clock) {
  // CHECK-DAG: [[Q1:%.+]] = arc.alloc_state %arg0 {name = "q1"}
  // CHECK-DAG: [[Q0:%.+]] = arc.alloc_state %arg0 {name = "q0"}
  // CHECK: arc.state_write [[Q1]]
  // CHECK: arc.state_write [[Q0]]
  %q1 = arc.state @Not(%q1) clock %q0 latency 1 {names = ["q1"]} : (!seq.clock) -> !seq.clock
  %q0 = arc.state @Not(%q0) clock %clock latency 1 {names = ["q0"]} : (!seq.clock) -> !seq.clock
  hw.output %q1 : !seq.clock
}

// CHECK-LABEL: arc.model @EnablePort
hw.module @EnablePort(in %clock: !seq.clock, in %a: i42, in %en: i1) {
  // CHECK: scf.if {{%.+}} {
  // CHECK:   [[EN:%.+]] = arc.state_read %in_en
  // CHECK:   scf.if [[EN]] {
  // CHECK:     arc.state_write
  // CHECK:     arc.state_write
  // CHECK:   }
  // CHECK: }
  %q0 = arc.state @IdI42Arc(%a) clock %clock enable %en latency 1 : (i42) -> i42
  %q1 = arc.state @IdI42Arc(%q0) clock %clock enable %en latency 1 : (i42) -> i42
}

// CHECK-LABEL: arc.model @EnableLocal
hw.module @EnableLocal(in %clock: !seq.clock, in %a: i42) {
  // CHECK: [[TMP1:%.+]] = hw.constant 9001
  // CHECK: [[TMP2:%.+]] = arc.state_read %in_a
  // CHECK: [[TMP3:%.+]] = comb.icmp ne [[TMP2]], [[TMP1]]
  // CHECK: scf.if {{%.+}} {
  // CHECK:   scf.if [[TMP3]] {
  // CHECK:     arc.state_write
  // CHECK:     arc.state_write
  // CHECK:   }
  // CHECK: }
  %0 = hw.constant 9001 : i42
  %1 = comb.icmp ne %a, %0 : i42
  %q0 = arc.state @IdI42Arc(%a) clock %clock enable %1 latency 1 : (i42) -> i42
  %q1 = arc.state @IdI42Arc(%q0) clock %clock enable %1 latency 1 : (i42) -> i42
}

// CHECK-LABEL: arc.model @Reset
hw.module @Reset(in %clock: !seq.clock, in %a: i42, in %reset: i1) {
  // CHECK: scf.if {{%.+}} {
  // CHECK:   [[RESET:%.+]] = arc.state_read %in_reset
  // CHECK:   scf.if [[RESET]] {
  // CHECK:     arc.state_write
  // CHECK:     arc.state_write
  // CHECK:   }
  // CHECK: }
  %q0 = arc.state @IdI42Arc(%a) clock %clock reset %reset latency 1 : (i42) -> i42
  %q1 = arc.state @IdI42Arc(%q0) clock %clock reset %reset latency 1 : (i42) -> i42
}

// CHECK-LABEL: arc.model @ResetLocal
hw.module @ResetLocal(in %clock: !seq.clock, in %a: i42) {
  // CHECK: [[TMP1:%.+]] = hw.constant 9001
  // CHECK: [[TMP2:%.+]] = arc.state_read %in_a
  // CHECK: [[TMP3:%.+]] = comb.icmp ne [[TMP2]], [[TMP1]]
  // CHECK: scf.if {{%.+}} {
  // CHECK:   scf.if [[TMP3]] {
  // CHECK:     arc.state_write
  // CHECK:     arc.state_write
  // CHECK:   }
  // CHECK: }
  %0 = hw.constant 9001 : i42
  %1 = comb.icmp ne %a, %0 : i42
  %q0 = arc.state @IdI42Arc(%a) clock %clock reset %1 latency 1 : (i42) -> i42
  %q1 = arc.state @IdI42Arc(%q0) clock %clock reset %1 latency 1 : (i42) -> i42
}

// CHECK-LABEL: arc.model @ResetAndEnable
hw.module @ResetAndEnable(in %clock: !seq.clock, in %a: i42, in %reset: i1, in %en: i1) {
  // CHECK: [[Q0:%.+]] = arc.alloc_state %arg0 {name = "q0"}
  // CHECK: [[Q1:%.+]] = arc.alloc_state %arg0 {name = "q1"}
  // CHECK: [[Q2:%.+]] = arc.alloc_state %arg0 {name = "q2"}
  // CHECK: [[Q3:%.+]] = arc.alloc_state %arg0 {name = "q3"}
  // CHECK: scf.if {{%.+}} {
  // CHECK:   [[EN:%.+]] = arc.state_read %in_en
  // CHECK:   scf.if [[EN]] {
  // CHECK:     arc.state_write [[Q0]]
  // CHECK:   }
  // CHECK:   [[RESET:%.+]] = arc.state_read %in_reset
  // CHECK:   scf.if [[RESET]] {
  // CHECK:     [[TMP:%.+]] = hw.constant 0
  // CHECK:     arc.state_write [[Q1]] = [[TMP]]
  // CHECK:     [[TMP:%.+]] = hw.constant 0
  // CHECK:     arc.state_write [[Q2]] = [[TMP]]
  // CHECK:     [[TMP:%.+]] = hw.constant 0
  // CHECK:     arc.state_write [[Q3]] = [[TMP]]
  // CHECK:   } else {
  // CHECK:     [[EN:%.+]] = arc.state_read %in_en
  // CHECK:     scf.if [[EN]] {
  // CHECK:       arc.state_write [[Q1]]
  // CHECK:       arc.state_write [[Q2]]
  // CHECK:     }
  // CHECK:     arc.state_write [[Q3]]
  // CHECK:   }
  // CHECK: }
  %q0 = arc.state @IdI42Arc(%a) clock %clock enable %en latency 1 {names = ["q0"]} : (i42) -> i42
  %q1 = arc.state @IdI42Arc(%q0) clock %clock enable %en reset %reset latency 1 {names = ["q1"]} : (i42) -> i42
  %q2 = arc.state @IdI42Arc(%q1) clock %clock enable %en reset %reset latency 1 {names = ["q2"]} : (i42) -> i42
  %q3 = arc.state @IdI42Arc(%q2) clock %clock reset %reset latency 1 {names = ["q3"]} : (i42) -> i42
}

// CHECK-LABEL: arc.model @BlackBox
hw.module @BlackBox(in %clock: !seq.clock, in %a: i42, out b: i42) {
  // CHECK: [[Q0:%.+]] = arc.alloc_state %arg0 {name = "q0"}
  // CHECK: [[S:%.+]] = arc.alloc_state %arg0 {name = "ext/s"}
  // CHECK: [[P:%.+]] = arc.alloc_state %arg0 {name = "ext/p"}
  // CHECK: [[Q:%.+]] = arc.alloc_state %arg0 {name = "ext/q"}
  // CHECK: [[R:%.+]] = arc.alloc_state %arg0 {name = "ext/r"}
  // CHECK: [[Q1:%.+]] = arc.alloc_state %arg0 {name = "q1"}
  // CHECK: scf.if {{%.+}} {
  // CHECK:   arc.state_write [[Q0]]
  // CHECK: }
  %0 = arc.state @IdI42Arc(%a) clock %clock latency 1 {names = ["q0"]} : (i42) -> i42
  // CHECK: [[Q0_NEW:%.+]] = arc.state_read [[Q0]]
  // CHECK: [[S_NEW:%.+]] = arc.state_read [[S]]
  // CHECK: [[TMP:%.+]] = comb.and [[Q0_NEW]], [[S_NEW]]
  // CHECK: [[Q0_NEW:%.+]] = arc.state_read [[Q0]]
  // CHECK: arc.state_write [[P]] = [[Q0_NEW]]
  // CHECK: arc.state_write [[Q]] = [[TMP]]
  %1 = comb.and %0, %3 : i42
  %2, %3 = hw.instance "ext" @BlackBoxExt(p: %0: i42, q: %1: i42) -> (r: i42, s: i42)
  // CHECK: scf.if {{%.+}} {
  // CHECK:   [[S_NEW:%.+]] = arc.state_read [[S]]
  // CHECK:   [[TMP:%.+]] = arc.call @IdI42Arc([[S_NEW]])
  // CHECK:   arc.state_write [[Q1]] = [[TMP]]
  // CHECK: }
  %4 = arc.state @IdI42Arc(%3) clock %clock latency 1 {names = ["q1"]} : (i42) -> i42
  // CHECK: [[R_NEW:%.+]] = arc.state_read [[R]]
  // CHECK: [[Q1_NEW:%.+]] = arc.state_read [[Q1]]
  // CHECK: [[TMP:%.+]] = comb.or [[R_NEW]], [[Q1_NEW]]
  // CHECK: arc.state_write %out_b = [[TMP]]
  %5 = comb.or %2, %4 : i42
  hw.output %5 : i42
}

hw.module.extern private @BlackBoxExt(in %p: i42, in %q: i42, out r: i42, out s: i42)

// CHECK-LABEL: arc.model @MemoryInputToOutput
hw.module @MemoryInputToOutput(in %clock: !seq.clock, in %a: i2, in %b: i42, out c: i42) {
  // CHECK: [[MEM:%.+]] = arc.alloc_memory
  // CHECK: scf.if {{%.+}} {
  // CHECK:   [[A:%.+]] = arc.state_read %in_a
  // CHECK:   [[B:%.+]] = arc.state_read %in_b
  // CHECK:   [[TMP:%.+]]:2 = arc.call @IdI2AndI42Arc([[A]], [[B]])
  // CHECK:   arc.memory_write [[MEM]][[[TMP]]#0], [[TMP]]#1
  // CHECK: }
  %mem = arc.memory <4 x i42, i2>
  %0 = arc.memory_read_port %mem[%a] : <4 x i42, i2>
  arc.memory_write_port %mem, @IdI2AndI42Arc(%a, %b) clock %clock latency 1 : <4 x i42, i2>, i2, i42
  // CHECK: [[A:%.+]] = arc.state_read %in_a
  // CHECK: [[TMP:%.+]] = arc.memory_read [[MEM]][[[A]]]
  // CHECK: arc.state_write %out_c = [[TMP]]
  hw.output %0 : i42
}

// CHECK-LABEL: arc.model @MemoryReadBeforeUpdate
hw.module @MemoryReadBeforeUpdate(in %clock: !seq.clock, in %a: i2, in %b: i42, in %en: i1, out c: i42) {
  // CHECK: [[Q0:%.+]] = arc.alloc_state %arg0 {name = "q0"}
  // CHECK: [[MEM:%.+]] = arc.alloc_memory
  // Port ops are ignored. Writes are lowered with `arc.memory`, reads when they
  // are used by an op.
  %0 = arc.memory_read_port %mem[%a] : <4 x i42, i2>
  arc.memory_write_port %mem, @IdI2AndI42Arc(%a, %b) clock %clock latency 1 : <4 x i42, i2>, i2, i42
  // CHECK: scf.if {{%.+}} {
  // CHECK:   [[A:%.+]] = arc.state_read %in_a
  // CHECK:   [[TMP1:%.+]] = arc.memory_read [[MEM]][[[A]]]
  // CHECK:   [[TMP2:%.+]] = arc.call @IdI42Arc([[TMP1]])
  // CHECK:   arc.state_write [[Q0]] = [[TMP2]]
  %q0 = arc.state @IdI42Arc(%0) clock %clock latency 1 {names = ["q0"]} : (i42) -> i42
  // CHECK:   [[A:%.+]] = arc.state_read %in_a
  // CHECK:   [[B:%.+]] = arc.state_read %in_b
  // CHECK:   [[TMP:%.+]]:2 = arc.call @IdI2AndI42Arc([[A]], [[B]])
  // CHECK:   arc.memory_write [[MEM]][[[TMP]]#0], [[TMP]]#1
  %mem = arc.memory <4 x i42, i2>
  // CHECK: }
  // CHECK: [[Q0_NEW:%.+]] = arc.state_read [[Q0]]
  // CHECK: arc.state_write %out_c = [[Q0_NEW]]
  hw.output %q0 : i42
}

// CHECK-LABEL: arc.model @MemoryReadAfterUpdate
hw.module @MemoryReadAfterUpdate(in %clock: !seq.clock, in %a: i2, in %b: i42, in %en: i1, out c: i42) {
  // CHECK: [[MEM:%.+]] = arc.alloc_memory
  // CHECK: [[Q0:%.+]] = arc.alloc_state %arg0 {name = "q0"}
  // Port ops are ignored. Writes are lowered with `arc.memory`, reads when they
  // are used by an op.
  %0 = arc.memory_read_port %mem[%a] : <4 x i42, i2>
  arc.memory_write_port %mem, @IdI2AndI42Arc(%a, %b) clock %clock latency 1 : <4 x i42, i2>, i2, i42
  // CHECK: [[A:%.+]] = arc.state_read %in_a
  // CHECK: [[READ_OLD:%.+]] = arc.memory_read [[MEM]][[[A]]]
  // CHECK: scf.if {{%.+}} {
  // CHECK:   [[A:%.+]] = arc.state_read %in_a
  // CHECK:   [[B:%.+]] = arc.state_read %in_b
  // CHECK:   [[TMP:%.+]]:2 = arc.call @IdI2AndI42Arc([[A]], [[B]])
  // CHECK:   arc.memory_write [[MEM]][[[TMP]]#0], [[TMP]]#1
  %mem = arc.memory <4 x i42, i2>
  // CHECK:   [[TMP:%.+]] = arc.call @IdI42Arc([[READ_OLD]])
  // CHECK:   arc.state_write [[Q0]] = [[TMP]]
  %q0 = arc.state @IdI42Arc(%0) clock %clock latency 1 {names = ["q0"]} : (i42) -> i42
  // CHECK: }
  // CHECK: [[Q0_NEW:%.+]] = arc.state_read [[Q0]]
  // CHECK: arc.state_write %out_c = [[Q0_NEW]]
  hw.output %q0 : i42
}

// CHECK-LABEL: arc.model @MemoryEnable
hw.module @MemoryEnable(in %clock: !seq.clock, in %a: i2, in %b: i42, in %en: i1) {
  // CHECK: [[MEM:%.+]] = arc.alloc_memory
  // CHECK: scf.if {{%.+}} {
  // CHECK:   [[A:%.+]] = arc.state_read %in_a
  // CHECK:   [[B:%.+]] = arc.state_read %in_b
  // CHECK:   [[EN:%.+]] = arc.state_read %in_en
  // CHECK:   [[TMP:%.+]]:3 = arc.call @IdI2AndI42AndI1Arc([[A]], [[B]], [[EN]])
  // CHECK:   scf.if [[TMP]]#2 {
  // CHECK:     arc.memory_write [[MEM]][[[TMP]]#0], [[TMP]]#1
  // CHECK:   }
  // CHECK: }
  %mem = arc.memory <4 x i42, i2>
  arc.memory_write_port %mem, @IdI2AndI42AndI1Arc(%a, %b, %en) clock %clock enable latency 1 : <4 x i42, i2>, i2, i42, i1
}

// CHECK-LABEL: arc.model @MemoryEnableAndMask
hw.module @MemoryEnableAndMask(in %clock: !seq.clock, in %a: i2, in %b: i42, in %en: i1, in %mask: i42) {
  // CHECK: [[MEM:%.+]] = arc.alloc_memory
  // CHECK: scf.if {{%.+}} {
  // CHECK:   [[A:%.+]] = arc.state_read %in_a
  // CHECK:   [[B:%.+]] = arc.state_read %in_b
  // CHECK:   [[EN:%.+]] = arc.state_read %in_en
  // CHECK:   [[MASK:%.+]] = arc.state_read %in_mask
  // CHECK:   [[TMP:%.+]]:4 = arc.call @IdI2AndI42AndI1AndI42Arc([[A]], [[B]], [[EN]], [[MASK]])
  // CHECK:   scf.if [[TMP]]#2 {
  // CHECK:     [[ALL_ONES:%.+]] = hw.constant -1
  // CHECK:     [[MASK_INV:%.+]] = comb.xor bin [[TMP]]#3, [[ALL_ONES]]
  // CHECK:     [[DATA_OLD:%.+]] = arc.memory_read [[MEM]][[[TMP]]#0]
  // CHECK:     [[MASKED_OLD:%.+]] = comb.and bin [[MASK_INV]], [[DATA_OLD]]
  // CHECK:     [[MASKED_NEW:%.+]] = comb.and bin [[TMP]]#3, [[TMP]]#1
  // CHECK:     [[DATA_NEW:%.+]] = comb.or bin [[MASKED_OLD]], [[MASKED_NEW]]
  // CHECK:     arc.memory_write [[MEM]][[[TMP]]#0], [[DATA_NEW]]
  // CHECK:   }
  // CHECK: }
  %mem = arc.memory <4 x i42, i2>
  arc.memory_write_port %mem, @IdI2AndI42AndI1AndI42Arc(%a, %b, %en, %mask) clock %clock enable mask latency 1 : <4 x i42, i2>, i2, i42, i1, i42
}

// CHECK-LABEL: arc.model @SimpleInitial
hw.module @SimpleInitial() {
  // CHECK: arc.initial {
  // CHECK:   func.call @VoidFunc() {initA}
  // CHECK:   func.call @VoidFunc() {initB}
  // CHECK: }
  // CHECK: func.call @VoidFunc() {body}
  seq.initial() {
    func.call @VoidFunc() {initA} : () -> ()
  } : () -> ()
  func.call @VoidFunc() {body} : () -> ()
  seq.initial() {
    func.call @VoidFunc() {initB} : () -> ()
  } : () -> ()
}

// CHECK-LABEL: arc.model @InitialWithDependencies
hw.module @InitialWithDependencies() {
  // CHECK:      arc.initial {
  // CHECK-NEXT:   func.call @VoidFunc() {before}
  // CHECK-NEXT:   [[A:%.+]] = func.call @RandomI42() {initA}
  // CHECK-NEXT:   [[B:%.+]] = func.call @RandomI42() {initB}
  // CHECK-NEXT:   [[TMP:%.+]] = comb.add [[A]], [[B]]
  // CHECK-NEXT:   func.call @ConsumeI42([[TMP]])
  // CHECK-NEXT:   func.call @VoidFunc() {after}
  // CHECK-NEXT: }

  seq.initial() {
    func.call @VoidFunc() {before} : () -> ()
  } : () -> ()

  // This pulls up %initA, %initB, %initC since it depends on their SSA values.
  seq.initial(%initC) {
  ^bb0(%arg0: i42):
    func.call @ConsumeI42(%arg0) : (i42) -> ()
  } : (!seq.immutable<i42>) -> ()

  seq.initial() {
    func.call @VoidFunc() {after} : () -> ()
  } : () -> ()

  // The following is pulled up.
  %initA = seq.initial() {
    %1 = func.call @RandomI42() {initA} : () -> i42
    seq.yield %1 : i42
  } : () -> (!seq.immutable<i42>)

  %initB = seq.initial() {
    %2 = func.call @RandomI42() {initB} : () -> i42
    seq.yield %2 : i42
  } : () -> (!seq.immutable<i42>)

  %initC = seq.initial(%initA, %initB) {
  ^bb0(%arg0: i42, %arg1: i42):
    %3 = comb.add %arg0, %arg1 : i42
    seq.yield %3 : i42
  } : (!seq.immutable<i42>, !seq.immutable<i42>) -> (!seq.immutable<i42>)
}

// CHECK-LABEL: arc.model @FromImmutableCast
hw.module @FromImmutableCast() {
  // CHECK: [[STORAGE:%.+]] = arc.alloc_state
  // CHECK: arc.initial {
  // CHECK:   [[TMP:%.+]] = func.call @RandomI42()
  // CHECK:   arc.state_write [[STORAGE]] = [[TMP]]
  // CHECK: }
  // CHECK: [[TMP:%.+]] = arc.state_read [[STORAGE]]
  // CHECK: func.call @ConsumeI42([[TMP]])
  func.call @ConsumeI42(%1) : (i42) -> ()
  %1 = seq.from_immutable %0 : (!seq.immutable<i42>) -> i42
  %0 = seq.initial() {
    %2 = func.call @RandomI42() : () -> (i42)
    seq.yield %2 : i42
  } : () -> (!seq.immutable<i42>)
}

// CHECK-LABEL: arc.model @Taps
hw.module @Taps() {
  // CHECK: [[STORAGE:%.+]] = arc.alloc_state
  // CHECK: [[TMP:%.+]] = func.call @RandomI42()
  // CHECK: arc.state_write [[STORAGE]] = [[TMP]]
  %0 = func.call @RandomI42() : () -> i42
  arc.tap %0 {names = ["myTap"]} : i42
}

// CHECK-LABEL: arc.model @StateInitializerUsesOtherState
hw.module @StateInitializerUsesOtherState(in %clock: !seq.clock, in %a: i42, in %b: i19) {
  // CHECK: [[Q2:%.+]] = arc.alloc_state %arg0 {name = "q2"}
  // CHECK: [[Q3:%.+]] = arc.alloc_state %arg0 {name = "q3"}
  // CHECK: [[Q0:%.+]] = arc.alloc_state %arg0 {name = "q0"}
  // CHECK: [[Q1:%.+]] = arc.alloc_state %arg0 {name = "q1"}
  // CHECK:      arc.initial {
  // CHECK-NEXT:   [[CLOCK:%.+]] = arc.state_read %in_clock
  // CHECK-NEXT:   [[CLOCK_I1:%.+]] = seq.from_clock [[CLOCK]]
  // CHECK-NEXT:   arc.state_write {{%.+}} = [[CLOCK_I1]]
  // CHECK-NEXT:   [[A:%.+]] = arc.state_read %in_a
  // CHECK-NEXT:   arc.state_write [[Q0]] = [[A]]
  // CHECK-NEXT:   [[TMP1:%.+]] = arc.state_read [[Q0]]
  // CHECK-NEXT:   [[TMP2:%.+]] = comb.xor [[TMP1]]
  // CHECK-NEXT:   arc.state_write [[Q1]] = [[TMP2]]
  // CHECK-NEXT:   [[TMP:%.+]] = arc.state_read [[Q1]]
  // CHECK-NEXT:   arc.state_write [[Q2]] = [[TMP]]
  // CHECK-NEXT:   [[TMP:%.+]] = arc.state_read %in_b
  // CHECK-NEXT:   arc.state_write [[Q3]] = [[TMP]]
  // CHECK-NEXT: }
  arc.state @RandomI42AndI19Arc() clock %clock initial (%2, %b : i42, i19) latency 1 {names = ["q2", "q3"]} : () -> (i42, i19)
  %2 = arc.state @RandomI42Arc() clock %clock initial (%1 : i42) latency 1 {names = ["q1"]} : () -> i42
  %1 = comb.xor %0 : i42
  %0 = arc.state @RandomI42Arc() clock %clock initial (%a : i42) latency 1 {names = ["q0"]} : () -> i42
}

// CHECK-LABEL: arc.model @StateInitializerUsesInitial
hw.module @StateInitializerUsesInitial(in %clock: !seq.clock) {
  // CHECK:      [[Q0:%.+]] = arc.alloc_state %arg0 {name = "q0"}
  // CHECK:      arc.initial {
  // CHECK-NEXT:   [[CLOCK:%.+]] = arc.state_read %in_clock
  // CHECK-NEXT:   [[CLOCK_I1:%.+]] = seq.from_clock [[CLOCK]]
  // CHECK-NEXT:   arc.state_write {{%.+}} = [[CLOCK_I1]]
  // CHECK-NEXT:   [[TMP1:%.+]] = hw.constant 9001
  // CHECK-NEXT:   [[TMP2:%.+]] = comb.xor [[TMP1]]
  // CHECK-NEXT:   arc.state_write [[Q0]] = [[TMP2]]
  // CHECK-NEXT: }
  %0 = seq.initial() {
    %4 = hw.constant 9001 : i42
    seq.yield %4 : i42
  } : () -> !seq.immutable<i42>
  %1 = seq.initial(%0) {
  ^bb0(%5: i42):
    %6 = comb.xor %5 : i42
    seq.yield %6 : i42
  } : (!seq.immutable<i42>) -> !seq.immutable<i42>
  %2 = seq.from_immutable %1 : (!seq.immutable<i42>) -> i42
  %3 = arc.state @RandomI42Arc() clock %clock initial (%2 : i42) latency 1 {names = ["q0"]} : () -> i42
}

// CHECK-LABEL: arc.model @SimpleFinal
hw.module @SimpleFinal() {
  // CHECK:      arc.final {
  // CHECK-NEXT:   func.call @VoidFunc() {finalA}
  // CHECK-NEXT:   func.call @VoidFunc() {finalB}
  // CHECK-NEXT: }
  // CHECK-NEXT: func.call @VoidFunc() {body}
  llhd.final {
    func.call @VoidFunc() {finalA} : () -> ()
    llhd.halt
  }
  func.call @VoidFunc() {body} : () -> ()
  llhd.final {
    func.call @VoidFunc() {finalB} : () -> ()
    llhd.halt
  }
}

// CHECK-LABEL: arc.model @FinalWithDependencies
hw.module @FinalWithDependencies() {
  // CHECK:      arc.final {
  // CHECK-NEXT:   [[TMP:%.+]] = hw.constant 9001
  // CHECK-NEXT:   func.call @ConsumeI42([[TMP]]) {finalA}
  // CHECK-NEXT:   [[TMP:%.+]] = func.call @RandomI42() {sideEffect}
  // CHECK-NEXT:   func.call @ConsumeI42([[TMP]]) {finalB}
  // CHECK-NEXT: }
  // CHECK-NEXT: func.call @VoidFunc() {body}
  // CHECK-NEXT: func.call @RandomI42() {sideEffect}
  llhd.final {
    func.call @ConsumeI42(%0) {finalA} : (i42) -> ()
    llhd.halt
  }
  func.call @VoidFunc() {body} : () -> ()
  llhd.final {
    func.call @ConsumeI42(%1) {finalB} : (i42) -> ()
    llhd.halt
  }
  %0 = hw.constant 9001 : i42
  %1 = func.call @RandomI42() {sideEffect} : () -> i42
}

// CHECK-LABEL: arc.model @FinalWithControlFlow
hw.module @FinalWithControlFlow() {
  // CHECK:      arc.final {
  // CHECK-NEXT:   scf.execute_region {
  // CHECK-NEXT:     [[TMP:%.+]] = func.call @RandomI42()
  // CHECK-NEXT:     cf.br ^[[BB:.+]]([[TMP]] : i42)
  // CHECK-NEXT:   ^[[BB]]([[TMP:%.+]]: i42)
  // CHECK-NEXT:     func.call @ConsumeI42([[TMP]])
  // CHECK-NEXT:     scf.yield
  // CHECK-NEXT:   }
  // CHECK-NEXT: }
  llhd.final {
    %0 = func.call @RandomI42() : () -> i42
    cf.br ^bb0(%0 : i42)
  ^bb0(%1: i42):
    func.call @ConsumeI42(%1) : (i42) -> ()
    llhd.halt
  }
}

// CHECK-LABEL: arc.model @UnclockedDpiCall
hw.module @UnclockedDpiCall(in %a: i42, out b: i42) {
  // CHECK: [[TMP1:%.+]] = arc.state_read %in_a
  // CHECK: [[TMP2:%.+]] = func.call @IdI42([[TMP1]])
  %0 = sim.func.dpi.call @IdI42(%a) : (i42) -> i42
  // CHECK: arc.state_write %out_b = [[TMP2]]
  hw.output %0 : i42
}

// CHECK-LABEL: arc.model @ClockedDpiCall
hw.module @ClockedDpiCall(in %clock: !seq.clock, in %a: i42, out b: i42) {
  // CHECK: [[Q0:%.+]] = arc.alloc_state %arg0 {name = "q0"}
  // CHECK: [[Q1:%.+]] = arc.alloc_state %arg0 {name = "q1"}
  // CHECK: [[Q0_OLD:%.+]] = arc.state_read [[Q0]]
  // CHECK:      scf.if {{%.+}} {
  // CHECK-NEXT:   [[TMP1:%.+]] = arc.state_read %in_a
  // CHECK-NEXT:   [[TMP2:%.+]] = func.call @IdI42([[TMP1]])
  // CHECK-NEXT:   arc.state_write [[Q0]] = [[TMP2]]
  // CHECK-NEXT:   [[TMP3:%.+]] = func.call @IdI42([[Q0_OLD]])
  // CHECK-NEXT:   arc.state_write [[Q1]] = [[TMP3]]
  // CHECK-NEXT: }
  %0 = sim.func.dpi.call @IdI42(%a) clock %clock {names = ["q0"]} : (i42) -> i42
  %1 = sim.func.dpi.call @IdI42(%0) clock %clock {names = ["q1"]} : (i42) -> i42
  // CHECK-NEXT: [[TMP:%.+]] = arc.state_read [[Q1]]
  // CHECK-NEXT: arc.state_write %out_b = [[TMP]]
  hw.output %1 : i42
}

// CHECK-LABEL: arc.model @OpsWithRegions
hw.module @OpsWithRegions(in %clock: !seq.clock, in %a: i42, in %b: i1, out c: i42) {
  // CHECK: [[Q0:%.+]] = arc.alloc_state %arg0 {name = "q0"}
  %0 = scf.if %b -> (i42) {
    scf.yield %a : i42
  } else {
    scf.yield %1 : i42
  }
  // CHECK: [[A:%.+]] = arc.state_read %in_a
  // CHECK: [[Q0_OLD:%.+]] = arc.state_read [[Q0]]
  // CHECK: [[B:%.+]] = arc.state_read %in_b
  // CHECK: [[IF_OLD:%.+]] = scf.if [[B]] -> (i42) {
  // CHECK:   scf.yield [[A]]
  // CHECK: } else {
  // CHECK:   scf.yield [[Q0_OLD]]
  // CHECK: }
  // CHECK: scf.if {{%.+}} {
  // CHECK:   [[TMP:%.+]] = arc.call @IdI42Arc([[IF_OLD]])
  // CHECK:   arc.state_write [[Q0]] = [[TMP]]
  // CHECK: }
  %1 = arc.state @IdI42Arc(%0) clock %clock latency 1 {names = ["q0"]} : (i42) -> i42
  // CHECK: [[A:%.+]] = arc.state_read %in_a
  // CHECK: [[Q0_NEW:%.+]] = arc.state_read [[Q0]]
  // CHECK: [[B:%.+]] = arc.state_read %in_b
  // CHECK: [[IF_NEW:%.+]] = scf.if [[B]] -> (i42) {
  // CHECK:   scf.yield [[A]]
  // CHECK: } else {
  // CHECK:   scf.yield [[Q0_NEW]]
  // CHECK: }
  // CHECK: arc.state_write %out_c = [[IF_NEW]]
  hw.output %0 : i42
}

// CHECK-LABEL: arc.model @Triggered
hw.module @Triggered(in %clock: i1, in %a: i42) {
  // CHECK: [[IN_CLOCK:%.+]] = arc.root_input "clock"
  // CHECK: [[IN_A:%.+]] = arc.root_input "a"
  // CHECK: arc.initial {
  // CHECK: }
  // CHECK-DAG: [[A:%.+]] = arc.state_read [[IN_A]]
  // CHECK-DAG: [[CLOCK:%.+]] = arc.state_read [[IN_CLOCK]]
  // CHECK: [[OLD_CLOCK:%.+]] = arc.state_read
  // CHECK: arc.state_write
  // CHECK: [[EDGE:%.+]] = comb.xor [[OLD_CLOCK]], [[CLOCK]]
  // CHECK: [[POSEDGE:%.+]] = comb.and [[EDGE]], [[CLOCK]]
  // CHECK: scf.if [[POSEDGE]] {
  // CHECK:   func.call @ConsumeI42([[A]])
  // CHECK: }
  hw.triggered posedge %clock(%a) : i42 {
  ^bb0(%arg: i42):
    func.call @ConsumeI42(%arg) : (i42) -> ()
  }
}

// Regression check on worklist producing false positive comb loop errors.
// CHECK-LABEL: @CombLoopRegression
hw.module @CombLoopRegression(in %clk: !seq.clock) {
  %0 = arc.state @CombLoopRegressionArc1(%3, %3) clock %clk latency 1 : (i1, i1) -> i1
  %1, %2 = arc.call @CombLoopRegressionArc2(%0) : (i1) -> (i1, i1)
  %3 = arc.call @CombLoopRegressionArc1(%1, %2) : (i1, i1) -> i1
}
arc.define @CombLoopRegressionArc1(%arg0: i1, %arg1: i1) -> i1 {
  arc.output %arg0 : i1
}
arc.define @CombLoopRegressionArc2(%arg0: i1) -> (i1, i1) {
  arc.output %arg0, %arg0 : i1, i1
}

// Regression check for invalid memory port lowering errors.
// CHECK-LABEL: arc.model @MemoryPortRegression
hw.module private @MemoryPortRegression(in %clock: !seq.clock, in %reset: i1, in %in: i3, out x: i3) {
  %0 = arc.memory <2 x i3, i1>
  %1 = arc.memory_read_port %0[%3] : <2 x i3, i1>
  arc.memory_write_port %0, @MemoryPortRegressionArc1(%3, %in) clock %clock latency 1 : <2 x i3, i1>, i1, i3
  %3 = arc.state @MemoryPortRegressionArc2(%reset) clock %clock latency 1 : (i1) -> i1
  %4 = arc.call @MemoryPortRegressionArc3(%1) : (i3) -> i3
  hw.output %4 : i3
}
arc.define @MemoryPortRegressionArc1(%arg0: i1, %arg1: i3) -> (i1, i3) {
  arc.output %arg0, %arg1 : i1, i3
}
arc.define @MemoryPortRegressionArc2(%arg0: i1) -> i1 {
  arc.output %arg0 : i1
}
arc.define @MemoryPortRegressionArc3(%arg0: i3) -> i3 {
  arc.output %arg0 : i3
}

// CHECK-LABEL: arc.model @TestSimToArcTerminateSuccess
// CHECK-SAME: io !hw.modty<input clock : !seq.clock, input cond : i1>
hw.module @TestSimToArcTerminateSuccess(in %clock: !seq.clock, in %cond: i1) {
  // CHECK: %[[CTX:.+]] = arc.as_context %arg0 : !arc.storage
  // CHECK: %[[IN_CLK:.*]] = arc.root_input "clock"
  // CHECK: %[[IN_COND:.*]] = arc.root_input "cond"
  // CHECK: %[[LAST_CLK_PTR:.*]] = arc.alloc_state %arg0
  // CHECK: arc.initial {
  // CHECK: }

  // CHECK: %[[CLK_VAL:.*]] = arc.state_read %[[IN_CLK]] : <!seq.clock>
  // CHECK: %[[CURR_CLK:.*]] = seq.from_clock %[[CLK_VAL]]

  // CHECK: %[[LAST_CLK_VAL:.*]] = arc.state_read %[[LAST_CLK_PTR]] : <i1>
  // CHECK: arc.state_write %[[LAST_CLK_PTR]] = %[[CURR_CLK]] : <i1>

  // CHECK: %[[EDGE_XOR:.*]] = comb.xor %[[LAST_CLK_VAL]], %[[CURR_CLK]] : i1
  // CHECK: %[[POSEDGE:.*]] = comb.and %[[EDGE_XOR]], %[[CURR_CLK]] : i1

  // CHECK: scf.if %[[POSEDGE]] {
  // CHECK:   %[[COND_VAL:.*]] = arc.state_read %[[IN_COND]] : <i1>
  // CHECK:   scf.if %[[COND_VAL]] {
  // CHECK:     arc.terminate %[[CTX]], true
  // CHECK:   }
  // CHECK: }
  
  sim.clocked_terminate %clock, %cond, success, verbose
}

// CHECK-LABEL: arc.model @TestSimToArcTerminateFailure
// CHECK-SAME: io !hw.modty<input clock : !seq.clock, input cond : i1>
hw.module @TestSimToArcTerminateFailure(in %clock: !seq.clock, in %cond: i1) {
  // CHECK: [[CTX:%.+]] = arc.as_context %arg0 : !arc.storage
  // CHECK: %[[IN_CLK:.*]] = arc.root_input "clock"
  // CHECK: %[[IN_COND:.*]] = arc.root_input "cond"
  // CHECK: %[[LAST_CLK_PTR:.*]] = arc.alloc_state %arg0
  // CHECK: arc.initial {
  // CHECK: }

  // CHECK: %[[CLK_VAL:.*]] = arc.state_read %[[IN_CLK]] : <!seq.clock>
  // CHECK: %[[CURR_CLK:.*]] = seq.from_clock %[[CLK_VAL]]

  // CHECK: %[[LAST_CLK_VAL:.*]] = arc.state_read %[[LAST_CLK_PTR]] : <i1>
  // CHECK: arc.state_write %[[LAST_CLK_PTR]] = %[[CURR_CLK]] : <i1>

  // CHECK: %[[EDGE_XOR:.*]] = comb.xor %[[LAST_CLK_VAL]], %[[CURR_CLK]] : i1
  // CHECK: %[[POSEDGE:.*]] = comb.and %[[EDGE_XOR]], %[[CURR_CLK]] : i1

  // CHECK: scf.if %[[POSEDGE]] {
  // CHECK:   %[[COND_VAL:.*]] = arc.state_read %[[IN_COND]] : <i1>
  // CHECK:   scf.if %[[COND_VAL]] {
  // CHECK:     arc.terminate [[CTX]], false
  // CHECK:   }
  // CHECK: }
  
  sim.clocked_terminate %clock, %cond, failure, verbose
}

// Clocks and conditions that are not module inputs are lowered on demand.
// CHECK-LABEL: arc.model @TestSimToArcTerminateDerivedClock
hw.module @TestSimToArcTerminateDerivedClock(in %a: i1, in %b: i1, in %c: i1) {
  // CHECK: comb.and
  // CHECK: [[COND:%.+]] = comb.xor
  // CHECK: scf.if
  // CHECK:   scf.if [[COND]] {
  // CHECK:     arc.terminate {{%.+}}, true
  %0 = comb.and %a, %b : i1
  %clock = seq.to_clock %0
  %cond = comb.xor %a, %c : i1
  sim.clocked_terminate %clock, %cond, success, quiet
}

// CHECK-LABEL: arc.model @CoroutineSensitiveInstance
hw.module @CoroutineSensitiveInstance(in %in: i42, out o: i42) {
  // CHECK: [[CTX:%.+]] = arc.as_context %arg0 : !arc.storage
  // CHECK: [[ACTIVE:%.+]] = arc.alloc_state %arg0 : (!arc.storage) -> !arc.state<i1>
  // CHECK: [[PC:%.+]] = arc.alloc_state %arg0 : (!arc.storage) -> !arc.state<!arc.coroutine_pc<@DummyCoroutine>>
  // CHECK: [[STATE:%.+]] = arc.alloc_state %arg0 : (!arc.storage) -> !arc.state<!arc.coroutine_state<@DummyCoroutine>>
  // CHECK: [[WAKEUP:%.+]] = arc.alloc_state %arg0 : (!arc.storage) -> !arc.state<i64>
  // CHECK: [[RESULT:%.+]] = arc.alloc_state %arg0 : (!arc.storage) -> !arc.state<i42>
  // CHECK: [[MASK:%.+]] = arc.alloc_state %arg0 : (!arc.storage) -> !arc.state<i1>
  // CHECK: [[PREV:%.+]] = arc.alloc_state %arg0 : (!arc.storage) -> !arc.state<i42>

  // The active change flag is cleared and the result read at the beginning of
  // the evaluation.
  // CHECK: [[FALSE:%.+]] = hw.constant false
  // CHECK: arc.state_write [[ACTIVE]] = [[FALSE]] : <i1>
  // CHECK: [[OUT:%.+]] = arc.state_read [[RESULT]] : <i42>

  // CHECK: [[ARG:%.+]] = arc.state_read %in_in : <i42>
  // CHECK: [[MASKVAL:%.+]] = arc.state_read [[MASK]] : <i1>
  // CHECK: [[PREVVAL:%.+]] = arc.state_read [[PREV]] : <i42>
  // CHECK: arc.state_write [[PREV]] = [[ARG]] : <i42>
  // CHECK: [[CHANGED:%.+]] = comb.icmp ne [[ARG]], [[PREVVAL]] : i42
  // CHECK: [[BIT:%.+]] = comb.extract [[MASKVAL]] from 0 : (i1) -> i1
  // CHECK: [[MASKED:%.+]] = comb.and [[CHANGED]], [[BIT]] : i1
  // CHECK: [[ANYCHANGE:%.+]] = comb.or {{%.+}}, [[MASKED]] : i1
  // CHECK: [[NOW:%.+]] = arc.current_time [[CTX]]
  // CHECK: [[WK:%.+]] = arc.state_read [[WAKEUP]] : <i64>
  // CHECK: [[TIMEREADY:%.+]] = comb.icmp uge [[NOW]], [[WK]] : i64
  // CHECK: [[READY:%.+]] = comb.or [[TIMEREADY]], [[ANYCHANGE]] : i1
  // CHECK: scf.if [[READY]] {
  // CHECK:   [[OLDSTATE:%.+]] = arc.state_read [[STATE]] : <!arc.coroutine_state<@DummyCoroutine>>
  // CHECK:   [[OLDPC:%.+]] = arc.state_read [[PC]] : <!arc.coroutine_pc<@DummyCoroutine>>
  // CHECK:   [[RS:%.+]], [[RPC:%.+]], [[RES:%.+]]:3 = arc.coroutine.call @DummyCoroutine([[OLDSTATE]], [[OLDPC]], [[ARG]])
  // CHECK:   [[ISHALT:%.+]] = arc.coroutine.pc_is_halt [[RPC]]
  // CHECK:   [[ISRET:%.+]] = arc.coroutine.pc_is_return [[RPC]]
  // CHECK:   [[DONE:%.+]] = comb.or [[ISHALT]], [[ISRET]] : i1
  // CHECK:   [[NEVER:%.+]] = hw.constant -1 : i64
  // CHECK:   [[WKEFF:%.+]] = comb.mux [[DONE]], [[NEVER]], [[RES]]#2 : i64
  // CHECK:   arc.state_write [[STATE]] = [[RS]] : <!arc.coroutine_state<@DummyCoroutine>>
  // CHECK:   arc.state_write [[PC]] = [[RPC]] : <!arc.coroutine_pc<@DummyCoroutine>>
  // CHECK:   arc.state_write [[WAKEUP]] = [[WKEFF]] : <i64>
  // CHECK:   arc.state_write [[MASK]] = [[RES]]#1 : <i1>
  // CHECK:   [[OLDRES:%.+]] = arc.state_read [[RESULT]] : <i42>
  // CHECK:   arc.state_write [[RESULT]] = [[RES]]#0 : <i42>
  // CHECK:   [[RESCHANGED:%.+]] = comb.icmp ne [[OLDRES]], [[RES]]#0 : i42
  // CHECK:   scf.if [[RESCHANGED]] {
  // CHECK:     arc.set_next_wakeup
  // CHECK:     [[TRUE:%.+]] = hw.constant true
  // CHECK:     arc.state_write [[ACTIVE]] = [[TRUE]] : <i1>
  // CHECK:   }
  // CHECK: }

  // CHECK: [[CUR:%.+]] = arc.state_read [[WAKEUP]] : <i64>
  // CHECK: [[NEXT:%.+]] = arc.get_next_wakeup [[CTX]]
  // CHECK: [[MIN:%.+]] = arith.minui [[CUR]], [[NEXT]] : i64
  // CHECK: arc.set_next_wakeup [[CTX]], [[MIN]]
  %0 = arc.coroutine.instance @DummyCoroutine(%in) sensitive [true] : (i42) -> i42

  // CHECK: func.call @ConsumeI42([[OUT]])
  func.call @ConsumeI42(%0) : (i42) -> ()

  // CHECK: arc.state_write %out_o = [[OUT]] : <i42>
  hw.output %0 : i42
}

// CHECK-LABEL: arc.model @CoroutineInsensitiveInstance
hw.module @CoroutineInsensitiveInstance(in %in: i42, out o: i42) {
  // Allocate i42 result but not previous value
  // CHECK:     arc.alloc_state %arg0 : (!arc.storage) -> !arc.state<i42>
  // CHECK-NOT: arc.alloc_state %arg0 : (!arc.storage) -> !arc.state<i42>

  // CHECK: [[FALSE:%.+]] = hw.constant false
  // CHECK: arc.state_write {{%.+}} = [[FALSE]]
  // CHECK: [[NOTCHANGED:%.+]] = hw.constant false
  // CHECK: [[READY:%.+]] = comb.or %{{.+}}, [[NOTCHANGED]] : i1
  // CHECK: scf.if [[READY]] {
  // CHECK:   arc.coroutine.call @DummyCoroutine
  // CHECK: }

  %0 = arc.coroutine.instance @DummyCoroutine(%in) sensitive [false] : (i42) -> i42

  func.call @ConsumeI42(%0) : (i42) -> ()
  hw.output %0 : i42
}

arc.coroutine.define @DummyCoroutine(%arg: i42) -> (i42, i1, i64) {
  %false = hw.constant 0 : i1
  %never = hw.constant -1 : i64
  arc.coroutine.halt %arg, %false, %never : i42, i1, i64
}

func.func private @ConsumeI8(i8)

// Signals are allocated as states and initialized in the initial phase. Probes
// read the state. Drives are deferred to the end of the model, are executed
// when their operands change, and request a re-evaluation in the same time
// step if they change the signal's value. Delayed drives update shadow storage
// which is applied once its time is due.
// CHECK-LABEL: arc.model @Signals
hw.module @Signals(in %en: i1, in %v: i4, in %idx: i3) {
  // CHECK: [[CTX:%.+]] = arc.as_context %arg0
  // CHECK: [[ACTIVE:%.+]] = arc.alloc_state %arg0 : (!arc.storage) -> !arc.state<i1>
  // CHECK: [[S:%.+]] = arc.alloc_state %arg0 : (!arc.storage) -> !arc.state<i8>
  // CHECK: [[SEEN:%.+]] = arc.alloc_state %arg0 : (!arc.storage) -> !arc.state<i1>
  // CHECK: [[PREVV:%.+]] = arc.alloc_state %arg0 : (!arc.storage) -> !arc.state<i8>
  // CHECK: [[PREVEN:%.+]] = arc.alloc_state %arg0 : (!arc.storage) -> !arc.state<i1>
  // CHECK: arc.initial {
  // CHECK:   [[C42:%.+]] = hw.constant 42 : i8
  // CHECK:   arc.state_write [[S]] = [[C42]] : <i8>
  // CHECK: }
  %c42 = hw.constant 42 : i8
  %s = llhd.sig %c42 : <i8>

  // CHECK: [[P:%.+]] = arc.state_read [[S]] : <i8>
  // CHECK: func.call @ConsumeI8([[P]])
  %p = llhd.prb %s : i8
  func.call @ConsumeI8(%p) : (i8) -> ()

  // Immediate drive with enable, executed on the first evaluation and whenever
  // its value or enable change.
  // CHECK: [[EN:%.+]] = arc.state_read %in_en
  // CHECK: [[WASSEEN:%.+]] = arc.state_read [[SEEN]] : <i1>
  // CHECK: [[FIRST:%.+]] = comb.xor [[WASSEEN]], {{%.+}} : i1
  // CHECK: arc.state_write [[SEEN]] = {{%.+}} : <i1>
  // CHECK: [[OLDV:%.+]] = arc.state_read [[PREVV]] : <i8>
  // CHECK: arc.state_write [[PREVV]] = [[P]] : <i8>
  // CHECK: [[VCHANGED:%.+]] = comb.icmp ne [[P]], [[OLDV]] : i8
  // CHECK: [[C1:%.+]] = comb.or [[FIRST]], [[VCHANGED]] : i1
  // CHECK: [[OLDEN:%.+]] = arc.state_read [[PREVEN]] : <i1>
  // CHECK: arc.state_write [[PREVEN]] = [[EN]] : <i1>
  // CHECK: [[ENCHANGED:%.+]] = comb.icmp ne [[EN]], [[OLDEN]] : i1
  // CHECK: [[C2:%.+]] = comb.or [[C1]], [[ENCHANGED]] : i1
  // CHECK: scf.if [[C2]] {
  // CHECK: scf.if [[EN]] {
  // CHECK:   [[OLD:%.+]] = arc.state_read [[S]] : <i8>
  // CHECK:   arc.state_write [[S]] = [[P]] : <i8>
  // CHECK:   [[CHANGED:%.+]] = comb.icmp ne [[OLD]], [[P]] : i8
  // CHECK:   scf.if [[CHANGED]] {
  // CHECK:     [[NOW:%.+]] = arc.current_time [[CTX]]
  // CHECK:     [[NW:%.+]] = arc.get_next_wakeup [[CTX]]
  // CHECK:     [[MIN:%.+]] = arith.minui [[NW]], [[NOW]] : i64
  // CHECK:     arc.set_next_wakeup [[CTX]], [[MIN]]
  // CHECK:     [[TRUE:%.+]] = hw.constant true
  // CHECK:     arc.state_write [[ACTIVE]] = [[TRUE]] : <i1>
  // CHECK:   }
  // CHECK: }
  // CHECK: }
  llhd.assign %s, %p if %en : i8

  // Delayed drive of a part of the signal.
  // CHECK: [[IDX:%.+]] = arc.state_read %in_idx
  // CHECK: [[V:%.+]] = arc.state_read %in_v
  // CHECK: scf.if {{%.+}} {
  // CHECK: [[DELAY:%.+]] = hw.constant 0 : i64
  // CHECK: [[OLDNEXT:%.+]] = arc.state_read [[NEXT:%[0-9]+]] : <i8>
  // CHECK: [[NEWNEXT:%.+]] = comb.or
  // CHECK: arc.state_write [[NEXT]] = [[NEWNEXT]] : <i8>
  // CHECK: [[PARTMASK:%.+]] = comb.or
  // CHECK: [[OLDMASK:%.+]] = arc.state_read [[MASK:%[0-9]+]] : <i8>
  // CHECK: [[NEWMASK:%.+]] = comb.or [[OLDMASK]], [[PARTMASK]] : i8
  // CHECK: arc.state_write [[MASK]] = [[NEWMASK]] : <i8>
  // CHECK: [[NOW:%.+]] = arc.current_time [[CTX]]
  // CHECK: [[DUE:%.+]] = comb.add [[NOW]], [[DELAY]] : i64
  // CHECK: arc.state_write [[TIME:%[0-9]+]] = [[DUE]] : <i64>
  %part = llhd.sig.extract %s from %idx : <i8> -> <i4>
  %delta = llhd.constant_time <0ns, 1d>
  llhd.drv %part, %v after %delta : i4

  // Pending updates are applied at the end of the model.
  // CHECK: [[M:%.+]] = arc.state_read [[MASK]] : <i8>
  // CHECK: [[ZERO:%.+]] = hw.constant 0 : i8
  // CHECK: [[PENDING:%.+]] = comb.icmp ne [[M]], [[ZERO]] : i8
  // CHECK: scf.if [[PENDING]] {
  // CHECK:   [[NOW:%.+]] = arc.current_time [[CTX]]
  // CHECK:   [[T:%.+]] = arc.state_read [[TIME]] : <i64>
  // CHECK:   [[ISDUE:%.+]] = comb.icmp uge [[NOW]], [[T]] : i64
  // CHECK:   scf.if [[ISDUE]] {
  // CHECK:     [[ACT:%.+]] = arc.state_read [[ACTIVE]] : <i1>
  // CHECK:     [[NOACT:%.+]] = comb.xor [[ACT]], {{%.+}} : i1
  // CHECK:     scf.if [[NOACT]] {
  // CHECK:     [[CUR:%.+]] = arc.state_read [[S]] : <i8>
  // CHECK:     [[NV:%.+]] = arc.state_read [[NEXT]] : <i8>
  // CHECK:     [[ONES:%.+]] = hw.constant -1 : i8
  // CHECK:     [[INV:%.+]] = comb.xor [[M]], [[ONES]] : i8
  // CHECK:     [[KEPT:%.+]] = comb.and [[CUR]], [[INV]] : i8
  // CHECK:     [[NEWBITS:%.+]] = comb.and [[NV]], [[M]] : i8
  // CHECK:     [[UPD:%.+]] = comb.or [[KEPT]], [[NEWBITS]] : i8
  // CHECK:     arc.state_write [[S]] = [[UPD]] : <i8>
  // CHECK:     arc.state_write [[MASK]] = [[ZERO]] : <i8>
  // CHECK:     [[CHG:%.+]] = comb.icmp ne [[CUR]], [[UPD]] : i8
  // CHECK:     scf.if [[CHG]] {
  // CHECK:       arc.set_next_wakeup
  // CHECK:     }
  // CHECK:   } else {
  // CHECK:     [[NW:%.+]] = arc.get_next_wakeup [[CTX]]
  // CHECK:     [[MIN:%.+]] = arith.minui [[NW]], [[T]] : i64
  // CHECK:     arc.set_next_wakeup [[CTX]], [[MIN]]
  // CHECK:   }
  // CHECK: }
  hw.output
}

// Probes and drives of aggregate signals operate on the entire signal value.
// CHECK-LABEL: arc.model @AggregateSignals
hw.module @AggregateSignals(in %idx: i1, in %v: i8, out o: i8) {
  // CHECK: [[S:%.+]] = arc.alloc_state %arg0 : (!arc.storage) -> !arc.state<!hw.struct<a: !hw.array<2xi8>>>
  %s = llhd.sig : <!hw.struct<a: !hw.array<2xi8>>>
  %a = llhd.sig.struct_extract %s["a"] : <!hw.struct<a: !hw.array<2xi8>>>
  %e = llhd.sig.array_get %a[%idx] : <!hw.array<2xi8>>
  // CHECK: [[SV:%.+]] = arc.state_read [[S]]
  // CHECK: [[IDX:%.+]] = arc.state_read %in_idx
  // CHECK: [[AV:%.+]] = hw.struct_extract [[SV]]["a"]
  // CHECK: [[EV:%.+]] = hw.array_get [[AV]][[[IDX]]]
  %p = llhd.prb %e : i8
  // CHECK: [[IDX2:%.+]] = arc.state_read %in_idx
  // CHECK: [[V:%.+]] = arc.state_read %in_v
  // CHECK: [[OLD:%.+]] = arc.state_read [[S]]
  // CHECK: [[OLDA:%.+]] = hw.struct_extract [[OLD]]["a"]
  // CHECK: [[OLDE:%.+]] = hw.array_get [[OLDA]][[[IDX2]]]
  // CHECK: [[OLDA2:%.+]] = hw.struct_extract [[OLD]]["a"]
  // CHECK: [[NEWA:%.+]] = hw.array_inject [[OLDA2]][[[IDX2]]], [[V]] :
  // CHECK: [[NEW:%.+]] = hw.struct_inject [[OLD]]["a"], [[NEWA]]
  // CHECK: arc.state_write [[S]] = [[NEW]]
  // CHECK: comb.icmp ne [[OLDE]], [[V]] : i8
  llhd.assign %e, %v : i8
  hw.output %p : i8
}

// Signal references passed to coroutines are expanded into the states holding
// the signal's value and shadow storage. Probes and drives of the signal in the
// coroutine body are lowered to accesses of these states. Changes of the
// signal's value are detected through its value state.
// CHECK-LABEL: arc.coroutine.define @SignalCoroutine
// CHECK-SAME: ([[V:%.+]]: !arc.state<i8>, [[NEXT:%.+]]: !arc.state<i8>, [[MASK:%.+]]: !arc.state<i8>, [[TIME:%.+]]: !arc.state<i64>, [[EN:%.+]]: i1) -> (i2, i64)
// CHECK:   [[CTX:%.+]] = arc.inferred_context
// CHECK:   [[P:%.+]] = arc.state_read [[V]] : <i8>
// CHECK:   arc.coroutine.yield ({{%.+}}, {{%.+}} : i2, i64), ^[[BB1:.+]]
// CHECK: ^[[BB1]]({{%.+}}: !arc.state<i8>, {{%.+}}: !arc.state<i8>, {{%.+}}: !arc.state<i8>, {{%.+}}: !arc.state<i64>, {{%.+}}: i1):
// CHECK:   arc.state_write [[V]]
// CHECK:   scf.if
// CHECK:     arc.current_time [[CTX]]
// CHECK:     arc.set_next_wakeup [[CTX]]
// CHECK:   arc.state_write [[NEXT]]
// CHECK:   arc.state_write [[MASK]]
// CHECK:   arc.state_write [[TIME]]
// CHECK:   arc.coroutine.halt
arc.coroutine.define @SignalCoroutine(%s: !llhd.ref<i8>, %en: i1) -> (i2, i64) {
  %ctx = arc.inferred_context
  %p = llhd.prb %s : i8
  %mask = hw.constant 1 : i2
  %never = hw.constant -1 : i64
  arc.coroutine.yield (%mask, %never : i2, i64), ^bb1
^bb1(%s1: !llhd.ref<i8>, %en1: i1):
  %c1_i8 = hw.constant 1 : i8
  %n = comb.add %p, %c1_i8 : i8
  llhd.assign %s, %n : i8
  %delta = llhd.constant_time <0ns, 1d>
  llhd.drv %s, %p after %delta if %en1 : i8
  %nomask = hw.constant 0 : i2
  arc.coroutine.halt %nomask, %never : i2, i64
}

// CHECK-LABEL: arc.model @SignalCoroutineInstance
hw.module @SignalCoroutineInstance(in %en: i1) {
  // CHECK: [[V:%.+]] = arc.alloc_state %arg0 : (!arc.storage) -> !arc.state<i8>
  // CHECK: [[NEXT:%.+]] = arc.alloc_state %arg0 : (!arc.storage) -> !arc.state<i8>
  // CHECK: [[MASK:%.+]] = arc.alloc_state %arg0 : (!arc.storage) -> !arc.state<i8>
  // CHECK: [[TIME:%.+]] = arc.alloc_state %arg0 : (!arc.storage) -> !arc.state<i64>
  // CHECK: [[PREV:%.+]] = arc.alloc_state %arg0 : (!arc.storage) -> !arc.state<i8>
  // CHECK: [[CUR:%.+]] = arc.state_read [[V]] : <i8>
  // CHECK: [[EN:%.+]] = arc.state_read %in_en
  // CHECK: [[OLD:%.+]] = arc.state_read [[PREV]] : <i8>
  // CHECK: arc.state_write [[PREV]] = [[CUR]] : <i8>
  // CHECK: comb.icmp ne [[CUR]], [[OLD]] : i8
  // CHECK: arc.coroutine.call @SignalCoroutine({{%.+}}, {{%.+}}, [[V]], [[NEXT]], [[MASK]], [[TIME]], [[EN]])
  %c0_i8 = hw.constant 0 : i8
  %s = llhd.sig %c0_i8 : <i8>
  arc.coroutine.instance @SignalCoroutine(%s, %en) sensitive [true, false] : (!llhd.ref<i8>, i1) -> ()
  hw.output
}

// Taps of signals are lowered after all drives of signals, such that they
// observe the final value of the signal in the evaluation.
// CHECK-LABEL: arc.model @SignalTaps
hw.module @SignalTaps(in %v: i8) {
  // CHECK-DAG: [[S:%.+]] = arc.alloc_state %arg0 : (!arc.storage) -> !arc.state<i8>
  // CHECK-DAG: [[TAP:%.+]] = arc.alloc_state %arg0 tap {names = ["s"]} : (!arc.storage) -> !arc.state<i8>
  // The signal starts out with its continuously assigned value.
  // CHECK:      arc.initial {
  // CHECK-NEXT:   [[INIT:%.+]] = arc.state_read %in_v : <i8>
  // CHECK-NEXT:   arc.state_write [[S]] = [[INIT]] : <i8>
  // CHECK-NEXT: }
  // CHECK: [[V:%.+]] = arc.state_read %in_v : <i8>
  // CHECK: arc.state_write [[S]] = [[V]] : <i8>
  // CHECK: [[P:%.+]] = arc.state_read [[S]] : <i8>
  // CHECK: arc.state_write [[TAP]] = [[P]] : <i8>
  %c0_i8 = hw.constant 0 : i8
  %s = llhd.sig %c0_i8 : <i8>
  %p = llhd.prb %s : i8
  arc.tap %p {names = ["s"]} : i8
  llhd.assign %s, %v : i8
  hw.output
}

// Assignments of constants are applied as the initial value of the signal,
// rather than in the first evaluation. Otherwise, they would overwrite the value
// assigned by a coroutine in the first evaluation.
// CHECK-LABEL: arc.model @ConstantAssignAndCoroutine
hw.module @ConstantAssignAndCoroutine(in %en: i1) {
  // CHECK:      [[V:%.+]] = arc.alloc_state %arg0 : (!arc.storage) -> !arc.state<i8>
  // CHECK:      arc.initial {
  // CHECK-NEXT:   [[C42:%.+]] = hw.constant 42 : i8
  // CHECK-NEXT:   arc.state_write [[V]] = [[C42]] : <i8>
  // CHECK-NEXT: }
  // CHECK-NOT:  arc.state_write [[V]] =
  // CHECK:      arc.coroutine.call @SignalCoroutine({{%.+}}, {{%.+}}, [[V]],
  %c0_i8 = hw.constant 0 : i8
  %c42_i8 = hw.constant 42 : i8
  %s = llhd.sig %c0_i8 : <i8>
  llhd.assign %s, %c42_i8 : i8
  arc.coroutine.instance @SignalCoroutine(%s, %en) sensitive [true, false] : (!llhd.ref<i8>, i1) -> ()
  hw.output
}

// Coroutine instances may use their own results. The results are read from
// their slots without ordering constraints, and a change of the results
// requests a re-evaluation of the model in the same time step.
// CHECK-LABEL: arc.model @CoroutineSelfFeedback
hw.module @CoroutineSelfFeedback(out o: i4) {
  // CHECK: [[CTX:%.+]] = arc.as_context %arg0
  // CHECK: [[RESULT:%.+]] = arc.alloc_state %arg0 : (!arc.storage) -> !arc.state<i4>
  // CHECK: [[ARG:%.+]] = arc.state_read [[RESULT]] : <i4>
  // CHECK: scf.if
  // CHECK:   {{%.+}}, {{%.+}}, [[RES:%.+]]:3 = arc.coroutine.call @SelfFeedbackCoroutine({{%.+}}, {{%.+}}, [[ARG]])
  // CHECK:   [[OLD:%.+]] = arc.state_read [[RESULT]] : <i4>
  // CHECK:   arc.state_write [[RESULT]] = [[RES]]#0 : <i4>
  // CHECK:   [[CHANGED:%.+]] = comb.icmp ne [[OLD]], [[RES]]#0 : i4
  // CHECK:   scf.if [[CHANGED]] {
  // CHECK:     [[NOW:%.+]] = arc.current_time [[CTX]]
  // CHECK:     arc.set_next_wakeup [[CTX]]
  // CHECK:   }
  // CHECK: }
  %0 = arc.coroutine.instance @SelfFeedbackCoroutine(%0) sensitive [true] : (i4) -> i4
  hw.output %0 : i4
}

arc.coroutine.define @SelfFeedbackCoroutine(%arg0: i4) -> (i4, i1, i64) {
  %mask = hw.constant 1 : i1
  %never = hw.constant -1 : i64
  arc.coroutine.halt %arg0, %mask, %never : i4, i1, i64
}

// Coroutines sample their arguments before states are updated by a clock edge
// in the same evaluation, like processes in SystemVerilog execute before
// nonblocking assignments take effect. If an argument the coroutine is
// sensitive to changes by the end of the evaluation, another evaluation in the
// same time step is requested.
// CHECK-LABEL: arc.model @CoroutineSamplesOldState
hw.module @CoroutineSamplesOldState(in %clk: !seq.clock, in %d: i8) {
  // CHECK: [[CTX:%.+]] = arc.as_context %arg0
  // CHECK: [[Q:%.+]] = arc.alloc_state %arg0 : (!arc.storage) -> !arc.state<i8>
  // CHECK: [[OLDQ:%.+]] = arc.state_read [[Q]] : <i8>
  // CHECK: scf.if {{%.+}} {
  // CHECK-NOT: arc.set_next_wakeup
  // CHECK:   arc.state_write [[Q]] = {{%.+}} : <i8>
  // CHECK-NEXT: }
  // CHECK: arc.coroutine.call @ObserveCoroutine({{%.+}}, {{%.+}}, [[OLDQ]])
  // CHECK: [[NEWQ:%.+]] = arc.state_read [[Q]] : <i8>
  // CHECK: [[CHANGED:%.+]] = comb.icmp ne [[OLDQ]], [[NEWQ]]
  // CHECK: scf.if [[CHANGED]] {
  // CHECK:   arc.current_time [[CTX]]
  // CHECK:   arc.set_next_wakeup [[CTX]]
  // CHECK: }
  %q = arc.state @IdentityArc8(%d) clock %clk latency 1 : (i8) -> i8
  arc.coroutine.instance @ObserveCoroutine(%q) sensitive [true] : (i8) -> ()
  hw.output
}
arc.define @IdentityArc8(%arg0: i8) -> i8 {
  arc.output %arg0 : i8
}
arc.coroutine.define @ObserveCoroutine(%arg0: i8) -> (i1, i64) {
  %mask = hw.constant 1 : i1
  %never = hw.constant -1 : i64
  arc.coroutine.halt %mask, %never : i1, i64
}

// Signals can hold dynamic strings. Changes are detected by comparing the
// contents of the strings, and delayed drives always update the entire string.
// CHECK-LABEL: arc.model @StringSignals
func.func private @ConsumeString(!sim.dstring)
hw.module @StringSignals(in %en: i1) {
  // CHECK: [[S:%.+]] = arc.alloc_state %arg0 : (!arc.storage) -> !arc.state<!sim.dstring>
  // CHECK: [[PREV:%.+]] = arc.alloc_state %arg0 : (!arc.storage) -> !arc.state<!sim.dstring>
  // CHECK: [[NEXT:%.+]] = arc.alloc_state %arg0 : (!arc.storage) -> !arc.state<!sim.dstring>
  // CHECK: [[MASK:%.+]] = arc.alloc_state %arg0 : (!arc.storage) -> !arc.state<i1>
  %init = sim.string.literal "a"
  %s = llhd.sig %init : <!sim.dstring>
  // CHECK: [[P:%.+]] = arc.state_read [[S]] : <!sim.dstring>
  %p = llhd.prb %s : !sim.dstring
  func.call @ConsumeString(%p) : (!sim.dstring) -> ()
  // CHECK: [[STR:%.+]] = sim.string.concat ([[P]], [[P]])
  // CHECK: [[OLDSTR:%.+]] = arc.state_read [[PREV]] : <!sim.dstring>
  // CHECK: sim.string.cmp ne [[STR]], [[OLDSTR]] : !sim.dstring
  // CHECK: arc.state_write [[NEXT]] = [[STR]] : <!sim.dstring>
  // CHECK: [[TRUE:%.+]] = hw.constant true
  // CHECK: [[OLDMASK:%.+]] = arc.state_read [[MASK]] : <i1>
  // CHECK: comb.or [[OLDMASK]], [[TRUE]] : i1
  %str = sim.string.concat (%p, %p)
  %t = llhd.constant_time <1ns, 0d>
  llhd.drv %s, %str after %t if %en : !sim.dstring
  // Pending updates replace the entire string.
  // CHECK: [[OLD:%.+]] = arc.state_read [[S]] : <!sim.dstring>
  // CHECK: [[NEW:%.+]] = arc.state_read [[NEXT]] : <!sim.dstring>
  // CHECK: arc.state_write [[S]] = [[NEW]] : <!sim.dstring>
  // CHECK: sim.string.cmp ne [[OLD]], [[NEW]] : !sim.dstring
  hw.output
}

// Drives of coroutine results read the results after the coroutine executed in
// the current evaluation, rather than the snapshot at the beginning of the
// evaluation. This applies the drives in the same evaluation as the drives
// performed by the coroutine itself.
// CHECK-LABEL: arc.model @CoroutineResultDrive
hw.module @CoroutineResultDrive(in %in: i42) {
  // CHECK: [[SIG:%.+]] = arc.alloc_state %arg0 : (!arc.storage) -> !arc.state<i42>
  // CHECK: [[RES:%.+]] = arc.alloc_state %arg0 : (!arc.storage) -> !arc.state<i42>
  // The coroutine has not run in the initial phase, so the signal is not
  // initialized from its result.
  // CHECK:      arc.initial {
  // CHECK-NEXT:   [[ZERO:%.+]] = hw.constant 0 : i42
  // CHECK-NEXT:   arc.state_write [[SIG]] = [[ZERO]] : <i42>
  // CHECK-NEXT: }
  // CHECK: arc.coroutine.call @DummyCoroutine
  // CHECK: arc.state_write [[RES]] = %results#0 : <i42>
  // CHECK: }
  // CHECK: [[FRESH:%.+]] = arc.state_read [[RES]] : <i42>
  // CHECK: arc.state_write [[SIG]] = [[FRESH]] : <i42>
  %c0_i42 = hw.constant 0 : i42
  %s = llhd.sig %c0_i42 : <i42>
  %0 = arc.coroutine.instance @DummyCoroutine(%in) sensitive [true] : (i42) -> i42
  llhd.assign %s, %0 : i42
  hw.output
}

// Large arrays are stored elementwise. Elements are read and written
// individually, and delayed drives track pending elements with a mask per
// element and the range of elements that may have pending bits.
// CHECK-LABEL: arc.model @ElementwiseSignal
hw.module @ElementwiseSignal(in %idx: i10, in %v: i8) {
  // CHECK:      [[S:%.+]] = arc.alloc_state %arg0 : (!arc.storage) -> !arc.state<!hw.array<1024xi8>>
  // CHECK:      [[NEXT:%.+]] = arc.alloc_state %arg0 : (!arc.storage) -> !arc.state<!hw.array<1024xi8>>
  // CHECK-NEXT: [[MASK:%.+]] = arc.alloc_state %arg0 : (!arc.storage) -> !arc.state<!hw.array<1024xi8>>
  // CHECK-NEXT: [[TIME:%.+]] = arc.alloc_state %arg0 : (!arc.storage) -> !arc.state<i64>
  // CHECK-NEXT: [[LOW:%.+]] = arc.alloc_state %arg0 : (!arc.storage) -> !arc.state<i64>
  // CHECK-NEXT: [[HIGH:%.+]] = arc.alloc_state %arg0 : (!arc.storage) -> !arc.state<i64>
  %s = llhd.sig : <!hw.array<1024xi8>>
  %e = llhd.sig.array_get %s[%idx] : <!hw.array<1024xi8>>
  // CHECK: [[P:%.+]] = arc.state_read_element [[S]][{{%.+}}] : <!hw.array<1024xi8>>, i10 -> i8
  // CHECK: func.call @ConsumeI8([[P]])
  %p = llhd.prb %e : i8
  func.call @ConsumeI8(%p) : (i8) -> ()
  // CHECK: arc.state_write_element [[NEXT]][{{%.+}}] =
  // CHECK: [[OLDMASK:%.+]] = arc.state_read_element [[MASK]][{{%.+}}]
  // CHECK: [[NEWMASK:%.+]] = comb.or [[OLDMASK]], %c-1_i8 : i8
  // CHECK: arc.state_write_element [[MASK]][{{%.+}}] = [[NEWMASK]]
  // CHECK: arc.state_write [[LOW]]
  // CHECK: arc.state_write [[HIGH]]
  %t = llhd.constant_time <1ns, 0d>
  llhd.drv %e, %v after %t : i8
  // Pending updates are applied to the elements in the pending range.
  // CHECK: [[RL:%.+]] = arc.state_read [[LOW]] : <i64>
  // CHECK: [[RH:%.+]] = arc.state_read [[HIGH]] : <i64>
  // CHECK: scf.for {{%.+}} = [[RL]] to [[RH]]
  // CHECK:   arc.state_read_element [[MASK]]
  // CHECK:   arc.state_write_element [[S]]
  // CHECK:   arc.state_write_element [[MASK]]
  hw.output
}

// Structs containing strings are supported in signals and compared field by
// field.
// CHECK-LABEL: arc.model @StructWithStringSignal
hw.module @StructWithStringSignal(in %v: i8) {
  // CHECK: [[S:%.+]] = arc.alloc_state %arg0 : (!arc.storage) -> !arc.state<!hw.struct<a: i8, b: !sim.dstring>>
  %s = llhd.sig : <!hw.struct<a: i8, b: !sim.dstring>>
  %a = llhd.sig.struct_extract %s["a"] : <!hw.struct<a: i8, b: !sim.dstring>>
  // CHECK: [[OLD:%.+]] = arc.state_read [[S]]
  // CHECK: [[NEW:%.+]] = hw.struct_inject [[OLD]]["a"]
  // CHECK: arc.state_write [[S]] = [[NEW]]
  llhd.assign %a, %v : i8
  hw.output
}

// Changes of states that only feed other states do not request another
// evaluation, even if the model contains coroutines. The states sample them at
// the next clock edge anyway.
// CHECK-LABEL: arc.model @UnobservedStateChange
hw.module @UnobservedStateChange(in %clk: !seq.clock, in %d: i8) {
  // CHECK: scf.if {{%.+}} {
  // CHECK-NOT: arc.set_next_wakeup
  // CHECK: }
  // CHECK: arc.coroutine.call @ObserveCoroutine
  // CHECK-NOT: arc.current_time
  // CHECK: arc.get_next_wakeup
  // CHECK-NOT: arc.current_time
  // CHECK: }
  %q0 = arc.state @IdentityArc8(%d) clock %clk latency 1 : (i8) -> i8
  %q1 = arc.state @IdentityArc8(%q0) clock %clk latency 1 : (i8) -> i8
  arc.coroutine.instance @ObserveCoroutine(%d) sensitive [true] : (i8) -> ()
  hw.output
}

// Values driven onto signals are checked for changes at the end of the
// evaluation. Only a change requests another evaluation, in which the drive
// takes effect.
// CHECK-LABEL: arc.model @DrivenValueCheck
hw.module @DrivenValueCheck(in %clk: !seq.clock, in %d: i8) {
  %c0_i8 = hw.constant 0 : i8
  %c5_i8 = hw.constant 5 : i8
  // CHECK: [[Q:%.+]] = arc.alloc_state %arg0 : (!arc.storage) -> !arc.state<i8>
  // CHECK: scf.if {{%.+}} {
  // CHECK-NOT: arc.set_next_wakeup
  // CHECK: }
  %q = arc.state @IdentityArc8(%d) clock %clk latency 1 : (i8) -> i8
  %0 = comb.icmp ult %q, %c5_i8 : i8
  %s = llhd.sig %false : <i1>
  %false = hw.constant false
  llhd.assign %s, %0 : i1
  %1 = llhd.prb %s : i1
  arc.coroutine.instance @ObserveCoroutine1(%1) sensitive [true] : (i1) -> ()
  // CHECK: arc.coroutine.call @ObserveCoroutine1
  // CHECK: scf.if {{%.+}} {
  // CHECK-NEXT: arc.state_read [[S:%.+]] : <i1>
  // CHECK-NEXT: arc.state_write [[S]] = [[DRIVEN:%.+]] : <i1>
  // CHECK-NEXT: }
  // CHECK: [[QEND:%.+]] = arc.state_read [[Q]]
  // CHECK-NEXT: [[NEW:%.+]] = comb.icmp ult [[QEND]]
  // CHECK-NEXT: comb.icmp ne [[DRIVEN]], [[NEW]]
  // CHECK: scf.if
  // CHECK:   arc.set_next_wakeup
  hw.output
}
arc.coroutine.define @ObserveCoroutine1(%arg0: i1) -> (i1, i64) {
  %mask = hw.constant 1 : i1
  %never = hw.constant -1 : i64
  arc.coroutine.halt %mask, %never : i1, i64
}

// Signals can hold associative arrays. An update of an entry of the array held
// by the signal is written back in place if the old array is not used after the
// drive. Other arrays stored into the signal take ownership of their storage,
// which copies arrays already owned by another signal.
// CHECK-LABEL: arc.coroutine.define @AssocArrayCoroutine
// CHECK-SAME: ([[V:%.+]]: !arc.state<!sim.assoc_array<i8, i32>>, {{%.+}}: !arc.state<!sim.assoc_array<i8, i32>>, {{%.+}}: !arc.state<i1>, {{%.+}}: !arc.state<i64>, [[K:%.+]]: i32, [[D:%.+]]: i8)
arc.coroutine.define @AssocArrayCoroutine(%s: !llhd.ref<!sim.assoc_array<i8, i32>>, %k: i32, %d: i8) -> (i8, i3, i64) {
  %never = hw.constant -1 : i64
  %mask = hw.constant 6 : i3
  // CHECK: [[P0:%.+]] = arc.state_read [[V]]
  // CHECK: [[G:%.+]] = sim.assoc_array.get [[P0]][[[K]]]
  // CHECK: [[SET0:%.+]] = sim.assoc_array.set [[P0]][[[K]]] = [[D]]
  // CHECK: [[INPLACE:%.+]] = arc.assoc_array.set_in_place [[P0]][[[K]]] = [[D]]
  // CHECK: arc.state_write [[V]] = [[INPLACE]]
  %p0 = llhd.prb %s : !sim.assoc_array<i8, i32>
  %g = sim.assoc_array.get %p0[%k] : <i8, i32>
  %0 = sim.assoc_array.set %p0[%k] = %d : <i8, i32>
  llhd.assign %s, %0 : !sim.assoc_array<i8, i32>
  // The old array is used after the drive, so the update must copy it.
  // CHECK: [[P1:%.+]] = arc.state_read [[V]]
  // CHECK: [[SET1:%.+]] = sim.assoc_array.set [[P1]][[[K]]] = [[D]]
  // CHECK: [[OWN1:%.+]] = arc.assoc_array.own [[SET1]]
  // CHECK: arc.state_write [[V]] = [[OWN1]]
  // CHECK: sim.assoc_array.get [[P1]][[[K]]]
  %p1 = llhd.prb %s : !sim.assoc_array<i8, i32>
  %1 = sim.assoc_array.set %p1[%k] = %d : <i8, i32>
  llhd.assign %s, %1 : !sim.assoc_array<i8, i32>
  %g1 = sim.assoc_array.get %p1[%k] : <i8, i32>
  // Delayed drives store owned arrays into the shadow storage.
  // CHECK: [[P2:%.+]] = arc.state_read [[V]]
  // CHECK: [[SET2:%.+]] = sim.assoc_array.set [[P2]][[[K]]] = [[D]]
  // CHECK: arc.assoc_array.own [[SET2]]
  %p2 = llhd.prb %s : !sim.assoc_array<i8, i32>
  %2 = sim.assoc_array.set %p2[%k] = %d : <i8, i32>
  %t = llhd.constant_time <0ns, 1d>
  llhd.drv %s, %2 after %t : !sim.assoc_array<i8, i32>
  %r = comb.add %g, %g1 : i8
  arc.coroutine.halt %r, %mask, %never : i8, i3, i64
}

// CHECK-LABEL: arc.model @AssocArrayCoroutineInstance
hw.module @AssocArrayCoroutineInstance(in %k: i32, in %d: i8, out r: i8) {
  // CHECK: arc.alloc_state %arg0 : (!arc.storage) -> !arc.state<!sim.assoc_array<i8, i32>>
  %empty = sim.assoc_array.empty : <i8, i32>
  %s = llhd.sig %empty : <!sim.assoc_array<i8, i32>>
  %r = arc.coroutine.instance @AssocArrayCoroutine(%s, %k, %d) sensitive [false, true, true] : (!llhd.ref<!sim.assoc_array<i8, i32>>, i32, i8) -> i8
  hw.output %r : i8
}

// Projections of signal arguments carried across suspension points through
// block arguments are moved into the entry block and accessed directly.
// CHECK-LABEL: arc.coroutine.define @ProjectionAcrossYieldCoroutine
// CHECK-SAME: ([[V:%.+]]: !arc.state<!hw.array<2xi8>>, {{%.+}}: !arc.state<!hw.array<2xi8>>, {{%.+}}: !arc.state<i16>, {{%.+}}: !arc.state<i64>)
// CHECK: ^bb1({{%.+}}: !arc.state<!hw.array<2xi8>>, {{%.+}}: !arc.state<!hw.array<2xi8>>, {{%.+}}: !arc.state<i16>, {{%.+}}: !arc.state<i64>):
// CHECK:   arc.state_write [[V]]
// CHECK:   arc.coroutine.yield ({{.+}}), ^bb2
// CHECK: ^bb2({{%.+}}: !arc.state<!hw.array<2xi8>>, {{%.+}}: !arc.state<!hw.array<2xi8>>, {{%.+}}: !arc.state<i16>, {{%.+}}: !arc.state<i64>):
// CHECK:   [[OLD:%.+]] = arc.state_read [[V]]
// CHECK:   [[NEW:%.+]] = hw.array_inject [[OLD]]
// CHECK:   arc.state_write [[V]] = [[NEW]]
arc.coroutine.define @ProjectionAcrossYieldCoroutine(%s: !llhd.ref<!hw.array<2xi8>>) -> (i1, i64) {
  %c1_i1 = hw.constant 1 : i1
  %never = hw.constant -1 : i64
  %a = hw.constant 1 : i8
  %b = hw.constant 2 : i8
  %mask = hw.constant 0 : i1
  arc.coroutine.yield (%mask, %never : i1, i64), ^bb1
^bb1(%s1: !llhd.ref<!hw.array<2xi8>>):
  %e = llhd.sig.array_get %s[%c1_i1] : <!hw.array<2xi8>>
  llhd.assign %e, %a : i8
  arc.coroutine.yield (%mask, %never : i1, i64), ^bb2(%e : !llhd.ref<i8>)
^bb2(%s2: !llhd.ref<!hw.array<2xi8>>, %e2: !llhd.ref<i8>):
  llhd.assign %e2, %b : i8
  arc.coroutine.halt %mask, %never : i1, i64
}

// CHECK-LABEL: arc.model @ProjectionAcrossYieldCoroutineInstance
hw.module @ProjectionAcrossYieldCoroutineInstance(out o: !hw.array<2xi8>) {
  // CHECK: arc.alloc_state %arg0 : (!arc.storage) -> !arc.state<!hw.array<2xi8>>
  %zero = hw.constant 0 : i8
  %init = hw.array_create %zero, %zero : i8
  %s = llhd.sig %init : <!hw.array<2xi8>>
  arc.coroutine.instance @ProjectionAcrossYieldCoroutine(%s) sensitive [false] : (!llhd.ref<!hw.array<2xi8>>) -> ()
  %p = llhd.prb %s : !hw.array<2xi8>
  hw.output %p : !hw.array<2xi8>
}

// Signals can hold arrays of strings, whose elements are compared one by one.
// CHECK-LABEL: arc.model @StringArraySignal
hw.module @StringArraySignal(in %a: !sim.dstring, out o: !sim.dstring) {
  // CHECK: [[S:%.+]] = arc.alloc_state %arg0 : (!arc.storage) -> !arc.state<!hw.array<2x!sim.dstring>>
  // CHECK: scf.if
  // CHECK: [[OLD:%.+]] = arc.state_read [[S]]
  // CHECK: [[OLDE:%.+]] = hw.array_get [[OLD]][%true]
  // CHECK: [[NEW:%.+]] = hw.array_inject [[OLD]][%true], %{{.+}}
  // CHECK: arc.state_write [[S]] = [[NEW]]
  // CHECK: sim.string.cmp ne [[OLDE]], %{{.+}} : !sim.dstring
  %c1_i1 = hw.constant 1 : i1
  %empty = sim.string.literal ""
  %init = hw.array_create %empty, %empty : !sim.dstring
  %s = llhd.sig %init : <!hw.array<2x!sim.dstring>>
  %e = llhd.sig.array_get %s[%c1_i1] : <!hw.array<2x!sim.dstring>>
  llhd.assign %e, %a : !sim.dstring
  %p = llhd.prb %e : !sim.dstring
  hw.output %p : !sim.dstring
}

// Coroutines pass all states of their signal arguments on to the coroutines
// they call, including the pending element range of elementwise signals.
// CHECK-LABEL: arc.coroutine.define @LargeSignalCaller
// CHECK-SAME: ([[V:%[^:]+]]: !arc.state<!hw.array<1024xi8>>, [[NEXT:%[^:]+]]: !arc.state<!hw.array<1024xi8>>, [[MASK:%[^:]+]]: !arc.state<!hw.array<1024xi8>>, [[LOW:%[^:]+]]: !arc.state<i64>, [[HIGH:%[^:]+]]: !arc.state<i64>, [[TIME:%[^:]+]]: !arc.state<i64>, [[I:%.+]]: i10)
// CHECK: arc.coroutine.call @LargeSignalCallee({{%.+}}, {{%.+}}, [[V]], [[NEXT]], [[MASK]], [[LOW]], [[HIGH]], [[TIME]], [[I]])
arc.coroutine.define @LargeSignalCaller(%s: !llhd.ref<!hw.array<1024xi8>>, %i: i10) -> (i2, i64) {
  %mask = hw.constant 0 : i2
  %never = hw.constant -1 : i64
  %state = arc.coroutine.undefined_state : !arc.coroutine_state<@LargeSignalCallee>
  %pc = arc.coroutine.start_pc : !arc.coroutine_pc<@LargeSignalCallee>
  %0, %1, %2:2 = arc.coroutine.call @LargeSignalCallee(%state, %pc, %s, %i) : (!arc.coroutine_state<@LargeSignalCallee>, !arc.coroutine_pc<@LargeSignalCallee>, !llhd.ref<!hw.array<1024xi8>>, i10) -> (!arc.coroutine_state<@LargeSignalCallee>, !arc.coroutine_pc<@LargeSignalCallee>, i2, i64)
  arc.coroutine.halt %mask, %never : i2, i64
}

// CHECK-LABEL: arc.coroutine.define @LargeSignalCallee
// CHECK-SAME: (%{{[^:]+}}: !arc.state<!hw.array<1024xi8>>, %{{[^:]+}}: !arc.state<!hw.array<1024xi8>>, %{{[^:]+}}: !arc.state<!hw.array<1024xi8>>, %{{[^:]+}}: !arc.state<i64>, %{{[^:]+}}: !arc.state<i64>, %{{[^:]+}}: !arc.state<i64>, %{{[^:]+}}: i10)
arc.coroutine.define @LargeSignalCallee(%s: !llhd.ref<!hw.array<1024xi8>>, %i: i10) -> (i2, i64) {
  %mask = hw.constant 0 : i2
  %never = hw.constant -1 : i64
  %c1_i8 = hw.constant 1 : i8
  %e = llhd.sig.array_get %s[%i] : <!hw.array<1024xi8>>
  llhd.assign %e, %c1_i8 : i8
  arc.coroutine.halt %mask, %never : i2, i64
}

// CHECK-LABEL: arc.model @LargeSignalCallerInstance
hw.module @LargeSignalCallerInstance(in %i: i10) {
  %zero = hw.constant 0 : i8192
  %init2 = hw.bitcast %zero : (i8192) -> !hw.array<1024xi8>
  %s = llhd.sig %init2 : <!hw.array<1024xi8>>
  arc.coroutine.instance @LargeSignalCaller(%s, %i) sensitive [false, true] : (!llhd.ref<!hw.array<1024xi8>>, i10) -> ()
  hw.output
}

// Changes of observed elementwise signal arguments are detected element by
// element on the states, and only while the coroutine observes the signal. The
// signal's value is recorded when the coroutine starts observing it, rather
// than copied in every evaluation.
// CHECK-LABEL: arc.model @ObservedLargeSignalInstance
// CHECK:      [[S:%.+]] = arc.alloc_state %arg0 : (!arc.storage) -> !arc.state<!hw.array<1024xi8>>
// CHECK:      [[MASK:%.+]] = arc.alloc_state %arg0 : (!arc.storage) -> !arc.state<i2>
// CHECK-NEXT: [[PREV:%.+]] = arc.alloc_state %arg0 : (!arc.storage) -> !arc.state<!hw.array<1024xi8>>
// CHECK-NOT:  arc.state_read [[S]] :
// CHECK:      [[MASKVAL:%.+]] = arc.state_read [[MASK]] : <i2>
// CHECK-NEXT: [[OBSERVED:%.+]] = comb.extract [[MASKVAL]] from 0 : (i2) -> i1
// CHECK-NEXT: [[CHANGED:%.+]] = scf.if [[OBSERVED]] -> (i1) {
// CHECK:        scf.for
// CHECK:          [[CUR:%.+]] = arc.state_read_element [[S]][{{%.+}}]
// CHECK-NEXT:     [[OLD:%.+]] = arc.state_read_element [[PREV]][{{%.+}}]
// CHECK-NEXT:     comb.icmp ne [[CUR]], [[OLD]] : i8
// CHECK:      } else {
// CHECK:      }
// CHECK:      comb.or {{%.+}}, [[CHANGED]] : i1
// CHECK:      %resumeState, %resumePC, %results:2 = arc.coroutine.call @LargeSignalCaller
// CHECK:      [[OBSERVES:%.+]] = comb.extract %results#0 from 0 : (i2) -> i1
// CHECK-NEXT: scf.if [[OBSERVES]] {
// CHECK:        scf.for
// CHECK:          [[E:%.+]] = arc.state_read_element [[S]][[[IDX:%.+]]]
// CHECK-NEXT:     arc.state_write_element [[PREV]][[[IDX]]] = [[E]]
// CHECK-NOT:  arc.state_read [[S]] :
// CHECK:      }
hw.module @ObservedLargeSignalInstance(in %i: i10) {
  %zero = hw.constant 0 : i8192
  %init = hw.bitcast %zero : (i8192) -> !hw.array<1024xi8>
  %s = llhd.sig %init : <!hw.array<1024xi8>>
  arc.coroutine.instance @LargeSignalCaller(%s, %i) sensitive [true, false] : (!llhd.ref<!hw.array<1024xi8>>, i10) -> ()
  hw.output
}
