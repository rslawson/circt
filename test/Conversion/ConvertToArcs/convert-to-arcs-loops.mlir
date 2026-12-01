// RUN: circt-opt %s --convert-to-arcs --split-input-file --verify-diagnostics | FileCheck %s

// Bit 0 of `%0` feeds back into bit 1 only, so no bit depends on itself.

// CHECK-LABEL: arc.define @ConcatLoop_arc(
// CHECK-SAME:    [[A:%.+]]: i2, [[FALSE:%.+]]: i1)
// CHECK-NEXT:    [[A0:%.+]] = comb.extract [[A]] from 0 : (i2) -> i1
// CHECK-NEXT:    [[OR0:%.+]] = comb.or [[A0]], [[FALSE]] : i1
// CHECK-NEXT:    [[CAT:%.+]] = comb.concat [[OR0]], [[FALSE]] : i1, i1
// CHECK-NEXT:    [[OR:%.+]] = comb.or [[A]], [[CAT]] : i2
// CHECK-NEXT:    arc.output [[OR]] : i2
// CHECK-NEXT:  }

// CHECK-LABEL: hw.module @ConcatLoop(
hw.module @ConcatLoop(in %a: i2, out z: i2) {
  // CHECK:      [[TMP:%.+]] = arc.call @ConcatLoop_arc(%a, %false)
  // CHECK-NEXT: hw.output [[TMP]]
  %false = hw.constant false
  %0 = comb.or %a, %2 : i2
  %1 = comb.extract %0 from 0 : (i2) -> i1
  %2 = comb.concat %1, %false : i1, i1
  hw.output %0 : i2
}

// -----

// A loop through a mux, as produced by flattening two modules with a
// ready/valid handshake between them.

// CHECK-LABEL: hw.module @MuxLoop(
// CHECK-NOT:     arc.call
// CHECK:         arc.call
// CHECK-NOT:     arc.call
// CHECK:         hw.output
hw.module @MuxLoop(in %sel: i1, in %a: i1, in %b: i3, out z: i1) {
  %false = hw.constant false
  %c0_i3 = hw.constant 0 : i3
  %0 = comb.concat %a, %4, %false : i1, i1, i1
  %1 = comb.mux %sel, %0, %c0_i3 : i3
  %2 = comb.or %b, %1 : i3
  %3 = comb.extract %2 from 2 : (i3) -> i1
  %4 = comb.and %3, %sel : i1
  hw.output %4 : i1
}

// -----

// The low bits of an addition only depend on the low bits of its operands.

// CHECK-LABEL: hw.module @AddLoop(
// CHECK-NOT:     arc.call
// CHECK:         arc.call
// CHECK-NOT:     arc.call
// CHECK:         hw.output
hw.module @AddLoop(in %a: i4, out z: i4) {
  %0 = comb.add %a, %2 : i4
  %1 = comb.extract %0 from 0 : (i4) -> i2
  %c0_i2 = hw.constant 0 : i2
  %2 = comb.concat %1, %c0_i2 : i2, i2
  hw.output %0 : i4
}

// -----

// Each bit depends on itself, which cannot be broken by narrowing.

hw.module @BitLoop(in %a: i2, out z: i2) {
  %0 = comb.or %a, %3 : i2
  // expected-error @below {{combinational loop detected}}
  %1 = comb.extract %0 from 0 : (i2) -> i1
  %2 = comb.extract %0 from 1 : (i2) -> i1
  %3 = comb.concat %2, %1 : i1, i1
  hw.output %0 : i2
}

// -----

hw.module @WholeValueLoop(in %a: i4, out z: i4) {
  // expected-error @below {{combinational loop detected}}
  %0 = comb.add %a, %1 : i4
  // expected-note @below {{through comb.mul here}}
  %1 = comb.mul %a, %0 : i4
  hw.output %0 : i4
}

// -----

// A field of a struct muxed as a whole only depends on that field of the mux's
// operands, as produced by processes assigning different fields of a struct in
// different branches.

// CHECK-LABEL: hw.module @StructLoop(
// CHECK-NOT:     arc.call
// CHECK:         arc.call
// CHECK-NOT:     arc.call
// CHECK:         hw.output
hw.module @StructLoop(in %a: i1, in %b: i1, in %ready: i1, out z: !hw.struct<valid: i1, data: i1>) {
  %0 = hw.struct_create (%a, %b) : !hw.struct<valid: i1, data: i1>
  %1 = hw.struct_inject %0["data"], %a : !hw.struct<valid: i1, data: i1>
  %2 = comb.mux %4, %1, %0 : !hw.struct<valid: i1, data: i1>
  %3 = hw.struct_extract %2["valid"] : !hw.struct<valid: i1, data: i1>
  %4 = comb.and %3, %ready : i1
  hw.output %2 : !hw.struct<valid: i1, data: i1>
}
