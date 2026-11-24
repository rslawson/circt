// RUN: circt-opt %s --hw-convert-bitcasts=allow-partial-conversion=true                | FileCheck %s --check-prefixes=CHECK,NOCANON
// RUN: circt-opt %s --hw-convert-bitcasts=allow-partial-conversion=true --canonicalize | FileCheck %s --check-prefixes=CHECK,CANON

// NOCANON-LABEL: hw.module @intToArray
hw.module @intToArray(in %i: i18, out o : !hw.array<3xi6>) {
  // NOCANON-DAG: %[[B12:.+]] = comb.extract %i from 12 : (i18) -> i6
  // NOCANON-DAG: %[[B6:.+]]  = comb.extract %i from 6 : (i18) -> i6
  // NOCANON-DAG: %[[B0:.+]]  = comb.extract %i from 0 : (i18) -> i6
  // NOCANON: %[[OUT:.+]] = hw.array_create %[[B12]], %[[B6]], %[[B0]] : i6
  %o = hw.bitcast %i : (i18) -> !hw.array<3xi6>
  // NOCANON: hw.output %[[OUT]]
  hw.output %o : !hw.array<3xi6>
}

// NOCANON-LABEL: hw.module @arrayToInt
hw.module @arrayToInt(in %i: !hw.array<3xi6>, out o : i18) {
  // NOCANON-DAG: %[[C2:.+]] = hw.constant -2 : i2
  // NOCANON-DAG: %[[C1:.+]] = hw.constant 1 : i2
  // NOCANON-DAG: %[[C0:.+]] = hw.constant 0 : i2
  // NOCANON-DAG: %[[E2:.+]] = hw.array_get %i[%[[C2]]] : !hw.array<3xi6>, i2
  // NOCANON-DAG: %[[E1:.+]] = hw.array_get %i[%[[C1]]] : !hw.array<3xi6>, i2
  // NOCANON-DAG: %[[E0:.+]] = hw.array_get %i[%[[C0]]] : !hw.array<3xi6>, i2
  // NOCANON: %[[OUT:.+]] = comb.concat %[[E2]], %[[E1]], %[[E0]]
  %o = hw.bitcast %i : (!hw.array<3xi6>) -> i18
  // NOCANON: hw.output %[[OUT]]
  hw.output %o : i18
}

// NOCANON-LABEL: hw.module @intToStruct
hw.module @intToStruct(in %i: i18, out o : !hw.struct<a: i1, b: i10, c: i7>) {
  // NOCANON-DAG: %[[B17:.+]] = comb.extract %i from 17 : (i18) -> i1
  // NOCANON-DAG: %[[B7:.+]] = comb.extract %i from 7 : (i18) -> i10
  // NOCANON-DAG: %[[B0:.+]] = comb.extract %i from 0 : (i18) -> i7
  // NOCANON: %[[OUT:.+]] = hw.struct_create (%[[B17]], %[[B7]], %[[B0]]) : !hw.struct<a: i1, b: i10, c: i7>
  %o = hw.bitcast %i : (i18) -> !hw.struct<a: i1, b: i10, c: i7>
  // NOCANON: hw.output %[[OUT]]
  hw.output %o : !hw.struct<a: i1, b: i10, c: i7>
}

// NOCANON-LABEL: hw.module @structToInt
hw.module @structToInt(in %i: !hw.struct<a: i1, b: i10, c: i7>, out o : i18) {
  // NOCANON: %[[EA:.+]], %[[EB:.+]], %[[EC:.+]] = hw.struct_explode %i : !hw.struct<a: i1, b: i10, c: i7>
  // NOCANON: %[[OUT:.+]] = comb.concat %[[EA]], %[[EB]], %[[EC]] : i1, i10, i7
  %o = hw.bitcast %i : (!hw.struct<a: i1, b: i10, c: i7>) -> i18
  // NOCANON: hw.output %[[OUT]]
  hw.output %o : i18
}

// Don't crash on unsupported types
// NOCANON-LABEL: hw.module @unsupported
hw.module @unsupported(in %i: i8, out o : i8) {
  // NOCANON: hw.bitcast
  // NOCANON: hw.bitcast
  %a = hw.bitcast %i : (i8) -> !hw.union<foo: i4 offset 4, bar: i4>
  %o = hw.bitcast %a : (!hw.union<foo: i4 offset 4, bar: i4>) -> i8
  hw.output %o : i8
}

// Unions are converted through their first field covering all bits.
// NOCANON-LABEL: hw.module @union
hw.module @union(in %i: i8, in %u: !hw.union<a: !hw.struct<x: i4, y: i4>, b: i8>, out o : i8, out p : !hw.union<a: i2, b: i8>) {
  // NOCANON: %[[A:.+]] = hw.union_extract %u["a"]
  // NOCANON: %[[X:.+]], %[[Y:.+]] = hw.struct_explode %[[A]]
  // NOCANON: %[[O:.+]] = comb.concat %[[X]], %[[Y]] : i4, i4
  // NOCANON: %[[P:.+]] = hw.union_create "b", %i : !hw.union<a: i2, b: i8>
  // NOCANON: hw.output %[[O]], %[[P]]
  %o = hw.bitcast %u : (!hw.union<a: !hw.struct<x: i4, y: i4>, b: i8>) -> i8
  %p = hw.bitcast %i : (i8) -> !hw.union<a: i2, b: i8>
  hw.output %o, %p : i8, !hw.union<a: i2, b: i8>
}

// Accesses of other fields of a union go through the first field covering all
// bits, such that the bits of the union are preserved across accesses of
// different fields. Fields narrower than the union are located at their offset
// from the least significant bit.
// NOCANON-LABEL: hw.module @unionFieldAccess
hw.module @unionFieldAccess(in %u: !hw.union<a: !hw.struct<x: i4, y: i4>, b: !hw.struct<p: i2, q: i6>, c: i3 offset 2>, in %v: !hw.struct<p: i2, q: i6>, in %w: i3, out o : !hw.struct<p: i2, q: i6>, out n : i3, out m : !hw.union<a: !hw.struct<x: i4, y: i4>, b: !hw.struct<p: i2, q: i6>, c: i3 offset 2>, out k : !hw.union<a: !hw.struct<x: i4, y: i4>, b: !hw.struct<p: i2, q: i6>, c: i3 offset 2>) {
  // NOCANON: %[[A:.+]] = hw.union_extract %u["a"]
  // NOCANON: hw.struct_explode %[[A]]
  // NOCANON: %[[X:.+]], %[[Y:.+]] = hw.struct_explode %[[A]]
  // NOCANON: %[[P:.+]] = comb.extract %[[X]] from 2 : (i4) -> i2
  // NOCANON: %[[XLO:.+]] = comb.extract %[[X]] from 0 : (i4) -> i2
  // NOCANON: %[[Q:.+]] = comb.concat %[[XLO]], %[[Y]] : i2, i4
  // NOCANON: %[[O:.+]] = hw.struct_create (%[[P]], %[[Q]]) : !hw.struct<p: i2, q: i6>
  %o = hw.union_extract %u["b"] : !hw.union<a: !hw.struct<x: i4, y: i4>, b: !hw.struct<p: i2, q: i6>, c: i3 offset 2>
  // NOCANON: %[[A2:.+]] = hw.union_extract %u["a"]
  // NOCANON: %[[X2:.+]], %[[Y2:.+]] = hw.struct_explode %[[A2]]
  // NOCANON: %[[XY2:.+]] = comb.concat %[[X2]], %[[Y2]] : i4, i4
  // NOCANON: %[[N:.+]] = comb.extract %[[XY2]] from 2 : (i8) -> i3
  %n = hw.union_extract %u["c"] : !hw.union<a: !hw.struct<x: i4, y: i4>, b: !hw.struct<p: i2, q: i6>, c: i3 offset 2>
  // NOCANON: hw.struct_explode %v
  // NOCANON: %[[VP:.+]], %[[VQ:.+]] = hw.struct_explode %v
  // NOCANON: %[[VQHI:.+]] = comb.extract %[[VQ]] from 4 : (i6) -> i2
  // NOCANON: %[[VX:.+]] = comb.concat %[[VP]], %[[VQHI]] : i2, i2
  // NOCANON: %[[VY:.+]] = comb.extract %[[VQ]] from 0 : (i6) -> i4
  // NOCANON: %[[VXY:.+]] = hw.struct_create (%[[VX]], %[[VY]]) : !hw.struct<x: i4, y: i4>
  // NOCANON: %[[M:.+]] = hw.union_create "a", %[[VXY]]
  %m = hw.union_create "b", %v : !hw.union<a: !hw.struct<x: i4, y: i4>, b: !hw.struct<p: i2, q: i6>, c: i3 offset 2>
  // NOCANON-DAG: %[[Z3:.+]] = hw.constant 0 : i3
  // NOCANON-DAG: %[[Z2:.+]] = hw.constant 0 : i2
  // NOCANON: %[[WHI:.+]] = comb.extract %w from 2 : (i3) -> i1
  // NOCANON: %[[KX:.+]] = comb.concat %[[Z3]], %[[WHI]] : i3, i1
  // NOCANON: %[[WLO:.+]] = comb.extract %w from 0 : (i3) -> i2
  // NOCANON: %[[KY:.+]] = comb.concat %[[WLO]], %[[Z2]] : i2, i2
  // NOCANON: %[[KXY:.+]] = hw.struct_create (%[[KX]], %[[KY]]) : !hw.struct<x: i4, y: i4>
  // NOCANON: %[[K:.+]] = hw.union_create "a", %[[KXY]]
  %k = hw.union_create "c", %w : !hw.union<a: !hw.struct<x: i4, y: i4>, b: !hw.struct<p: i2, q: i6>, c: i3 offset 2>
  // NOCANON: hw.output %[[O]], %[[N]], %[[M]], %[[K]]
  hw.output %o, %n, %m, %k : !hw.struct<p: i2, q: i6>, i3, !hw.union<a: !hw.struct<x: i4, y: i4>, b: !hw.struct<p: i2, q: i6>, c: i3 offset 2>, !hw.union<a: !hw.struct<x: i4, y: i4>, b: !hw.struct<p: i2, q: i6>, c: i3 offset 2>
}

// NOCANON-LABEL: hw.module @nop
hw.module @nop(in %i: i8, out o : i8) {
  %o = hw.bitcast %i : (i8) -> i8
  // NOCANON: hw.output %i : i8
  hw.output %o : i8
}

// Don't crash on zero width
// NOCANON-LABEL: hw.module @zeroWidth
hw.module @zeroWidth(in %i: i0, out o : i0) {
  %0 = hw.bitcast %i : (i0) -> !hw.struct<a: i0, b: i0, c: i0>
  %1 = hw.bitcast %0 : (!hw.struct<a: i0, b: i0, c: i0>) -> !hw.array<8xi0>
  %2 = hw.bitcast %1 : (!hw.array<8xi0>) -> !hw.struct<a: i0>
  %3 = hw.bitcast %2 : (!hw.struct<a: i0>) -> i0
  // NOCANON: hw.output %{{.+}} : i0
  hw.output %3 : i0
}

// CHECK-LABEL: hw.module @arrayRoundtrip
hw.module @arrayRoundtrip(in %raw: i32, out o : i32) {
  // CHECK-NOT: hw.bitcast
  %a = hw.bitcast %raw : (i32) -> !hw.array<4x!hw.array<2xi4>>
  %o = hw.bitcast %a : (!hw.array<4x!hw.array<2xi4>>) -> i32
  // CANON: hw.output %raw : i32
  hw.output %o : i32
}

// CHECK-LABEL: hw.module @structRoundtrip
hw.module @structRoundtrip(in %raw: i32, out o : i32) {
  // CHECK-NOT: hw.bitcast
  %a = hw.bitcast %raw : (i32) -> !hw.struct<a: i8, b: i8, c: i16>
  %o = hw.bitcast %a : (!hw.struct<a: i8, b: i8, c: i16>) -> i32
  // CANON: hw.output %raw : i32
  hw.output %o : i32
}

// CHECK-LABEL: hw.module @mixedRoundtrip
hw.module @mixedRoundtrip(in %raw: i32, out o : i32) {
  // CHECK-NOT: hw.bitcast
  %0 = hw.bitcast %raw : (i32) -> !hw.struct<a: !hw.array<2xi8>, b: i0, c: i16>
  %1 = hw.bitcast %0 : (!hw.struct<a: !hw.array<2xi8>, b: i0, c: i16>) -> !hw.array<32x!hw.struct<a: i1>>
  %2 = hw.bitcast %1 : (!hw.array<32x!hw.struct<a: i1>>) -> i32
  // CANON: hw.output %raw : i32
  hw.output %2 : i32
}

// CHECK-LABEL: hw.module @concatBitcastDirectArrayCreate
hw.module @concatBitcastDirectArrayCreate(in %a0: i16, in %a1: i16, in %a2: i16, in %a3: i16, out o : !hw.array<4xi16>) {
  // NOCANON-NOT: comb.extract
  // CANON-NOT: comb.concat
  // CHECK: %[[OUT:.+]] = hw.array_create %a0, %a1, %a2, %a3 : i16
  // CHECK: hw.output %[[OUT]]
  %c = comb.concat %a0, %a1, %a2, %a3 : i16, i16, i16, i16
  %o = hw.bitcast %c : (i64) -> !hw.array<4xi16>
  hw.output %o : !hw.array<4xi16>
}

// CHECK-LABEL: hw.module @concatBitcastSubElementChunks
hw.module @concatBitcastSubElementChunks(in %a0: i8, in %a1: i8, in %a2: i8, in %a3: i8, out o : !hw.array<2xi16>) {
  // NOCANON-NOT: comb.extract
  // CHECK: %[[E1:.+]] = comb.concat %a0, %a1 : i8, i8
  // CHECK: %[[E0:.+]] = comb.concat %a2, %a3 : i8, i8
  // CHECK: %[[OUT:.+]] = hw.array_create %[[E1]], %[[E0]] : i16
  // CHECK: hw.output %[[OUT]]
  %c = comb.concat %a0, %a1, %a2, %a3 : i8, i8, i8, i8
  %o = hw.bitcast %c : (i32) -> !hw.array<2xi16>
  hw.output %o : !hw.array<2xi16>
}

// CHECK-LABEL: hw.module @concatBitcastMixedChunks
hw.module @concatBitcastMixedChunks(in %a0: i32, in %a1: i8, in %a2: i24, out o : !hw.array<4xi16>) {
  // CHECK: %[[E3:.+]] = comb.extract %a0 from 16 : (i32) -> i16
  // CHECK: %[[E2:.+]] = comb.extract %a0 from 0 : (i32) -> i16
  // CHECK: %[[E1_LO:.+]] = comb.extract %a2 from 16 : (i24) -> i8
  // CHECK: %[[E1:.+]] = comb.concat %a1, %[[E1_LO]] : i8, i8
  // CHECK: %[[E0:.+]] = comb.extract %a2 from 0 : (i24) -> i16
  // CHECK: %[[OUT:.+]] = hw.array_create %[[E3]], %[[E2]], %[[E1]], %[[E0]] : i16
  // CHECK: hw.output %[[OUT]]
  %c = comb.concat %a0, %a1, %a2 : i32, i8, i24
  %o = hw.bitcast %c : (i64) -> !hw.array<4xi16>
  hw.output %o : !hw.array<4xi16>
}
