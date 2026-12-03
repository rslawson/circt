// RUN: circt-translate --import-verilog %s | FileCheck %s
// RUN: circt-verilog --ir-moore %s
// REQUIRES: slang

// Internal issue in Slang v3 about jump depending on uninitialised value.
// UNSUPPORTED: valgrind

// CHECK-LABEL: moore.module @Foo()
module Foo;
  int r;
  // CHECK: %subA.subB.y, %subA.subB.x = moore.instance "subA" @SubA(Foo.r: %r: !moore.ref<i32>) -> (subB.y: !moore.ref<i32>, subB.x: !moore.ref<i32>)
  SubA subA();
  // CHECK: [[RD_SA_SB_Y:%.+]] = moore.read %subA.subB.y : ref<i32>
  int s = subA.subB.y;
  // CHECK: [[RD_R:%.+]] = moore.read %r : ref<i32>
  // CHECK: moore.assign %subA.subB.x, [[RD_R]] : ref<i32>
  assign subA.subB.x = r;
endmodule

// CHECK-LABEL: moore.module private @SubA(in %Foo.r : !moore.ref<i32>, out subB.y : !moore.ref<i32>, out subB.x : !moore.ref<i32>)
module SubA;
  int a;
  // CHECK: %subB.y, %subB.x = moore.instance "subB" @SubB(Foo.r: %Foo.r: !moore.ref<i32>, subA.a: %a: !moore.ref<i32>) -> (y: !moore.ref<i32>, x: !moore.ref<i32>)
  SubB subB();
  // CHECK: [[RD_SB_Y:%.+]] = moore.read %subB.y : ref<i32>
  // CHECK: moore.assign %a, [[RD_SB_Y]] : ref<i32>
  assign a = subB.y;
  // CHECK: moore.output %subB.y, %subB.x : !moore.ref<i32>, !moore.ref<i32>
endmodule

// CHECK-LABEL: moore.module private @SubB(in %Foo.r : !moore.ref<i32>, in %subA.a : !moore.ref<i32>, out y : !moore.ref<i32>, out x : !moore.ref<i32>)
module SubB;
  int x, y, z;
  // CHECK: [[RD_FOO_R:%.+]] = moore.read %Foo.r : ref<i32>
  // CHECK: moore.assign %y, [[RD_FOO_R]] : ref<i32>
  // CHECK: [[RD_SA_A:%.+]] = moore.read %subA.a : ref<i32>
  // CHECK: moore.assign %z, [[RD_SA_A]] : ref<i32>
  assign y = Foo.r;
  assign z = Foo.subA.a;
  // CHECK: moore.output %y, %x : !moore.ref<i32>, !moore.ref<i32>
endmodule

// -----

// CHECK-LABEL: moore.module @Bar(in %a : !moore.l1, in %b : !moore.l1, out c : !moore.l1)
module Bar(input a, b,
           output c);
  // CHECK-DAG: %u = moore.variable {{.*}} : <i32>
  // CHECK: %subC1.c, %subC1.subD.z = moore.instance "subC1" @SubC(a: %0: !moore.l1, b: %1: !moore.l1) -> (c: !moore.l1, subD.z: !moore.ref<i32>)
  SubC subC1(a, b, c);
  // CHECK: %subC2.c, %subC2.subD.z = moore.instance "subC2" @SubC(a: %2: !moore.l1, b: %3: !moore.l1) -> (c: !moore.l1, subD.z: !moore.ref<i32>)
  SubC subC2(a, b, c);
  // CHECK-DAG: [[RD_SC1_SD_Z:%.+]] = moore.read %subC1.subD.z : ref<i32>
  int u = subC1.subD.z;
endmodule

// CHECK-LABEL: moore.module private @SubC(in %a : !moore.l1, in %b : !moore.l1, out c : !moore.l1, out subD.z : !moore.ref<i32>)
module SubC(input a, b,
            output c);
  // CHECK: %subD.z = moore.instance "subD" @SubD() -> (z: !moore.ref<i32>)
  SubD subD();
endmodule

// CHECK-LABEL: moore.module private @SubD(out z : !moore.ref<i32>)
module SubD;
  int z;
  int w;
  // CHECK: [[RD_Z:%.+]] = moore.read %z : ref<i32>
  // CHECK: moore.assign %w, [[RD_Z]] : ref<i32>
  assign SubD.w = SubD.z;
endmodule

// -----

// Check we descend into procedural blocks
// CHECK-LABEL: moore.module @HasInitial()
// CHECK: [[INSTRES:%.+]] = moore.instance "subE1" @SubE() -> (a: !moore.ref<l1>)
// CHECK: moore.procedure initial {
// CHECK: [[C1:%.+]] = moore.constant 1 : l1
// CHECK: moore.nonblocking_assign [[INSTRES]], [[C1]] : l1
// CHECK: moore.return
module HasInitial;
   SubE subE1();
   initial
      begin
        subE1.a  <= 1'b1;
      end
endmodule

// CHECK-LABEL: moore.module private @SubE(out a : !moore.ref<l1>)
// CHECK: [[VAR:%.+]] = moore.variable : <l1>
// CHECK: moore.output [[VAR]] : !moore.ref<l1>
module SubE;
   reg    a;
endmodule

// -----

// Make sure we recurse through expressions
// CHECK-LABEL: moore.module @SubExpr()
// CHECK: [[INSTRES:%.+]] = moore.instance "subF" @SubF() -> (x: !moore.ref<l8>)
// CHECK: [[READ:%.+]] = moore.read [[INSTRES]] : ref<l8>
// CHECK: [[C1:%.+]] = moore.constant 1 : l8
// CHECK: [[ADD:%.+]] = moore.add [[READ]], [[C1]] : l8
// CHECK: moore.assign %a, [[ADD]] : ref<l8>

module SubExpr;
  SubF subF();
  logic [7:0] a;
  assign a = subF.x + 8'd1;
endmodule

// CHECK-LABEL: moore.module private @SubF(out x : !moore.ref<l8>)
// CHECK: [[VAR:%.+]] = moore.variable : <l8>
// CHECK: moore.output [[VAR]] : !moore.ref<l8>
module SubF;
  logic [7:0] x;
endmodule

// Instances may reference each other's internals. The instance created first
// receives the outputs of the instance created after it.
// CHECK-LABEL: moore.module @CrossRefTop()
// CHECK: %a.x = moore.instance "a" @CrossRefA(b.y: %b.y: !moore.ref<l1>) -> (x: !moore.ref<l1>)
// CHECK: %b.y = moore.instance "b" @CrossRefB(a.x: %a.x: !moore.ref<l1>) -> (y: !moore.ref<l1>)
module CrossRefTop;
  CrossRefA a();
  CrossRefB b();
endmodule
module CrossRefA;
  logic x;
  assign x = CrossRefTop.b.y;
endmodule
module CrossRefB;
  logic y;
  assign y = CrossRefTop.a.x;
endmodule

// Calls of tasks of other instances pass the variables captured by the task
// through hierarchical ports.
// CHECK-LABEL: moore.module private @HierCallMonitor(
// CHECK: %count = moore.variable : <i32>
// CHECK: moore.instance "child" @HierCallChild({{.*}}mon.count: %count: !moore.ref<i32>)
// CHECK-LABEL: moore.coroutine private @fail(%arg0: !moore.ref<i32>)
// CHECK-LABEL: moore.module private @HierCallChild(
// CHECK-SAME: in %mon.count : !moore.ref<i32>
// CHECK: moore.call_coroutine @fail(%mon.count)
module HierCallTop(input logic clk);
  HierCallMonitor mon(.clk(clk));
endmodule
module HierCallMonitor(input logic clk);
  int count;
  task fail();
    count = count + 1;
  endtask
  HierCallChild child(.clk(clk));
endmodule
module HierCallChild(input logic clk);
  always @(posedge clk) HierCallTop.mon.fail();
endmodule

// References to variables in instances in generate blocks are distinguished by
// the names of the blocks.
// CHECK-LABEL: moore.module @GenRefTop(
// CHECK: moore.instance "mid" @GenRefMid() -> (gen_0.leaf.v: !moore.ref<l8>, gen_1.leaf.v: !moore.ref<l8>, named.leaf.v: !moore.ref<l8>)
// CHECK-LABEL: moore.module private @GenRefMid(
// CHECK-SAME: out gen_0.leaf.v : !moore.ref<l8>, out gen_1.leaf.v : !moore.ref<l8>, out named.leaf.v : !moore.ref<l8>
// CHECK: moore.instance "gen_0.leaf" @GenRefLeaf()
// CHECK: moore.instance "gen_1.leaf" @GenRefLeaf_0()
// CHECK: moore.instance "named.leaf" @GenRefLeaf_1()
module GenRefTop(output logic [7:0] a, b, c);
  GenRefMid mid();
  assign a = mid.gen[0].leaf.v;
  assign b = mid.gen[1].leaf.v;
  assign c = mid.named.leaf.v;
endmodule
module GenRefMid;
  for (genvar i = 0; i < 2; i++) begin : gen
    GenRefLeaf #(i) leaf();
  end
  if (1) begin : named
    GenRefLeaf #(2) leaf();
  end
endmodule
module GenRefLeaf #(parameter int P = 0);
  logic [7:0] v = P;
endmodule
