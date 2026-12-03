// RUN: circt-verilog --ir-moore %s | FileCheck %s
// REQUIRES: slang
//
// Internal issue in Slang v3 about jump depending on uninitialised value.
// UNSUPPORTED: valgrind

interface input_if(input logic clk);
  logic seen;
  assign seen = clk;
endinterface

// CHECK-LABEL: moore.module @InterfaceContinuousAssign(
// CHECK-SAME: in %[[CLKA:[^ ,]+]] : !moore.l1, in %[[CLKB:[^ ,]+]] : !moore.l1, out yA : !moore.l1, out yB : !moore.l1
module InterfaceContinuousAssign(input logic clkA, input logic clkB,
                                 output logic yA, output logic yB);
  input_if a(clkA);
  input_if b(clkB);
  assign yA = a.seen;
  assign yB = b.seen;

  // CHECK: %[[A_CLK:.+]] = moore.assigned_variable %[[CLKA]] : l1
  // CHECK: %[[A_SEEN:.+]] = moore.assigned_variable %[[A_CLK]] : l1
  // CHECK: %[[B_CLK:.+]] = moore.assigned_variable %[[CLKB]] : l1
  // CHECK: %[[B_SEEN:.+]] = moore.assigned_variable %[[B_CLK]] : l1
  // CHECK: moore.output %[[A_SEEN]], %[[B_SEEN]] : !moore.l1, !moore.l1
endmodule

interface sample_if(input logic clk);
  logic sampled;
  always_comb sampled = clk;
endinterface

// CHECK-LABEL: moore.module @InterfaceProceduralAssign(
// CHECK-SAME: in %[[CLK:[^ ,]+]] : !moore.l1, out y : !moore.l1
module InterfaceProceduralAssign(input logic clk, output logic y);
  sample_if vif(clk);
  assign y = vif.sampled;

  // CHECK: %[[INNER_CLK:.+]] = moore.net wire : <l1>
  // CHECK: %[[SAMPLED:.+]] = moore.variable : <l1>
  // CHECK: moore.assign %[[INNER_CLK]], %[[CLK]] : ref<l1>
  // CHECK: moore.procedure always_comb {
  // CHECK:   %[[CLK_READ:.+]] = moore.read %[[INNER_CLK]] : ref<l1>
  // CHECK:   moore.blocking_assign %[[SAMPLED]], %[[CLK_READ]] : l1
  // CHECK:   moore.return
  // CHECK: }
  // CHECK: %[[SAMPLED_READ:.+]] = moore.read %[[SAMPLED]] : ref<l1>
  // CHECK: moore.output %[[SAMPLED_READ]] : !moore.l1
endmodule

interface expr_if(input logic a);
  logic seen;
  assign seen = a;
endinterface

// CHECK-LABEL: moore.module @InterfaceInputExpression(
module InterfaceInputExpression(input logic x, input logic y, output logic z);
  expr_if e(x & y);
  assign z = e.seen;

  // CHECK: %[[A:.+]] = moore.assigned_variable %[[AND:.+]] : l1
  // CHECK: %[[SEEN:.+]] = moore.assigned_variable %[[A]] : l1
  // CHECK: %[[AND]] = moore.and
endmodule

interface out_if(output logic o);
  assign o = 1'b1;
endinterface

// CHECK-LABEL: moore.module @InterfaceOutputPort(
module InterfaceOutputPort(output logic z);
  logic w;
  out_if e(w);
  assign z = w;

  // CHECK: %[[ONE:.+]] = moore.constant 1 : l1
  // CHECK: %w = moore.assigned_variable %[[O:.+]] : l1
  // CHECK: %[[O]] = moore.assigned_variable %[[ONE]] : l1
endmodule

interface wide_out_if(output logic [7:0] o);
  assign o = 8'hff;
endinterface

// CHECK-LABEL: moore.module @InterfaceOutputConversion(
module InterfaceOutputConversion(output logic [15:0] z);
  logic [15:0] w;
  wide_out_if e(w);
  assign z = w;

  // CHECK: %w = moore.assigned_variable %[[EXT:.+]] : l16
  // CHECK: %[[O:.+]] = moore.assigned_variable {{.+}} : l8
  // CHECK: %[[EXT]] = moore.zext %[[O]] : l8 -> l16
endmodule

// Hierarchical references to the ports and members of an interface instance
// inside a module instance are exposed as outputs of the module. Input ports of
// an interface instance connected to such references are driven once the
// module instance has been created.
interface hier_if(input logic clk_i);
  logic valid;
endinterface

// CHECK-LABEL: moore.module private @HierIfChild(
// CHECK-SAME: out u_if.clk_i : !moore.ref<l1>, out u_if.valid : !moore.ref<l1>
module HierIfChild(input logic clk, input logic en);
  hier_if u_if(.clk_i(clk));
  assign u_if.valid = en;
  // CHECK: %[[CLK:.+]] = moore.net wire %clk : <l1>
  // CHECK: %[[VALID:.+]] = moore.variable : <l1>
  // CHECK: moore.output %[[CLK]], %[[VALID]] : !moore.ref<l1>, !moore.ref<l1>
endmodule

interface hier_status_if(input logic clk_i, input logic valid);
  logic seen;
  assign seen = valid;
endinterface

// CHECK-LABEL: moore.module @HierIfTop(
module HierIfTop(input logic clk, input logic en, output logic clk_o,
                 output logic seen);
  HierIfChild u_child(.clk(clk), .en(en));
  assign clk_o = u_child.u_if.clk_i;
  hier_status_if u_status(.clk_i(u_child.u_if.clk_i),
                          .valid(u_child.u_if.valid));
  assign seen = u_status.seen;
  // CHECK: %[[STATUS_CLK:.+]] = moore.assigned_variable %[[CLK_READ:.+]] : l1
  // CHECK: %[[STATUS_VALID:.+]] = moore.assigned_variable %[[VALID_READ:.+]] : l1
  // CHECK: %[[SEEN:.+]] = moore.assigned_variable %[[STATUS_VALID]] : l1
  // CHECK: %[[CHILD_CLK:.+]], %[[CHILD_VALID:.+]] = moore.instance "u_child" @HierIfChild(
  // CHECK: %[[CLK_READ]] = moore.read %[[CHILD_CLK]] : ref<l1>
  // CHECK: %[[VALID_READ]] = moore.read %[[CHILD_VALID]] : ref<l1>
  // CHECK: moore.output %[[CLK_READ]], %[[SEEN]] : !moore.l1, !moore.l1
endmodule

interface conv_if(input logic clk);
  logic seen;
  assign seen = clk;
endinterface

// Input ports of interface instances connected to expressions that are not
// lvalues of the port's type, such as a `bit` connected to a `logic` port, are
// driven with the expression.
// CHECK-LABEL: moore.module @InterfacePortConversion(
module InterfacePortConversion(input bit clk, output logic seen);
  conv_if u_if(.clk(clk));
  assign seen = u_if.seen;
  // CHECK: %[[IF_CLK:.+]] = moore.assigned_variable %[[CONV:.+]] : l1
  // CHECK: %[[SEEN:.+]] = moore.assigned_variable %[[IF_CLK]] : l1
  // CHECK: %[[CONV]] = moore.int_to_logic %clk : i1
  // CHECK: moore.output %[[SEEN]] : !moore.l1
endmodule

// Arrays of interface instances are expanded instance by instance, and can be
// connected to ports of arrays of interfaces, which are flattened for each
// instance in the array.
interface arr_if;
  logic [7:0] data;
  modport src(output data);
  modport dst(input data);
endinterface

// CHECK-LABEL: moore.module private @ArrIfProducer(
// CHECK-SAME: in %ports_0_data : !moore.ref<l8>, in %ports_1_data : !moore.ref<l8>
module ArrIfProducer(arr_if.src ports [2]);
  assign ports[0].data = 8'h10;
  assign ports[1].data = 8'h11;
endmodule

// CHECK-LABEL: moore.module private @ArrIfConsumer(
// CHECK-SAME: in %ports_0_data : !moore.l8, in %ports_1_data : !moore.l8
module ArrIfConsumer(arr_if.dst ports [2], output logic [7:0] sum);
  // CHECK: moore.add %ports_0_data, %ports_1_data
  assign sum = ports[0].data + ports[1].data;
endmodule

// CHECK-LABEL: moore.module @ArrIfTop(
module ArrIfTop(output logic [7:0] sum);
  // CHECK: %buses_0_data = moore.variable : <l8>
  // CHECK: %buses_1_data = moore.variable : <l8>
  // CHECK: moore.instance "p" @ArrIfProducer(ports_0_data: %buses_0_data: !moore.ref<l8>, ports_1_data: %buses_1_data: !moore.ref<l8>)
  // CHECK: [[DATA0:%.+]] = moore.read %buses_0_data
  // CHECK: [[DATA1:%.+]] = moore.read %buses_1_data
  // CHECK: moore.instance "c" @ArrIfConsumer(ports_0_data: [[DATA0]]: !moore.l8, ports_1_data: [[DATA1]]: !moore.l8)
  arr_if buses [2] ();
  ArrIfProducer p(.ports(buses));
  ArrIfConsumer c(.ports(buses), .sum(sum));
endmodule

interface init_if(input logic clk);
  int count = 1;
  wire [7:0] w = 8'd42;
  always @(posedge clk) count--;
endinterface

// Initializers of variables and nets in interfaces are preserved.
// CHECK-LABEL: moore.module @InterfaceInitializers(
module InterfaceInitializers(input logic clk, output int y,
                             output logic [7:0] z);
  // CHECK-DAG: [[C1:%.+]] = moore.constant 1 : i32
  // CHECK-DAG: [[C42:%.+]] = moore.constant 42 : l8
  // CHECK-DAG: %i_count = moore.variable [[C1]] : <i32>
  // CHECK-DAG: %i_w = moore.assigned_variable [[C42]] : l8
  init_if i(clk);
  assign y = i.count;
  assign z = i.w;
endmodule

// A modport output does not drive the interface member by itself. The member
// is passed by reference, and is only driven by the regular output port here.
interface pass_if;
  logic [7:0] data;
  modport src(output data);
endinterface

// CHECK-LABEL: moore.module private @PassUser(
// CHECK-SAME: in %bus_data : !moore.ref<l8>, out data : !moore.l8
module PassUser(pass_if.src bus, output logic [7:0] data);
  assign data = 8'h42;
endmodule

// CHECK-LABEL: moore.module @PassTop(
module PassTop(output logic [7:0] data);
  // CHECK: %bus_data = moore.variable : <l8>
  // CHECK: %u.data = moore.instance "u" @PassUser(bus_data: %bus_data: !moore.ref<l8>) -> (data: !moore.l8)
  // CHECK-NOT: moore.assign %bus_data
  // CHECK: moore.assign %bus_data, %u.data : ref<l8>
  // CHECK-NOT: moore.assign %bus_data
  // CHECK: moore.output
  pass_if bus ();
  PassUser u(.bus(bus), .data(bus.data));
  assign data = bus.data;
endmodule
