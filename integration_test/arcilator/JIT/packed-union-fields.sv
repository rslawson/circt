// REQUIRES: slang
// REQUIRES: arcilator-jit
// RUN: circt-verilog %s | arcilator --run --jit-entry=top_main | FileCheck %s

// Packed unions reinterpret their bits through each of their members, such as
// the formats of an instruction.

typedef struct packed {
  logic [6:0] funct7;
  logic [4:0] rs2;
  logic [4:0] rs1;
  logic [2:0] funct3;
  logic [4:0] rd;
  logic [6:0] opcode;
} rtype_t;

typedef struct packed {
  logic [11:0] imm12;
  logic [4:0] rs1;
  logic [2:0] funct3;
  logic [4:0] rd;
  logic [6:0] opcode;
} itype_t;

typedef struct packed {
  logic [4:0] rs3;
  logic [1:0] fmt;
  logic [4:0] rs2;
  logic [4:0] rs1;
  logic [2:0] rm;
  logic [4:0] rd;
  logic [6:0] opcode;
} r4type_t;

typedef struct packed {
  union packed {
    rtype_t rtype;
    itype_t itype;
    r4type_t r4type;
    logic [31:0] bits;
  } t;
} instr_t;

module Decode(input logic [31:0] raw, output logic [11:0] imm12,
              output logic [4:0] rs3, output logic [6:0] funct7,
              output logic [31:0] reencoded);
  instr_t instr;
  assign instr = raw;
  assign imm12 = instr.t.itype.imm12;
  assign rs3 = instr.t.r4type.rs3;
  assign funct7 = instr.t.rtype.funct7;
  instr_t out;
  always_comb begin
    out.t.itype = instr.t.itype;
    out.t.itype.imm12 = imm12 + 12'h1;
  end
  assign reencoded = out.t.bits;
endmodule

module top;
  logic [31:0] raw;
  logic [11:0] imm12;
  logic [4:0] rs3;
  logic [6:0] funct7;
  logic [31:0] reencoded;
  Decode d(.raw, .imm12, .rs3, .funct7, .reencoded);
  initial begin
    raw = 32'h60002573;  // csrr a0, 0x600
    #1;
    // CHECK: imm12=600 rs3=0c funct7=30 reencoded=60102573
    $display("imm12=%h rs3=%h funct7=%h reencoded=%h", imm12, rs3, funct7, reencoded);
  end
endmodule
