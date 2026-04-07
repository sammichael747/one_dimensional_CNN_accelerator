// ============================================================================
// Testbench: tb_conv1d_iterative
// Description: Verifies the iterative 1D convolution accelerator.
//
// Test Cases:
//   1. Kernel loading (5 taps)
//   2. First full convolution window — all 1.0 inputs
//   3. Sliding window — new sample = 2.0
//   4. All-negative window -> ReLU clamp
//   5. Mixed positive/negative
//
// Q8.8:  1.0 = 0x0100, 0.5 = 0x0080, 0.25 = 0x0040
//       -1.0 = 0xFF00, 2.0 = 0x0200, 3.0 = 0x0300
// ============================================================================

`timescale 1ns / 1ps

module tb_conv1d_iterative;

    localparam KERNEL_SIZE = 5;
    localparam DATA_WIDTH  = 16;
    localparam CLK_PERIOD  = 10;

    reg                         clk;
    reg                         rst_n;
    reg  signed [DATA_WIDTH-1:0] kernel_data;
    reg                         kernel_valid;
    reg                         kernel_last;
    reg  signed [DATA_WIDTH-1:0] data_in;
    reg                         data_valid;
    wire                        ready;
    wire signed [DATA_WIDTH-1:0] data_out;
    wire                        output_valid;

    conv1d_iterative #(
        .KERNEL_SIZE(KERNEL_SIZE),
        .DATA_WIDTH (DATA_WIDTH)
    ) dut (
        .clk          (clk),
        .rst_n        (rst_n),
        .kernel_data  (kernel_data),
        .kernel_valid (kernel_valid),
        .kernel_last  (kernel_last),
        .data_in      (data_in),
        .data_valid   (data_valid),
        .ready        (ready),
        .data_out     (data_out),
        .output_valid (output_valid)
    );

    initial clk = 0;
    always #(CLK_PERIOD/2) clk = ~clk;

    // ---- Helper tasks ----
    task load_kernel_tap(input signed [DATA_WIDTH-1:0] tap, input is_last);
        begin
            @(posedge clk);
            kernel_data  <= tap;
            kernel_valid <= 1'b1;
            kernel_last  <= is_last;
            @(posedge clk);
            kernel_valid <= 1'b0;
            kernel_last  <= 1'b0;
        end
    endtask

    task send_sample(input signed [DATA_WIDTH-1:0] sample);
        begin
            @(posedge clk);
            data_in    <= sample;
            data_valid <= 1'b1;
            @(posedge clk);
            data_valid <= 1'b0;
        end
    endtask

    task wait_for_output;
        begin
            @(posedge clk);
            while (!output_valid)
                @(posedge clk);
        end
    endtask

    // ---- Test infrastructure ----
    integer pass_count, fail_count;

    task check_output(input signed [DATA_WIDTH-1:0] exp, input [8*50-1:0] name);
        begin
            if (data_out === exp) begin
                $display("[PASS] %0s : got 0x%04h (%0d) = %0d.%0d Q8.8",
                    name, data_out, data_out, data_out/256, ((data_out%256)*100)/256);
                pass_count = pass_count + 1;
            end else begin
                $display("[FAIL] %0s : got 0x%04h (%0d), expected 0x%04h (%0d)",
                    name, data_out, data_out, exp, exp);
                fail_count = fail_count + 1;
            end
        end
    endtask

    // ---- Q8.8 constants ----
    localparam signed [15:0] Q_1_0     = 16'sh0100;
    localparam signed [15:0] Q_0_5     = 16'sh0080;
    localparam signed [15:0] Q_2_0     = 16'sh0200;
    localparam signed [15:0] Q_0_25    = 16'sh0040;
    localparam signed [15:0] Q_NEG_1_0 = -16'sh0100;
    localparam signed [15:0] Q_NEG_2_0 = -16'sh0200;
    localparam signed [15:0] Q_3_0     = 16'sh0300;

    // ---- Main stimulus ----
    initial begin
        $dumpfile("tb_conv1d_iterative.vcd");
        $dumpvars(0, tb_conv1d_iterative);

        pass_count = 0;
        fail_count = 0;

        rst_n        = 0;
        kernel_data  = 0;
        kernel_valid = 0;
        kernel_last  = 0;
        data_in      = 0;
        data_valid   = 0;
        #(CLK_PERIOD * 5);
        rst_n = 1;
        #(CLK_PERIOD * 2);

        $display("============================================================");
        $display("Testbench: conv1d_iterative (KERNEL_SIZE=%0d)", KERNEL_SIZE);
        $display("============================================================");

        // ================================================================
        // Load kernel: [1.0, 0.5, 0.25, 1.0, 2.0]
        // ================================================================
        $display("\n--- Loading kernel: [1.0, 0.5, 0.25, 1.0, 2.0] ---");
        load_kernel_tap(Q_1_0,  0);
        load_kernel_tap(Q_0_5,  0);
        load_kernel_tap(Q_0_25, 0);
        load_kernel_tap(Q_1_0,  0);
        load_kernel_tap(Q_2_0,  1);
        #(CLK_PERIOD * 2);

        // ================================================================
        // Test 1: All-ones input window
        //   Window = [1.0, 1.0, 1.0, 1.0, 1.0]
        //   Conv = 1*1 + 1*0.5 + 1*0.25 + 1*1 + 1*2 = 4.75
        //   ReLU(4.75) = 4.75 = 0x04C0
        // ================================================================
        $display("\n--- Test 1: All 1.0 inputs ---");
        send_sample(Q_1_0);
        send_sample(Q_1_0);
        send_sample(Q_1_0);
        send_sample(Q_1_0);
        send_sample(Q_1_0);

        wait_for_output;
        check_output(16'sh04C0, "All-ones conv = 4.75");

        // ================================================================
        // Test 2: Slide window, new sample = 2.0
        //   Window (newest first): [2.0, 1.0, 1.0, 1.0, 1.0]
        //   Conv = 2*1 + 1*0.5 + 1*0.25 + 1*1 + 1*2 = 5.75
        //   ReLU = 5.75 = 0x05C0
        // ================================================================
        $display("\n--- Test 2: Slide window, new = 2.0 ---");
        send_sample(Q_2_0);
        wait_for_output;
        check_output(16'sh05C0, "Slide +2.0 = 5.75");

        // ================================================================
        // Test 3: Slide again, new = 3.0
        //   Window: [3.0, 2.0, 1.0, 1.0, 1.0]
        //   Conv = 3*1 + 2*0.5 + 1*0.25 + 1*1 + 1*2 = 7.25
        //   = 0x0740
        // ================================================================
        $display("\n--- Test 3: Slide window, new = 3.0 ---");
        send_sample(Q_3_0);
        wait_for_output;
        check_output(16'sh0740, "Slide +3.0 = 7.25");

        // ================================================================
        // Test 4: Flush window with -1.0 values -> ReLU clamp
        //   Push 5x -1.0 to fill entire window
        //   Window: [-1, -1, -1, -1, -1]
        //   Conv = -1*(1+0.5+0.25+1+2) = -4.75
        //   ReLU(-4.75) = 0
        // ================================================================
        $display("\n--- Test 4: Flush with -1.0 -> ReLU clamp ---");
        send_sample(Q_NEG_1_0); wait_for_output;
        send_sample(Q_NEG_1_0); wait_for_output;
        send_sample(Q_NEG_1_0); wait_for_output;
        send_sample(Q_NEG_1_0); wait_for_output;
        send_sample(Q_NEG_1_0); wait_for_output;
        check_output(16'sh0000, "All -1.0 -> ReLU = 0");

        // ================================================================
        // Test 5: Mixed: push [3.0, -2.0, 1.0, 0.5, -1.0]
        //   After 5 shifts: window (newest first) = [-1.0, 0.5, 1.0, -2.0, 3.0]
        //   Conv = (-1)*1 + 0.5*0.5 + 1*0.25 + (-2)*1 + 3*2
        //        = -1 + 0.25 + 0.25 + (-2) + 6 = 3.5
        //   ReLU = 3.5 = 0x0380
        // ================================================================
        $display("\n--- Test 5: Mixed inputs ---");
        send_sample(Q_3_0);     wait_for_output;
        send_sample(Q_NEG_2_0); wait_for_output;
        send_sample(Q_1_0);     wait_for_output;
        send_sample(Q_0_5);     wait_for_output;
        send_sample(Q_NEG_1_0); wait_for_output;
        check_output(16'sh0380, "Mixed = 3.5");

        // ================================================================
        // Summary
        // ================================================================
        #(CLK_PERIOD * 5);
        $display("\n============================================================");
        $display("ITERATIVE: %0d PASSED, %0d FAILED out of %0d tests",
                 pass_count, fail_count, pass_count + fail_count);
        $display("============================================================");
        if (fail_count == 0)
            $display("*** ALL TESTS PASSED ***");
        else
            $display("*** SOME TESTS FAILED ***");
        $finish;
    end

    // Timeout
    initial begin
        #(CLK_PERIOD * 10000);
        $display("[TIMEOUT]");
        $finish;
    end

endmodule
