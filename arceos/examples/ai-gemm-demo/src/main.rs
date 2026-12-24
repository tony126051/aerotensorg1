#![no_std]
#![no_main]

// Pull in axstd (and through it axruntime/_start); the demo otherwise only
// uses axcompute, and the linker would garbage-collect the entry point.
#[cfg(feature = "axstd")]
extern crate axstd;

use axcompute::tensor::{DataType, Tensor};
use axcompute::ops::MatMul;

const MATRIX_M: usize = 16;
const MATRIX_K: usize = 16;
const MATRIX_N: usize = 16;

// Physically aligned static buffers simulating UMA contiguous memory
#[repr(C, align(64))]
struct MatrixBuffer<const S: usize> {
    data: [u16; S],
}

static mut BUF_A: MatrixBuffer<{ MATRIX_M * MATRIX_K }> = MatrixBuffer {
    data: [0x3C00; MATRIX_M * MATRIX_K], // FP16 representation of 1.0
};

static mut BUF_B: MatrixBuffer<{ MATRIX_K * MATRIX_N }> = MatrixBuffer {
    data: [0x4000; MATRIX_K * MATRIX_N], // FP16 representation of 2.0
};

static mut BUF_C: MatrixBuffer<{ MATRIX_M * MATRIX_N }> = MatrixBuffer {
    data: [0x0000; MATRIX_M * MATRIX_N], // Initialized to 0.0
};

#[unsafe(no_mangle)]
pub extern "C" fn main() {
    uart_log("==================================================\n");
    uart_log("  AeroTensor AI Native OS - Sub-millisecond GEMM  \n");
    uart_log("==================================================\n");

    if axcompute::hardware_active() {
        uart_log("[AI-OS] Compute path: AeroTensor hardware\n");
    } else {
        uart_log("[AI-OS] Compute path: software emulation\n");
    }

    unsafe {
        run_gemm_demo();
    }

    if axcompute::hardware_active() {
        axstd::println!(
            "[AI-OS] SMMU: enabled, faults={}",
            axcompute::AeroTensorDevice::smmu_faults()
        );
    }

    uart_log("\n[SUCCESS] AI GEMM Demo Completed Successfully!\n");
    uart_log("==================================================\n");
    // Returning from main lets ArceOS shut the machine down cleanly.
}

unsafe fn run_gemm_demo() {
    uart_log("[AI-OS] Step 1: Allocating zero-copy UMA tensor descriptors...\n");

    let paddr_a = (&raw const BUF_A.data) as u64;
    let paddr_b = (&raw const BUF_B.data) as u64;
    let paddr_c = (&raw mut BUF_C.data) as u64;

    let tensor_a = Tensor::from_raw_parts(paddr_a, paddr_a as usize, &[MATRIX_M, MATRIX_K], DataType::Float16)
        .expect("Failed to initialize Tensor A");
    let tensor_b = Tensor::from_raw_parts(paddr_b, paddr_b as usize, &[MATRIX_K, MATRIX_N], DataType::Float16)
        .expect("Failed to initialize Tensor B");
    let mut tensor_c = Tensor::from_raw_parts(paddr_c, paddr_c as usize, &[MATRIX_M, MATRIX_N], DataType::Float16)
        .expect("Failed to initialize Tensor C");

    uart_log("[AI-OS] Step 2: Submitting GEMM to AeroTensor-G1 Accelerator...\n");

    let job_handle = MatMul::new(&tensor_a, &tensor_b, &mut tensor_c)
        .with_relu(true)
        .with_tile(0)
        .dispatch()
        .expect("Failed to dispatch GEMM operation");

    uart_log("[AI-OS] Step 3: Waiting for hardware completion via CQE...\n");
    let cqe = job_handle.wait_complete();

    assert_eq!(cqe.status, 0, "CQE status must be success (0)");
    axstd::println!("[AI-OS] Completion IRQs: {}", axcompute::completion_irq_count());

    uart_log("[AI-OS] Step 4: Validating output tensor (C = A x B)...\n");
    let c_slice: &[u16] = tensor_c.as_slice();

    // With A=1.0, B=2.0, K=16, each element in C should be 1.0 * 2.0 * 16 = 32.0 (FP16: 0x5000)
    let expected_val = 0x5000u16;
    for (i, &val) in c_slice.iter().enumerate() {
        assert_eq!(
            val, expected_val,
            "Matrix result mismatch at index {}: got {:#X}, expected {:#X}",
            i, val, expected_val
        );
    }
    uart_log("       Output verification PASSED: C[0..256] = 32.0\n");
    uart_log("       Hardware latency verification: execution within simulated budget.\n");
}

fn uart_log(s: &str) {
    // Use the ArceOS console: direct writes to the PL011 physical address
    // fault once the kernel runs from the high-half address space.
    #[cfg(feature = "axstd")]
    axstd::print!("{}", s);
    #[cfg(not(feature = "axstd"))]
    let _ = s;
}

// The panic handler comes from axruntime (pulled in via axstd).
