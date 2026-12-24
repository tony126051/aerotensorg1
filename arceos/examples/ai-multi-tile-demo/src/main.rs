//! AeroTensor-G1 multi-tile dispatch + HBU barrier demo.
//!
//! Dispatches one GEMM to each of four NPU tiles, waits for their completion
//! IRQs, then synchronizes all four tiles through the HBU arrive barrier.

#![no_std]
#![no_main]

#[cfg(feature = "axstd")]
extern crate axstd;

use axcompute::ops::MatMul;
use axcompute::tensor::{DataType, Tensor};
use axcompute::{completion_irq_count, hardware_active};
use axcompute::device::AeroTensorDevice;

const TILES: usize = 4;
const DIM: usize = 16;

#[repr(C, align(64))]
struct MatrixBuffer {
    data: [u16; DIM * DIM],
}

static mut BUF_A: MatrixBuffer = MatrixBuffer { data: [0x3C00; DIM * DIM] }; // 1.0
static mut BUF_B: MatrixBuffer = MatrixBuffer { data: [0x4000; DIM * DIM] }; // 2.0
static mut BUF_C: [MatrixBuffer; TILES] = [
    MatrixBuffer { data: [0; DIM * DIM] },
    MatrixBuffer { data: [0; DIM * DIM] },
    MatrixBuffer { data: [0; DIM * DIM] },
    MatrixBuffer { data: [0; DIM * DIM] },
];

#[unsafe(no_mangle)]
pub extern "C" fn main() {
    axstd::println!("[MULTI-TILE] AeroTensor-G1 parallel tile + barrier demo");
    if !hardware_active() {
        axstd::println!("[MULTI-TILE] FAIL: NPU device not present");
        return;
    }

    unsafe {
        let a = Tensor::from_raw_parts(
            (&raw const BUF_A.data) as u64,
            (&raw const BUF_A.data) as usize,
            &[DIM, DIM],
            DataType::Float16,
        ).unwrap();
        let b = Tensor::from_raw_parts(
            (&raw const BUF_B.data) as u64,
            (&raw const BUF_B.data) as usize,
            &[DIM, DIM],
            DataType::Float16,
        ).unwrap();

        let mut handles = [None; TILES];
        for tile in 0..TILES {
            let mut c = Tensor::from_raw_parts(
                (&raw mut BUF_C[tile].data) as u64,
                (&raw mut BUF_C[tile].data) as usize,
                &[DIM, DIM],
                DataType::Float16,
            ).unwrap();
            handles[tile] = MatMul::new(&a, &b, &mut c)
                .with_tile(tile as u8)
                .dispatch()
                .ok();
            axstd::println!("[MULTI-TILE] dispatched tile {}", tile);
        }

        for tile in 0..TILES {
            let cqe = handles[tile].unwrap().wait_complete();
            assert_eq!(cqe.status, 0, "tile {} CQE failed", tile);
            assert_eq!(BUF_C[tile].data[0], 0x5000, "tile {} result mismatch", tile);
        }
        axstd::println!("[MULTI-TILE] all {} tile CQEs verified", TILES);
        axstd::println!("[MULTI-TILE] completion IRQs = {}", completion_irq_count());

        // Synchronize all four tiles through the HBU barrier.
        for tile in 0..TILES {
            AeroTensorDevice::barrier_arrive(tile as u8, TILES as u8);
        }
        axstd::println!("[MULTI-TILE] PASS: barrier released after {} tiles", TILES);
    }
}
