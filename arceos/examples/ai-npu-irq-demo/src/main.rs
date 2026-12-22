//! AeroTensor-G1 HBU interrupt demo.
//!
//! Programs the NPU/HBU MMIO model, triggers a hardware reduction through the
//! arrive-pulse register and waits for the GIC SPI interrupt raised by the
//! device. Build with `FEATURES=irq` so the GIC is initialized.

#![no_std]
#![no_main]

// Pull in axstd (and through it axruntime/_start).
#[cfg(feature = "axstd")]
extern crate axstd;

use core::sync::atomic::{AtomicU32, Ordering};

// AeroTensor-G1 NPU / HBU register block (kernel direct map).
const HBU_BASE: usize = 0xFFFF_0000_2000_0000;
const REG_HBU_GROUP_CFG: usize = 0x0000;
const REG_HBU_ARRIVE_PULSE: usize = 0x0004;
const REG_HBU_STATUS_MASK: usize = 0x0008;
const REG_HBU_REDUCE_CMD: usize = 0x0010;

// QEMU virt platform-bus IRQ window: dynamic sysbus device IRQs start at
// SPI 112, i.e. GIC interrupt ID 144 (SPI n = ID 32 + n); tile n -> 144 + n.
// (The G1 chip's own IRQ plan is SPI 64..79; the QEMU window differs.)
const HBU_IRQ_BASE: usize = 144;
const TILES: usize = 16;

static IRQ_COUNT: AtomicU32 = AtomicU32::new(0);

fn hbu_irq_handler() {
    // Reading the status register acknowledges the level-triggered IRQ.
    unsafe {
        mmio_read(REG_HBU_STATUS_MASK);
    }
    IRQ_COUNT.fetch_add(1, Ordering::SeqCst);
}

unsafe fn mmio_read(offset: usize) -> u32 {
    core::ptr::read_volatile((HBU_BASE + offset) as *const u32)
}

unsafe fn mmio_write(offset: usize, value: u32) {
    core::ptr::write_volatile((HBU_BASE + offset) as *mut u32, value);
}

#[unsafe(no_mangle)]
pub extern "C" fn main() {
    axstd::println!("[NPU-IRQ] AeroTensor-G1 HBU interrupt demo");
    axstd::println!(
        "[NPU-IRQ] registering GIC interrupt IDs {:#x}..{:#x}",
        HBU_IRQ_BASE,
        HBU_IRQ_BASE + TILES - 1
    );

    for tile in 0..TILES {
        if !axhal::irq::register(HBU_IRQ_BASE + tile, hbu_irq_handler) {
            axstd::println!("[NPU-IRQ] FAIL: register for IRQ {}", HBU_IRQ_BASE + tile);
            return;
        }
    }

    unsafe {
        // One node takes part in the barrier; its pulse completes the mask.
        mmio_write(REG_HBU_GROUP_CFG, 1);
        axstd::println!("[NPU-IRQ] triggering HBU arrive pulse (tile 0)");
        mmio_write(REG_HBU_ARRIVE_PULSE, 0);
    }

    let start = axstd::time::Instant::now();
    while IRQ_COUNT.load(Ordering::SeqCst) == 0 {
        if start.elapsed().as_millis() > 1000 {
            axstd::println!("[NPU-IRQ] FAIL: no interrupt within 1s");
            return;
        }
        core::hint::spin_loop();
    }

    let cmd = unsafe { mmio_read(REG_HBU_REDUCE_CMD) };
    let mask = unsafe { mmio_read(REG_HBU_STATUS_MASK) };
    axstd::println!("[NPU-IRQ] irq count   = {}", IRQ_COUNT.load(Ordering::SeqCst));
    axstd::println!("[NPU-IRQ] reduce_cmd = {:#x}", cmd);
    axstd::println!("[NPU-IRQ] status_mask = {:#x}", mask);

    if (cmd & (1 << 30)) != 0 {
        axstd::println!("[NPU-IRQ] PASS: HBU reduction interrupt verified");
    } else {
        axstd::println!("[NPU-IRQ] FAIL: reduction completion bit not set");
    }
}
