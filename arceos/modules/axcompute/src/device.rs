#![no_std]

use core::ptr::{read_volatile, write_volatile};

/// MMIO Base Address for AeroTensor-G1 Hardware Barrier Unit (HBU)
pub const HBU_REG_BASE: usize = 0xFFFF_0000_2000_0000;
/// MMIO Base Address for 16-Tile NPU Matrix Array
pub const NPU_TILE_BASE: usize = 0xFFFF_0000_2010_0000;
/// Stride between each NPU Tile (64KB)
pub const TILE_STRIDE: usize = 0x0001_0000;

// Global queue registers in the HBU block.
pub const REG_SQ_BASE: usize = 0x0100;
pub const REG_CQ_BASE: usize = 0x0108;
pub const REG_QUEUE_DEPTH: usize = 0x0110;
pub const REG_DEVICE_MAGIC: usize = 0x0118;
pub const AEROTENSOR_DEVICE_MAGIC: u32 = 0x4154_4E31; // "ATN1"
pub const REG_HBU_BARRIER_EPOCH: usize = 0x0028;
pub const REG_SMMU_ENABLE: usize = 0x0120;
pub const REG_SMMU_TABLE: usize = 0x0128;
pub const REG_SMMU_FAULT: usize = 0x0130;
pub const REG_SMMU_IOVA_BASE: usize = 0x0138;
pub const SMMU_TABLE_ENTRIES: usize = 1024;
pub const SMMU_PAGE_SHIFT: usize = 21; // 2 MiB pages

// Tile status bits.
pub const TILE_STATUS_DONE: u32 = 1 << 0;
pub const TILE_STATUS_ERROR: u32 = 1 << 1;

// GIC interrupt IDs assigned to the tile IRQs on the QEMU virt machine
// (platform-bus window starts at SPI 112, i.e. ID 144). On real G1 hardware
// the tiles are wired to SPI 64..79 instead.
pub const NPU_IRQ_BASE: usize = 144;

// Opcodes supported by AeroTensor Accelerator
pub const OP_NOP: u16 = 0;
pub const OP_MATMUL: u16 = 1;
pub const OP_REDUCE: u16 = 2;
pub const OP_MEMCPY: u16 = 3;

// Execution Flags
pub const FLAG_NONE: u16 = 0;
pub const FLAG_RELU: u16 = 1 << 0;
pub const FLAG_IRQ: u16 = 1 << 1;
pub const FLAG_SYNC: u16 = 1 << 2;
pub const FLAG_SW_EMULATE: u16 = 1 << 3;

// CQE Status Values
pub const CQE_STATUS_SUCCESS: u32 = 0;
pub const CQE_STATUS_PENDING: u32 = 0xFFFF_FFFF;
pub const CQE_STATUS_ERR_SHAPE: u32 = 1;
pub const CQE_STATUS_ERR_ALIGN: u32 = 2;

/// Submission Queue Entry (SQE) - 64 bytes aligned (1 cacheline)
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
pub struct AeroTensorSQE {
    pub opcode: u16,        // OP_MATMUL, OP_REDUCE, etc.
    pub flags: u16,         // FLAG_RELU, FLAG_IRQ, etc.
    pub tile_id: u8,        // Target NPU Tile (0..15)
    pub reserved0: [u8; 3],
    pub user_data: u64,     // Request tag/token for completion mapping
    pub src_a_pa: u64,      // Physical Address Matrix A
    pub src_b_pa: u64,      // Physical Address Matrix B
    pub dst_c_pa: u64,      // Physical Address Result C
    pub m: u32,             // Rows of A and C
    pub k: u32,             // Cols of A / Rows of B
    pub n: u32,             // Cols of B and C
    pub stride_a: u32,      // Row stride for A (in elements)
    pub stride_b: u32,      // Row stride for B (in elements)
    pub stride_c: u32,      // Row stride for C (in elements)
}

impl AeroTensorSQE {
    pub const fn empty() -> Self {
        Self {
            opcode: OP_NOP,
            flags: 0,
            tile_id: 0,
            reserved0: [0; 3],
            user_data: 0,
            src_a_pa: 0,
            src_b_pa: 0,
            dst_c_pa: 0,
            m: 0,
            k: 0,
            n: 0,
            stride_a: 0,
            stride_b: 0,
            stride_c: 0,
        }
    }

    pub fn new_matmul(
        tile_id: u8,
        src_a_pa: u64,
        src_b_pa: u64,
        dst_c_pa: u64,
        m: u32,
        k: u32,
        n: u32,
        relu: bool,
        user_data: u64,
    ) -> Self {
        let mut flags = FLAG_NONE;
        if relu {
            flags |= FLAG_RELU;
        }
        Self {
            opcode: OP_MATMUL,
            flags,
            tile_id,
            reserved0: [0; 3],
            user_data,
            src_a_pa,
            src_b_pa,
            dst_c_pa,
            m,
            k,
            n,
            stride_a: k,
            stride_b: n,
            stride_c: n,
        }
    }
}

/// Completion Queue Entry (CQE) - 16 bytes aligned
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug)]
pub struct AeroTensorCQE {
    pub user_data: u64,     // Echoes the SQE user_data tag
    pub status: u32,        // 0 = Success, 0xFFFF_FFFF = Pending
    pub cycle_count: u32,   // Hardware execution cycle count
}

impl AeroTensorCQE {
    pub const fn pending(user_data: u64) -> Self {
        Self {
            user_data,
            status: CQE_STATUS_PENDING,
            cycle_count: 0,
        }
    }

    pub const fn success(user_data: u64, cycles: u32) -> Self {
        Self {
            user_data,
            status: CQE_STATUS_SUCCESS,
            cycle_count: cycles,
        }
    }

    pub fn is_completed(&self) -> bool {
        self.status != CQE_STATUS_PENDING
    }
}

/// AeroTensor Device Controller Interface
pub struct AeroTensorDevice;

impl AeroTensorDevice {
    /// Ring the Doorbell for a specific NPU Tile to notify hardware of new work
    pub unsafe fn ring_doorbell(tile_id: u8, sq_tail: u32) {
        #[cfg(target_os = "none")]
        {
            let tile_doorbell = (NPU_TILE_BASE + (tile_id as usize * TILE_STRIDE) + 0x0004) as *mut u32;
            write_volatile(tile_doorbell, sq_tail);
        }
        #[cfg(not(target_os = "none"))]
        {
            let _ = (tile_id, sq_tail);
        }
    }

    /// Read Tile Status
    pub unsafe fn read_status(tile_id: u8) -> u32 {
        #[cfg(target_os = "none")]
        {
            let tile_status = (NPU_TILE_BASE + (tile_id as usize * TILE_STRIDE) + 0x0008) as *const u32;
            read_volatile(tile_status)
        }
        #[cfg(not(target_os = "none"))]
        {
            let _ = tile_id;
            0
        }
    }

    /// Whether a real AeroTensor NPU device is present (reads the magic
    /// register). On platforms without the device the read returns ~0.
    pub fn is_hardware_present() -> bool {
        #[cfg(all(target_os = "none", target_arch = "aarch64"))]
        {
            let magic = unsafe {
                read_volatile((HBU_REG_BASE + REG_DEVICE_MAGIC) as *const u32)
            };
            magic == AEROTENSOR_DEVICE_MAGIC
        }
        #[cfg(not(all(target_os = "none", target_arch = "aarch64")))]
        {
            false
        }
    }

    /// Program the submission/completion queue locations into the device.
    pub unsafe fn program_queue(sq_pa: u64, cq_pa: u64, depth: u32) {
        #[cfg(target_os = "none")]
        {
            write_volatile((HBU_REG_BASE + REG_SQ_BASE) as *mut u64, sq_pa);
            write_volatile((HBU_REG_BASE + REG_CQ_BASE) as *mut u64, cq_pa);
            write_volatile((HBU_REG_BASE + REG_QUEUE_DEPTH) as *mut u32, depth);
        }
        #[cfg(not(target_os = "none"))]
        {
            let _ = (sq_pa, cq_pa, depth);
        }
    }

    /// Program the SMMUv3 translation table (2 MiB pages) and enable IOVA
    /// translation for all device DMA. The table root is the only address the
    /// guest must pass as a physical address, just as with real hardware.
    pub unsafe fn enable_smmu(table_pa: u64, iova_base: u64) {
        write_volatile((HBU_REG_BASE + REG_SMMU_IOVA_BASE) as *mut u64, iova_base);
        write_volatile((HBU_REG_BASE + REG_SMMU_TABLE) as *mut u64, table_pa);
        write_volatile((HBU_REG_BASE + REG_SMMU_FAULT) as *mut u32, 1);
        write_volatile((HBU_REG_BASE + REG_SMMU_ENABLE) as *mut u32, 1);
    }

    /// Number of SMMU translation faults observed by the device.
    pub fn smmu_faults() -> u32 {
        #[cfg(all(target_os = "none", target_arch = "aarch64"))]
        {
            unsafe { read_volatile((HBU_REG_BASE + REG_SMMU_FAULT) as *const u32) }
        }
        #[cfg(not(all(target_os = "none", target_arch = "aarch64")))]
        {
            0
        }
    }

    /// Translate a kernel virtual address into the physical address the
    /// device uses for DMA.
    pub fn to_phys(addr: usize) -> u64 {
        axhal::mem::virt_to_phys(axhal::mem::VirtAddr::from(addr)).as_usize() as u64
    }

    /// Trigger an HBU arrive pulse for `tile_id` and wait for the barrier to
    /// release. Returns the number of barriers completed by the device.
    pub unsafe fn barrier_arrive(tile_id: u8, total_nodes: u8) -> u32 {
        let cfg = (HBU_REG_BASE + 0x0000) as *mut u32;
        let pulse = (HBU_REG_BASE + 0x0004) as *mut u32;
        let status = (HBU_REG_BASE + 0x0008) as *const u32;
        let epoch = (HBU_REG_BASE + REG_HBU_BARRIER_EPOCH) as *const u32;
        let clear = (HBU_REG_BASE + REG_HBU_BARRIER_EPOCH) as *mut u32;

        let start_epoch = read_volatile(epoch);
        write_volatile(cfg, total_nodes as u32);
        write_volatile(pulse, tile_id as u32);

        // Wait until this tile arrives or the barrier releases. The reduction
        // clears status_mask, so the epoch is the authoritative completion.
        while (read_volatile(status) & (1u32 << tile_id)) == 0 &&
              read_volatile(epoch) == start_epoch
        {
            core::hint::spin_loop();
        }
        // Barrier IRQ is level-triggered; reading status acknowledges it.
        let _ = read_volatile(status);
        let completed = read_volatile(epoch);
        write_volatile(clear, 1);
        completed
    }
}
