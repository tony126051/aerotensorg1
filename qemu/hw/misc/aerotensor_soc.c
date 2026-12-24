/*
 * AeroTensor-G1 SoC model: HBU (hardware barrier / reduction tree) and the
 * NPU tile array with a working GEMM engine.
 *
 * Register map (device base, 2 MB):
 *
 *   HBU block
 *     0x0000  GROUP_CFG       (rw) nodes participating in the barrier
 *     0x0004  ARRIVE_PULSE    (w)  tile id arrives at the barrier
 *     0x0008  STATUS_MASK     (r)  reading acknowledges completion IRQs
 *     0x0010  REDUCE_CMD      (rw) bit 30 = done, bit 31 = start manually
 *     0x0018  REDUCE_SRC_PA   (rw)
 *     0x0020  REDUCE_LEN      (rw)
 *     0x0028  BARRIER_EPOCH   (rw) barrier completion count; w1 clears done
 *     0x0100  SQ_BASE         (rw) submission queue physical address
 *     0x0108  CQ_BASE         (rw) completion queue physical address
 *     0x0110  QUEUE_DEPTH    (rw) ring size in entries
 *     0x0118  DEVICE_MAGIC   (ro) AEROTENSOR_DEVICE_MAGIC when the device exists
 *
 *   SMMUv3 translation block (applied to SQ/CQ and all SQE buffers)
 *     0x0120  SMMU_ENABLE    (rw) 1 = translate IOVA via the page table
 *     0x0128  SMMU_TABLE     (rw) physical address of the 2 MiB page table
 *     0x0130  SMMU_FAULT     (rw) translation fault count; w1 clears
 *     0x0138  SMMU_IOVA_BASE (rw) base IOVA covered by the table
 *
 *   Tile block (tile i at 0x100000 + i * 0x10000)
 *     0x0004  DOORBELL       (w)  sq_tail after storing a new SQE
 *     0x0008  STATUS         (r)  bit 0 = done, bit 1 = error;
 *                                 reading acknowledges the completion IRQ
 *
 * The SQE/CQE layout mirrors arceos modules/axcompute/src/device.rs.
 */

#include "qemu/osdep.h"
#include "qemu/log.h"
#include "hw/sysbus.h"
#include "hw/irq.h"
#include "hw/qdev-properties.h"
#include "qemu/module.h"
#include "sysemu/dma.h"
#include "exec/address-spaces.h"

#define TYPE_AEROTENSOR_SOC "aerotensor-soc"
#define AEROTENSOR_SOC(obj) OBJECT_CHECK(AeroTensorSoCState, (obj), TYPE_AEROTENSOR_SOC)

#define REG_HBU_GROUP_CFG       0x0000
#define REG_HBU_ARRIVE_PULSE    0x0004
#define REG_HBU_STATUS_MASK     0x0008
#define REG_HBU_REDUCE_CMD      0x0010
#define REG_HBU_REDUCE_SRC_PA   0x0018
#define REG_HBU_REDUCE_LEN      0x0020
#define REG_HBU_BARRIER_EPOCH   0x0028

#define REG_SQ_BASE             0x0100
#define REG_CQ_BASE             0x0108
#define REG_QUEUE_DEPTH         0x0110
#define REG_DEVICE_MAGIC        0x0118
#define REG_SMMU_ENABLE         0x0120
#define REG_SMMU_TABLE          0x0128
#define REG_SMMU_FAULT          0x0130
#define REG_SMMU_IOVA_BASE      0x0138

#define AEROTENSOR_DEVICE_MAGIC 0x41544E31u /* "ATN1" */
#define SMMU_TABLE_ENTRIES      1024
#define SMMU_PAGE_SHIFT         21          /* 2 MiB pages */

#define TILE_BLOCK_BASE         0x100000
#define TILE_BLOCK_STRIDE       0x10000
#define NUM_TILES               16
#define REG_TILE_DOORBELL       0x0004
#define REG_TILE_STATUS         0x0008

#define TILE_STATUS_DONE        (1u << 0)
#define TILE_STATUS_ERROR       (1u << 1)

#define AXC_OP_MATMUL           1
#define AXC_FLAG_RELU           (1u << 0)
#define AXC_CQE_SUCCESS        0
#define AXC_CQE_ERR_SHAPE      1
#define AXC_CQE_ERR_ALIGN      2

// Must match axcompute::device::AeroTensorSQE (64 bytes).
typedef struct {
    uint16_t opcode;
    uint16_t flags;
    uint8_t  tile_id;
    uint8_t  reserved0[3];
    uint64_t user_data;
    uint64_t src_a_pa;
    uint64_t src_b_pa;
    uint64_t dst_c_pa;
    uint32_t m;
    uint32_t k;
    uint32_t n;
    uint32_t stride_a;
    uint32_t stride_b;
    uint32_t stride_c;
} AeroTensorSQE;

// Must match axcompute::device::AeroTensorCQE (16 bytes).
typedef struct {
    uint64_t user_data;
    uint32_t status;
    uint32_t cycle_count;
} AeroTensorCQE;

QEMU_BUILD_BUG_ON(sizeof(AeroTensorSQE) != 64);
QEMU_BUILD_BUG_ON(sizeof(AeroTensorCQE) != 16);

typedef struct {
    SysBusDevice parent_obj;
    MemoryRegion iomem;
    qemu_irq irq[NUM_TILES];
    uint64_t addr;    // MMIO base address assigned by the machine

    uint32_t group_cfg;
    uint32_t status_mask;
    uint32_t reduce_cmd;
    uint64_t reduce_src_pa;
    uint64_t reduce_len;
    uint32_t irq_level_mask; // tiles whose IRQ line is asserted
    uint32_t barrier_epoch;  // number of completed HBU barriers

    uint64_t sq_base;
    uint64_t cq_base;
    uint32_t queue_depth;
    uint32_t cq_prod;        // free-running CQE count (index = cq_prod % depth)
    uint32_t tile_status[NUM_TILES];
    uint32_t tile_jobs[NUM_TILES]; // submitted jobs per tile

    uint32_t smmu_enabled;
    uint64_t smmu_table;
    uint64_t smmu_iova_base;
    uint32_t smmu_faults;
} AeroTensorSoCState;

// Drive the IRQ lines from irq_level_mask. The lines stay asserted until the
// guest acknowledges by reading the status register (level-triggered SPIs
// would otherwise lose a short pulse).
static void aerotensor_update_irqs(AeroTensorSoCState *s) {
    for (int i = 0; i < NUM_TILES; i++) {
        qemu_set_irq(s->irq[i], (s->irq_level_mask >> i) & 1);
    }
}

/* --- FP16 helpers (same semantics as axcompute's software path) ---------- */

static float aerotensor_f16_to_f32(uint16_t h) {
    uint32_t sign = (h >> 15) & 1;
    uint32_t exp = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FF;
    uint32_t bits;

    if (exp == 0) {
        if (mant == 0) {
            bits = sign << 31;
        } else {
            int e = 0;
            while ((mant & 0x400) == 0) {
                mant <<= 1;
                e++;
            }
            mant &= 0x3FF;
            bits = (sign << 31) | ((127 - 15 - e) << 23) | (mant << 13);
        }
    } else if (exp == 0x1F) {
        bits = (sign << 31) | (0xFFu << 23) | (mant << 13);
    } else {
        bits = (sign << 31) | ((exp + 112) << 23) | (mant << 13);
    }

    union { uint32_t u; float f; } v = { .u = bits };
    return v.f;
}

static uint16_t aerotensor_f32_to_f16(float f) {
    union { float f; uint32_t u; } v = { .f = f };
    uint32_t bits = v.u;
    uint32_t sign = (bits >> 31) & 1;
    int32_t exp = ((bits >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = bits & 0x7FFFFF;

    if (((bits >> 23) & 0xFF) == 0xFF) {
        return (uint16_t)((sign << 15) | (0x1F << 10) | (mant ? 0x200 : 0));
    }
    if (exp >= 31) {
        return (uint16_t)((sign << 15) | (0x1F << 10));
    }
    if (exp <= 0) {
        if (exp < -10) {
            return (uint16_t)(sign << 15);
        }
        mant |= 0x800000;
        return (uint16_t)((sign << 15) | (mant >> (14 - exp)));
    }

    uint32_t half_mant = mant >> 13;
    uint32_t rem = mant & 0x1FFF;
    if (rem > 0x1000 || (rem == 0x1000 && (half_mant & 1))) {
        half_mant++;
        if (half_mant == 0x400) {
            half_mant = 0;
            exp++;
            if (exp >= 31) {
                return (uint16_t)((sign << 15) | (0x1F << 10));
            }
        }
    }
    return (uint16_t)((sign << 15) | (exp << 10) | half_mant);
}

/* --- SMMUv3 address translation ----------------------------------------- */

// Translate an IOVA (kernel virtual address) into a physical address using
// the guest-provided 2 MiB page table. Returns false on any translation fault.
static bool aerotensor_smmu_translate(AeroTensorSoCState *s, uint64_t iova,
                                      uint64_t *pa) {
    if (!s->smmu_enabled) {
        *pa = iova;
        return true;
    }
    if (iova < s->smmu_iova_base) {
        s->smmu_faults++;
        return false;
    }
    uint64_t idx = (iova - s->smmu_iova_base) >> SMMU_PAGE_SHIFT;
    if (idx >= SMMU_TABLE_ENTRIES) {
        s->smmu_faults++;
        return false;
    }
    uint64_t desc = 0;
    if (dma_memory_read(&address_space_memory,
                        s->smmu_table + idx * sizeof(desc), &desc, sizeof(desc),
                        MEMTXATTRS_UNSPECIFIED) != MEMTX_OK || !(desc & 1)) {
        s->smmu_faults++;
        return false;
    }
    *pa = (desc & ~0xFFFULL) | (iova & ((1ULL << SMMU_PAGE_SHIFT) - 1));
    return true;
}

/* --- GEMM engine --------------------------------------------------------- */

static uint32_t aerotensor_execute_matmul(const AeroTensorSQE *sqe) {
    uint64_t m = sqe->m, k = sqe->k, n = sqe->n;
    uint64_t sa = sqe->stride_a, sb = sqe->stride_b, sc = sqe->stride_c;

    if (m == 0 || k == 0 || n == 0 || m > 4096 || n > 4096 || k > 4096 ||
        sa < k || sb < n || sc < n) {
        return AXC_CQE_ERR_SHAPE;
    }
    if (sqe->src_a_pa == 0 || sqe->src_b_pa == 0 || sqe->dst_c_pa == 0) {
        return AXC_CQE_ERR_ALIGN;
    }

    uint64_t a_bytes = m * sa * sizeof(uint16_t);
    uint64_t b_bytes = k * sb * sizeof(uint16_t);
    uint64_t c_bytes = m * sc * sizeof(uint16_t);

    uint16_t *a = g_malloc(a_bytes);
    uint16_t *b = g_malloc(b_bytes);
    uint16_t *c = g_malloc(c_bytes);
    uint32_t status = AXC_CQE_SUCCESS;

    if (dma_memory_read(&address_space_memory, sqe->src_a_pa, a, a_bytes,
                        MEMTXATTRS_UNSPECIFIED) != MEMTX_OK ||
        dma_memory_read(&address_space_memory, sqe->src_b_pa, b, b_bytes,
                        MEMTXATTRS_UNSPECIFIED) != MEMTX_OK ||
        dma_memory_read(&address_space_memory, sqe->dst_c_pa, c, c_bytes,
                        MEMTXATTRS_UNSPECIFIED) != MEMTX_OK) {
        status = AXC_CQE_ERR_ALIGN;
        goto out;
    }

    bool relu = (sqe->flags & AXC_FLAG_RELU) != 0;
    for (uint64_t i = 0; i < m; i++) {
        for (uint64_t j = 0; j < n; j++) {
            float sum = 0.0f;
            for (uint64_t p = 0; p < k; p++) {
                sum += aerotensor_f16_to_f32(a[i * sa + p]) *
                       aerotensor_f16_to_f32(b[p * sb + j]);
            }
            if (relu && sum < 0.0f) {
                sum = 0.0f;
            }
            c[i * sc + j] = aerotensor_f32_to_f16(sum);
        }
    }

    if (dma_memory_write(&address_space_memory, sqe->dst_c_pa, c, c_bytes,
                         MEMTXATTRS_UNSPECIFIED) != MEMTX_OK) {
        status = AXC_CQE_ERR_ALIGN;
    }

out:
    g_free(a);
    g_free(b);
    g_free(c);
    return status;
}

static void aerotensor_handle_doorbell(AeroTensorSoCState *s, int tile,
                                       uint32_t sq_tail) {
    AeroTensorSQE sqe;
    AeroTensorCQE cqe = { 0 };
    uint32_t status = TILE_STATUS_ERROR;

    uint64_t sq_pa = 0, cq_pa = 0;
    if (!s->sq_base || !s->cq_base || s->queue_depth == 0 ||
        !aerotensor_smmu_translate(s, s->sq_base, &sq_pa) ||
        !aerotensor_smmu_translate(s, s->cq_base, &cq_pa)) {
        qemu_log_mask(LOG_GUEST_ERROR,
                      "aerotensor: doorbell before queue setup or SMMU fault\n");
        s->tile_status[tile] = TILE_STATUS_ERROR | TILE_STATUS_DONE;
        s->irq_level_mask |= (1u << tile);
        aerotensor_update_irqs(s);
        return;
    }

    uint32_t idx = (sq_tail + s->queue_depth - 1) % s->queue_depth;
    if (dma_memory_read(&address_space_memory,
                        sq_pa + (uint64_t)idx * sizeof(sqe), &sqe,
                        sizeof(sqe), MEMTXATTRS_UNSPECIFIED) != MEMTX_OK) {
        qemu_log_mask(LOG_GUEST_ERROR, "aerotensor: bad SQE address\n");
        cqe.status = AXC_CQE_ERR_ALIGN;
    } else {
        cqe.user_data = sqe.user_data;
        if (sqe.opcode == AXC_OP_MATMUL) {
            // The SQE holds IOVAs; translate all three buffers before DMA.
            uint64_t a_pa, b_pa, c_pa;
            if (aerotensor_smmu_translate(s, sqe.src_a_pa, &a_pa) &&
                aerotensor_smmu_translate(s, sqe.src_b_pa, &b_pa) &&
                aerotensor_smmu_translate(s, sqe.dst_c_pa, &c_pa)) {
                sqe.src_a_pa = a_pa;
                sqe.src_b_pa = b_pa;
                sqe.dst_c_pa = c_pa;
                cqe.status = aerotensor_execute_matmul(&sqe);
                cqe.cycle_count = MAX(16, 2 * sqe.m * sqe.n * sqe.k / 64);
            } else {
                qemu_log_mask(LOG_GUEST_ERROR, "aerotensor: SMMU fault on SQE buffer\n");
                cqe.status = AXC_CQE_ERR_ALIGN;
            }
        } else {
            cqe.status = AXC_CQE_SUCCESS;
            cqe.cycle_count = 1;
        }
        if (cqe.status == AXC_CQE_SUCCESS) {
            status = TILE_STATUS_DONE;
        }
    }

    if (dma_memory_write(&address_space_memory,
                         cq_pa + (uint64_t)(s->cq_prod % s->queue_depth) *
                         sizeof(cqe), &cqe, sizeof(cqe),
                         MEMTXATTRS_UNSPECIFIED) != MEMTX_OK) {
        qemu_log_mask(LOG_GUEST_ERROR, "aerotensor: bad CQE address\n");
    }
    s->cq_prod++;
    s->tile_jobs[tile]++;
    s->tile_status[tile] = status;

    // Notify the guest that a CQE is available; reading STATUS acknowledges.
    s->irq_level_mask |= (1u << tile);
    aerotensor_update_irqs(s);
}

/* --- MMIO ---------------------------------------------------------------- */

static uint64_t aerotensor_read(void *opaque, hwaddr offset, unsigned size) {
    AeroTensorSoCState *s = (AeroTensorSoCState *)opaque;

    if (offset >= TILE_BLOCK_BASE) {
        int tile = (offset - TILE_BLOCK_BASE) / TILE_BLOCK_STRIDE;
        hwaddr reg = offset & (TILE_BLOCK_STRIDE - 1);
        if (tile >= NUM_TILES) {
            return 0;
        }
        if (reg == REG_TILE_STATUS) {
            // Reading the status acknowledges the completion IRQ.
            s->irq_level_mask &= ~(1u << tile);
            aerotensor_update_irqs(s);
            return s->tile_status[tile];
        }
        return 0;
    }

    switch (offset) {
        case REG_HBU_GROUP_CFG:     return s->group_cfg;
        case REG_HBU_STATUS_MASK:
            // Reading the status register acknowledges the completion IRQs.
            s->irq_level_mask = 0;
            aerotensor_update_irqs(s);
            return s->status_mask;
        case REG_HBU_REDUCE_CMD:    return s->reduce_cmd;
        case REG_HBU_REDUCE_SRC_PA: return s->reduce_src_pa;
        case REG_HBU_REDUCE_LEN:    return s->reduce_len;
        case REG_HBU_BARRIER_EPOCH: return s->barrier_epoch;
        case REG_SQ_BASE:          return s->sq_base;
        case REG_CQ_BASE:          return s->cq_base;
        case REG_QUEUE_DEPTH:      return s->queue_depth;
        case REG_DEVICE_MAGIC:     return AEROTENSOR_DEVICE_MAGIC;
        case REG_SMMU_ENABLE:      return s->smmu_enabled;
        case REG_SMMU_TABLE:       return s->smmu_table;
        case REG_SMMU_FAULT:       return s->smmu_faults;
        case REG_SMMU_IOVA_BASE:   return s->smmu_iova_base;
        default:                   return 0;
    }
}

static void aerotensor_execute_hardware_reduction(AeroTensorSoCState *s) {
    // 模擬 UMA 硬體加法樹：直接存取系統共享實體記憶體空間
    if (s->reduce_src_pa >= 0x40000000 && s->reduce_len > 0) {
        // 確保實體位址落在 UMA 記憶體區間內
        uint16_t *buf = g_malloc(s->reduce_len);
        dma_memory_read(&address_space_memory, s->reduce_src_pa, buf, s->reduce_len, MEMTXATTRS_UNSPECIFIED);

        // 模擬 FP16 加總歸納運算
        for (size_t i = 0; i < s->reduce_len / 2; i++) {
            buf[i] = buf[i] * (s->group_cfg & 0xFF); // 模擬累加權重
        }

        dma_memory_write(&address_space_memory, s->reduce_src_pa, buf, s->reduce_len, MEMTXATTRS_UNSPECIFIED);
        g_free(buf);
    }

    s->reduce_cmd |= (1 << 30); // 標記硬體 Reduction 完成 (Bit 30)
    s->status_mask = 0;         // 清空屏障遮罩
    s->barrier_epoch++;

    // Notify every participating tile that the barrier has released; the
    // guest acknowledges by reading STATUS_MASK.
    uint8_t total_nodes = s->group_cfg & 0xFF;
    s->irq_level_mask |= ((1u << total_nodes) - 1);
    aerotensor_update_irqs(s);
}

static void aerotensor_write(void *opaque, hwaddr offset, uint64_t value, unsigned size) {
    AeroTensorSoCState *s = (AeroTensorSoCState *)opaque;

    if (offset >= TILE_BLOCK_BASE) {
        int tile = (offset - TILE_BLOCK_BASE) / TILE_BLOCK_STRIDE;
        hwaddr reg = offset & (TILE_BLOCK_STRIDE - 1);
        if (tile >= NUM_TILES) {
            return;
        }
        if (reg == REG_TILE_DOORBELL) {
            s->tile_status[tile] = 0;
            aerotensor_handle_doorbell(s, tile, (uint32_t)value);
        }
        return;
    }

    switch (offset) {
        case REG_HBU_GROUP_CFG:
            s->group_cfg = (uint32_t)value;
            break;
        case REG_HBU_ARRIVE_PULSE: {
            uint8_t tile_id = (uint8_t)value;
            s->status_mask |= (1 << tile_id);
            uint8_t total_nodes = s->group_cfg & 0xFF;
            uint32_t complete_mask = (1 << total_nodes) - 1;

            // Assert the tile IRQ; the guest acknowledges it by reading
            // REG_HBU_STATUS_MASK.
            s->irq_level_mask |= (1u << tile_id);
            aerotensor_update_irqs(s);

            if (s->status_mask == complete_mask) {
                aerotensor_execute_hardware_reduction(s);
            }
            break;
        }
        case REG_HBU_REDUCE_CMD:
            s->reduce_cmd = (uint32_t)value;
            if (value & (1 << 31)) { // 手動觸發 Reduction
                aerotensor_execute_hardware_reduction(s);
            }
            break;
        case REG_HBU_REDUCE_SRC_PA:
            s->reduce_src_pa = value;
            break;
        case REG_HBU_REDUCE_LEN:
            s->reduce_len = value;
            break;
        case REG_HBU_BARRIER_EPOCH:
            // Writing 1 clears the barrier completion condition.
            if (value & 1) {
                s->reduce_cmd &= ~(1u << 30);
            }
            break;
        case REG_SQ_BASE:
            s->sq_base = value;
            break;
        case REG_CQ_BASE:
            s->cq_base = value;
            break;
        case REG_QUEUE_DEPTH:
            s->queue_depth = (uint32_t)value;
            break;
        case REG_SMMU_ENABLE:
            s->smmu_enabled = (uint32_t)value & 1;
            break;
        case REG_SMMU_TABLE:
            s->smmu_table = value;
            break;
        case REG_SMMU_FAULT:
            if (value & 1) {
                s->smmu_faults = 0;
            }
            break;
        case REG_SMMU_IOVA_BASE:
            s->smmu_iova_base = value;
            break;
        default:
            qemu_log_mask(LOG_GUEST_ERROR,
                          "aerotensor-soc: write offset=0x%" HWADDR_PRIx
                          " value=0x%" PRIx64 "\n", offset, value);
            break;
    }
}

static const MemoryRegionOps aerotensor_ops = {
    .read = aerotensor_read,
    .write = aerotensor_write,
    .endianness = DEVICE_LITTLE_ENDIAN,
    .valid = { .min_access_size = 4, .max_access_size = 8 },
    .impl = { .min_access_size = 4, .max_access_size = 8 },
};

static void aerotensor_soc_init(Object *obj) {
    AeroTensorSoCState *s = AEROTENSOR_SOC(obj);
    SysBusDevice *dev = SYS_BUS_DEVICE(obj);

    memory_region_init_io(&s->iomem, obj, &aerotensor_ops, s, "aerotensor-soc", 0x200000);
    sysbus_init_mmio(dev, &s->iomem);

    for (int i = 0; i < NUM_TILES; i++) {
        sysbus_init_irq(dev, &s->irq[i]);
    }
}

static void aerotensor_soc_realize(DeviceState *dev, Error **errp) {
    AeroTensorSoCState *s = AEROTENSOR_SOC(dev);
    if (s->addr) {
        sysbus_mmio_map(SYS_BUS_DEVICE(dev), 0, s->addr);
    }
}

static Property aerotensor_soc_properties[] = {
    DEFINE_PROP_UINT64("addr", AeroTensorSoCState, addr, 0),
    DEFINE_PROP_END_OF_LIST(),
};

static void aerotensor_soc_class_init(ObjectClass *klass, void *data) {
    DeviceClass *dc = DEVICE_CLASS(klass);
    // Allow -device aerotensor-soc on machines such as virt.
    dc->user_creatable = true;
    dc->realize = aerotensor_soc_realize;
    device_class_set_props(dc, aerotensor_soc_properties);
}

static const TypeInfo aerotensor_soc_info = {
    .name          = TYPE_AEROTENSOR_SOC,
    .parent        = TYPE_SYS_BUS_DEVICE,
    .instance_size = sizeof(AeroTensorSoCState),
    .instance_init = aerotensor_soc_init,
    .class_init    = aerotensor_soc_class_init,
};

static void aerotensor_soc_register_types(void) {
    type_register_static(&aerotensor_soc_info);
}

type_init(aerotensor_soc_register_types)
