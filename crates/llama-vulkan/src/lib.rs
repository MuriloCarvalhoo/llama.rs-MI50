pub mod alloc;
mod backend;
#[cfg(test)]
mod bancada;
mod device;
mod dual_gpu;
pub mod ffi;
mod layer_split;
pub mod matmul;
mod model_gpu;
mod p2p;
pub(crate) mod pipeline;
mod pstate;
mod resident;
mod resident_forward;
pub mod tensor;

pub use backend::DualGpuBackend;
pub use device::{VulkanContext, VulkanDevice, VulkanPhysicalDevice};
pub use dual_gpu::DualGpuMatmul;
pub use layer_split::LayerSplitForward;
pub use model_gpu::GpuWeights;
pub use resident::ResidentGpu;
pub use resident_forward::{DnPipe, GpuSpan, ROTEADOR, ResidentForward, Shard, forcar_splits};

pub(crate) const Q8_0_MATVEC_SPV: &[u8] = include_bytes!(concat!(env!("Q8_0_MATVEC_SPV")));
pub(crate) const Q8_0_MATVEC_JANELA_SPV: &[u8] = include_bytes!(env!("Q8_0_MATVEC_JANELA_SPV"));
pub(crate) const QUANTIZE_X_SPV: &[u8] = include_bytes!(concat!(env!("QUANTIZE_X_SPV")));
pub(crate) const Q5_K_MATVEC_SPV: &[u8] = include_bytes!(concat!(env!("Q5_K_MATVEC_SPV")));
pub(crate) const Q6_K_MATVEC_SPV: &[u8] = include_bytes!(concat!(env!("Q6_K_MATVEC_SPV")));
pub(crate) const Q4_K_MATVEC_SPV: &[u8] = include_bytes!(concat!(env!("Q4_K_MATVEC_SPV")));
#[allow(dead_code)]
pub(crate) const RMSNORM_SPV: &[u8] = include_bytes!(concat!(env!("RMSNORM_SPV")));
pub(crate) const NORM_FUSED_SPV: &[u8] = include_bytes!(concat!(env!("NORM_FUSED_SPV")));
pub(crate) const NORM_P2_SPV: &[u8] = include_bytes!(concat!(env!("NORM_P2_SPV")));
#[allow(dead_code)]
pub(crate) const ROPE_SPV: &[u8] = include_bytes!(concat!(env!("ROPE_SPV")));
#[allow(dead_code)]
pub(crate) const KV_PACK_SPV: &[u8] = include_bytes!(concat!(env!("KV_PACK_SPV")));
#[allow(dead_code)]
pub(crate) const ATTENTION_SPV: &[u8] = include_bytes!(concat!(env!("ATTENTION_SPV")));
pub(crate) const ATTENTION_SPLIT_SPV: &[u8] = include_bytes!(concat!(env!("ATTENTION_SPLIT_SPV")));
pub(crate) const ATTENTION_SPLIT16_SPV: &[u8] =
    include_bytes!(concat!(env!("ATTENTION_SPLIT16_SPV")));
pub(crate) const ATTN_REDUCE_SPV: &[u8] = include_bytes!(concat!(env!("ATTN_REDUCE_SPV")));
#[allow(dead_code)]
pub(crate) const SWIGLU_QUANT_SPV: &[u8] = include_bytes!(concat!(env!("SWIGLU_QUANT_SPV")));
#[allow(dead_code)]
pub(crate) const DELTA_NET_SPV: &[u8] = include_bytes!(concat!(env!("DELTA_NET_SPV")));
#[allow(dead_code)]
pub(crate) const DN_CONV_SPV: &[u8] = include_bytes!(concat!(env!("DN_CONV_SPV")));
#[allow(dead_code)]
pub(crate) const DN_GATES_SPV: &[u8] = include_bytes!(concat!(env!("DN_GATES_SPV")));
#[allow(dead_code)]
pub(crate) const DN_NORM_SPV: &[u8] = include_bytes!(concat!(env!("DN_NORM_SPV")));
#[allow(dead_code)]
pub(crate) const DN_L2_QK_SPV: &[u8] = include_bytes!(concat!(env!("DN_L2_QK_SPV")));
#[allow(dead_code)]
pub(crate) const GATE_QUANT_SPV: &[u8] = include_bytes!(concat!(env!("GATE_QUANT_SPV")));
#[allow(dead_code)]
pub(crate) const MUL_MM_SPV: &[u8] = include_bytes!(concat!(env!("MUL_MM_SPV")));
pub(crate) const MUL_MM_Q4K_SPV: &[u8] = include_bytes!(concat!(env!("MUL_MM_Q4K_SPV")));
#[allow(dead_code)]
pub(crate) const ADD_SPV: &[u8] = include_bytes!(concat!(env!("ADD_SPV")));
// MoE do qwen35moe — ver docs/planos/2026-11-20-qwen38-35b-moe.md.
pub(crate) const Q3_K_MATVEC_SPV: &[u8] = include_bytes!(concat!(env!("Q3_K_MATVEC_SPV")));
pub(crate) const MOE_MATVEC_SPV: &[u8] = include_bytes!(concat!(env!("MOE_MATVEC_SPV")));
pub(crate) const MOE_ROUTER_SPV: &[u8] = include_bytes!(concat!(env!("MOE_ROUTER_SPV")));
pub(crate) const MOE_TOPK_SPV: &[u8] = include_bytes!(concat!(env!("MOE_TOPK_SPV")));
pub(crate) const MOE_COMBINE_SPV: &[u8] = include_bytes!(concat!(env!("MOE_COMBINE_SPV")));
pub(crate) const MOE_CONTAR_SPV: &[u8] = include_bytes!(concat!(env!("MOE_CONTAR_SPV")));
pub(crate) const MOE_AGRUPADO_SPV: &[u8] = include_bytes!(concat!(env!("MOE_AGRUPADO_SPV")));
pub(crate) const ATENCAO_BLOCO_SPV: &[u8] = include_bytes!(concat!(env!("ATENCAO_BLOCO_SPV")));
pub(crate) const HC_NORM_SPV: &[u8] = include_bytes!(concat!(env!("HC_NORM_SPV")));
pub(crate) const HC_QUANT_SPV: &[u8] = include_bytes!(concat!(env!("HC_QUANT_SPV")));
pub(crate) const HC_LO_SPV: &[u8] = include_bytes!(concat!(env!("HC_LO_SPV")));
pub(crate) const HC_MIX_SPV: &[u8] = include_bytes!(concat!(env!("HC_MIX_SPV")));
pub(crate) const PLE_GATE_SPV: &[u8] = include_bytes!(concat!(env!("PLE_GATE_SPV")));
pub(crate) const PLE_CONV_SPV: &[u8] = include_bytes!(concat!(env!("PLE_CONV_SPV")));
pub(crate) const QSA_POOL_SPV: &[u8] = include_bytes!(concat!(env!("QSA_POOL_SPV")));
pub(crate) const QSA_SCORE_SPV: &[u8] = include_bytes!(concat!(env!("QSA_SCORE_SPV")));
pub(crate) const QSA_SCORE_BLOCO_SPV: &[u8] = include_bytes!(concat!(env!("QSA_SCORE_BLOCO_SPV")));
pub(crate) const QSA_TOPK_SPV: &[u8] = include_bytes!(concat!(env!("QSA_TOPK_SPV")));
pub(crate) const QSA_ATTN_SPV: &[u8] = include_bytes!(concat!(env!("QSA_ATTN_SPV")));
pub(crate) const QSA_UNIAO_SPV: &[u8] = include_bytes!(concat!(env!("QSA_UNIAO_SPV")));
pub(crate) const MTP_EH_SPV: &[u8] = include_bytes!(concat!(env!("MTP_EH_SPV")));
