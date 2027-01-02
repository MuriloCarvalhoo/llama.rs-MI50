//! Backend de decode 100% na GPU: todas as ativações e o KV-cache residentes em VRAM.
//! Só os logits finais voltam ao host. O token inteiro é um command buffer, e dentro dele
//! as ops só são separadas por barreira quando há dependência de verdade — ver
//! `marcar_barreiras`.

use crate::device::{VulkanContext, VulkanDevice, VulkanPhysicalDevice};
use crate::matmul::MatmulError;
use crate::pipeline::ComputePipeline;
use crate::tensor::GpuTensor;
use ash::vk;
use llama_model::{GpuAuxWeights, GpuRawWeights, LlamaConfig};
use std::cell::RefCell;

/// Linhas de saida processadas por cada workgroup do matvec Q8_0 (tunavel — varredura no Step 5).
pub(crate) const MATVEC_NUM_ROWS: u32 = 2;
/// local_size_x do matvec (wave64 no MI50).
pub(crate) const MATVEC_WG: u32 = 64;

/// Teto de workgroups do passo 1 da norma. Cada um produz uma soma parcial, e o passo 2
/// soma todas em cada lane — então subir muito custa mais no passo 2 do que rende no 1.
pub(crate) const NORM_P1_WG: u32 = 32;

/// O `attention_split16.comp` serve este `head_dim`? Ele põe `head_dim/16` lanes por posição
/// do KV, então precisa de potência de 2 entre 16 e 256. `LLAMA_RS_ATTN16=0` volta ao
/// `attention_split.comp`.
///
/// Medido em 2026-09-25 (Qwen3.8-27B, 24 cabeças, head_dim 256): ver o cabeçalho do shader.
pub(crate) fn atencao16_serve(head_dim: usize) -> bool {
    head_dim.is_power_of_two()
        && (16..=256).contains(&head_dim)
        && std::env::var("LLAMA_RS_ATTN16").map_or(true, |v| v != "0")
}

/// Tokens por bloco do prefill em batch.
///
/// Vira a specialization constant `COLS` dos matvec, então é fixa na criação das
/// pipelines — daí ser uma constante de processo e não um parâmetro. Com N tokens o peso
/// sai da VRAM uma vez para N ativações, que é o ganho todo: o decode é limitado por
/// banda, não por ALU.
///
/// O teto era 8 pelo `MAX_COLS` do `q6_k_matvec.comp` — o único shader que dimensionava os
/// acumuladores por uma constante fixa em vez de por `COLS`. Com ele resolvido, o teto
/// passa a ser a pressão de registrador: são `ROWS_PER_WAVE * COLS` acumuladores vivos por
/// lane, e em algum ponto a ocupância cai mais do que o reuso do peso rende. **Onde fica
/// esse ponto é empírico**: medido em 2026-08-21 com o GEMM ligado, a curva faz
/// 8→21,8, 16→14,6, **24→10,8**, 32→13,2 ms por token de prefill. O 32 perdia por conflito
/// de banco na LDS do GEMM (ver `mul_mm.comp`); corrigido em 2026-09-25, 24→8,98 e
/// **32→8,47** ms/token — o padrão virou 32, mesmo com o matvec Q5_K/Q6_K do prefill
/// dobrando de 47 para 92 ms por bloco (ver `docs/prefill-em-batch.md`).
///
/// `LLAMA_RS_BATCH=n` sobrescreve; `1` desliga o batch (prefill volta a ser token a token).
/// Acima de 32 o bloco vai em tiles de 32 colunas no GEMM (como os tiles de `J` colunas do
/// MMQ do llama.cpp, que processa o prompt em blocos de 512): arredonda para múltiplo de 32,
/// até 256, e exige GEMM ligado — o matvec-COLS não passa de 32 (ver `mv_gen`).
pub(crate) fn batch_size() -> usize {
    batch_pedido().unwrap_or(32)
}

/// O `LLAMA_RS_BATCH` do ambiente, já ajustado à regra de [`batch_size`].
fn batch_pedido() -> Option<usize> {
    let n = std::env::var("LLAMA_RS_BATCH")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())?
        .clamp(1, 256);
    Some(if n > 32 && gemm_prefill() {
        n / 32 * 32
    } else {
        n.min(32)
    })
}

/// Bloco de prefill do modelo carregado: o do ambiente, se houver; senão **256** quando todas
/// as matrizes das camadas vão pelo GEMM (Q4_K, Q5_K, Q6_K), e 32 no resto — o matvec-COLS
/// (Q8_0, por exemplo) não passa de 32. Decidido pelo modelo inteiro, não pelo shard: os
/// shards do layer-split têm de concordar.
///
/// Medido em 2026-09-26 (Qwen3.8-27B Q4_K_M, com o resto em blocos de 32): prefill frio de
/// 7,5k tokens de 134,5 para 159,8 tok/s, turno de 1,3k de 105,5 para 118,0 tok/s, saída
/// greedy idêntica; +~200 MB de VRAM.
fn batch_do_modelo(raw: &GpuRawWeights) -> usize {
    if let Some(n) = batch_pedido() {
        return n;
    }
    let tipos = raw.layers.iter().flat_map(|l| {
        let mixer: Vec<gguf::GgmlType> = match &l.mixer {
            llama_model::MixerRaw::Attn {
                attn_q,
                attn_k,
                attn_v,
                attn_output,
            } => vec![attn_q.ty, attn_k.ty, attn_v.ty, attn_output.ty],
            llama_model::MixerRaw::Delta {
                attn_qkv,
                attn_gate,
                ssm_out,
            } => vec![attn_qkv.ty, attn_gate.ty, ssm_out.ty],
        };
        mixer
            .into_iter()
            .chain([l.ffn_gate.ty, l.ffn_up.ty, l.ffn_down.ty])
    });
    // shortcut: o GEMM Q8_0 só foi medido no MoE (o `attn_gate` do Qwen3.8-35B-A3B); nos
    // modelos densos em Q8_0 o bloco segue em 32 até alguém medir o 256 neles.
    let moe = raw.layers.iter().any(|l| l.moe.is_some());
    let todos_gemm = tipos.into_iter().all(|t| {
        matches!(
            t,
            gguf::GgmlType::Q3_K
                | gguf::GgmlType::Q4_K
                | gguf::GgmlType::Q5_K
                | gguf::GgmlType::Q6_K
        ) || (moe && t == gguf::GgmlType::Q8_0)
    });
    if gemm_prefill() && todos_gemm {
        256
    } else {
        32
    }
}

/// Teto de tiles dos experts agrupados (`moe_contar.comp`): no máximo um tile parcial por
/// expert além dos cheios. O shader recebe o mesmo número pelo push.
pub(crate) fn max_tiles_moe(n_expert: usize, n_slots: usize) -> usize {
    n_expert + n_slots.div_ceil(MOE_BN)
}

/// Colunas (slots) por tile dos experts agrupados — o `MAXC` do `moe_agrupado.comp`.
pub(crate) const MOE_BN: usize = 16;

/// Linhas que um workgroup do `moe_matvec.comp` cobre: 4 waves × 2 linhas, vezes as
/// linhas que cada wave pega por passada quando a linha tem menos de 8 superblocos.
pub(crate) fn linhas_por_wg_moe(n_in: usize) -> usize {
    let n_sb = n_in / 256;
    8 * if n_sb >= 8 { 1 } else { 8 / n_sb.max(1) }
}

/// Maior largura do matvec-COLS: acima disso os `ROWS_PER_WAVE * COLS` acumuladores por lane
/// estouram os registradores, e o prefill tem de ir pelo GEMM.
const MATVEC_COLS_MAX: usize = 32;

/// Pico e atual de RAM do processo (`VmHWM`/`VmRSS` de `/proc/self/status`), no perfil.
/// Inclui o mmap do GGUF que foi tocado, que é a maior parte num modelo grande.
pub(crate) fn imprimir_ram_do_processo() {
    let Ok(status) = std::fs::read_to_string("/proc/self/status") else {
        return;
    };
    let kb = |chave: &str| {
        status
            .lines()
            .find_map(|l| l.strip_prefix(chave))
            .and_then(|v| v.split_whitespace().next()?.parse::<u64>().ok())
    };
    if let (Some(pico), Some(atual)) = (kb("VmHWM:"), kb("VmRSS:")) {
        eprintln!(
            "[prof] RAM do processo: pico {} MiB, atual {} MiB",
            pico >> 10,
            atual >> 10
        );
    }
}

/// Depois disto sem o fence sinalizar, o passo é dado como perdido (ver `espera_fence`).
const ESPERA_MAXIMA_FENCE: std::time::Duration = std::time::Duration::from_secs(60);

/// Orçamento de um bloco de prefill em **tokens do bloco × posições até o fim dele**. A
/// atenção do bloco relê o KV-cache uma vez por token, então o custo dela cresce com esse
/// produto, e o driver reseta um submit que passa de 2 s (ver `cortar_submit`). Acima do
/// orçamento o prefill usa blocos de `RESTO_TOK`.
///
/// Com um submit por camada de atenção, o orçamento limita o custo de **uma** camada:
/// medido na card1 a 1316 MHz, ~0,18 s por camada com 256 × 29k, então 256 × 32k (o
/// contexto inteiro que o opencode usa) fica em ~0,3 s por submit contando as camadas
/// lineares vizinhas. O bloco de 32 cabe até 262k posições.
const ORCAMENTO_BLOCO: usize = 1 << 23;

/// Se um bloco de `n_tok` tokens a partir de `pos0` cabe no orçamento de um submit.
pub(crate) fn bloco_cabe(pos0: usize, n_tok: usize) -> bool {
    n_tok <= RESTO_TOK || (pos0 + n_tok).saturating_mul(n_tok) <= ORCAMENTO_BLOCO
}

/// Largura do plano do **resto**: com o bloco de prefill maior que isto, o que sobra de um
/// prompt depois dos blocos cheios vai em blocos de 32 antes de cair token a token. Sem ele,
/// com o bloco de 256 até 255 tokens iriam pelo decode, a ~40 ms cada — 10 s num turno.
const RESTO_TOK: usize = 32;

/// Larguras dos planos do resto, em ordem decrescente. Múltiplos de 32 (ver a construção
/// dos planos): com o bloco de 256, um prompt de 2047 tokens fazia 7 blocos de 32 depois
/// dos cheios, a ~2,7 ms por token contra ~1,2 no bloco de 256.
const TAMANHOS_RESTO: [usize; 3] = [128, 64, RESTO_TOK];

/// Tokens do bloco de **verificação** do MTP: o token já amostrado, a proposta da cabeça
/// e a proposta encadeada (a cabeça realimentada com o próprio hidden — o experimento da
/// tarefa 6 mediu 41,7 % de aceitação condicionada no 2º, acima do limiar do plano).
///
/// O valor mora no `llama-model` porque o laço de geração e o trait compartilham a
/// largura; aqui ele fixa `COLS` das pipelines de verify e o nº de snapshots.
pub(crate) const VERIFY_TOK: usize = llama_model::VERIFY_TOK;

/// Qual dos três planos do shard executar.
///
/// Os três saem da mesma `build_plan`; o que muda é a largura do bloco e o que se faz no
/// fim: o prefill calcula logits só do último token, o verify calcula os dois.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Modo {
    /// Um token — o decode.
    Decode,
    /// `cfg.n_batch` tokens, logits só do último — o prefill.
    Batch,
    /// `VERIFY_TOK` tokens, logits de **todos**, com snapshot do estado recorrente entre
    /// cada par consecutivo.
    Verify,
}

impl Modo {
    /// Tokens do bloco deste plano.
    fn n_tok(self, c: &Cfg) -> usize {
        match self {
            Modo::Decode => 1,
            Modo::Batch => c.n_batch,
            Modo::Verify => VERIFY_TOK,
        }
    }
}

/// Geometria dos matvec do **bloco de prefill**, separada da do decode.
///
/// O que decide a ocupância é `ROWS_PER_WAVE * COLS` acumuladores vivos por lane: no
/// decode (COLS=1) cabem 2 linhas por wave, mas com COLS=8 seriam 16 acumuladores mais as
/// 8 ativações, e aí a pressão de registrador derruba as waves por SIMD — e o workgroup
/// grande piora, porque todas as suas waves precisam caber juntas na mesma CU.
///
/// Medido no Qwen3.8-27B (ms do `matvec_q4k_b` por bloco de 8, `LLAMA_RS_PROFILE=1`):
///
/// | wg,linhas | 64,1 | 128,1 | 256,1 | 256,2 | 512,1 | 1024,1 |
/// |---|---:|---:|---:|---:|---:|---:|
/// | ms | **8,9** | 14,7 | 24,1 | 31,2 | 48,2 | 151,5 |
///
/// Daí o padrão `(64, 1)`: um workgroup **é** uma wave, então o escalonador coloca quantas
/// couberem por VGPR, sem ter de alocar o grupo inteiro de uma vez. O decode segue com a
/// sua geometria, que foi tunada para COLS=1. `LLAMA_RS_MATVEC_GEOM_B=wg,linhas` sobrescreve.
pub(crate) fn matvec_geom_batch() -> (u32, u32) {
    std::env::var("LLAMA_RS_MATVEC_GEOM_B")
        .ok()
        .and_then(|v| {
            let (wg, rows) = v.split_once(',')?;
            Some((wg.trim().parse().ok()?, rows.trim().parse().ok()?))
        })
        .filter(|&(wg, rows): &(u32, u32)| {
            wg % 64 == 0 && (64..=1024).contains(&wg) && (1..=4).contains(&rows)
        })
        .unwrap_or((64, 1))
}

/// Linhas de saída que um workgroup do GEMM cobre — o `BM` do tile de `mul_mm.comp`.
pub(crate) const GEMM_LINHAS_POR_WG: u32 = 128;

/// Se o prefill usa o GEMM com tiling em LDS (`mul_mm.comp`) nos pesos Q4_K.
///
/// **Ligado por padrão** desde a medição de 2026-08-21: com batch 24, o GEMM faz o
/// prefill em 10,8 ms/token contra 18,7 do matvec-COLS com batch 8 (−42 %) — ver a
/// tabela em `docs/prefill-em-batch.md`. `LLAMA_RS_PREFILL_GEMM=0` desliga para o A/B.
///
/// Só vale para Q4_K (53% do tempo de matvec no Qwen3.8-27B) e só com `n_batch` múltiplo
/// de 8 — é a largura do tile. Os demais tipos e larguras seguem no matvec-COLS.
fn gemm_prefill() -> bool {
    !std::env::var("LLAMA_RS_PREFILL_GEMM").is_ok_and(|v| v == "0")
}

/// Larguras de bloco que o tile do `mul_mm.comp` cobre: múltiplas de 8 (a grade de threads
/// tem 8 grupos de coluna) e no máximo 64 (acima disso os acumuladores por thread estouram).
pub(crate) fn gemm_largura_ok(cols: usize) -> bool {
    ((8..=32).contains(&cols) && cols.is_multiple_of(8))
        || ((33..=256).contains(&cols) && cols.is_multiple_of(32))
}

/// Se este matvec vai pelo GEMM em vez do matvec-COLS.
///
/// Q5_K entra desde 2026-09-26: com o bloco 32 o matvec-COLS dele levava 52 ms por bloco
/// de prefill contra 14,8 do GEMM (1,7k tokens, as duas GPUs). O Q6_K tem o caminho pronto
/// (`TIPO = 2` no shader, testado), mas no bloco 32 o GEMM dele ficou **mais lento** que o
/// matvec-COLS (39,5 contra 35,1 ms): só com `LLAMA_RS_GEMM_Q6K=1`. `LLAMA_RS_GEMM_K56=0`
/// devolve os dois ao matvec-COLS.
fn gemm_para(cols: usize, ty: gguf::GgmlType) -> bool {
    let k56 = std::env::var("LLAMA_RS_GEMM_K56").map_or(true, |v| v != "0");
    let tipo_ok = match ty {
        gguf::GgmlType::Q4_K => true,
        // Q3_K: o matvec-COLS dele no bloco 32 lia a 6–9 GB/s (35 ms de 91 por bloco no
        // Qwen3.8-35B-A3B); o GEMM é o caminho do Q6_K com outro desempacotamento.
        gguf::GgmlType::Q3_K => true,
        // Acima de 32 colunas o matvec-COLS não existe: vai pelo GEMM.
        gguf::GgmlType::Q8_0 => cols > MATVEC_COLS_MAX,
        gguf::GgmlType::Q5_K => k56,
        // Acima de 32 colunas o matvec-COLS não existe mais: vai pelo GEMM de qualquer jeito.
        gguf::GgmlType::Q6_K => {
            k56 && (cols > MATVEC_COLS_MAX
                || std::env::var("LLAMA_RS_GEMM_Q6K").is_ok_and(|v| v == "1"))
        }
        _ => false,
    };
    // Acima de 256 só o `eh_proj` do MTP do Qwen4: uma coluna por stream e token.
    let largura_ok = gemm_largura_ok(cols) || (cols > 256 && cols.is_multiple_of(32));
    gemm_prefill() && tipo_ok && largura_ok
}

/// Slot de KV-cache de cada camada local e o total de slots.
///
/// Só camada de atenção tem cache. As delta-net do qwen35 (três de cada quatro) guardam
/// um estado recorrente de tamanho fixo e não escrevem nada aqui — numerar o cache pelo
/// índice da camada reservaria 4× a memória: 17 GB contra 4,4 GB num ctx de 32k.
pub(crate) fn slots_kv(eh_atencao: impl IntoIterator<Item = bool>) -> (Vec<Option<usize>>, usize) {
    let mut total = 0usize;
    let slots = eh_atencao
        .into_iter()
        .map(|attn| {
            attn.then(|| {
                let slot = total;
                total += 1;
                slot
            })
        })
        .collect();
    (slots, total)
}

/// Geometria dos matvec K-quant: (lanes por workgroup, linhas de saída por wave).
///
/// Vira specialization constant nos shaders, então o compilador desenrola os laços sobre as
/// linhas e o par escolhido muda a pressão de registrador — que na MI50 decide a ocupância:
/// são 256 VGPRs por SIMD, e o Q5_K com 40 VGPRs cabe 6 waves em vez de 10. Menos linhas por
/// wave = menos acumuladores vivos = mais waves, ao custo de reler a ativação.
///
/// `LLAMA_RS_MATVEC_GEOM=wg,linhas` sobrescreve, para a varredura de `scripts/tune-matvec.sh`.
pub(crate) fn matvec_geom() -> (u32, u32) {
    std::env::var("LLAMA_RS_MATVEC_GEOM")
        .ok()
        .and_then(|v| {
            let (wg, rows) = v.split_once(',')?;
            Some((wg.trim().parse().ok()?, rows.trim().parse().ok()?))
        })
        .filter(|&(wg, rows): &(u32, u32)| {
            wg % 64 == 0 && (64..=1024).contains(&wg) && (1..=4).contains(&rows)
        })
        .unwrap_or((256, 2))
}

/// KiB de LDS **morta** alocados por workgroup do matvec Q4_K do decode, para limitar a
/// ocupância de propósito (specialization constant `LDS_PAD_KIB`).
///
/// Precedente: o backend Vulkan do llama.cpp faz o mesmo em GCN
/// (`ggml-vulkan.cpp:3767-3777`, comentário "*too many subgroups ... thrashing the cache*").
/// A conta de requests por superbloco no topo de `q4_k_matvec.comp` mostra que o kernel já
/// lê o mínimo possível, então o que resta para explicar os 506 GB/s dele contra os 573 do
/// Q6_K é waves demais disputando o L1.
///
/// `0` (padrão) mantém o kernel exatamente como está. Vale só para a pipeline do **decode**:
/// o bloco de prefill tem outra geometria (`matvec_geom_batch`, 1 wave por workgroup) e a
/// aritmética da tabela no shader não se aplica a ela.
///
/// **A medir**: nenhum valor foi comparado ainda neste hardware.
pub(crate) fn matvec_lds_pad() -> u32 {
    std::env::var("LLAMA_RS_MATVEC_LDS_PAD")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(0)
        // Acima disso a criação da pipeline falharia por `maxComputeSharedMemorySize`.
        .min(48)
}

// O experimento `rope_kv` (RoPE de K escrevendo direto no slot do cache) morreu em
// 2026-08-22: já era ~0,4 ms/token pior que a cópia, e o cache em f16 empacotado o
// invalidou de vez — o RoPE escreveria f32 num buffer de pares f16.

/// Buffer Vulkan simples (device-local ou host-visible) com tamanho conhecido.
pub(crate) struct Buf {
    pub buffer: vk::Buffer,
    pub mem: vk::DeviceMemory,
    pub size: vk::DeviceSize,
}

impl Buf {
    /// Buffer device-local STORAGE | TRANSFER_SRC | TRANSFER_DST de `bytes`.
    fn device(
        ctx: &VulkanContext,
        phys: &VulkanPhysicalDevice,
        d: &crate::ffi::Device,
        bytes: vk::DeviceSize,
    ) -> Result<Self, MatmulError> {
        use crate::tensor::{alloc_and_bind, create_buf};
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST;
        let buffer = create_buf(d, bytes, usage)?;
        Self::montar(
            d,
            buffer,
            alloc_and_bind(ctx, phys, d, buffer, false),
            bytes,
        )
    }

    /// Buffer host-visible TRANSFER_SRC | TRANSFER_DST de `bytes` (upload/readback).
    fn host(
        ctx: &VulkanContext,
        phys: &VulkanPhysicalDevice,
        d: &crate::ffi::Device,
        bytes: vk::DeviceSize,
    ) -> Result<Self, MatmulError> {
        use crate::tensor::{alloc_and_bind, create_buf};
        let usage = vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
        let buffer = create_buf(d, bytes, usage)?;
        Self::montar(d, buffer, alloc_and_bind(ctx, phys, d, buffer, true), bytes)
    }

    /// Buffer host-visible que a **CPU vai ler** (readback). A diferença para `host` é o
    /// bit HOST_CACHED — ver `tensor::alloc_and_bind_cached`.
    fn host_read(
        ctx: &VulkanContext,
        phys: &VulkanPhysicalDevice,
        d: &crate::ffi::Device,
        bytes: vk::DeviceSize,
    ) -> Result<Self, MatmulError> {
        use crate::tensor::{alloc_and_bind_cached, create_buf};
        let usage = vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
        let buffer = create_buf(d, bytes, usage)?;
        Self::montar(
            d,
            buffer,
            alloc_and_bind_cached(ctx, phys, d, buffer),
            bytes,
        )
    }

    /// Buffer STORAGE na RAM, que os shaders acessam pelo PCIe — o KV que não cabe na VRAM.
    fn storage_host(
        ctx: &VulkanContext,
        phys: &VulkanPhysicalDevice,
        d: &crate::ffi::Device,
        bytes: vk::DeviceSize,
    ) -> Result<Self, MatmulError> {
        use crate::tensor::{alloc_and_bind_cached, create_buf};
        let buffer = create_buf(d, bytes, vk::BufferUsageFlags::STORAGE_BUFFER)?;
        // Com cache de CPU: a GPU lê os dois tipos a ~13 GB/s, mas o kernel aloca o tipo sem
        // cache ~8x mais devagar (8 GiB: 44 s contra 6), e em 1M de contexto são 20 GiB.
        Self::montar(
            d,
            buffer,
            alloc_and_bind_cached(ctx, phys, d, buffer),
            bytes,
        )
    }

    /// Junta um buffer recém-criado com a memória dele. Se a alocação falhou, o buffer é
    /// destruído aqui: ainda não existe o `Buf` cujo `destroy` o levaria, e numa carga que
    /// esbarra na VRAM ele sobrava até o fim do processo.
    fn montar(
        d: &crate::ffi::Device,
        buffer: vk::Buffer,
        mem: Result<vk::DeviceMemory, vk::Result>,
        size: vk::DeviceSize,
    ) -> Result<Self, MatmulError> {
        match mem {
            Ok(mem) => Ok(Self { buffer, mem, size }),
            Err(e) => {
                // buffer criado pelo chamador neste device, sem memória nem uso.
                d.destroy_buffer(buffer, None);
                Err(e.into())
            }
        }
    }

    pub(crate) fn destroy(&self, d: &crate::ffi::Device) {
        // handles criados por nós; chamado no Drop, sem uso concorrente.
        d.destroy_buffer(self.buffer, None);
        d.free_memory(self.mem, None);
    }
}

/// Faixa de camadas que uma GPU executa no layer-split, e o papel dela no pipeline.
///
/// Layer-split divide o modelo por **camadas** entre as GPUs: a GPU do primeiro shard roda
/// `0..split`, a do segundo roda `split..n_layer`. Entre elas passa apenas a stream residual
/// (`n_embd` floats), uma vez por token — contra as 96 sincronizacoes/token que o
/// tensor-parallel exigiria. É o que torna executáveis modelos que não cabem numa GPU.
#[derive(Clone, Copy, Debug)]
pub struct Shard {
    /// Índice do device Vulkan (posição em `amd_compute_devices`).
    pub device: usize,
    /// Primeira camada global deste shard.
    pub first_layer: usize,
    /// Uma além da última camada global deste shard.
    pub end_layer: usize,
    /// Total de camadas do modelo (para saber se este shard é o último).
    pub n_layer_total: usize,
}

impl Shard {
    /// Shard único cobrindo o modelo inteiro (caminho single-GPU).
    pub fn whole(device: usize, n_layer: usize) -> Self {
        Self {
            device,
            first_layer: 0,
            end_layer: n_layer,
            n_layer_total: n_layer,
        }
    }
    /// Faz o embedding lookup (só o primeiro shard).
    pub fn is_first(&self) -> bool {
        self.first_layer == 0
    }
    /// Faz a norma final e a projeção de logits (só o último shard).
    pub fn is_last(&self) -> bool {
        self.end_layer == self.n_layer_total
    }
    pub fn n_layers(&self) -> usize {
        self.end_layer - self.first_layer
    }
}

/// Escalares de arquitetura necessários ao decode.
pub(crate) struct Cfg {
    pub n_embd: usize,
    pub n_layer: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_ff: usize,
    pub rope_dim: usize,
    pub rope_neox: bool,
    pub kv_dim: usize,
    pub vocab: usize,
    pub ctx: usize,
    pub rms_eps: f32,
    /// Faixa de camadas deste shard. `n_layer` acima é a contagem LOCAL.
    pub shard: Shard,
    /// `Some` nas arquiteturas híbridas (qwen35).
    pub delta_net: Option<llama_model::DeltaNetConfig>,
    /// `Some` no MoE (qwen35moe); `n_ff` é então o FFN do expert compartilhado.
    pub moe: Option<llama_model::MoeConfig>,
    pub qwen4: Option<llama_model::Qwen4Config>,
    /// Tokens por bloco do prefill em batch (ver `batch_size`). Dimensiona as ativações.
    pub n_batch: usize,
}

impl Cfg {
    /// Floats da stream residual por token: no Qwen4 são `n_hc` streams de `n_embd`.
    fn largura(&self) -> usize {
        self.n_embd * self.qwen4.as_ref().map_or(1, |q| q.n_hc)
    }
}

/// Projeções de posto baixo de uma mistura de hyper-connections (ver `llama_model::HcRaw`).
pub(crate) struct HcQ {
    pub down: QWeight,
    pub up: QWeight,
}

/// Blocos que a atenção esparsa lê por token e posições por bloco: fixos nos `qsa_*.comp`.
const QSA_BLOCOS: usize = 512;
const QSA_POOL: usize = 4;
/// Até aqui todo bloco visível entra na seleção, e a atenção densa dá o mesmo resultado.
const QSA_ATE: u32 = (QSA_BLOCOS * QSA_POOL + QSA_POOL - 1) as u32;
/// `LLAMA_RS_QSA=0` mantém a atenção densa em qualquer contexto — só para comparar.
fn qsa_ligada() -> bool {
    static LIGADA: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *LIGADA.get_or_init(|| std::env::var("LLAMA_RS_QSA").map_or(true, |v| v != "0"))
}
/// Blocos por workgroup do `qsa_score.comp`.
const QSA_BLOCOS_POR_WG: u32 = 32;
/// Idem, do `qsa_score_bloco.comp`.
const QSA_BLOCOS_POR_WG_LOTE: u32 = 128;

/// Posições no anel do `qsa_pool.comp`: as 3 de um bloco aberto mais as duas janelas que o MTP
/// pode desfazer cabem sem uma apagar a outra.
const QSA_ANEL: usize = 32;
const _: () = assert!(QSA_ANEL >= QSA_POOL - 1 + 2 * VERIFY_TOK);

/// Indexer da atenção esparsa de uma camada.
pub(crate) struct IndexerBufs {
    pub q_proj: Buf,
    pub k_proj: Buf,
    pub q_norm: Buf,
    pub k_norm: Buf,
    /// Chaves cruas das últimas posições (estado recorrente): [`QSA_ANEL`][dim].
    pub anel: Buf,
    /// Chave de cada bloco do contexto, em f16: [ctx / pool][dim].
    pub chaves: Buf,
}

/// Teto de vagas de blocos na VRAM para as camadas com o KV na RAM: o `CAP` dos shaders, 512 MiB.
/// O bloco que fica sem vaga é lido pelo PCIe uma vez por token que o escolheu.
const QSA_VAGAS: usize = 65536;

/// As vagas que um contexto de `ctx` posições pode usar.
fn qsa_vagas(ctx: usize) -> usize {
    ctx.div_ceil(QSA_POOL).min(QSA_VAGAS)
}

/// Blocos trazidos da RAM para a VRAM no passo — ver `qsa_uniao.comp`.
pub(crate) struct UniaoBufs {
    pub bits: Buf,
    pub vaga: Buf,
    pub lista: Buf,
    pub k: Buf,
    pub v: Buf,
}

/// Ativações da atenção esparsa, comuns às camadas.
pub(crate) struct QsaBufs {
    pub q: Buf,
    pub k: Buf,
    pub nota: Buf,
    pub sel: Buf,
    /// `Some` se alguma camada ficou com o KV na RAM.
    pub uniao: Option<UniaoBufs>,
}

/// Os três passos da atenção esparsa; a redução dos parciais é a da atenção densa.
pub(crate) struct Qsa {
    score: PlannedOp,
    topk: PlannedOp,
    attn: PlannedOp,
    /// Bloco de prefill numa camada com o KV na RAM: marcar, numerar, copiar e a atenção
    /// sobre as vagas, no lugar de `attn`; e o mapa de bits a zerar antes.
    uniao: Option<([PlannedOp; 4], vk::Buffer)>,
}

impl Qsa {
    fn ops(&self) -> impl Iterator<Item = &PlannedOp> {
        [&self.score, &self.topk, &self.attn]
            .into_iter()
            .chain(self.uniao.iter().flat_map(|(ops, _)| ops))
    }
}

/// Bloco MTP do Qwen4. A camada dele é a última de `qw`/`aux`, depois das do shard, e passa
/// pelo mesmo plano que elas; aqui fica só o que o bloco tem de próprio.
pub(crate) struct MtpQwen4 {
    pub eh_proj: QWeight,
    pub hc_final: HcQ,
    pub enorm: Buf,
    pub hnorm: Buf,
    pub norma_final: Buf,
    /// Embeddings dos tokens do passo, vindos do host.
    pub emb_stage: Buf,
    pub b_emb: Buf,
    /// Stream residual do token anterior a cada um do passo: a linha 0 vem do passo passado
    /// (o último token aceito) e as demais do próprio passo.
    pub b_h: Buf,
    /// Stream do token anterior ao primeiro do verify. A segunda proposta escreve a linha 0
    /// de `b_h`, e o verify ainda precisa da verdadeira.
    pub h_prev: Buf,
    pub b_en: Buf,
    pub b_hn: Buf,
    /// Colunas em int8 do `eh_proj`, uma por stream e token.
    pub b_xq: Buf,
    pub b_xd: Buf,
    /// Posição da próxima proposta: a do token que a alimenta, como no tronco.
    pub len: RefCell<usize>,
}

impl MtpQwen4 {
    fn bufs(&self) -> [&Buf; 11] {
        [
            &self.h_prev,
            &self.b_xq,
            &self.b_xd,
            &self.enorm,
            &self.hnorm,
            &self.norma_final,
            &self.emb_stage,
            &self.b_emb,
            &self.b_h,
            &self.b_en,
            &self.b_hn,
        ]
    }
}

/// O que permite à primeira GPU processar a janela seguinte do MTP antes de a segunda
/// conferir a atual: o verify adiantado sobrescreve os snapshots do anterior, então eles e o
/// estado de depois da janela inteira ficam guardados aqui.
pub(crate) struct Adiantamento {
    bufs: Vec<Buf>,
    guardar: vk::CommandBuffer,
    /// `voltar[i]`: desfaz a janela adiantada e mantém `i + 1` tokens da anterior.
    voltar: Vec<vk::CommandBuffer>,
}

/// Ativações das hyper-connections.
pub(crate) struct HcBufs {
    /// Saída do `down`: [posto + n_hc]. As `n_hc` últimas valem até a soma do residual.
    pub lo: Buf,
    /// Saída do `up`, o gate por stream: [n_hc * n_embd].
    pub gate: Buf,
}

/// Camada de n-gramas (PLE): pesos f32, ativações e o histórico da convolução.
pub(crate) struct PleBufs {
    pub key: Buf,
    pub value: Buf,
    pub norm_key: Buf,
    pub norm_query: Buf,
    pub norm_conv: Buf,
    pub conv: Buf,
    /// Estado recorrente: [n_hc * n_embd][historico].
    pub hist: Buf,
    /// Histórico depois de cada token do verify menos o último, para o rollback do MTP.
    pub hist_snap: Vec<Buf>,
    /// Vetores dos tokens do passo, escritos pelo host e copiados para `emb`.
    pub stage: Buf,
    pub emb: Buf,
    pub b_key: Buf,
    pub b_value: Buf,
    pub gate: Buf,
}

impl PleBufs {
    fn bufs(&self) -> [&Buf; 12] {
        [
            &self.key,
            &self.value,
            &self.norm_key,
            &self.norm_query,
            &self.norm_conv,
            &self.conv,
            &self.hist,
            &self.stage,
            &self.emb,
            &self.b_key,
            &self.b_value,
            &self.gate,
        ]
    }
}

/// Pesos Q8_0 residentes de uma camada.
pub(crate) struct LayerQ {
    pub mixer: MixerQ,
    pub ffn_gate: QWeight,
    pub ffn_up: QWeight,
    pub ffn_down: QWeight,
    /// Experts roteados do MoE; `ffn_*` acima são então os do expert compartilhado.
    pub moe: Option<MoeQ>,
    /// Hyper-connections do mixer e do FFN (Qwen4).
    pub hc: Option<[HcQ; 2]>,
}

/// Tensores 3D dos experts de uma camada MoE, um expert depois do outro.
pub(crate) struct MoeQ {
    pub gate_exps: QWeight,
    pub up_exps: QWeight,
    pub down_exps: QWeight,
}

/// Ativações do caminho MoE, compartilhadas pelas camadas do shard. Todas por token do
/// bloco, como as demais.
pub(crate) struct MoeBufs {
    /// Logits do roteador + o do gate do compartilhado: [n_expert + 1].
    pub logits: Buf,
    /// Experts escolhidos: [n_usados] (u32).
    pub ids: Buf,
    /// Pesos dos escolhidos + sigmoid do gate do compartilhado: [n_usados + 1].
    pub w: Buf,
    /// gate, up e SwiGLU por slot: [n_usados * n_ff_exp].
    pub g: Buf,
    pub u: Buf,
    pub act: Buf,
    /// SwiGLU quantizado para o `down` dos experts.
    pub xq: Buf,
    pub xd: Buf,
    /// Saída do `down` de cada slot: [n_usados * n_embd].
    pub y: Buf,
    /// Tiles e slots agrupados por expert para o GEMM do prefill — ver `moe_contar.comp`.
    pub mapa: Buf,
}

/// Pesos quantizados do que fica entre as duas normas da camada, já na VRAM.
pub(crate) enum MixerQ {
    Attn {
        attn_q: QWeight,
        attn_k: QWeight,
        attn_v: QWeight,
        attn_output: QWeight,
    },
    /// Atenção linear do qwen35 — ver `docs/qwen35-arquitetura.md`.
    Delta {
        attn_qkv: QWeight,
        attn_gate: QWeight,
        ssm_out: QWeight,
    },
}

/// Peso residente em VRAM junto com o tipo, que decide qual shader de matvec usar.
pub(crate) struct QWeight {
    pub ty: gguf::GgmlType,
    pub gpu: GpuTensor,
}

/// Buffers f32 auxiliares residentes de uma camada.
pub(crate) struct LayerAux {
    pub attn_norm: Buf,
    pub ffn_norm: Buf,
    pub q_bias: Option<Buf>,
    pub k_bias: Option<Buf>,
    pub v_bias: Option<Buf>,
    /// QK-norm por cabeça (qwen35): [head_dim].
    pub q_norm: Option<Buf>,
    pub k_norm: Option<Buf>,
    /// Pesos e estado residente da atenção linear.
    pub delta: Option<DeltaBufs>,
    /// Roteador do MoE em f32, com o gate do compartilhado como última linha.
    pub roteador: Option<Buf>,
    pub indexer: Option<IndexerBufs>,
}

/// Ativações intermediárias do caminho de atenção linear, compartilhadas por todas as
/// camadas do shard (uma camada por vez usa cada uma).
pub(crate) struct DnBufs {
    /// Projeção q|k|v antes e depois da convolução: [conv_dim].
    pub qkv: Buf,
    pub conv: Buf,
    /// `z`, o gate que fecha a norma da saída: [value_dim].
    pub z: Buf,
    /// (g, beta) por cabeça de valor: [n_v_heads * 2].
    pub gb: Buf,
    /// q e k já normalizados em L2: [key_dim] cada.
    pub qn: Buf,
    pub kn: Buf,
    /// Saída da recorrência e da norma gated: [value_dim].
    pub out: Buf,
    pub normed: Buf,
    /// Ativação quantizada própria do caminho linear. Separada da global para que a
    /// projeção de saída não dispute o buffer com o FFN da mesma camada.
    pub xq: Buf,
    pub xd: Buf,
}

/// Canais que a convolução causal cobre: q, k (com as cabeças de chave) e v.
pub(crate) fn conv_dim_de(dn: &llama_model::DeltaNetConfig) -> usize {
    dn.d_state * dn.n_k_heads * 2 + dn.head_v_dim() * dn.n_v_heads
}

/// Pesos f32 e **estado recorrente** de uma camada de atenção linear.
///
/// `estado` e `janela` são o que substitui o KV-cache: tamanho fixo, lidos e reescritos a
/// cada token. Ficam na mesma VRAM do shard, então acompanham o layer-split de graça.
pub(crate) struct DeltaBufs {
    pub conv1d: Buf,
    /// (ssm_a, dt_bias) por cabeça, empacotados como o `dn_gates` os consome.
    pub adt: Buf,
    pub alpha: Buf,
    pub beta: Buf,
    pub norm: Buf,
    /// [n_v_heads * d_state * d_state] — o histórico inteiro da sequência.
    pub estado: Buf,
    /// [conv_dim * (d_conv - 1)] — os tokens anteriores que a convolução ainda enxerga.
    pub janela: Buf,
    /// Cópias de `estado` e `janela` depois de cada token do verify menos o último —
    /// `snap[i]` guarda o estado **depois do token `i`** do bloco.
    ///
    /// É o que o rollback restaura quando uma proposta da cabeça MTP é rejeitada: manter
    /// `m` tokens é restaurar `snap[m - 1]`. Vazios sem MTP — são 3,2 MB por camada e
    /// ponto (310 MB total no Qwen3.8-27B), que não faz sentido reservar no caminho
    /// padrão.
    pub estado_snap: Vec<Buf>,
    pub janela_snap: Vec<Buf>,
}

/// Identifica qual pipeline um dispatch usa (resolvido em `pipe_of`).
#[derive(Clone, Copy)]
pub(crate) enum PipeId {
    Matvec,
    MatvecQ5K,
    MatvecQ6K,
    MatvecQ4K,
    /// As mesmas quatro pipelines com `COLS = n_batch`: só o plano de prefill as usa.
    MatvecB,
    MatvecQ5KB,
    MatvecQ6KB,
    MatvecQ4KB,
    /// GEMM Q4_K com tiling em LDS — experimental, ver [`gemm_prefill`].
    MulMmQ4K,
    MulMmQ5K,
    MulMmQ6K,
    /// O mesmo GEMM para Q3_K (`TIPO = 3`).
    MulMmQ3K,
    /// E para Q8_0 (`TIPO = 4`), só acima de 32 colunas.
    MulMmQ80,
    /// As mesmas quatro com `COLS = VERIFY_TOK`: só o plano de verify do MTP as usa.
    MatvecV,
    MatvecQ5KV,
    MatvecQ6KV,
    MatvecQ4KV,
    QuantizeX,
    /// Residual + parciais da RMSNorm — ver `norm_fused.comp`.
    NormFused,
    /// Escala + quantização, fechando a redução do `NormFused`.
    NormP2,
    Rope,
    /// Converte K/V do passo para o cache em f16 empacotado — `kv_pack.comp`.
    KvPack,
    Attention,
    AttentionSplit,
    AtencaoBloco,
    AttnReduce,
    /// silu(gate) * up + quantização em int8 na mesma passada — `swiglu_quant.comp`.
    SwigluQuant,
    Add,
    DeltaNet,
    DnConv,
    DnGates,
    DnNorm,
    /// L2 de q e k num dispatch só — o modo 0 do `dn_norm`, fundido.
    DnL2Qk,
    /// Portão sigmoide + quantização em int8 na mesma passada — `gate_quant.comp`.
    GateQuant,
    /// Q3_K denso, nas três larguras (decode, bloco de prefill, verify).
    MatvecQ3K,
    MatvecQ3KB,
    MatvecQ3KV,
    /// Matvec dos experts escolhidos (`moe_matvec.comp`), Q3_K, IQ3_XXS, Q5_K e Q6_K.
    MoeQ3K,
    MoeIq3,
    MoeQ5K,
    MoeQ6K,
    MoeRouter,
    MoeTopk,
    MoeCombine,
    MoeContar,
    /// Experts agrupados por expert no prefill (`moe_agrupado.comp`).
    MoeAgrupadoQ3K,
    MoeAgrupadoIq3,
    MoeAgrupadoQ5K,
    MoeAgrupadoQ6K,
    MoeQ4K,
    MoeIq4,
    MoeAgrupadoQ4K,
    MoeAgrupadoIq4,
    /// Hyper-connections do Qwen4, na ordem — ver `plano_hc`.
    HcNorm,
    HcQuant,
    HcLo,
    HcMix,
    /// Camada de n-gramas do Qwen4 — ver `plano_ple`.
    PleGate,
    PleConv,
    /// Atenção esparsa do Qwen4 — ver `Qsa`.
    QsaPool,
    QsaScore,
    QsaScoreBloco,
    QsaTopk,
    QsaAttn,
    QsaAttnCache,
    QsaMarcar,
    QsaNumerar,
    QsaCopiar,
    /// Entrada do bloco MTP do Qwen4 — `mtp_eh.comp`.
    MtpEh,
}

impl PipeId {
    pub(crate) fn label(self) -> &'static str {
        match self {
            PipeId::Matvec => "matvec",
            PipeId::MatvecQ5K => "matvec_q5k",
            PipeId::MatvecQ6K => "matvec_q6k",
            PipeId::MatvecQ4K => "matvec_q4k",
            PipeId::MatvecB => "matvec_b",
            PipeId::MatvecQ5KB => "matvec_q5k_b",
            PipeId::MatvecQ6KB => "matvec_q6k_b",
            PipeId::MatvecQ4KB => "matvec_q4k_b",
            PipeId::MulMmQ4K => "mul_mm_q4k",
            PipeId::MulMmQ5K => "mul_mm_q5k",
            PipeId::MulMmQ6K => "mul_mm_q6k",
            PipeId::MulMmQ3K => "mul_mm_q3k",
            PipeId::MulMmQ80 => "mul_mm_q80",
            PipeId::MatvecV => "matvec_v",
            PipeId::MatvecQ5KV => "matvec_q5k_v",
            PipeId::MatvecQ6KV => "matvec_q6k_v",
            PipeId::MatvecQ4KV => "matvec_q4k_v",
            PipeId::QuantizeX => "quantize_x",
            PipeId::NormFused => "norm_fused",
            PipeId::NormP2 => "norm_p2",
            PipeId::Rope => "rope",
            PipeId::KvPack => "kv_pack",
            PipeId::Attention => "attention",
            PipeId::AttentionSplit => "attention_split",
            PipeId::AtencaoBloco => "atencao_bloco",
            PipeId::AttnReduce => "attn_reduce",
            PipeId::SwigluQuant => "swiglu_quant",
            PipeId::Add => "add",
            PipeId::DeltaNet => "delta_net",
            PipeId::DnConv => "dn_conv",
            PipeId::DnGates => "dn_gates",
            PipeId::DnNorm => "dn_norm",
            PipeId::DnL2Qk => "dn_l2_qk",
            PipeId::GateQuant => "gate_quant",
            PipeId::MatvecQ3K => "matvec_q3k",
            PipeId::MatvecQ3KB => "matvec_q3k_b",
            PipeId::MatvecQ3KV => "matvec_q3k_v",
            PipeId::MoeQ3K => "moe_q3k",
            PipeId::MoeIq3 => "moe_iq3",
            PipeId::MoeQ5K => "moe_q5k",
            PipeId::MoeQ6K => "moe_q6k",
            PipeId::MoeRouter => "moe_router",
            PipeId::MoeTopk => "moe_topk",
            PipeId::MoeCombine => "moe_combine",
            PipeId::MoeContar => "moe_contar",
            PipeId::MoeAgrupadoQ3K => "moe_agrupado_q3k",
            PipeId::MoeAgrupadoIq3 => "moe_agrupado_iq3",
            PipeId::MoeAgrupadoQ5K => "moe_agrupado_q5k",
            PipeId::MoeAgrupadoQ6K => "moe_agrupado_q6k",
            PipeId::MoeQ4K => "moe_q4k",
            PipeId::MoeIq4 => "moe_iq4",
            PipeId::MoeAgrupadoQ4K => "moe_agrup_q4k",
            PipeId::MoeAgrupadoIq4 => "moe_agrup_iq4",
            PipeId::HcNorm => "hc_norm",
            PipeId::HcQuant => "hc_quant",
            PipeId::HcLo => "hc_lo",
            PipeId::HcMix => "hc_mix",
            PipeId::PleGate => "ple_gate",
            PipeId::PleConv => "ple_conv",
            PipeId::QsaPool => "qsa_pool",
            PipeId::QsaScore => "qsa_score",
            PipeId::QsaScoreBloco => "qsa_score_bloco",
            PipeId::QsaTopk => "qsa_topk",
            PipeId::QsaAttn => "qsa_attn",
            PipeId::QsaAttnCache => "qsa_attn_cache",
            PipeId::QsaMarcar => "qsa_marcar",
            PipeId::QsaNumerar => "qsa_numerar",
            PipeId::QsaCopiar => "qsa_copiar",
            PipeId::MtpEh => "mtp_eh",
        }
    }

    /// Índices dos bindings que o shader **lê** e dos que ele **escreve**. Um binding
    /// declarado `inout` no GLSL (sem `readonly`/`writeonly`) aparece nas duas listas.
    ///
    /// É o que permite decidir se dois dispatches vizinhos podem rodar concorrentes —
    /// ver `marcar_barreiras`. A tabela espelha os qualificadores dos `.comp`: trocar um
    /// `readonly` por `writeonly` lá obriga a mexer aqui, ou a barreira some e o resultado
    /// passa a depender do escalonamento.
    fn acessos(self) -> (&'static [usize], &'static [usize]) {
        match self {
            // weight, xq, xd → out
            // weight, xq, xd, bias → out
            PipeId::Matvec
            | PipeId::MatvecQ5K
            | PipeId::MatvecQ6K
            | PipeId::MatvecQ4K
            | PipeId::MatvecB
            | PipeId::MatvecQ5KB
            | PipeId::MatvecQ6KB
            | PipeId::MatvecQ4KB
            | PipeId::MulMmQ4K
            | PipeId::MulMmQ5K
            | PipeId::MulMmQ6K
            | PipeId::MulMmQ3K
            | PipeId::MulMmQ80
            | PipeId::MatvecV
            | PipeId::MatvecQ5KV
            | PipeId::MatvecQ6KV
            | PipeId::MatvecQ4KV
            | PipeId::MatvecQ3K
            | PipeId::MatvecQ3KB
            | PipeId::MatvecQ3KV
            // weight, xq, xd, ids → out
            | PipeId::MoeQ3K
            | PipeId::MoeIq3
            | PipeId::MoeQ5K
            | PipeId::MoeQ6K
            // weight, xq, xd, mapa → out
            | PipeId::MoeAgrupadoQ3K
            | PipeId::MoeAgrupadoIq3
            | PipeId::MoeAgrupadoQ5K
            | PipeId::MoeAgrupadoQ6K
            | PipeId::MoeQ4K
            | PipeId::MoeIq4
            | PipeId::MoeAgrupadoQ4K
            | PipeId::MoeAgrupadoIq4 => (&[0, 1, 2, 4], &[3]),
            // x inout, saída do bloco, injeção → parciais por stream.
            PipeId::HcNorm => (&[0, 1, 2], &[0, 3]),
            PipeId::HcQuant => (&[0, 1, 2], &[3, 4]),
            PipeId::HcLo => (&[0], &[1, 2]),
            // x, w, parciais, gate → entrada do bloco, em f32 e em int8.
            PipeId::HcMix => (&[0, 1, 2, 3], &[4, 5, 6]),
            PipeId::PleGate => (&[0, 1, 2, 3, 4], &[5]),
            // histórico e stream são inout.
            PipeId::PleConv => (&[0, 1, 2, 3, 4, 5], &[0, 5]),
            // chaves cruas, anel → chaves dos blocos (modo 0) ou anel (modo 1).
            PipeId::QsaPool => (&[0, 1, 2, 3], &[1, 4]),
            PipeId::QsaScore | PipeId::QsaScoreBloco => (&[0, 1], &[2]),
            PipeId::QsaTopk => (&[0], &[1]),
            PipeId::QsaAttn | PipeId::QsaAttnCache => (&[0, 1, 2, 4, 5, 6, 7], &[3]),
            PipeId::QsaMarcar => (&[0, 1], &[1]),
            PipeId::QsaNumerar => (&[1], &[2, 3]),
            PipeId::QsaCopiar => (&[3, 4, 5], &[6, 7]),
            PipeId::MtpEh => (&[0, 1], &[2, 3]),
            PipeId::MoeContar => (&[0], &[1]),
            PipeId::MoeRouter => (&[0, 1], &[2]),
            PipeId::MoeTopk => (&[0], &[1, 2]),
            // a saída do FFN é inout: entra o compartilhado, sai a soma.
            PipeId::MoeCombine => (&[0, 1, 2], &[0]),
            PipeId::Attention | PipeId::AttentionSplit | PipeId::AtencaoBloco => {
                (&[0, 1, 2], &[3])
            }
            PipeId::AttnReduce => (&[0], &[1]),
            PipeId::QuantizeX => (&[0], &[1, 2]),
            // a saída é inout: a segunda passada relê o que a primeira escreveu.
            PipeId::SwigluQuant => (&[0, 1, 2], &[2, 3, 4]),
            // x é inout (recebe o residual); sai a soma parcial por workgroup.
            PipeId::NormFused => (&[0, 1], &[0, 2]),
            PipeId::NormP2 => (&[0, 1, 2], &[3, 4, 5]),
            // x é inout: o RoPE gira em cima do próprio buffer, o Add acumula nele.
            PipeId::Rope | PipeId::Add => (&[0, 1], &[0]),
            // k, freq → KV-cache. O binding do cache é o buffer inteiro, porque o offset
            // do slot só existe na gravação — ver `marcar_barreiras`.
            PipeId::KvPack => (&[0, 1], &[2, 3]),
            // o estado recorrente (binding 0) é lido e reescrito no mesmo dispatch.
            PipeId::DeltaNet => (&[0, 1, 2, 3, 4], &[0, 5]),
            PipeId::DnConv => (&[0, 1, 2], &[0, 3]),
            PipeId::DnGates => (&[0, 1, 2, 3], &[4]),
            PipeId::DnNorm => (&[0, 1, 2], &[3]),
            // conv (q|k contíguos) → qn, kn.
            PipeId::DnL2Qk => (&[0], &[1, 2]),
            // dst é inout (recebe o portão) e sai também quantizado em xq/xd.
            PipeId::GateQuant => (&[0, 1], &[0, 2, 3]),
        }
    }
}

/// Trecho de um buffer que uma op toca: (buffer, offset em bytes, bytes).
pub(crate) type Faixa = (vk::Buffer, vk::DeviceSize, vk::DeviceSize);

/// Duas faixas colidem quando são do mesmo buffer e os intervalos se cruzam.
fn sobrepoe(a: &Faixa, b: &Faixa) -> bool {
    a.0 == b.0 && a.1 < b.1 + b.2 && b.1 < a.1 + a.2
}

/// Como obter os bytes de push-constant de um dispatch no momento da gravação.
pub(crate) enum PushSpec {
    /// Push totalmente conhecido na construção do plano.
    Static(Vec<u8>),
    /// RoPE: precisa de `pos` na gravação. `n_head` e o passo entre cabeças são fixos.
    Rope { n_head: u32, stride: u32 },
    /// Conversão de K/V para o cache f16: o destino sai da posição do primeiro token do
    /// bloco, conhecida só na gravação. `n_tok` é a largura do plano dono do dispatch.
    KvPack { slot: u32, n_tok: u32 },
    /// Attention: precisa de `total_len`. `kv_layer_off` fixo.
    Attention { kv_layer_off: u32 },
    /// Redução dos parciais do split: precisa do número de fatias, escolhido na gravação
    /// a partir de `total_len`.
    AttnReduce,
    /// Nota e seleção dos blocos da atenção esparsa: precisam de `total_len`.
    Qsa { n_tok: u32 },
    /// Chaves dos blocos: idem, e o modo (chaves ou anel).
    QsaPool { n_tok: u32, modo: u32 },
}

/// Push constants só de inteiros, conhecidos na construção do plano.
fn push_u32(v: &[usize]) -> PushSpec {
    PushSpec::Static(
        v.iter()
            .flat_map(|&x| u32::try_from(x).unwrap_or(u32::MAX).to_le_bytes())
            .collect(),
    )
}

/// Fecha um dispatch genérico do plano: pipeline, bindings, grupos e push constants.
type MkDispatch<'a> = dyn Fn(
        PipeId,
        &[(vk::Buffer, vk::DeviceSize, vk::DeviceSize)],
        u32,
        PushSpec,
    ) -> Result<PlannedOp, MatmulError>
    + 'a;

/// Matvec simples: peso quantizado, entrada, `n_in`, `n_out`.
type MkMatvec<'a> = dyn Fn(&QWeight, &Buf, usize, usize) -> Result<PlannedOp, MatmulError> + 'a;

/// Matvec cuja saída vai para um par de buffers.
type MkMatvecCom<'a> =
    dyn Fn(&QWeight, &Buf, (&Buf, &Buf), usize, usize) -> Result<PlannedOp, MatmulError> + 'a;

/// Como [`MkMatvecCom`], com o número de colunas escolhido por quem chama (antes de `n_in`).
type MkMatvecCols<'a> = dyn Fn(&QWeight, &Buf, (&Buf, &Buf), usize, usize, usize) -> Result<PlannedOp, MatmulError>
    + 'a;

/// Uma op do token. `Dispatch` usa um descriptor set pré-escrito; as cópias não.
pub(crate) enum PlannedOp {
    Dispatch {
        pipe: PipeId,
        set: vk::DescriptorSet,
        groups: u32,
        /// Dimensão Y do dispatch: o token do bloco nos shaders que batcham por ela
        /// (`attention`, `rope`, `norm_fused`, `norm_p2`). 1 no plano de decode.
        groups_y: u32,
        push: PushSpec,
        /// Faixas de memória lidas e escritas, derivadas dos bindings e de `PipeId::acessos`.
        /// Só servem a `marcar_barreiras`, no build.
        le: Vec<Faixa>,
        esc: Vec<Faixa>,
        /// Bytes lidos por dispatch, para a coluna `GB/s` do perfil. `0` = não anotado.
        /// Derivado das faixas de leitura — ver o cálculo em `build_plan`.
        bytes: u64,
    },
    /// Embedding lookup: copia a linha de cada token do bloco de `token_embd` para `b_x`.
    Embed,
    /// Cópia device-to-device de um trecho fixo: o snapshot do estado recorrente entre os
    /// dois tokens do verify, e o staging do embedding no plano da cabeça MTP.
    Copia {
        src: vk::Buffer,
        dst: vk::Buffer,
        /// Deslocamento em bytes na origem e no destino.
        de: vk::DeviceSize,
        para: vk::DeviceSize,
        bytes: vk::DeviceSize,
    },
    /// Copia o hidden de um dos tokens do último passo (`b_x`) para o buffer da cabeça.
    /// **Qual** token é escolhido na gravação: depois de um verify aceito é o segundo,
    /// depois de um rejeitado (ou de um decode simples) é o primeiro.
    CopiaHidden,
    /// Atenção com dois caminhos prontos: um workgroup por cabeça (contexto curto) ou o
    /// KV fatiado entre workgroups mais a redução dos parciais (contexto longo).
    ///
    /// A escolha depende de `total_len`, que só existe na gravação do command buffer —
    /// por isso os dois ficam no plano e só um é gravado por token.
    Atencao {
        curto: Box<PlannedOp>,
        split: Box<PlannedOp>,
        reduce: Box<PlannedOp>,
        /// No bloco de prefill: a atenção com o KV compartilhado pelo tile de Q
        /// (`atencao_bloco.comp`), no lugar do `split`. `None` no decode e quando a
        /// geometria não serve (ver [`atencao_bloco_serve`]).
        bloco: Option<Box<PlannedOp>>,
        /// `Some` no Qwen4: a atenção esparsa, usada acima de [`QSA_ATE`] posições.
        qsa: Option<Box<Qsa>>,
    },
}

impl PlannedOp {
    /// Cópia do começo de `src` para o começo de `dst`.
    fn copia(src: &Buf, dst: &Buf, bytes: vk::DeviceSize) -> Self {
        Self::Copia {
            src: src.buffer,
            dst: dst.buffer,
            de: 0,
            para: 0,
            bytes,
        }
    }

    /// Rótulo da op — o mesmo em `dbg_plano`, na timeline e na tabela do perfil.
    fn label(&self) -> &'static str {
        match self {
            PlannedOp::Dispatch { pipe, .. } => pipe.label(),
            PlannedOp::Embed => "embed",
            PlannedOp::Copia { .. } | PlannedOp::CopiaHidden => "copia",
            PlannedOp::Atencao { .. } => "attention",
        }
    }
}

/// Linhas de query por workgroup do `atencao_bloco.comp` (32 grupos de 8 lanes × 2 linhas).
const ATENCAO_BLOCO_LINHAS: usize = 64;

/// Tokens do bloco que um workgroup do `atencao_bloco.comp` cobre, quando a geometria serve:
/// head_dim 256, `n_rep` par e o bloco múltiplo desses tokens.
pub(crate) fn atencao_bloco_serve(
    head_dim: usize,
    n_head: usize,
    n_head_kv: usize,
    n_tok: usize,
) -> Option<usize> {
    let n_rep = n_head / n_head_kv.max(1);
    if head_dim != 256 || n_rep == 0 || !n_rep.is_multiple_of(2) || n_rep > ATENCAO_BLOCO_LINHAS {
        return None;
    }
    let tt = ATENCAO_BLOCO_LINHAS / n_rep;
    (n_tok > 1 && n_tok.is_multiple_of(tt)).then_some(tt)
}

/// Fatias do KV para o `atencao_bloco.comp`: o bastante para ~240 workgroups (4 por CU nas
/// 60 CUs), sem fatia menor que 64 posições.
pub(crate) fn splits_do_bloco(total_len: u32, workgroups: u32) -> u32 {
    let por_ocupacao = 240u32.div_ceil(workgroups.max(1));
    por_ocupacao
        .min((total_len / 64).max(1))
        .clamp(1, MAX_SPLITS as u32)
}

/// Em quantas fatias dividir o KV. 1 mantém o caminho de um workgroup por cabeça.
///
/// Com o KV curto a cadeia serial do `attention.comp` já é curta e a redução não se
/// paga; a partir de alguns milhares de posições ela domina o token (medido: 18 GB/s
/// efetivos contra ~500 GB/s dos matvec) e fatiar recupera a ocupância.
pub(crate) fn splits_do_kv(total_len: u32) -> u32 {
    let forcado = SPLITS_FORCADOS.load(std::sync::atomic::Ordering::Relaxed);
    if forcado > 0 {
        return forcado.min(MAX_SPLITS as u32);
    }
    /// Posições por fatia. Abaixo disso o workgroup nasce sem trabalho suficiente para
    /// pagar a escrita do parcial.
    const POR_FATIA: u32 = 512;
    (total_len / POR_FATIA).clamp(1, MAX_SPLITS as u32)
}

/// Sobrescreve o número de fatias (0 = automático). `LLAMA_RS_ATTN_SPLIT=N` no ambiente,
/// ou [`forcar_splits`] em teste — é o que permite comparar os dois caminhos no mesmo
/// processo e medir a diferença sem trocar de binário.
static SPLITS_FORCADOS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

pub fn forcar_splits(n: u32) {
    SPLITS_FORCADOS.store(n, std::sync::atomic::Ordering::Relaxed);
}

/// Lê `LLAMA_RS_ATTN_SPLIT` uma vez, na construção do backend.
fn splits_do_ambiente() {
    if let Some(n) = std::env::var("LLAMA_RS_ATTN_SPLIT")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
    {
        forcar_splits(n);
    }
}

/// Teto de fatias do KV: o buffer de parciais é dimensionado por ele.
pub(crate) const MAX_SPLITS: usize = 16;

/// Pesos e buffers próprios do bloco de multi-token prediction (`blk.{n_layer}.*`).
///
/// O bloco **é de atenção**, mesmo ocupando uma posição que a regra `eh_linear` diria ser
/// linear — o GGUF traz `attn_q/k/v/output` e nenhum `ssm_*`. Consequência prática: ele
/// não tem estado recorrente, só um KV-cache próprio de `kv_dim` por posição (8 KB no
/// Qwen3.8-27B), e por isso a cabeça não entra no rollback.
///
/// Quase todas as ativações são emprestadas do plano principal (`b_normed`, `b_q`, `b_k`,
/// `b_v`, `b_attn`, `b_proj`, `b_gate`, `b_up`, `b_xq`, `b_xd`, `b_parciais`, `b_logits`):
/// a cabeça roda **entre** dois passos do modelo, com a GPU ociosa e os logits do passo
/// anterior já lidos. O que precisa ser próprio é o que sobrevive ao passo (`kcache`,
/// `vcache`) ou o que seria destruído antes de ser lido (`b_h`, `b_eh`, `b_x`).
pub(crate) struct MtpBufs {
    pub eh_proj: QWeight,
    pub attn_q: QWeight,
    pub attn_k: QWeight,
    pub attn_v: QWeight,
    pub attn_output: QWeight,
    pub ffn_gate: QWeight,
    pub ffn_up: QWeight,
    pub ffn_down: QWeight,
    pub enorm: Buf,
    pub hnorm: Buf,
    pub shared_head_norm: Buf,
    pub attn_norm: Buf,
    pub ffn_norm: Buf,
    pub q_norm: Option<Buf>,
    pub k_norm: Option<Buf>,
    /// Linha crua da tabela de embedding do token amostrado, vinda do host. [n_embd]
    pub emb_stage: Buf,
    pub b_emb: Buf,
    /// Cópia do hidden do passo anterior. O plano principal deixa **os dois** hidden do
    /// verify em `b_x`, e qual deles a cabeça consome depende de aceitação ou rejeição —
    /// por isso a cópia entra no command buffer com o offset escolhido na gravação.
    pub b_h: Buf,
    /// `[enorm(emb) ; hnorm(h)]` — a concatenação é escrita nos offsets 0 e n_embd do
    /// mesmo buffer, então não existe op de concatenar. [2 * n_embd]
    pub b_eh: Buf,
    /// Stream residual do bloco. Separada de `b_x` do modelo, que ainda guarda o hidden.
    pub b_x: Buf,
    pub b_ffn: Buf,
    pub kcache: Buf,
    pub vcache: Buf,
    /// Posições já escritas no cache do bloco. Anda 1 por proposta, como a referência de
    /// CPU (`MtpHead::propor`) — o cache da cabeça é dela, não acompanha o do modelo.
    pub len: RefCell<usize>,
}

/// Todo o estado residente do modelo (pesos + aux + KV + ativações). `None` no
/// construtor de micro-teste `new_pipelines_only`; `Some` após `new`.
pub(crate) struct ResidentState<'w> {
    pub cfg: Cfg,
    /// Memória device-local dos pesos, em chunks. Os `GpuTensor` de `qw`/`output_w`
    /// apontam para pedaços dela e não têm memória própria — ver `GpuTensor::memory`.
    pub pesos_mem: crate::alloc::GpuAllocator,
    pub qw: Vec<LayerQ>,
    /// Só no último shard.
    pub output_w: Option<QWeight>,
    /// Mistura final do Qwen4, no lugar da norma de saída.
    pub hc_final: Option<HcQ>,
    pub aux: Vec<LayerAux>,
    pub output_norm_buf: Buf,
    pub freq_buf: Buf,
    /// Tabela de embedding **quantizada**, emprestada do GGUF. Manter em VRAM custaria
    /// vocab*n_embd*4 (3.1 GB no 14B) para ler **uma** linha por token, e dequantizá-la
    /// no host custaria a mesma coisa em RAM; a linha do token é dequantizada no passo e
    /// sobe por `embd_stage`, ao custo de poucos µs. `None` fora do primeiro shard.
    pub token_embd: Option<llama_model::TokenEmbd<'w>>,
    pub embd_stage: Buf,
    /// KV-cache em f16, um buffer por camada de atenção (`slots_kv`): um só passaria dos 4 GiB
    /// que o driver aceita, e assim cada camada pode ficar na VRAM ou na RAM.
    pub kcache: Vec<Buf>,
    pub vcache: Vec<Buf>,
    /// Os slots a partir deste têm o KV na RAM.
    pub kv_na_vram: usize,
    pub qsa: Option<QsaBufs>,
    pub b_x: Buf,
    pub b_normed: Buf,
    /// Somas parciais dos quadrados, uma por workgroup do `NormFused` (ver `norm_fused.comp`).
    pub b_parciais: Buf,
    pub b_q: Buf,
    pub b_k: Buf,
    pub b_v: Buf,
    pub b_attn: Buf,
    /// Parciais (m, l, acc) da atenção com o KV fatiado — ver `splits_do_kv`.
    pub b_attn_split: Buf,
    pub b_proj: Buf,
    pub b_gate: Buf,
    pub b_up: Buf,
    pub b_act: Buf,
    pub b_logits: Buf,
    /// Saída do FFN. Separada de `b_proj` (saída do mixer) porque compartilhar as duas
    /// esconde de qual das duas veio um valor quando se lê o buffer para diagnóstico.
    pub b_ffn: Buf,
    /// Buffers do caminho de atenção linear (qwen35). `None` nas arquiteturas densas.
    pub dn: Option<DnBufs>,
    /// Buffers do MoE (qwen35moe). `None` nos modelos sem experts.
    pub moe: Option<MoeBufs>,
    pub hc: Option<HcBufs>,
    /// Só no shard que executa a camada de n-gramas, que é o primeiro.
    pub ple: Option<PleBufs>,
    pub ple_tabela: Option<&'w llama_model::PleTabela>,
    /// Tokens da sequência por posição: o hash de n-gramas olha os anteriores ao passo.
    pub historico: RefCell<Vec<u32>>,
    /// Ativacao quantizada em int8 (8 uints por bloco de 32) e escala por bloco,
    /// produzidas uma vez por matvec pelo dispatch `QuantizeX`.
    pub b_xq: Buf,
    pub b_xd: Buf,
    /// Staging host-visible dos logits, alocado uma vez. A copia entra no proprio
    /// command buffer do token: alocar 608 KB (`vkAllocateMemory`) e submeter um
    /// segundo command buffer a cada token custava mais que o readback em si.
    pub logits_host: Buf,
    /// Mapa persistente de `logits_host`. Mapear/desmapear por token custa dois ioctls no
    /// caminho crítico. Válido enquanto o `State` viver (unmap no Drop).
    pub logits_mapa: crate::ffi::Mapa,
    pub len: RefCell<usize>,
    /// Cópia do `estado` e da `janela` de cada camada linear numa fronteira de turno, para
    /// que uma divergência depois dela não custe reprocessar o prompt inteiro — ver
    /// `marcar_snapshot`. Alocada no primeiro snapshot, não na carga: são ~155 MB de VRAM
    /// que só quem serve várias requisições sobre a mesma sessão usa. Fica vazia nas
    /// arquiteturas densas, onde não há nada recorrente e o snapshot é só o comprimento
    /// do KV.
    pub snap: RefCell<Vec<Buf>>,
    /// Comprimento do KV-cache no snapshot. `None` = nenhum snapshot válido.
    pub snap_len: std::cell::Cell<Option<usize>>,
    pub plan: Vec<PlannedOp>,
    /// Paralelo a `plan`: se a op precisa de uma barreira de memória **antes** dela.
    /// Calculado uma vez em `marcar_barreiras`.
    pub barreiras: Vec<bool>,
    /// O mesmo par para o bloco de `cfg.n_batch` tokens do prefill. Vazio quando
    /// `n_batch == 1`, e aí o prefill usa o plano de decode token a token.
    pub plan_batch: Vec<PlannedOp>,
    pub barreiras_batch: Vec<bool>,
    /// O mesmo plano de prefill com larguras menores que o bloco ([`TAMANHOS_RESTO`]), em
    /// ordem decrescente: (tokens, plano, barreiras).
    pub planos_resto: Vec<(usize, Vec<PlannedOp>, Vec<bool>)>,
    /// O mesmo par para o bloco de dois tokens do verify. Vazio sem MTP.
    pub plan_verify: Vec<PlannedOp>,
    pub barreiras_verify: Vec<bool>,
    /// Cabeça de multi-token prediction residente, quando o backend foi construído com
    /// MTP ligado — ver [`ResidentForward::new_shard_com`].
    pub mtp: Option<MtpBufs>,
    pub mtp_qwen4: Option<MtpQwen4>,
    pub mtp_plan: Vec<PlannedOp>,
    pub mtp_barreiras: Vec<bool>,
    /// Command buffer gravado **uma vez** com as cópias de volta dos snapshots. O
    /// conteúdo é estático (origem, destino e tamanho não mudam), então a rejeição custa
    /// só um submit. `None` sem MTP ou sem camada de atenção linear.
    pub rollback_cmds: Vec<vk::CommandBuffer>,
    /// Só no primeiro shard do layer split com MTP — ver [`Adiantamento`].
    pub adiantamento: Option<Adiantamento>,
    pub token_cmd: vk::CommandBuffer,
    /// Command buffers de reserva do bloco de prefill, um por camada de atenção do plano
    /// do bloco: o bloco vai em vários submits (ver `cortar_submit`), e cada um precisa do
    /// seu, porque os anteriores ainda estão na GPU quando o seguinte é gravado.
    pub lote_cmds: Vec<vk::CommandBuffer>,
    pub token_fence: vk::Fence,
    /// Perfilamento por op via timestamp queries. `Some` só com LLAMA_RS_PROFILE=1.
    pub prof: Option<Prof>,
}

/// O que a gravação da cabeça MTP usa, qualquer que seja a arquitetura do bloco.
struct Cabeca<'s> {
    emb_stage: &'s Buf,
    b_h: &'s Buf,
    /// Stream residual do próprio bloco, que a segunda proposta realimenta.
    b_x: &'s Buf,
    len: &'s RefCell<usize>,
}

impl ResidentState<'_> {
    fn cabeca(&self) -> Option<Cabeca<'_>> {
        if let Some(m) = &self.mtp {
            return Some(Cabeca {
                emb_stage: &m.emb_stage,
                b_h: &m.b_h,
                b_x: &m.b_x,
                len: &m.len,
            });
        }
        // No Qwen4 o bloco roda sobre o `b_x` do modelo, que o verify seguinte reescreve.
        self.mtp_qwen4.as_ref().map(|m| Cabeca {
            emb_stage: &m.emb_stage,
            b_h: &m.b_h,
            b_x: &self.b_x,
            len: &m.len,
        })
    }
}

/// Acumulador de tempo de GPU por operação do plano, medido com timestamp queries.
/// Ativado por `LLAMA_RS_PROFILE=1`; fora disso nada é gravado no command buffer.
pub(crate) struct Prof {
    pub pool: vk::QueryPool,
    /// Nanossegundos de host por fase: gravacao do command buffer, submit+fence, leitura.
    pub host: RefCell<[u64; 3]>,
    /// Nanossegundos por tick do timestamp (VkPhysicalDeviceLimits::timestampPeriod).
    pub period_ns: f32,
    /// Nanossegundos acumulados por índice de op do plano.
    pub accum: RefCell<Vec<u64>>,
    pub tokens: std::cell::Cell<usize>,
    /// O mesmo para o plano do bloco de prefill, que tem outra lista de ops.
    pub accum_batch: RefCell<Vec<u64>>,
    pub blocos: std::cell::Cell<usize>,
    /// E o mesmo para o bloco de verify do MTP — terceira lista de ops, terceiro acumulador.
    pub accum_verify: RefCell<Vec<u64>>,
    pub verifies: std::cell::Cell<usize>,
    /// Zonas absolutas para a timeline (`--trace`). Vazio quando não se pede trace.
    pub spans: RefCell<Vec<GpuSpan>>,
    /// Limite de tokens gravados, para o arquivo não crescer sem fim.
    pub max_trace_tokens: usize,
}

/// Uma operação de GPU posicionada no relógio da CPU, para a timeline.
/// Qual shader de atenção linear rodar em `ResidentForward::dbg_dn`.
#[derive(Clone, Copy)]
pub enum DnPipe {
    DeltaNet,
    Conv,
    Gates,
    Norm,
    /// L2 de q e k fundida — `dn_l2_qk.comp`.
    L2Qk,
    /// Portão sigmoide + quantização fundidos — `gate_quant.comp`.
    GateQuant,
    /// SwiGLU + quantização fundidos — `swiglu_quant.comp`.
    SwigluQuant,
    /// Conversão de K/V para o cache em f16 empacotado — `kv_pack.comp`.
    KvPack,
    /// Não é do delta net, mas entra aqui para poder ser testado com o mesmo helper.
    QuantizeX,
    /// Idem — os dois passos da norma fundida, para testar o batch pela dimensão Y.
    NormFused,
    NormP2,
}

#[derive(Clone, Debug)]
pub struct GpuSpan {
    pub name: &'static str,
    pub start: std::time::Instant,
    pub end: std::time::Instant,
}

/// Backend de decode GPU-resident (1 GPU). Construído via `ResidentForward::new`.
pub struct ResidentForward<'ctx> {
    pub(crate) ctx: &'ctx VulkanContext,
    pub(crate) phys_idx: usize,
    pub(crate) dev: VulkanDevice,
    // pipelines (preenchidos na Task 9; campos públicos ao crate para as tasks de teste)
    pub(crate) matvec: ComputePipeline,
    pub(crate) quantize_x: ComputePipeline,
    pub(crate) matvec_q5k: ComputePipeline,
    pub(crate) matvec_q6k: ComputePipeline,
    pub(crate) matvec_q4k: ComputePipeline,
    // As mesmas quatro com COLS = batch_size(), para o plano de prefill.
    pub(crate) matvec_b: ComputePipeline,
    pub(crate) matvec_q5k_b: ComputePipeline,
    pub(crate) matvec_q6k_b: ComputePipeline,
    pub(crate) matvec_q4k_b: ComputePipeline,
    /// GEMM Q4_K com tiling em LDS, para o prefill. Criada sempre; só entra no plano com
    /// `LLAMA_RS_PREFILL_GEMM=1` — ver [`gemm_prefill`].
    pub(crate) mul_mm_q4k: ComputePipeline,
    /// O mesmo GEMM para Q5_K e Q6_K (`TIPO` = 1 e 2 no shader).
    pub(crate) mul_mm_q5k: ComputePipeline,
    pub(crate) mul_mm_q6k: ComputePipeline,
    pub(crate) mul_mm_q3k: ComputePipeline,
    pub(crate) mul_mm_q80: ComputePipeline,
    // As mesmas quatro com COLS = VERIFY_TOK, para o plano de verify do MTP.
    pub(crate) matvec_v: ComputePipeline,
    pub(crate) matvec_q5k_v: ComputePipeline,
    pub(crate) matvec_q6k_v: ComputePipeline,
    pub(crate) matvec_q4k_v: ComputePipeline,
    pub(crate) rmsnorm: ComputePipeline,
    pub(crate) norm_fused: ComputePipeline,
    pub(crate) norm_p2: ComputePipeline,
    pub(crate) rope: ComputePipeline,
    pub(crate) kv_pack: ComputePipeline,
    pub(crate) attention: ComputePipeline,
    /// Atenção com o KV fatiado entre workgroups + a redução dos parciais. Só entram
    /// com contexto longo, onde a cadeia serial do `attention` domina o token.
    pub(crate) attention_split: ComputePipeline,
    /// O mesmo contrato com um grupo de lanes por posição do KV — ver [`atencao16_serve`].
    pub(crate) attention_split16: ComputePipeline,
    pub(crate) attn_reduce: ComputePipeline,
    pub(crate) atencao_bloco: ComputePipeline,
    pub(crate) swiglu_quant: ComputePipeline,
    pub(crate) add: ComputePipeline,
    // Camadas de atenção linear (qwen35).
    pub(crate) delta_net: ComputePipeline,
    pub(crate) dn_conv: ComputePipeline,
    pub(crate) dn_gates: ComputePipeline,
    pub(crate) dn_norm: ComputePipeline,
    pub(crate) dn_l2_qk: ComputePipeline,
    pub(crate) gate_quant: ComputePipeline,
    // MoE (qwen35moe) e o Q3_K denso.
    pub(crate) matvec_q3k: ComputePipeline,
    pub(crate) matvec_q3k_b: ComputePipeline,
    pub(crate) matvec_q3k_v: ComputePipeline,
    pub(crate) moe_q3k: ComputePipeline,
    pub(crate) moe_iq3: ComputePipeline,
    pub(crate) moe_q5k: ComputePipeline,
    pub(crate) moe_q6k: ComputePipeline,
    pub(crate) moe_router: ComputePipeline,
    pub(crate) moe_topk: ComputePipeline,
    pub(crate) moe_combine: ComputePipeline,
    pub(crate) moe_contar: ComputePipeline,
    pub(crate) moe_agrupado_q3k: ComputePipeline,
    pub(crate) moe_agrupado_iq3: ComputePipeline,
    pub(crate) moe_agrupado_q5k: ComputePipeline,
    pub(crate) moe_agrupado_q6k: ComputePipeline,
    pub(crate) moe_q4k: ComputePipeline,
    pub(crate) moe_iq4: ComputePipeline,
    pub(crate) moe_agrupado_q4k: ComputePipeline,
    pub(crate) moe_agrupado_iq4: ComputePipeline,
    pub(crate) hc_norm: ComputePipeline,
    pub(crate) hc_quant: ComputePipeline,
    pub(crate) hc_lo: ComputePipeline,
    pub(crate) hc_mix: ComputePipeline,
    pub(crate) ple_gate: ComputePipeline,
    pub(crate) ple_conv: ComputePipeline,
    pub(crate) qsa_pool: ComputePipeline,
    pub(crate) qsa_score: ComputePipeline,
    pub(crate) qsa_score_bloco: ComputePipeline,
    pub(crate) qsa_topk: ComputePipeline,
    pub(crate) qsa_attn: ComputePipeline,
    pub(crate) qsa_attn_cache: ComputePipeline,
    pub(crate) qsa_marcar: ComputePipeline,
    pub(crate) qsa_numerar: ComputePipeline,
    pub(crate) qsa_copiar: ComputePipeline,
    pub(crate) mtp_eh: ComputePipeline,
    pub(crate) desc_pool: vk::DescriptorPool,
    pub(crate) state: Option<ResidentState<'ctx>>,
    /// Clock fixo enquanto houver geração (ver `pstate.rs`). Só no backend carregado.
    pstate: Option<crate::pstate::Pstate>,
    /// Há um passo submetido e ainda não aguardado (entre `iniciar` e `concluir`).
    em_voo: std::cell::Cell<bool>,
    /// Command buffer gravado e ainda não submetido.
    cmd_gravado: std::cell::Cell<Option<vk::CommandBuffer>>,
    /// Quando o passo em voo foi submetido — só para o perfil de host.
    t_submit: std::cell::Cell<Option<std::time::Instant>>,
    /// Stream residual recebida direto da GPU anterior, na VRAM **desta** (ver `p2p.rs`).
    /// Tem dois slots de um bloco: no pipeline do prefill a GPU anterior escreve o bloco
    /// k+1 enquanto esta ainda pode estar lendo o k.
    p2p_entrada: Option<Buf>,
    /// O `p2p_entrada` da próxima GPU, importado: a saída deste shard vai para ele.
    p2p_saida: Option<Buf>,
    p2p_slot: std::cell::Cell<usize>,
}

impl<'ctx> ResidentForward<'ctx> {
    pub(crate) fn phys(&self) -> &VulkanPhysicalDevice {
        &self.ctx.amd_compute_devices()[self.phys_idx]
    }

    /// Aloca um descriptor set do pool com o layout da pipeline dada.
    pub(crate) fn alloc_set(
        &self,
        pipe: &ComputePipeline,
    ) -> Result<vk::DescriptorSet, MatmulError> {
        let d = &self.dev.device;
        let info = vk::DescriptorSetAllocateInfo {
            descriptor_pool: self.desc_pool,
            descriptor_set_count: 1,
            p_set_layouts: &pipe.desc_set_layout,
            ..Default::default()
        };
        // d e pool válidos; layout vem da pipeline.
        Ok(d.allocate_descriptor_sets(&info)?[0])
    }

    /// Escreve `bindings` no `set` (na ordem 0..n) e despacha `pipe` com `push` bytes e
    /// `groups` workgroups em x. Faz 1 submit + 1 wait. Não lê de volta (dados ficam residentes).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dispatch1(
        &self,
        pipe: &ComputePipeline,
        set: vk::DescriptorSet,
        bindings: &[(vk::Buffer, vk::DeviceSize, vk::DeviceSize)], // (buffer, offset, range)
        push: &[u8],
        groups: u32,
    ) -> Result<(), MatmulError> {
        self.dispatch_xy(pipe, set, bindings, push, groups, 1)
    }

    /// Igual a `dispatch1`, com a dimensão Y do dispatch exposta. Só a atenção usa Y > 1,
    /// para o prefill em batch: um workgroup por (cabeça, token do bloco).
    pub(crate) fn dispatch_xy(
        &self,
        pipe: &ComputePipeline,
        set: vk::DescriptorSet,
        bindings: &[(vk::Buffer, vk::DeviceSize, vk::DeviceSize)],
        push: &[u8],
        groups: u32,
        groups_y: u32,
    ) -> Result<(), MatmulError> {
        self.dispatch_xyz(pipe, set, bindings, push, groups, groups_y, 1)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dispatch_xyz(
        &self,
        pipe: &ComputePipeline,
        set: vk::DescriptorSet,
        bindings: &[(vk::Buffer, vk::DeviceSize, vk::DeviceSize)], // (buffer, offset, range)
        push: &[u8],
        groups: u32,
        groups_y: u32,
        groups_z: u32,
    ) -> Result<(), MatmulError> {
        let d = &self.dev.device;
        let dev = &self.dev;

        let buf_infos: Vec<vk::DescriptorBufferInfo> = bindings
            .iter()
            .map(|&(buffer, offset, range)| vk::DescriptorBufferInfo {
                buffer,
                offset,
                range,
            })
            .collect();
        let writes: Vec<vk::WriteDescriptorSet> = buf_infos
            .iter()
            .enumerate()
            .map(|(b, bi)| vk::WriteDescriptorSet {
                dst_set: set,
                dst_binding: b as u32,
                descriptor_count: 1,
                descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
                p_buffer_info: bi,
                ..Default::default()
            })
            .collect();
        // d válido; writes apontam para buf_infos vivos; GPU ociosa (wait por op).
        d.update_descriptor_sets(&writes, &[]);

        let cb_info = vk::CommandBufferAllocateInfo {
            command_pool: dev.cmd_pool,
            level: vk::CommandBufferLevel::PRIMARY,
            command_buffer_count: 1,
            ..Default::default()
        };
        // d e cmd_pool válidos.
        let cmd = d.allocate_command_buffers(&cb_info)?[0];
        let begin = vk::CommandBufferBeginInfo {
            flags: vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT,
            ..Default::default()
        };
        // cmd recém-alocado; pipe/set válidos; push tem o tamanho do range do layout.
        d.begin_command_buffer(cmd, &begin)?;
        d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe.pipeline);
        d.cmd_bind_descriptor_sets(
            cmd,
            vk::PipelineBindPoint::COMPUTE,
            pipe.layout,
            0,
            &[set],
            &[],
        );
        if !push.is_empty() {
            d.cmd_push_constants(cmd, pipe.layout, vk::ShaderStageFlags::COMPUTE, 0, push);
        }
        d.cmd_dispatch(cmd, groups, groups_y, groups_z);
        d.end_command_buffer(cmd)?;
        let submit = vk::SubmitInfo {
            command_buffer_count: 1,
            p_command_buffers: &cmd,
            ..Default::default()
        };
        // queue/submit/cmd válidos.
        d.queue_submit(dev.queue, &[submit], vk::Fence::null())?;
        d.queue_wait_idle(dev.queue)?;
        d.free_command_buffers(dev.cmd_pool, &[cmd]);
        Ok(())
    }

    /// Sobe `data` (f32) para o `dst` device-local via um staging host-visible próprio.
    pub(crate) fn upload_f32(&self, dst: &Buf, data: &[f32]) -> Result<(), MatmulError> {
        use crate::tensor::one_shot_copy;
        let d = &self.dev.device;
        let bytes = std::mem::size_of_val(data) as vk::DeviceSize;
        let staging = Buf::host(self.ctx, self.phys(), d, bytes)?;
        // staging host-visible com `bytes`.
        d.map_memory(staging.mem, 0, bytes, vk::MemoryMapFlags::empty())?
            .escrever(data);
        d.unmap_memory(staging.mem);
        one_shot_copy(
            d,
            self.dev.queue,
            self.dev.cmd_pool,
            staging.buffer,
            dst.buffer,
            bytes,
        )?;
        staging.destroy(d);
        Ok(())
    }

    /// Lê `len` f32 do `src` device-local de volta ao host.
    pub(crate) fn readback(&self, src: &Buf, len: usize) -> Result<Vec<f32>, MatmulError> {
        use crate::tensor::one_shot_copy;
        let d = &self.dev.device;
        let bytes = (len * std::mem::size_of::<f32>()) as vk::DeviceSize;
        let host = Buf::host_read(self.ctx, self.phys(), d, bytes)?;
        one_shot_copy(
            d,
            self.dev.queue,
            self.dev.cmd_pool,
            src.buffer,
            host.buffer,
            bytes,
        )?;
        // host host-visible com `bytes`.
        let out = d
            .map_memory(host.mem, 0, bytes, vk::MemoryMapFlags::empty())?
            .ler::<f32>(len);
        d.unmap_memory(host.mem);
        host.destroy(d);
        Ok(out)
    }

    /// A pipeline da atenção fatiada para este `head_dim` (ver [`atencao16_serve`]).
    fn pipe_split(&self, head_dim: usize) -> &ComputePipeline {
        if atencao16_serve(head_dim) {
            &self.attention_split16
        } else {
            &self.attention_split
        }
    }

    /// Constrói só device + pipelines + descriptor pool (sem pesos/buffers). Para micro-testes.
    /// Índice do device com mais VRAM livre; `LLAMA_RS_GPU` força um valor.
    ///
    /// A GPU que roda o display já tem ~1.6 GB ocupados, e num modelo que quase enche a
    /// VRAM o driver realoca o excedente em GTT (memória do host, via PCIe): medimos
    /// 95 GB/s no matvec do 14B na GPU do display contra 714 GB/s na outra.
    pub fn pick_device(ctx: &VulkanContext) -> usize {
        let phys = ctx.amd_compute_devices();
        std::env::var("LLAMA_RS_GPU")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|i| *i < phys.len())
            .or_else(|| {
                phys.iter()
                    .enumerate()
                    .filter_map(|(i, p)| p.free_device_memory(ctx).map(|f| (i, f)))
                    .max_by_key(|&(_, f)| f)
                    .map(|(i, _)| i)
            })
            .unwrap_or(0)
    }

    pub fn new_pipelines_only(ctx: &'ctx VulkanContext) -> Result<Self, MatmulError> {
        Self::new_pipelines_only_on(ctx, Self::pick_device(ctx))
    }

    pub fn new_pipelines_only_on(
        ctx: &'ctx VulkanContext,
        idx: usize,
    ) -> Result<Self, MatmulError> {
        let phys = ctx.amd_compute_devices();
        if phys.is_empty() {
            return Err(MatmulError::Vulkan(vk::Result::ERROR_INITIALIZATION_FAILED));
        }
        let dev = VulkanDevice::create(ctx, &phys[idx])?;
        let d = &dev.device;
        let matvec = ComputePipeline::new(d)?;
        // 3 bindings (x, xq, xd) + push de 12 bytes (n_in + 2 pads de alinhamento).
        let quantize_x = ComputePipeline::with(d, crate::QUANTIZE_X_SPV, 3, 12, &[])?;
        // Matvecs K-quant: os mesmos 4 bindings do Q8_0 (pesos, xq, xd, saída) e o mesmo push.
        let push_mv = std::mem::size_of::<crate::pipeline::PushConstants>() as u32;
        let (mv_wg, mv_rows) = matvec_geom();
        let geom = [(0, mv_wg), (1, mv_rows)];
        let matvec_q5k = ComputePipeline::with(d, crate::Q5_K_MATVEC_SPV, 5, push_mv, &geom)?;
        let matvec_q6k = ComputePipeline::with(d, crate::Q6_K_MATVEC_SPV, 5, push_mv, &[])?;
        // Mesma geometria tunada do Q5_K: a estrutura de acesso é idêntica (só sem o `qh`).
        // Mais a LDS morta de `matvec_lds_pad` (0 = desligada), que só este shader declara.
        let geom_q4k = [(0, mv_wg), (1, mv_rows), (3, matvec_lds_pad())];
        let matvec_q4k = ComputePipeline::with(d, crate::Q4_K_MATVEC_SPV, 5, push_mv, &geom_q4k)?;
        // Variantes de prefill: `COLS` é specialization constant, então cada largura de
        // batch é uma pipeline própria. O Q6_K expõe COLS no id 0 (geometria fixa no shader).
        let cols = batch_size() as u32;
        // O matvec-COLS para em 32 (`MATVEC_COLS_MAX`); acima disso o plano usa o GEMM.
        let cols_mv = cols.min(MATVEC_COLS_MAX as u32);
        let (mvb_wg, mvb_rows) = matvec_geom_batch();
        let geom_b = [(0, mvb_wg), (1, mvb_rows), (2, cols_mv)];
        let matvec_b = ComputePipeline::with(
            d,
            crate::Q8_0_MATVEC_SPV,
            5,
            push_mv,
            &[(0, MATVEC_WG), (1, MATVEC_NUM_ROWS), (2, cols_mv)],
        )?;
        let matvec_q5k_b = ComputePipeline::with(d, crate::Q5_K_MATVEC_SPV, 5, push_mv, &geom_b)?;
        let matvec_q6k_b =
            ComputePipeline::with(d, crate::Q6_K_MATVEC_SPV, 5, push_mv, &[(0, cols_mv)])?;
        let matvec_q4k_b = ComputePipeline::with(d, crate::Q4_K_MATVEC_SPV, 5, push_mv, &geom_b)?;
        // `COLS` do GEMM é a largura do bloco quando ele está ligado; com o knob desligado
        // (ou a largura fora do tile) vale 8, a menor válida, só para a pipeline compilar.
        // O plano só emite `MulMmQ4K` quando `gemm_para` aceita — ver `mv_gen`.
        let gemm_cols = if gemm_prefill() && gemm_largura_ok(cols as usize) {
            cols
        } else {
            8
        };
        let mul_mm_q4k =
            ComputePipeline::with(d, crate::MUL_MM_Q4K_SPV, 5, push_mv, &[(0, gemm_cols)])?;
        let mul_mm_q5k =
            ComputePipeline::with(d, crate::MUL_MM_SPV, 5, push_mv, &[(0, gemm_cols), (1, 1)])?;
        let mul_mm_q6k =
            ComputePipeline::with(d, crate::MUL_MM_SPV, 5, push_mv, &[(0, gemm_cols), (1, 2)])?;
        let mul_mm_q3k =
            ComputePipeline::with(d, crate::MUL_MM_SPV, 5, push_mv, &[(0, gemm_cols), (1, 3)])?;
        let mul_mm_q80 =
            ComputePipeline::with(d, crate::MUL_MM_SPV, 5, push_mv, &[(0, gemm_cols), (1, 4)])?;
        // Verify do MTP: `COLS = 2` fixo, com a geometria do **decode** e não a do prefill.
        // O que decide a ocupância é `ROWS_PER_WAVE * COLS` acumuladores vivos por lane, e
        // com duas colunas isso fica perto do decode (COLS=1) e longe das oito do bloco de
        // prefill — ver `matvec_geom_batch`. Pendente de medição no modelo real.
        let geom_v = [(0, mv_wg), (1, mv_rows), (2, VERIFY_TOK as u32)];
        let matvec_v = ComputePipeline::with(
            d,
            crate::Q8_0_MATVEC_SPV,
            5,
            push_mv,
            &[(0, MATVEC_WG), (1, MATVEC_NUM_ROWS), (2, VERIFY_TOK as u32)],
        )?;
        let matvec_q5k_v = ComputePipeline::with(d, crate::Q5_K_MATVEC_SPV, 5, push_mv, &geom_v)?;
        let matvec_q6k_v = ComputePipeline::with(
            d,
            crate::Q6_K_MATVEC_SPV,
            5,
            push_mv,
            &[(0, VERIFY_TOK as u32)],
        )?;
        // Mesma geometria do decode ⇒ mesma aritmética de LDS morta (ver `matvec_lds_pad`).
        let geom_q4k_v = [
            (0, mv_wg),
            (1, mv_rows),
            (2, VERIFY_TOK as u32),
            (3, matvec_lds_pad()),
        ];
        let matvec_q4k_v =
            ComputePipeline::with(d, crate::Q4_K_MATVEC_SPV, 5, push_mv, &geom_q4k_v)?;
        let rmsnorm = ComputePipeline::with(d, crate::RMSNORM_SPV, 3, 8, &[])?; // dim:u32 + eps:f32
        // dim:u32 + tem_residual:u32
        let norm_fused = ComputePipeline::with(d, crate::NORM_FUSED_SPV, 3, 8, &[])?;
        // dim:u32 + eps:f32 + n_parciais:u32
        let norm_p2 = ComputePipeline::with(d, crate::NORM_P2_SPV, 6, 12, &[])?;
        let rope = ComputePipeline::with(d, crate::ROPE_SPV, 2, 24, &[])?;
        // (k, freq, kcache) + n_head, head_dim, rope_dim, pos, kv_off.
        let kv_pack = ComputePipeline::with(d, crate::KV_PACK_SPV, 4, 8, &[])?;
        let attention = ComputePipeline::with(d, crate::ATTENTION_SPV, 4, 28, &[])?;
        let attention_split = ComputePipeline::with(d, crate::ATTENTION_SPLIT_SPV, 4, 28, &[])?;
        let attention_split16 = ComputePipeline::with(d, crate::ATTENTION_SPLIT16_SPV, 4, 28, &[])?;
        let attn_reduce = ComputePipeline::with(d, crate::ATTN_REDUCE_SPV, 2, 12, &[])?;
        let atencao_bloco = ComputePipeline::with(d, crate::ATENCAO_BLOCO_SPV, 4, 28, &[])?;
        // (gate, up, act inout, xq, xd) + n.
        let swiglu_quant = ComputePipeline::with(d, crate::SWIGLU_QUANT_SPV, 5, 4, &[])?;
        let add = ComputePipeline::with(d, crate::ADD_SPV, 2, 4, &[])?;
        // Atenção linear: (estado, q, k, v, g|beta, saída), (estado, x, w, saída),
        // (x, alpha, beta, a|dt, saída) e (x, w, z, saída).
        // O delta net leva ainda `n_tok` e o passo de `v` entre tokens: o laço do bloco
        // roda dentro do kernel, com o estado em registrador.
        let delta_net = ComputePipeline::with(d, crate::DELTA_NET_SPV, 6, 20, &[])?;
        let dn_conv = ComputePipeline::with(d, crate::DN_CONV_SPV, 4, 12, &[])?;
        let dn_gates = ComputePipeline::with(d, crate::DN_GATES_SPV, 5, 12, &[])?;
        let dn_norm = ComputePipeline::with(d, crate::DN_NORM_SPV, 4, 20, &[])?;
        // (conv, qn, kn) + dim, n_heads, eps, stride.
        let dn_l2_qk = ComputePipeline::with(d, crate::DN_L2_QK_SPV, 3, 16, &[])?;
        // (dst inout, gate, xq, xd) + n, head_dim.
        let gate_quant = ComputePipeline::with(d, crate::GATE_QUANT_SPV, 4, 8, &[])?;
        // Q3_K denso: mesma geometria e mesmo contrato do Q4_K, nas três larguras.
        let matvec_q3k = ComputePipeline::with(d, crate::Q3_K_MATVEC_SPV, 5, push_mv, &geom)?;
        let matvec_q3k_b = ComputePipeline::with(d, crate::Q3_K_MATVEC_SPV, 5, push_mv, &geom_b)?;
        let matvec_q3k_v = ComputePipeline::with(d, crate::Q3_K_MATVEC_SPV, 5, push_mv, &geom_v)?;
        // Experts: (peso, xq, xd, saída, ids) + n_in, n_out, n_usados, x_por_slot.
        let moe_q3k = ComputePipeline::with(d, crate::MOE_MATVEC_SPV, 5, 16, &[(0, 0)])?;
        let moe_iq3 = ComputePipeline::with(d, crate::MOE_MATVEC_SPV, 5, 16, &[(0, 1)])?;
        let moe_q5k = ComputePipeline::with(d, crate::MOE_MATVEC_SPV, 5, 16, &[(0, 2)])?;
        let moe_q6k = ComputePipeline::with(d, crate::MOE_MATVEC_SPV, 5, 16, &[(0, 3)])?;
        // (peso, x, logits) + n_in, n_linhas; (logits, ids, w) + n_expert, n_usados;
        // (f inout, y, w) + n_embd, n_usados.
        let moe_router = ComputePipeline::with(d, crate::MOE_ROUTER_SPV, 3, 12, &[])?;
        let moe_topk = ComputePipeline::with(d, crate::MOE_TOPK_SPV, 3, 8, &[])?;
        let moe_combine = ComputePipeline::with(d, crate::MOE_COMBINE_SPV, 3, 8, &[])?;
        // (ids, mapa) + n_slots, n_expert, bn, max_tiles.
        let moe_contar = ComputePipeline::with(d, crate::MOE_CONTAR_SPV, 2, 16, &[])?;
        let moe_agrupado_q3k =
            ComputePipeline::with(d, crate::MOE_AGRUPADO_SPV, 5, push_mv, &[(0, 0)])?;
        let moe_agrupado_iq3 =
            ComputePipeline::with(d, crate::MOE_AGRUPADO_SPV, 5, push_mv, &[(0, 1)])?;
        let moe_agrupado_q5k =
            ComputePipeline::with(d, crate::MOE_AGRUPADO_SPV, 5, push_mv, &[(0, 2)])?;
        let moe_agrupado_q6k =
            ComputePipeline::with(d, crate::MOE_AGRUPADO_SPV, 5, push_mv, &[(0, 3)])?;
        let moe_q4k = ComputePipeline::with(d, crate::MOE_MATVEC_SPV, 5, 16, &[(0, 4)])?;
        let moe_iq4 = ComputePipeline::with(d, crate::MOE_MATVEC_SPV, 5, 16, &[(0, 5)])?;
        let moe_agrupado_q4k =
            ComputePipeline::with(d, crate::MOE_AGRUPADO_SPV, 5, push_mv, &[(0, 4)])?;
        let moe_agrupado_iq4 =
            ComputePipeline::with(d, crate::MOE_AGRUPADO_SPV, 5, push_mv, &[(0, 5)])?;
        // Qwen4: hyper-connections e camada de n-gramas.
        let hc_norm = ComputePipeline::with(d, crate::HC_NORM_SPV, 4, 16, &[])?;
        let hc_quant = ComputePipeline::with(d, crate::HC_QUANT_SPV, 5, 16, &[])?;
        let hc_lo = ComputePipeline::with(d, crate::HC_LO_SPV, 3, 16, &[])?;
        let hc_mix = ComputePipeline::with(d, crate::HC_MIX_SPV, 7, 16, &[])?;
        let ple_gate = ComputePipeline::with(d, crate::PLE_GATE_SPV, 6, 12, &[])?;
        let ple_conv = ComputePipeline::with(d, crate::PLE_CONV_SPV, 6, 12, &[])?;
        let qsa_pool = ComputePipeline::with(d, crate::QSA_POOL_SPV, 5, 16, &[])?;
        let qsa_score = ComputePipeline::with(d, crate::QSA_SCORE_SPV, 3, 8, &[])?;
        let qsa_score_bloco = ComputePipeline::with(d, crate::QSA_SCORE_BLOCO_SPV, 3, 8, &[])?;
        let qsa_topk = ComputePipeline::with(d, crate::QSA_TOPK_SPV, 2, 8, &[])?;
        let qsa_attn = ComputePipeline::with(d, crate::QSA_ATTN_SPV, 8, 28, &[])?;
        let qsa_attn_cache = ComputePipeline::with(d, crate::QSA_ATTN_SPV, 8, 28, &[(0, 1)])?;
        let mtp_eh = ComputePipeline::with(d, crate::MTP_EH_SPV, 4, 8, &[])?;
        let uniao = |modo| ComputePipeline::with(d, crate::QSA_UNIAO_SPV, 8, 8, &[(0, modo)]);
        let (qsa_marcar, qsa_numerar, qsa_copiar) = (uniao(0)?, uniao(1)?, uniao(2)?);

        let pool_sizes = [vk::DescriptorPoolSize {
            ty: vk::DescriptorType::STORAGE_BUFFER,
            descriptor_count: 65536,
        }];
        let pool_info = vk::DescriptorPoolCreateInfo {
            // Um descriptor set por op do plano. O 14B tem ~1100 ops/token (48 camadas
            // x ~23 ops), e cada matvec usa 4 bindings — o pool anterior (1024 sets)
            // estourava com ERROR_OUT_OF_POOL_MEMORY.
            max_sets: 16384,
            pool_size_count: 1,
            p_pool_sizes: pool_sizes.as_ptr(),
            ..Default::default()
        };
        // d válido; pool_info aponta para dados vivos.
        let desc_pool = d.create_descriptor_pool(&pool_info, None)?;

        Ok(Self {
            ctx,
            phys_idx: idx,
            dev,
            matvec,
            quantize_x,
            matvec_q5k,
            matvec_q6k,
            matvec_q4k,
            matvec_b,
            matvec_q5k_b,
            matvec_q6k_b,
            matvec_q4k_b,
            mul_mm_q4k,
            mul_mm_q5k,
            mul_mm_q6k,
            mul_mm_q3k,
            mul_mm_q80,
            matvec_v,
            matvec_q5k_v,
            matvec_q6k_v,
            matvec_q4k_v,
            rmsnorm,
            norm_fused,
            norm_p2,
            rope,
            kv_pack,
            attention,
            attention_split,
            attention_split16,
            attn_reduce,
            atencao_bloco,
            swiglu_quant,
            add,
            delta_net,
            dn_conv,
            dn_gates,
            dn_norm,
            dn_l2_qk,
            gate_quant,
            matvec_q3k,
            matvec_q3k_b,
            matvec_q3k_v,
            moe_q3k,
            moe_iq3,
            moe_q5k,
            moe_q6k,
            moe_router,
            moe_topk,
            moe_combine,
            moe_contar,
            moe_agrupado_q3k,
            moe_agrupado_iq3,
            moe_agrupado_q5k,
            moe_agrupado_q6k,
            moe_q4k,
            moe_iq4,
            moe_agrupado_q4k,
            moe_agrupado_iq4,
            hc_norm,
            hc_quant,
            hc_lo,
            hc_mix,
            ple_gate,
            ple_conv,
            qsa_pool,
            qsa_score,
            qsa_score_bloco,
            qsa_topk,
            qsa_attn,
            qsa_attn_cache,
            qsa_marcar,
            qsa_numerar,
            qsa_copiar,
            mtp_eh,
            desc_pool,
            state: None,
            pstate: None,
            em_voo: std::cell::Cell::new(false),
            cmd_gravado: std::cell::Cell::new(None),
            t_submit: std::cell::Cell::new(None),
            p2p_entrada: None,
            p2p_saida: None,
            p2p_slot: std::cell::Cell::new(0),
        })
    }

    /// Constrói o backend GPU-resident: sobe todos os pesos (Q8_0 + aux f32) e aloca
    /// as ativações e o KV-cache em VRAM. Após retornar, `raw`/`aux` podem ser descartados.
    /// Backend cobrindo o modelo inteiro numa GPU (escolhida por VRAM livre).
    pub fn new(
        ctx: &'ctx VulkanContext,
        config: &LlamaConfig,
        raw: &GpuRawWeights,
        aux: &'ctx GpuAuxWeights<'ctx>,
    ) -> Result<Self, MatmulError> {
        let dev = Self::pick_device(ctx);
        Self::new_shard(ctx, config, raw, aux, Shard::whole(dev, config.n_layer))
    }

    /// Como [`Self::new`], com o multi-token prediction ligado (ver [`Self::new_shard_com`]).
    pub fn new_com(
        ctx: &'ctx VulkanContext,
        config: &LlamaConfig,
        raw: &GpuRawWeights,
        aux: &'ctx GpuAuxWeights<'ctx>,
        mtp: bool,
    ) -> Result<Self, MatmulError> {
        let dev = Self::pick_device(ctx);
        Self::new_shard_com(
            ctx,
            config,
            raw,
            aux,
            Shard::whole(dev, config.n_layer),
            mtp,
        )
    }

    /// Backend cobrindo apenas `shard.first_layer..shard.end_layer`, no device do shard.
    /// Só o primeiro shard faz embedding; só o último faz a norma final e os logits.
    pub fn new_shard(
        ctx: &'ctx VulkanContext,
        config: &LlamaConfig,
        raw: &GpuRawWeights,
        aux: &'ctx GpuAuxWeights<'ctx>,
        shard: Shard,
    ) -> Result<Self, MatmulError> {
        Self::new_shard_com(ctx, config, raw, aux, shard, false)
    }

    /// Como [`Self::new_shard`], com o **multi-token prediction** opcionalmente ligado.
    ///
    /// Ligar custa VRAM que o caminho padrão não deve pagar: os snapshots do estado
    /// recorrente (3,2 MB por camada linear, ~155 MB no Qwen3.8-27B), o KV-cache próprio da
    /// cabeça (8 KB por posição) e os 289 MB de pesos do bloco. Daí ser um construtor
    /// separado, e não uma flag lida do ambiente: quem liga é a `--mtp` do CLI ou a config
    /// do servidor, e o resto do repositório continua construindo o backend como antes.
    #[cfg_attr(
        feature = "profiling",
        tracing::instrument(skip_all, name = "subir_pesos")
    )]
    pub fn new_shard_com(
        ctx: &'ctx VulkanContext,
        config: &LlamaConfig,
        raw: &GpuRawWeights,
        aux: &'ctx GpuAuxWeights<'ctx>,
        shard: Shard,
        mtp: bool,
    ) -> Result<Self, MatmulError> {
        if config.head_dim > 256 {
            // Shader de attention distribui head_dim entre 64 lanes com no máximo
            // MAX_DPL=4 dimensões por lane.
            return Err(MatmulError::Vulkan(vk::Result::ERROR_FEATURE_NOT_PRESENT));
        }
        // O matvec faz tiling da dimensão K em janelas de MATVEC_MAX_BLOCKS blocos,
        // então n_in é livre. (Antes havia um limite de n_in <= MATVEC_MAX_BLOCKS*32.)
        let mut me = Self::new_pipelines_only_on(ctx, shard.device)?;
        let kv_dim = config.n_head_kv * config.head_dim;

        // Bloco que constrói todo o estado residente emprestando `me` imutavelmente;
        // ao final o `state` é movido para fora (sem borrows de `me`), e só então
        // `me.state = Some(state)` é atribuído.
        let state = {
            let phys = me.phys();
            let dev_ref = &me.dev;
            let d = &dev_ref.device;

            splits_do_ambiente();
            let cfg = Cfg {
                n_embd: config.n_embd,
                n_layer: shard.n_layers(),
                n_head: config.n_head,
                n_head_kv: config.n_head_kv,
                head_dim: config.head_dim,
                n_ff: config.n_ff,
                rope_dim: config.rope_dim,
                rope_neox: config.rope_neox,
                kv_dim,
                vocab: config.vocab,
                ctx: config.ctx,
                rms_eps: config.rms_eps,
                shard,
                delta_net: config.delta_net.clone(),
                moe: config.moe.clone(),
                qwen4: config.qwen4.clone(),
                n_batch: batch_do_modelo(raw),
            };
            let nbatch = cfg.n_batch;
            let largo = cfg.largura();

            // Teto do que os pesos deste shard ocupam na VRAM: o repack Q8_0 é o que mais
            // cresce (34→36 B), então `cru × 36/34` cobre todos os tipos. É só a dica que
            // dimensiona o último chunk do alocador — errar para menos custa um chunk
            // extra do tamanho exato, não uma falha.
            let crus: usize = raw.layers[shard.first_layer..shard.end_layer]
                .iter()
                .map(llama_model::GpuLayerRaw::bytes_totais)
                .sum::<usize>()
                + if shard.is_last() {
                    raw.output.bytes.len()
                } else {
                    0
                };
            let vram_pesos = (crus as vk::DeviceSize).div_ceil(34) * 36;
            let mut upl = crate::tensor::Uploader::new(
                ctx,
                phys,
                dev_ref,
                vram_pesos,
                &format!("GPU{}", shard.device),
            )?;

            // O uploader é passado explicitamente porque `up_q` e `mk` o mutam: duas
            // closures capturando o mesmo `&mut` não coexistem.
            let up_q = |u: &mut crate::tensor::Uploader<'_>,
                        t: &llama_model::QTensor<'_>,
                        n_in: usize,
                        n_out: usize|
             -> Result<QWeight, MatmulError> {
                let gpu = u.tensor(t.ty, t.bytes, n_in, n_out)?;
                Ok(QWeight { ty: t.ty, gpu })
            };
            let up_hc = |u: &mut crate::tensor::Uploader<'_>,
                         h: &llama_model::HcRaw<'_>,
                         extra: usize|
             -> Result<HcQ, MatmulError> {
                let posto = cfg.qwen4.as_ref().map_or(0, |q| q.hc_rank);
                Ok(HcQ {
                    down: up_q(u, &h.down, largo, posto + extra)?,
                    up: up_q(u, &h.up, posto, largo)?,
                })
            };
            let mut qw = Vec::with_capacity(cfg.n_layer);
            let mtp_qwen4 = mtp && shard.is_last() && config.qwen4.is_some();
            let camada_mtp = raw.mtp.as_ref().filter(|_| mtp_qwen4).map(|m| &m.layer);
            for lw in raw.layers[shard.first_layer..shard.end_layer]
                .iter()
                .chain(camada_mtp)
            {
                let mixer = match &lw.mixer {
                    llama_model::MixerRaw::Attn {
                        attn_q,
                        attn_k,
                        attn_v,
                        attn_output,
                    } => {
                        // No qwen35 a projeção de Q sai dobrada (query|gate) e a saída da
                        // atenção entra com head_dim × n_head, que não é n_embd.
                        let (q_out, o_in) = match config.delta_net.as_ref() {
                            Some(_) => (
                                config.head_dim * config.n_head * 2,
                                config.head_dim * config.n_head,
                            ),
                            None => (config.n_embd, config.n_embd),
                        };
                        MixerQ::Attn {
                            attn_q: up_q(&mut upl, attn_q, cfg.n_embd, q_out)?,
                            attn_k: up_q(&mut upl, attn_k, cfg.n_embd, kv_dim)?,
                            attn_v: up_q(&mut upl, attn_v, cfg.n_embd, kv_dim)?,
                            attn_output: up_q(&mut upl, attn_output, o_in, cfg.n_embd)?,
                        }
                    }
                    llama_model::MixerRaw::Delta {
                        attn_qkv,
                        attn_gate,
                        ssm_out,
                    } => {
                        let dn = config
                            .delta_net
                            .as_ref()
                            .ok_or(MatmulError::Vulkan(vk::Result::ERROR_FEATURE_NOT_PRESENT))?;
                        let value_dim = dn.head_v_dim() * dn.n_v_heads;
                        MixerQ::Delta {
                            attn_qkv: up_q(&mut upl, attn_qkv, cfg.n_embd, conv_dim_de(dn))?,
                            attn_gate: up_q(&mut upl, attn_gate, cfg.n_embd, value_dim)?,
                            ssm_out: up_q(&mut upl, ssm_out, value_dim, cfg.n_embd)?,
                        }
                    }
                };
                let moe = match (&lw.moe, &cfg.moe) {
                    (Some(m), Some(mc)) => {
                        let n_rot = mc.n_expert * mc.n_ff_exp;
                        Some(MoeQ {
                            gate_exps: up_q(&mut upl, &m.gate_exps, cfg.n_embd, n_rot)?,
                            up_exps: up_q(&mut upl, &m.up_exps, cfg.n_embd, n_rot)?,
                            down_exps: up_q(
                                &mut upl,
                                &m.down_exps,
                                mc.n_ff_exp,
                                mc.n_expert * cfg.n_embd,
                            )?,
                        })
                    }
                    _ => None,
                };
                qw.push(LayerQ {
                    mixer,
                    ffn_gate: up_q(&mut upl, &lw.ffn_gate, cfg.n_embd, cfg.n_ff)?,
                    ffn_up: up_q(&mut upl, &lw.ffn_up, cfg.n_embd, cfg.n_ff)?,
                    ffn_down: up_q(&mut upl, &lw.ffn_down, cfg.n_ff, cfg.n_embd)?,
                    moe,
                    hc: match (&lw.hc, &cfg.qwen4) {
                        (Some([a, b]), Some(q)) => {
                            Some([up_hc(&mut upl, a, q.n_hc)?, up_hc(&mut upl, b, q.n_hc)?])
                        }
                        _ => None,
                    },
                });
            }
            let output_w = if shard.is_last() {
                Some(up_q(&mut upl, &raw.output, cfg.n_embd, cfg.vocab)?)
            } else {
                None
            };
            let hc_final = match &raw.hc_final {
                Some(h) if shard.is_last() => Some(up_hc(&mut upl, h, 0)?),
                _ => None,
            };

            // Auxiliares f32 (normas, tabela de frequências, estado inicial): buffer
            // device-local próprio, mas a cópia entra na mesma fila de lotes dos pesos —
            // eram ~450 fences de 20 KB cada, um por buffer.
            let mk =
                |u: &mut crate::tensor::Uploader<'_>, data: &[f32]| -> Result<Buf, MatmulError> {
                    let bytes_val = std::mem::size_of_val(data) as vk::DeviceSize;
                    let b = Buf::device(ctx, phys, d, bytes_val)?;
                    let brutos: &[u8] = bytemuck::cast_slice(data);
                    u.bytes_para(b.buffer, brutos)?;
                    Ok(b)
                };
            let mk_opt = |u: &mut crate::tensor::Uploader<'_>,
                          o: &Option<Vec<f32>>|
             -> Result<Option<Buf>, MatmulError> {
                match o {
                    Some(v) => Ok(Some(mk(u, v)?)),
                    None => Ok(None),
                }
            };
            let fase_aux = llama_model::perfil_carga::Fase::nova("aux → VRAM");
            let mut aux_buf = Vec::with_capacity(cfg.n_layer);
            let camada_mtp = aux.mtp.as_ref().filter(|_| mtp_qwen4).map(|m| &m.layer);
            for al in aux.layers[shard.first_layer..shard.end_layer]
                .iter()
                .chain(camada_mtp)
            {
                aux_buf.push(LayerAux {
                    attn_norm: mk(&mut upl, &al.attn_norm)?,
                    ffn_norm: mk(&mut upl, &al.ffn_norm)?,
                    q_bias: mk_opt(&mut upl, &al.q_bias)?,
                    k_bias: mk_opt(&mut upl, &al.k_bias)?,
                    v_bias: mk_opt(&mut upl, &al.v_bias)?,
                    q_norm: mk_opt(&mut upl, &al.q_norm)?,
                    k_norm: mk_opt(&mut upl, &al.k_norm)?,
                    delta: match (&al.delta, config.delta_net.as_ref()) {
                        (Some(da), Some(dn)) => {
                            // (ssm_a, dt_bias) intercalados: o `dn_gates` lê os dois de
                            // uma cabeça num vec2.
                            let adt: Vec<f32> = (0..dn.n_v_heads)
                                .flat_map(|h| [da.a[h], da.dt_bias[h]])
                                .collect();
                            let janela_len = conv_dim_de(dn) * (dn.d_conv - 1);
                            // Os snapshots só existem com MTP: 3,2 MB por camada e ponto
                            // que o caminho padrão nunca leria. Um ponto por token do
                            // verify menos o último.
                            let snap = |n: usize| -> Result<Vec<Buf>, MatmulError> {
                                if mtp {
                                    (0..VERIFY_TOK - 1)
                                        .map(|_| {
                                            Buf::device(ctx, phys, d, (n * 4) as vk::DeviceSize)
                                        })
                                        .collect()
                                } else {
                                    Ok(Vec::new())
                                }
                            };
                            Some(DeltaBufs {
                                conv1d: mk(&mut upl, &da.conv1d)?,
                                adt: mk(&mut upl, &adt)?,
                                alpha: mk(&mut upl, &da.alpha)?,
                                beta: mk(&mut upl, &da.beta)?,
                                norm: mk(&mut upl, &da.norm)?,
                                // Estado recorrente e janela da convolução começam
                                // zerados — é o "contexto vazio" desta arquitetura.
                                estado: mk(&mut upl, &vec![0f32; dn.state_len()])?,
                                janela: mk(&mut upl, &vec![0f32; janela_len])?,
                                estado_snap: snap(dn.state_len())?,
                                janela_snap: snap(janela_len)?,
                            })
                        }
                        _ => None,
                    },
                    roteador: mk_opt(&mut upl, &al.roteador)?,
                    indexer: match (&al.indexer, &config.qwen4) {
                        (Some(i), Some(q)) => {
                            if (q.indexer.pool, q.indexer.dim, q.indexer.n_head)
                                != (QSA_POOL, 128, 4)
                                || q.indexer.top_k != QSA_BLOCOS * QSA_POOL
                                || config.rope_dim != 64
                            {
                                // Fixos nos `qsa_*.comp`.
                                return Err(MatmulError::Vulkan(
                                    vk::Result::ERROR_FEATURE_NOT_PRESENT,
                                ));
                            }
                            let blocos = config.ctx.div_ceil(QSA_POOL);
                            Some(IndexerBufs {
                                q_proj: mk(&mut upl, &i.q_proj)?,
                                k_proj: mk(&mut upl, &i.k_proj)?,
                                q_norm: mk(&mut upl, &i.q_norm)?,
                                k_norm: mk(&mut upl, &i.k_norm)?,
                                anel: Buf::device(ctx, phys, d, (QSA_ANEL * 128 * 4) as u64)?,
                                chaves: Buf::device(ctx, phys, d, (blocos * 128 * 2) as u64)?,
                            })
                        }
                        _ => None,
                    },
                });
            }
            let output_norm_buf = mk(&mut upl, &aux.output_norm)?;
            let freq_buf = mk(&mut upl, &aux.freq_table)?;
            drop(fase_aux);
            // Largura máxima de bloco que as ativações precisam cobrir. Com MTP o plano de
            // verify tem dois tokens, e `LLAMA_RS_BATCH=1` deixaria os buffers apertados
            // para ele.
            let nblk = if mtp { nbatch.max(VERIFY_TOK) } else { nbatch };
            let embd_stage = Buf::host(ctx, phys, d, (largo * nblk * 4) as vk::DeviceSize)?;

            // Só as camadas de atenção têm KV-cache: no qwen35 as outras três de cada
            // quatro são delta-net, com estado recorrente de tamanho fixo. Reservar por
            // camada global custaria 4× — ver `slots_kv`.
            let (_, n_slots_kv) =
                slots_kv(qw.iter().map(|l| !matches!(l.mixer, MixerQ::Delta { .. })));
            // f16 empacotado (2 B por elemento) — ver `kv_pack.comp`.
            let kv_bytes = (cfg.ctx * kv_dim * 2) as vk::DeviceSize;
            let mut kcache = Vec::with_capacity(n_slots_kv);
            let mut vcache = Vec::with_capacity(n_slots_kv);
            // Ativações alocadas depois do KV: ~250 MiB fixos, as notas dos blocos e as vagas.
            let reserva = (250 << 20)
                + (cfg.ctx / 8 * 4 * nblk) as u64
                + (qsa_vagas(cfg.ctx) * QSA_POOL * kv_dim * 4) as u64;
            let mut na_ram = 0;
            for _ in 0..n_slots_kv {
                // A atenção esparsa lê ~2 mil posições por token, qualquer que seja o contexto:
                // o KV das camadas que não couberem na VRAM pode ficar na RAM. Na atenção densa
                // isso custaria o cache inteiro pelo PCIe a cada token, e a carga falha.
                let cabe = cfg.qwen4.is_none()
                    || na_ram == 0
                        && phys.free_device_memory(ctx).is_none_or(|livre| {
                            livre > phys.margem_vram() + reserva + 2 * kv_bytes
                        });
                let novo = || {
                    if cabe {
                        Buf::device(ctx, phys, d, kv_bytes)
                    } else {
                        Buf::storage_host(ctx, phys, d, kv_bytes)
                    }
                };
                na_ram += usize::from(!cabe);
                kcache.push(novo()?);
                vcache.push(novo()?);
            }
            if na_ram > 0 {
                eprintln!(
                    "[gpu] GPU{}: KV de {na_ram} das {n_slots_kv} camadas de atenção na RAM \
                     ({} MiB)",
                    shard.device,
                    (na_ram as u64 * 2 * kv_bytes) >> 20
                );
            }

            let attn_dim = if config.delta_net.is_some() {
                config.head_dim * config.n_head
            } else {
                config.n_embd
            };
            // Query e gate juntos quando há QK-norm/gate (qwen35).
            let q_dim = if config.delta_net.is_some() {
                attn_dim * 2
            } else {
                config.n_embd
            };
            // Ativações: `nf` para o que é por token (dimensionado para o bloco inteiro do
            // prefill) e `nf1` para o que é por sequência.
            let nf = |n: usize| -> Result<Buf, MatmulError> {
                Buf::device(ctx, phys, d, (n * nblk * 4) as vk::DeviceSize)
            };
            let nf1 = |n: usize| -> Result<Buf, MatmulError> {
                Buf::device(ctx, phys, d, (n * 4) as vk::DeviceSize)
            };
            let ple = match (&config.qwen4, &aux.ple) {
                (Some(q), Some(p)) if shard.is_first() => {
                    if q.ple.camada >= shard.end_layer || (q.ple.kernel, q.ple.ngrama) != (4, 3) {
                        // O passo do host (hash e leitura do disco) só existe no primeiro
                        // shard, e o `ple_conv.comp` tem K e DIL fixos.
                        return Err(MatmulError::Vulkan(vk::Result::ERROR_FEATURE_NOT_PRESENT));
                    }
                    let bytes = (config.n_embd * nblk * 4) as vk::DeviceSize;
                    Some(PleBufs {
                        key: mk(&mut upl, &p.key)?,
                        value: mk(&mut upl, &p.value)?,
                        norm_key: mk(&mut upl, &p.norm_key)?,
                        norm_query: mk(&mut upl, &p.norm_query)?,
                        norm_conv: mk(&mut upl, &p.norm_conv)?,
                        conv: mk(&mut upl, &p.conv)?,
                        hist: mk(&mut upl, &vec![0f32; largo * q.ple.historico()])?,
                        hist_snap: (0..if mtp { VERIFY_TOK - 1 } else { 0 })
                            .map(|_| nf1(largo * q.ple.historico()))
                            .collect::<Result<_, _>>()?,
                        stage: Buf::host(ctx, phys, d, bytes)?,
                        emb: nf(config.n_embd)?,
                        b_key: nf(largo)?,
                        b_value: nf(config.n_embd)?,
                        gate: nf(q.n_hc * 2)?,
                    })
                }
                _ => None,
            };
            // Colunas de logits: 1 no decode e no prefill, 2 no verify (os dois tokens).
            let cols_logits = if mtp { VERIFY_TOK } else { 1 };

            // Cabeça MTP: só no shard que tem a norma final, porque é dele o hidden que ela
            // combina com o embedding. Assim ela roda inteira numa GPU, sem tráfego extra.
            let bloco_mtp = match (mtp_qwen4, raw.mtp.as_ref(), aux.mtp.as_ref()) {
                (true, Some(r), Some(a)) => Some(MtpQwen4 {
                    eh_proj: up_q(&mut upl, &r.eh_proj, config.n_embd * 2, config.n_embd)?,
                    hc_final: up_hc(
                        &mut upl,
                        r.hc_final
                            .as_ref()
                            .ok_or(MatmulError::Vulkan(vk::Result::ERROR_FEATURE_NOT_PRESENT))?,
                        0,
                    )?,
                    enorm: mk(&mut upl, &a.enorm)?,
                    hnorm: mk(&mut upl, &a.hnorm)?,
                    norma_final: mk(&mut upl, &a.shared_head_norm)?,
                    emb_stage: Buf::host(
                        ctx,
                        phys,
                        d,
                        (config.n_embd * nblk * 4) as vk::DeviceSize,
                    )?,
                    b_emb: nf(config.n_embd)?,
                    b_h: nf1(largo * (nblk + 1))?,
                    h_prev: nf1(largo)?,
                    b_en: nf(config.n_embd)?,
                    b_hn: nf(largo)?,
                    // Duas metades por stream; o `eh_proj` roda em tiles de 32 colunas.
                    b_xq: nf(largo * 2 / 32 * 8)?,
                    b_xd: nf(largo * 2 / 32)?,
                    len: RefCell::new(0),
                }),
                _ => None,
            };
            let mtp_denso = mtp && shard.is_last() && !mtp_qwen4;
            let mtp_bufs = match (mtp_denso, raw.mtp.as_ref(), aux.mtp.as_ref()) {
                (true, Some(mraw), Some(maux)) => {
                    let llama_model::MixerRaw::Attn {
                        attn_q,
                        attn_k,
                        attn_v,
                        attn_output,
                    } = &mraw.layer.mixer
                    else {
                        // `MtpRaw` só é montado com mixer de atenção — ver `gpu.rs`.
                        return Err(MatmulError::Vulkan(vk::Result::ERROR_FEATURE_NOT_PRESENT));
                    };
                    let q_out = if config.delta_net.is_some() {
                        attn_dim * 2
                    } else {
                        config.n_embd
                    };
                    // f16 empacotado, como o cache do modelo — a atenção é o mesmo shader.
                    let kv_pos = (config.ctx * kv_dim * 2) as vk::DeviceSize;
                    Some(MtpBufs {
                        eh_proj: up_q(&mut upl, &mraw.eh_proj, config.n_embd * 2, config.n_embd)?,
                        attn_q: up_q(&mut upl, attn_q, config.n_embd, q_out)?,
                        attn_k: up_q(&mut upl, attn_k, config.n_embd, kv_dim)?,
                        attn_v: up_q(&mut upl, attn_v, config.n_embd, kv_dim)?,
                        attn_output: up_q(&mut upl, attn_output, attn_dim, config.n_embd)?,
                        ffn_gate: up_q(&mut upl, &mraw.layer.ffn_gate, config.n_embd, config.n_ff)?,
                        ffn_up: up_q(&mut upl, &mraw.layer.ffn_up, config.n_embd, config.n_ff)?,
                        ffn_down: up_q(&mut upl, &mraw.layer.ffn_down, config.n_ff, config.n_embd)?,
                        enorm: mk(&mut upl, &maux.enorm)?,
                        hnorm: mk(&mut upl, &maux.hnorm)?,
                        shared_head_norm: mk(&mut upl, &maux.shared_head_norm)?,
                        attn_norm: mk(&mut upl, &maux.layer.attn_norm)?,
                        ffn_norm: mk(&mut upl, &maux.layer.ffn_norm)?,
                        q_norm: mk_opt(&mut upl, &maux.layer.q_norm)?,
                        k_norm: mk_opt(&mut upl, &maux.layer.k_norm)?,
                        emb_stage: Buf::host(ctx, phys, d, (config.n_embd * 4) as vk::DeviceSize)?,
                        b_emb: nf1(config.n_embd)?,
                        b_h: nf1(config.n_embd)?,
                        b_eh: nf1(config.n_embd * 2)?,
                        b_x: nf1(config.n_embd)?,
                        b_ffn: nf1(config.n_embd)?,
                        kcache: Buf::device(ctx, phys, d, kv_pos)?,
                        vcache: Buf::device(ctx, phys, d, kv_pos)?,
                        len: RefCell::new(0),
                    })
                }
                _ => None,
            };
            // Fecha o último lote e espera a GPU: daqui em diante todo peso está na VRAM
            // (inclusive os da cabeça MTP, que entram no mesmo lote). A memória dos chunks
            // passa a ser do estado, e os dois staging morrem aqui.
            let pesos_mem = upl.finalizar()?;

            let cb_info = vk::CommandBufferAllocateInfo {
                command_pool: dev_ref.cmd_pool,
                level: vk::CommandBufferLevel::PRIMARY,
                command_buffer_count: 1,
                ..Default::default()
            };
            // device/pool válidos; pool tem RESET_COMMAND_BUFFER.
            let token_cmd = dev_ref.device.allocate_command_buffers(&cb_info)?[0];
            let token_fence = dev_ref
                .device
                .create_fence(&vk::FenceCreateInfo::default(), None)?;

            // Saída deste shard: logits no último, stream residual nos demais. Mapeada uma
            // única vez — ver `logits_mapa`.
            // Nos shards intermediários a stream residual sai com um vetor por token do
            // bloco; no último só os logits do último token do bloco interessam.
            let saida_floats = if shard.is_last() {
                config.vocab * cols_logits
            } else {
                largo * nblk
            };
            let logits_host = Buf::host_read(ctx, phys, d, (saida_floats * 4) as vk::DeviceSize)?;
            // Memória host-visible recém-criada com esse tamanho, ainda não mapeada.
            let logits_mapa = d.map_memory(
                logits_host.mem,
                0,
                logits_host.size,
                vk::MemoryMapFlags::empty(),
            )?;

            ResidentState {
                cfg,
                pesos_mem,
                qw,
                output_w,
                hc_final,
                aux: aux_buf,
                output_norm_buf,
                freq_buf,
                // Só o primeiro shard faz o embedding lookup.
                // e a cabeça MTP do Qwen4, que mora no último.
                token_embd: (shard.is_first() || mtp_qwen4).then_some(aux.token_embd),
                embd_stage,
                kcache,
                vcache,
                kv_na_vram: n_slots_kv - na_ram,
                qsa: match &config.qwen4 {
                    Some(q) => Some(QsaBufs {
                        q: nf(q.indexer.n_head * q.indexer.dim)?,
                        k: nf(q.indexer.dim)?,
                        // f16, dois blocos por palavra.
                        nota: nf(config.ctx.div_ceil(QSA_POOL * 2) + 1)?,
                        sel: nf(QSA_BLOCOS + 1)?,
                        uniao: if na_ram > 0 {
                            let blocos = config.ctx.div_ceil(QSA_POOL);
                            let vagas = qsa_vagas(config.ctx);
                            let kv = vagas * QSA_POOL * kv_dim / 2;
                            Some(UniaoBufs {
                                bits: nf1(blocos.div_ceil(32))?,
                                vaga: nf1(blocos)?,
                                lista: nf1(vagas + 1)?,
                                k: nf1(kv)?,
                                v: nf1(kv)?,
                            })
                        } else {
                            None
                        },
                    }),
                    None => None,
                },
                b_x: nf(largo)?,
                b_normed: nf(config.n_embd)?,
                // NORM_P1_WG é o teto de workgroups do passo 1, então basta esse tanto de floats.
                b_parciais: nf(NORM_P1_WG as usize)?,
                // No qwen35 a projeção de Q sai com query **e** gate por cabeça, e o
                // conjunto de cabeças não tem exatamente n_embd (24 × 256 = 6144 contra
                // 5120), então os buffers da atenção seguem head_dim × n_head.
                b_q: nf(q_dim)?,
                b_k: nf(kv_dim)?,
                b_v: nf(kv_dim)?,
                b_attn: nf(attn_dim)?,
                // Parciais da atenção fatiada: por (token, cabeça, fatia) um registro
                // [m, l, acc[head_dim]]. Dimensionado pelo teto de `splits_do_kv`.
                b_attn_split: nf(config.n_head * MAX_SPLITS * (config.head_dim + 2))?,
                b_proj: nf(config.n_embd)?,
                b_gate: nf(config.n_ff)?,
                b_up: nf(config.n_ff)?,
                b_act: nf(config.n_ff)?,
                // Só o último token do bloco chega à projeção de logits — ver `build_plan`.
                // Com MTP são duas colunas: o verify precisa dos logits dos dois tokens.
                b_logits: nf1(config.vocab * cols_logits)?,
                b_ffn: nf(config.n_embd)?,
                b_xq: nf(largo.max(config.n_ff) / 32 * 8)?,
                b_xd: nf(largo.max(config.n_ff) / 32)?,
                dn: match config.delta_net.as_ref() {
                    Some(dn) => {
                        let key_dim = dn.d_state * dn.n_k_heads;
                        let value_dim = dn.head_v_dim() * dn.n_v_heads;
                        let cd = conv_dim_de(dn);
                        Some(DnBufs {
                            qkv: nf(cd)?,
                            conv: nf(cd)?,
                            z: nf(value_dim)?,
                            gb: nf(dn.n_v_heads * 2)?,
                            qn: nf(key_dim)?,
                            kn: nf(key_dim)?,
                            out: nf(value_dim)?,
                            normed: nf(value_dim)?,
                            xq: nf(value_dim / 32 * 8)?,
                            xd: nf(value_dim / 32)?,
                        })
                    }
                    None => None,
                },
                moe: match config.moe.as_ref() {
                    Some(m) => {
                        let slots = m.n_usados * m.n_ff_exp;
                        Some(MoeBufs {
                            logits: nf(m.n_expert + 1)?,
                            ids: nf(m.n_usados)?,
                            w: nf(m.n_usados + 1)?,
                            g: nf(slots)?,
                            u: nf(slots)?,
                            act: nf(slots)?,
                            xq: nf(slots / 32 * 8)?,
                            xd: nf(slots / 32)?,
                            y: nf(m.n_usados * config.n_embd)?,
                            mapa: {
                                let slots = m.n_usados * nblk;
                                nf1(2 + 3 * max_tiles_moe(m.n_expert, slots) + slots)?
                            },
                        })
                    }
                    None => None,
                },
                hc: match &config.qwen4 {
                    Some(q) => Some(HcBufs {
                        lo: nf(q.hc_rank + q.n_hc)?,
                        gate: nf(largo)?,
                    }),
                    None => None,
                },
                ple_tabela: ple.as_ref().and(aux.ple_tabela.as_ref()),
                ple,
                historico: RefCell::new(Vec::new()),
                // Saída deste shard: logits no último, stream residual nos demais.
                logits_host,
                logits_mapa,
                len: RefCell::new(0),
                snap: RefCell::new(Vec::new()),
                snap_len: std::cell::Cell::new(None),
                plan: Vec::new(),
                barreiras: Vec::new(),
                plan_batch: Vec::new(),
                barreiras_batch: Vec::new(),
                planos_resto: Vec::new(),
                plan_verify: Vec::new(),
                barreiras_verify: Vec::new(),
                mtp: mtp_bufs,
                mtp_qwen4: bloco_mtp,
                mtp_plan: Vec::new(),
                mtp_barreiras: Vec::new(),
                rollback_cmds: Vec::new(),
                adiantamento: None,
                token_cmd,
                lote_cmds: Vec::new(),
                token_fence,
                prof: None,
            }
        };

        me.state = Some(state);
        let plan = me.build_plan(Modo::Decode)?;
        // Plano do bloco de prefill. Mesmo código, `n_tok` colunas: os matvec passam a ler
        // cada peso uma vez para os N tokens, que é o ganho do batch.
        let nbatch = me.state.as_ref().map_or(1, |st| st.cfg.n_batch);
        let plan_batch = if nbatch > 1 {
            me.build_plan(Modo::Batch)?
        } else {
            Vec::new()
        };
        // Os pipelines do GEMM servem a qualquer múltiplo de 32 colunas (o tile é de 32; só o
        // grid muda), e o matvec-COLS foi criado com 32: os planos do resto não pedem nada
        // novo. Por isso só múltiplos de 32.
        let mut planos_resto = Vec::new();
        for &n in TAMANHOS_RESTO.iter().filter(|&&n| n < nbatch) {
            planos_resto.push((n, me.build_plan_n(Modo::Batch, n)?));
        }
        // Plano da verificação do MTP: dois tokens, logits dos dois, snapshot do estado
        // recorrente entre eles.
        let plan_verify = if mtp {
            me.build_plan(Modo::Verify)?
        } else {
            Vec::new()
        };
        let plan_mtp = if me.state.as_ref().is_some_and(|st| st.mtp_qwen4.is_some()) {
            me.build_plan_parte(Modo::Decode, 1, true)?
        } else {
            me.build_plan_mtp()?
        };
        // Perfilamento opcional: 1 timestamp antes do plano + 1 depois de cada op, então
        // o pool é dimensionado pelo **maior** dos planos — o do bloco de prefill tem
        // mais ops que o do decode, porque a recorrência do delta-net vira um dispatch por
        // token do bloco.
        let prof = if std::env::var("LLAMA_RS_PROFILE").is_ok_and(|v| v != "0") {
            let maior = plan
                .len()
                .max(plan_batch.len())
                .max(planos_resto.iter().map(|(_, p)| p.len()).max().unwrap_or(0))
                .max(plan_verify.len());
            let info = vk::QueryPoolCreateInfo {
                query_type: vk::QueryType::TIMESTAMP,
                query_count: u32::try_from(maior + 1)
                    .map_err(|_| MatmulError::Vulkan(vk::Result::ERROR_INITIALIZATION_FAILED))?,
                ..Default::default()
            };
            // device válido; info preenchido nesta stack frame.
            let pool = me.dev.device.create_query_pool(&info, None)?;
            // instance e handle válidos (enumerados por VulkanContext).
            let props = ctx
                .instance
                .get_physical_device_properties(ctx.amd_compute_devices()[me.phys_idx].handle);
            Some(Prof {
                pool,
                host: RefCell::new([0; 3]),
                period_ns: props.limits.timestamp_period,
                accum: RefCell::new(Vec::new()),
                tokens: std::cell::Cell::new(0),
                accum_batch: RefCell::new(Vec::new()),
                blocos: std::cell::Cell::new(0),
                accum_verify: RefCell::new(Vec::new()),
                verifies: std::cell::Cell::new(0),
                spans: RefCell::new(Vec::new()),
                max_trace_tokens: std::env::var("LLAMA_RS_TRACE_TOKENS")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(8),
            })
        } else {
            None
        };
        if let Some(st) = me.state.as_mut() {
            st.barreiras = Self::marcar_barreiras(&plan, st);
            st.barreiras_batch = Self::marcar_barreiras(&plan_batch, st);
            st.plan_batch = plan_batch;
            st.planos_resto = planos_resto
                .into_iter()
                .map(|(n, p)| {
                    let b = Self::marcar_barreiras(&p, st);
                    (n, p, b)
                })
                .collect();
            st.barreiras_verify = Self::marcar_barreiras(&plan_verify, st);
            st.plan_verify = plan_verify;
            st.mtp_barreiras = Self::marcar_barreiras(&plan_mtp, st);
            st.mtp_plan = plan_mtp;
            if std::env::var("LLAMA_RS_PROFILE").is_ok_and(|v| v != "0") {
                let n = st.barreiras.iter().filter(|b| **b).count();
                eprintln!(
                    "[prof] {} ops/token, {n} barreiras ({:.0}% das ops rodam agrupadas)",
                    plan.len(),
                    100.0 * (1.0 - n as f64 / plan.len() as f64)
                );
            }
            st.plan = plan;
            st.prof = prof;
            let cortes = std::iter::once(&st.plan_batch)
                .chain(st.planos_resto.iter().map(|(_, p, _)| p))
                .map(|p| {
                    p.iter()
                        .filter(|op| matches!(op, PlannedOp::Atencao { .. }))
                        .count()
                })
                .max()
                .unwrap_or(0);
            if cortes > 0 {
                let info = vk::CommandBufferAllocateInfo {
                    command_pool: me.dev.cmd_pool,
                    level: vk::CommandBufferLevel::PRIMARY,
                    command_buffer_count: cortes as u32,
                    ..Default::default()
                };
                // device e pool válidos; o pool tem RESET_COMMAND_BUFFER.
                st.lote_cmds = me.dev.device.allocate_command_buffers(&info)?;
            }
        }
        me.gravar_rollback()?;
        me.preparar_adiantamento()?;
        // Com tudo alocado, a margem vira garantia: a GPU do monitor fica com 2 GiB livres e
        // a outra com 500 MiB, ou a carga falha e o `Drop` devolve a VRAM. Sem
        // `VK_EXT_memory_budget` não há o que medir.
        let phys = &ctx.amd_compute_devices()[me.phys_idx];
        if let Some(livre) = phys.free_device_memory(ctx)
            && livre < phys.margem_vram()
        {
            return Err(MatmulError::MargemVram {
                gpu: format!("GPU{} ({})", me.phys_idx, phys.name()),
                livre_mib: livre >> 20,
                margem_mib: phys.margem_vram() >> 20,
            });
        }
        me.pstate = phys
            .pci
            .as_deref()
            .and_then(|pci| crate::pstate::Pstate::novo(pci, &format!("GPU{}", me.phys_idx)));
        Ok(me)
    }

    /// Aloca e grava o [`Adiantamento`]. `LLAMA_RS_ADIANTAR=0` desliga, para comparar.
    fn preparar_adiantamento(&mut self) -> Result<(), MatmulError> {
        let ligado = std::env::var("LLAMA_RS_ADIANTAR").map_or(true, |v| v != "0");
        let Some(st) = self.state.as_ref() else {
            return Ok(());
        };
        if !ligado || st.cfg.shard.is_last() || st.rollback_cmds.is_empty() {
            return Ok(());
        }
        // Por buffer de estado: o vivo e os snapshots dele dentro da janela.
        let mut estados: Vec<(&Buf, &[Buf])> = Vec::new();
        for dn in st.aux.iter().filter_map(|la| la.delta.as_ref()) {
            estados.push((&dn.estado, &dn.estado_snap));
            estados.push((&dn.janela, &dn.janela_snap));
        }
        estados.extend(st.ple.iter().map(|p| (&p.hist, p.hist_snap.as_slice())));

        let d = &self.dev.device;
        let mut bufs = Vec::new();
        let mut guardar = Vec::new();
        let mut voltar: Vec<Vec<_>> = vec![Vec::new(); VERIFY_TOK];
        for (vivo, snaps) in estados {
            let primeiro = bufs.len();
            for origem in snaps.iter().chain([vivo]) {
                let copia = Buf::device(self.ctx, self.phys(), d, vivo.size)?;
                guardar.push((origem.buffer, copia.buffer, vivo.size));
                bufs.push(copia);
            }
            for (manter, lista) in voltar.iter_mut().enumerate() {
                lista.push((bufs[primeiro + manter].buffer, vivo.buffer, vivo.size));
            }
        }
        let guardar = self.gravar_copias(&guardar)?;
        let voltar = voltar
            .iter()
            .map(|c| self.gravar_copias(c))
            .collect::<Result<_, _>>()?;
        if let Some(st) = self.state.as_mut() {
            st.adiantamento = Some(Adiantamento {
                bufs,
                guardar,
                voltar,
            });
        }
        Ok(())
    }

    /// Command buffer reutilizável com as cópias `(origem, destino, bytes)`, entre barreiras.
    fn gravar_copias(
        &self,
        copias: &[(vk::Buffer, vk::Buffer, vk::DeviceSize)],
    ) -> Result<vk::CommandBuffer, MatmulError> {
        let d = &self.dev.device;
        let info = vk::CommandBufferAllocateInfo {
            command_pool: self.dev.cmd_pool,
            level: vk::CommandBufferLevel::PRIMARY,
            command_buffer_count: 1,
            ..Default::default()
        };
        let cmd = d.allocate_command_buffers(&info)?[0];
        d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())?;
        self.full_barrier(cmd);
        for &(src, dst, size) in copias {
            let region = vk::BufferCopy {
                src_offset: 0,
                dst_offset: 0,
                size,
            };
            d.cmd_copy_buffer(cmd, src, dst, &[region]);
        }
        self.full_barrier(cmd);
        d.end_command_buffer(cmd)?;
        Ok(cmd)
    }

    pub(crate) fn cabem(&self, posicoes: usize) -> bool {
        self.state.as_ref().is_some_and(|st| posicoes <= st.cfg.ctx)
    }

    pub(crate) fn pode_adiantar(&self) -> bool {
        self.state
            .as_ref()
            .is_some_and(|st| st.adiantamento.is_some())
    }

    /// Guarda o estado de depois do verify concluído; o próximo submit já é o da janela
    /// adiantada.
    pub(crate) fn guardar_para_adiantar(&self) -> Result<(), MatmulError> {
        let Some(ad) = self.state.as_ref().and_then(|st| st.adiantamento.as_ref()) else {
            return Err(MatmulError::Vulkan(vk::Result::ERROR_FEATURE_NOT_PRESENT));
        };
        let submit = vk::SubmitInfo {
            command_buffer_count: 1,
            p_command_buffers: &ad.guardar,
            ..Default::default()
        };
        let d = &self.dev.device;
        d.queue_submit(self.dev.queue, &[submit], vk::Fence::null())?;
        Ok(())
    }

    /// Desfaz a janela adiantada e deixa `manter` tokens da anterior, que começa em `pos0`.
    pub(crate) fn voltar_adiantada(&self, manter: usize, pos0: usize) -> Result<(), MatmulError> {
        let faltando = || MatmulError::Vulkan(vk::Result::ERROR_FEATURE_NOT_PRESENT);
        self.aguardar_pendente();
        let st = self.state.as_ref().ok_or_else(faltando)?;
        let cmd = manter
            .checked_sub(1)
            .and_then(|i| st.adiantamento.as_ref()?.voltar.get(i))
            .ok_or_else(faltando)?;
        let submit = vk::SubmitInfo {
            command_buffer_count: 1,
            p_command_buffers: cmd,
            ..Default::default()
        };
        let d = &self.dev.device;
        d.reset_fences(&[st.token_fence])?;
        d.queue_submit(self.dev.queue, &[submit], st.token_fence)?;
        self.espera_fence(st)?;
        *st.len.borrow_mut() = pos0 + manter;
        Ok(())
    }

    /// Grava, uma vez, os command buffers que restauram os snapshots do estado
    /// recorrente — um por ponto de rollback (`cmds[i]` restaura o estado depois do
    /// token `i` do bloco, ou seja, mantém `i + 1` tokens).
    ///
    /// O conteúdo é estático — origem, destino e tamanho de cada cópia são conhecidos na
    /// construção —, então a rejeição de uma proposta custa só um submit, sem gravação.
    fn gravar_rollback(&mut self) -> Result<(), MatmulError> {
        let d = &self.dev.device;
        let cmd_pool = self.dev.cmd_pool;
        let Some(st) = self.state.as_ref() else {
            return Ok(());
        };
        let mut cmds = Vec::with_capacity(VERIFY_TOK - 1);
        for ponto in 0..VERIFY_TOK - 1 {
            // As cópias existem só onde há snapshot, ou seja, com MTP e camada linear.
            let copias: Vec<(vk::Buffer, vk::Buffer, vk::DeviceSize)> = st
                .aux
                .iter()
                .filter_map(|la| la.delta.as_ref())
                .flat_map(|dn| {
                    dn.estado_snap
                        .get(ponto)
                        .map(|s| (s.buffer, dn.estado.buffer, dn.estado.size))
                        .into_iter()
                        .chain(
                            dn.janela_snap
                                .get(ponto)
                                .map(|s| (s.buffer, dn.janela.buffer, dn.janela.size)),
                        )
                })
                .chain(st.ple.iter().filter_map(|p| {
                    let s = p.hist_snap.get(ponto)?;
                    Some((s.buffer, p.hist.buffer, p.hist.size))
                }))
                .collect();
            if copias.is_empty() {
                return Ok(());
            }
            let info = vk::CommandBufferAllocateInfo {
                command_pool: cmd_pool,
                level: vk::CommandBufferLevel::PRIMARY,
                command_buffer_count: 1,
                ..Default::default()
            };
            // device e pool válidos; o buffer é gravado agora e resubmetido depois.
            let cmd = d.allocate_command_buffers(&info)?[0];
            let begin = vk::CommandBufferBeginInfo::default();
            // cmd recém-alocado; as cópias apontam para buffers vivos no state.
            d.begin_command_buffer(cmd, &begin)?;
            for (src, dst, size) in &copias {
                let region = vk::BufferCopy {
                    src_offset: 0,
                    dst_offset: 0,
                    size: *size,
                };
                d.cmd_copy_buffer(cmd, *src, *dst, &[region]);
            }
            d.end_command_buffer(cmd)?;
            cmds.push(cmd);
        }
        if let Some(st) = self.state.as_mut() {
            st.rollback_cmds = cmds;
        }
        Ok(())
    }

    /// f32 → f16 (bits), arredondando para o mais próximo — para os helpers de teste
    /// montarem caches no formato empacotado que os shaders de atenção leem.
    fn f32_para_f16(x: f32) -> u16 {
        let b = x.to_bits();
        let s = (b >> 16) & 0x8000;
        let exp = (b >> 23) & 0xFF;
        let m = b & 0x7F_FFFF;
        let e = exp as i32 - 127 + 15;
        let v = if exp == 255 {
            0x7C00 | (u32::from(m != 0) << 9)
        } else if e >= 31 {
            0x7C00
        } else if e <= 0 {
            if e < -10 {
                0
            } else {
                let m2 = m | 0x80_0000;
                let sh = (14 - e) as u32;
                (m2 >> sh) + ((m2 >> (sh - 1)) & 1)
            }
        } else {
            ((e as u32) << 10) + ((m + 0xFFF + ((m >> 13) & 1)) >> 13)
        };
        (s | v) as u16
    }

    /// Empacota um cache f32 em pares f16 (formato de `kv_pack.comp`), reinterpretado
    /// como f32 para subir pelo `upload_f32` — os bytes no buffer saem idênticos.
    fn empacota_kv(x: &[f32]) -> Vec<f32> {
        x.chunks(2)
            .map(|p| {
                let a = u32::from(Self::f32_para_f16(p[0]));
                let b = u32::from(Self::f32_para_f16(p.get(1).copied().unwrap_or(0.0)));
                f32::from_bits(a | (b << 16))
            })
            .collect()
    }

    /// Diagnóstico: roda o shader attention GQA sobre q/k_cache/v_cache e devolve o resultado.
    #[allow(clippy::too_many_arguments)]
    pub fn dbg_attention(
        &self,
        q: &[f32],
        k_cache: &[f32],
        v_cache: &[f32],
        n_head: usize,
        n_head_kv: usize,
        head_dim: usize,
        total_len: usize,
        // Tokens do bloco de prefill. 1 reproduz o decode; N processa N tokens, cada um
        // vendo `total_len - (N-1) + t` posições -- a máscara causal. `q` traz os N blocos
        // de query concatenados e a saída sai igual.
        n_tokens: usize,
    ) -> Result<Vec<f32>, MatmulError> {
        // O shader distribui até MAX_DPL=4 dimensões por lane sobre 64 lanes.
        if head_dim > 256 {
            return Err(MatmulError::Vulkan(vk::Result::ERROR_FEATURE_NOT_PRESENT));
        }
        #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
        #[repr(C)]
        struct P {
            n_head: u32,
            n_head_kv: u32,
            head_dim: u32,
            total_len: u32,
            kv_dim: u32,
            kv_layer_off: u32,
            q_stride: u32,
        }
        let d = &self.dev.device;
        let kv_dim = n_head_kv * head_dim;
        // O shader lê o cache no formato empacotado — converte como o `kv_pack` faria.
        let kc = Self::empacota_kv(k_cache);
        let vc = Self::empacota_kv(v_cache);
        let qb = Buf::device(
            self.ctx,
            self.phys(),
            d,
            std::mem::size_of_val(q) as vk::DeviceSize,
        )?;
        let kb = Buf::device(
            self.ctx,
            self.phys(),
            d,
            std::mem::size_of_val(kc.as_slice()) as vk::DeviceSize,
        )?;
        let vb = Buf::device(
            self.ctx,
            self.phys(),
            d,
            std::mem::size_of_val(vc.as_slice()) as vk::DeviceSize,
        )?;
        let ob = Buf::device(
            self.ctx,
            self.phys(),
            d,
            (n_tokens * n_head * head_dim * 4) as vk::DeviceSize,
        )?;
        self.upload_f32(&qb, q)?;
        self.upload_f32(&kb, &kc)?;
        self.upload_f32(&vb, &vc)?;
        let set = self.alloc_set(&self.attention)?;
        let push = P {
            n_head: n_head as u32,
            n_head_kv: n_head_kv as u32,
            head_dim: head_dim as u32,
            total_len: total_len as u32,
            kv_dim: kv_dim as u32,
            kv_layer_off: 0,
            // Cabeças contíguas neste helper de teste.
            q_stride: head_dim as u32,
        };
        let pb = &bytemuck::bytes_of(&push)[..28];
        self.dispatch_xy(
            &self.attention,
            set,
            &[
                (qb.buffer, 0, qb.size),
                (kb.buffer, 0, kb.size),
                (vb.buffer, 0, vb.size),
                (ob.buffer, 0, ob.size),
            ],
            pb,
            n_head as u32,   // 1 workgroup por head...
            n_tokens as u32, // ...vezes um por token do bloco
        )?;
        let out = self.readback(&ob, n_tokens * n_head * head_dim)?;
        qb.destroy(d);
        kb.destroy(d);
        vb.destroy(d);
        ob.destroy(d);
        Ok(out)
    }

    /// Diagnóstico: a atenção com o KV fatiado em `n_split` workgroups, seguida da
    /// redução dos parciais. Mesma entrada e mesma saída do `dbg_attention`.
    #[allow(clippy::too_many_arguments)]
    pub fn dbg_attention_split(
        &self,
        q: &[f32],
        k_cache: &[f32],
        v_cache: &[f32],
        n_head: usize,
        n_head_kv: usize,
        head_dim: usize,
        total_len: usize,
        n_tokens: usize,
        n_split: usize,
    ) -> Result<Vec<f32>, MatmulError> {
        if head_dim > 256 || n_split == 0 {
            return Err(MatmulError::Vulkan(vk::Result::ERROR_FEATURE_NOT_PRESENT));
        }
        #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
        #[repr(C)]
        struct P {
            n_head: u32,
            n_head_kv: u32,
            head_dim: u32,
            total_len: u32,
            kv_dim: u32,
            kv_layer_off: u32,
            q_stride: u32,
        }
        #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
        #[repr(C)]
        struct R {
            n_head: u32,
            head_dim: u32,
            n_split: u32,
        }
        let d = &self.dev.device;
        let kv_dim = n_head_kv * head_dim;
        let nb = |n: usize| (n * 4) as vk::DeviceSize;
        let kc = Self::empacota_kv(k_cache);
        let vc = Self::empacota_kv(v_cache);
        let qb = Buf::device(self.ctx, self.phys(), d, nb(q.len()))?;
        let kb = Buf::device(self.ctx, self.phys(), d, nb(kc.len()))?;
        let vb = Buf::device(self.ctx, self.phys(), d, nb(vc.len()))?;
        let parciais = Buf::device(
            self.ctx,
            self.phys(),
            d,
            nb(n_tokens * n_head * n_split * (head_dim + 2)),
        )?;
        let ob = Buf::device(self.ctx, self.phys(), d, nb(n_tokens * n_head * head_dim))?;
        self.upload_f32(&qb, q)?;
        self.upload_f32(&kb, &kc)?;
        self.upload_f32(&vb, &vc)?;

        let push = P {
            n_head: n_head as u32,
            n_head_kv: n_head_kv as u32,
            head_dim: head_dim as u32,
            total_len: total_len as u32,
            kv_dim: kv_dim as u32,
            kv_layer_off: 0,
            q_stride: head_dim as u32,
        };
        let pb = &bytemuck::bytes_of(&push)[..28];
        let pipe = self.pipe_split(head_dim);
        let set = self.alloc_set(pipe)?;
        self.dispatch_xyz(
            pipe,
            set,
            &[
                (qb.buffer, 0, qb.size),
                (kb.buffer, 0, kb.size),
                (vb.buffer, 0, vb.size),
                (parciais.buffer, 0, parciais.size),
            ],
            pb,
            n_head as u32,
            n_tokens as u32,
            n_split as u32,
        )?;

        let red = R {
            n_head: n_head as u32,
            head_dim: head_dim as u32,
            n_split: n_split as u32,
        };
        let rb = &bytemuck::bytes_of(&red)[..12];
        let set_r = self.alloc_set(&self.attn_reduce)?;
        self.dispatch_xy(
            &self.attn_reduce,
            set_r,
            &[(parciais.buffer, 0, parciais.size), (ob.buffer, 0, ob.size)],
            rb,
            n_head as u32,
            n_tokens as u32,
        )?;

        let out = self.readback(&ob, n_tokens * n_head * head_dim)?;
        qb.destroy(d);
        kb.destroy(d);
        vb.destroy(d);
        parciais.destroy(d);
        ob.destroy(d);
        Ok(out)
    }

    /// Bench: sobe o KV **uma vez** e cronometra `reps` dispatches da atenção, com o KV
    /// fatiado em `n_split` (1 = o caminho de um workgroup por cabeça).
    ///
    /// Existe porque medir pelo `dbg_attention*` mede o upload: com 26k posições o
    /// KV-cache tem 108 MB e a cópia domina o relógio.
    #[allow(clippy::too_many_arguments)]
    pub fn dbg_attention_bench(
        &self,
        q: &[f32],
        k_cache: &[f32],
        v_cache: &[f32],
        n_head: usize,
        n_head_kv: usize,
        head_dim: usize,
        total_len: usize,
        n_split: usize,
        reps: usize,
    ) -> Result<f64, MatmulError> {
        #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
        #[repr(C)]
        struct P {
            n_head: u32,
            n_head_kv: u32,
            head_dim: u32,
            total_len: u32,
            kv_dim: u32,
            kv_layer_off: u32,
            q_stride: u32,
        }
        let d = &self.dev.device;
        let kv_dim = n_head_kv * head_dim;
        let nb = |n: usize| (n * 4) as vk::DeviceSize;
        let kc = Self::empacota_kv(k_cache);
        let vc = Self::empacota_kv(v_cache);
        let qb = Buf::device(self.ctx, self.phys(), d, nb(q.len()))?;
        let kb = Buf::device(self.ctx, self.phys(), d, nb(kc.len()))?;
        let vb = Buf::device(self.ctx, self.phys(), d, nb(vc.len()))?;
        let parciais = Buf::device(
            self.ctx,
            self.phys(),
            d,
            nb(n_head * n_split.max(1) * (head_dim + 2)),
        )?;
        let ob = Buf::device(self.ctx, self.phys(), d, nb(n_head * head_dim))?;
        self.upload_f32(&qb, q)?;
        self.upload_f32(&kb, &kc)?;
        self.upload_f32(&vb, &vc)?;

        let push = P {
            n_head: n_head as u32,
            n_head_kv: n_head_kv as u32,
            head_dim: head_dim as u32,
            total_len: total_len as u32,
            kv_dim: kv_dim as u32,
            kv_layer_off: 0,
            q_stride: head_dim as u32,
        };
        let pb = &bytemuck::bytes_of(&push)[..28];
        let usa_split = n_split > 1;
        let pipe = if usa_split {
            self.pipe_split(head_dim)
        } else {
            &self.attention
        };
        let saida = if usa_split { &parciais } else { &ob };
        let set = self.alloc_set(pipe)?;
        let binds = [
            (qb.buffer, 0, qb.size),
            (kb.buffer, 0, kb.size),
            (vb.buffer, 0, vb.size),
            (saida.buffer, 0, saida.size),
        ];

        // Aquecimento e medida.
        let z = if usa_split { n_split as u32 } else { 1 };
        self.dispatch_xyz(pipe, set, &binds, pb, n_head as u32, 1, z)?;
        let t0 = std::time::Instant::now();
        for _ in 0..reps.max(1) {
            self.dispatch_xyz(pipe, set, &binds, pb, n_head as u32, 1, z)?;
        }
        #[allow(clippy::cast_precision_loss)]
        let media = t0.elapsed().as_secs_f64() / reps.max(1) as f64;

        qb.destroy(d);
        kb.destroy(d);
        vb.destroy(d);
        parciais.destroy(d);
        ob.destroy(d);
        Ok(media)
    }

    /// Atenção do bloco de prefill (`atencao_bloco.comp` + `attn_reduce`) sobre `n_tokens`
    /// tokens que terminam em `total_len`, com as fatias que o plano escolheria. Devolve a
    /// saída `[n_tokens][n_head][head_dim]` e o tempo médio de `reps` dispatches do kernel
    /// do bloco (sem a redução e sem o upload).
    #[allow(clippy::too_many_arguments)]
    pub fn dbg_atencao_bloco(
        &self,
        q: &[f32],
        k_cache: &[f32],
        v_cache: &[f32],
        n_head: usize,
        n_head_kv: usize,
        head_dim: usize,
        total_len: usize,
        n_tokens: usize,
        reps: usize,
    ) -> Result<(Vec<f32>, f64), MatmulError> {
        let Some(tt) = atencao_bloco_serve(head_dim, n_head, n_head_kv, n_tokens) else {
            return Err(MatmulError::Vulkan(vk::Result::ERROR_FEATURE_NOT_PRESENT));
        };
        let bytes = |v: &[usize]| -> Vec<u8> {
            v.iter()
                .flat_map(|&x| u32::try_from(x).unwrap_or(u32::MAX).to_le_bytes())
                .collect()
        };
        let d = &self.dev.device;
        let kv_dim = n_head_kv * head_dim;
        let nb = |n: usize| (n * 4) as vk::DeviceSize;
        let grupos_y = n_tokens / tt;
        let n_split = splits_do_bloco(
            u32::try_from(total_len).unwrap_or(u32::MAX),
            u32::try_from(n_head_kv * grupos_y).unwrap_or(u32::MAX),
        ) as usize;
        let kc = Self::empacota_kv(k_cache);
        let vc = Self::empacota_kv(v_cache);
        let qb = Buf::device(self.ctx, self.phys(), d, nb(q.len()))?;
        let kb = Buf::device(self.ctx, self.phys(), d, nb(kc.len()))?;
        let vb = Buf::device(self.ctx, self.phys(), d, nb(vc.len()))?;
        let parciais = Buf::device(
            self.ctx,
            self.phys(),
            d,
            nb(n_tokens * n_head * n_split * (head_dim + 2)),
        )?;
        let ob = Buf::device(self.ctx, self.phys(), d, nb(n_tokens * n_head * head_dim))?;
        self.upload_f32(&qb, q)?;
        self.upload_f32(&kb, &kc)?;
        self.upload_f32(&vb, &vc)?;

        let pb = bytes(&[n_head, n_head_kv, head_dim, total_len, kv_dim, 0, head_dim]);
        let set = self.alloc_set(&self.atencao_bloco)?;
        let binds = [
            (qb.buffer, 0, qb.size),
            (kb.buffer, 0, kb.size),
            (vb.buffer, 0, vb.size),
            (parciais.buffer, 0, parciais.size),
        ];
        let (gx, gy, gz) = (n_head_kv as u32, grupos_y as u32, n_split as u32);
        self.dispatch_xyz(&self.atencao_bloco, set, &binds, &pb, gx, gy, gz)?;
        let t0 = std::time::Instant::now();
        for _ in 0..reps.max(1) {
            self.dispatch_xyz(&self.atencao_bloco, set, &binds, &pb, gx, gy, gz)?;
        }
        #[allow(clippy::cast_precision_loss)]
        let media = t0.elapsed().as_secs_f64() / reps.max(1) as f64;

        let rb = bytes(&[n_head, head_dim, n_split]);
        let set_r = self.alloc_set(&self.attn_reduce)?;
        self.dispatch_xy(
            &self.attn_reduce,
            set_r,
            &[(parciais.buffer, 0, parciais.size), (ob.buffer, 0, ob.size)],
            &rb,
            n_head as u32,
            n_tokens as u32,
        )?;
        let out = self.readback(&ob, n_tokens * n_head * head_dim)?;
        qb.destroy(d);
        kb.destroy(d);
        vb.destroy(d);
        parciais.destroy(d);
        ob.destroy(d);
        Ok((out, media))
    }

    /// Emite as ops de uma camada de atenção linear (qwen35), deixando o resultado em
    /// `b_proj` — o mesmo lugar onde a camada de atenção deixa o dela, para que o fecho
    /// da camada (residual, norma, FFN) seja comum aos dois caminhos.
    ///
    /// A sequência segue `docs/qwen35-arquitetura.md`:
    /// `qkv = W·x`, `z = Wg·x`, gates, convolução causal, L2 em q/k, recorrência, norma
    /// gated e projeção de saída. A ativação já foi quantizada em int8 pelo `QuantizeX`
    /// do começo da camada, então os três matvecs a consomem direto.
    ///
    /// Com `n_tok > 1` **cada op vira um dispatch só**, como no resto do plano — inclusive
    /// as duas com estado. `dn_conv` e `delta_net` não perdem a recorrência por isso: o
    /// laço sobre os tokens do bloco mora dentro do kernel, com o estado em registrador
    /// entre eles (ver os comentários dos dois `.comp`). Antes eram `n_tok` dispatches por
    /// op, que `marcar_barreiras` serializava um a um — 4 × n_tok dispatches por camada
    /// linear, 48 camadas: em batch 32 seriam 6 mil só de delta-net por bloco.
    ///
    /// `dn_gates` e `dn_l2_qk` batcham por `gl_WorkGroupID.y`, como as ops de atenção.
    #[allow(clippy::too_many_arguments)]
    fn plano_delta(
        plan: &mut Vec<PlannedOp>,
        st: &ResidentState<'_>,
        la: &LayerAux,
        c: &Cfg,
        n_tok: usize,
        pesos: (&QWeight, &QWeight, &QWeight),
        mk: &MkDispatch<'_>,
        mv: &MkMatvec<'_>,
        mv_com: &MkMatvecCom<'_>,
    ) -> Result<(), MatmulError> {
        let (w_qkv, w_gate, w_out) = pesos;
        let dn_cfg = c
            .delta_net
            .as_ref()
            .ok_or(MatmulError::Vulkan(vk::Result::ERROR_FEATURE_NOT_PRESENT))?;
        let b = st
            .dn
            .as_ref()
            .ok_or(MatmulError::Vulkan(vk::Result::ERROR_FEATURE_NOT_PRESENT))?;
        let da = la
            .delta
            .as_ref()
            .ok_or(MatmulError::Vulkan(vk::Result::ERROR_FEATURE_NOT_PRESENT))?;
        // A janela da convolução vive em registrador dentro do `dn_conv.comp`, num array de
        // `MAX_PASSOS = 4`. Acima disso o shader calcularia com uma janela curta demais e o
        // erro só apareceria na qualidade da saída — falhar aqui é o que impede isso.
        if dn_cfg.d_conv > 5 {
            return Err(MatmulError::Vulkan(vk::Result::ERROR_FEATURE_NOT_PRESENT));
        }
        // O `delta_net.comp` tem d = 128 em tempo de compilação (`D`), como o S_V do llama.cpp.
        if dn_cfg.d_state != 128 {
            return Err(MatmulError::Vulkan(vk::Result::ERROR_FEATURE_NOT_PRESENT));
        }

        let key_dim = dn_cfg.d_state * dn_cfg.n_k_heads;
        let value_dim = dn_cfg.head_v_dim() * dn_cfg.n_v_heads;
        let conv_dim = conv_dim_de(dn_cfg);
        let nt = u32::try_from(n_tok).unwrap_or(1);
        let nb = |n: usize| (n * 4) as vk::DeviceSize;
        // Faixa de um buffer por token, cobrindo o bloco inteiro.
        let nbt = |n: usize| ((n * n_tok) * 4) as vk::DeviceSize;
        let push3 = |a: u32, b: u32, c: u32| {
            let mut v = Vec::with_capacity(12);
            v.extend_from_slice(&a.to_le_bytes());
            v.extend_from_slice(&b.to_le_bytes());
            v.extend_from_slice(&c.to_le_bytes());
            v
        };
        let push_norm = |dim: u32, n_heads: u32, modo: u32, eps: f32| {
            let mut v = Vec::with_capacity(20);
            v.extend_from_slice(&dim.to_le_bytes());
            v.extend_from_slice(&n_heads.to_le_bytes());
            v.extend_from_slice(&modo.to_le_bytes());
            v.extend_from_slice(&eps.to_le_bytes());
            v.extend_from_slice(&dim.to_le_bytes()); // stride: cabeças contíguas
            v
        };

        // Projeções da entrada já quantizada.
        plan.push(mv(w_qkv, &b.qkv, c.n_embd, conv_dim)?);
        plan.push(mv(w_gate, &b.z, c.n_embd, value_dim)?);

        // (g, beta) por cabeça — leem `b_normed` em f32, não a versão int8: são
        // projeções f32 pequenas e o erro da quantização entraria num expoente. Os tokens
        // do bloco entram pela dimensão Y (um workgroup por cabeça e token).
        plan.push(Self::com_y(
            mk(
                PipeId::DnGates,
                &[
                    (st.b_normed.buffer, 0, nbt(c.n_embd)),
                    (da.alpha.buffer, 0, da.alpha.size),
                    (da.beta.buffer, 0, da.beta.size),
                    (da.adt.buffer, 0, da.adt.size),
                    (b.gb.buffer, 0, nbt(dn_cfg.n_v_heads * 2)),
                ],
                u32::try_from(dn_cfg.n_v_heads).unwrap_or(u32::MAX),
                PushSpec::Static(push3(
                    u32::try_from(c.n_embd).unwrap_or(u32::MAX),
                    u32::try_from(dn_cfg.n_v_heads).unwrap_or(u32::MAX),
                    0,
                )),
            )?,
            nt,
        ));

        // Convolução causal com estado, já saindo com SiLU. A janela é o estado, e ela
        // avança token a token **dentro** do dispatch — ver `dn_conv.comp`.
        plan.push(mk(
            PipeId::DnConv,
            &[
                (da.janela.buffer, 0, da.janela.size),
                (b.qkv.buffer, 0, nbt(conv_dim)),
                (da.conv1d.buffer, 0, da.conv1d.size),
                (b.conv.buffer, 0, nbt(conv_dim)),
            ],
            Self::groups_for(conv_dim),
            PushSpec::Static(push3(
                u32::try_from(conv_dim).unwrap_or(u32::MAX),
                u32::try_from(dn_cfg.d_conv).unwrap_or(u32::MAX),
                nt,
            )),
        )?);

        // L2 por cabeça em q e k, que estão nos dois primeiros terços de `conv` — e por
        // isso não são contíguos entre tokens: daí o `stride` do push. Os dois tensores
        // saem no mesmo dispatch (`dn_l2_qk`): são cabeças contíguas em `conv`, então o
        // shader só precisa de `2 * n_k_heads` workgroups (× n_tok em Y) e dos destinos.
        let eps = c.rms_eps;
        plan.push(Self::com_y(
            mk(
                PipeId::DnL2Qk,
                &[
                    (b.conv.buffer, 0, nbt(conv_dim)),
                    (b.qn.buffer, 0, nbt(key_dim)),
                    (b.kn.buffer, 0, nbt(key_dim)),
                ],
                u32::try_from(dn_cfg.n_k_heads * 2).unwrap_or(u32::MAX),
                PushSpec::Static({
                    let mut v = Vec::with_capacity(16);
                    v.extend_from_slice(
                        &u32::try_from(dn_cfg.d_state)
                            .unwrap_or(u32::MAX)
                            .to_le_bytes(),
                    );
                    v.extend_from_slice(
                        &u32::try_from(dn_cfg.n_k_heads)
                            .unwrap_or(u32::MAX)
                            .to_le_bytes(),
                    );
                    v.extend_from_slice(&eps.to_le_bytes());
                    v.extend_from_slice(&u32::try_from(conv_dim).unwrap_or(u32::MAX).to_le_bytes());
                    v
                }),
            )?,
            nt,
        ));

        // Recorrência: lê o estado da camada, aplica os `n_tok` tokens em ordem dentro do
        // kernel e o reescreve uma vez. `v` é a última fatia de cada token em `conv`, daí
        // o binding começar em `2 * key_dim` e o passo entre tokens ser `conv_dim`.
        plan.push(mk(
            PipeId::DeltaNet,
            &[
                (da.estado.buffer, 0, da.estado.size),
                (b.qn.buffer, 0, nbt(key_dim)),
                (b.kn.buffer, 0, nbt(key_dim)),
                (
                    b.conv.buffer,
                    nb(2 * key_dim),
                    nb(conv_dim * n_tok - 2 * key_dim),
                ),
                (b.gb.buffer, 0, nbt(dn_cfg.n_v_heads * 2)),
                (b.out.buffer, 0, nbt(value_dim)),
            ],
            u32::try_from(dn_cfg.n_v_heads * dn_cfg.d_state / 32).unwrap_or(u32::MAX),
            PushSpec::Static({
                let mut v = push3(
                    u32::try_from(dn_cfg.d_state).unwrap_or(u32::MAX),
                    u32::try_from(dn_cfg.n_v_heads).unwrap_or(u32::MAX),
                    u32::try_from(dn_cfg.n_v_heads / dn_cfg.n_k_heads).unwrap_or(1),
                );
                v.extend_from_slice(&nt.to_le_bytes());
                v.extend_from_slice(&u32::try_from(conv_dim).unwrap_or(u32::MAX).to_le_bytes());
                v
            }),
        )?);

        // Norma gated: rmsnorm por cabeça vezes silu(z). As cabeças dos N tokens são
        // contíguas neste passo, então o batch é multiplicar a contagem (ver QK-norm).
        let heads_v = dn_cfg.n_v_heads * n_tok;
        plan.push(mk(
            PipeId::DnNorm,
            &[
                (b.out.buffer, 0, nb(value_dim * n_tok)),
                (da.norm.buffer, 0, da.norm.size),
                (b.z.buffer, 0, nb(value_dim * n_tok)),
                (b.normed.buffer, 0, nb(value_dim * n_tok)),
            ],
            u32::try_from(heads_v).unwrap_or(u32::MAX),
            PushSpec::Static(push_norm(
                u32::try_from(dn_cfg.head_v_dim()).unwrap_or(u32::MAX),
                u32::try_from(heads_v).unwrap_or(u32::MAX),
                // O gate da saída é silu no Qwen3.5 e sigmoid no Qwen4.
                if c.qwen4.is_some() { 3 } else { 1 },
                eps,
            )),
        )?);

        // A saída da recorrência precisa ser requantizada antes do matvec final: o
        // `QuantizeX` do começo da camada quantizou `b_normed`, não isto.
        let vd_n = value_dim * n_tok;
        plan.push(mk(
            PipeId::QuantizeX,
            &[
                (b.normed.buffer, 0, nb(vd_n)),
                (b.xq.buffer, 0, b.xq.size),
                (b.xd.buffer, 0, b.xd.size),
            ],
            u32::try_from((vd_n / 32).div_ceil(64)).unwrap_or(u32::MAX),
            PushSpec::Static(push3(u32::try_from(vd_n).unwrap_or(u32::MAX), 0, 0)),
        )?);
        plan.push(mv_com(
            w_out,
            &st.b_proj,
            (&b.xq, &b.xd),
            value_dim,
            c.n_embd,
        )?);
        Ok(())
    }

    /// A mesma camada de atenção linear, para o bloco de **dois** tokens do verify.
    ///
    /// Duplica `plano_delta` de propósito, e não por descuido: o verify precisa que a
    /// recorrência seja exatamente `n_tok` dispatches em ordem, com um ponto de parada
    /// entre eles onde o estado do primeiro token pode ser copiado. O caminho de batch vai
    /// migrar para um kernel multi-token (uma passada só para os N tokens do bloco), e aí
    /// esse ponto de parada deixa de existir — o verify não pode herdar essa mudança sem
    /// perder o rollback.
    ///
    /// O snapshot entra em dois lugares, sempre **depois do token 0 e antes do token 1**:
    /// a janela da convolução (120 KB) e o estado recorrente (3,1 MB). Juntos são 3,2 MB
    /// por camada; nas 48 camadas lineares do Qwen3.8-27B, ~155 MB — 0,45 ms a 717 GB/s.
    #[allow(clippy::too_many_arguments)]
    fn plano_delta_verify(
        plan: &mut Vec<PlannedOp>,
        st: &ResidentState,
        la: &LayerAux,
        c: &Cfg,
        pesos: (&QWeight, &QWeight, &QWeight),
        mk: &MkDispatch<'_>,
        mv: &MkMatvec<'_>,
        mv_com: &MkMatvecCom<'_>,
    ) -> Result<(), MatmulError> {
        let (w_qkv, w_gate, w_out) = pesos;
        let n_tok = VERIFY_TOK;
        let faltando = || MatmulError::Vulkan(vk::Result::ERROR_FEATURE_NOT_PRESENT);
        let dn_cfg = c.delta_net.as_ref().ok_or_else(faltando)?;
        let b = st.dn.as_ref().ok_or_else(faltando)?;
        let da = la.delta.as_ref().ok_or_else(faltando)?;
        // Sem os buffers de snapshot não há rollback possível, e um verify sem rollback
        // corrompe o estado na primeira rejeição — melhor falhar na construção do plano.
        if da.estado_snap.len() != n_tok - 1 || da.janela_snap.len() != n_tok - 1 {
            return Err(faltando());
        }

        let key_dim = dn_cfg.d_state * dn_cfg.n_k_heads;
        let value_dim = dn_cfg.head_v_dim() * dn_cfg.n_v_heads;
        let conv_dim = conv_dim_de(dn_cfg);
        let nb = |n: usize| (n * 4) as vk::DeviceSize;
        let u = |n: usize| u32::try_from(n).unwrap_or(u32::MAX);
        let push3 = |a: u32, b: u32, c: u32| {
            let mut v = Vec::with_capacity(12);
            v.extend_from_slice(&a.to_le_bytes());
            v.extend_from_slice(&b.to_le_bytes());
            v.extend_from_slice(&c.to_le_bytes());
            v
        };
        let eps = c.rms_eps;

        // Projeções da entrada já quantizada — batcham por COLS como no resto do plano.
        plan.push(mv(w_qkv, &b.qkv, c.n_embd, conv_dim)?);
        plan.push(mv(w_gate, &b.z, c.n_embd, value_dim)?);

        // (g, beta) por cabeça: o peso é indexado pela cabeça, então um dispatch por token.
        for t in 0..n_tok {
            plan.push(mk(
                PipeId::DnGates,
                &[
                    (st.b_normed.buffer, nb(t * c.n_embd), nb(c.n_embd)),
                    (da.alpha.buffer, 0, da.alpha.size),
                    (da.beta.buffer, 0, da.beta.size),
                    (da.adt.buffer, 0, da.adt.size),
                    (
                        b.gb.buffer,
                        nb(t * dn_cfg.n_v_heads * 2),
                        nb(dn_cfg.n_v_heads * 2),
                    ),
                ],
                u(dn_cfg.n_v_heads),
                PushSpec::Static(push3(u(c.n_embd), u(dn_cfg.n_v_heads), 0)),
            )?);
        }

        // Convolução causal: a janela é estado, então os tokens entram em ordem e o
        // snapshot dela fica entre cada par consecutivo.
        for t in 0..n_tok {
            if t >= 1 {
                plan.push(PlannedOp::copia(
                    &da.janela,
                    &da.janela_snap[t - 1],
                    da.janela.size,
                ));
            }
            plan.push(mk(
                PipeId::DnConv,
                &[
                    (da.janela.buffer, 0, da.janela.size),
                    (b.qkv.buffer, nb(t * conv_dim), nb(conv_dim)),
                    (da.conv1d.buffer, 0, da.conv1d.size),
                    (b.conv.buffer, nb(t * conv_dim), nb(conv_dim)),
                ],
                Self::groups_for(conv_dim),
                // n_tok = 1: aqui cada dispatch processa um token (o batch usa `nt`).
                PushSpec::Static(push3(u(conv_dim), u(dn_cfg.d_conv), 1)),
            )?);
        }

        // L2 por cabeça em q e k, que ocupam os dois primeiros terços de `conv` e por isso
        // não são contíguos entre tokens: um dispatch por token, os dois tensores juntos.
        for t in 0..n_tok {
            plan.push(mk(
                PipeId::DnL2Qk,
                &[
                    (b.conv.buffer, nb(t * conv_dim), nb(2 * key_dim)),
                    (b.qn.buffer, nb(t * key_dim), nb(key_dim)),
                    (b.kn.buffer, nb(t * key_dim), nb(key_dim)),
                ],
                u(dn_cfg.n_k_heads * 2),
                PushSpec::Static({
                    let mut v = Vec::with_capacity(16);
                    v.extend_from_slice(&u(dn_cfg.d_state).to_le_bytes());
                    v.extend_from_slice(&u(dn_cfg.n_k_heads).to_le_bytes());
                    v.extend_from_slice(&eps.to_le_bytes());
                    // stride entre tokens: sem uso aqui (Y = 1 token por dispatch).
                    v.extend_from_slice(&0u32.to_le_bytes());
                    v
                }),
            )?);
        }

        // Recorrência, um token de cada vez, com o snapshot do estado entre eles.
        for t in 0..n_tok {
            if t >= 1 {
                plan.push(PlannedOp::copia(
                    &da.estado,
                    &da.estado_snap[t - 1],
                    da.estado.size,
                ));
            }
            plan.push(mk(
                PipeId::DeltaNet,
                &[
                    (da.estado.buffer, 0, da.estado.size),
                    (b.qn.buffer, nb(t * key_dim), nb(key_dim)),
                    (b.kn.buffer, nb(t * key_dim), nb(key_dim)),
                    (b.conv.buffer, nb(t * conv_dim + 2 * key_dim), nb(value_dim)), // v
                    (
                        b.gb.buffer,
                        nb(t * dn_cfg.n_v_heads * 2),
                        nb(dn_cfg.n_v_heads * 2),
                    ),
                    (b.out.buffer, nb(t * value_dim), nb(value_dim)),
                ],
                u(dn_cfg.n_v_heads * dn_cfg.d_state / 32),
                PushSpec::Static({
                    let mut v = push3(
                        u(dn_cfg.d_state),
                        u(dn_cfg.n_v_heads),
                        u32::try_from(dn_cfg.n_v_heads / dn_cfg.n_k_heads).unwrap_or(1),
                    );
                    // n_tok = 1: um token por dispatch; v_stride não é lido com t = 0,
                    // mas o layout do shader exige os 20 bytes.
                    v.extend_from_slice(&1u32.to_le_bytes());
                    v.extend_from_slice(&u(value_dim).to_le_bytes());
                    v
                }),
            )?);
        }

        // Norma gated: as cabeças dos dois tokens são contíguas, então o batch é só
        // multiplicar a contagem de cabeças.
        let heads_v = dn_cfg.n_v_heads * n_tok;
        plan.push(mk(
            PipeId::DnNorm,
            &[
                (b.out.buffer, 0, nb(value_dim * n_tok)),
                (da.norm.buffer, 0, da.norm.size),
                (b.z.buffer, 0, nb(value_dim * n_tok)),
                (b.normed.buffer, 0, nb(value_dim * n_tok)),
            ],
            u(heads_v),
            PushSpec::Static({
                let mut v = Vec::with_capacity(20);
                v.extend_from_slice(&u(dn_cfg.head_v_dim()).to_le_bytes());
                v.extend_from_slice(&u(heads_v).to_le_bytes());
                // Modo: norma gated, com silu ou (Qwen4) sigmoid.
                let modo_norma = if c.qwen4.is_some() { 3u32 } else { 1 };
                v.extend_from_slice(&modo_norma.to_le_bytes());
                v.extend_from_slice(&eps.to_le_bytes());
                v.extend_from_slice(&u(dn_cfg.head_v_dim()).to_le_bytes()); // stride
                v
            }),
        )?);

        // A saída da recorrência precisa ser requantizada antes do matvec final.
        let vd_n = value_dim * n_tok;
        plan.push(mk(
            PipeId::QuantizeX,
            &[
                (b.normed.buffer, 0, nb(vd_n)),
                (b.xq.buffer, 0, b.xq.size),
                (b.xd.buffer, 0, b.xd.size),
            ],
            u((vd_n / 32).div_ceil(64)),
            PushSpec::Static(push3(u(vd_n), 0, 0)),
        )?);
        plan.push(mv_com(
            w_out,
            &st.b_proj,
            (&b.xq, &b.xd),
            value_dim,
            c.n_embd,
        )?);
        Ok(())
    }

    /// nº de workgroups para cobrir `n` elementos com local_size_x=64.
    pub(crate) fn groups_for(n: usize) -> u32 {
        n.div_ceil(64) as u32
    }

    /// Roda um shader de atenção linear com buffers f32 e devolve o conteúdo final de
    /// todos eles, na ordem dos bindings.
    ///
    /// Serve para validar os shaders do qwen35 contra `llama_model::delta_net`: os
    /// buffers `inout` (o estado recorrente, a janela da convolução) voltam atualizados,
    /// e é justamente essa atualização que precisa bater com a referência de CPU.
    pub fn dbg_dn(
        &self,
        qual: DnPipe,
        bufs: &[Vec<f32>],
        push: &[u8],
        groups: u32,
    ) -> Result<Vec<Vec<f32>>, MatmulError> {
        self.dbg_dn_xy(qual, bufs, push, groups, 1)
    }

    /// Igual a `dbg_dn`, com a dimensão Y do dispatch exposta — que é como os shaders
    /// recebem o token do bloco no batch (ver `attention.comp` e `norm_fused.comp`).
    pub fn dbg_dn_xy(
        &self,
        qual: DnPipe,
        bufs: &[Vec<f32>],
        push: &[u8],
        groups: u32,
        groups_y: u32,
    ) -> Result<Vec<Vec<f32>>, MatmulError> {
        let d = &self.dev.device;
        let pipe = match qual {
            DnPipe::DeltaNet => &self.delta_net,
            DnPipe::Conv => &self.dn_conv,
            DnPipe::Gates => &self.dn_gates,
            DnPipe::Norm => &self.dn_norm,
            DnPipe::L2Qk => &self.dn_l2_qk,
            DnPipe::GateQuant => &self.gate_quant,
            DnPipe::SwigluQuant => &self.swiglu_quant,
            DnPipe::KvPack => &self.kv_pack,
            DnPipe::QuantizeX => &self.quantize_x,
            DnPipe::NormFused => &self.norm_fused,
            DnPipe::NormP2 => &self.norm_p2,
        };
        let mut gpu = Vec::with_capacity(bufs.len());
        for b in bufs {
            let buf = Buf::device(
                self.ctx,
                self.phys(),
                d,
                (b.len() * 4).max(4) as vk::DeviceSize,
            )?;
            self.upload_f32(&buf, b)?;
            gpu.push(buf);
        }
        let set = self.alloc_set(pipe)?;
        let bindings: Vec<_> = gpu.iter().map(|b| (b.buffer, 0, b.size)).collect();
        self.dispatch_xy(pipe, set, &bindings, push, groups, groups_y)?;

        let mut out = Vec::with_capacity(bufs.len());
        for (buf, orig) in gpu.iter().zip(bufs) {
            out.push(self.readback(buf, orig.len())?);
        }
        for buf in gpu {
            buf.destroy(d);
        }
        Ok(out)
    }

    pub fn dbg_add(&self, dst: &[f32], src: &[f32]) -> Result<Vec<f32>, MatmulError> {
        #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
        #[repr(C)]
        struct P {
            n: u32,
        }
        let d = &self.dev.device;
        let n = dst.len();
        let db = Buf::device(
            self.ctx,
            self.phys(),
            d,
            std::mem::size_of_val(dst) as vk::DeviceSize,
        )?;
        let sb = Buf::device(
            self.ctx,
            self.phys(),
            d,
            std::mem::size_of_val(src) as vk::DeviceSize,
        )?;
        self.upload_f32(&db, dst)?;
        self.upload_f32(&sb, src)?;
        let set = self.alloc_set(&self.add)?;
        let push = P { n: n as u32 };
        let pb = &bytemuck::bytes_of(&push)[..4];
        self.dispatch1(
            &self.add,
            set,
            &[(db.buffer, 0, db.size), (sb.buffer, 0, sb.size)],
            pb,
            Self::groups_for(n),
        )?;
        let out = self.readback(&db, n)?; // dst foi mutado in-place
        db.destroy(d);
        sb.destroy(d);
        Ok(out)
    }

    /// Diagnóstico: roda só o shader rmsnorm sobre `x`,`w` e devolve a saída ao host.
    pub fn dbg_rmsnorm(&self, x: &[f32], w: &[f32], eps: f32) -> Result<Vec<f32>, MatmulError> {
        #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
        #[repr(C)]
        struct P {
            dim: u32,
            eps: f32,
        }
        let d = &self.dev.device;
        let dim = x.len();
        let xb = Buf::device(
            self.ctx,
            self.phys(),
            d,
            std::mem::size_of_val(x) as vk::DeviceSize,
        )?;
        let wb = Buf::device(
            self.ctx,
            self.phys(),
            d,
            std::mem::size_of_val(w) as vk::DeviceSize,
        )?;
        let ob = Buf::device(self.ctx, self.phys(), d, (dim * 4) as vk::DeviceSize)?;
        self.upload_f32(&xb, x)?;
        self.upload_f32(&wb, w)?;
        let set = self.alloc_set(&self.rmsnorm)?;
        let push = P {
            dim: dim as u32,
            eps,
        };
        let push_bytes = bytemuck::bytes_of(&push);
        self.dispatch1(
            &self.rmsnorm,
            set,
            &[
                (xb.buffer, 0, xb.size),
                (wb.buffer, 0, wb.size),
                (ob.buffer, 0, ob.size),
            ],
            push_bytes,
            1, // 1 workgroup processa a linha
        )?;
        let out = self.readback(&ob, dim)?;
        xb.destroy(d);
        wb.destroy(d);
        ob.destroy(d);
        Ok(out)
    }

    /// Diagnóstico: roda o shader rope in-place sobre `x` e devolve o resultado ao host.
    #[allow(clippy::too_many_arguments)]
    pub fn dbg_rope(
        &self,
        x: &mut [f32],
        n_head: usize,
        head_dim: usize,
        rope_dim: usize,
        freq: &[f32],
        pos: usize,
    ) -> Result<Vec<f32>, MatmulError> {
        self.dbg_rope_xy(x, n_head, head_dim, rope_dim, freq, pos, 1)
    }

    /// Igual a `dbg_rope`, com `n_tok` tokens concatenados em `x`. `pos` é a posição do
    /// **último** deles, que é o significado que o push já tinha com um token só.
    #[allow(clippy::too_many_arguments)]
    pub fn dbg_rope_xy(
        &self,
        x: &mut [f32],
        n_head: usize,
        head_dim: usize,
        rope_dim: usize,
        freq: &[f32],
        pos: usize,
        n_tok: u32,
    ) -> Result<Vec<f32>, MatmulError> {
        #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
        #[repr(C)]
        struct P {
            n_head: u32,
            head_dim: u32,
            rope_dim: u32,
            pos: f32,
            stride: u32,
            neox: u32,
        }
        let d = &self.dev.device;
        let xb = Buf::device(
            self.ctx,
            self.phys(),
            d,
            std::mem::size_of_val(x) as vk::DeviceSize,
        )?;
        let fb = Buf::device(
            self.ctx,
            self.phys(),
            d,
            std::mem::size_of_val(freq) as vk::DeviceSize,
        )?;
        self.upload_f32(&xb, x)?;
        self.upload_f32(&fb, freq)?;
        let set = self.alloc_set(&self.rope)?;
        let push = P {
            n_head: n_head as u32,
            head_dim: head_dim as u32,
            rope_dim: rope_dim as u32,
            pos: pos as f32,
            // Cabeças contíguas neste helper de teste.
            stride: head_dim as u32,
            // O helper compara com a RoPE NORM da CPU.
            neox: 0,
        };
        let pb = bytemuck::bytes_of(&push);
        let pairs = n_head * (rope_dim / 2);
        self.dispatch_xy(
            &self.rope,
            set,
            &[(xb.buffer, 0, xb.size), (fb.buffer, 0, fb.size)],
            pb,
            Self::groups_for(pairs),
            n_tok,
        )?;
        let out = self.readback(&xb, x.len())?;
        xb.destroy(d);
        fb.destroy(d);
        Ok(out)
    }

    /// Para cada op do plano, se ela precisa de uma barreira de memória **antes**.
    ///
    /// Ops entre duas barreiras podem rodar concorrentes na GPU. Uma barreira só faz falta
    /// quando a op conflita com o que o grupo corrente já fez: lê o que foi escrito (RAW),
    /// escreve o que foi lido (WAR) ou escreve o que já foi escrito (WAW). O critério é
    /// conservador em dois pontos, de propósito: compara as faixas **inteiras** dos bindings
    /// (não o que o shader de fato toca) e trata o KV-cache como um buffer só, já que o
    /// offset do append depende de `pos` e não é conhecido aqui.
    ///
    /// `LLAMA_RS_NO_GROUP=1` volta a uma barreira por op, para comparar. Motivação e ganho
    /// medido em `docs/performance-tuning.md`.
    fn marcar_barreiras(plan: &[PlannedOp], st: &ResidentState<'_>) -> Vec<bool> {
        // `LLAMA_RS_NO_GROUP=1` volta ao comportamento antigo (uma barreira por op) para
        // poder medir o efeito do agrupamento no mesmo binário.
        if std::env::var("LLAMA_RS_NO_GROUP").is_ok_and(|v| v != "0") {
            return vec![true; plan.len()];
        }
        let tudo = |b: &Buf| -> Faixa { (b.buffer, 0, b.size) };
        let mut grupo_le: Vec<Faixa> = Vec::new();
        let mut grupo_esc: Vec<Faixa> = Vec::new();
        let mut out = Vec::with_capacity(plan.len());

        for op in plan {
            let (le, esc): (Vec<Faixa>, Vec<Faixa>) = match op {
                PlannedOp::Dispatch { le, esc, .. } => (le.clone(), esc.clone()),
                PlannedOp::Embed => (vec![tudo(&st.embd_stage)], vec![tudo(&st.b_x)]),
                PlannedOp::Copia {
                    src,
                    dst,
                    de,
                    para,
                    bytes,
                } => (vec![(*src, *de, *bytes)], vec![(*dst, *para, *bytes)]),
                PlannedOp::CopiaHidden => match (&st.mtp, &st.mtp_qwen4) {
                    (Some(m), _) => (vec![tudo(&st.b_x)], vec![tudo(&m.b_h)]),
                    (_, Some(m)) => (vec![tudo(&st.b_x)], vec![tudo(&m.b_h)]),
                    _ => (Vec::new(), Vec::new()),
                },
                // A op declara as faixas dos **dois** caminhos, inclusive o buffer de
                // parciais: ele é reusado por todas as camadas de atenção, e sem
                // declará-lo o planejador deixa a fatia de uma camada sobrescrever o que
                // a redução da anterior ainda não leu (erro medido: 3e-2 nos logits).
                PlannedOp::Atencao {
                    curto,
                    split,
                    reduce,
                    bloco,
                    qsa,
                } => {
                    let mut le = Vec::new();
                    let mut esc = Vec::new();
                    for parte in [curto.as_ref(), split.as_ref(), reduce.as_ref()]
                        .into_iter()
                        .chain(bloco.as_deref())
                        .chain(qsa.iter().flat_map(|q| q.ops()))
                    {
                        if let PlannedOp::Dispatch { le: l, esc: e, .. } = parte {
                            le.extend(l.iter().copied());
                            esc.extend(e.iter().copied());
                        }
                    }
                    (le, esc)
                }
            };
            let raw = le.iter().any(|f| grupo_esc.iter().any(|g| sobrepoe(f, g)));
            let war_waw = esc.iter().any(|f| {
                grupo_esc.iter().any(|g| sobrepoe(f, g)) || grupo_le.iter().any(|g| sobrepoe(f, g))
            });
            let precisa = raw || war_waw;
            if precisa {
                grupo_le.clear();
                grupo_esc.clear();
            }
            out.push(precisa);
            grupo_le.extend(le);
            grupo_esc.extend(esc);
        }
        out
    }

    /// Grava um `PlannedOp::Dispatch` no command buffer.
    ///
    /// `groups_z` é a terceira dimensão (fatias do KV na atenção longa; 1 no resto) e
    /// `n_split` é o que a redução precisa saber para combinar os parciais.
    #[allow(clippy::too_many_arguments)]
    fn gravar_dispatch(
        &self,
        cmd: vk::CommandBuffer,
        op: &PlannedOp,
        c: &Cfg,
        pos: usize,
        total_len: u32,
        groups_z: u32,
        n_split: u32,
    ) {
        let PlannedOp::Dispatch {
            pipe,
            set,
            groups,
            groups_y,
            push,
            ..
        } = op
        else {
            return;
        };
        let d = &self.dev.device;
        let p = self.pipe_of(*pipe);
        let bytes: Vec<u8> = match push {
            PushSpec::Static(b) => b.clone(),
            PushSpec::Rope { n_head, stride } => {
                #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
                #[repr(C)]
                struct P {
                    n_head: u32,
                    head_dim: u32,
                    rope_dim: u32,
                    pos: f32,
                    stride: u32,
                    neox: u32,
                }
                let pp = P {
                    n_head: *n_head,
                    head_dim: c.head_dim as u32,
                    rope_dim: c.rope_dim as u32,
                    pos: pos as f32,
                    stride: *stride,
                    neox: u32::from(c.rope_neox),
                };
                bytemuck::bytes_of(&pp).to_vec()
            }
            PushSpec::KvPack { slot, n_tok } => {
                #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
                #[repr(C)]
                struct P {
                    n_pares: u32,
                    dst_par: u32,
                }
                // O bloco ocupa posições consecutivas a partir de `pos0`; o destino em
                // pares (u32 = 2 × f16) — `kv_dim` é par por construção (múltiplo de
                // head_dim).
                let pos0 = pos + 1 - *n_tok as usize;
                let pp = P {
                    n_pares: (c.kv_dim / 2 * *n_tok as usize) as u32,
                    dst_par: ((*slot as usize * c.ctx + pos0) * c.kv_dim / 2) as u32,
                };
                bytemuck::bytes_of(&pp)[..8].to_vec()
            }
            PushSpec::Attention { kv_layer_off } => {
                #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
                #[repr(C)]
                struct P {
                    n_head: u32,
                    n_head_kv: u32,
                    head_dim: u32,
                    total_len: u32,
                    kv_dim: u32,
                    kv_layer_off: u32,
                    q_stride: u32,
                }
                let pp = P {
                    n_head: c.n_head as u32,
                    n_head_kv: c.n_head_kv as u32,
                    head_dim: c.head_dim as u32,
                    total_len,
                    kv_dim: c.kv_dim as u32,
                    kv_layer_off: *kv_layer_off,
                    // No qwen35 query e gate dividem a cabeça.
                    q_stride: if c.delta_net.is_some() {
                        (c.head_dim * 2) as u32
                    } else {
                        c.head_dim as u32
                    },
                };
                bytemuck::bytes_of(&pp)[..28].to_vec()
            }
            PushSpec::AttnReduce => {
                #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
                #[repr(C)]
                struct R {
                    n_head: u32,
                    head_dim: u32,
                    n_split: u32,
                }
                let rr = R {
                    n_head: c.n_head as u32,
                    head_dim: c.head_dim as u32,
                    n_split,
                };
                bytemuck::bytes_of(&rr)[..12].to_vec()
            }
            PushSpec::Qsa { n_tok } => bytemuck::bytes_of(&[total_len, *n_tok]).to_vec(),
            PushSpec::QsaPool { n_tok, modo } => {
                bytemuck::bytes_of(&[total_len, *n_tok, *modo, c.rms_eps.to_bits()]).to_vec()
            }
        };
        // cmd em gravação; pipeline/set válidos; bytes do tamanho do range.
        d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, p.pipeline);
        d.cmd_bind_descriptor_sets(
            cmd,
            vk::PipelineBindPoint::COMPUTE,
            p.layout,
            0,
            &[*set],
            &[],
        );
        d.cmd_push_constants(cmd, p.layout, vk::ShaderStageFlags::COMPUTE, 0, &bytes);
        let groups = match pipe {
            // Só os blocos que o contexto já tem.
            PipeId::QsaScore => (total_len / QSA_POOL as u32).div_ceil(QSA_BLOCOS_POR_WG),
            PipeId::QsaScoreBloco => (total_len / QSA_POOL as u32).div_ceil(QSA_BLOCOS_POR_WG_LOTE),
            _ => *groups,
        };
        d.cmd_dispatch(cmd, groups, *groups_y, groups_z);
    }

    /// Barreira de memória global entre dispatches/cópias do mesmo command buffer.
    fn full_barrier(&self, cmd: vk::CommandBuffer) {
        let mb = vk::MemoryBarrier {
            src_access_mask: vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE,
            dst_access_mask: vk::AccessFlags::SHADER_READ | vk::AccessFlags::TRANSFER_READ,
            ..Default::default()
        };
        let stage = vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER;
        // cmd em gravação; barreira global sem buffer/image barriers.
        self.dev.device.cmd_pipeline_barrier(
            cmd,
            stage,
            stage,
            vk::DependencyFlags::empty(),
            &[mb],
            &[],
            &[],
        );
    }

    /// Fecha `cmd`, submete sem fence e abre `prox` com uma barreira — o que vier gravado
    /// nele espera tudo o que o submit anterior escreveu. Devolve `prox`, já em `begin`.
    ///
    /// O driver reseta a fila de um submit que passa de `amdgpu.lockup_timeout` (**2 s**
    /// no kernel 7.3) sem olhar se ele ainda progride, e o bloco de prefill passa disso: a
    /// atenção de 256 tokens relê o KV-cache inteiro por token, e com 29k posições a card1
    /// levava ~2 s por bloco (cinco resets em 2026-09-26). Um submit por camada de atenção
    /// deixa cada um com uma só, qualquer que seja o número de camadas do shard.
    fn cortar_submit(
        &self,
        cmd: vk::CommandBuffer,
        prox: vk::CommandBuffer,
    ) -> Result<vk::CommandBuffer, MatmulError> {
        let d = &self.dev.device;
        let submit = vk::SubmitInfo {
            command_buffer_count: 1,
            p_command_buffers: &cmd,
            ..Default::default()
        };
        // cmd em gravação; `prox` não está na GPU (o fence do passo anterior, que
        // cobre todos os submits dele, foi aguardado) e o pool tem RESET_COMMAND_BUFFER.
        d.end_command_buffer(cmd)?;
        d.queue_submit(self.dev.queue, &[submit], vk::Fence::null())?;
        d.reset_command_buffer(prox, vk::CommandBufferResetFlags::empty())?;
        let begin = vk::CommandBufferBeginInfo {
            flags: vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT,
            ..Default::default()
        };
        d.begin_command_buffer(prox, &begin)?;
        self.full_barrier(prox);
        Ok(prox)
    }

    /// Grava a stack inteira do bloco em `cmd` (já em `begin`). `pos` é a posição absoluta
    /// do **último** token de `tokens` — é dela que saem `total_len` e o RoPE, e os shaders
    /// derivam a posição de cada token do bloco por `pos - (n_tok - 1) + t`.
    ///
    /// No prefill o bloco sai em vários submits, um a cada camada de atenção
    /// (`cortar_submit`); devolve o command buffer em que a gravação terminou, que quem
    /// chama fecha e submete com o fence.
    #[cfg_attr(
        feature = "profiling",
        tracing::instrument(skip_all, name = "gravar_cmdbuf")
    )]
    fn record_token(
        &self,
        mut cmd: vk::CommandBuffer,
        tokens: &[u32],
        pos: usize,
        x_in: Option<&[f32]>,
        modo: Modo,
    ) -> Result<vk::CommandBuffer, MatmulError> {
        let d = &self.dev.device;
        let st = self
            .state
            .as_ref()
            .expect("record_token requer state (new())");
        let c = &st.cfg;
        let n_tok = tokens.len();
        let total_len = (pos + 1) as u32;
        let (plan, barreiras) = match modo {
            Modo::Decode => (&st.plan, &st.barreiras),
            Modo::Batch if n_tok == c.n_batch => (&st.plan_batch, &st.barreiras_batch),
            Modo::Batch => st
                .planos_resto
                .iter()
                .find(|(n, _, _)| *n == n_tok)
                .map(|(_, p, b)| (p, b))
                .ok_or(MatmulError::Vulkan(vk::Result::ERROR_FEATURE_NOT_PRESENT))?,
            Modo::Verify => (&st.plan_verify, &st.barreiras_verify),
        };
        // Os dois planos são medidos: cada um tem o seu acumulador, porque as listas de
        // ops não se correspondem (`collect_prof` escolhe pelo `n_tok`).
        let prof = st.prof.as_ref();

        // Timestamp inicial (slot 0); cada op grava o seu em slot i+1.
        if let Some(pf) = prof {
            let n = (plan.len() + 1) as u32;
            // cmd em gravação; pool criado com 1024 slots >= n.
            d.cmd_reset_query_pool(cmd, pf.pool, 0, n);
            d.cmd_write_timestamp(cmd, vk::PipelineStageFlags::TOP_OF_PIPE, pf.pool, 0);
        }

        self.preparar_ple(st, tokens, pos + 1 - n_tok)?;
        self.preparar_mtp(st, tokens)?;

        let mut reserva = st.lote_cmds.iter();
        for (op_idx, op) in plan.iter().enumerate() {
            if modo == Modo::Batch
                && op_idx > 0
                && matches!(op, PlannedOp::Atencao { .. })
                && let Some(&prox) = reserva.next()
            {
                cmd = self.cortar_submit(cmd, prox)?;
            }
            // Com o perfil ligado, serializa tudo: sem barreira as ops de um mesmo grupo se
            // sobrepõem e os timestamps de fim passam a medir a soma, não cada op. O TOTAL
            // impresso fica então acima do tempo real de um token.
            if barreiras[op_idx] || prof.is_some() {
                self.full_barrier(cmd);
            }
            match op {
                PlannedOp::Embed => {
                    // Fonte: a linha de cada token do bloco (primeiro shard) ou a stream
                    // residual que veio da GPU anterior. Vai para `embd_stage` e daí para b_x.
                    let bytes = (c.largura() * n_tok * 4) as vk::DeviceSize;
                    if let (Some(entrada), None) = (&self.p2p_entrada, x_in) {
                        let off = self.offset_p2p(entrada);
                        crate::p2p::gravar_recebimento(
                            &self.dev,
                            cmd,
                            entrada,
                            st.b_x.buffer,
                            off,
                            bytes,
                        );
                    } else {
                        // Dequantiza só as linhas deste passo: uma no decode, `n_tok` no
                        // bloco de prefill. A tabela inteira em f32 custaria 5,1 GB de RAM.
                        let linhas: Option<Vec<f32>> = match (x_in, st.token_embd.as_ref()) {
                            (None, Some(te)) => te.linhas(tokens).ok().map(|v| {
                                // Os streams do Qwen4 começam todos iguais ao embedding.
                                let n_hc = c.largura() / c.n_embd;
                                if n_hc == 1 {
                                    return v;
                                }
                                v.chunks_exact(c.n_embd)
                                    .flat_map(|l| l.repeat(n_hc))
                                    .collect()
                            }),
                            _ => None,
                        };
                        if let Some(src) = x_in.or(linhas.as_deref()) {
                            // embd_stage é host-visible/coherent com `bytes`; a cópia respeita
                            // n_embd floats.
                            if let Ok(mut mapa) = d.map_memory(
                                st.embd_stage.mem,
                                0,
                                bytes,
                                vk::MemoryMapFlags::empty(),
                            ) {
                                mapa.escrever(&src[..c.largura() * n_tok]);
                                d.unmap_memory(st.embd_stage.mem);
                            }
                        }
                        let region = vk::BufferCopy {
                            src_offset: 0,
                            dst_offset: 0,
                            size: bytes,
                        };
                        // cmd em gravação; buffers vivos; offsets dentro do tamanho.
                        d.cmd_copy_buffer(cmd, st.embd_stage.buffer, st.b_x.buffer, &[region]);
                    }
                }
                PlannedOp::Copia {
                    src,
                    dst,
                    de,
                    para,
                    bytes,
                } => {
                    let region = vk::BufferCopy {
                        src_offset: *de,
                        dst_offset: *para,
                        size: *bytes,
                    };
                    // cmd em gravação; os dois buffers vivem no state, e `bytes`
                    // é o tamanho do menor deles (fixado na construção do plano).
                    d.cmd_copy_buffer(cmd, *src, *dst, &[region]);
                }
                // Só o plano da cabeça MTP a usa — ver `record_mtp`.
                PlannedOp::CopiaHidden => {}
                PlannedOp::Dispatch { .. } => {
                    self.gravar_dispatch(cmd, op, c, pos, total_len, 1, 1);
                }
                PlannedOp::Atencao { .. } => {
                    self.gravar_atencao(cmd, op, c, pos, total_len, n_tok);
                }
            }
            if let Some(pf) = prof {
                // cmd em gravação; o pool foi dimensionado com plan.len()+1 slots.
                d.cmd_write_timestamp(
                    cmd,
                    vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                    pf.pool,
                    (op_idx + 1) as u32,
                );
            }
        }

        // Fecha o último grupo de ops antes de ler o que ele escreveu.
        self.full_barrier(cmd);

        if let Some(saida) = &self.p2p_saida {
            let bytes = (c.largura() * n_tok * 4) as vk::DeviceSize;
            let off = self.offset_p2p(saida);
            crate::p2p::gravar_envio(&self.dev, cmd, st.b_x.buffer, saida, off, bytes);
            return Ok(cmd);
        }

        // Saída deste shard para o staging host-visible, no mesmo command buffer. O último
        // shard entrega logits; os demais entregam a stream residual, que segue para a
        // próxima GPU.
        // No último shard só o último token do bloco tem logits (ver `build_plan`); nos
        // demais a stream residual sai com um vetor por token.
        // No verify os dois tokens têm logits: `vocab × 2`, o do primeiro token primeiro.
        let (src, n_out) = if c.shard.is_last() {
            (
                &st.b_logits,
                if modo == Modo::Verify {
                    c.vocab * VERIFY_TOK
                } else {
                    c.vocab
                },
            )
        } else {
            (&st.b_x, c.largura() * n_tok)
        };
        let region = vk::BufferCopy {
            src_offset: 0,
            dst_offset: 0,
            size: (n_out * 4) as vk::DeviceSize,
        };
        // cmd em gravação; ambos os buffers vivem no state.
        d.cmd_copy_buffer(cmd, src.buffer, st.logits_host.buffer, &[region]);
        Ok(cmd)
    }

    /// Deixa no staging os embeddings dos tokens do passo, para `plano_enche_mtp`.
    fn preparar_mtp(&self, st: &ResidentState<'_>, tokens: &[u32]) -> Result<(), MatmulError> {
        let (Some(m), Some(te)) = (&st.mtp_qwen4, &st.token_embd) else {
            return Ok(());
        };
        let v = te
            .linhas(tokens)
            .map_err(|e| MatmulError::Modelo(e.to_string()))?;
        let d = &self.dev.device;
        let bytes = (v.len() * 4) as vk::DeviceSize;
        d.map_memory(m.emb_stage.mem, 0, bytes, vk::MemoryMapFlags::empty())?
            .escrever(&v);
        d.unmap_memory(m.emb_stage.mem);
        Ok(())
    }

    /// Grava a atenção pelo caminho que o comprimento do contexto pede.
    fn gravar_atencao(
        &self,
        cmd: vk::CommandBuffer,
        op: &PlannedOp,
        c: &Cfg,
        pos: usize,
        total_len: u32,
        n_tok: usize,
    ) {
        let d = &self.dev.device;
        match op {
            PlannedOp::Atencao {
                reduce,
                qsa: Some(qsa),
                ..
            } if total_len > QSA_ATE && qsa_ligada() => {
                self.gravar_dispatch(cmd, &qsa.score, c, pos, total_len, 1, 1);
                self.full_barrier(cmd);
                self.gravar_dispatch(cmd, &qsa.topk, c, pos, total_len, 1, 1);
                self.full_barrier(cmd);
                // A lista tem tamanho fixo: no decode e no verify, 4 fatias espalham as 16
                // cabeças pelos 60 CUs; no bloco os tokens já bastam.
                let n_split = if n_tok <= VERIFY_TOK { 4 } else { 1 };
                if let Some((ops, bits)) = &qsa.uniao {
                    d.cmd_fill_buffer(cmd, *bits, 0, vk::WHOLE_SIZE, 0);
                    for op in ops {
                        self.full_barrier(cmd);
                        self.gravar_dispatch(cmd, op, c, pos, total_len, n_split, n_split);
                    }
                } else {
                    self.gravar_dispatch(cmd, &qsa.attn, c, pos, total_len, n_split, n_split);
                }
                self.full_barrier(cmd);
                self.gravar_dispatch(cmd, reduce, c, pos, total_len, 1, n_split);
            }
            PlannedOp::Atencao {
                curto,
                split,
                reduce,
                bloco: Some(bloco),
                ..
            } => {
                // Bloco de prefill: o tile de Q divide o KV; sempre pela redução.
                let wgs = match bloco.as_ref() {
                    PlannedOp::Dispatch {
                        groups, groups_y, ..
                    } => groups * groups_y,
                    _ => 1,
                };
                let _ = (curto, split);
                let n_split = splits_do_bloco(total_len, wgs);
                self.gravar_dispatch(cmd, bloco, c, pos, total_len, n_split, n_split);
                self.full_barrier(cmd);
                self.gravar_dispatch(cmd, reduce, c, pos, total_len, 1, n_split);
            }
            PlannedOp::Atencao {
                curto,
                split,
                reduce,
                bloco: None,
                ..
            } => {
                // Contexto curto: um workgroup por cabeça, como sempre foi. Longo: o
                // KV fatiado entre `n_split` workgroups e a redução dos parciais.
                let n_split = splits_do_kv(total_len);
                if n_split <= 1 {
                    self.gravar_dispatch(cmd, curto, c, pos, total_len, 1, 1);
                } else {
                    self.gravar_dispatch(cmd, split, c, pos, total_len, n_split, n_split);
                    // A redução lê o que as fatias acabaram de escrever.
                    self.full_barrier(cmd);
                    self.gravar_dispatch(cmd, reduce, c, pos, total_len, 1, n_split);
                }
            }
            _ => {}
        }
    }

    /// Camada de n-gramas: registra os tokens do passo, calcula os hashes e deixa os vetores
    /// lidos do disco no staging. No-op fora do shard que tem a camada.
    fn preparar_ple(
        &self,
        st: &ResidentState<'_>,
        tokens: &[u32],
        pos0: usize,
    ) -> Result<(), MatmulError> {
        let (Some(p), Some(q)) = (&st.ple, &st.cfg.qwen4) else {
            return Ok(());
        };
        let mut hist = st.historico.borrow_mut();
        // Um recuo de sessão ou uma proposta rejeitada volta a posição: o que vem depois cai.
        hist.resize(pos0, q.ple.eos);
        hist.extend_from_slice(tokens);
        let v = st
            .ple_tabela
            .ok_or_else(|| MatmulError::Modelo("tabela de n-gramas não foi aberta".into()))?
            .vetores(&q.ple, &hist, pos0, tokens.len())
            .map_err(|e| MatmulError::Modelo(e.to_string()))?;
        let d = &self.dev.device;
        let bytes = (v.len() * 4) as vk::DeviceSize;
        d.map_memory(p.stage.mem, 0, bytes, vk::MemoryMapFlags::empty())?
            .escrever(&v);
        d.unmap_memory(p.stage.mem);
        Ok(())
    }

    /// Grava o plano da cabeça MTP em `cmd` (já em `begin`).
    ///
    /// `hidden_idx` é qual dos hidden do último passo alimenta a cabeça: 0 depois de um
    /// decode simples ou de um verify rejeitado, 1 depois de um verify aceito — porque aí
    /// o token de que se parte veio dos logits do **segundo** token do bloco.
    fn record_mtp(&self, cmd: vk::CommandBuffer, hidden_idx: usize) {
        let d = &self.dev.device;
        let st = self.state.as_ref().expect("record_mtp requer state");
        let c = &st.cfg;
        let Some(m) = st.cabeca() else { return };
        let pos = *m.len.borrow();
        let total_len = (pos + 1) as u32;

        for (i, op) in st.mtp_plan.iter().enumerate() {
            if st.mtp_barreiras.get(i).copied().unwrap_or(true) {
                self.full_barrier(cmd);
            }
            match op {
                PlannedOp::Dispatch { .. } => {
                    self.gravar_dispatch(cmd, op, c, pos, total_len, 1, 1);
                }
                PlannedOp::Copia {
                    src,
                    dst,
                    de,
                    para,
                    bytes,
                } => {
                    let region = vk::BufferCopy {
                        src_offset: *de,
                        dst_offset: *para,
                        size: *bytes,
                    };
                    // cmd em gravação; buffers vivos no state.
                    d.cmd_copy_buffer(cmd, *src, *dst, &[region]);
                }
                PlannedOp::CopiaHidden => {
                    // Com `HIDDEN_CABECA` a origem é o residual do próprio bloco MTP da
                    // proposta anterior (`m.b_x`, ainda intacto: o `eh_proj` só o
                    // sobrescreve depois desta cópia) — é o encadeamento n=2. Senão, um
                    // dos hidden do tronco em `st.b_x`.
                    let (src, src_offset) = if hidden_idx == llama_model::HIDDEN_CABECA {
                        (m.b_x.buffer, 0)
                    } else {
                        let off = (hidden_idx * c.largura() * 4) as vk::DeviceSize;
                        (st.b_x.buffer, off)
                    };
                    let region = vk::BufferCopy {
                        src_offset,
                        dst_offset: 0,
                        size: (c.largura() * 4) as vk::DeviceSize,
                    };
                    // `b_x` cobre `n_embd * nblk` floats e `hidden_idx` é menor
                    // que o bloco do último passo (ou o sentinel, que lê `m.b_x` em 0).
                    d.cmd_copy_buffer(cmd, src, m.b_h.buffer, &[region]);
                    if let Some(q) = &st.mtp_qwen4
                        && hidden_idx != llama_model::HIDDEN_CABECA
                    {
                        d.cmd_copy_buffer(cmd, src, q.h_prev.buffer, &[region]);
                    }
                }
                PlannedOp::Atencao { .. } => {
                    self.gravar_atencao(cmd, op, c, pos, total_len, 1);
                }
                // O plano da cabeça não faz embedding lookup.
                PlannedOp::Embed => {}
            }
        }
        self.full_barrier(cmd);
        let region = vk::BufferCopy {
            src_offset: 0,
            dst_offset: 0,
            size: (c.vocab * 4) as vk::DeviceSize,
        };
        // cmd em gravação; `logits_host` tem pelo menos `vocab` floats.
        d.cmd_copy_buffer(cmd, st.b_logits.buffer, st.logits_host.buffer, &[region]);
    }

    /// A linha de embedding de `token`, quando este shard carrega a tabela (o primeiro).
    /// A tabela fica quantizada (emprestada do GGUF), então a linha sai dequantizada aqui.
    pub fn linha_embd(&self, token: u32) -> Option<Vec<f32>> {
        let st = self.state.as_ref()?;
        st.token_embd.as_ref()?.linha(token).ok()
    }

    /// Propõe o token seguinte com a cabeça MTP residente.
    ///
    /// `emb` é a linha crua da tabela de embedding do token já amostrado (o shard que tem
    /// a tabela é o primeiro, e a cabeça mora no último — daí ela vir de fora, 20 KB por
    /// passo). `hidden_idx` escolhe qual hidden do último passo alimenta a cabeça.
    ///
    /// O contador de posições do bloco anda **um por proposta**, como a referência de CPU
    /// `MtpHead::propor`: o KV-cache da cabeça é dela, não acompanha o do modelo.
    pub fn propor_mtp(&self, emb: &[f32], hidden_idx: usize) -> Result<u32, MatmulError> {
        let st = self
            .state
            .as_ref()
            .ok_or(MatmulError::Vulkan(vk::Result::ERROR_INITIALIZATION_FAILED))?;
        let faltando = || MatmulError::Vulkan(vk::Result::ERROR_FEATURE_NOT_PRESENT);
        let m = st.cabeca().ok_or_else(faltando)?;
        if st.mtp_plan.is_empty() || emb.len() != st.cfg.n_embd {
            return Err(faltando());
        }
        if st.mtp_qwen4.is_some() && hidden_idx != llama_model::HIDDEN_CABECA {
            // No Qwen4 o cache da cabeça acompanha o do tronco (ver `plano_enche_mtp`).
            *m.len.borrow_mut() = *st.len.borrow();
        }
        // O cache da cabeça anda duas posições por passo (as duas propostas, aceitas ou
        // não) e só zera no `reset_len`: numa sessão que reaproveita o prefixo entre
        // requisições, ele enche muito antes do cache do modelo, e recusar aqui derrubava a
        // geração no meio. Cheio, recomeça do zero — o mesmo estado de logo depois do
        // primeiro prefill. Quem decide o token é o verify, então só a taxa de aceitação
        // sente, por alguns passos.
        if *m.len.borrow() >= st.cfg.ctx {
            *m.len.borrow_mut() = 0;
        }
        let d = &self.dev.device;
        let bytes = (st.cfg.n_embd * 4) as vk::DeviceSize;
        // `emb_stage` é host-visible/coherent com `n_embd` floats.
        {
            d.map_memory(m.emb_stage.mem, 0, bytes, vk::MemoryMapFlags::empty())?
                .escrever(&emb[..st.cfg.n_embd]);
            d.unmap_memory(m.emb_stage.mem);
        }

        let cmd = st.token_cmd;
        // pool com RESET_COMMAND_BUFFER; o fence do passo anterior já foi aguardado.
        d.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())?;
        let begin = vk::CommandBufferBeginInfo {
            flags: vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT,
            ..Default::default()
        };
        d.begin_command_buffer(cmd, &begin)?;
        self.record_mtp(cmd, hidden_idx);
        if let Some(p) = &self.pstate {
            p.em_uso(false);
        }
        let submit = vk::SubmitInfo {
            command_buffer_count: 1,
            p_command_buffers: &cmd,
            ..Default::default()
        };
        // cmd em gravação, fence resetado antes do submit.
        d.end_command_buffer(cmd)?;
        d.reset_fences(&[st.token_fence])?;
        d.queue_submit(self.dev.queue, &[submit], st.token_fence)?;
        self.espera_fence(st)?;
        *m.len.borrow_mut() += 1;

        // Argmax no host, sobre o mapa persistente de `logits_host`. A cabeça é greedy por
        // construção: ela propõe um candidato, e quem decide é a verificação.
        // Host-coherent, a cópia terminou (fence aguardado) e o mapa cobre `vocab`.
        let logits: &[f32] =
            bytemuck::cast_slice(&st.logits_mapa.bytes()[..st.cfg.vocab * size_of::<f32>()]);
        let mut melhor = 0usize;
        let mut valor = f32::NEG_INFINITY;
        for (i, &x) in logits.iter().enumerate() {
            if x > valor {
                valor = x;
                melhor = i;
            }
        }
        u32::try_from(melhor).map_err(|_| MatmulError::Vulkan(vk::Result::ERROR_UNKNOWN))
    }

    /// Se este shard carrega a cabeça MTP residente.
    pub fn tem_mtp(&self) -> bool {
        self.state
            .as_ref()
            .is_some_and(|st| !st.mtp_plan.is_empty())
    }

    pub(crate) fn pipe_of(&self, id: PipeId) -> &ComputePipeline {
        match id {
            PipeId::Matvec => &self.matvec,
            PipeId::MatvecQ5K => &self.matvec_q5k,
            PipeId::MatvecQ6K => &self.matvec_q6k,
            PipeId::MatvecQ4K => &self.matvec_q4k,
            PipeId::MatvecB => &self.matvec_b,
            PipeId::MatvecQ5KB => &self.matvec_q5k_b,
            PipeId::MatvecQ6KB => &self.matvec_q6k_b,
            PipeId::MatvecQ4KB => &self.matvec_q4k_b,
            PipeId::MulMmQ4K => &self.mul_mm_q4k,
            PipeId::MulMmQ5K => &self.mul_mm_q5k,
            PipeId::MulMmQ6K => &self.mul_mm_q6k,
            PipeId::MulMmQ3K => &self.mul_mm_q3k,
            PipeId::MulMmQ80 => &self.mul_mm_q80,
            PipeId::MatvecV => &self.matvec_v,
            PipeId::MatvecQ5KV => &self.matvec_q5k_v,
            PipeId::MatvecQ6KV => &self.matvec_q6k_v,
            PipeId::MatvecQ4KV => &self.matvec_q4k_v,
            PipeId::DeltaNet => &self.delta_net,
            PipeId::DnConv => &self.dn_conv,
            PipeId::DnGates => &self.dn_gates,
            PipeId::DnNorm => &self.dn_norm,
            PipeId::DnL2Qk => &self.dn_l2_qk,
            PipeId::GateQuant => &self.gate_quant,
            PipeId::QuantizeX => &self.quantize_x,
            PipeId::NormFused => &self.norm_fused,
            PipeId::NormP2 => &self.norm_p2,
            PipeId::Rope => &self.rope,
            PipeId::KvPack => &self.kv_pack,
            PipeId::Attention => &self.attention,
            PipeId::AttentionSplit => {
                self.pipe_split(self.state.as_ref().map_or(0, |st| st.cfg.head_dim))
            }
            PipeId::AttnReduce => &self.attn_reduce,
            PipeId::AtencaoBloco => &self.atencao_bloco,
            PipeId::SwigluQuant => &self.swiglu_quant,
            PipeId::Add => &self.add,
            PipeId::MatvecQ3K => &self.matvec_q3k,
            PipeId::MatvecQ3KB => &self.matvec_q3k_b,
            PipeId::MatvecQ3KV => &self.matvec_q3k_v,
            PipeId::MoeQ3K => &self.moe_q3k,
            PipeId::MoeIq3 => &self.moe_iq3,
            PipeId::MoeQ5K => &self.moe_q5k,
            PipeId::MoeQ6K => &self.moe_q6k,
            PipeId::MoeRouter => &self.moe_router,
            PipeId::MoeTopk => &self.moe_topk,
            PipeId::MoeCombine => &self.moe_combine,
            PipeId::MoeContar => &self.moe_contar,
            PipeId::MoeAgrupadoQ3K => &self.moe_agrupado_q3k,
            PipeId::MoeAgrupadoIq3 => &self.moe_agrupado_iq3,
            PipeId::MoeAgrupadoQ5K => &self.moe_agrupado_q5k,
            PipeId::MoeAgrupadoQ6K => &self.moe_agrupado_q6k,
            PipeId::MoeQ4K => &self.moe_q4k,
            PipeId::MoeIq4 => &self.moe_iq4,
            PipeId::MoeAgrupadoQ4K => &self.moe_agrupado_q4k,
            PipeId::MoeAgrupadoIq4 => &self.moe_agrupado_iq4,
            PipeId::HcNorm => &self.hc_norm,
            PipeId::HcQuant => &self.hc_quant,
            PipeId::HcLo => &self.hc_lo,
            PipeId::HcMix => &self.hc_mix,
            PipeId::PleGate => &self.ple_gate,
            PipeId::PleConv => &self.ple_conv,
            PipeId::QsaPool => &self.qsa_pool,
            PipeId::QsaScore => &self.qsa_score,
            PipeId::QsaScoreBloco => &self.qsa_score_bloco,
            PipeId::QsaTopk => &self.qsa_topk,
            PipeId::QsaAttn => &self.qsa_attn,
            PipeId::QsaAttnCache => &self.qsa_attn_cache,
            PipeId::QsaMarcar => &self.qsa_marcar,
            PipeId::QsaNumerar => &self.qsa_numerar,
            PipeId::QsaCopiar => &self.qsa_copiar,
            PipeId::MtpEh => &self.mtp_eh,
        }
    }

    /// Ajusta a dimensão Y de um dispatch já montado — o token do bloco nos shaders que
    /// batcham por `gl_WorkGroupID.y`.
    fn com_y(op: PlannedOp, y: u32) -> PlannedOp {
        match op {
            PlannedOp::Dispatch {
                pipe,
                set,
                groups,
                push,
                le,
                esc,
                bytes,
                ..
            } => PlannedOp::Dispatch {
                pipe,
                set,
                groups,
                groups_y: y,
                push,
                le,
                esc,
                // Os bindings destes dispatches já cobrem o bloco inteiro (`nbt`), então a
                // dimensão Y não multiplica os bytes lidos.
                bytes,
            },
            outra => outra,
        }
    }

    /// Monta a lista de ops de um bloco de `n_tok` tokens (ordem idêntica a `decode_step`)
    /// e pré-aloca/escreve um descriptor set por dispatch (bindings estáticos entre blocos).
    ///
    /// `n_tok == 1` é o decode. Acima disso é o prefill em batch, e cada op vira batch de
    /// um destes três jeitos:
    ///
    /// - **`COLS`** nos matvec — o peso sai da VRAM uma vez para as N ativações;
    /// - **`gl_WorkGroupID.y`** em `attention`, `rope`, `norm_fused` e `norm_p2`;
    /// - **`n × N` elementos** no que já é token-major (`quantize_x`, `swiglu_quant`,
    ///   `add`, `gate_quant`) — nada muda no shader.
    ///
    /// O que sobra são as ops com estado (`dn_conv`, `delta_net`) e as que indexam peso
    /// pela cabeça (`dn_gates`): essas viram N dispatches com os bindings deslocados,
    /// executados em ordem.
    /// Fecha um dispatch do plano: aloca e escreve o descriptor set (os bindings são fixos
    /// entre passos) e deriva de `PipeId::acessos` as faixas que `marcar_barreiras` lê.
    fn mk_op(
        &self,
        pipe: PipeId,
        binds: &[(vk::Buffer, vk::DeviceSize, vk::DeviceSize)],
        groups: u32,
        push: PushSpec,
    ) -> Result<PlannedOp, MatmulError> {
        let d = &self.dev.device;
        let set = self.alloc_set(self.pipe_of(pipe))?;
        let buf_infos: Vec<vk::DescriptorBufferInfo> = binds
            .iter()
            .map(|&(buffer, offset, range)| vk::DescriptorBufferInfo {
                buffer,
                offset,
                range,
            })
            .collect();
        let writes: Vec<vk::WriteDescriptorSet> = buf_infos
            .iter()
            .enumerate()
            .map(|(b, bi)| vk::WriteDescriptorSet {
                dst_set: set,
                dst_binding: b as u32,
                descriptor_count: 1,
                descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
                p_buffer_info: bi,
                ..Default::default()
            })
            .collect();
        // d válido; writes apontam para buf_infos vivos; set nunca em uso durante o build.
        d.update_descriptor_sets(&writes, &[]);
        let (le_idx, esc_idx) = pipe.acessos();
        let faixas = |idx: &[usize]| -> Vec<Faixa> {
            idx.iter().filter_map(|&i| binds.get(i).copied()).collect()
        };
        let le = faixas(le_idx);
        // Bytes lidos por dispatch, para a coluna `GB/s` do perfil: a soma das faixas de
        // leitura, descontando o mesmo binding ligado duas vezes (o matvec repete `xd`
        // nos bindings 2 e 4). É aproximação **por cima** — a faixa é o binding inteiro,
        // não o que o shader de fato toca —, e por isso a atenção fica de fora: ela liga
        // o KV-cache inteiro e lê só `total_len` posições, número que só existe na
        // gravação do command buffer. Nos matvec, que são 77% do token, o peso domina a
        // soma e o erro da ativação fica abaixo de 0,1%.
        let bytes = match pipe {
            PipeId::Attention | PipeId::AttentionSplit | PipeId::AttnReduce => 0,
            _ => {
                let mut vistas: Vec<Faixa> = Vec::with_capacity(le.len());
                for f in &le {
                    if !vistas.contains(f) {
                        vistas.push(*f);
                    }
                }
                vistas.iter().map(|f| f.2).sum()
            }
        };
        Ok(PlannedOp::Dispatch {
            pipe,
            set,
            groups,
            groups_y: 1,
            push,
            le,
            esc: faixas(esc_idx),
            bytes,
        })
    }

    fn build_plan(&self, modo: Modo) -> Result<Vec<PlannedOp>, MatmulError> {
        let n_tok = self.state.as_ref().map_or(1, |st| modo.n_tok(&st.cfg));
        self.build_plan_n(modo, n_tok)
    }

    /// [`Self::build_plan`] com a largura do bloco explícita — o plano do resto do prefill.
    fn build_plan_n(&self, modo: Modo, n_tok: usize) -> Result<Vec<PlannedOp>, MatmulError> {
        self.build_plan_parte(modo, n_tok, false)
    }

    /// `cabeca`: em vez das camadas do shard, o bloco MTP do Qwen4 — o prólogo dele, a camada
    /// (a última de `qw`), a mistura final própria e a projeção de vocabulário do modelo.
    fn build_plan_parte(
        &self,
        modo: Modo,
        n_tok: usize,
        cabeca: bool,
    ) -> Result<Vec<PlannedOp>, MatmulError> {
        use crate::pipeline::PushConstants;
        let st = self
            .state
            .as_ref()
            .ok_or(MatmulError::Vulkan(vk::Result::ERROR_INITIALIZATION_FAILED))?;
        let c = &st.cfg;
        let nt = u32::try_from(n_tok).unwrap_or(1);
        let mut plan = Vec::new();

        let n_push = |n: usize| -> Vec<u8> {
            #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
            #[repr(C)]
            struct P {
                n: u32,
            }
            let p = P { n: n as u32 };
            bytemuck::bytes_of(&p)[..4].to_vec()
        };
        let mv_push = |n_in: usize, n_out: usize| -> Vec<u8> {
            let p = PushConstants {
                n_in: n_in as u32,
                n_out: n_out as u32,
                row_offset: 0,
                // O bias das projeções entra por ops `Add` próprias, adiante no plano; o
                // binding 4 é preenchido só para completar o layout.
                tem_bias: 0,
            };
            bytemuck::bytes_of(&p).to_vec()
        };
        // Linhas que um workgroup do Q5_K cobre — tem de casar com as spec constants da
        // pipeline **deste plano**, senão sobram ou faltam workgroups. O bloco de prefill
        // tem geometria própria (`matvec_geom_batch`), e usar a do decode aqui deixava o
        // dispatch cobrindo uma fração das linhas: o kernel ficava mais rápido por não
        // fazer o trabalho (erro de 85% nos logits, pego pelo teste do prefill).
        let rows_q5k = {
            let (wg, rows) = if modo == Modo::Batch && n_tok > 1 {
                matvec_geom_batch()
            } else {
                matvec_geom()
            };
            (wg / 64 * rows) as usize
        };
        // Push do quantize: n_in + 2 pads (o range declarado no pipeline e de 12 bytes).
        let qx_push = |n_in: usize| -> Vec<u8> {
            let p: [u32; 3] = [n_in as u32, 0, 0];
            bytemuck::bytes_of(&p).to_vec()
        };
        let qx_groups = |n_in: usize| -> u32 { ((n_in / 32) as u32).div_ceil(64) };
        // Workgroups do passo 1 da norma: um por 256 elementos, até o teto.
        let np1_wg = ((c.n_embd as u32).div_ceil(256)).clamp(1, NORM_P1_WG);
        // Push do passo 1: dim, tem_residual.
        let np1_push = |tem_residual: bool| -> Vec<u8> {
            let mut v = Vec::with_capacity(8);
            v.extend_from_slice(&u32::try_from(c.n_embd).unwrap_or(0).to_le_bytes());
            v.extend_from_slice(&u32::from(tem_residual).to_le_bytes());
            v
        };
        // Push do passo 2: dim, eps, n_parciais.
        let np2_push = || -> Vec<u8> {
            let mut v = Vec::with_capacity(12);
            v.extend_from_slice(&u32::try_from(c.n_embd).unwrap_or(0).to_le_bytes());
            v.extend_from_slice(&c.rms_eps.to_le_bytes());
            v.extend_from_slice(&np1_wg.to_le_bytes());
            v
        };

        let mk = |pipe: PipeId,
                  binds: &[(vk::Buffer, vk::DeviceSize, vk::DeviceSize)],
                  groups: u32,
                  push: PushSpec|
         -> Result<PlannedOp, MatmulError> {
            self.mk_op(pipe, binds, groups, push)
        };

        let nb = |n: usize| (n * 4) as vk::DeviceSize;
        // Faixa de um buffer por token, cobrindo o bloco inteiro.
        let nbt = |n: usize| ((n * n_tok) * 4) as vk::DeviceSize;

        // Emite o matvec com o shader do tipo do peso. Os três tipos consomem a mesma
        // ativação int8 (`b_xq`/`b_xd`, produzida pelo dispatch QuantizeX): os sub-blocos
        // dos K-quants têm 32 elementos, exatamente o bloco de quantização do Q8_0, então
        // as escalas casam sem nenhuma conversão.
        //
        // `cols` é quantas colunas (tokens) o shader acumula contra o mesmo peso já lido:
        // `n_tok` no bloco de prefill, 1 no decode e na projeção de logits (onde só o
        // último token do bloco interessa). O número de workgroups não muda com `cols` —
        // continua sendo uma partição das linhas de saída.
        let mv_gen = |w: &QWeight,
                      dst: &Buf,
                      ativ: (&Buf, &Buf),
                      cols: usize,
                      n_in: usize,
                      n_out: usize|
         -> Result<PlannedOp, MatmulError> {
            let (xq, xd) = ativ;
            // `COLS` é specialization constant, então cada largura é um trio de pipelines
            // próprio. A escolha é pelo **modo do plano**, não por `cols`: com
            // `LLAMA_RS_BATCH=2` as larguras do prefill e do verify coincidem mas as
            // geometrias não, e usar a pipeline errada faz o dispatch cobrir uma fração
            // das linhas de saída — em silêncio.
            let largura = match modo {
                _ if cols <= 1 => Modo::Decode,
                Modo::Verify if cols <= VERIFY_TOK => Modo::Verify,
                _ => Modo::Batch,
            };
            // A ativação é lida uma vez para todas as linhas do wave; quantas linhas cada
            // workgroup cobre sai de `matvec_geom` (Q5_K/Q4_K) ou da geometria fixa dos
            // shaders Q8_0 e Q6_K. O GEMM, quando ligado, só entra no bloco de prefill
            // (modo Batch) e cobre `BM` linhas por workgroup — o verify fica no matvec.
            let usa_gemm = matches!(largura, Modo::Batch) && gemm_para(cols, w.ty);
            if matches!(largura, Modo::Batch) && !usa_gemm && cols > MATVEC_COLS_MAX {
                eprintln!(
                    "[plano] bloco de prefill de {cols} exige GEMM, e {:?} não tem: use \
                     LLAMA_RS_BATCH=32 com este modelo",
                    w.ty
                );
                return Err(MatmulError::Vulkan(vk::Result::ERROR_FEATURE_NOT_PRESENT));
            }
            let (pipe, rows_por_wg) = if usa_gemm {
                let gemm = match w.ty {
                    gguf::GgmlType::Q5_K => PipeId::MulMmQ5K,
                    gguf::GgmlType::Q6_K => PipeId::MulMmQ6K,
                    gguf::GgmlType::Q3_K => PipeId::MulMmQ3K,
                    gguf::GgmlType::Q8_0 => PipeId::MulMmQ80,
                    _ => PipeId::MulMmQ4K,
                };
                (gemm, GEMM_LINHAS_POR_WG as usize)
            } else {
                match w.ty {
                    gguf::GgmlType::Q8_0 => (
                        match largura {
                            Modo::Decode => PipeId::Matvec,
                            Modo::Batch => PipeId::MatvecB,
                            Modo::Verify => PipeId::MatvecV,
                        },
                        MATVEC_NUM_ROWS as usize,
                    ),
                    gguf::GgmlType::Q5_K => (
                        match largura {
                            Modo::Decode => PipeId::MatvecQ5K,
                            Modo::Batch => PipeId::MatvecQ5KB,
                            Modo::Verify => PipeId::MatvecQ5KV,
                        },
                        rows_q5k,
                    ),
                    gguf::GgmlType::Q4_K => (
                        match largura {
                            Modo::Decode => PipeId::MatvecQ4K,
                            Modo::Batch => PipeId::MatvecQ4KB,
                            Modo::Verify => PipeId::MatvecQ4KV,
                        },
                        rows_q5k,
                    ),
                    gguf::GgmlType::Q3_K => (
                        match largura {
                            Modo::Decode => PipeId::MatvecQ3K,
                            Modo::Batch => PipeId::MatvecQ3KB,
                            Modo::Verify => PipeId::MatvecQ3KV,
                        },
                        rows_q5k,
                    ),
                    gguf::GgmlType::Q6_K => (
                        match largura {
                            Modo::Decode => PipeId::MatvecQ6K,
                            Modo::Batch => PipeId::MatvecQ6KB,
                            Modo::Verify => PipeId::MatvecQ6KV,
                        },
                        8,
                    ),
                    outro => {
                        eprintln!("[plano] {outro:?} não tem matvec denso na GPU");
                        return Err(MatmulError::Vulkan(vk::Result::ERROR_FEATURE_NOT_PRESENT));
                    }
                }
            };
            let mut op = mk(
                pipe,
                &[
                    (w.gpu.buffer, 0, w.gpu.size_bytes),
                    (xq.buffer, 0, xq.size),
                    (xd.buffer, 0, xd.size),
                    (dst.buffer, 0, nb(n_out * cols)),
                    // Binding 4 = bias; sem bias fundido no matvec, repete `xd` (já lido no
                    // binding 2, então `marcar_barreiras` enxerga a mesma faixa).
                    (xd.buffer, 0, xd.size),
                ],
                u32::try_from(n_out.div_ceil(rows_por_wg)).unwrap_or(u32::MAX),
                PushSpec::Static(mv_push(n_in, n_out)),
            )?;
            // O GEMM fatia blocos maiores que 32 em tiles de 32 colunas (`mul_mm.comp`).
            if usa_gemm && let PlannedOp::Dispatch { groups_y, .. } = &mut op {
                *groups_y = u32::try_from(cols.div_ceil(32)).unwrap_or(1);
            }
            Ok(op)
        };

        let mv =
            |w: &QWeight, dst: &Buf, n_in: usize, n_out: usize| -> Result<PlannedOp, MatmulError> {
                mv_gen(w, dst, (&st.b_xq, &st.b_xd), n_tok, n_in, n_out)
            };

        // Como `mv`, mas com a ativação vinda de buffers escolhidos pelo chamador.
        let mv_com = |w: &QWeight,
                      dst: &Buf,
                      ativ: (&Buf, &Buf),
                      n_in: usize,
                      n_out: usize|
         -> Result<PlannedOp, MatmulError> {
            mv_gen(w, dst, ativ, n_tok, n_in, n_out)
        };

        // As duas ops da norma, em sequência: `r` é o residual a somar (ignorado quando
        // `tem_residual` é falso) e `w` o peso da norma.
        // Os dois passos batcham pela dimensão Y: um workgroup por (fatia, token).
        let norma = |r: &Buf, w: &Buf, tem_residual: bool| -> Result<[PlannedOp; 2], MatmulError> {
            Ok([
                Self::com_y(
                    mk(
                        PipeId::NormFused,
                        &[
                            (st.b_x.buffer, 0, nbt(c.n_embd)),
                            (r.buffer, 0, nbt(c.n_embd)),
                            (st.b_parciais.buffer, 0, st.b_parciais.size),
                        ],
                        np1_wg,
                        PushSpec::Static(np1_push(tem_residual)),
                    )?,
                    nt,
                ),
                Self::com_y(
                    mk(
                        PipeId::NormP2,
                        &[
                            (st.b_x.buffer, 0, nbt(c.n_embd)),
                            (w.buffer, 0, w.size),
                            (st.b_parciais.buffer, 0, st.b_parciais.size),
                            (st.b_normed.buffer, 0, nbt(c.n_embd)),
                            (st.b_xq.buffer, 0, st.b_xq.size),
                            (st.b_xd.buffer, 0, st.b_xd.size),
                        ],
                        qx_groups(c.n_embd),
                        PushSpec::Static(np2_push()),
                    )?,
                    nt,
                ),
            ])
        };

        // Presente em todos os shards: no primeiro copia a linha do token da tabela de
        // embedding; nos demais copia a stream residual vinda da GPU anterior. Nos dois
        // casos o host escreve em `embd_stage` e a cópia entra no command buffer do token.
        let bloco_mtp = st.mtp_qwen4.as_ref().filter(|_| cabeca);
        if let Some(m) = bloco_mtp {
            plan.push(PlannedOp::CopiaHidden);
            plan.push(PlannedOp::copia(&m.emb_stage, &m.b_emb, nb(c.n_embd)));
            plan.extend(self.prologo_mtp(st, m, 1, &mv_gen)?);
        } else {
            plan.push(PlannedOp::Embed);
        }

        // Diagnóstico: `LLAMA_RS_STOP_LAYER=N` executa só as N primeiras camadas do
        // shard. Com N=0 o token sai do embedding direto para a projeção final, o que dá
        // uma linha de base para saber se as camadas estão de fato contribuindo.
        let parar_em: Option<usize> = std::env::var("LLAMA_RS_STOP_LAYER")
            .ok()
            .and_then(|v| v.parse().ok());
        // Com `LLAMA_RS_STOP_LAYER=0` nenhuma camada roda, e aí não há residual do FFN a
        // somar: `b_ffn` guarda o que sobrou do token anterior.
        let rodou_camada = c.n_layer > 0 && parar_em != Some(0);
        // Slot no KV-cache de cada camada: as delta-net não têm nenhum.
        let (slot_kv, _) = slots_kv(
            st.qw
                .iter()
                .map(|l| !matches!(l.mixer, MixerQ::Delta { .. })),
        );
        let camadas = if cabeca {
            c.n_layer..c.n_layer + 1
        } else {
            0..c.n_layer
        };
        for l in camadas {
            if !cabeca && parar_em.is_some_and(|n| l >= n) {
                break;
            }
            let lq = &st.qw[l];
            let la = &st.aux[l];

            // Norma de entrada da camada. Ela **absorve o residual do FFN da camada
            // anterior** (`b_ffn`), que antes era um `Add` próprio no fim do laço: com
            // `l == 0` não há o que somar, porque `b_x` acabou de vir do embedding (ou da
            // GPU anterior, nos shards seguintes).
            let residual = (l > 0 && !cabeca).then_some(&st.b_ffn);
            if let Some([hc, _]) = &lq.hc {
                let camada = c.shard.first_layer + l;
                let ple = st.ple.as_ref().zip(c.qwen4.as_ref());
                match ple.filter(|(_, q)| q.ple.camada == camada) {
                    // A camada de n-gramas soma direto na stream: o residual entra antes.
                    Some((p, q)) => {
                        if let Some(r) = residual {
                            plan.push(self.op_hc_norm(st, Some(r), n_tok)?);
                        }
                        plan.extend(self.plano_ple(st, p, q, n_tok, modo)?);
                        plan.extend(self.plano_hc(st, hc, &la.attn_norm, None, n_tok, &mv_com)?);
                    }
                    None => {
                        plan.extend(self.plano_hc(
                            st,
                            hc,
                            &la.attn_norm,
                            residual,
                            n_tok,
                            &mv_com,
                        )?);
                    }
                }
            } else {
                plan.extend(norma(&st.b_ffn, &la.attn_norm, l > 0)?);
            }
            // Camada de atenção linear (qwen35): caminho próprio, que troca o KV-cache
            // por estado recorrente. Os dois caminhos deixam o resultado em `b_proj`, e o
            // fecho da camada (residual + norma + FFN) é comum.
            let eh_delta = matches!(&lq.mixer, MixerQ::Delta { .. });
            if let MixerQ::Delta {
                attn_qkv,
                attn_gate,
                ssm_out,
            } = &lq.mixer
            {
                let pesos = (attn_qkv, attn_gate, ssm_out);
                if modo == Modo::Verify {
                    Self::plano_delta_verify(&mut plan, st, la, c, pesos, &mk, &mv, &mv_com)?;
                } else {
                    Self::plano_delta(&mut plan, st, la, c, n_tok, pesos, &mk, &mv, &mv_com)?;
                }
            }
            if !eh_delta {
                let (w_q, w_k, w_v, w_o) = match &lq.mixer {
                    MixerQ::Attn {
                        attn_q,
                        attn_k,
                        attn_v,
                        attn_output,
                    } => (attn_q, attn_k, attn_v, attn_output),
                    MixerQ::Delta { .. } => unreachable!("tratado acima"),
                };
                // No qwen35 a projeção de Q sai com query e gate por cabeça (2 × head_dim),
                // e o conjunto de cabeças (head_dim × n_head) não é n_embd.
                let hib = c.delta_net.is_some();
                let attn_dim = if hib { c.head_dim * c.n_head } else { c.n_embd };
                let q_out = if hib { attn_dim * 2 } else { c.n_embd };
                if let Some(i) = &la.indexer {
                    plan.extend(self.plano_indexer(st, i, n_tok)?);
                }
                plan.push(mv(w_q, &st.b_q, c.n_embd, q_out)?);
                plan.push(mv(w_k, &st.b_k, c.n_embd, c.kv_dim)?);
                plan.push(mv(w_v, &st.b_v, c.n_embd, c.kv_dim)?);
                // QK-norm: RMSNorm por cabeça, in-place. No Q as cabeças estão espaçadas de
                // 2 × head_dim porque o gate mora ao lado da query.
                if let (Some(qn), Some(kn)) = (&la.q_norm, &la.k_norm) {
                    let push_qk = |n_heads: u32, stride: u32| {
                        let mut v = Vec::with_capacity(20);
                        v.extend_from_slice(&u32::try_from(c.head_dim).unwrap_or(0).to_le_bytes());
                        v.extend_from_slice(&n_heads.to_le_bytes());
                        v.extend_from_slice(&2u32.to_le_bytes()); // modo QK-norm
                        v.extend_from_slice(&c.rms_eps.to_le_bytes());
                        v.extend_from_slice(&stride.to_le_bytes());
                        v
                    };
                    // O `dn_norm` indexa a cabeça por `h * stride`, e as cabeças dos N
                    // tokens são contíguas nesse mesmo passo — então o batch é só
                    // multiplicar a contagem de cabeças, sem tocar no shader.
                    let heads_q = c.n_head * n_tok;
                    let heads_k = c.n_head_kv * n_tok;
                    plan.push(mk(
                        PipeId::DnNorm,
                        &[
                            (st.b_q.buffer, 0, nbt(q_out)),
                            (qn.buffer, 0, qn.size),
                            (st.b_q.buffer, 0, nbt(q_out)),
                            (st.b_q.buffer, 0, nbt(q_out)),
                        ],
                        u32::try_from(heads_q).unwrap_or(u32::MAX),
                        PushSpec::Static(push_qk(
                            u32::try_from(heads_q).unwrap_or(u32::MAX),
                            u32::try_from(c.head_dim * 2).unwrap_or(u32::MAX),
                        )),
                    )?);
                    plan.push(mk(
                        PipeId::DnNorm,
                        &[
                            (st.b_k.buffer, 0, nbt(c.kv_dim)),
                            (kn.buffer, 0, kn.size),
                            (st.b_k.buffer, 0, nbt(c.kv_dim)),
                            (st.b_k.buffer, 0, nbt(c.kv_dim)),
                        ],
                        u32::try_from(heads_k).unwrap_or(u32::MAX),
                        PushSpec::Static(push_qk(
                            u32::try_from(heads_k).unwrap_or(u32::MAX),
                            u32::try_from(c.head_dim).unwrap_or(u32::MAX),
                        )),
                    )?);
                }
                // O bias é o mesmo vetor para todos os tokens, e o `add` não sabe repetir
                // a fonte — então é um dispatch por token, com o destino deslocado.
                for (bias, dim, dst) in [
                    (&la.q_bias, c.n_embd, &st.b_q),
                    (&la.k_bias, c.kv_dim, &st.b_k),
                    (&la.v_bias, c.kv_dim, &st.b_v),
                ] {
                    let Some(b) = bias else { continue };
                    for t in 0..n_tok {
                        plan.push(mk(
                            PipeId::Add,
                            &[(dst.buffer, nb(t * dim), nb(dim)), (b.buffer, 0, b.size)],
                            Self::groups_for(dim),
                            PushSpec::Static(n_push(dim)),
                        )?);
                    }
                }
                // RoPE e atenção batcham pela dimensão Y: cada token do bloco tem a sua
                // posição (`pos - (n_tok-1) + t`) e a sua máscara causal.
                plan.push(Self::com_y(
                    mk(
                        PipeId::Rope,
                        &[
                            (st.b_q.buffer, 0, nbt(q_out)),
                            (st.freq_buf.buffer, 0, st.freq_buf.size),
                        ],
                        Self::groups_for(c.n_head * (c.rope_dim / 2)),
                        PushSpec::Rope {
                            n_head: c.n_head as u32,
                            stride: if hib {
                                (c.head_dim * 2) as u32
                            } else {
                                c.head_dim as u32
                            },
                        },
                    )?,
                    nt,
                ));
                let slot = slot_kv.get(l).copied().flatten().unwrap_or(0);
                let (kc, vc) = (&st.kcache[slot], &st.vcache[slot]);
                plan.push(Self::com_y(
                    mk(
                        PipeId::Rope,
                        &[
                            (st.b_k.buffer, 0, nbt(c.kv_dim)),
                            (st.freq_buf.buffer, 0, st.freq_buf.size),
                        ],
                        Self::groups_for(c.n_head_kv * (c.rope_dim / 2)),
                        PushSpec::Rope {
                            n_head: c.n_head_kv as u32,
                            stride: c.head_dim as u32,
                        },
                    )?,
                    nt,
                ));
                // K e V do bloco entram no cache convertidos para f16 empacotado — um
                // dispatch cobre os `n_tok` tokens (posições consecutivas, token-major).
                plan.push(mk(
                    PipeId::KvPack,
                    &[
                        (st.b_k.buffer, 0, nbt(c.kv_dim)),
                        (st.b_v.buffer, 0, nbt(c.kv_dim)),
                        (kc.buffer, 0, kc.size),
                        (vc.buffer, 0, vc.size),
                    ],
                    Self::groups_for(c.kv_dim * n_tok / 2),
                    PushSpec::KvPack { slot: 0, n_tok: nt },
                )?);
                // Os dois caminhos da atenção ficam prontos; a gravação escolhe pelo
                // comprimento do KV (ver `splits_do_kv`).
                let attn_bind = [
                    (st.b_q.buffer, 0, nbt(q_out)),
                    (kc.buffer, 0, kc.size),
                    (vc.buffer, 0, vc.size),
                    (st.b_attn.buffer, 0, nbt(attn_dim)),
                ];
                let curto = Self::com_y(
                    mk(
                        PipeId::Attention,
                        &attn_bind,
                        c.n_head as u32,
                        PushSpec::Attention { kv_layer_off: 0 },
                    )?,
                    nt,
                );
                let split = Self::com_y(
                    mk(
                        PipeId::AttentionSplit,
                        &[
                            (st.b_q.buffer, 0, nbt(q_out)),
                            (kc.buffer, 0, kc.size),
                            (vc.buffer, 0, vc.size),
                            (st.b_attn_split.buffer, 0, st.b_attn_split.size),
                        ],
                        c.n_head as u32,
                        PushSpec::Attention { kv_layer_off: 0 },
                    )?,
                    nt,
                );
                let reduce = Self::com_y(
                    mk(
                        PipeId::AttnReduce,
                        &[
                            (st.b_attn_split.buffer, 0, st.b_attn_split.size),
                            (st.b_attn.buffer, 0, nbt(attn_dim)),
                        ],
                        c.n_head as u32,
                        PushSpec::AttnReduce,
                    )?,
                    nt,
                );
                let bloco = match atencao_bloco_serve(c.head_dim, c.n_head, c.n_head_kv, n_tok) {
                    Some(tt) if modo == Modo::Batch => {
                        let mut op = mk(
                            PipeId::AtencaoBloco,
                            &[
                                (st.b_q.buffer, 0, nbt(q_out)),
                                (kc.buffer, 0, kc.size),
                                (vc.buffer, 0, vc.size),
                                (st.b_attn_split.buffer, 0, st.b_attn_split.size),
                            ],
                            c.n_head_kv as u32,
                            PushSpec::Attention { kv_layer_off: 0 },
                        )?;
                        if let PlannedOp::Dispatch { groups_y, .. } = &mut op {
                            *groups_y = u32::try_from(n_tok / tt).unwrap_or(1);
                        }
                        Some(Box::new(op))
                    }
                    _ => None,
                };
                let atencao_lista = |pipe: PipeId, (ck, cv, vaga): (&Buf, &Buf, &Buf)| {
                    let sel = st.qsa.as_ref().map_or(&st.b_q, |q| &q.sel);
                    let op = mk(
                        pipe,
                        &[
                            (st.b_q.buffer, 0, nbt(q_out)),
                            (kc.buffer, 0, kc.size),
                            (vc.buffer, 0, vc.size),
                            (st.b_attn_split.buffer, 0, st.b_attn_split.size),
                            (sel.buffer, 0, sel.size),
                            (ck.buffer, 0, ck.size),
                            (cv.buffer, 0, cv.size),
                            (vaga.buffer, 0, vaga.size),
                        ],
                        c.n_head as u32,
                        PushSpec::Attention { kv_layer_off: 0 },
                    )?;
                    Ok::<_, MatmulError>(Self::com_y(op, nt))
                };
                let qsa = match (&la.indexer, &st.qsa) {
                    (Some(i), Some(b)) => {
                        // Com poucos tokens a versão do bloco deixaria quase todas as lanes à toa.
                        let (score, tokens_por_wg) = if n_tok > VERIFY_TOK {
                            (PipeId::QsaScoreBloco, 16)
                        } else {
                            (PipeId::QsaScore, 8)
                        };
                        Some(Box::new(Qsa {
                            score: Self::com_y(
                                mk(
                                    score,
                                    &[
                                        (b.q.buffer, 0, b.q.size),
                                        (i.chaves.buffer, 0, i.chaves.size),
                                        (b.nota.buffer, 0, b.nota.size),
                                    ],
                                    1, // sai de `total_len`, na gravação
                                    PushSpec::Qsa { n_tok: nt },
                                )?,
                                nt.div_ceil(tokens_por_wg),
                            ),
                            topk: mk(
                                PipeId::QsaTopk,
                                &[
                                    (b.nota.buffer, 0, b.nota.size),
                                    (b.sel.buffer, 0, b.sel.size),
                                ],
                                nt,
                                PushSpec::Qsa { n_tok: nt },
                            )?,
                            attn: atencao_lista(PipeId::QsaAttn, (kc, vc, &b.sel))?,
                            uniao: match &b.uniao {
                                Some(u) if modo == Modo::Batch && slot >= st.kv_na_vram => {
                                    let passo = |pipe: PipeId, grupos: usize| {
                                        mk(
                                            pipe,
                                            &[
                                                (b.sel.buffer, 0, b.sel.size),
                                                (u.bits.buffer, 0, u.bits.size),
                                                (u.vaga.buffer, 0, u.vaga.size),
                                                (u.lista.buffer, 0, u.lista.size),
                                                (kc.buffer, 0, kc.size),
                                                (vc.buffer, 0, vc.size),
                                                (u.k.buffer, 0, u.k.size),
                                                (u.v.buffer, 0, u.v.size),
                                            ],
                                            u32::try_from(grupos).unwrap_or(u32::MAX),
                                            PushSpec::Qsa { n_tok: nt },
                                        )
                                    };
                                    Some((
                                        [
                                            passo(PipeId::QsaMarcar, n_tok)?,
                                            passo(PipeId::QsaNumerar, 1)?,
                                            passo(PipeId::QsaCopiar, qsa_vagas(c.ctx).div_ceil(2))?,
                                            atencao_lista(
                                                PipeId::QsaAttnCache,
                                                (&u.k, &u.v, &u.vaga),
                                            )?,
                                        ],
                                        u.bits.buffer,
                                    ))
                                }
                                _ => None,
                            },
                        }))
                    }
                    _ => None,
                };
                plan.push(PlannedOp::Atencao {
                    curto: Box::new(curto),
                    split: Box::new(split),
                    reduce: Box::new(reduce),
                    bloco,
                    qsa,
                });
                if !hib {
                    plan.push(mk(
                        PipeId::QuantizeX,
                        &[
                            (st.b_attn.buffer, 0, nbt(c.n_embd)),
                            (st.b_xq.buffer, 0, st.b_xq.size),
                            (st.b_xd.buffer, 0, st.b_xd.size),
                        ],
                        qx_groups(c.n_embd * n_tok),
                        PushSpec::Static(qx_push(c.n_embd * n_tok)),
                    )?);
                }
                if hib {
                    // Portão do qwen35: a saída da atenção passa por sigmoid(gate), com o
                    // gate vindo da segunda metade da própria projeção de Q — e sai daqui já
                    // quantizada para o matvec de saída, numa passada só (`gate_quant`).
                    // O portão escrevia `b_attn` inteiro e o `quantize_x` relia o mesmo
                    // buffer logo em seguida, com barreira no meio.
                    let mut pg = Vec::with_capacity(8);
                    pg.extend_from_slice(
                        &u32::try_from(attn_dim * n_tok).unwrap_or(0).to_le_bytes(),
                    );
                    pg.extend_from_slice(&u32::try_from(c.head_dim).unwrap_or(0).to_le_bytes());
                    // `gate_quant` já é token-major: com `n = attn_dim × n_tok` o `h` do
                    // shader avança sozinho para `t * n_head + hh`, que é o layout de `b_q`.
                    plan.push(mk(
                        PipeId::GateQuant,
                        &[
                            (st.b_attn.buffer, 0, nbt(attn_dim)),
                            (st.b_q.buffer, 0, nbt(q_out)),
                            (st.b_xq.buffer, 0, st.b_xq.size),
                            (st.b_xd.buffer, 0, st.b_xd.size),
                        ],
                        qx_groups(attn_dim * n_tok),
                        PushSpec::Static(pg),
                    )?);
                }
                plan.push(mv(w_o, &st.b_proj, attn_dim, c.n_embd)?);
            }
            // Norma do FFN, absorvendo o residual do mixer (`b_proj`).
            if let Some([_, hc]) = &lq.hc {
                plan.extend(self.plano_hc(
                    st,
                    hc,
                    &la.ffn_norm,
                    Some(&st.b_proj),
                    n_tok,
                    &mv_com,
                )?);
            } else {
                plan.extend(norma(&st.b_proj, &la.ffn_norm, true)?);
            }
            plan.push(mv(&lq.ffn_gate, &st.b_gate, c.n_embd, c.n_ff)?);
            plan.push(mv(&lq.ffn_up, &st.b_up, c.n_embd, c.n_ff)?);
            // Os experts do MoE leem a mesma entrada int8 do compartilhado (`b_xq`/`b_xd`),
            // então entram **antes** do SwiGLU abaixo, que sobrescreve esses buffers. Só a
            // soma final (`combine`) espera o `ffn_down` do compartilhado.
            let moe = match (&lq.moe, &c.moe, &st.moe, &la.roteador) {
                (Some(mq), Some(mc), Some(mb), Some(rot)) => {
                    let (ops, combine) = self.plano_moe(st, mq, mc, mb, rot, n_tok)?;
                    plan.extend(ops);
                    Some(combine)
                }
                _ => None,
            };
            // silu(gate) * up já saindo quantizado para o `ffn_down`: eram dois dispatches
            // em todas as camadas, com o swiglu escrevendo `b_act` inteiro e o quantize
            // relendo o mesmo buffer logo depois.
            plan.push(mk(
                PipeId::SwigluQuant,
                &[
                    (st.b_gate.buffer, 0, nbt(c.n_ff)),
                    (st.b_up.buffer, 0, nbt(c.n_ff)),
                    (st.b_act.buffer, 0, nbt(c.n_ff)),
                    (st.b_xq.buffer, 0, st.b_xq.size),
                    (st.b_xd.buffer, 0, st.b_xd.size),
                ],
                qx_groups(c.n_ff * n_tok),
                PushSpec::Static(n_push(c.n_ff * n_tok)),
            )?);
            plan.push(mv(&lq.ffn_down, &st.b_ffn, c.n_ff, c.n_embd)?);
            plan.extend(moe);
            // Sem `Add` aqui: o residual do FFN é somado pela norma da camada seguinte, ou
            // pela norma final logo abaixo.
        }

        if c.shard.is_last() {
            let enche = || match (&st.mtp_qwen4, cabeca) {
                (Some(m), false) => self.plano_enche_mtp(st, m, n_tok, modo, &mv_gen, &mv_com),
                _ => Ok(Vec::new()),
            };
            let saida = st
                .output_w
                .as_ref()
                .ok_or(MatmulError::Vulkan(vk::Result::ERROR_INITIALIZATION_FAILED))?;
            // Norma final, absorvendo o residual do FFN da última camada.
            if let Some(m) = bloco_mtp {
                let r = Some(&st.b_ffn);
                plan.extend(self.plano_hc(st, &m.hc_final, &m.norma_final, r, n_tok, &mv_com)?);
            } else if let Some(hc) = &st.hc_final {
                let residual = rodou_camada.then_some(&st.b_ffn);
                plan.extend(self.plano_hc(
                    st,
                    hc,
                    &st.output_norm_buf,
                    residual,
                    n_tok,
                    &mv_com,
                )?);
            } else {
                plan.extend(norma(&st.b_ffn, &st.output_norm_buf, rodou_camada)?);
            }
            // A projeção de logits é o maior matvec do modelo (vocab × n_embd), e no
            // prefill só o **último** token do bloco tem logits que interessam: os outros
            // já estão no KV-cache. Então requantiza esse token no início de `b_xq`/`b_xd`
            // e roda a projeção com COLS=1 — vocab × (n_tok-1) linhas de saída a menos.
            //
            // O verify é o oposto: precisa dos logits dos **dois** tokens (do primeiro sai
            // a decisão de aceitar, do segundo o token seguinte). E não precisa
            // requantizar nada — o `norm_p2` já deixou os dois em `b_xq`/`b_xd` no layout
            // que o matvec de COLS=2 lê (`t * n_blk + b`). O custo é uma leitura do peso
            // Q6_K de 0,63 GB para as duas colunas, não duas leituras.
            if modo == Modo::Verify {
                plan.push(mv_gen(
                    saida,
                    &st.b_logits,
                    (&st.b_xq, &st.b_xd),
                    VERIFY_TOK,
                    c.n_embd,
                    c.vocab,
                )?);
                plan.extend(enche()?);
                return Ok(plan);
            }
            if n_tok > 1 {
                plan.push(mk(
                    PipeId::QuantizeX,
                    &[
                        (st.b_normed.buffer, nb((n_tok - 1) * c.n_embd), nb(c.n_embd)),
                        (st.b_xq.buffer, 0, st.b_xq.size),
                        (st.b_xd.buffer, 0, st.b_xd.size),
                    ],
                    qx_groups(c.n_embd),
                    PushSpec::Static(qx_push(c.n_embd)),
                )?);
            }
            plan.push(mv_gen(
                saida,
                &st.b_logits,
                (&st.b_xq, &st.b_xd),
                1,
                c.n_embd,
                c.vocab,
            )?);
            plan.extend(enche()?);
        } else if rodou_camada {
            // Shard intermediário: a stream residual que segue para a próxima GPU precisa
            // do último residual, e aqui não há norma para absorvê-lo.
            if c.qwen4.is_some() {
                plan.push(self.op_hc_norm(st, Some(&st.b_ffn), n_tok)?);
                return Ok(plan);
            }
            plan.push(mk(
                PipeId::Add,
                &[
                    (st.b_x.buffer, 0, nbt(c.n_embd)),
                    (st.b_ffn.buffer, 0, nbt(c.n_embd)),
                ],
                Self::groups_for(c.n_embd * n_tok),
                PushSpec::Static(n_push(c.n_embd * n_tok)),
            )?);
        }

        Ok(plan)
    }

    /// Indexer da atenção esparsa: a query do passo e as chaves dos blocos que ele completa.
    /// Roda também enquanto a atenção é densa — as chaves têm de existir quando ela trocar.
    fn plano_indexer(
        &self,
        st: &ResidentState<'_>,
        i: &IndexerBufs,
        n_tok: usize,
    ) -> Result<Vec<PlannedOp>, MatmulError> {
        let c = &st.cfg;
        let (q, b) = c
            .qwen4
            .as_ref()
            .map(|q| &q.indexer)
            .zip(st.qsa.as_ref())
            .ok_or(MatmulError::Vulkan(vk::Result::ERROR_FEATURE_NOT_PRESENT))?;
        let nt = u32::try_from(n_tok).unwrap_or(1);
        let nbt = |n: usize| (n * n_tok * 4) as vk::DeviceSize;
        let proj = |peso: &Buf, dst: &Buf, n_out: usize| -> Result<PlannedOp, MatmulError> {
            let op = self.mk_op(
                PipeId::MoeRouter,
                &[
                    (peso.buffer, 0, peso.size),
                    (st.b_normed.buffer, 0, nbt(c.n_embd)),
                    (dst.buffer, 0, nbt(n_out)),
                ],
                u32::try_from(n_out.div_ceil(4)).unwrap_or(u32::MAX),
                push_u32(&[c.n_embd, n_out, n_tok]),
            )?;
            Ok(Self::com_y(op, nt.div_ceil(8)))
        };
        let pool = |modo: u32, grupos: usize| {
            self.mk_op(
                PipeId::QsaPool,
                &[
                    (b.k.buffer, 0, nbt(q.dim)),
                    (i.anel.buffer, 0, i.anel.size),
                    (i.k_norm.buffer, 0, i.k_norm.size),
                    (st.freq_buf.buffer, 0, st.freq_buf.size),
                    (i.chaves.buffer, 0, i.chaves.size),
                ],
                u32::try_from(grupos).unwrap_or(1),
                PushSpec::QsaPool { n_tok: nt, modo },
            )
        };
        let q_dim = q.n_head * q.dim;
        let mut push_norma = Vec::with_capacity(20);
        for v in [q.dim, q.n_head * n_tok, 2] {
            push_norma.extend_from_slice(&u32::try_from(v).unwrap_or(u32::MAX).to_le_bytes());
        }
        push_norma.extend_from_slice(&c.rms_eps.to_le_bytes());
        push_norma.extend_from_slice(&u32::try_from(q.dim).unwrap_or(0).to_le_bytes());
        Ok(vec![
            proj(&i.k_proj, &b.k, q.dim)?,
            proj(&i.q_proj, &b.q, q_dim)?,
            self.mk_op(
                PipeId::DnNorm,
                &[
                    (b.q.buffer, 0, nbt(q_dim)),
                    (i.q_norm.buffer, 0, i.q_norm.size),
                    (b.q.buffer, 0, nbt(q_dim)),
                    (b.q.buffer, 0, nbt(q_dim)),
                ],
                u32::try_from(q.n_head * n_tok).unwrap_or(u32::MAX),
                PushSpec::Static(push_norma),
            )?,
            Self::com_y(
                self.mk_op(
                    PipeId::Rope,
                    &[
                        (b.q.buffer, 0, nbt(q_dim)),
                        (st.freq_buf.buffer, 0, st.freq_buf.size),
                    ],
                    Self::groups_for(q.n_head * (c.rope_dim / 2)),
                    PushSpec::Rope {
                        n_head: q.n_head as u32,
                        stride: q.dim as u32,
                    },
                )?,
                nt,
            ),
            // Um bloco a mais que `n_tok / 4`: o passo pode começar no meio de um.
            pool(0, n_tok / QSA_POOL + 1)?,
            pool(1, QSA_POOL)?,
        ])
    }

    /// Entrada do bloco MTP do Qwen4 para `n_tok` tokens: de `b_emb` e `b_h` até a stream
    /// residual do bloco em `b_x`. A `hnorm` é uma norma só sobre a stream inteira.
    fn prologo_mtp(
        &self,
        st: &ResidentState<'_>,
        m: &MtpQwen4,
        n_tok: usize,
        mv_gen: &MkMatvecCols<'_>,
    ) -> Result<Vec<PlannedOp>, MatmulError> {
        let c = &st.cfg;
        let n_hc = c.qwen4.as_ref().map_or(1, |q| q.n_hc);
        let norma = |x: &Buf, w: &Buf, dst: &Buf, dim: usize| {
            let mut v = Vec::with_capacity(20);
            for n in [dim, n_tok, 2] {
                v.extend_from_slice(&u32::try_from(n).unwrap_or(u32::MAX).to_le_bytes());
            }
            v.extend_from_slice(&c.rms_eps.to_le_bytes());
            v.extend_from_slice(&u32::try_from(dim).unwrap_or(u32::MAX).to_le_bytes());
            let bytes = (dim * n_tok * 4) as vk::DeviceSize;
            let binds = [
                (x.buffer, 0, bytes),
                (w.buffer, 0, w.size),
                (x.buffer, 0, bytes),
                (dst.buffer, 0, bytes),
            ];
            let grupos = u32::try_from(n_tok).unwrap_or(u32::MAX);
            self.mk_op(PipeId::DnNorm, &binds, grupos, PushSpec::Static(v))
        };
        let cols = n_hc * n_tok;
        Ok(vec![
            norma(&m.b_emb, &m.enorm, &m.b_en, c.n_embd)?,
            norma(&m.b_h, &m.hnorm, &m.b_hn, c.largura())?,
            Self::com_y(
                self.mk_op(
                    PipeId::MtpEh,
                    &[
                        (m.b_en.buffer, 0, m.b_en.size),
                        (m.b_hn.buffer, 0, m.b_hn.size),
                        (m.b_xq.buffer, 0, m.b_xq.size),
                        (m.b_xd.buffer, 0, m.b_xd.size),
                    ],
                    u32::try_from((2 * c.n_embd).div_ceil(1024)).unwrap_or(u32::MAX),
                    push_u32(&[c.n_embd, n_hc]),
                )?,
                u32::try_from(cols).unwrap_or(u32::MAX),
            ),
            // O GEMM anda em tiles de 32 colunas: as que sobram calculam lixo em posições de
            // `b_x` que ninguém lê.
            mv_gen(
                &m.eh_proj,
                &st.b_x,
                (&m.b_xq, &m.b_xd),
                cols.next_multiple_of(32),
                2 * c.n_embd,
                c.n_embd,
            )?,
        ])
    }

    /// Enche o KV-cache (e as chaves do indexer) do bloco MTP com os tokens do passo que o
    /// tronco acabou de fazer, usando os estados verdadeiros dele: sem isso a cabeça propõe sem
    /// ter visto o prompt. Do bloco só roda o que leva a K e V. No fim `b_x` volta a ter a
    /// stream do tronco, que a próxima proposta lê.
    fn plano_enche_mtp(
        &self,
        st: &ResidentState<'_>,
        m: &MtpQwen4,
        n_tok: usize,
        modo: Modo,
        mv_gen: &MkMatvecCols<'_>,
        mv_com: &MkMatvecCom<'_>,
    ) -> Result<Vec<PlannedOp>, MatmulError> {
        let faltando = || MatmulError::Vulkan(vk::Result::ERROR_FEATURE_NOT_PRESENT);
        let c = &st.cfg;
        let (lq, la) = st
            .qw
            .get(c.n_layer)
            .zip(st.aux.get(c.n_layer))
            .ok_or_else(faltando)?;
        let (
            MixerQ::Attn { attn_k, attn_v, .. },
            Some([hc, _]),
            Some(indexer),
            Some(k_norm),
            Some(kc),
            Some(vc),
        ) = (
            &lq.mixer,
            &lq.hc,
            &la.indexer,
            &la.k_norm,
            st.kcache.last(),
            st.vcache.last(),
        )
        else {
            return Err(faltando());
        };
        let nt = u32::try_from(n_tok).unwrap_or(1);
        let nbt = |n: usize| (n * n_tok * 4) as vk::DeviceSize;
        let linha = (c.largura() * 4) as vk::DeviceSize;
        let entre = |src: &Buf, de: vk::DeviceSize, dst: &Buf, para: vk::DeviceSize, bytes| {
            PlannedOp::Copia {
                src: src.buffer,
                dst: dst.buffer,
                de,
                para,
                bytes,
            }
        };
        let mut plan = vec![
            if modo == Modo::Verify {
                entre(&m.h_prev, 0, &m.b_h, 0, linha)
            } else {
                // A linha 0 já é a do último token do passo anterior.
                entre(&m.b_h, 0, &m.h_prev, 0, linha)
            },
            entre(&st.b_x, 0, &m.b_h, linha, linha * u64::from(nt)),
            PlannedOp::copia(&m.emb_stage, &m.b_emb, nbt(c.n_embd)),
        ];
        plan.extend(self.prologo_mtp(st, m, n_tok, mv_gen)?);
        plan.extend(self.plano_hc(st, hc, &la.attn_norm, None, n_tok, mv_com)?);
        plan.extend(self.plano_indexer(st, indexer, n_tok)?);
        let ativ = (&st.b_xq, &st.b_xd);
        plan.push(mv_com(attn_k, &st.b_k, ativ, c.n_embd, c.kv_dim)?);
        plan.push(mv_com(attn_v, &st.b_v, ativ, c.n_embd, c.kv_dim)?);
        let heads = c.n_head_kv * n_tok;
        let mut push = Vec::with_capacity(20);
        for n in [c.head_dim, heads, 2] {
            push.extend_from_slice(&u32::try_from(n).unwrap_or(u32::MAX).to_le_bytes());
        }
        push.extend_from_slice(&c.rms_eps.to_le_bytes());
        push.extend_from_slice(&u32::try_from(c.head_dim).unwrap_or(0).to_le_bytes());
        plan.push(self.mk_op(
            PipeId::DnNorm,
            &[
                (st.b_k.buffer, 0, nbt(c.kv_dim)),
                (k_norm.buffer, 0, k_norm.size),
                (st.b_k.buffer, 0, nbt(c.kv_dim)),
                (st.b_k.buffer, 0, nbt(c.kv_dim)),
            ],
            u32::try_from(heads).unwrap_or(u32::MAX),
            PushSpec::Static(push),
        )?);
        plan.push(Self::com_y(
            self.mk_op(
                PipeId::Rope,
                &[
                    (st.b_k.buffer, 0, nbt(c.kv_dim)),
                    (st.freq_buf.buffer, 0, st.freq_buf.size),
                ],
                Self::groups_for(c.n_head_kv * (c.rope_dim / 2)),
                PushSpec::Rope {
                    n_head: c.n_head_kv as u32,
                    stride: c.head_dim as u32,
                },
            )?,
            nt,
        ));
        plan.push(self.mk_op(
            PipeId::KvPack,
            &[
                (st.b_k.buffer, 0, nbt(c.kv_dim)),
                (st.b_v.buffer, 0, nbt(c.kv_dim)),
                (kc.buffer, 0, kc.size),
                (vc.buffer, 0, vc.size),
            ],
            Self::groups_for(c.kv_dim * n_tok / 2),
            PushSpec::KvPack { slot: 0, n_tok: nt },
        )?);
        plan.push(entre(&m.b_h, linha, &st.b_x, 0, linha * u64::from(nt)));
        // Depois de um verify quem escolhe o último aceito é a proposta seguinte; se a janela
        // que vem já está adiantada não há proposta, e o anterior dela é o último desta.
        let destino = if modo == Modo::Verify {
            &m.h_prev
        } else {
            &m.b_h
        };
        plan.push(entre(&m.b_h, linha * u64::from(nt), destino, 0, linha));
        Ok(plan)
    }

    /// Soma do residual nos streams e somas parciais dos quadrados — ver `hc_norm.comp`.
    fn op_hc_norm(
        &self,
        st: &ResidentState<'_>,
        residual: Option<&Buf>,
        n_tok: usize,
    ) -> Result<PlannedOp, MatmulError> {
        let c = &st.cfg;
        let (q, h) = c
            .qwen4
            .as_ref()
            .zip(st.hc.as_ref())
            .ok_or(MatmulError::Vulkan(vk::Result::ERROR_FEATURE_NOT_PRESENT))?;
        let nbt = |n: usize| (n * n_tok * 4) as vk::DeviceSize;
        let op = self.mk_op(
            PipeId::HcNorm,
            &[
                (st.b_x.buffer, 0, nbt(c.largura())),
                (residual.unwrap_or(&st.b_ffn).buffer, 0, nbt(c.n_embd)),
                (h.lo.buffer, 0, nbt(q.hc_rank + q.n_hc)),
                (st.b_parciais.buffer, 0, st.b_parciais.size),
            ],
            NORM_P1_WG,
            push_u32(&[c.n_embd, q.n_hc, q.hc_rank, usize::from(residual.is_some())]),
        )?;
        Ok(Self::com_y(op, u32::try_from(n_tok).unwrap_or(1)))
    }

    /// Mistura de hyper-connections: dos `n_hc` streams de `b_x` à entrada do bloco em
    /// `b_normed` (e em int8 em `b_xq`/`b_xd`) — o papel da norma nas outras arquiteturas.
    /// `residual` é a saída do bloco anterior, somada antes com o peso que ficou em `lo`.
    fn plano_hc(
        &self,
        st: &ResidentState<'_>,
        hc: &HcQ,
        norma: &Buf,
        residual: Option<&Buf>,
        n_tok: usize,
        mv_com: &MkMatvecCom<'_>,
    ) -> Result<Vec<PlannedOp>, MatmulError> {
        let c = &st.cfg;
        let (q, h) = c
            .qwen4
            .as_ref()
            .zip(st.hc.as_ref())
            .ok_or(MatmulError::Vulkan(vk::Result::ERROR_FEATURE_NOT_PRESENT))?;
        let nt = u32::try_from(n_tok).unwrap_or(1);
        let nbt = |n: usize| (n * n_tok * 4) as vk::DeviceSize;
        let largo = c.largura();
        let ativ = (&st.b_xq, &st.b_xd);
        // A última mistura não tem as linhas da injeção.
        let passo = hc.down.gpu.n_out;
        let mut push_norma = Vec::with_capacity(16);
        for v in [c.n_embd, q.n_hc, NORM_P1_WG as usize] {
            push_norma.extend_from_slice(&u32::try_from(v).unwrap_or(u32::MAX).to_le_bytes());
        }
        push_norma.extend_from_slice(&c.rms_eps.to_le_bytes());
        Ok(vec![
            self.op_hc_norm(st, residual, n_tok)?,
            Self::com_y(
                self.mk_op(
                    PipeId::HcQuant,
                    &[
                        (st.b_x.buffer, 0, nbt(largo)),
                        (norma.buffer, 0, norma.size),
                        (st.b_parciais.buffer, 0, st.b_parciais.size),
                        (st.b_xq.buffer, 0, st.b_xq.size),
                        (st.b_xd.buffer, 0, st.b_xd.size),
                    ],
                    // `hc_quant.comp` e `hc_mix.comp`: 256 lanes de 4 dimensões.
                    u32::try_from(largo.div_ceil(1024)).unwrap_or(u32::MAX),
                    PushSpec::Static(push_norma.clone()),
                )?,
                nt,
            ),
            mv_com(&hc.down, &h.lo, ativ, largo, passo)?,
            self.mk_op(
                PipeId::HcLo,
                &[
                    (h.lo.buffer, 0, nbt(passo)),
                    (st.b_xq.buffer, 0, st.b_xq.size),
                    (st.b_xd.buffer, 0, st.b_xd.size),
                ],
                Self::groups_for(q.hc_rank / 4 * n_tok),
                push_u32(&[q.hc_rank, passo, q.n_hc, n_tok]),
            )?,
            mv_com(&hc.up, &h.gate, ativ, q.hc_rank, largo)?,
            Self::com_y(
                self.mk_op(
                    PipeId::HcMix,
                    &[
                        (st.b_x.buffer, 0, nbt(largo)),
                        (norma.buffer, 0, norma.size),
                        (st.b_parciais.buffer, 0, st.b_parciais.size),
                        (h.gate.buffer, 0, nbt(largo)),
                        (st.b_normed.buffer, 0, nbt(c.n_embd)),
                        (st.b_xq.buffer, 0, st.b_xq.size),
                        (st.b_xd.buffer, 0, st.b_xd.size),
                    ],
                    u32::try_from(c.n_embd.div_ceil(1024)).unwrap_or(u32::MAX),
                    PushSpec::Static(push_norma),
                )?,
                nt,
            ),
        ])
    }

    /// Camada de n-gramas do Qwen4: projeta os vetores lidos da tabela (chave por stream e
    /// valor), e soma na stream o valor com gate e a convolução causal dele.
    fn plano_ple(
        &self,
        st: &ResidentState<'_>,
        p: &PleBufs,
        q: &llama_model::Qwen4Config,
        n_tok: usize,
        modo: Modo,
    ) -> Result<Vec<PlannedOp>, MatmulError> {
        let c = &st.cfg;
        let nt = u32::try_from(n_tok).unwrap_or(1);
        let nbt = |n: usize| (n * n_tok * 4) as vk::DeviceSize;
        let largo = c.largura();
        // O matvec f32 do roteador serve às duas projeções: 4 linhas por workgroup em X, 8
        // tokens em Y.
        let proj = |peso: &Buf, dst: &Buf, n_out: usize| -> Result<PlannedOp, MatmulError> {
            let op = self.mk_op(
                PipeId::MoeRouter,
                &[
                    (peso.buffer, 0, peso.size),
                    (p.emb.buffer, 0, nbt(c.n_embd)),
                    (dst.buffer, 0, nbt(n_out)),
                ],
                u32::try_from(n_out.div_ceil(4)).unwrap_or(u32::MAX),
                push_u32(&[c.n_embd, n_out, n_tok]),
            )?;
            Ok(Self::com_y(op, nt.div_ceil(8)))
        };
        let mut push_gate = Vec::with_capacity(12);
        for v in [c.n_embd, q.n_hc] {
            push_gate.extend_from_slice(&u32::try_from(v).unwrap_or(u32::MAX).to_le_bytes());
        }
        push_gate.extend_from_slice(&c.rms_eps.to_le_bytes());
        let mut plan = vec![
            PlannedOp::copia(&p.stage, &p.emb, nbt(c.n_embd)),
            proj(&p.key, &p.b_key, largo)?,
            proj(&p.value, &p.b_value, c.n_embd)?,
            Self::com_y(
                self.mk_op(
                    PipeId::PleGate,
                    &[
                        (p.b_key.buffer, 0, nbt(largo)),
                        (p.b_value.buffer, 0, nbt(c.n_embd)),
                        (st.b_x.buffer, 0, nbt(largo)),
                        (p.norm_key.buffer, 0, p.norm_key.size),
                        (p.norm_query.buffer, 0, p.norm_query.size),
                        (p.gate.buffer, 0, nbt(q.n_hc * 2)),
                    ],
                    u32::try_from(q.n_hc).unwrap_or(u32::MAX),
                    PushSpec::Static(push_gate),
                )?,
                nt,
            ),
        ];
        // O histórico da convolução é estado: no verify, um token por dispatch, com uma cópia
        // dele entre os tokens para o rollback.
        let (passos, por_passo) = if modo == Modo::Verify {
            (n_tok, 1)
        } else {
            (1, n_tok)
        };
        let f = |n: usize| (n * por_passo * 4) as vk::DeviceSize;
        for t in 0..passos {
            if t > 0 {
                let snap = p
                    .hist_snap
                    .get(t - 1)
                    .ok_or(MatmulError::Vulkan(vk::Result::ERROR_FEATURE_NOT_PRESENT))?;
                plan.push(PlannedOp::copia(&p.hist, snap, p.hist.size));
            }
            let em = |b: &Buf, n: usize| (b.buffer, f(n) * t as vk::DeviceSize, f(n));
            plan.push(self.mk_op(
                PipeId::PleConv,
                &[
                    (p.hist.buffer, 0, p.hist.size),
                    em(&p.b_value, c.n_embd),
                    em(&p.gate, q.n_hc * 2),
                    (p.norm_conv.buffer, 0, p.norm_conv.size),
                    (p.conv.buffer, 0, p.conv.size),
                    em(&st.b_x, largo),
                ],
                Self::groups_for(largo),
                push_u32(&[c.n_embd, q.n_hc, por_passo]),
            )?);
        }
        Ok(plan)
    }

    /// Ops dos experts roteados de uma camada MoE, depois do expert compartilhado já ter
    /// escrito a sua saída em `b_ffn`:
    ///
    /// 1. roteador (f32, com o gate do compartilhado como última linha) sobre `b_normed`;
    /// 2. top-k: ids e pesos dos escolhidos, e o sigmoid do gate — sem volta ao host;
    /// 3. gate e up dos experts escolhidos, lendo a mesma ativação int8 do compartilhado
    ///    (`b_xq`/`b_xd` com a norma do FFN — o chamador põe estas ops antes do SwiGLU do
    ///    compartilhado, que sobrescreve esses buffers);
    /// 4. SwiGLU quantizado por slot (em buffers próprios) e o `down` de cada expert;
    /// 5. combine: `b_ffn = sigmoid(gate) * b_ffn + Σ w_k * y_k`, devolvido à parte porque
    ///    só pode rodar depois do `ffn_down` do compartilhado.
    fn plano_moe(
        &self,
        st: &ResidentState<'_>,
        mq: &MoeQ,
        mc: &llama_model::MoeConfig,
        mb: &MoeBufs,
        rot: &Buf,
        n_tok: usize,
    ) -> Result<(Vec<PlannedOp>, PlannedOp), MatmulError> {
        let c = &st.cfg;
        let nt = u32::try_from(n_tok).unwrap_or(1);
        let u32s = |v: &[usize]| -> PushSpec {
            PushSpec::Static(
                v.iter()
                    .flat_map(|&x| u32::try_from(x).unwrap_or(u32::MAX).to_le_bytes())
                    .collect(),
            )
        };
        let nbt = |n: usize| ((n * n_tok) * 4) as vk::DeviceSize;
        let slots = mc.n_usados * n_tok;
        let ff_slots = mc.n_usados * mc.n_ff_exp;
        let moe_mv = |w: &QWeight,
                      ativ: (&Buf, &Buf),
                      dst: &Buf,
                      n_in: usize,
                      n_out: usize,
                      x_por_slot: bool|
         -> Result<PlannedOp, MatmulError> {
            let pipe = match w.ty {
                gguf::GgmlType::Q3_K => PipeId::MoeQ3K,
                gguf::GgmlType::IQ3_XXS => PipeId::MoeIq3,
                gguf::GgmlType::Q5_K => PipeId::MoeQ5K,
                gguf::GgmlType::Q6_K => PipeId::MoeQ6K,
                gguf::GgmlType::Q4_K => PipeId::MoeQ4K,
                gguf::GgmlType::IQ4_XS => PipeId::MoeIq4,
                outro => {
                    eprintln!("[plano] experts {outro:?} não têm matvec na GPU");
                    return Err(MatmulError::Vulkan(vk::Result::ERROR_FEATURE_NOT_PRESENT));
                }
            };
            let op = self.mk_op(
                pipe,
                &[
                    (w.gpu.buffer, 0, w.gpu.size_bytes),
                    (ativ.0.buffer, 0, ativ.0.size),
                    (ativ.1.buffer, 0, ativ.1.size),
                    (dst.buffer, 0, ((n_out * slots) * 4) as vk::DeviceSize),
                    (mb.ids.buffer, 0, ((slots) * 4) as vk::DeviceSize),
                ],
                u32::try_from(n_out.div_ceil(linhas_por_wg_moe(n_in))).unwrap_or(u32::MAX),
                u32s(&[n_in, n_out, mc.n_usados, usize::from(x_por_slot)]),
            )?;
            Ok(Self::com_y(op, u32::try_from(slots).unwrap_or(1)))
        };

        let mut plan = Vec::with_capacity(8);
        // Cada workgroup cobre 8 tokens do bloco: o peso f32 é lido uma vez para os 8.
        plan.push(self.mk_op(
            PipeId::MoeRouter,
            &[
                (rot.buffer, 0, rot.size),
                (st.b_normed.buffer, 0, nbt(c.n_embd)),
                (mb.logits.buffer, 0, nbt(mc.n_expert + 1)),
            ],
            u32::try_from((mc.n_expert + 1).div_ceil(4)).unwrap_or(u32::MAX),
            u32s(&[c.n_embd, mc.n_expert + 1, n_tok]),
        )?);
        // `TOK_POR_WG` do shader: 8 tokens por workgroup em Y.
        if let Some(PlannedOp::Dispatch { groups_y, .. }) = plan.last_mut() {
            *groups_y = u32::try_from(n_tok.div_ceil(8)).unwrap_or(1);
        }
        plan.push(self.mk_op(
            PipeId::MoeTopk,
            &[
                (mb.logits.buffer, 0, nbt(mc.n_expert + 1)),
                (mb.ids.buffer, 0, nbt(mc.n_usados)),
                (mb.w.buffer, 0, nbt(mc.n_usados + 1)),
            ],
            nt,
            u32s(&[mc.n_expert, mc.n_usados]),
        )?);
        // No bloco de prefill os slots são agrupados por expert (`moe_agrupado.comp`):
        // cada peso sai da memória uma vez para todos os tokens que o escolheram. No decode
        // (um token, 8 slots) o matvec por slot já lê cada peso uma vez.
        // No verify são só 3 tokens: quase todo slot é um expert diferente.
        let agrupar = n_tok > VERIFY_TOK;
        let max_tiles = max_tiles_moe(mc.n_expert, slots);
        if agrupar {
            plan.push(self.mk_op(
                PipeId::MoeContar,
                &[
                    (mb.ids.buffer, 0, nbt(mc.n_usados)),
                    (mb.mapa.buffer, 0, mb.mapa.size),
                ],
                1,
                u32s(&[slots, mc.n_expert, MOE_BN, max_tiles]),
            )?);
        }
        let moe_agrupado = |w: &QWeight,
                            ativ: (&Buf, &Buf),
                            dst: &Buf,
                            n_in: usize,
                            n_out: usize,
                            x_por_slot: bool|
         -> Result<PlannedOp, MatmulError> {
            if !agrupar {
                return moe_mv(w, ativ, dst, n_in, n_out, x_por_slot);
            }
            let pipe = match w.ty {
                gguf::GgmlType::Q3_K => PipeId::MoeAgrupadoQ3K,
                gguf::GgmlType::IQ3_XXS => PipeId::MoeAgrupadoIq3,
                gguf::GgmlType::Q5_K => PipeId::MoeAgrupadoQ5K,
                gguf::GgmlType::Q6_K => PipeId::MoeAgrupadoQ6K,
                gguf::GgmlType::Q4_K => PipeId::MoeAgrupadoQ4K,
                gguf::GgmlType::IQ4_XS => PipeId::MoeAgrupadoIq4,
                outro => {
                    eprintln!("[plano] experts {outro:?} não têm kernel agrupado na GPU");
                    return Err(MatmulError::Vulkan(vk::Result::ERROR_FEATURE_NOT_PRESENT));
                }
            };
            let op = self.mk_op(
                pipe,
                &[
                    (w.gpu.buffer, 0, w.gpu.size_bytes),
                    (ativ.0.buffer, 0, ativ.0.size),
                    (ativ.1.buffer, 0, ativ.1.size),
                    (dst.buffer, 0, ((n_out * slots) * 4) as vk::DeviceSize),
                    (mb.mapa.buffer, 0, mb.mapa.size),
                ],
                u32::try_from(n_out.div_ceil(256)).unwrap_or(u32::MAX),
                u32s(&[n_in, n_out, mc.n_usados, usize::from(x_por_slot)]),
            )?;
            Ok(Self::com_y(op, u32::try_from(max_tiles).unwrap_or(1)))
        };
        plan.push(moe_agrupado(
            &mq.gate_exps,
            (&st.b_xq, &st.b_xd),
            &mb.g,
            c.n_embd,
            mc.n_ff_exp,
            false,
        )?);
        plan.push(moe_agrupado(
            &mq.up_exps,
            (&st.b_xq, &st.b_xd),
            &mb.u,
            c.n_embd,
            mc.n_ff_exp,
            false,
        )?);
        plan.push(self.mk_op(
            PipeId::SwigluQuant,
            &[
                (mb.g.buffer, 0, nbt(ff_slots)),
                (mb.u.buffer, 0, nbt(ff_slots)),
                (mb.act.buffer, 0, nbt(ff_slots)),
                (mb.xq.buffer, 0, mb.xq.size),
                (mb.xd.buffer, 0, mb.xd.size),
            ],
            u32::try_from((ff_slots * n_tok / 32).div_ceil(64)).unwrap_or(u32::MAX),
            u32s(&[ff_slots * n_tok]),
        )?);
        plan.push(moe_agrupado(
            &mq.down_exps,
            (&mb.xq, &mb.xd),
            &mb.y,
            mc.n_ff_exp,
            c.n_embd,
            true,
        )?);
        let combine = Self::com_y(
            self.mk_op(
                PipeId::MoeCombine,
                &[
                    (st.b_ffn.buffer, 0, nbt(c.n_embd)),
                    (mb.y.buffer, 0, nbt(mc.n_usados * c.n_embd)),
                    (mb.w.buffer, 0, nbt(mc.n_usados + 1)),
                ],
                // `moe_combine.comp` tem workgroups de 256.
                u32::try_from(c.n_embd.div_ceil(256)).unwrap_or(u32::MAX),
                u32s(&[c.n_embd, mc.n_usados]),
            )?,
            nt,
        );
        Ok((plan, combine))
    }

    /// Plano da cabeça de multi-token prediction. Vazio quando o shard não tem o bloco.
    ///
    /// Não há op nova aqui: é o prólogo (`enorm`/`hnorm`/`eh_proj`) mais **uma camada de
    /// atenção do qwen35 inteira**, a norma final do bloco e a projeção de vocabulário
    /// compartilhada. A concatenação `[enorm(emb) ; hnorm(h)]` é só binding com offset —
    /// as duas normas escrevem nos offsets 0 e `n_embd` do mesmo buffer.
    ///
    /// Quase tudo é emprestado do plano principal, porque a cabeça roda **entre** dois
    /// passos: a GPU está ociosa e os logits do passo anterior já voltaram ao host.
    #[allow(clippy::too_many_lines)]
    fn build_plan_mtp(&self) -> Result<Vec<PlannedOp>, MatmulError> {
        use crate::pipeline::PushConstants;
        let st = self
            .state
            .as_ref()
            .ok_or(MatmulError::Vulkan(vk::Result::ERROR_INITIALIZATION_FAILED))?;
        let (Some(m), Some(saida)) = (st.mtp.as_ref(), st.output_w.as_ref()) else {
            return Ok(Vec::new());
        };
        let c = &st.cfg;
        let hib = c.delta_net.is_some();
        let attn_dim = if hib { c.head_dim * c.n_head } else { c.n_embd };
        let q_out = if hib { attn_dim * 2 } else { c.n_embd };
        let nb = |n: usize| (n * 4) as vk::DeviceSize;
        let u = |n: usize| u32::try_from(n).unwrap_or(u32::MAX);
        let rows_kq = {
            let (wg, rows) = matvec_geom();
            (wg / 64 * rows) as usize
        };
        let mut plan = Vec::new();

        // Matvec de uma coluna, com o destino podendo cair no meio do buffer (é assim que
        // a concatenação do prólogo se resolve).
        let mv = |w: &QWeight,
                  ativ: (&Buf, &Buf),
                  dst: &Buf,
                  dst_off: usize,
                  n_in: usize,
                  n_out: usize|
         -> Result<PlannedOp, MatmulError> {
            let (xq, xd) = ativ;
            let (pipe, rows_por_wg) = match w.ty {
                gguf::GgmlType::Q8_0 => (PipeId::Matvec, MATVEC_NUM_ROWS as usize),
                gguf::GgmlType::Q5_K => (PipeId::MatvecQ5K, rows_kq),
                gguf::GgmlType::Q4_K => (PipeId::MatvecQ4K, rows_kq),
                _ => (PipeId::MatvecQ6K, 8),
            };
            let p = PushConstants {
                n_in: u(n_in),
                n_out: u(n_out),
                row_offset: 0,
                tem_bias: 0,
            };
            let push = bytemuck::bytes_of(&p).to_vec();
            self.mk_op(
                pipe,
                &[
                    (w.gpu.buffer, 0, w.gpu.size_bytes),
                    (xq.buffer, 0, xq.size),
                    (xd.buffer, 0, xd.size),
                    (dst.buffer, nb(dst_off), nb(n_out)),
                    (xd.buffer, 0, xd.size),
                ],
                u(n_out.div_ceil(rows_por_wg)),
                PushSpec::Static(push),
            )
        };

        let np1_wg = ((c.n_embd as u32).div_ceil(256)).clamp(1, NORM_P1_WG);
        // As duas ops da norma, com origem e destino escolhidos pelo chamador: no prólogo
        // a saída cai num offset de `b_eh`, no resto da camada é `b_normed` do modelo.
        let norma = |x: &Buf,
                     r: &Buf,
                     w: &Buf,
                     tem_residual: bool,
                     out: &Buf,
                     out_off: usize|
         -> Result<[PlannedOp; 2], MatmulError> {
            let mut p1 = Vec::with_capacity(8);
            p1.extend_from_slice(&u(c.n_embd).to_le_bytes());
            p1.extend_from_slice(&u32::from(tem_residual).to_le_bytes());
            let mut p2 = Vec::with_capacity(12);
            p2.extend_from_slice(&u(c.n_embd).to_le_bytes());
            p2.extend_from_slice(&c.rms_eps.to_le_bytes());
            p2.extend_from_slice(&np1_wg.to_le_bytes());
            Ok([
                self.mk_op(
                    PipeId::NormFused,
                    &[
                        (x.buffer, 0, nb(c.n_embd)),
                        (r.buffer, 0, nb(c.n_embd)),
                        (st.b_parciais.buffer, 0, st.b_parciais.size),
                    ],
                    np1_wg,
                    PushSpec::Static(p1),
                )?,
                self.mk_op(
                    PipeId::NormP2,
                    &[
                        (x.buffer, 0, nb(c.n_embd)),
                        (w.buffer, 0, w.size),
                        (st.b_parciais.buffer, 0, st.b_parciais.size),
                        (out.buffer, nb(out_off), nb(c.n_embd)),
                        (st.b_xq.buffer, 0, st.b_xq.size),
                        (st.b_xd.buffer, 0, st.b_xd.size),
                    ],
                    ((c.n_embd / 32) as u32).div_ceil(64),
                    PushSpec::Static(p2),
                )?,
            ])
        };
        let quantiza = |src: &Buf, n: usize| -> Result<PlannedOp, MatmulError> {
            let p: [u32; 3] = [u(n), 0, 0];
            let push = bytemuck::bytes_of(&p).to_vec();
            self.mk_op(
                PipeId::QuantizeX,
                &[
                    (src.buffer, 0, nb(n)),
                    (st.b_xq.buffer, 0, st.b_xq.size),
                    (st.b_xd.buffer, 0, st.b_xd.size),
                ],
                ((n / 32) as u32).div_ceil(64),
                PushSpec::Static(push),
            )
        };

        // 1. Prólogo: as duas normas escrevendo nas duas metades de `b_eh`.
        plan.push(PlannedOp::copia(&m.emb_stage, &m.b_emb, nb(c.n_embd)));
        plan.push(PlannedOp::CopiaHidden);
        plan.extend(norma(&m.b_emb, &m.b_emb, &m.enorm, false, &m.b_eh, 0)?);
        plan.extend(norma(&m.b_h, &m.b_h, &m.hnorm, false, &m.b_eh, c.n_embd)?);
        // A quantização do `norm_p2` valeu só para metade do vetor de cada vez; o
        // `eh_proj` consome os `2 * n_embd` de uma vez.
        plan.push(quantiza(&m.b_eh, c.n_embd * 2)?);
        plan.push(mv(
            &m.eh_proj,
            (&st.b_xq, &st.b_xd),
            &m.b_x,
            0,
            c.n_embd * 2,
            c.n_embd,
        )?);

        // 2. A camada de decoder do bloco — atenção, não delta-net (ver `MtpBufs`).
        plan.extend(norma(
            &m.b_x,
            &m.b_ffn,
            &m.attn_norm,
            false,
            &st.b_normed,
            0,
        )?);
        plan.push(mv(
            &m.attn_q,
            (&st.b_xq, &st.b_xd),
            &st.b_q,
            0,
            c.n_embd,
            q_out,
        )?);
        plan.push(mv(
            &m.attn_k,
            (&st.b_xq, &st.b_xd),
            &st.b_k,
            0,
            c.n_embd,
            c.kv_dim,
        )?);
        plan.push(mv(
            &m.attn_v,
            (&st.b_xq, &st.b_xd),
            &st.b_v,
            0,
            c.n_embd,
            c.kv_dim,
        )?);
        if let (Some(qn), Some(kn)) = (&m.q_norm, &m.k_norm) {
            let push_qk = |n_heads: usize, stride: usize| {
                let mut v = Vec::with_capacity(20);
                v.extend_from_slice(&u(c.head_dim).to_le_bytes());
                v.extend_from_slice(&u(n_heads).to_le_bytes());
                v.extend_from_slice(&2u32.to_le_bytes()); // modo QK-norm
                v.extend_from_slice(&c.rms_eps.to_le_bytes());
                v.extend_from_slice(&u(stride).to_le_bytes());
                v
            };
            // No Q as cabeças estão espaçadas de 2 × head_dim: o portão mora ao lado.
            plan.push(self.mk_op(
                PipeId::DnNorm,
                &[
                    (st.b_q.buffer, 0, nb(q_out)),
                    (qn.buffer, 0, qn.size),
                    (st.b_q.buffer, 0, nb(q_out)),
                    (st.b_q.buffer, 0, nb(q_out)),
                ],
                u(c.n_head),
                PushSpec::Static(push_qk(c.n_head, c.head_dim * 2)),
            )?);
            plan.push(self.mk_op(
                PipeId::DnNorm,
                &[
                    (st.b_k.buffer, 0, nb(c.kv_dim)),
                    (kn.buffer, 0, kn.size),
                    (st.b_k.buffer, 0, nb(c.kv_dim)),
                    (st.b_k.buffer, 0, nb(c.kv_dim)),
                ],
                u(c.n_head_kv),
                PushSpec::Static(push_qk(c.n_head_kv, c.head_dim)),
            )?);
        }
        // RoPE in-place nos dois, e a conversão para o cache do bloco logo depois.
        plan.push(self.mk_op(
            PipeId::Rope,
            &[
                (st.b_q.buffer, 0, nb(q_out)),
                (st.freq_buf.buffer, 0, st.freq_buf.size),
            ],
            Self::groups_for(c.n_head * (c.rope_dim / 2)),
            PushSpec::Rope {
                n_head: u(c.n_head),
                stride: u(if hib { c.head_dim * 2 } else { c.head_dim }),
            },
        )?);
        plan.push(self.mk_op(
            PipeId::Rope,
            &[
                (st.b_k.buffer, 0, nb(c.kv_dim)),
                (st.freq_buf.buffer, 0, st.freq_buf.size),
            ],
            Self::groups_for(c.n_head_kv * (c.rope_dim / 2)),
            PushSpec::Rope {
                n_head: u(c.n_head_kv),
                stride: u(c.head_dim),
            },
        )?);
        // K/V da proposta entram no cache da cabeça convertidos para f16 empacotado —
        // mesmo formato do cache do modelo, porque a atenção é o mesmo shader.
        plan.push(self.mk_op(
            PipeId::KvPack,
            &[
                (st.b_k.buffer, 0, nb(c.kv_dim)),
                (st.b_v.buffer, 0, nb(c.kv_dim)),
                (m.kcache.buffer, 0, m.kcache.size),
                (m.vcache.buffer, 0, m.vcache.size),
            ],
            Self::groups_for(c.kv_dim / 2),
            PushSpec::KvPack { slot: 0, n_tok: 1 },
        )?);
        let attn_push = PushSpec::Attention { kv_layer_off: 0 };
        plan.push(PlannedOp::Atencao {
            curto: Box::new(self.mk_op(
                PipeId::Attention,
                &[
                    (st.b_q.buffer, 0, nb(q_out)),
                    (m.kcache.buffer, 0, m.kcache.size),
                    (m.vcache.buffer, 0, m.vcache.size),
                    (st.b_attn.buffer, 0, nb(attn_dim)),
                ],
                u(c.n_head),
                attn_push,
            )?),
            split: Box::new(self.mk_op(
                PipeId::AttentionSplit,
                &[
                    (st.b_q.buffer, 0, nb(q_out)),
                    (m.kcache.buffer, 0, m.kcache.size),
                    (m.vcache.buffer, 0, m.vcache.size),
                    (st.b_attn_split.buffer, 0, st.b_attn_split.size),
                ],
                u(c.n_head),
                PushSpec::Attention { kv_layer_off: 0 },
            )?),
            reduce: Box::new(self.mk_op(
                PipeId::AttnReduce,
                &[
                    (st.b_attn_split.buffer, 0, st.b_attn_split.size),
                    (st.b_attn.buffer, 0, nb(attn_dim)),
                ],
                u(c.n_head),
                PushSpec::AttnReduce,
            )?),
            bloco: None,
            qsa: None,
        });
        if hib {
            let mut pg = Vec::with_capacity(8);
            pg.extend_from_slice(&u(attn_dim).to_le_bytes());
            pg.extend_from_slice(&u(c.head_dim).to_le_bytes());
            plan.push(self.mk_op(
                PipeId::GateQuant,
                &[
                    (st.b_attn.buffer, 0, nb(attn_dim)),
                    (st.b_q.buffer, 0, nb(q_out)),
                    (st.b_xq.buffer, 0, st.b_xq.size),
                    (st.b_xd.buffer, 0, st.b_xd.size),
                ],
                ((attn_dim / 32) as u32).div_ceil(64),
                PushSpec::Static(pg),
            )?);
        } else {
            plan.push(quantiza(&st.b_attn, attn_dim)?);
        }
        plan.push(mv(
            &m.attn_output,
            (&st.b_xq, &st.b_xd),
            &st.b_proj,
            0,
            attn_dim,
            c.n_embd,
        )?);

        // 3. FFN, com o residual do mixer absorvido pela norma (como no plano principal).
        plan.extend(norma(
            &m.b_x,
            &st.b_proj,
            &m.ffn_norm,
            true,
            &st.b_normed,
            0,
        )?);
        plan.push(mv(
            &m.ffn_gate,
            (&st.b_xq, &st.b_xd),
            &st.b_gate,
            0,
            c.n_embd,
            c.n_ff,
        )?);
        plan.push(mv(
            &m.ffn_up,
            (&st.b_xq, &st.b_xd),
            &st.b_up,
            0,
            c.n_embd,
            c.n_ff,
        )?);
        plan.push(self.mk_op(
            PipeId::SwigluQuant,
            &[
                (st.b_gate.buffer, 0, nb(c.n_ff)),
                (st.b_up.buffer, 0, nb(c.n_ff)),
                (st.b_act.buffer, 0, nb(c.n_ff)),
                (st.b_xq.buffer, 0, st.b_xq.size),
                (st.b_xd.buffer, 0, st.b_xd.size),
            ],
            ((c.n_ff / 32) as u32).div_ceil(64),
            PushSpec::Static(u(c.n_ff).to_le_bytes().to_vec()),
        )?);
        plan.push(mv(
            &m.ffn_down,
            (&st.b_xq, &st.b_xd),
            &m.b_ffn,
            0,
            c.n_ff,
            c.n_embd,
        )?);

        // 4. Norma final do bloco (faz o papel do `output_norm`) e projeção de vocabulário.
        //    O GGUF do 27B não traz `nextn.shared_head.head`: a projeção é a `output.weight`
        //    do modelo, compartilhada — é o mesmo fallback do llama.cpp.
        plan.extend(norma(
            &m.b_x,
            &m.b_ffn,
            &m.shared_head_norm,
            true,
            &st.b_normed,
            0,
        )?);
        plan.push(mv(
            saida,
            (&st.b_xq, &st.b_xd),
            &st.b_logits,
            0,
            c.n_embd,
            c.vocab,
        )?);
        Ok(plan)
    }

    /// Lê os timestamps do token e acumula o tempo de GPU por op. No-op sem profiling.
    fn collect_prof(&self, st: &ResidentState<'_>, modo: Modo) -> Result<(), MatmulError> {
        let Some(pf) = &st.prof else { return Ok(()) };
        let plano = match modo {
            Modo::Decode => &st.plan,
            Modo::Batch => &st.plan_batch,
            Modo::Verify => &st.plan_verify,
        };
        let n = plano.len() + 1;
        let mut ticks = vec![0u64; n];
        // pool tem >= n slots, todos escritos neste command buffer já concluído.
        self.dev.device.get_query_pool_results(
            pf.pool,
            0,
            &mut ticks,
            vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
        )?;
        let mut accum = match modo {
            Modo::Decode => pf.accum.borrow_mut(),
            Modo::Batch => pf.accum_batch.borrow_mut(),
            Modo::Verify => pf.accum_verify.borrow_mut(),
        };
        if accum.len() < n - 1 {
            accum.resize(n - 1, 0);
        }
        for i in 0..n - 1 {
            let delta = ticks[i + 1].saturating_sub(ticks[i]);
            #[allow(clippy::cast_precision_loss, clippy::cast_sign_loss)]
            let ns = (delta as f64 * f64::from(pf.period_ns)) as u64;
            accum[i] += ns;
        }
        drop(accum);
        match modo {
            Modo::Decode => pf.tokens.set(pf.tokens.get() + 1),
            Modo::Batch => pf.blocos.set(pf.blocos.get() + 1),
            Modo::Verify => pf.verifies.set(pf.verifies.get() + 1),
        }

        // Zonas absolutas para a timeline. O fence acabou de ser aguardado, então `agora`
        // é o instante do ÚLTIMO timestamp — dá para ancorar o token inteiro sem submit
        // extra nem VK_EXT_calibrated_timestamps, e sem drift acumulado entre tokens.
        if modo == Modo::Decode && pf.tokens.get() <= pf.max_trace_tokens {
            let now = std::time::Instant::now();
            let last = ticks[n - 1];
            let at = |tick: u64| -> std::time::Instant {
                #[allow(clippy::cast_precision_loss, clippy::cast_sign_loss)]
                let back = (last.saturating_sub(tick) as f64 * f64::from(pf.period_ns)) as u64;
                now - std::time::Duration::from_nanos(back)
            };
            let mut spans = pf.spans.borrow_mut();
            for i in 0..n - 1 {
                let Some(name) = plano.get(i).map(PlannedOp::label) else {
                    continue;
                };
                spans.push(GpuSpan {
                    name,
                    start: at(ticks[i]),
                    end: at(ticks[i + 1]),
                });
            }
        }
        Ok(())
    }

    /// Zonas de GPU coletadas, para a timeline. Vazio sem profiling.
    pub fn gpu_spans(&self) -> Vec<GpuSpan> {
        self.state
            .as_ref()
            .and_then(|st| st.prof.as_ref())
            .map(|pf| pf.spans.borrow().clone())
            .unwrap_or_default()
    }

    /// Nome do device deste backend, para rotular a trilha na timeline.
    pub fn device_name(&self) -> String {
        self.ctx.amd_compute_devices()[self.phys_idx]
            .name()
            .to_owned()
    }

    /// Imprime o perfil agregado por tipo de op (stderr). No-op sem profiling.
    pub fn print_profile(&self) {
        let Some(st) = self.state.as_ref() else {
            return;
        };
        if st.prof.is_some() {
            let phys = self.phys();
            let mib = |b: Option<u64>| b.map_or("?".to_owned(), |b| (b >> 20).to_string());
            eprintln!(
                "[prof] VRAM GPU{}: {} MiB deste processo, {} MiB livres (margem {} MiB)",
                self.phys_idx,
                mib(phys.vram_do_processo(self.ctx)),
                mib(phys.free_device_memory(self.ctx)),
                phys.margem_vram() >> 20
            );
            // Um shard só é o modelo inteiro: aqui é o processo todo. No layer-split quem
            // imprime é o `LayerSplitForward`, depois dos shards.
            if st.cfg.shard.is_first() && st.cfg.shard.is_last() {
                imprimir_ram_do_processo();
            }
        }
        self.perfil_de(st, Modo::Decode);
        self.perfil_de(st, Modo::Batch);
        self.perfil_de(st, Modo::Verify);
    }

    /// Uma tabela do perfil, uma por plano. Não imprime nada se o plano nunca rodou.
    #[allow(clippy::cast_precision_loss)]
    fn perfil_de(&self, st: &ResidentState<'_>, modo: Modo) {
        let Some(pf) = &st.prof else { return };
        let (plano, accum, passos) = match modo {
            Modo::Decode => (&st.plan, pf.accum.borrow(), pf.tokens.get()),
            Modo::Batch => (&st.plan_batch, pf.accum_batch.borrow(), pf.blocos.get()),
            Modo::Verify => (&st.plan_verify, pf.accum_verify.borrow(), pf.verifies.get()),
        };
        if passos == 0 || accum.is_empty() {
            return;
        }
        let tokens = passos;

        // Por rótulo de op: (ns acumulados, dispatches, bytes lidos por passo).
        let mut por_tipo: std::collections::BTreeMap<&'static str, (u64, usize, u64)> =
            std::collections::BTreeMap::new();
        for (i, &ns) in accum.iter().enumerate() {
            let Some(op) = plano.get(i) else { continue };
            // As cópias e a atenção não trazem contagem de bytes — ver `bytes` em
            // `build_plan`.
            let bytes = match op {
                PlannedOp::Dispatch { bytes, .. } => *bytes,
                _ => 0,
            };
            let label = op.label();
            let e = por_tipo.entry(label).or_insert((0, 0, 0));
            e.0 += ns;
            e.1 += 1;
            e.2 += bytes;
        }

        let total: u64 = accum.iter().sum();
        let total_bytes: u64 = por_tipo.values().map(|v| v.2).sum();
        let ms = |ns: u64| ns as f64 / 1e6 / tokens as f64;
        // 1 byte/ns == 1 GB/s: os bytes são por passo e `ns` é a soma de `tokens` passos.
        let gbs = |bytes: u64, ns: u64| bytes as f64 * tokens as f64 / ns.max(1) as f64;
        let (unidade, por, nome) = match modo {
            Modo::Decode => ("tokens", "ms/token", "decode"),
            Modo::Batch => ("blocos", "ms/bloco", "prefill em batch"),
            Modo::Verify => ("verifies", "ms/verify", "verify do MTP (3 tokens)"),
        };
        let sh = st.cfg.shard;
        eprintln!(
            "\n=== PERFIL GPU{} {} — {nome} ({tokens} {unidade}, {} ops, camadas {}..{}) ===",
            sh.device,
            self.device_name(),
            accum.len(),
            sh.first_layer,
            sh.end_layer
        );
        eprintln!(
            "{:<16} {:>10} {:>8} {:>8} {:>9}",
            "op", por, "%", "n", "GB/s"
        );
        let mut linhas: Vec<_> = por_tipo.iter().collect();
        linhas.sort_by_key(|x| std::cmp::Reverse(x.1.0));
        let mut algum_sem_bytes = false;
        for (label, (ns, n, bytes)) in linhas {
            let banda = if *bytes == 0 {
                algum_sem_bytes = true;
                "        —".to_owned()
            } else {
                format!("{:>9.0}", gbs(*bytes, *ns))
            };
            eprintln!(
                "{label:<16} {:>10.3} {:>7.1}% {:>8} {banda}",
                ms(*ns),
                100.0 * *ns as f64 / total.max(1) as f64,
                n
            );
        }
        eprintln!(
            "{:<16} {:>10.3} {:>7.1}% {:>8} {:>9.0}",
            "TOTAL GPU",
            ms(total),
            100.0,
            "",
            gbs(total_bytes, total)
        );
        if algum_sem_bytes {
            eprintln!(
                "(— = bytes por dispatch não anotados; a atenção lê o KV pelo comprimento, \
                 conhecido só na gravação — o agregado exclui esses bytes e inclui o tempo)"
            );
        }
        if modo != Modo::Decode {
            return;
        }
        let h = pf.host.borrow();
        eprintln!("\n--- host (ms/token) ---");
        eprintln!("{:<12} {:>10.3}", "gravacao", ms(h[0]));
        eprintln!("{:<12} {:>10.3}", "submit+fence", ms(h[1]));
        eprintln!("{:<12} {:>10.3}", "leitura", ms(h[2]));
    }

    /// Executa este shard para um token. `x_in` é a stream residual vinda do shard
    /// anterior (`None` no primeiro, que faz o embedding lookup). Retorna os logits no
    /// último shard, ou a stream residual a repassar nos demais.
    #[cfg_attr(feature = "profiling", tracing::instrument(skip_all, name = "shard"))]
    pub fn decode_shard(
        &self,
        token: u32,
        pos: usize,
        x_in: Option<&[f32]>,
    ) -> Result<Vec<f32>, MatmulError> {
        self.decode_shard_batch(&[token], pos, x_in)
    }

    /// Verifica `VERIFY_TOK` tokens em posições consecutivas a partir de `pos0` e devolve
    /// os logits de **todos** (`VERIFY_TOK × vocab`, o primeiro token primeiro) no último
    /// shard, ou a stream residual do bloco nos demais.
    ///
    /// É um passo de speculative decoding: `tokens[0]` é o token já amostrado e
    /// `tokens[1]` a proposta da cabeça MTP. Ler os pesos uma vez serve aos dois, que é o
    /// ganho todo. Em caso de rejeição, [`Self::rollback_verify`] desfaz o segundo.
    pub fn verify_shard(
        &self,
        tokens: &[u32; VERIFY_TOK],
        pos0: usize,
        x_in: Option<&[f32]>,
    ) -> Result<Vec<f32>, MatmulError> {
        self.gravar_verify(tokens, pos0, x_in)?;
        self.submeter()?;
        self.concluir_verify(pos0)
    }

    /// Primeira parte de [`Self::verify_shard`]: só grava, para [`Self::submeter`].
    pub(crate) fn gravar_verify(
        &self,
        tokens: &[u32; VERIFY_TOK],
        pos0: usize,
        x_in: Option<&[f32]>,
    ) -> Result<(), MatmulError> {
        let st = self
            .state
            .as_ref()
            .ok_or(MatmulError::Vulkan(vk::Result::ERROR_INITIALIZATION_FAILED))?;
        if st.plan_verify.is_empty() || pos0 + VERIFY_TOK > st.cfg.ctx {
            return Err(MatmulError::Vulkan(vk::Result::ERROR_FEATURE_NOT_PRESENT));
        }
        self.gravar(tokens, pos0 + VERIFY_TOK - 1, x_in, Modo::Verify)
    }

    /// Espera o verify submetido e devolve a saída do shard.
    pub(crate) fn concluir_verify(&self, pos0: usize) -> Result<Vec<f32>, MatmulError> {
        let out = self.concluir(VERIFY_TOK, Modo::Verify)?;
        if let Some(st) = self.state.as_ref() {
            *st.len.borrow_mut() = pos0 + VERIFY_TOK;
        }
        Ok(out)
    }

    /// Desfaz os tokens rejeitados do último verify, mantendo os `manter` primeiros:
    /// restaura os snapshots do estado recorrente e da janela da convolução tirados
    /// depois do token `manter - 1`, e recua o comprimento do KV em
    /// `VERIFY_TOK - manter`.
    ///
    /// O KV-cache não precisa de snapshot. As posições do verify são consecutivas e o
    /// que o próximo passo escreve sobrescreve as rejeitadas — recuar é só o contador,
    /// que é escrituração: quem de fato decide a posição é o `pos` que o chamador passa
    /// adiante.
    pub fn rollback_verify(&self, manter: usize) -> Result<(), MatmulError> {
        if manter == 0 || manter >= VERIFY_TOK {
            return Err(MatmulError::Vulkan(vk::Result::ERROR_FEATURE_NOT_PRESENT));
        }
        let st = self
            .state
            .as_ref()
            .ok_or(MatmulError::Vulkan(vk::Result::ERROR_INITIALIZATION_FAILED))?;
        let mut len = st.len.borrow_mut();
        *len = len.saturating_sub(VERIFY_TOK - manter);
        drop(len);
        let Some(&cmd) = st.rollback_cmds.get(manter - 1) else {
            // Modelo sem camada de atenção linear: não há estado recorrente a restaurar.
            return Ok(());
        };
        let d = &self.dev.device;
        let submit = vk::SubmitInfo {
            command_buffer_count: 1,
            p_command_buffers: &cmd,
            ..Default::default()
        };
        // o command buffer foi gravado uma vez na construção e não usa
        // ONE_TIME_SUBMIT; o fence do token já foi aguardado antes desta chamada.
        d.reset_fences(&[st.token_fence])?;
        d.queue_submit(self.dev.queue, &[submit], st.token_fence)?;
        self.espera_fence(st)
    }

    /// Como `decode_shard`, para um bloco de tokens em posições consecutivas a partir de
    /// `pos0`. `tokens.len()` tem de ser `cfg.n_batch` — é a largura para a qual o plano de
    /// prefill foi montado (`COLS` é specialization constant).
    pub fn decode_shard_batch(
        &self,
        tokens: &[u32],
        pos0: usize,
        x_in: Option<&[f32]>,
    ) -> Result<Vec<f32>, MatmulError> {
        let n_tok = tokens.len();
        let st = self
            .state
            .as_ref()
            .ok_or(MatmulError::Vulkan(vk::Result::ERROR_INITIALIZATION_FAILED))?;
        let largura_ok =
            n_tok == st.cfg.n_batch || st.planos_resto.iter().any(|(n, _, _)| *n == n_tok);
        if n_tok == 0 || (n_tok > 1 && !largura_ok) || pos0 + n_tok > st.cfg.ctx {
            return Err(MatmulError::Vulkan(vk::Result::ERROR_FEATURE_NOT_PRESENT));
        }
        let pos = pos0 + n_tok - 1;
        let modo = if n_tok > 1 { Modo::Batch } else { Modo::Decode };
        let out = self.record_and_submit(tokens, pos, x_in, modo)?;
        *st.len.borrow_mut() = pos + 1;
        Ok(out)
    }

    /// Primeira metade de [`Self::decode_shard_batch`]: grava e submete o bloco e volta
    /// sem esperar a GPU. [`Self::concluir_lote`] espera e lê a saída. Entre as duas, a
    /// outra GPU do layer-split pode trabalhar em outro bloco.
    pub fn iniciar_lote(
        &self,
        tokens: &[u32],
        pos0: usize,
        x_in: Option<&[f32]>,
    ) -> Result<(), MatmulError> {
        let n_tok = tokens.len();
        let st = self
            .state
            .as_ref()
            .ok_or(MatmulError::Vulkan(vk::Result::ERROR_INITIALIZATION_FAILED))?;
        let largura_ok =
            n_tok == st.cfg.n_batch || st.planos_resto.iter().any(|(n, _, _)| *n == n_tok);
        if n_tok < 2 || !largura_ok || pos0 + n_tok > st.cfg.ctx {
            return Err(MatmulError::Vulkan(vk::Result::ERROR_FEATURE_NOT_PRESENT));
        }
        self.iniciar(tokens, pos0 + n_tok - 1, x_in, Modo::Batch)
    }

    /// Segunda metade: espera o bloco submetido por [`Self::iniciar_lote`] e devolve a
    /// saída do shard (logits no último, a stream residual nos demais).
    pub fn concluir_lote(&self, pos0: usize, n_tok: usize) -> Result<Vec<f32>, MatmulError> {
        let out = self.concluir(n_tok, Modo::Batch)?;
        if let Some(st) = self.state.as_ref() {
            *st.len.borrow_mut() = pos0 + n_tok;
        }
        Ok(out)
    }

    /// Espera o que estiver na GPU, se houver — para um erro no meio do pipeline não
    /// deixar um command buffer em uso quando o próximo passo for regravá-lo.
    pub fn aguardar_pendente(&self) {
        if self.em_voo.replace(false)
            && let Some(st) = self.state.as_ref()
        {
            let _ = self.espera_fence(st);
        }
    }

    /// Rótulos das ops do plano, na ordem de execução — para conferir a montagem.
    pub fn dbg_plano(&self) -> Vec<&'static str> {
        self.state
            .as_ref()
            .map(|st| st.plan.iter().map(PlannedOp::label).collect())
            .unwrap_or_default()
    }

    /// O mesmo para o plano de verify do MTP — vazio quando o backend não tem MTP.
    pub fn dbg_plano_verify(&self) -> Vec<&'static str> {
        self.state
            .as_ref()
            .map(|st| st.plan_verify.iter().map(PlannedOp::label).collect())
            .unwrap_or_default()
    }

    /// Lê a stream residual (`b_x`) — o estado oculto depois das camadas executadas.
    ///
    /// Com `LLAMA_RS_STOP_LAYER=N` isso dá o hidden state após N camadas, que é o que se
    /// compara com o `l_out-N` do `llama-eval-callback` do llama.cpp.
    pub fn dbg_hidden(&self) -> Option<Vec<f32>> {
        let st = self.state.as_ref()?;
        self.readback(&st.b_x, st.cfg.n_embd).ok()
    }

    /// Lê um dos buffers intermediários do caminho de atenção linear, por nome.
    ///
    /// Existe para bissecar contra o dump do `llama-eval-callback`: `qkv`, `conv`, `qn`,
    /// `kn`, `gb`, `out` e `normed` correspondem, na ordem, aos tensores
    /// `linear_attn_qkv_mixed`, `conv_output_silu`, `q_conv_predelta`, `k_conv_predelta`,
    /// `gate`/`beta_sigmoid`, `attn_output` e `final_output` da referência.
    pub fn dbg_dn_buf(&self, nome: &str) -> Option<Vec<f32>> {
        let st = self.state.as_ref()?;
        let b = st.dn.as_ref()?;
        let buf = match nome {
            "qkv" => &b.qkv,
            "conv" => &b.conv,
            "z" => &b.z,
            "gb" => &b.gb,
            "qn" => &b.qn,
            "kn" => &b.kn,
            "out" => &b.out,
            "normed" => &b.normed,
            // Saída da camada e stream residual, para fechar a bissecção.
            "proj" => &st.b_proj,
            "ffn" => &st.b_ffn,
            "x" => &st.b_x,
            "xd" => &st.b_xd,
            // Atenção completa: Q (com o gate ao lado), K e V do último token e a saída.
            "q" => &st.b_q,
            "k" => &st.b_k,
            "v" => &st.b_v,
            "attn" => &st.b_attn,
            _ => return None,
        };
        self.readback(buf, (buf.size / 4) as usize).ok()
    }

    /// Lê o estado recorrente da camada local `l`, se ela for de atenção linear.
    ///
    /// Diagnóstico: o sintoma de um estado que não persiste entre tokens é o modelo
    /// repetir o último token do prompt — sem memória, a camada linear vira função só do
    /// token atual.
    pub fn dbg_estado_delta(&self, l: usize) -> Option<Vec<f32>> {
        let st = self.state.as_ref()?;
        let dn = st.aux.get(l)?.delta.as_ref()?;
        let n = (dn.estado.size / 4) as usize;
        self.readback(&dn.estado, n).ok()
    }

    /// Faixa de camadas e papel deste backend.
    pub fn shard(&self) -> Shard {
        self.state
            .as_ref()
            .map_or(Shard::whole(0, 0), |st| st.cfg.shard)
    }

    /// Guarda estado recorrente, janela da convolução e comprimento do KV como estão agora.
    ///
    /// É o que torna barata a divergência de prompt entre dois turnos. O KV-cache de
    /// atenção volta atrás sozinho — basta recuar o comprimento e reescrever os slots —,
    /// mas o estado recorrente das camadas delta-net é o produto de todos os tokens em
    /// ordem, e sem uma cópia dele a divergência custa reprocessar o prompt inteiro.
    ///
    /// Um snapshot só: o novo sobrescreve o anterior. A fronteira que interessa é o fim do
    /// prefill de cada requisição, porque o que diverge no turno seguinte é o **re-render**
    /// da resposta que veio depois dela (bloco de raciocínio removido, chamada de
    /// ferramenta reformatada); guardar o fim da resposta deixaria a divergência antes do
    /// snapshot, que é justamente o caso que ele não cobre.
    pub fn marcar_snapshot(&self) -> bool {
        let Some(st) = self.state.as_ref() else {
            return false;
        };
        if !self.alocar_snapshot(st) {
            return false;
        }
        let snap = st.snap.borrow();
        let pares: Vec<(&Buf, &Buf)> = Self::recorrentes(st).into_iter().zip(snap.iter()).collect();
        if !self.copiar_bufs(&pares) {
            return false;
        }
        st.snap_len.set(Some(*st.len.borrow()));
        true
    }

    /// O estado que cada token reescreve e que por isso não volta atrás sozinho: o do delta-net
    /// e a janela da convolução de cada camada linear, e o histórico da camada de n-gramas.
    fn recorrentes<'s>(st: &'s ResidentState<'_>) -> Vec<&'s Buf> {
        st.aux
            .iter()
            .filter_map(|la| la.delta.as_ref())
            .flat_map(|dn| [&dn.estado, &dn.janela])
            .chain(
                st.aux
                    .iter()
                    .filter_map(|la| la.indexer.as_ref())
                    .map(|i| &i.anel),
            )
            .chain(st.ple.iter().map(|p| &p.hist))
            .collect()
    }

    /// Aloca os buffers do snapshot na primeira chamada. `false` se a VRAM não deu — e aí
    /// a sessão segue sem snapshot, reprocessando na divergência como antes.
    fn alocar_snapshot(&self, st: &ResidentState) -> bool {
        let mut snap = st.snap.borrow_mut();
        if !snap.is_empty() {
            return true;
        }
        let d = &self.dev.device;
        for r in Self::recorrentes(st) {
            let Ok(b) = Buf::device(self.ctx, self.phys(), d, r.size) else {
                for b in snap.drain(..) {
                    b.destroy(d);
                }
                return false;
            };
            snap.push(b);
        }
        true
    }

    /// Volta ao último [`marcar_snapshot`]. `false` quando não há snapshot válido — e aí o
    /// chamador não tem alternativa senão reprocessar do zero.
    pub fn restaurar_snapshot(&self) -> bool {
        let Some(st) = self.state.as_ref() else {
            return false;
        };
        let Some(len) = st.snap_len.get() else {
            return false;
        };
        let snap = st.snap.borrow();
        let pares: Vec<(&Buf, &Buf)> = snap.iter().zip(Self::recorrentes(st)).collect();
        if !self.copiar_bufs(&pares) {
            return false;
        }
        // O KV-cache não precisa ser limpo: as posições a partir daqui serão reescritas
        // pelos tokens novos, e a atenção só olha `total_len` posições.
        *st.len.borrow_mut() = len;
        true
    }

    /// Copia `(origem, destino)` em um command buffer só e espera. Acontece entre
    /// requisições, com a GPU ociosa — é o mesmo caminho de `reset_len`.
    fn copiar_bufs(&self, pares: &[(&Buf, &Buf)]) -> bool {
        if pares.is_empty() {
            return true;
        }
        let d = &self.dev.device;
        // GPU ociosa entre sequências; buffers criados por nós, com tamanhos iguais.
        let _ = d.device_wait_idle();
        let cb_info = vk::CommandBufferAllocateInfo {
            command_pool: self.dev.cmd_pool,
            level: vk::CommandBufferLevel::PRIMARY,
            command_buffer_count: 1,
            ..Default::default()
        };
        let Ok(cbs) = d.allocate_command_buffers(&cb_info) else {
            return false;
        };
        let cmd = cbs[0];
        let begin = vk::CommandBufferBeginInfo {
            flags: vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT,
            ..Default::default()
        };
        let mut ok = false;
        if d.begin_command_buffer(cmd, &begin).is_ok() {
            for (src, dst) in pares {
                let region = vk::BufferCopy {
                    src_offset: 0,
                    dst_offset: 0,
                    size: src.size.min(dst.size),
                };
                d.cmd_copy_buffer(cmd, src.buffer, dst.buffer, &[region]);
            }
            ok = d.end_command_buffer(cmd).is_ok();
            let submit = vk::SubmitInfo {
                command_buffer_count: 1,
                p_command_buffers: &cmd,
                ..Default::default()
            };
            ok &= d
                .queue_submit(self.dev.queue, &[submit], vk::Fence::null())
                .is_ok();
            ok &= d.queue_wait_idle(self.dev.queue).is_ok();
        }
        d.free_command_buffers(self.dev.cmd_pool, &cbs);
        ok
    }

    /// Zera o comprimento do KV-cache (início de nova sequência).
    pub fn reset_len(&self) {
        if let Some(st) = self.state.as_ref() {
            *st.len.borrow_mut() = 0;
            // O snapshot pertence à sequência que acabou de ser descartada.
            st.snap_len.set(None);
            // O KV-cache da cabeça MTP é dela: o conteúdo não precisa ser zerado (o
            // `total_len` da atenção limita o que se lê), só o contador.
            if let Some(m) = st.cabeca() {
                *m.len.borrow_mut() = 0;
            }
            // Nas camadas de atenção linear não há comprimento de KV-cache para zerar: o
            // histórico está no estado recorrente e na janela da convolução, que precisam
            // voltar a zero — é o que representa "contexto vazio" nesta arquitetura.
            let d = &self.dev.device;
            let zerar = Self::recorrentes(st);
            if zerar.is_empty() {
                return;
            }
            // GPU ociosa entre sequências; buffers criados por nós.
            let _ = d.device_wait_idle();
            let cb_info = vk::CommandBufferAllocateInfo {
                command_pool: self.dev.cmd_pool,
                level: vk::CommandBufferLevel::PRIMARY,
                command_buffer_count: 1,
                ..Default::default()
            };
            let Ok(cbs) = d.allocate_command_buffers(&cb_info) else {
                return;
            };
            let cmd = cbs[0];
            let begin = vk::CommandBufferBeginInfo {
                flags: vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT,
                ..Default::default()
            };
            if d.begin_command_buffer(cmd, &begin).is_ok() {
                for buf in &zerar {
                    d.cmd_fill_buffer(cmd, buf.buffer, 0, buf.size, 0);
                }
                let _ = d.end_command_buffer(cmd);
                let submit = vk::SubmitInfo {
                    command_buffer_count: 1,
                    p_command_buffers: &cmd,
                    ..Default::default()
                };
                let _ = d.queue_submit(self.dev.queue, &[submit], vk::Fence::null());
                let _ = d.queue_wait_idle(self.dev.queue);
            }
            d.free_command_buffers(self.dev.cmd_pool, &cbs);
        }
    }

    /// Liga a passagem direta da saída deste shard para a entrada de `prox`, pela VRAM.
    pub(crate) fn ligar_p2p(&mut self, prox: &mut Self) -> Result<(), MatmulError> {
        let bytes = prox
            .state
            .as_ref()
            .map(|st| st.embd_stage.size * 2)
            .ok_or(MatmulError::Vulkan(vk::Result::ERROR_INITIALIZATION_FAILED))?;
        let (entrada, fd) = crate::p2p::exportar(self.ctx, prox.phys(), &prox.dev, bytes)?;
        match crate::p2p::importar(&self.dev, fd, bytes) {
            Ok(saida) => {
                self.p2p_saida = Some(saida);
                prox.p2p_entrada = Some(entrada);
                Ok(())
            }
            Err(e) => {
                entrada.destroy(&prox.dev.device);
                Err(e.into())
            }
        }
    }

    /// O corte do MTP em contexto fundo vem do custo da atenção densa no verify.
    pub(crate) fn mtp_compensa_em(&self, pos: usize) -> bool {
        self.state.as_ref().is_some_and(|st| st.qsa.is_some()) || llama_model::mtp_compensa(pos)
    }

    /// Com atenção esparsa o custo do bloco não cresce com o contexto, e o orçamento de
    /// `bloco_cabe` não se aplica.
    pub(crate) fn lote_cabe_em(&self, pos0: usize, n_tok: usize) -> bool {
        self.state.as_ref().is_some_and(|st| st.qsa.is_some()) || bloco_cabe(pos0, n_tok)
    }

    /// A saída deste shard vai direto para a VRAM da próxima GPU?
    pub(crate) fn envia_por_p2p(&self) -> bool {
        self.p2p_saida.is_some()
    }

    /// Slot do buffer P2P usado pelos próximos passos; os dois shards têm de combinar.
    pub(crate) fn usar_slot_p2p(&self, slot: usize) {
        self.p2p_slot.set(slot);
    }

    fn offset_p2p(&self, b: &Buf) -> vk::DeviceSize {
        b.size / 2 * self.p2p_slot.get() as vk::DeviceSize
    }

    /// Espera o fence do token **sondando**, sem dormir.
    ///
    /// Um `wait_for_fences` bloqueante entrega a thread ao escalonador do SO, que reduz o
    /// clock da CPU por baixa utilização e a deixa entrar em C-state profundo — o wakeup
    /// pela IRQ da GPU passa a custar milissegundos em vez de microssegundos. O custo é um
    /// núcleo ocupado enquanto a GPU trabalha; é o mesmo compromisso que o llama.cpp faz no
    /// seu laço de espera. Diagnóstico e números medidos em `docs/performance-tuning.md`.
    fn espera_fence(&self, st: &ResidentState<'_>) -> Result<(), MatmulError> {
        let d = &self.dev.device;
        let t0 = std::time::Instant::now();
        loop {
            // fence válido e submetido.
            if d.get_fence_status(st.token_fence)? {
                return Ok(());
            }
            // Um submit que passa do limite do driver (2 s no ring gfx, ver `cortar_submit`)
            // é resetado pelo kernel, e o fence dele pode nunca sinalizar: em 2026-09-26 o
            // processo girou 12 minutos a 99% de CPU com as GPUs paradas. Muito acima de
            // qualquer passo legítimo, isso é GPU perdida — falha alto em vez de girar.
            if t0.elapsed() > ESPERA_MAXIMA_FENCE {
                eprintln!(
                    "[gpu] GPU{}: o passo não terminou em {} s (reset do driver?)",
                    self.phys_idx,
                    ESPERA_MAXIMA_FENCE.as_secs()
                );
                return Err(MatmulError::Vulkan(vk::Result::ERROR_DEVICE_LOST));
            }
            std::hint::spin_loop();
        }
    }

    /// Regrava o command buffer do token, submete uma vez, espera o fence, lê os logits.
    #[cfg_attr(
        feature = "profiling",
        tracing::instrument(skip_all, name = "submit+fence")
    )]
    fn record_and_submit(
        &self,
        tokens: &[u32],
        pos: usize,
        x_in: Option<&[f32]>,
        modo: Modo,
    ) -> Result<Vec<f32>, MatmulError> {
        self.iniciar(tokens, pos, x_in, modo)?;
        self.concluir(tokens.len(), modo)
    }

    /// Grava o command buffer do passo e submete, sem esperar.
    fn iniciar(
        &self,
        tokens: &[u32],
        pos: usize,
        x_in: Option<&[f32]>,
        modo: Modo,
    ) -> Result<(), MatmulError> {
        self.gravar(tokens, pos, x_in, modo)?;
        self.submeter()
    }

    /// Grava o command buffer do passo; quem o põe na fila é [`Self::submeter`].
    fn gravar(
        &self,
        tokens: &[u32],
        pos: usize,
        x_in: Option<&[f32]>,
        modo: Modo,
    ) -> Result<(), MatmulError> {
        let st = self
            .state
            .as_ref()
            .ok_or(MatmulError::Vulkan(vk::Result::ERROR_INITIALIZATION_FAILED))?;
        let d = &self.dev.device;
        let cmd = st.token_cmd;

        // pool RESET_COMMAND_BUFFER; cmd não está em uso (fence do token anterior aguardado).
        d.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())?;
        let begin = vk::CommandBufferBeginInfo {
            flags: vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT,
            ..Default::default()
        };
        d.begin_command_buffer(cmd, &begin)?;
        // Antes da gravação: no prefill o primeiro submit sai de dentro dela.
        if let Some(p) = &self.pstate {
            p.em_uso(modo == Modo::Batch);
        }
        let t0 = std::time::Instant::now();
        let cmd = self.record_token(cmd, tokens, pos, x_in, modo)?;
        // cmd em gravação.
        d.end_command_buffer(cmd)?;
        if let Some(pf) = &st.prof {
            pf.host.borrow_mut()[0] += t0.elapsed().as_nanos() as u64;
        }
        self.cmd_gravado.set(Some(cmd));
        Ok(())
    }

    pub(crate) fn submeter(&self) -> Result<(), MatmulError> {
        let vazio = || MatmulError::Vulkan(vk::Result::ERROR_INITIALIZATION_FAILED);
        let st = self.state.as_ref().ok_or_else(vazio)?;
        let cmd = self.cmd_gravado.take().ok_or_else(vazio)?;
        let d = &self.dev.device;
        let t1 = std::time::Instant::now();

        let submit = vk::SubmitInfo {
            command_buffer_count: 1,
            p_command_buffers: &cmd,
            ..Default::default()
        };
        // fence resetado antes do submit; cmd válido.
        d.reset_fences(&[st.token_fence])?;
        d.queue_submit(self.dev.queue, &[submit], st.token_fence)?;
        self.em_voo.set(true);
        self.t_submit.set(Some(t1));
        Ok(())
    }

    /// Espera o passo submetido por [`Self::iniciar`] e lê a saída.
    fn concluir(&self, n_tok: usize, modo: Modo) -> Result<Vec<f32>, MatmulError> {
        let st = self
            .state
            .as_ref()
            .ok_or(MatmulError::Vulkan(vk::Result::ERROR_INITIALIZATION_FAILED))?;
        let espera = self.espera_fence(st);
        self.em_voo.set(false);
        espera?;
        let t_sub = self
            .t_submit
            .take()
            .map(|t| t.elapsed())
            .unwrap_or_default();
        let t2 = std::time::Instant::now();
        // O perfil do prefill acumula o bloco cheio; o do resto tem outra lista de ops.
        if modo != Modo::Batch || n_tok == st.cfg.n_batch {
            self.collect_prof(st, modo)?;
        }

        let len = if self.p2p_saida.is_some() {
            0 // já está na VRAM da próxima GPU
        } else if st.cfg.shard.is_last() {
            if modo == Modo::Verify {
                st.cfg.vocab * VERIFY_TOK
            } else {
                st.cfg.vocab
            }
        } else {
            st.cfg.largura() * n_tok
        };
        // O mapa é persistente (feito uma vez na construção): `vkMapMemory`/`vkUnmapMemory`
        // a cada token são dois ioctls no caminho crítico, e o vocabulário do 32B faz esse
        // caminho rodar com 608 KB.
        //
        // `Mapa::ler` copia sem zerar antes: `vec![0.0; len]` zeraria os 608 KB (calloc)
        // só para a cópia sobrescrever tudo. logits_host é host-coherent e a cópia já
        // terminou (fence aguardado acima).
        let out = st.logits_mapa.ler::<f32>(len);
        if let Some(pf) = &st.prof {
            let mut h = pf.host.borrow_mut();
            h[1] += t_sub.as_nanos() as u64;
            h[2] += t2.elapsed().as_nanos() as u64;
        }
        Ok(out)
    }
}

impl llama_model::GpuResidentDecode for ResidentForward<'_> {
    fn mtp_compensa(&self, pos: usize) -> bool {
        self.mtp_compensa_em(pos)
    }
    fn decode(&self, token: u32, pos: usize) -> Result<Vec<f32>, llama_model::ModelError> {
        let logits = self
            .record_and_submit(&[token], pos, None, Modo::Decode)
            .map_err(|e| llama_model::ModelError::Gpu(e.to_string()))?;
        if let Some(st) = self.state.as_ref() {
            *st.len.borrow_mut() = pos + 1;
        }
        Ok(logits)
    }
    fn batch_size(&self) -> usize {
        self.state.as_ref().map_or(1, |st| st.cfg.n_batch)
    }
    fn tamanhos_resto(&self) -> Vec<usize> {
        self.state.as_ref().map_or_else(Vec::new, |st| {
            st.planos_resto.iter().map(|(n, _, _)| *n).collect()
        })
    }
    fn lote_cabe(&self, pos0: usize, n_tok: usize) -> bool {
        self.lote_cabe_em(pos0, n_tok)
    }
    fn decode_batch(
        &self,
        tokens: &[u32],
        pos0: usize,
    ) -> Result<Vec<f32>, llama_model::ModelError> {
        self.decode_shard_batch(tokens, pos0, None)
            .map_err(|e| llama_model::ModelError::Gpu(e.to_string()))
    }
    fn tem_mtp(&self) -> bool {
        ResidentForward::tem_mtp(self)
    }
    fn propor_mtp(&self, token: u32, hidden_idx: usize) -> Result<u32, llama_model::ModelError> {
        // Shard único: a tabela de embedding e a cabeça moram na mesma GPU.
        let emb = self
            .linha_embd(token)
            .ok_or_else(|| llama_model::ModelError::Gpu(format!("token {token} fora da tabela")))?;
        ResidentForward::propor_mtp(self, &emb, hidden_idx)
            .map_err(|e| llama_model::ModelError::Gpu(e.to_string()))
    }
    fn decode_verify(
        &self,
        tokens: &[u32; VERIFY_TOK],
        pos0: usize,
    ) -> Result<Vec<f32>, llama_model::ModelError> {
        self.verify_shard(tokens, pos0, None)
            .map_err(|e| llama_model::ModelError::Gpu(e.to_string()))
    }
    fn rollback_verify(&self, manter: usize) -> Result<(), llama_model::ModelError> {
        ResidentForward::rollback_verify(self, manter)
            .map_err(|e| llama_model::ModelError::Gpu(e.to_string()))
    }
    /// Zera o comprimento do KV-cache **e** o estado recorrente das camadas lineares.
    ///
    /// Recuar só o comprimento bastava enquanto todas as camadas eram de atenção: os slots
    /// do cache são reescritos pelos tokens novos. No qwen35 o histórico das 48 camadas
    /// delta-net está num estado que ninguém sobrescreve, e uma sequência nova começando
    /// sobre o estado da anterior gera texto influenciado por ela.
    fn reset(&self) {
        self.reset_len();
    }
    fn marcar(&self) -> bool {
        self.marcar_snapshot()
    }
    fn restaurar(&self) -> bool {
        self.restaurar_snapshot()
    }
}

impl Drop for ResidentForward<'_> {
    fn drop(&mut self) {
        let d = &self.dev.device;
        // GPU ociosa antes de liberar.
        let _ = d.device_wait_idle();
        for b in [&self.p2p_entrada, &self.p2p_saida].into_iter().flatten() {
            b.destroy(d);
        }
        if let Some(st) = self.state.take() {
            // mapeada uma vez na construção e nunca desmapeada até aqui.
            d.unmap_memory(st.logits_host.mem);
            if let Some(pf) = &st.prof {
                // pool criado por nós; GPU ociosa (device_wait_idle acima).
                d.destroy_query_pool(pf.pool, None);
            }
            for lq in st.qw {
                match lq.mixer {
                    MixerQ::Attn {
                        attn_q,
                        attn_k,
                        attn_v,
                        attn_output,
                    } => {
                        attn_q.gpu.destroy(d);
                        attn_k.gpu.destroy(d);
                        attn_v.gpu.destroy(d);
                        attn_output.gpu.destroy(d);
                    }
                    MixerQ::Delta {
                        attn_qkv,
                        attn_gate,
                        ssm_out,
                    } => {
                        attn_qkv.gpu.destroy(d);
                        attn_gate.gpu.destroy(d);
                        ssm_out.gpu.destroy(d);
                    }
                }
                lq.ffn_gate.gpu.destroy(d);
                lq.ffn_up.gpu.destroy(d);
                lq.ffn_down.gpu.destroy(d);
                for h in lq.hc.into_iter().flatten() {
                    h.down.gpu.destroy(d);
                    h.up.gpu.destroy(d);
                }
                if let Some(m) = lq.moe {
                    m.gate_exps.gpu.destroy(d);
                    m.up_exps.gpu.destroy(d);
                    m.down_exps.gpu.destroy(d);
                }
            }
            if let Some(w) = st.output_w {
                w.gpu.destroy(d);
            }
            if let Some(m) = &st.moe {
                for b in [
                    &m.logits, &m.ids, &m.w, &m.g, &m.u, &m.act, &m.xq, &m.xd, &m.y, &m.mapa,
                ] {
                    b.destroy(d);
                }
            }
            for b in st.snap.borrow().iter() {
                b.destroy(d);
            }
            if let Some(h) = &st.hc {
                h.lo.destroy(d);
                h.gate.destroy(d);
            }
            for b in st
                .ple
                .iter()
                .flat_map(|p| p.bufs().into_iter().chain(&p.hist_snap))
            {
                b.destroy(d);
            }
            for b in st.kcache.iter().chain(&st.vcache) {
                b.destroy(d);
            }
            if let Some(q) = &st.qsa {
                for b in [&q.q, &q.k, &q.nota, &q.sel] {
                    b.destroy(d);
                }
                if let Some(u) = &q.uniao {
                    for b in [&u.bits, &u.vaga, &u.lista, &u.k, &u.v] {
                        b.destroy(d);
                    }
                }
            }
            if let Some(h) = st.hc_final {
                h.down.gpu.destroy(d);
                h.up.gpu.destroy(d);
            }
            for la in st.aux {
                la.attn_norm.destroy(d);
                la.ffn_norm.destroy(d);
                for b in [&la.q_norm, &la.k_norm].into_iter().flatten() {
                    b.destroy(d);
                }
                if let Some(dn) = &la.delta {
                    for b in [
                        &dn.conv1d, &dn.adt, &dn.alpha, &dn.beta, &dn.norm, &dn.estado, &dn.janela,
                    ] {
                        b.destroy(d);
                    }
                    for b in dn.estado_snap.iter().chain(dn.janela_snap.iter()) {
                        b.destroy(d);
                    }
                }
                if let Some(b) = la.q_bias {
                    b.destroy(d);
                }
                if let Some(b) = la.k_bias {
                    b.destroy(d);
                }
                if let Some(b) = la.v_bias {
                    b.destroy(d);
                }
                if let Some(b) = la.roteador {
                    b.destroy(d);
                }
                if let Some(i) = la.indexer {
                    for b in [
                        &i.q_proj, &i.k_proj, &i.q_norm, &i.k_norm, &i.anel, &i.chaves,
                    ] {
                        b.destroy(d);
                    }
                }
            }
            for b in [
                &st.output_norm_buf,
                &st.freq_buf,
                &st.embd_stage,
                &st.b_x,
                &st.b_q,
                &st.b_k,
                &st.b_v,
                &st.b_proj,
                &st.b_gate,
                &st.b_up,
                &st.b_logits,
                &st.b_ffn,
                &st.b_xq,
                &st.b_xd,
                &st.logits_host,
            ] {
                b.destroy(d);
            }
            if let Some(m) = st.mtp_qwen4 {
                for b in m.bufs() {
                    b.destroy(d);
                }
                for w in [m.eh_proj, m.hc_final.down, m.hc_final.up] {
                    w.gpu.destroy(d);
                }
            }
            if let Some(m) = st.mtp {
                for w in [
                    m.eh_proj,
                    m.attn_q,
                    m.attn_k,
                    m.attn_v,
                    m.attn_output,
                    m.ffn_gate,
                    m.ffn_up,
                    m.ffn_down,
                ] {
                    w.gpu.destroy(d);
                }
                for b in [
                    &m.enorm,
                    &m.hnorm,
                    &m.shared_head_norm,
                    &m.attn_norm,
                    &m.ffn_norm,
                    &m.emb_stage,
                    &m.b_emb,
                    &m.b_h,
                    &m.b_eh,
                    &m.b_x,
                    &m.b_ffn,
                    &m.kcache,
                    &m.vcache,
                ] {
                    b.destroy(d);
                }
                for b in m.q_norm.iter().chain(m.k_norm.iter()) {
                    b.destroy(d);
                }
            }
            // Os chunks dos pesos por último: os buffers acima apontavam para dentro deles.
            let mut pesos_mem = st.pesos_mem;
            pesos_mem.cleanup(d);
            // token_cmd/token_fence criados por nós; GPU ociosa.
            d.free_command_buffers(self.dev.cmd_pool, &[st.token_cmd]);
            if let Some(ad) = &st.adiantamento {
                d.free_command_buffers(self.dev.cmd_pool, &[ad.guardar]);
                d.free_command_buffers(self.dev.cmd_pool, &ad.voltar);
                for b in &ad.bufs {
                    b.destroy(d);
                }
            }
            if !st.rollback_cmds.is_empty() {
                d.free_command_buffers(self.dev.cmd_pool, &st.rollback_cmds);
            }
            if !st.lote_cmds.is_empty() {
                d.free_command_buffers(self.dev.cmd_pool, &st.lote_cmds);
            }
            d.destroy_fence(st.token_fence, None);
        }

        // pool/pipelines criados por nós.
        d.destroy_descriptor_pool(self.desc_pool, None);
        // Todas as pipelines da struct: a lista antiga cobria 8 das 31, e as outras só
        // morriam com o device.
        for p in [
            &self.matvec,
            &self.quantize_x,
            &self.matvec_q5k,
            &self.matvec_q6k,
            &self.matvec_q4k,
            &self.matvec_b,
            &self.matvec_q5k_b,
            &self.matvec_q6k_b,
            &self.matvec_q4k_b,
            &self.mul_mm_q4k,
            &self.matvec_v,
            &self.matvec_q5k_v,
            &self.matvec_q6k_v,
            &self.matvec_q4k_v,
            &self.rmsnorm,
            &self.norm_fused,
            &self.norm_p2,
            &self.rope,
            &self.kv_pack,
            &self.attention,
            &self.attention_split,
            &self.attention_split16,
            &self.attn_reduce,
            &self.swiglu_quant,
            &self.add,
            &self.delta_net,
            &self.dn_conv,
            &self.dn_gates,
            &self.dn_norm,
            &self.dn_l2_qk,
            &self.gate_quant,
        ] {
            // handles criados por nós, ordem inversa.
            d.destroy_pipeline(p.pipeline, None);
            d.destroy_pipeline_layout(p.layout, None);
            d.destroy_descriptor_set_layout(p.desc_set_layout, None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::slots_kv;

    /// No qwen35 três de cada quatro camadas são delta-net: elas guardam estado
    /// recorrente de tamanho fixo e **não** usam KV-cache. Numerar o cache por camada
    /// global reservaria 4× a memória necessária — 17 GB em vez de 4,4 GB num ctx de 32k.
    #[test]
    fn slots_kv_so_numera_as_camadas_de_atencao() {
        let padrao = [false, false, false, true, false, false, false, true];

        let (slots, total) = slots_kv(padrao);

        assert_eq!(total, 2, "8 camadas do qwen35 têm 2 de atenção");
        assert_eq!(slots.get(3), Some(&Some(0)));
        assert_eq!(slots.get(7), Some(&Some(1)));
        assert_eq!(slots.first(), Some(&None), "delta-net não ocupa slot");
    }

    /// Modelo denso (Qwen2/2.5): slot == camada, nada muda em relação ao layout antigo.
    #[test]
    fn slots_kv_no_modelo_denso_e_a_identidade() {
        let (slots, total) = slots_kv([true, true, true]);

        assert_eq!(total, 3);
        assert_eq!(slots, vec![Some(0), Some(1), Some(2)]);
    }

    /// A largura que o tile do GEMM cobre. O mesmo predicado decide o `COLS` com que a
    /// pipeline é compilada e se o plano emite `MulMmQ4K`; se os dois discordassem, o
    /// dispatch rodaria com um tile de outra largura. O decode (`cols = 1`) e a projeção de
    /// logits têm de ficar de fora sempre.
    #[test]
    fn largura_do_tile_do_gemm() {
        use super::gemm_largura_ok;
        for cols in [8usize, 16, 24, 32, 64] {
            assert!(
                gemm_largura_ok(cols),
                "{cols} é múltiplo de 8 e cabe no tile"
            );
        }
        for cols in [0usize, 1, 4, 12, 72] {
            assert!(!gemm_largura_ok(cols), "{cols} não cabe no tile");
        }
    }
}
