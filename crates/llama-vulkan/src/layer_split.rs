//! Layer-split entre GPUs: cada uma executa uma faixa contígua de camadas.
//!
//! Entre um shard e o seguinte passa apenas a **stream residual** (`n_embd` floats,
//! ~20 KB), uma vez por token. É o que distingue esta abordagem do tensor-parallel, que
//! exigiria 2 all-reduces por camada — 96 sincronizações por token no Qwen2.5-14B, contra
//! 1 aqui. Medimos 59.3 µs por sincronização neste hardware (`spike.rs`), então o custo é
//! ~0.06 ms/token: ruído perto dos ~36 ms de um token do 14B.
//!
//! O ganho não é velocidade — é **capacidade**. Um modelo de 20–28 GiB não cabe nos 16 GiB
//! de uma MI50; dividido em duas, cabe. Os modelos que rodam rápido nesta máquina
//! (Qwen3.6-27B, 35B-A3B) estão todos nessa faixa.

use crate::device::VulkanContext;
use crate::matmul::MatmulError;
use crate::resident_forward::{ResidentForward, Shard};
use llama_model::{GpuAuxWeights, GpuRawWeights, HIDDEN_CABECA, LlamaConfig, VERIFY_TOK};
use std::cell::RefCell;

/// Decode dividido por camadas entre N GPUs.
pub struct LayerSplitForward<'ctx> {
    shards: Vec<ResidentForward<'ctx>>,
    /// A janela do MTP que a primeira GPU já está processando — ver `decode_verify`.
    adiantada: RefCell<Option<Adiantada>>,
}

/// Janela proposta pela cabeça MTP enquanto a anterior ainda era conferida.
struct Adiantada {
    tokens: [u32; VERIFY_TOK],
    pos0: usize,
}

impl<'ctx> LayerSplitForward<'ctx> {
    /// Divide `config.n_layer` entre os devices **proporcionalmente à VRAM livre**, como o
    /// llama.cpp faz em `llama_model::load_tensors`. Divisão por contagem igual seria pior
    /// aqui: a GPU que roda o display tem ~1.6 GB a menos, e estourar a VRAM dela empurra
    /// pesos para GTT — medimos 95 GB/s contra 714 GB/s quando isso acontece.
    pub fn new(
        ctx: &'ctx VulkanContext,
        config: &LlamaConfig,
        raw: &GpuRawWeights,
        aux: &'ctx GpuAuxWeights<'ctx>,
    ) -> Result<Self, MatmulError> {
        Self::new_com(ctx, config, raw, aux, false)
    }

    /// Como [`Self::new`], com o multi-token prediction ligado em todos os shards.
    ///
    /// A cabeça em si só é montada no **último** shard, que é o que tem a norma final e
    /// portanto o hidden que ela combina com o embedding — mas os snapshots do estado
    /// recorrente são de cada shard, porque as camadas lineares estão divididas entre eles.
    pub fn new_com(
        ctx: &'ctx VulkanContext,
        config: &LlamaConfig,
        raw: &GpuRawWeights,
        aux: &'ctx GpuAuxWeights<'ctx>,
        mtp: bool,
    ) -> Result<Self, MatmulError> {
        let devs = ctx.amd_compute_devices();
        if devs.len() < 2 {
            return Err(MatmulError::Vulkan(vk::Result::ERROR_FEATURE_NOT_PRESENT));
        }
        // `LLAMA_RS_SPLIT=N` fixa a fronteira entre as duas GPUs em vez de derivá-la da VRAM
        // livre. A VRAM livre varia com o que mais estiver no device, então o ponto de corte
        // muda entre execuções (30/34 numa, 31/33 na outra) e desloca o tempo por token em
        // alguns por cento — o bastante para afogar o efeito do que se está medindo.
        let boundaries = match std::env::var("LLAMA_RS_SPLIT")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n > 0 && n < config.n_layer && devs.len() == 2)
        {
            Some(n) => vec![(0, n), (n, config.n_layer)],
            None => {
                // Reserva por device antes de proporcionalizar: 2 GiB na GPU que dirige o
                // monitor, 500 MiB na outra (`VulkanPhysicalDevice::margem_vram`) — um device
                // sem VRAM livre nenhuma pode travar a sessão gráfica. Aqui a margem só pesa
                // na proporção; quem a garante é a conferência no fim de `new_shard_com`.
                let free: Vec<u64> = devs
                    .iter()
                    .map(|p| {
                        p.free_device_memory(ctx)
                            .unwrap_or(1)
                            .saturating_sub(p.margem_vram())
                            .max(1)
                    })
                    .collect();
                // Com limites de potência diferentes (a card1 desta máquina a 110 W, a outra
                // a 190 W), a placa mais fraca roda as mesmas ops do prefill ~1,5× mais
                // devagar, e no pipeline o bloco anda no passo da mais lenta: as camadas vão
                // na proporção da potência, se couberem na VRAM.
                let pot: Vec<Option<u64>> = devs.iter().map(|p| p.limite_potencia_w()).collect();
                let por_potencia = match (pot.as_slice(), free.as_slice()) {
                    ([Some(p0), Some(p1)], [f0, f1]) => {
                        let kv = (config.n_head_kv * config.head_dim * config.ctx * 2 * 2) as u64;
                        let bytes: Vec<u64> = raw
                            .layers
                            .iter()
                            .enumerate()
                            .map(|(l, c)| {
                                let atencao =
                                    !config.delta_net.as_ref().is_some_and(|d| d.eh_linear(l));
                                c.bytes_totais() as u64 + if atencao { kv } else { 0 }
                            })
                            .collect();
                        ponto_por_potencia(
                            [*p0, *p1],
                            &bytes,
                            raw.output.bytes.len() as u64,
                            [*f0, *f1],
                        )
                    }
                    _ => None,
                };
                // No Qwen4 o que sobra de VRAM vira KV-cache, e o que não couber vai para a RAM:
                // a mesma folga nas duas placas é a que põe mais camadas de KV na VRAM.
                let por_folga = match (free.as_slice(), config.qwen4.is_some()) {
                    ([f0, f1], true) => {
                        let bytes: Vec<u64> =
                            raw.layers.iter().map(|c| c.bytes_totais() as u64).collect();
                        // A cabeça MTP mora na segunda, com a projeção de saída.
                        let cabeca = raw.mtp.as_ref().filter(|_| mtp);
                        let extra = raw.output.bytes.len()
                            + cabeca.map_or(0, |m| m.layer.bytes_totais() + m.eh_proj.bytes.len());
                        Some(ponto_por_folga(&bytes, extra as u64, [*f0, *f1]))
                    }
                    _ => None,
                };
                match por_folga.or(por_potencia) {
                    Some(n) => vec![(0, n), (n, config.n_layer)],
                    None => Self::split_points(&free, config.n_layer),
                }
            }
        };

        // Uma thread por device: cada shard tem a sua fila, a sua command pool e o seu
        // staging, então as duas cargas não se cruzam em nada do Vulkan — e são vários
        // segundos de repack e cópia cada uma. Em série, uma GPU fica ociosa esperando a
        // outra terminar de subir os pesos dela.
        let shards = std::thread::scope(|escopo| {
            let threads: Vec<_> = boundaries
                .iter()
                .enumerate()
                // GPU sem camadas (VRAM livre desprezível) não abre thread.
                .filter(|&(_, &(first, end))| first != end)
                .map(|(i, &(first, end))| {
                    escopo.spawn(move || {
                        ResidentForward::new_shard_com(
                            ctx,
                            config,
                            raw,
                            aux,
                            Shard {
                                device: i,
                                first_layer: first,
                                end_layer: end,
                                n_layer_total: config.n_layer,
                            },
                            mtp,
                        )
                    })
                })
                .collect();
            let mut out = Vec::with_capacity(threads.len());
            for t in threads {
                // Pânico na thread de carga vira erro aqui: sem os pesos não há backend.
                let r = t
                    .join()
                    .map_err(|_| MatmulError::Vulkan(vk::Result::ERROR_INITIALIZATION_FAILED))?;
                out.push(r?);
            }
            Ok::<_, MatmulError>(out)
        })?;
        let mut shards = shards;
        if crate::p2p::pedido()
            && let [a, b] = shards.as_mut_slice()
            && let Err(e) = a.ligar_p2p(b)
        {
            eprintln!("[gpu] sem P2P entre as GPUs ({e}); a stream residual passa pela RAM");
        }
        Ok(Self {
            shards,
            adiantada: RefCell::new(None),
        })
    }

    /// O que o shard seguinte recebe por parâmetro: nada, se a saída já foi por P2P.
    fn repassar(shard: &ResidentForward<'_>, saida: Vec<f32>) -> Option<Vec<f32>> {
        (!shard.envia_por_p2p()).then_some(saida)
    }

    /// Se há janela adiantada, desfaz e volta ao estado de depois da anterior inteira.
    fn descartar_adiantada(&self) -> Result<(), MatmulError> {
        match (self.adiantada.take(), self.shards.first()) {
            (Some(ad), Some(a)) => a.voltar_adiantada(VERIFY_TOK, ad.pos0 - VERIFY_TOK),
            _ => Ok(()),
        }
    }

    /// Verify com a primeira GPU uma janela à frente: enquanto ela processa a janela atual a
    /// segunda propõe os três tokens seguintes, e enquanto a segunda confere a atual a
    /// primeira já processa a proposta. Se tudo for aceito, o próximo verify só precisa da
    /// segunda metade.
    fn verify_adiantando(
        &self,
        [a, b]: [&ResidentForward<'ctx>; 2],
        tokens: &[u32; VERIFY_TOK],
        pos0: usize,
    ) -> Result<Vec<f32>, MatmulError> {
        a.usar_slot_p2p(0);
        a.gravar_verify(tokens, pos0, None)?;
        a.submeter()?;
        let mut prox = [0; VERIFY_TOK];
        let mut t = tokens[VERIFY_TOK - 1];
        for p in &mut prox {
            let emb = a
                .linha_embd(t)
                .ok_or(MatmulError::Vulkan(vk::Result::ERROR_FEATURE_NOT_PRESENT))?;
            *p = b.propor_mtp(&emb, HIDDEN_CABECA)?;
            t = *p;
        }
        b.usar_slot_p2p(0);
        // Com P2P a entrada já está na VRAM: a gravação não precisa esperar a primeira GPU.
        let direto = a.envia_por_p2p();
        if direto {
            b.gravar_verify(tokens, pos0, None)?;
        }
        let h = a.concluir_verify(pos0)?;
        if !direto {
            b.gravar_verify(tokens, pos0, Some(&h))?;
        }
        // A primeira submete antes da segunda, como em `prefill_blocos`.
        a.usar_slot_p2p(1);
        a.guardar_para_adiantar()?;
        a.gravar_verify(&prox, pos0 + VERIFY_TOK, None)?;
        a.submeter()?;
        *self.adiantada.borrow_mut() = Some(Adiantada {
            tokens: prox,
            pos0: pos0 + VERIFY_TOK,
        });
        b.submeter()?;
        b.concluir_verify(pos0)
    }

    /// A saída do último shard são os logits; as dos demais, a stream para o seguinte.
    fn em_serie(
        &self,
        mut passo: impl FnMut(&ResidentForward<'_>, Option<&[f32]>) -> Result<Vec<f32>, MatmulError>,
    ) -> Result<Vec<f32>, llama_model::ModelError> {
        self.descartar_adiantada()
            .map_err(|e| llama_model::ModelError::Gpu(e.to_string()))?;
        let mut carry: Option<Vec<f32>> = None;
        for shard in &self.shards {
            shard.usar_slot_p2p(0);
            let out = passo(shard, carry.as_deref())
                .map_err(|e| llama_model::ModelError::Gpu(e.to_string()))?;
            carry = Self::repassar(shard, out);
        }
        carry.ok_or_else(|| llama_model::ModelError::Gpu("nenhum shard".into()))
    }

    /// Fronteiras `[first, end)` por device, proporcionais a `free`.
    ///
    /// Ver também [`ponto_por_potencia`], que tem precedência quando as duas placas têm
    /// limites de potência diferentes.
    /// Extraído para poder ser testado sem GPU.
    pub(crate) fn split_points(free: &[u64], n_layer: usize) -> Vec<(usize, usize)> {
        let total: u128 = free.iter().map(|&f| u128::from(f)).sum::<u128>().max(1);
        let mut out = Vec::with_capacity(free.len());
        let mut acc: u128 = 0;
        let mut prev = 0usize;
        for (i, &f) in free.iter().enumerate() {
            acc += u128::from(f);
            // A última fronteira é fixada em n_layer para não perder camadas por arredondamento.
            let end = if i + 1 == free.len() {
                n_layer
            } else {
                usize::try_from(acc * n_layer as u128 / total).unwrap_or(n_layer)
            };
            let end = end.clamp(prev, n_layer);
            out.push((prev, end));
            prev = end;
        }
        out
    }

    /// Zonas de GPU de cada shard, com o rótulo da trilha (device + faixa de camadas).
    pub fn gpu_spans_by_track(&self) -> Vec<(String, Vec<crate::GpuSpan>)> {
        self.shards
            .iter()
            .map(|s| {
                let sh = s.shard();
                (
                    format!("GPU{} ({}..{})", sh.device, sh.first_layer, sh.end_layer),
                    s.gpu_spans(),
                )
            })
            .collect()
    }

    /// Perfil agregado de cada shard (no-op sem `LLAMA_RS_PROFILE=1`).
    pub fn print_profile(&self) {
        for s in &self.shards {
            let sh = s.shard();
            eprintln!(
                "[prof] GPU{} camadas {}..{}",
                sh.device, sh.first_layer, sh.end_layer
            );
            s.print_profile();
        }
        if std::env::var("LLAMA_RS_PROFILE").is_ok_and(|v| v != "0") {
            crate::resident_forward::imprimir_ram_do_processo();
        }
    }

    /// Rótulos das ops do plano do shard `s`.
    pub fn dbg_plano(&self, s: usize) -> Vec<&'static str> {
        self.shards
            .get(s)
            .map(|x| x.dbg_plano())
            .unwrap_or_default()
    }

    /// Stream residual do shard `s`, para diagnóstico.
    pub fn dbg_hidden(&self, s: usize) -> Option<Vec<f32>> {
        self.shards.get(s)?.dbg_hidden()
    }

    /// Buffer intermediário do caminho de atenção linear do shard `s`.
    pub fn dbg_dn_buf(&self, s: usize, nome: &str) -> Option<Vec<f32>> {
        self.shards.get(s)?.dbg_dn_buf(nome)
    }

    /// Estado recorrente da camada `l` do shard `s`, para diagnóstico.
    pub fn dbg_estado_delta(&self, s: usize, l: usize) -> Option<Vec<f32>> {
        self.shards.get(s)?.dbg_estado_delta(l)
    }

    /// Distribuição efetiva, para log: `(device, primeira, última+1)`.
    pub fn layout(&self) -> Vec<(usize, usize, usize)> {
        self.shards
            .iter()
            .map(|s| {
                let sh = s.shard();
                (sh.device, sh.first_layer, sh.end_layer)
            })
            .collect()
    }
}

impl llama_model::GpuResidentDecode for LayerSplitForward<'_> {
    fn mtp_compensa(&self, pos: usize) -> bool {
        self.shards.last().is_some_and(|s| s.mtp_compensa_em(pos))
    }

    fn decode(&self, token: u32, pos: usize) -> Result<Vec<f32>, llama_model::ModelError> {
        self.decode_batch(&[token], pos)
    }

    /// O batch atravessa os shards igual ao decode — a diferença é que a stream residual
    /// que passa entre as GPUs carrega os N tokens do bloco, não um só.
    fn decode_batch(
        &self,
        tokens: &[u32],
        pos0: usize,
    ) -> Result<Vec<f32>, llama_model::ModelError> {
        self.em_serie(|shard, x_in| shard.decode_shard_batch(tokens, pos0, x_in))
    }

    /// Pipeline de duas GPUs: enquanto a segunda processa o bloco k, a primeira já roda o
    /// k+1. Sequencial, cada GPU ficava parada a metade do prefill (medido no
    /// Qwen3.8-35B-A3B: 131 + 203 ms por bloco de 256, um depois do outro).
    fn prefill_blocos(
        &self,
        blocos: &[&[u32]],
        pos0: usize,
    ) -> Result<Vec<f32>, llama_model::ModelError> {
        let [a, b] = self.shards.as_slice() else {
            let mut logits = Vec::new();
            let mut pos = pos0;
            for bl in blocos {
                logits = self.decode_batch(bl, pos)?;
                pos += bl.len();
            }
            return Ok(logits);
        };
        self.descartar_adiantada()
            .map_err(|e| llama_model::ModelError::Gpu(e.to_string()))?;
        let pos: Vec<usize> = blocos
            .iter()
            .scan(pos0, |p, bl| {
                let ini = *p;
                *p += bl.len();
                Some(ini)
            })
            .collect();
        let erro = |e: crate::matmul::MatmulError| {
            a.aguardar_pendente();
            b.aguardar_pendente();
            llama_model::ModelError::Gpu(e.to_string())
        };
        let (Some(&primeiro), Some(&p0)) = (blocos.first(), pos.first()) else {
            return Ok(Vec::new());
        };
        // Slot k % 2 para o bloco k: enquanto a segunda GPU lê o do bloco k, a primeira só
        // escreve no do k-1, que a segunda já concluiu.
        a.usar_slot_p2p(0);
        a.iniciar_lote(primeiro, p0, None).map_err(erro)?;
        for k in 0..blocos.len() {
            let h = a.concluir_lote(pos[k], blocos[k].len()).map_err(erro)?;
            if k > 0 {
                // Só os logits do último bloco interessam.
                b.concluir_lote(pos[k - 1], blocos[k - 1].len())
                    .map_err(erro)?;
            }
            let h = Self::repassar(a, h);
            // A primeira GPU submete o k+1 **antes** de a segunda submeter o k. O kernel não
            // repassa `EXPLICIT_SYNC` ao dma-buf importado, então todo submit da primeira
            // espera o que a segunda já tiver na fila: na ordem inversa as duas rodavam em
            // série e o prefill caía de ~1450 para ~830 tok/s.
            if let (Some(prox), Some(&pp)) = (blocos.get(k + 1), pos.get(k + 1)) {
                a.usar_slot_p2p((k + 1) % 2);
                a.iniciar_lote(prox, pp, None).map_err(erro)?;
            }
            b.usar_slot_p2p(k % 2);
            b.iniciar_lote(blocos[k], pos[k], h.as_deref())
                .map_err(erro)?;
        }
        let ultimo = blocos.len() - 1;
        b.concluir_lote(pos[ultimo], blocos[ultimo].len())
            .map_err(erro)
    }

    /// Todos os shards decidem o mesmo bloco (`batch_do_modelo` olha o modelo inteiro).
    fn batch_size(&self) -> usize {
        self.shards
            .first()
            .map_or(1, llama_model::GpuResidentDecode::batch_size)
    }
    fn tamanhos_resto(&self) -> Vec<usize> {
        self.shards
            .first()
            .map_or_else(Vec::new, llama_model::GpuResidentDecode::tamanhos_resto)
    }
    fn lote_cabe(&self, pos0: usize, n_tok: usize) -> bool {
        self.shards
            .first()
            .is_none_or(|s| s.lote_cabe_em(pos0, n_tok))
    }

    fn reset(&self) {
        // O estado vai a zero de qualquer jeito: basta a GPU ter terminado.
        if self.adiantada.take().is_some()
            && let Some(a) = self.shards.first()
        {
            a.aguardar_pendente();
        }
        for shard in &self.shards {
            shard.reset_len();
        }
    }

    /// O snapshot é por shard: cada GPU guarda o estado das camadas que ela executa. Só
    /// vale se **todos** aceitarem — meia sequência recuada é pior que reprocessar. Daí o
    /// `&` no lugar de `&&`: todos os shards têm de ser visitados de qualquer jeito.
    fn marcar(&self) -> bool {
        self.descartar_adiantada().is_ok()
            && self
                .shards
                .iter()
                .fold(true, |ok, s| ok & s.marcar_snapshot())
    }
    fn restaurar(&self) -> bool {
        self.descartar_adiantada().is_ok()
            && self
                .shards
                .iter()
                .fold(true, |ok, s| ok & s.restaurar_snapshot())
    }

    /// A cabeça mora no último shard — é dele o hidden que ela consome.
    fn tem_mtp(&self) -> bool {
        self.shards.last().is_some_and(ResidentForward::tem_mtp)
    }

    /// A tabela de embedding só existe no **primeiro** shard (nos demais seriam 5 GB de
    /// RAM sem uso), e a cabeça mora no último: a linha do token atravessa as duas GPUs
    /// pelo host, 20 KB por passo.
    fn propor_mtp(&self, token: u32, hidden_idx: usize) -> Result<u32, llama_model::ModelError> {
        let erro = |m: String| llama_model::ModelError::Gpu(m);
        let primeiro = self
            .shards
            .first()
            .ok_or_else(|| erro("nenhum shard".to_owned()))?;
        let ultimo = self
            .shards
            .last()
            .ok_or_else(|| erro("nenhum shard".to_owned()))?;
        let emb = primeiro
            .linha_embd(token)
            .ok_or_else(|| erro(format!("token {token} fora da tabela")))?;
        ultimo
            .propor_mtp(&emb, hidden_idx)
            .map_err(|e| erro(e.to_string()))
    }

    /// O verify atravessa os shards como o batch: a stream residual que passa entre as
    /// GPUs carrega os tokens do bloco, e só o último devolve logits.
    fn decode_verify(
        &self,
        tokens: &[u32; llama_model::VERIFY_TOK],
        pos0: usize,
    ) -> Result<Vec<f32>, llama_model::ModelError> {
        let erro = |e: MatmulError| {
            for s in &self.shards {
                s.aguardar_pendente();
            }
            llama_model::ModelError::Gpu(e.to_string())
        };
        if let [a, b] = self.shards.as_slice() {
            let pronta = self
                .adiantada
                .borrow()
                .as_ref()
                .is_some_and(|ad| ad.tokens == *tokens && ad.pos0 == pos0);
            if pronta {
                self.adiantada.take();
                let h = a.concluir_verify(pos0).map_err(erro)?;
                b.usar_slot_p2p(1);
                let h = Self::repassar(a, h);
                return b.verify_shard(tokens, pos0, h.as_deref()).map_err(erro);
            }
            if a.pode_adiantar() && b.tem_mtp() && b.cabem(pos0 + 2 * VERIFY_TOK) {
                self.descartar_adiantada().map_err(erro)?;
                return self.verify_adiantando([a, b], tokens, pos0).map_err(erro);
            }
        }
        self.em_serie(|shard, x_in| shard.verify_shard(tokens, pos0, x_in))
    }

    fn adiantada(&self, token: u32, pos: usize) -> Option<[u32; VERIFY_TOK - 1]> {
        let ad = self.adiantada.borrow();
        let ad = ad.as_ref()?;
        let [t, propostas @ ..] = ad.tokens;
        (t == token && ad.pos0 == pos).then_some(propostas)
    }

    /// O estado recorrente está dividido entre os shards: todos desfazem os rejeitados.
    fn rollback_verify(&self, manter: usize) -> Result<(), llama_model::ModelError> {
        let mut resto = self.shards.as_slice();
        if let (Some(ad), [a, demais @ ..]) = (self.adiantada.take(), resto) {
            a.voltar_adiantada(manter, ad.pos0 - VERIFY_TOK)
                .map_err(|e| llama_model::ModelError::Gpu(e.to_string()))?;
            resto = demais;
        }
        for shard in resto {
            shard
                .rollback_verify(manter)
                .map_err(|e| llama_model::ModelError::Gpu(e.to_string()))?;
        }
        Ok(())
    }
}

use ash::vk;

/// Fronteira entre duas GPUs na proporção dos limites de potência `pot` (W), ou `None`
/// quando os limites são parecidos (menos de 10% de diferença — fica a divisão por VRAM) ou
/// quando a divisão não cabe: `bytes[l]` é o que a camada `l` ocupa (pesos e KV), a última
/// GPU leva também `extra_ultimo` (a projeção de vocabulário), e cada lado guarda 1 GiB de
/// folga para ativações e buffers sobre a VRAM livre `livre`.
pub(crate) fn ponto_por_potencia(
    pot: [u64; 2],
    bytes: &[u64],
    extra_ultimo: u64,
    livre: [u64; 2],
) -> Option<usize> {
    let (p0, p1) = (pot[0].max(1), pot[1].max(1));
    if p0.max(p1) * 10 < p0.min(p1) * 11 {
        return None;
    }
    let n_layer = bytes.len();
    let n = ((n_layer as u64 * p0 + (p0 + p1) / 2) / (p0 + p1)) as usize;
    let n = n.clamp(1, n_layer.saturating_sub(1));
    const FOLGA: u64 = 1 << 30;
    let lado0: u64 = bytes[..n].iter().sum::<u64>() + FOLGA;
    let lado1: u64 = bytes[n..].iter().sum::<u64>() + extra_ultimo + FOLGA;
    (lado0 <= livre[0] && lado1 <= livre[1]).then_some(n)
}

/// Fronteira que deixa as duas GPUs com a folga de VRAM mais parecida: `bytes[l]` por camada,
/// `extra_ultimo` na segunda.
pub(crate) fn ponto_por_folga(bytes: &[u64], extra_ultimo: u64, livre: [u64; 2]) -> usize {
    let total: u64 = bytes.iter().sum::<u64>() + extra_ultimo;
    let mut antes = 0u64;
    let mut melhor = (i128::MAX, 1);
    for (n, camada) in (1..bytes.len()).zip(bytes) {
        antes += camada;
        let folga0 = i128::from(livre[0]) - i128::from(antes);
        let folga1 = i128::from(livre[1]) - i128::from(total - antes);
        melhor = melhor.min(((folga0 - folga1).abs(), n));
    }
    melhor.1
}

#[cfg(test)]
mod tests {
    use super::LayerSplitForward as L;

    #[test]
    fn potencia_diferente_desloca_camadas_para_a_placa_mais_forte() {
        let gib = 1u64 << 30;
        // 190 W contra 110 W: 63% das 40 camadas na primeira.
        assert_eq!(
            super::ponto_por_potencia([190, 110], &[gib / 4; 40], gib / 2, [15 * gib, 14 * gib]),
            Some(25)
        );
        // Potências parecidas: fica a divisão por VRAM.
        assert_eq!(
            super::ponto_por_potencia([190, 180], &[gib / 4; 40], 0, [15 * gib, 15 * gib]),
            None
        );
        // Não cabe na placa mais forte: fica a divisão por VRAM.
        assert_eq!(
            super::ponto_por_potencia([190, 110], &[gib / 2; 40], 0, [12 * gib, 16 * gib]),
            None
        );
    }

    #[test]
    fn folga_igual_desconta_a_projecao_da_segunda() {
        let gib = 1u64 << 30;
        assert_eq!(super::ponto_por_folga(&[gib; 10], 0, [16 * gib; 2]), 5);
        assert_eq!(
            super::ponto_por_folga(&[gib; 10], 2 * gib, [16 * gib; 2]),
            6
        );
        assert_eq!(
            super::ponto_por_folga(&[gib; 10], 0, [14 * gib, 16 * gib]),
            4
        );
    }

    #[test]
    fn divide_proporcional_a_vram_livre() {
        // VRAM igual -> metade das camadas em cada.
        assert_eq!(L::split_points(&[16, 16], 48), vec![(0, 24), (24, 48)]);
        // A GPU do display tem menos livre -> recebe menos camadas.
        assert_eq!(L::split_points(&[14, 16], 48), vec![(0, 22), (22, 48)]);
        // Nenhuma camada se perde por arredondamento.
        for free in [[1u64, 7], [3, 5], [9, 1], [1, 1]] {
            let p = L::split_points(&free, 47);
            assert_eq!(p[0].0, 0);
            assert_eq!(p.last().unwrap().1, 47, "free={free:?}");
            assert_eq!(p[0].1, p[1].0, "faixas contiguas, free={free:?}");
        }
    }

    #[test]
    fn gpu_sem_vram_livre_nao_recebe_camadas() {
        let p = L::split_points(&[0, 16], 48);
        assert_eq!(p[0], (0, 0), "GPU sem VRAM livre fica sem camadas");
        assert_eq!(p[1], (0, 48));
    }

    #[test]
    fn tres_devices() {
        let p = L::split_points(&[16, 16, 16], 48);
        assert_eq!(p, vec![(0, 16), (16, 32), (32, 48)]);
    }
}
