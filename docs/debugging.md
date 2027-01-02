# Debugging e profiling

## Perfil por operação

```bash
LLAMA_RS_PROFILE=1 ./target/release/llama-cli -m modelo.gguf -p "..." --gpu-layer-split --timings
```

Imprime ms/token por operação de GPU (matvec, attention, norm, ...) e o custo de host por fase
(gravação do command buffer, submit+fence, leitura do resultado) — ver `LayerSplitForward::print_profile`.
Também a VRAM que o processo ocupa em cada GPU (e a livre, contra a margem de
`VulkanPhysicalDevice::margem_vram`) e o pico e o atual de RAM do processo (`VmHWM`/`VmRSS`).

## Timeline cronológica CPU + GPU

```bash
cargo build --release -p llama-cli --features "gpu profiling"
LLAMA_RS_PROFILE=1 ./target/release/llama-cli -m modelo.gguf -p "..." -n 8 \
    --gpu-resident --trace /tmp/t.json
```

Abre em <https://ui.perfetto.dev>. Produz trilhas separadas e alinhadas no mesmo eixo de tempo:

- **CPU** — `carregar_modelo`, `subir_pesos`, `shard`, `gravar_cmdbuf`, `submit+fence`
- **uma trilha por GPU** — cada `matvec`, `rmsnorm`, `attention`, `add`... do token

As zonas de GPU caem **dentro** da janela de `submit+fence`, que é o ponto: um span de CPU em
volta de `vkQueueSubmit` mede o custo de *enfileirar*, não de *executar* — sozinho, mostraria só
uma barra opaca de dezenas de ms.

`LLAMA_RS_TRACE_TOKENS=N` limita quantos tokens entram no arquivo (padrão 8). Sem a feature
`profiling` nenhum código de instrumentação entra no binário — custo zero em produção.

## Captura RGP (RADV)

Para saber *por que* um dispatch é lento (ocupação de wave, instruction timing) sem escrever
código — a captura de RGP embutida no driver Mesa/RADV:

```bash
MESA_VK_TRACE=rgp MESA_VK_TRACE_PER_SUBMIT=1 MESA_VK_TRACE_TRIGGER=/tmp/trigger \
RADV_THREAD_TRACE_BUFFER_SIZE=134217728 ./target/release/llama-cli ...
```

`RADV_PROFILE_PSTATE` é `peak` por padrão nessa captura — os números do RGP **não** são
comparáveis com os de uma execução normal (clock diferente).

## VRAM, temperatura e clock durante um teste

```bash
scripts/rodar-limitado.sh ./target/release/llama-cli -m modelo.gguf ... &
scripts/monitor-gpu.sh $!
```

Amostra VRAM livre, junction/mem, potência e o nível de `sclk`/`mclk` de cada MI50 a cada 0,25 s
e mata **o PID** (nunca por nome) se a GPU do monitor ficar com menos de 2048 MiB livres, a outra
com menos de 500 MiB, a junction passar de 108 °C (o `temp2_emergency` da MI50 é 110) ou a HBM de 90 °C. Com o monitor em repouso
(conector `disconnected`) vale 2048 MiB para todas. Ao fim imprime mínimos, máximos e o
histograma de clocks por GPU; o log tem uma linha por GPU e amostra. Sai com 3 quando matou.

## Variáveis de ambiente úteis

| Variável | Efeito |
|---|---|
| `LLAMA_RS_GPU=N` | Força o índice da GPU, em vez da seleção automática por VRAM livre |
| `LLAMA_RS_SPLIT=N` | Fixa a fronteira do layer-split na camada N, em vez da divisão automática (proporção do limite de potência das placas quando eles diferem e cabe na VRAM; senão, proporção da VRAM livre) |
| `LLAMA_RS_P2P=0` | Passa a stream residual entre as GPUs pela RAM, em vez do DMA direto (ver [`hardware.md`](hardware.md)) |
| `LLAMA_RS_PSTATE=standard\|peak\|auto` | Clock da GPU durante a geração (`pstate.rs`). `peak` (padrão) fixa o núcleo em 1700 MHz e a HBM em 1000; `standard` fixa o núcleo em 1316; com a junction em 102 °C qualquer modo desce um degrau (`peak` → `standard` → `min_sclk`) e sobe de volta abaixo de 95; `auto` deixa o DPM do driver |
| `LLAMA_RS_ADIANTAR=0` | Com `--mtp` no layer-split, a primeira GPU deixa de adiantar a janela seguinte enquanto a segunda confere a atual |
| `LLAMA_RS_QSA=0` | Qwen4: atenção densa em qualquer contexto, no lugar da esparsa acima de 2.051 posições. Só para comparar |
| `LLAMA_RS_PROFILE=1` | Liga a coleta de timestamps de GPU |
| `LLAMA_RS_ATTN16=0` | Volta a atenção de contexto longo ao `attention_split.comp` (uma posição do KV por wave) em vez do `attention_split16.comp` |
| `LLAMA_RS_MTP_ATE=N` | Com `--mtp`, usa o passo de MTP só com o KV-cache abaixo da posição `N` (padrão `llama_model::MTP_ATE`); `0` usa em toda posição. Para medir o MTP em contexto fundo |
| `LLAMA_RS_BATCH=N` | Tokens por bloco de prefill. Padrão: 256 se o modelo é todo K-quant (Q4_K/Q5_K/Q6_K), 32 no resto; acima de 32 arredonda para múltiplo de 32, até 256 |
| `LLAMA_RS_PREFILL_GEMM=0` | Desliga o GEMM do prefill (ligado por padrão); com ele desligado o bloco não passa de 32 |
| `LLAMA_RS_ATTN_SPLIT=N` | Força N fatias do KV na atenção fatiada (padrão `0` = automático: 8 até 4 mil posições, depois uma por 512, até 16) |
| `LLAMA_RS_GEMM_K56=0` | Devolve o Q5_K do prefill ao matvec-COLS (o GEMM `mul_mm.comp` com `TIPO=1` é o padrão desde 2026-09-26) |
| `LLAMA_RS_GEMM_Q6K=1` | Manda também o Q6_K do prefill pelo GEMM (`TIPO=2`); no bloco 32 ele é mais lento que o matvec-COLS |
| `LLAMA_RS_TRACE_TOKENS=N` | Quantos tokens entram no `--trace` (padrão 8) |
| `LLAMA_RS_MATVEC_GEOM=wg,linhas` | Geometria do matvec K-quant (padrão 256,2) — ver `scripts/tune-matvec.sh` |
| `LLAMA_RS_STOP_LAYER=N` | Executa só as N primeiras camadas do shard (diagnóstico) |
| `RAYON_NUM_THREADS=N` | Threads do caminho CPU |
