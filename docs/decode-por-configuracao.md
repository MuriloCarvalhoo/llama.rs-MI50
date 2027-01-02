# Decode: tok/s por configuração

Registro vivo das medições de velocidade de decode, para não repetir experimento nem
comparar números medidos em condições diferentes. **Toda linha diz como foi obtida.**

## Como medir sem se enganar

Três armadilhas já custaram conclusões erradas neste projeto:

1. **A fronteira do layer-split varia entre execuções.** Ela é derivada da VRAM livre, e já
   vimos 139/149 dispatches virarem 134/154 entre duas rodadas do mesmo binário — sozinho
   isso move o resultado ~2%. Fixar com `LLAMA_RS_SPLIT=N`.
2. **tok/s é ruidoso; `TOTAL GPU` não é.** Na mesma configuração o tok/s oscilou de 19,8 a
   22,8 (15%), enquanto o `TOTAL GPU` do `LLAMA_RS_PROFILE=1` (timestamp query) ficou em
   ±0,3%. Para avaliar mudança de shader, comparar `TOTAL GPU`; tok/s só para o número final.
3. **Sempre `numactl --interleave=all`.** Sem isso o nó 0 estoura e a máquina trava — ver
   `travamento NUMA` no `scripts/run.sh`.

Protocolo padrão das linhas abaixo, salvo indicação em contrário:

```bash
LLAMA_RS_SPLIT=31 numactl --interleave=all target/release/llama-cli \
  -m models/Qwen3.8-27B-Q4_K_M.gguf --gpu-layer-split \
  -p "Explique em três frases o que é um transformer." -n 64 --no-display-prompt --timings
```

## llama-rs — Qwen3.8-27B Q4_K_M, 2× MI50 layer-split

| configuração | tok/s | TOTAL GPU (ms) | como |
|---|---:|---:|---|
| baseline (commit `31eef61`) | **22,3** | 42,40 | 6 execuções: 21,5 21,8 21,9 22,1 22,3 22,5 |
| `dn_gates` com NWAVE+vec4 (`5a4d2fc`) | — | **41,35** | 3 execuções: 41,44 41,56 41,04 |
| greedy (`--temp 0`) | 22,35 | — | 3 execuções; a amostragem custa ~1,3 ms/token |
| amostragem completa (temp 0.8, top-k 40) | 21,74 | — | 3 execuções, bem estável |
| MTP ligado (merge das frentes, pós-fix dos push constants) | **31,4** | 47,8 (passo de 2 tok) | 3 execuções: 32,6 30,6 30,9; greedy; verify = 23,8 + 24,0 ms |
| MTP desligado (mesma build) | 21,8 | 40,7 | 3 execuções: 21,1 22,3 22,1; decode = 19,8 + 20,9 ms |
| MTP ligado, contexto 9,3k | 22,1 | 59,5 (passo de 2 tok) | 1 execução; a atenção de contexto longo domina |
| **MTP n=2 encadeado (2026-08-22)** | **34,5** | 56,2 (passo de 3 tok) | 3 execuções: 31,4 36,2 36,0; greedy; verify = 27,5 + 28,5 ms |
| MTP n=2 pelo servidor (motor propor→verificar) | 36,2 | — | `[gen] decode 80 tok (36.2 tok/s)`, greedy; temp 0,8 dá 32,6 |
| hoje (2026-11-20): pstate fixo (`6a54d6e`), MTP só abaixo de 12k (`MTP_ATE`) | 26,3 / 24,4 / 22,5 | — | sem MTP a 2k / 8k / 16k de contexto; com MTP, 34,4 / 29,3 a 2k / 8k |
| KV-cache f16 empacotado (`kv_pack.comp`) | 33,7 | 55,8 (passo de 3 tok) | 2 execuções: 35,8 31,6; **a atenção a 9,4k não mudou** (11,5 ms/token) — ela não é limitada por banda de HBM. O que o f16 entrega: metade da VRAM de contexto e paridade de formato com o llama.cpp |

### Atenção longa: fatias × tempo (9,4k, decode, soma das 2 GPUs)

`LLAMA_RS_ATTN_SPLIT` ∈ {4, 8, 16}: 20,1 → 12,6 → **11,6 ms/token**. A curva achata em
16 (o default de `splits_do_kv` já satura o paralelismo). O kernel atual é o
`attention_split16.comp` (`684b0da`), e ele não é limitado por conta: cortar 30% das
operações do laço deu o mesmo tempo, que acompanha o clock do núcleo — a suspeita é a L2.
Por isso o `V_DOT2_F32_F16` foi descartado (decisão 12 de
`planos/2026-09-26-decisoes-autonomas.md`).
| sem a fusão rope→KV (`rope_kv`, removida em 2026-08-22) | — | 40,2 | 3 execuções; a fusão rope→KV custava ~0,4 ms/token |
| `LLAMA_RS_MATVEC_LDS_PAD=13` | — | 41,6 | 1 execução; pior, knob fica 0 |
| `LLAMA_RS_MATVEC_LDS_PAD=22` | — | 51,2 | 1 execução; muito pior (−26 % de ocupância útil) |

### Taxa de aceitação do MTP — **60,9 % medido**

`cargo test -p llama-vulkan --test mtp_aceitacao -- --nocapture`, greedy, 23 propostas
verificadas contra o token que o modelo de fato produziu: **14 acertos, 60,9 %**.

Com uma proposta por passo, `tok/s = base × (1 + aceitação) = base × 1,61`; com as duas
propostas encadeadas de hoje o passo rende 2,20 tokens em geração real.

| base | com MTP a 60,9 % |
|---:|---:|
| 22,3 (2026-08-21) | 35,9 |
| 28 (banda parcial) | 45,1 |
| **31,1 (banda + fusão de ops)** | **50,1** |

**Contradiz o +3,4 % do llama.cpp** na tabela abaixo. A explicação mais provável é que a
implementação dele não faz batch eficiente num híbrido SSM — a cabeça do modelo prevê bem.
Medido com greedy; com amostragem a temperatura alta a aceitação cai.

**Medido ponta a ponta (2026-08-21)**: 31,4 tok/s com MTP contra 21,8 sem — +44 %. O passo
verify de 2 tokens custa 47,8 ms de GPU contra 40,7 do decode de 1 (+17 %): verificar o
segundo token quase de graça é o que paga o MTP.

**Aceitação encadeada (n=2)**: 1º token 56,5 % (13/23), 2º condicionado ao 1º **41,7 %**
(5/12) → 1,80 tokens/passo contra 1,57 do n=1. Acima do limiar de 40 % do plano: o n=2
foi implementado em 2026-08-22 (verify de 3 tokens) e dá 2,20 tokens/passo em geração real.

### Requests por superbloco do Q4_K — a conta não explica os 13%

Não é medição, é a conta de papel e lápis que fechou o Q5_K, refeita para o Q4_K (topo de
`shaders/q4_k_matvec.comp`). Por lane e por superbloco:

| kernel | loads de 16 B por lane | bytes/superbloco | GB/s medido |
|---|---:|---:|---:|
| Q4_K | **3** (`hdr`, `qs0`, `qs1`) | 144 | 506 |
| Q5_K | **5** (`hdr`, 2× `qh`, 2× `qs`) | 176 | 573 |

As escalas do Q4_K não custam request: moram nos bytes 4..15 do mesmo `uvec4` do par
`d|dmin`, que já é lido. As 8 lanes de um superbloco cobrem os 9 `uvec4` sem reler byte
nenhum — **não há folga para empacotar**. E o kernel que faz *mais* requests é o mais
rápido, o que descarta a taxa de requests como causa da diferença. A hipótese seguinte foi
ocupância (o knob abaixo, que piorou); a causa era o clock: com o pstate fixo (`6a54d6e`) o
mesmo shader lê 617–684 GB/s.

Daí o knob `LLAMA_RS_MATVEC_LDS_PAD=K` (LDS morta por workgroup, `LDS_PAD_KIB` no shader,
default 0 = kernel inalterado). Com a geometria padrão (WG=256), K KiB limitam os
workgroups por CU — e portanto as waves por SIMD — a `floor(64/K)`:

| K | 9 | 11 | 13 | 16 | 22 | 33 |
|---|--:|---:|---:|---:|---:|---:|
| waves/SIMD | 7 | 5 | 4 | 4 | 2 | 1 |

Medido: K = 13 e 22 pioram (41,6 e 51,2 ms, tabela acima); o knob fica 0. O teste de
shader confirma que o resultado não muda com o pad ligado (erro relativo idêntico em K = 0,
13 e 33).

### Fusão das ops pequenas

Quatro fusões da frente 1 (`docs/planos/2026-08-21-decode-base.md`), todas validadas
contra referência de CPU ou contra o shader que substituem. As três primeiras ficaram; a
quarta mediu ~0,4 ms/token pior e foi removida em 2026-08-22.

| fusão | shader | efeito no plano | knob |
|---|---|---|---|
| L2 de q e k | `dn_l2_qk.comp` | 96 → 48 dispatches/token | — (padrão) |
| portão + quantize | `gate_quant.comp` | −1 dispatch por camada de atenção | — (padrão) |
| SwiGLU + quantize | `swiglu_quant.comp` | −1 dispatch por camada (são 65) | — (padrão) |
| RoPE de K no cache | `rope_kv.comp` (removido) | −1 cópia e −1 barreira por camada de atenção | — |

As três primeiras são fusão pura (mesma matemática, menos dispatches) e entraram como
padrão sem knob. A quarta não reduzia dispatches — trocava uma cópia por uma escrita
direta — e o cache em f16 empacotado a invalidou de vez.

### Varredura de geometria do matvec — sem efeito

`LLAMA_RS_MATVEC_GEOM=wg,linhas`, 3 execuções cada. Diferença de 1,2%, dentro do ruído:
geometria **não** é o gargalo.

| 256,2 | 256,3 | 512,2 | 512,3 |
|---:|---:|---:|---:|
| 21,98 | 22,12 | 22,24 | 22,25 |

### Onde vai o tempo (soma das 2 GPUs, ms/token)

Perfil de `LLAMA_RS_PROFILE=1` no baseline. Os três matvec são 77%.

| op | ms | % | banda |
|---|---:|---:|---:|
| matvec_q4k | 22,49 | 53,0 | 506 GB/s |
| matvec_q6k | 7,91 | 18,6 | 573 GB/s |
| matvec_q5k | 2,26 | 5,3 | 460 GB/s |
| `dn_gates` (antes da correção) | 2,87 | 6,8 | **33 GB/s** |
| as outras 13 ops | 6,91 | 16,3 | |
| **total** | **42,44** | | 501 GB/s agregado |

## Decode e prefill por comprimento de contexto — o gargalo é a atenção

Medido pelo `llama-server` (2026-08-21), 2× MI50 layer-split, `--ctx 32768`, greedy. O
log separa prefill de decode, que é o que torna o efeito visível:

| KV no momento do decode | prefill | decode |
|---:|---:|---:|
| ~1,5k tok | 73,2 tok/s | **18,5 tok/s** (54 ms/tok) |
| ~2,3k → 4,1k tok | 71,1 tok/s | **14,5 tok/s** (69 ms/tok) |
| ~26,5k tok | 39,9 tok/s | **4,3 tok/s** (233 ms/tok) |

O decode com contexto curto bate com o benchmark (22,3 tok/s medido com prompt de poucas
dezenas de tokens; aqui já há 1,5k no cache). Mas **a 26k tokens o decode custa 5,5× mais**,
e a conta diz de onde vem:

- KV lido por token a 26 472 de contexto: `26472 × 1024 × 2 (K,V) × 4 B × 16 camadas` =
  **3,47 GB**.
- Tempo a mais em relação ao decode de contexto curto: 233 − 42 = 191 ms.
- Banda efetiva da atenção: **18 GB/s** — contra os ~500 GB/s que os matvec sustentam.

A atenção dispara um workgroup por cabeça (24) e cada um varre o KV inteiro em série: em
contexto curto isso não aparecia (era 1,5% do passo), em 26k domina o token.

### O split-K resolveu — 9× no kernel

`attention_split.comp` fatia o KV entre os workgroups da dimensão Z e publica (m, l, acc)
parciais; `attn_reduce.comp` combina pela mesma álgebra do softmax online, que é
associativa nesses três. É o mesmo desenho do `flash_attn_split_k_reduce` do llama.cpp.

Medido com a geometria do Qwen3.8-27B e 26 472 posições (só o dispatch, sem o upload do
KV — `atencao_fatiada_e_mais_rapida_com_kv_longo`):

| caminho | por camada de atenção |
|---|---:|
| 1 workgroup por cabeça | 15,3 ms |
| **16 fatias** | **1,7 ms** |

São 16 camadas de atenção no modelo: 245 ms/token de atenção viram 27 ms.

A escolha é por token, em `splits_do_kv`: uma fatia a cada 512 posições, mínimo de 8 (desde 2027-01-02) e teto de 16. O
caminho antigo, de um workgroup por cabeça, só roda com `LLAMA_RS_ATTN_SPLIT=1`.
`LLAMA_RS_ATTN_SPLIT=N` força o número de fatias para comparar os dois no mesmo binário.

Ponta a ponta pelo servidor, **mesmo prompt de 9 110 tokens**, mesma máquina, só o kernel
mudando:

| | prefill | decode |
|---|---:|---:|
| 1 workgroup por cabeça | 155,1 s (58,7 tok/s) | **9,2 tok/s** |
| KV fatiado | 147,4 s (61,8 tok/s) | **19,6 tok/s** |

O decode **dobra**; o prefill quase não muda, porque lá a atenção divide o passo com os
matvec em batch — e é ele o próximo gargalo (11 min para os ~27k tokens que o opencode
manda no primeiro turno).

A amostragem, suspeita óbvia, **não** é o problema: 0,4–1,4 ms/token medidos.

O prefill em batch de 8 rendia ~3× sobre o decode (73 contra 22 tok/s). Hoje o delta-net
roda o bloco inteiro num dispatch e o bloco é de 256 tokens: 170 / 153 / 126 tok/s de
prefill em 2026-11-20, com 2k, 8k e 16k tokens de prompt de código.

## llama.cpp no mesmo hardware — referência

Do `docs/mtp-e-k80.md` (2026-08-15, ROCm, **2× MI50**, Q5_K_M — não Q4_K_M):

| configuração | tok/s |
|---|---:|
| Qwen3.8-27B, sem MTP | 20,8 |
| Qwen3.8-27B, **MTP `--spec-draft-n-max 1`** | **21,5** (+3,4%) |
| Qwen3.8-27B, MTP `n-max 2` | 18,7 |
| Qwen3.8-27B, MTP `n-max 3` (default) | 14,9 (−28%) |
| Qwen3.6-35B-A3B **MoE** + speculative | **77,1** |
| Qwen3.6-27B denso | 23,8 |

O ganho de +3,4% do MTP mede a implementação do llama.cpp num modelo híbrido SSM, não o
teto teórico. A build local atualmente dá **segfault** com este modelo, então o número não
pôde ser reconfirmado.

## Tetos por banda — o que é fisicamente possível

Bytes lidos por token × 836 GB/s (teto de HBM medido por `scripts/teto-mi50.hip`). O teto
considera **só** os matvec; some ~7 ms para as demais ops e o host.

| modelo | GB/token | teto matvec | com +7 ms |
|---|---:|---:|---:|
| Qwen3.8-27B Q4_K_M | 16,38 | 51,0 tok/s | 37,6 |
| Qwen3.8-27B Q3_K_M (estimado) | ~13,0 | 64 | 44,3 |
| Qwen3.8-27B Q2_K (estimado) | ~10,2 | 82 | 52 |
| Qwen3-14B Q3_K_M | ~7,0 | 119 | 65 |
| **Qwen3.6-35B-A3B MoE** | **1,98** | **422** | **107** |

**50 tok/s = 20,00 ms/token.** No 27B Q4_K_M os matvec sozinhos, com 100% de eficiência,
já custam 19,6 ms — sobram 0,4 ms para o resto, então o alvo não cabe sem reduzir bytes ou
multiplicar tokens por passo.
Daí o MTP: `tok/s = base × (1 + taxa de aceitação)`.

## Modelos disponíveis e seus aceleradores

| arquivo | arch | acelerador | suportado pelo llama-rs |
|---|---|---|---|
| Qwen3.8-27B-Q4_K_M | `qwen35` | MTP (`nextn_predict_layers=1`) | sim (MTP com `--mtp`) |
| Qwen3.8-27B-Cold-Fusion-…-MTP | `qwen35` | **idêntico ao acima** — "MTP" no nome é rótulo | sim |
| Qwen3.6-27B-Fable-…-MTP | `qwen35` | **idêntico** | sim |
| Qwen3.6-35B-A3B | `qwen35moe` | MoE 8/256 experts | **não** |
| Ornith-1.0-35B-MTP-APEX | `qwen35moe` | **MoE + MTP** | **não** |
| Qwen3.6-35B-A3B-DFlash | `dflash` | draft de 6 camadas, 0,42 GB | **não** |
| Qwen3-14B-Q3_K_M | `qwen3` | — | **não** (falta shader Q3_K) |
