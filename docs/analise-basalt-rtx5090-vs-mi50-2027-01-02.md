# Basalt na RTX 5090 contra uma ou duas MI50, no Qwen4-35B-A3B

**Data:** 2027-01-02 · **Basalt lido:** `jesdga95/basalt`, commit `4609361`, em `~/basalt`

Fontes: código do Basalt, contas sobre os tensores do GGUF local, medições antigas e uma rodada nova
nas duas MI50 com os mesmos prompts do `basalt-bench` (seção 7).

## Resposta

| Meta | 1× MI50 | 2× MI50 |
|---|---|---|
| Prefill de 23 mil tok/s | **Não.** O teto de conta é ~9 mil | **Não.** O teto de conta é ~18 mil |
| Decode de 1.050 tok/s | **Não.** O modelo não cabe em 16 GB | **Não na prática.** A banda permite no papel, a troca entre as placas consome o tempo |

- **Os 1.050 tok/s não são a velocidade normal da 5090.** São o teste "structured output": 200 objetos
  JSON quase iguais. Em conversa, a mesma tabela do Basalt dá 445 tok/s. Sem drafter, dá 313.
- **O llama.rs faz hoje, nos mesmos testes:** 161 a 165 no estruturado, 90 a 99 em conversa, 67 a 76
  em prosa e ~1.100 tok/s de prefill em 16K. A 5090 é 6,6, 4,7, 5 e 30 vezes mais rápida.
- **Alvo realista em 2× MI50 (estimativa):** ~300 tok/s no estruturado, ~200 em código e ~4.000 de
  prefill. Isso exige kernels novos, não só o drafter.

Assumi que "qwen44" é o Qwen4-35B-A3B, o modelo que o Basalt e o llama.rs têm em comum.

## 1. De onde vêm os números da 5090

Não achei uma execução com exatamente 1.050 e 23 mil. Estes são os números publicados mais próximos:

| Fonte | Decode estruturado | Conversa | Prefill |
|---|---:|---:|---:|
| Guia do Basalt, 5090 a 400 W [B1] | 1.080 | 445 | 32.715 (16K) |
| Página do modelo no Hugging Face [W1] | 1.060 e 1.052 | 469 e 529 | 31.173 (32K) |
| Comunidade, execução `2ab4c73f41ae`, 400 W [B2] | 1.039 | 510 | 24.098 (16K) |
| Comunidade, mediana de 37 execuções NVFP4 [B2] | 1.243 | 516 | 22.205 (16K) |
| Basalt 0.12.0, 400 W [B3] | 1.561 | 714 | 34.634 (16K) |

Os seus números são, portanto, plausíveis para a 5090. A versão atual do Basalt já passa deles.

O prompt do teste estruturado, decodificado de `data/bench/struct.ids`, começa assim:

> Output a JSON array of 200 objects, no prose, no fence. Keys in order: "id" (1..200), "name"
> ("item_"+id), "category" (cycle alpha,beta,gamma,delta), "value" (id\*7) [...]

O drafter acerta 93% das propostas nesse texto e 65% em conversa (medianas de [B2]).

## 2. Quantização usada

Arquivo `Qwen4-35B-A3B-NVFP4.basalt`, 34,4 GB [W1]. A média é ~4,7 bits por peso.

| Parte | Formato | Bits |
|---|---|---:|
| Experts (a maior parte dos pesos) | NVFP4: FP4 com uma escala FP8 a cada 16 valores | 4,5 |
| Atenção, delta-net, QSA e expert compartilhado | INT8, uma escala por linha | 8 |
| Cabeça de saída | INT8 | 8 |
| Hyper-connections | FP8 | 8 |
| Embedding | Q8_0 | 8,5 |
| Tabela de n-gramas (fica no SSD ou na RAM) | IQ4_NL | 4,5 |
| KV | INT8 | 8 |

As **ativações** mudam entre as fases [B1] [B4]:

- **Decode:** peso FP4 com ativação de 16 bits.
- **Prefill acima de 1.024 tokens:** peso FP4 com ativação FP4. Dobra a velocidade. Em conversas
  longas, a divergência contra o modelo original sobe de 0,0537 para 0,0611 (KLD).

Custo total da quantização: KLD 0,072, com o mesmo token mais provável em 93,7% das posições [B4]. O
Q4_K_M do llama.rs é um pouco maior: ~4,65 bits nos experts de gate e up e ~5,7 no down.

## 3. Como o Basalt chega lá

1. **Drafter DFlash 2.** Um modelo de 395 milhões de parâmetros propõe 7 tokens de uma vez. O modelo
   grande confere 8 posições numa passada. São ~7,4 tokens por passada no teste estruturado e ~2,8 em
   conversa. Sozinho, leva 313 para 1.080 tok/s. Código: `src/models/qwen4exp/decode/dflash2*.cpp`.
2. **Pesos densos lidos uma vez por janela.** A janela de 8 posições lê o tronco uma vez, não oito.
   Só os experts crescem com a janela.
3. **Tensor cores com FP4 nativo.** O prefill usa `mma.sync...mxf4nvf4...m16n8k64`
   (`src/prefill/moe_fp4_common.cuh:49`). Uma instrução faz 8.192 multiplicações com soma.
4. **O decode usa a MMA de FP16** (`src/kernels/cuda/expert_tile.cuh:85`), com o peso FP4 convertido
   por instrução dedicada.
5. **CUDA graphs.** A sequência de kernels da janela é gravada uma vez e relançada inteira, o que corta
   o custo de envio pela CPU (`src/models/qwen4exp/decode/verify/capture.cpp` e `execution.cpp`).

O Basalt não roda na MI50. Ele exige Blackwell (`sm_120`) e não tem HIP, ROCm nem Vulkan. O que se
aproveita é a técnica.

## 4. As duas GPUs

| Recurso | RTX 5090 [N1] | MI50 [M1] | 2× MI50 | 5090 ÷ 2× MI50 |
|---|---:|---:|---:|---:|
| Banda nominal | 1.792 GB/s | 1.024 | 2.048 | 0,9× |
| Banda medida | não medida aqui | 836 | 1.672 | |
| INT8 | 838 TOPS | 53 (51 medidos) | 106 (102) | 8× |
| 4 bits | 1.676 TFLOPS (FP4) | 104 TOPS (INT4, 102 medidos) | 209 (204) | 8× |
| FP16 em matriz, soma em FP32 | 209,5 TFLOPS | 26,5 | 53 | 4× |
| Cache L2 | 96 MB | 4 MB | 8 MB | 12× |
| Registradores vetoriais | 42,5 MB | 15 MB | 30 MB | 1,4× |
| VRAM | 32 GB numa placa | 16 GB | 32 GB divididos | |
| Potência | 575 W | 190 W (vBIOS atual) | 380 W | |

**As instruções explicam a diferença:**

- **MI50:** a melhor instrução é `V_DOT4_I32_I8`, com 4 produtos INT8 por lane. Numa wave de 64 lanes
  são 256 por instrução. `V_DOT8_I32_I4` faz 8 produtos INT4, mas é inteiro, não FP4.
- **MI50 não tem** instrução de matriz (MFMA), FP8 nem BF16 [M1].
- **llama.rs:** já usa INT8 dot4 no prefill e nos experts (`mul_mm_q4k.comp`, `moe_agrupado.comp`).
  Não sobra uma instrução mais rápida para INT8.

Em **banda**, duas MI50 empatam com a 5090. Em **conta**, perdem por 8 vezes. O prefill depende de
conta. O decode depende de banda e da sincronização entre as placas.

## 5. Prefill de 23 mil: a conta não fecha

Os tensores ativos por token, somados do GGUF local, são 1.808 milhões de pesos no tronco e 1.007
milhões nos experts (8 de 256). Isso dá **5,63 bilhões de operações por token**, sem contar a atenção
nem a recorrência do delta-net.

| | tok/s |
|---|---:|
| 1× MI50 a 100% do pico INT8 medido | 9.059 |
| 2× MI50 a 100% do pico INT8 medido | 18.118 |
| 2× MI50 com os experts em INT4, no pico medido | ~22.000 |
| **Meta** | **23.000** (pede 129 TOPS) |
| Basalt na 5090: 32.715 tok/s, 22% do pico INT8 dela | 32.715 |
| 2× MI50 com os mesmos 22% de aproveitamento | ~4.000 |
| llama.rs em 2026-12-29, prompt de código de 37 mil tokens, 6,9% do pico | 1.252 |
| llama.rs hoje, prompt do Basalt de 16K, 6,1% do pico | 1.106 |

Nem com aproveitamento perfeito duas MI50 chegam a 23 mil com esses formatos. O ganho possível é
outro: de ~1.250 para ~4.000 tok/s, se o aproveitamento do llama.rs igualar o do Basalt.

## 6. Decode de 1.050: a banda permite, a divisão entre placas impede

Uma passada de 8 posições rende 7,4 tokens. Para 1.050 tok/s, ela precisa terminar em **7,05 ms**,
com o drafter incluído. O Q4_K_M lê de 5,6 a 7,6 GB nessa passada, conforme quantos experts se repetem
entre as 8 posições.

| Configuração | Só a leitura, a 836 GB/s | Teto | Aproveitamento exigido |
|---|---:|---:|---:|
| Camadas divididas entre as placas (modo atual) | 6,7 a 9,1 ms | 814 a 1.108 tok/s | 95% a 129% |
| Cada camada dividida nas duas placas (modo tensor) | 3,3 a 4,5 ms | 1.628 a 2.216 | 47% a 64% |

- **Modo atual:** uma placa espera a outra, então a banda não soma. Seria preciso ler a 95% ou mais do
  teto e gastar quase zero com o resto. O llama.rs usa hoje 17% a 24% (seção 7).
- **Modo tensor:** a banda soma, mas são 80 trocas por passada. O custo medido na branch
  `teste-troca-no-command-buffer` foi 23 µs para 5,5 KB e 40 µs para 11 KB. Oito posições em FP16 dão 32 KB.
  Extrapolando, cada troca leva ~105 µs e as 80 levam **8,4 ms**, mais que os 7,05 ms da meta.
- **Modo tensor com cópia por DMA:** a 7 ou 8 GB/s, com 11 a 23 µs de latência, as 80 trocas ficariam
  entre 1,2 e 2,2 ms. Sobraria exigir de 57% a 94% da banda. Não foi testado, e a sincronização atual
  do Vulkan faz uma placa esperar a fila da outra (`docs/qwen4.md`).

**Uma MI50 só** não comporta o modelo: os experts em NVFP4 somam 16,9 GiB e a placa tem 16,0 GiB. O
resto viria da RAM por PCIe 3.0, a ~13 GB/s contra 836 da HBM2.

### A prova de que banda não é a única causa

Duas RTX 5060 Ti têm 448 GB/s cada, metade de uma MI50. No modo tensor do Basalt elas fazem 789 tok/s
no teste estruturado e 359 em conversa (medianas de 10 execuções [B2]). Duas MI50 têm mais banda e
fazem 165 e 99 nos mesmos testes. Parte da distância é software do llama.rs, e dá para recuperar.

## 7. Medido nas duas MI50

Binário do `master` (`eff463a`), Qwen4 UD-Q4_K_M, `--mtp`, contexto de 70.000, camadas 0 a 23 na `card0`
e 24 a 39 na `card1`. Mesmos textos, temperaturas e limites do `basalt-bench`.

| Teste | 5090 a 400 W [B1] | llama.rs com MTP | llama.rs sem MTP | Basalt sem drafter |
|---|---:|---:|---:|---:|
| Estruturado | 1.080 | 161 e 165 | 78 | 313 |
| Conversa | 445 | 90, 95 e 99 | 69 | 313 |
| Prosa | 369 | 67 e 76 | 69 | 313 |
| Prefill 16K | 32.715 | 1.097 e 1.106 | 1.117 | |
| Prefill 64K | 31.745 (0.12.0) [B3] | 1.069 | | |

Com MTP são duas ou três execuções por teste. Sem MTP é uma só.

### O barramento de memória não é usado por inteiro

Os 4.096 bits estão ativos e a HBM2 fica em 1.000 MHz. O contador `mem_busy_percent` do driver marca 82%
quando o `teto-mi50` lê a 838 GB/s, então ele conta sobre os 1.024 GB/s nominais. Durante a inferência:

| Fase | Memória `card0` / `card1` | Núcleo `card0` / `card1` | Parte do teto real de 82% |
|---|---:|---:|---:|
| Decode sem MTP | 14% / 14% | 48% / 37% | 17% |
| Decode com MTP | 17% / 20% | 59% / 62% | 21% a 24% |
| Prefill 16K | 24% / 18% | 89% / 58% | 22% a 29% |

- **As placas se esperam.** No decode, cada uma fica parada de 38% a 63% do tempo.
- **O matvec não é o problema com um token.** Na `card1` ele lê a 672 GB/s, 80% do teto. Mas ele é 39% do
  tempo de GPU. O resto são operações que leem pouco peso: atenção, roteador, delta-net e normas.

### Janela maior não ajuda com os kernels de hoje

Compilei o llama.rs com janelas de 3, 5 e 8 tokens (branch `teste-janela-do-mtp`). O texto gerado é
idêntico nas três.

| Janela | Estruturado | Conversa | Tempo por passada | Tokens por passada (estruturado / conversa) |
|---|---:|---:|---:|---:|
| 3 (atual) | 165 | 90 | 18,0 ms | 2,97 / 2,26 |
| 5 | 170 | 71 | 28,0 ms | 4,76 / 2,89 |
| 8 | 163 | 51 | 43,9 ms | 7,16 / 3,25 |

O tempo cresce junto com a janela, então nada se dilui. Tempo de GPU por passada, somando as placas:

| Operação | 1 token | 3 tokens | 8 tokens | Custo por posição extra |
|---|---:|---:|---:|---:|
| Matvec das camadas e da cabeça | 5,40 ms | 7,18 | 14,45 | 1,45 ms |
| Experts | 1,62 | 3,13 | 7,16 | 0,81 |
| Delta-net (4 operações) | 0,74 | 2,18 | 5,82 | 0,73 |
| Cópias do estado para desfazer propostas | 0,01 | 0,80 | 2,77 | 0,39 |
| Roteador dos experts | 0,73 | 1,24 | 2,52 | 0,26 |
| Atenção | 1,73 | 2,86 | 2,92 | 0,01 |
| Demais | 3,55 | 3,61 | 3,94 | 0,07 |
| **Total** | **13,78** | **21,00** | **39,58** | **3,72** |

### O prefill está limitado pela temperatura da `card0`

- A `card0` chega a 103 °C, e o controle do llama.rs baixa o clock dela para 1.316 MHz na maior parte do
  tempo. Ela fica 89% ocupada, e a `card1`, 58%.
- O serviço `mi50-undervolt` está desligado, e as duas placas têm limite de 190 W.
- Passar duas camadas para a `card1` (`LLAMA_RS_SPLIT=22`) subiu o prefill de 1.106 para **1.215 e 1.220
  tok/s**. A conversa ficou igual (97).

## 8. O que dá para fazer no llama.rs

**O item 2 foi feito no mesmo dia:** a passada de 8 tokens caiu de 39,6 para 22,0 ms. As seções acima ficam com
os números de antes. O estado atual está em [`qwen4.md`](qwen4.md#conferir-mais-tokens-por-passada).

| Ordem | Mudança | Efeito |
|---|---|---|
| 1 | `LLAMA_RS_SPLIT=22` e esfriar a `card0` | +10% de prefill, **medido** com o split |
| 2 | Conferir 8 tokens lendo cada peso uma vez: matvec, experts e delta-net | De 39,6 para ~23 ms (estimativa) |
| 3 | DFlash 2, com o GGUF que já está em `~/llama.cpp/models/Qwen4-35B-A3B/` | ~300 no estruturado e ~200 em código, só depois do item 2 |
| 4 | Aproveitamento do GEMM no prefill, de ~6% para ~22% do pico | ~1.100 para ~4.000 tok/s (estimativa) |

**O DFlash 2 antes do item 2 não compensa.** Uma passada de 8 leva 39,6 ms só de GPU. Com ele, o teste
estruturado ficaria em ~180 tok/s e código em ~115, igual ao MTP de hoje.

## 9. Limites desta análise

- **O teto de prefill é otimista a favor da MI50.** Ele ignora atenção, delta-net e leitura de memória.
- **Experts repetidos entre as 8 posições:** usei de 60% a 100% de experts distintos. Não medi.
- **O alvo de ~23 ms por passada** supõe matvec, cópias e roteador no custo atual de 3 tokens,
  experts e delta-net com ~45% a menos, e 1,5 ms de drafter à parte. Uma versão anterior deste texto dizia ~440 tok/s. Ela
  só contava a leitura de pesos, e o perfil mostrou que as outras operações pesam mais.
- **Tokens por janela em código (4,7):** vem do card do drafter, medido em outra GPU [W2].
- **CPU no governor `schedutil`.** Em `performance` os números do llama.rs podem subir um pouco.
- **`scripts/teto-mi50.sh` erra a segunda placa** quando mede as duas no mesmo processo (516.222 GB/s).
  Com `HIP_VISIBLE_DEVICES=1` ela mede certo: 830 GB/s, 51 TOPS em INT8 e 102 em INT4.

## Fontes

**Código e documentos do Basalt** (`~/basalt`, commit `4609361`)

- [B1] `docs/models/qwen4-35b-a3b.md`: velocidades (linhas 260 a 289), ativações (249 a 253), drafter (227).
- [B2] `docs/community/runs/qwen4-35b-a3b/*.json`: 361 execuções. São 37 de uma 5090 com NVFP4.
- [B3] `docs/changelog/0.12.0.md`.
- [B4] `docs/precision/qwen4-35b-a3b.md` e `docs/model-file/qwen4-35b-a3b.md`.
- Modo tensor: `docs/configuration/gpus.md` e `src/kernels/cuda/tp_allreduce.cu`.
- Teste: `src/program/bench_options.cpp` e `data/bench/struct.ids`.

**MI50**

- [M1] `~/mi50/01-hardware-instrucoes-e-velocidades.md`, com o datasheet e a ISA da AMD em
  `~/mi50/docs-oficiais/`.
- `~/mi50/teste-p2p/RESULTADOS.md` e `docs/hardware.md`: banda e latência entre as placas.
- `docs/qwen4.md`: medições do llama.rs e da troca entre GPUs.

**Web**

- [N1] [NVIDIA RTX Blackwell GPU Architecture](https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf), apêndice A. Os picos são sem esparsidade. O "3352 AI TOPS" da propaganda conta com ela.
- [W1] [jesdga/Qwen4-35B-A3B-Basalt](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt).
- [W2] [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2).
- [Banda da RTX 5060 Ti](https://techpowerup.com/gpu-specs/geforce-rtx-5060-ti-16-gb.c4246).
