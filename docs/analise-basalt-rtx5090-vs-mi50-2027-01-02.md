# Basalt na RTX 5090 contra uma ou duas MI50, no Qwen4-35B-A3B

**Data:** 2027-01-02 · **Basalt lido:** `jesdga95/basalt`, commit `4609361`, em `~/basalt`

Nenhum modelo rodou para este relatório, porque as GPUs estavam em uso. Ele usa leitura de código,
contas sobre os tensores do GGUF local e medições já gravadas em `docs/qwen4.md` e `~/mi50`.

## Resposta

| Meta | 1× MI50 | 2× MI50 |
|---|---|---|
| Prefill de 23 mil tok/s | **Não.** O teto de conta é ~9 mil | **Não.** O teto de conta é ~18 mil |
| Decode de 1.050 tok/s | **Não.** O modelo não cabe em 16 GB | **Não na prática.** A banda permite no papel, a troca entre as placas consome o tempo |

- **Os 1.050 tok/s não são a velocidade normal da 5090.** São o teste "structured output": 200 objetos
  JSON quase iguais. Em conversa, a mesma tabela do Basalt dá 445 tok/s. Sem drafter, dá 313.
- **O llama.rs faz hoje** 85 tok/s sem MTP, 105 a 131 com MTP, e ~1.250 tok/s de prefill.
- **Alvo realista em 2× MI50 (estimativa):** ~440 tok/s no teste estruturado, 170 a 280 em código e
  conversa, e ~4.000 tok/s de prefill. Isso exige kernels novos, não só o drafter.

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
| 4 bits | 1.676 TFLOPS (FP4) | 104 TOPS (INT4, calculado) | 209 | 8× |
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
| 2× MI50 com os experts em INT4 no pico teórico | 22.063 |
| **Meta** | **23.000** (pede 129 TOPS) |
| Basalt na 5090: 32.715 tok/s, 22% do pico INT8 dela | 32.715 |
| 2× MI50 com os mesmos 22% de aproveitamento | ~4.000 |
| llama.rs hoje, 6,9% do pico | 1.252 |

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
  teto e gastar quase zero com o resto. O llama.rs aproveita hoje 28% a 32%.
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
fazem 105 a 131 em código. Parte da distância é software do llama.rs, e dá para recuperar.

## 7. O que dá para fazer no llama.rs

Estimativas, não medições. A primeira linha é condição para as outras renderem.

| Ordem | Mudança | Efeito esperado |
|---|---|---|
| 1 | Baratear cada posição extra da janela. Hoje custa ~3,6 ms, e a leitura pura custaria 0,75 ms | Libera janelas de 8 |
| 2 | DFlash 2, com o GGUF que já está em `~/llama.cpp/models/Qwen4-35B-A3B/` | ~440 no estruturado, 170 a 280 em código e conversa |
| 3 | Aproveitamento do GEMM no prefill, de 7% para ~22% do pico | ~1.250 para ~4.000 tok/s |
| 4 | Rascunho por sufixo (`src/spec/suffix_drafter.cpp`) | Ajuda ao reescrever texto que já está no contexto |

**O DFlash 2 sozinho quase não ajuda em código.** Com o custo atual, uma janela de 8 levaria ~37 ms.
Isso dá ~200 tok/s no teste estruturado, mas ~128 em código, igual ao MTP de hoje.

## 8. Limites desta análise

- **O teto de prefill é otimista a favor da MI50.** Ele ignora atenção, delta-net e leitura de memória.
- **Experts repetidos entre as 8 posições:** usei de 60% a 100% de experts distintos. Não medi.
- **O custo de 3,6 ms por posição** sai de dois pontos: 85 tok/s com 1 posição e 18,9 ms com 3.
- **Alvo de ~440 tok/s:** assume 55% da banda e 1,5 ms de drafter. O Basalt fica entre 52% e 75%.
- **Tokens por janela em código (4,7):** vem do card do drafter, medido em outra GPU [W2].
- **INT4 dot8 na MI50:** o pico vem da definição da instrução. Ninguém o mediu aqui.

Para trocar estimativa por medição, com as GPUs livres, rode o `llama-server` com os prompts de
`~/basalt/data/bench/`. Eles são os mesmos da tabela da comunidade.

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
