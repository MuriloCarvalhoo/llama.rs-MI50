# Hardware

## Alvo validado

| GPU | Arquitetura | VRAM | API |
|---|---|---|---|
| AMD MI50 / Radeon Pro VII | GCN 5.1 / gfx906 | 16 GB HBM2 | Vulkan 1.1+ |
| AMD MI60 | GCN 5.1 / gfx906 | 32 GB HBM2 | Vulkan 1.1+ |

O backend Vulkan usa subgroup ops de tamanho 64 (wave64) — necessário para o gfx906 e para
qualquer outra GPU AMD GCN/CDNA com a mesma largura de wavefront. GPUs com wave32 (a maioria das
NVIDIA, e AMD RDNA) não são suportadas hoje.

## Por que só AMD

O backend enumera apenas physical devices com vendor ID AMD
(`crates/llama-vulkan/src/device.rs`). Não é uma limitação técnica do Vulkan — é escopo: os
shaders foram escritos e ajustados para o padrão de acesso e a largura de wavefront do gfx906, e
suportar outro vendor exigiria uma segunda família de kernels sem o mesmo nível de ajuste fino.

GPUs Kepler mais antigas (ex.: Tesla K80) foram avaliadas e descartadas deliberadamente: são
wave32, incompatíveis com os shaders wave64 escritos para o gfx906, mais lentas que uma única
MI50, e não conseguiriam dividir tensores com as MI50 mesmo que os kernels existissem (sem P2P
entre vendors diferentes). No máximo serviriam como worker isolado de layer-split — fora do
desenho atual, e sem ganho líquido óbvio para justificar uma segunda família de kernels.

## Limites de VRAM e o motivo do layer-split

16 GB por MI50 é o teto: modelos de 20–28 GiB (a faixa de vários modelos de ~27–32B em quantização
K) não cabem numa placa só. O layer-split entre 2 GPUs existe por isso — não é sobre velocidade
(não há troca de dados suficiente entre as GPUs para valer a pena tentar paralelizar o cálculo em
si), é sobre destravar a capacidade.

A única coisa que atravessa a fronteira entre as GPUs é a stream residual: 8 KB por token no
decode e 2 MB por bloco de 256 no prefill (`n_embd` = 2048). Ver
[`docs/estrategia-inferencia-mi50.md`](estrategia-inferencia-mi50.md) para a medição que
descartou tensor-parallel/row-split neste hardware.

## Passagem direta entre as placas (P2P)

Desde 2026-12-28 a stream residual vai da VRAM de uma placa para a da outra por DMA no PCIe, sem
passar pela RAM (`crates/llama-vulkan/src/p2p.rs`). A GPU de destino exporta um buffer como dma-buf
e a de origem escreve nele. `LLAMA_RS_P2P=0` volta ao caminho pela RAM; sem as extensões, ou se a
importação falhar, o backend avisa no stderr e usa a RAM sozinho.

O que a máquina precisa ter:

- Kernel que aceite P2PDMA entre as duas placas. Com uma em cada CPU, só com patch
  (`7.4.0-rcufree-p2p+` aqui). Sem isso o `amdgpu` move o buffer para a RAM **sem dar erro**.
- `iommu=pt` e BAR cobrindo a VRAM inteira.
- Ordem relaxada do PCIe ligada na placa que **envia** (a `GPU0` do log). Sem ela o Xeon E5 v4
  entrega 0,3 GB/s. Aqui o serviço `mi50-ordem-relaxada` liga nas duas a cada boot.

Medido em 2026-12-28: 7,1 GB/s em 8 MiB e 5,7 em 2 MiB. No Qwen3.8-35B-A3B Q5_K_M o tempo **empata**
com o caminho pela RAM, porque a passagem já era uma fração mínima do passo: decode de 96,4 contra
96,1 tok/s, TTFT de 13,38 contra 13,53 s com 19 mil tokens. A saída é idêntica.

Duas regras para quem mexer aqui:

- **Nunca escrever nos dois sentidos ao mesmo tempo**: a errata BDF83 do Xeon pode travar a máquina.
- **Ordem dos submits no pipeline**: o kernel não repassa `EXPLICIT_SYNC` ao dma-buf importado, e
  todo submit da origem espera o que o destino já tem na fila. Por isso a origem submete o bloco
  k+1 antes de o destino submeter o k; na ordem inversa o prefill caiu de ~1450 para ~830 tok/s.

Para conferir que o buffer ficou na VRAM: no `/proc/<pid>/fdinfo` da placa de destino,
`drm-shared-vram` mostra 4 MiB e `drm-memory-vram` é igual a `drm-total-vram`.

## Múltiplas GPUs, uma delas com monitor ligado

Se uma das GPUs também dirige o display, o driver AMD pode realocar em GTT (memória do host, via
PCIe) o excedente do que não coube na VRAM dela — silenciosamente, sem erro. O sintoma é banda
efetiva muito abaixo do esperado, não uma falha de alocação. O backend seleciona a GPU com mais
VRAM livre via `VK_EXT_memory_budget` (não pelo índice do device) e reserva uma margem por device
antes de calcular o layer-split: **2 GiB na GPU que dirige o monitor, 500 MiB na outra**. Qual é a
do monitor sai do endereço PCI (`VK_EXT_pci_bus_info`) cruzado com os conectores `connected` em
`/sys/bus/pci/devices/<pci>/drm/card*/`; com o monitor em repouso (o DisplayPort passa a
`disconnected` em todas) vale 2 GiB nas duas. Depois da carga a margem é conferida de novo e, se
faltar, a carga falha com `MargemVram` em vez de deixar o display sem VRAM.

`LLAMA_RS_GPU=N` força um índice específico se a seleção automática não for o que se quer.
