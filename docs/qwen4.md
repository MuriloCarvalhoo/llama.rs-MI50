# Qwen4-35B-A3B no llama-rs

Arquitetura `qwen4exp`, a partir do GGUF UD-Q4_K_M da unsloth (duas partes). Referência usada no
porte: `src/models/qwen4exp.cpp` do llama.cpp, commit 69c95ec61. Medições de 2026-12-28 e 29.

## Uso

```bash
numactl --interleave=all ./target/release/llama-server --models-preset models.ini \
    --host 127.0.0.1 --port 8081        # modelos qwen4-35b-a3b e qwen4-35b-a3b-1m
```

- Aponte a **primeira** parte do GGUF. A segunda é a tabela de n-gramas (11 GB), lida do disco a
  cada token: no HD mecânico o llama.cpp caía a 9 tok/s, então deixe as duas no NVMe.
- `--mtp` usa a cabeça que vem no próprio arquivo. O drafter DFlash2 separado não é usado.

## No opencode

O Qwen4 usa um formato de conversa diferente do Qwen3.8 (`llama-chat/src/qwen4.rs`, conferido byte a
byte contra o template do GGUF em `refs/chat_qwen4.json`). O servidor escolhe pelo modelo carregado.

Nesta máquina ele roda como serviço, na porta 8085, com binário e presets fora do repositório:

```bash
systemctl --user start llama-rs-qwen4     # stop devolve a VRAM; não sobe sozinho no boot
opencode -m llamars-qwen4/qwen4-35b-a3b   # ou qwen4-35b-a3b-1m
```

- Presets: `~/.config/llama-rs/models.ini`. Binário: `~/.local/share/llama-rs/llama-server`; depois
  de recompilar, copie de novo e reinicie o serviço.
- Medido em 2026-12-29 numa tarefa de ler, corrigir e testar um arquivo: o opencode abre com 42 mil
  tokens de instruções e ferramentas, 33 s na primeira mensagem; as seguintes começam em 0,2 a 0,6 s
  e geram a 86–136 tok/s.
- `opencode run` num script espera a entrada padrão: use `</dev/null`.

## O que a arquitetura tem de próprio

| Parte | Onde |
|---|---|
| Hyper-connections: 4 streams, residual de 8192 | `hc_norm`, `hc_quant`, `hc_lo`, `hc_mix` |
| n-gramas (PLE) na camada 1, hash na CPU | `llama-model/src/ple.rs`, `ple_gate`, `ple_conv` |
| Atenção esparsa (QSA) acima de 2.051 posições: os 512 blocos de 4 de maior nota, mais a cauda | `qsa_pool`, `qsa_score`, `qsa_score_bloco`, `qsa_uniao`, `qsa_topk`, `qsa_attn` |
| Experts em Q4_K e IQ4_XS | `moe_matvec`, `moe_agrupado` |

As 30 camadas delta-net e as 10 de atenção seguem o caminho do Qwen3.5/3.8.

## Contexto longo

O KV custa 2 KB por token e camada: 20 GiB em 1M. Cada camada de atenção tem o seu buffer. As que
não cabem na VRAM ficam na RAM, o que só é viável porque a QSA lê ~2 mil posições por token. No
prefill, `qsa_uniao.comp` copia cada bloco escolhido da RAM para a VRAM uma vez por passo; sem isso
o prefill de 64k caía de 1.272 para 357 tok/s.

Essa RAM é do tipo com cache de CPU. No tipo sem cache, usado até 2026-12-29, o modelo de 1M levava
79 s para abrir e, uma vez, 101 s para fechar, com a tela do KDE travada. Com cache abre em 19 a 20 s
e fecha em 3 a 5 s, e a GPU lê os dois tipos à mesma velocidade (~13 GB/s; prefill de 150 mil tokens
a 1.175 tok/s contra 1.182).

Servidor com `--ctx-size 1048576 --mtp`, prompt de código real:

| Prompt | Prefill | Decode |
|---|---|---|
| 37 mil tokens | 1.252 tok/s (medido antes das duas otimizações abaixo) | 85 tok/s |
| 150 mil | 1.182 | 92 |
| 821 mil | 962 (14 min 13 s) | 69 a 82 |

Uma senha escondida a 10% do prompt de 821 mil é achada, e a pergunta seguinte reaproveita o
contexto e começa em 0,9 s. O mesmo prompt levava 43 min antes de duas mudanças:

- **`qsa_score_bloco.comp` (43 → 35 min):** a nota lia a consulta da memória a cada bloco do contexto.
  Agora cada lane da wave64 guarda uma consulta em registrador e a chave sai por SMEM uma vez para as
  64: de ~62 para ~5 ms por camada e bloco de 256 com 780 mil posições.
- **65.536 vagas em vez de 16.384 (35 → 14 min):** os blocos que não ganham vaga são lidos pelo PCIe
  uma vez por token. A união passa de 20 mil blocos a partir de ~360 mil posições. Um perfil com
  KV sintético escondia esse custo: medir sempre com texto real.

## MTP com cada GPU numa janela

O passo confere 3 tokens. Enquanto a segunda GPU confere a janela atual, a primeira já processa os
3 seguintes, propostos pela cabeça durante a primeira metade do passo. Se tudo for aceito, o próximo
passo só precisa da segunda metade. Se não, a primeira volta ao estado guardado.

| 900 tokens, greedy | Sem adiantar | Adiantando |
|---|---|---|
| Código novo | 94,6 tok/s | 105,1 |
| Edição de arquivo | 108,3 | 131,4 |
| Texto em português | 95,3 | 103,0 |

O texto gerado é idêntico ao do decode simples. Duas armadilhas:

- **KV da cabeça:** ela precisa ter visto o prompt. `plano_enche_mtp` preenche o cache dela com os
  estados do tronco; sem isso a aceitação da primeira proposta em edição caía de 84% para 74%.
- **Anel do indexer:** tem 32 posições, não 4. Com 4, a chave de uma proposta recusada apagava a de
  uma posição aceita do bloco aberto, e o MTP divergia do decode simples sem erro nenhum.

### Conferir mais tokens por passada

Até 2027-01-02 o custo do verify crescia quase junto com a janela. Tempo de GPU por passada, somando as
placas, no mesmo texto e com saída idêntica:

| | 1 token | 3 tokens | 8 tokens |
|---|---:|---:|---:|
| Antes | 13,8 ms | 21,0 | 39,6 |
| Agora | 11,6 | 15,9 | 22,0 (23,6 com 8 mil tokens de contexto) |

- **`q8_0_matvec_janela.comp` (14,6 → 6,6 ms com 8 tokens):** o matvec relia a ativação de todos os tokens
  a cada linha de peso. Agora ela fica em registrador e serve as linhas do workgroup. A redução é em
  borboleta: cada lane termina com um resultado, no lugar de um `subgroupAdd` por token.
- **Pontos de volta dentro do shader (8,6 → 2,4):** `delta_net` e `dn_conv` processam a janela num dispatch
  e gravam o estado depois de cada token. Antes era um dispatch e uma cópia por token.
- **`moe_router.comp` (2,5 → 0,8; no prefill 21,4 → 8,2 por bloco):** o mesmo desenho, em f32.
- **Atenção com menos de 4 mil posições em 8 fatias (1,7 → 0,2 por token):** com uma fatia eram 16
  workgroups numa placa de 60 CUs.

**O verify dá os mesmos bits do decode**, e isso tem de continuar: todo kernel que tem variante por
largura soma na mesma ordem (testes `janela_q80_da_os_bits_do_matvec_comum` e `roteador_bate_com_a_cpu...`).
Com temperatura, um bit diferente já muda o texto.

No servidor, com os prompts do `basalt-bench`:

| | Antes | Agora |
|---|---:|---:|
| JSON repetitivo | 161 a 165 tok/s | 187 a 194 |
| Conversa | 90 a 99 | 109 a 117 |
| Prosa | 67 a 76 | 86 a 89 |
| Conversa sem MTP | 69 | 84 |
| Prefill de 16 mil | 1.097 a 1.106 | 1.156 |

**A janela continua em 3.** Com 8, o JSON vai a 219 tok/s, mas a conversa cai para 64: a cabeça MTP
propõe um token por vez, e quase todas as propostas longas são recusadas. Agrupar os experts no verify
(`moe_agrupado`) também foi medido e piora: 31,6 ms contra 23,9.

## Conferência contra o llama.cpp

Teacher forcing sobre a saída ou o texto de referência, comparando o token mais provável:

| Contexto | Token mais provável igual | Diferença média de logprob |
|---|---|---|
| ~1,6 mil | 62 de 64 | 0,25 |
| 6 mil | 94 de 96 | 0,13 |
| 32 mil | 95 de 96 | 0,09 |

O llama.cpp diverge de si mesmo entre `-sm layer` e `-sm tensor` em 0,13 a 0,19.

## Modo tensor: medido e não implementado

Dividir cada camada entre as placas pede duas trocas por camada, 80 por passo, dentro do command
buffer. O custo está na branch `teste-troca-no-command-buffer`:

- 8,9 µs por troca de 256 bytes, 23 µs de 5,5 KB (o vetor de uma camada), 40 µs de 11 KB.
- Só funciona com o Mesa modificado. O RADV mapeia a memória importada com cache, e a GPU que espera
  relê o valor antigo do próprio L2.
- Com DMA nos dois sentidos cada envio esperaria a fila da outra placa. Por isso a volta do teste
  passa por um buffer na RAM.

Pelo perfil por operação, dividir pouparia ~5,4 dos 18,9 ms de GPU de um passo de 3 tokens. Com as
trocas isso daria algo entre 108 e 128 tok/s em código novo (estimativa), contra 105 medidos. Em
troca, o prefill perderia o pipeline entre as placas, que é o que importa para encher 1M.
