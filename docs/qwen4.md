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

## O que a arquitetura tem de próprio

| Parte | Onde |
|---|---|
| Hyper-connections: 4 streams, residual de 8192 | `hc_norm`, `hc_quant`, `hc_lo`, `hc_mix` |
| n-gramas (PLE) na camada 1, hash na CPU | `llama-model/src/ple.rs`, `ple_gate`, `ple_conv` |
| Atenção esparsa (QSA) acima de 2.051 posições: os 512 blocos de 4 de maior nota, mais a cauda | `qsa_pool`, `qsa_score`, `qsa_topk`, `qsa_attn` |
| Experts em Q4_K e IQ4_XS | `moe_matvec`, `moe_agrupado` |

As 30 camadas delta-net e as 10 de atenção seguem o caminho do Qwen3.5/3.8.

## Contexto longo

O KV custa 2 KB por token e camada: 20 GiB em 1M. Cada camada de atenção tem o seu buffer. As que
não cabem na VRAM ficam na RAM, o que só é viável porque a QSA lê ~2 mil posições por token. No
prefill, `qsa_uniao.comp` copia cada bloco escolhido da RAM para a VRAM uma vez por passo; sem isso
o prefill de 64k caía de 1.272 para 357 tok/s.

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
- **Anel do indexer:** tem 16 posições, não 4. Com 4, a chave de uma proposta recusada apagava a de
  uma posição aceita do bloco aberto, e o MTP divergia do decode simples sem erro nenhum.

## Conferência contra o llama.cpp

Teacher forcing sobre a saída ou o texto de referência, comparando o token mais provável:

| Contexto | Token mais provável igual | Diferença média de logprob |
|---|---|---|
| ~1,6 mil | 60 de 64 | 0,26 |
| 6 mil | 95 de 96 | 0,13 |
| 32 mil | 95 de 96 | 0,10 |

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
