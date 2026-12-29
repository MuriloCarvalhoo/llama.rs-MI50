//! Tabela de n-gramas do Qwen4 (`per_layer_token_embd`), lida do disco linha a linha.
//!
//! São 11 GB para usar 16 linhas de 72 bytes por token: não vale VRAM nem RAM. As linhas são
//! lidas por `pread` em paralelo — a latência do SSD é por pedido, e um bloco de prefill de
//! 256 tokens pede 4096 — e o page cache do sistema guarda as que se repetem.

use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use gguf::{GgmlType, GgufFile};
use rayon::prelude::*;

use crate::config::PleConfig;
use crate::error::ModelError;

const TENSOR: &str = "per_layer_token_embd.weight";
/// Bytes do começo de uma parte que bastam para o cabeçalho GGUF. A parte 1 traz o vocabulário
/// inteiro (~10 MB); as demais, poucas centenas de bytes.
const CABECALHO: u64 = 64 << 20;

pub struct PleTabela {
    arquivo: File,
    base: u64,
    ty: GgmlType,
    bytes_linha: usize,
    n_linhas: u64,
}

/// `x-00001-of-00003.gguf` → as três partes; um arquivo inteiro → ele mesmo.
fn partes(modelo: &Path) -> Vec<PathBuf> {
    let nome = modelo.file_name().map(|n| n.to_string_lossy().into_owned());
    let Some((prefixo, total)) = nome.as_deref().and_then(|n| {
        let corpo = n.strip_suffix(".gguf")?;
        let (resto, total) = corpo.rsplit_once("-of-")?;
        let (prefixo, _) = resto.rsplit_once('-')?;
        Some((prefixo.to_owned(), total.to_owned()))
    }) else {
        return vec![modelo.to_path_buf()];
    };
    let n: usize = total.parse().unwrap_or(1);
    (1..=n)
        .map(|i| modelo.with_file_name(format!("{prefixo}-{i:05}-of-{total}.gguf")))
        .collect()
}

impl PleTabela {
    /// Acha a tabela em qualquer das partes do modelo.
    ///
    /// # Errors
    /// Se nenhuma parte tiver a tabela, ou se ela for menor do que os hashes alcançam.
    pub fn abrir(modelo: &Path, cfg: &PleConfig) -> Result<Self, ModelError> {
        let erro = |e: String| ModelError::Config(format!("{TENSOR}: {e}"));
        for parte in partes(modelo) {
            let arquivo =
                File::open(&parte).map_err(|e| erro(format!("{}: {e}", parte.display())))?;
            let tam = arquivo.metadata().map_err(|e| erro(e.to_string()))?.len();
            let mut inicio = vec![0u8; tam.min(CABECALHO) as usize];
            arquivo
                .read_exact_at(&mut inicio, 0)
                .map_err(|e| erro(e.to_string()))?;
            let f = GgufFile::parse(&inicio)?;
            let Some(t) = f.tensors.iter().find(|t| t.name == TENSOR) else {
                continue;
            };
            let [dim, n_linhas] = t.dims[..] else {
                return Err(erro("não é uma matriz".into()));
            };
            let bloco = t.ggml_type.block_size();
            let precisa = cfg
                .offsets
                .iter()
                .zip(&cfg.vocabs)
                .map(|(o, v)| o + v)
                .max()
                .unwrap_or(0);
            if dim != cfg.dim_linha as u64 || !dim.is_multiple_of(bloco) || n_linhas < precisa {
                return Err(erro(format!("[{dim}, {n_linhas}] não serve ao hash")));
            }
            let bytes_linha = usize::try_from(dim / bloco * t.ggml_type.type_size())
                .map_err(|e| erro(e.to_string()))?;
            return Ok(Self {
                base: f.tensor_offset(t),
                ty: t.ggml_type,
                bytes_linha,
                n_linhas,
                arquivo,
            });
        }
        Err(erro("ausente em todas as partes do modelo".into()))
    }

    /// Os vetores dos tokens nas posições `pos0..pos0 + n` de `tokens`, concatenados.
    ///
    /// # Errors
    /// Se a leitura do arquivo falhar.
    pub fn vetores(
        &self,
        cfg: &PleConfig,
        tokens: &[u32],
        pos0: usize,
        n: usize,
    ) -> Result<Vec<f32>, ModelError> {
        let linhas: Vec<u64> = (pos0..pos0 + n)
            .flat_map(|p| cfg.linhas(tokens, p))
            .collect();
        let partes: Vec<Vec<f32>> = linhas
            .par_iter()
            .with_min_len(linhas.len() / 256 + 1)
            .map(|&l| {
                if l >= self.n_linhas {
                    return Err(ModelError::Config(format!("{TENSOR}: linha {l} fora")));
                }
                let mut buf = vec![0u8; self.bytes_linha];
                self.arquivo
                    .read_exact_at(&mut buf, self.base + l * self.bytes_linha as u64)
                    .map_err(|e| ModelError::Config(format!("{TENSOR}: {e}")))?;
                Ok(ggml_cpu::dequant_to_f32(&buf, self.ty)?)
            })
            .collect::<Result<_, _>>()?;
        Ok(partes.concat())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> PleConfig {
        PleConfig {
            camada: 1,
            ngrama: 3,
            por_ngrama: 2,
            kernel: 4,
            eos: 9,
            dim_linha: 32,
            multiplicadores: vec![3, 5, 7],
            offsets: vec![0, 100, 200, 300],
            vocabs: vec![11, 13, 17, 19],
        }
    }

    #[test]
    fn hash_por_ngrama_na_ordem_da_referencia() {
        let bi = (4u64 * 3) ^ (2 * 5);
        let tri = bi ^ 7;
        assert_eq!(
            cfg().linhas(&[1, 2, 4], 2),
            vec![bi % 11, bi % 13 + 100, tri % 17 + 200, tri % 19 + 300]
        );
    }

    #[test]
    fn eos_e_inicio_apagam_o_que_vem_antes() {
        let c = cfg();
        // O EOS na posição 1 apaga também o token da posição 0.
        assert_eq!(c.linhas(&[1, 9, 4], 2), c.linhas(&[5, 9, 4], 2));
        // Começo da sequência vale como EOS.
        assert_eq!(c.linhas(&[4], 0), c.linhas(&[9, 4], 1));
        // O EOS do próprio token não corta o contexto dele.
        assert_ne!(c.linhas(&[1, 2, 9], 2), c.linhas(&[1, 3, 9], 2));
    }

    #[test]
    fn partes_do_modelo() {
        let p = partes(Path::new("/m/x-Q4-00001-of-00002.gguf"));
        assert_eq!(p.len(), 2);
        assert_eq!(
            p.last().map(PathBuf::as_path),
            Some(Path::new("/m/x-Q4-00002-of-00002.gguf"))
        );
        assert_eq!(partes(Path::new("/m/x.gguf")), [Path::new("/m/x.gguf")]);
    }
}
