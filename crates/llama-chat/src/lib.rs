#![forbid(unsafe_code)]
//! Chat templates do Qwen3.5/3.8 e do Qwen4 (ChatML com tools em XML), escritos à mão.
//!
//! O template vive nos metadados do GGUF em Jinja — com macros, `namespace`, slicing
//! reverso e `raise_exception`. Em vez de embutir um motor Jinja no runtime, o formato
//! está reimplementado aqui e provado caso a caso contra a saída do Jinja real:
//! `refs/chat_qwen38.json` e `refs/chat_qwen4.json`, gerados por `scripts/gen-chat-refs.py`.
//!
//! O que **não** está implementado, por não ser usado: imagens/vídeo (o runtime não
//! tem visão) e `preserve_thinking=false` (o padrão do template é preservar).

mod json_py;
mod qwen4;
mod render;

pub use render::{ChatError, Esforco, Ferramenta, Formato, Mensagem, Opcoes, Papel, render};
