//! Formato do Qwen4. O que muda em relação ao 3.8: o bloco system do esforço e das ferramentas
//! é sempre o primeiro e os `system` do cliente vêm depois, em qualquer posição; não há quebras
//! de linha em volta do raciocínio nem das chamadas; e a resposta de ferramenta tem papel próprio.

use crate::json_py::para_json_estilo_python;
use crate::render::{Esforco, Mensagem, Opcoes, Papel, escrever_chamada};

const CABECALHO_TOOLS: &str = "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
const FORMATO_TOOLS: &str = "</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>";

pub(crate) fn render(mensagens: &[Mensagem], op: &Opcoes) -> String {
    let esforco = match (op.enable_thinking, op.esforco) {
        (false, _) => "off",
        (true, Esforco::Xhigh) => "xhigh",
        (true, Esforco::High | Esforco::Medium) => "high",
        (true, Esforco::Low) => "low",
    };
    let mut out = format!("<|im_start|>system\nReasoning effort is set to {esforco}.");
    if !op.ferramentas.is_empty() {
        out.push_str(CABECALHO_TOOLS);
        for t in &op.ferramentas {
            out.push_str(&para_json_estilo_python(t));
            out.push('\n');
        }
        out.push_str(FORMATO_TOOLS);
    }
    out.push_str("<|im_end|>\n");

    for m in em_ordem(mensagens) {
        let papel = match m.papel {
            Papel::System => "system",
            Papel::User => "user",
            Papel::Assistant => "assistant",
            Papel::Tool => "tool",
        };
        out.push_str("<|im_start|>");
        out.push_str(papel);
        out.push('\n');
        match m.papel {
            Papel::System | Papel::User => out.push_str(&m.conteudo),
            Papel::Tool => {
                out.push_str(&m.conteudo);
                out.push('\n');
            }
            Papel::Assistant => {
                out.push_str("<think>");
                out.push_str(m.reasoning.trim());
                out.push_str("</think>");
                out.push_str(m.conteudo.trim());
                for c in &m.chamadas {
                    escrever_chamada(&mut out, c);
                }
            }
        }
        out.push_str("<|im_end|>\n");
    }

    if op.add_generation_prompt {
        out.push_str("<|im_start|>assistant\n<think>");
        if !op.enable_thinking {
            out.push_str("</think>");
        }
    }
    out
}

/// As respostas de ferramenta seguidas saem na ordem das chamadas a que respondem. Se alguma não
/// diz a qual responde, o grupo fica como chegou.
fn em_ordem(mensagens: &[Mensagem]) -> Vec<&Mensagem> {
    let mut ids: Vec<&str> = Vec::new();
    let mut saida = Vec::with_capacity(mensagens.len());
    for grupo in mensagens.chunk_by(|a, b| a.papel == Papel::Tool && b.papel == Papel::Tool) {
        match grupo {
            [m] if m.papel != Papel::Tool => {
                if m.papel == Papel::Assistant {
                    ids = m.chamadas.iter().filter_map(|c| c.id.as_deref()).collect();
                }
                saida.push(m);
            }
            respostas => {
                let posicao = |m: &Mensagem| {
                    let id = m.responde.as_deref()?;
                    ids.iter().position(|&i| i == id)
                };
                let mut respostas: Vec<&Mensagem> = respostas.iter().collect();
                if respostas.iter().all(|m| posicao(m).is_some()) {
                    respostas.sort_by_key(|m| posicao(m));
                }
                saida.extend(respostas);
            }
        }
    }
    saida
}
