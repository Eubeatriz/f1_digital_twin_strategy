---
title: "Mensagens de Sistema"
modulo: "nome-do-modulo"
tipo: "mensagens-sistema"
doc_version: "1.0.0"
status: "proposto"
criado_em: "YYYY-MM-DD"
last_modified: "YYYY-MM-DD"
last_author: ""
---

# Mensagens de Sistema — Nome do Modulo

**Epico:** EP001

## Catalogo de Mensagens

| ID | Tipo | Texto | Contexto |
|----|------|-------|----------|
| <a id="msg-xxx-001"></a>MSG-XXX-001 | Sucesso | _Operacao realizada com sucesso._ | _Apos salvar registro_ |
| <a id="msg-xxx-002"></a>MSG-XXX-002 | Erro | _Nao foi possivel processar a solicitacao._ | _Falha na validacao_ |
| <a id="msg-xxx-003"></a>MSG-XXX-003 | Alerta | _Atencao: esta acao nao pode ser desfeita._ | _Antes de exclusao_ |
| <a id="msg-xxx-004"></a>MSG-XXX-004 | Informacao | _Processamento em andamento._ | _Operacao assincrona_ |

## Tipos de Mensagem

- **Sucesso** — Confirmacao de operacao bem-sucedida
- **Erro** — Falha que impede a continuidade da operacao
- **Alerta** — Aviso que requer atencao do usuario
- **Informacao** — Mensagem informativa sem acao necessaria

## Rastreabilidade

<!-- RASTREABILIDADE:START -->
**Epico:** [EP001](../epicos/EP001-Titulo.md)
<!-- RASTREABILIDADE:END -->

## Historico de Alteracoes

<!-- HISTORICO:START -->
| Versao | Data | Autor | Descricao | Status |
|--------|------|-------|-----------|--------|
| 1.0.0 | YYYY-MM-DD | _Autor_ | Criacao inicial | proposto |
<!-- HISTORICO:END -->
