---
title: "FT001 - Titulo da Feature"
modulo: "nome-do-modulo"
tipo: "caso-de-uso"
doc_version: "1.0.0"
status: "proposto"
criado_em: "YYYY-MM-DD"
last_modified: "YYYY-MM-DD"
last_author: ""
---

# FT001 - Titulo da Feature

**Modulo:** Nome do Modulo

---

## 1. Descricao

> _Descreva de forma resumida o caso de uso / feature._

## 2. Atores

| Ator | Tipo | Descricao |
|------|------|-----------|
| _Nome do Ator_ | Principal | _Descricao do papel_ |
| Sistema | Secundario | - |

## 3. Gatilho

> _O que dispara a execucao desta feature?_

## 4. Pre-condicoes

- [ ] _Condicao 1_
- [ ] _Condicao 2_

## 5. Pos-condicoes

- [ ] _Estado final 1_
- [ ] _Estado final 2_

## 6. Fluxo Principal

| Passo | Ator | Acao | Referencias |
|-------|------|------|-------------|
| <a id="fp-1"></a>**FP-1** | _Ator_ | _Acao detalhada_ | [RN-XXX-001](#rn-xxx-001) |
| <a id="fp-2"></a>**FP-2** | Sistema | _Acao detalhada_ | [FA-1](#fa-1) |
| <a id="fp-3"></a>**FP-3** | Sistema | _Acao detalhada_ | [FE-1](#fe-1) |

## 7. Fluxos Alternativos

### <a id="fa-1"></a>FA-1 - Titulo do Fluxo Alternativo

> _Condicao que origina este fluxo alternativo no passo FP-N._

**Ponto de extensao:** [FP-2](#fp-2)

| Passo | Ator | Acao |
|-------|------|------|
| 1 | _Ator_ | _Acao_ |
| 2 | Sistema | Retorna ao [FP-3](#fp-3) do fluxo principal. |

## 8. Fluxos de Excecao

### <a id="fe-1"></a>FE-1 - MSG-XXX-001 — Titulo da Excecao

> _Condicao que origina este fluxo no passo FP-N._

**Ponto de extensao:** [FP-3](#fp-3)

| Passo | Ator | Acao |
|-------|------|------|
| 1 | Sistema | Exibe mensagem MSG-XXX-001 |
| 2 | Sistema | _Comportamento pos-erro_ |

## 9. Regras de Negocio Aplicadas

<!-- RN-INLINE:START -->
| ID | Nome | Descricao | Origem no Fluxo |
|----|------|-----------|----------------|
| <a id="rn-xxx-001"></a>RN-XXX-001 | _Nome_ | _Descricao_ | [FP-1](#fp-1) |
<!-- RN-INLINE:END -->

## 10. Requisitos Funcionais

<!-- RF-INLINE:START -->
| ID | Descricao | Origem no Fluxo |
|----|-----------|----------------|
| <a id="rf-xxx-001"></a>RF-XXX-001 | _Descricao_ | [FP-1](#fp-1) |
<!-- RF-INLINE:END -->

## 11. Requisitos Nao Funcionais

<!-- RNF-INLINE:START -->
| ID | Categoria | Descricao | Metrica |
|----|-----------|-----------|--------|
| <a id="rnf-xxx-001"></a>RNF-XXX-001 | _Categoria_ | _Descricao_ | _Metrica quantitativa_ |
<!-- RNF-INLINE:END -->

## 12. Requisitos Relacionados

| ID | Titulo | Tipo |
|----|--------|------|
| _Preencher apos vinculacao_ | | |

## 13. Prototipo / Diagrama

> _Inserir imagem ou link para wireframe/mockup._

---

## Historico de Alteracoes

<!-- HISTORICO:START -->
| Versao | Data | Autor | Descricao | Status |
|--------|------|-------|-----------|--------|
| 1.0.0 | YYYY-MM-DD | _Autor_ | Criacao inicial | proposto |
<!-- HISTORICO:END -->

---

## 14. Diagrama de Caso de Uso

```mermaid
flowchart LR
  ator["Nome do Ator"]
  uc(["FT001: Titulo"])
  ator --> uc
  fa1(["FA-1: Titulo"])
  uc -.->|extend| fa1
```
