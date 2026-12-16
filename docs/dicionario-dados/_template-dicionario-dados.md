---
title: "Dicionario de Dados"
modulo: "nome-do-modulo"
tipo: "dicionario-dados"
doc_version: "1.0.0"
status: "proposto"
criado_em: "YYYY-MM-DD"
last_modified: "YYYY-MM-DD"
last_author: ""
---

# Dicionario de Dados — Nome do Modulo

## Referencia de Tipos

| Tipo | Descricao | Exemplo |
|------|-----------|---------|
| String(n) | Texto com tamanho maximo n | String(100) |
| Text | Texto longo sem limite definido | - |
| Integer | Numero inteiro | 42 |
| Long | Numero inteiro longo | 9999999999 |
| Decimal(p,s) | Numero decimal com p digitos e s casas | Decimal(10,2) |
| Boolean | Verdadeiro ou falso | true/false |
| Date | Data sem hora | 2026-09-01 |
| DateTime | Data com hora | 2026-09-01T10:30:00Z |
| UUID | Identificador unico universal | 550e8400-e29b... |
| Enum{v1,v2} | Enumeracao de valores | Enum{ativo,inativo} |
| FK→Entidade | Chave estrangeira | FK→Usuario |
| JSON | Objeto JSON | {} |

## Indice de Entidades

| Entidade | Descricao | Features Relacionadas |
|----------|-----------|----------------------|
| _NomeEntidade_ | _Descricao_ | FT001, FT002 |

---

## NomeEntidade

### Atributos

| ID | Atributo | Tipo | Tamanho | Obr | Chave | Unico | Padrao | Dominio/Restricoes | Origem no Fluxo |
|----|----------|------|---------|-----|-------|-------|--------|--------------------|-----------------|
| <a id="attr-ent-001"></a>ATTR-001 | id | UUID | - | S | PK | S | auto | - | - |
| <a id="attr-ent-002"></a>ATTR-002 | _campo_ | String(100) | 100 | S | - | N | - | _restricoes_ | FP-1 |
| <a id="attr-ent-003"></a>ATTR-003 | _campo_ | Enum{a,b} | - | S | - | N | a | _restricoes_ | FP-2 |
| <a id="attr-ent-004"></a>ATTR-004 | created_at | DateTime | - | S | - | N | now() | - | - |

### Relacionamentos

| Cardinalidade | Entidade Destino | Campo FK | Descricao |
|---------------|-----------------|----------|-----------|
| 1:N | _OutraEntidade_ | _campo_fk_ | _Descricao do relacionamento_ |
| N:1 | _OutraEntidade_ | _campo_fk_ | _Descricao do relacionamento_ |

---

## Historico de Alteracoes

<!-- HISTORICO:START -->
| Versao | Data | Autor | Descricao | Status |
|--------|------|-------|-----------|--------|
| 1.0.0 | YYYY-MM-DD | _Autor_ | Criacao inicial | proposto |
<!-- HISTORICO:END -->
