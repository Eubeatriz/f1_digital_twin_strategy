# Documentacao do Projeto

Este diretorio contem toda a documentacao do projeto, organizada por tipo de artefato.

## Estrutura

| Pasta | Conteudo | Padrao de Nomes |
|-------|----------|-----------------|
| `epicos/` | Epicos do projeto | `EP001-Titulo-do-Epico.md` |
| `features/` | Features / Casos de Uso | `FT001-Titulo-da-Feature.md` |
| `requisitos/` | Requisitos Funcionais e Nao Funcionais | `Requisitos-Funcionais.md`, `Requisitos-Nao-Funcionais.md` |
| `regras-negocio/` | Regras de Negocio | `Regras-de-Negocio.md` |
| `mensagens/` | Mensagens de Sistema | `Mensagens-de-Sistema.md` |
| `dicionario-dados/` | Dicionario de Dados | `Dicionario-de-Dados.md` |
| `bugs/` | Registro de Bugs | `BUG-MOD-001-Titulo.md` |
| `tasks/` | Tarefas Tecnicas | `TSK-MOD-001-Titulo.md` |

## Convencao de IDs

| Artefato | Padrao | Exemplo |
|----------|--------|---------|
| Epico | `EP` + 3 digitos | EP001 |
| Feature | `FT` + 3 digitos | FT001 |
| Requisito Funcional | `RF-[MODULO]-NNN` | RF-AUTH-001 |
| Requisito Nao Funcional | `RNF-[MODULO]-NNN` | RNF-AUTH-001 |
| Regra de Negocio | `RN-[MODULO]-NNN` | RN-PAG-001 |
| Mensagem de Sistema | `MSG-[MODULO]-NNN` | MSG-AUTH-001 |
| Bug | `BUG-[MODULO]-NNN` | BUG-API-001 |
| Task | `TSK-[MODULO]-NNN` | TSK-INFRA-001 |

## Ciclo de Vida dos Documentos

`proposto` → `aprovado` → `implementado` → `verificado` → `satisfeito` → `obsoleto`

## Como Usar

1. Copie o template da pasta correspondente (arquivos `_template-*.md`)
2. Renomeie seguindo o padrao de nomes
3. Preencha todas as secoes obrigatorias
4. Mantenha a rastreabilidade entre documentos atualizada
5. Atualize o historico de alteracoes a cada modificacao
