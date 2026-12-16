# Squad 35 — Digital Twin Integrado a um Sistema de Recomendação Inteligente para Estratégias de Corrida na Fórmula 1

> UNICID · Trabalho de Conclusão de Curso (TCC) · 2026/2

O Pit Wall compara estratégias de pneus em replays dos 24 GPs de 2025. O modelo, treinado com temporadas de 2022 a 2024, usa o histórico do vencedor até a volta de decisão para projetar o restante da corrida.

## Instalação e execução

Use **Python 3.12**, **Node.js 24** e **Bun 1.4.5**. Se precisar instalar o Bun pelo Node.js, execute `npm install --global bun@1.4.5`. Consulte a [documentação de instalação do Bun](https://bun.sh/docs/installation) para outras opções.

O modelo e os dados da demonstração vêm no repositório. Depois de instalar as dependências, a aplicação roda localmente.

### 1. Inicie a API na raiz do repositório

**Windows (PowerShell)**

```powershell
py -3.12 -m venv .venv/pitwall
.\.venv\pitwall\Scripts\python.exe -m pip install -r src/backend/requirements.txt
.\.venv\pitwall\Scripts\python.exe -m uvicorn src.backend.app:app --host 127.0.0.1 --port 8000
```

**macOS ou Linux**

No macOS, instale o OpenMP com `brew install libomp` para carregar o LightGBM. Consulte os [requisitos do LightGBM](https://pypi.org/project/lightgbm/4.6.0/#install-from-pypi).

```sh
python3.12 -m venv .venv/pitwall
./.venv/pitwall/bin/python -m pip install -r src/backend/requirements.txt
./.venv/pitwall/bin/python -m uvicorn src.backend.app:app --host 127.0.0.1 --port 8000
```

### 2. Inicie o frontend em outro terminal

Parta da raiz do repositório.

```sh
cd src/front
bun install --frozen-lockfile
bun run dev --host 127.0.0.1 --port 5173 --strictPort
```

Abra o [Pit Wall](http://127.0.0.1:5173/). O painel abre no GP de São Paulo. A [documentação interativa da API](http://127.0.0.1:8000/docs) fica disponível enquanto o backend estiver rodando.

Para abrir novamente, execute os comandos `uvicorn` e `bun run dev` nos respectivos terminais. O [guia do Pit Wall](src/front/README.md) reúne o roteiro da demonstração, as configurações locais e detalhes sobre os resultados.

## Testes

Na raiz, instale as dependências de teste e rode a suíte da API. Os exemplos abaixo usam `python` para representar o executável do ambiente virtual criado acima.

```sh
python -m pip install -r src/backend/requirements-dev.txt
python -m unittest discover -s tests -p "test_pitwall_api.py"
```

Depois de instalar o frontend, rode as verificações na pasta `src/front`.

```sh
bun run lint
bun run typecheck
bun run test
bun run build
```

## Estrutura do repositório

| Pasta | Conteúdo |
| --- | --- |
| [src/backend](src/backend) | API FastAPI para simulações e previsões de ritmo. |
| [src/front](src/front) | Interface Pit Wall, dados de replay e scripts de exportação. |
| [src/notebook](src/notebook) | Notebook, modelo treinado usado pela API e documentação técnica. |
| [src/fastf1_data](src/fastf1_data) | Coleta e validação dos dados históricos. |
| [tests](tests) | Testes de integração da API. |
| [TCC](TCC) | Documentos acadêmicos e template ABNT. |
| [docs](docs) e [Entregas](Entregas) | Documentação de apoio e orientações das entregas. |
| [.github](.github) | Fluxo de integração contínua e templates de issues. |

## Coleta de dados com FastF1

A coleta é opcional para quem roda o painel. Instale os requisitos do coletor em um ambiente virtual e execute os comandos na raiz.

```sh
python -m pip install -r src/fastf1_data/requirements.txt
python src/fastf1_data/data/extraction/race/get_race_data.py --help
```

## Integrantes

| Nome | GitHub | Papel |
| --- | --- | --- |
| Leonardo Kenji Wada | @Wadaleo | Scrum Master |
| Beatriz de Oliveira Cruz | @beatrizcruz04 | Desenvolvedora |
| Gabriel Lisboa | @Glisboa-devU | Tech Lead |
| Larissa Santos da Silva | @larissasantos03 | QA / Tester |
| Nicollas Mercês de Moraes | @nicollasmm | Documentador |
