# Manual técnico do notebook final de Fórmula 1

**Projeto** TCC da Squad 35  
**Notebook** `TCC_F1_Modelo_Geral_Vencedores_2025_Final.ipynb`  
**Data** 6 de novembro de 2026  
**SHA-256 do notebook entregue** `33ee100fea2e4bc1ba9a9a46df96311a619e415b32121a4e0f80d73b1d550acb`  
**Escopo** implementação, protocolo experimental, interfaces, execução e rastreabilidade

Este manual descreve como o protótipo recebe os dados, treina os estimadores, produz previsões e compara cenários. Os valores observados, a leitura dos gráficos e as conclusões da nova rodada compõem um relatório de resultados separado, baseado nas saídas geradas após a execução.

## Sumário

1. [Visão geral e arquitetura](#1-visão-geral-e-arquitetura)
2. [Dados e controles de qualidade](#2-dados-e-controles-de-qualidade)
3. [Protocolo temporal](#3-protocolo-temporal)
4. [Atributos, alvos e referências](#4-atributos-alvos-e-referências)
5. [Modelos e política de ritmo](#5-modelos-e-política-de-ritmo)
6. [Evolução do desempenho dos pneus](#6-evolução-do-desempenho-dos-pneus)
7. [Pit stops e comparação de estratégias](#7-pit-stops-e-comparação-de-estratégias)
8. [Avaliação e incerteza](#8-avaliação-e-incerteza)
9. [Contrato de inferência](#9-contrato-de-inferência)
10. [Replay por volta e avaliação por circuito](#10-replay-por-volta-e-avaliação-por-circuito)
11. [Execução e reprodução](#11-execução-e-reprodução)
12. [Arquivos produzidos e mapa das células](#12-arquivos-produzidos-e-mapa-das-células)
13. [Diagnóstico e limitações](#13-diagnóstico-e-limitações)
14. [Evidências para o relatório de resultados](#14-evidências-para-o-relatório-de-resultados)

## 1. Visão geral e arquitetura

O protótipo trabalha com uma decisão ao fim da volta `L`. A partir do ritmo recente, do estado dos pneus, da telemetria agregada e do contexto de corrida, estima tempos futuros e compara o acumulado de cenários em uma janela comum. Uma alternativa mantém o stint. As outras simulam uma parada, com opções de composto e de momento. O ranking ordena os cenários pelo total estimado.

| Tarefa | Unidade de análise | Saída |
|---|---|---|
| Continuidade | Volta de origem e horizonte no mesmo stint | Tempo previsto para a volta-alvo e delta ajustado de ritmo |
| Setores | Pares de continuidade | Tempos estimados de S1, S2 e S3, quando disponíveis |
| Degradação de desempenho | Janela válida de um stint | Taxa histórica, tendência recente e tendência do ritmo previsto |
| Pós-pit | Contexto anterior à parada e composto de destino | Tempo de volta limpa após a troca |
| Transição nos boxes | Entrada e saída observadas ou simuladas | Excesso sobre referências de ritmo limpo e penalidade total |
| Estratégia | Estado observado e janela de comparação | Total previsto, diferença para continuar e ranking exploratório |
| Replay | Passagem histórica por volta | Estado da pista, estimativas, bloqueios e avisos |

O notebook orquestra o fluxo. Os 14 blocos `%%engine` registram código no dicionário `PARTS`. A seção 04 concatena os blocos na ordem de `ENGINE_ORDER`, grava e importa `f1_strategy.py`. As classes ficam importáveis para o carregamento dos objetos serializados em joblib. Após alterar um bloco do motor, execute novamente a montagem e as etapas dependentes.

```mermaid
flowchart TD
    A["Parquets e inventário"] --> B["Voltas elegíveis e atributos"]
    B --> C["Pares de ritmo e de pit"]
    C --> D["Seleção, calibração e reajuste"]
    D --> E["Pacote-base"]
    E --> F["Avaliação dos vencedores"]
    E --> G["Replay por volta"]
    E --> H["Política por horizonte"]
    F --> H
    H --> I["Relatório consolidado por GP"]
    G --> J["Frames e auditoria do replay"]
```

| Componente | Responsabilidade |
|---|---|
| `f1_strategy.py` | Ingestão, transformações, modelos, avaliação e funções de inferência |
| `modelo/modelo.joblib` | Estimadores ajustados e metadados do pacote-base |
| `f1_replay.py` | Alinhamento temporal dos eventos de pista e atualização de sessões históricas |
| `f1_all_circuits.py` | Seleção do método de ritmo por horizonte, primeira decisão elegível e exportação consolidada |
| `melhorias_todos_circuitos/modelo_todos_circuitos.joblib` | Pacote com roteamento por horizonte e bandas de ritmo recalibradas |

## 2. Dados e controles de qualidade

### 2.1 Estrutura esperada

O treinamento lê Parquets previamente extraídos no Google Drive. A configuração padrão exige as rodadas previstas de 2022, 2023, 2024 e 2025, com **22, 22, 24 e 24 GPs**, respectivamente. O inventário guarda caminhos relativos, tamanho em bytes e SHA-256.

```text
raw_detailed/
└── AAAA/
    └── <local>/
        └── roundNN/
            ├── laps.parquet
            ├── results.parquet
            ├── weather.parquet
            ├── track_status.parquet
            └── telemetry/
                └── car/
                    └── driver_<número>.parquet
```

| Arquivo | Campos ou função |
|---|---|
| `laps.parquet` | Ano, rodada, piloto, número do carro, circuito, equipe, volta, instante de conclusão, tempo de volta, setores, stint, idade e composto do pneu, posição e indicadores da passagem |
| `results.parquet` | Associação entre número e identidade na ingestão. A classificação final identifica o vencedor de cada GP de 2025 |
| `weather.parquet` | `Time`, `TrackTemp`, `AirTemp`, `Humidity`, `Rainfall` e `WindSpeed` |
| `telemetry/car/driver_*.parquet` | Amostras associadas a `LapNumber`, com velocidade, acelerador, freio, RPM, marcha e DRS. O inventário as inclui quando `USE_TELEMETRY=True` |
| `track_status.parquet` | Linha do tempo de estados de pista do replay. O treinamento usa o indicador `TrackStatus` da própria volta |

`TimeSeconds` indica o instante de fim de volta no relógio relativo da sessão. `LapTimeSeconds` indica a duração da volta. `weather.Time` é convertido em segundos na mesma referência. A junção de clima olha para trás e admite um registro de até **480 s** de idade. Uma medição ausente ou antiga fica desconhecida. O arquivo de clima e sua coluna `Time` são exigidos na ingestão de treino. No replay, a ausência dos arquivos de clima ou estado de pista é representada como contexto desconhecido.

A telemetria é agregada por piloto e volta, a partir do `LapNumber` atribuído na extração. O agregador de treino mantém grupos com pelo menos 25 amostras. Quando há telemetria no replay, o módulo verifica se cada amostra pertence ao intervalo da volta atribuída, do início exclusivo ao fim inclusivo. Os indicadores de cobertura na auditoria medem a presença de `tel_speed_mean` e `TrackTemp`, respectivamente.

### 2.2 Chaves, elegibilidade e coorte

- A chave do participante em um evento é `Year + RoundNumber + DriverNumber`. Acrescentar `LapNumber` identifica uma volta, e `Stint` separa os trechos associados a cada jogo.
- Para continuidade, a volta precisa estar entre 2 e 100, durar de 45 a 300 s, ter stint conhecido, composto aceito e idade entre 0 e 90 voltas. `TrackStatus="1"` indica condição verde. Voltas de entrada e saída dos boxes, apagadas, sintéticas ou imprecisas ficam fora desse conjunto. Os componentes de pit têm filtros próprios.
- O manifesto de vencedores exige exatamente um primeiro colocado por GP. Usa as colunas disponíveis entre `Position` e `ClassifiedPosition`. Havendo as duas, ambas precisam apontar para o mesmo participante. A posição corrente usada pelo modelo vem da volta. A posição final serve à construção da coorte.
- A preparação audita identidades ausentes e pode recuperá-las de GPs anteriores da mesma temporada se número e sigla tiverem associação única. `DriverIdOriginal`, `TeamEntity` e `CarSeason` ajudam a rastrear registros. A lista de atributos proíbe identidades e campos de classificação final. As chaves de piloto e equipe aparecem em junções, auditorias e relatórios.
- `RAW_TRAIN` reúne os participantes disponíveis de 2022–2024. `RAW_COMPARISON` mantém o vencedor por GP em 2025. A auditoria de ingestão vem antes desse filtro. Suas contagens descrevem todos os dados lidos.

Os compostos reconhecidos são `SOFT`, `MEDIUM`, `HARD`, `INTERMEDIATE` e `WET`. Idade do pneu é registrada em voltas. `FreshTyre` informa a condição de jogo novo no início do stint. Para cenários de pit, o composto de destino pertence à ação simulada.

## 3. Protocolo temporal

| Período | Uso |
|---|---|
| **2022–2023** | Ajustar candidatos de ritmo, a proxy usada na seleção e os candidatos iniciais dos experimentos |
| **2024, rodadas 1–12** | Selecionar algoritmos, limites de árvores, regras por horizonte, políticas de pit e pesos de combinação |
| **2024, rodadas 13–24** | Calibrar margens diagnósticas e limiares com configurações já escolhidas |
| **2022–2024** | Reajustar os estimadores que alimentam a avaliação e o pacote-base, com as configurações selecionadas |
| **2025, vencedores** | Avaliar as previsões com o ajuste congelado e produzir contextos, métricas, rankings e replay |

Para calibrar componentes de pit, o ajuste preliminar pode incorporar 2024 H1 após a seleção. O perfil histórico de degradação usa 2022–2023 e 2024 H1 com a proxy estimada em 2022–2023. Ele fica congelado antes da sua calibração em 2024 H2.

A classificação final identifica o piloto do caso. Para cada inferência, `historical_request` corta o histórico na volta de decisão. Os tempos futuros são alvos da avaliação e ajudam a verificar a elegibilidade da janela. Clima e telemetria usados como atributos vêm da origem. Nas análises de pit, o composto realmente usado é fornecido como ação observada que será avaliada. A temporada de 2025 já foi consultada durante o desenvolvimento. Os resultados descrevem uma avaliação retrospectiva.

## 4. Atributos, alvos e referências

### 4.1 Proxy de combustível e alvo de continuidade

O motor estima `g`, um ganho aproximado em segundos por volta. Compara stints consecutivos do mesmo participante e evento, com o mesmo composto seco e idades entre 3 e 7 voltas, usando medianas. Exige pelo menos duas voltas de suporte em cada stint. O intervalo entre as posições medianas de volta fica entre 6 e 75 voltas. Quando ambas as temperaturas são conhecidas, a diferença admitida é de até 4 °C. As estimativas por circuito são aproximadas da mediana global conforme o suporte. Com suporte global insuficiente, usa **0,035 s por volta**. O ganho estatístico também pode refletir evolução de pista e condução.

Se `t(L)` é o tempo observado na volta `L`, `h` é a distância até o alvo e `A(L)` é a âncora ajustada de ritmo, o motor calcula:

```text
tempo_ajustado(L)    = t(L) + g × (L − 1)
alvo_delta(L, h)    = tempo_ajustado(L + h) − A(L)
tempo_previsto      = A(L) + delta_previsto − g × (L + h − 1)
persistência        = A(L) − g × (L + h − 1)
ritmo constante     = A(L) − g × (L − 1)
```

A âncora `A(L)` é a mediana ajustada das três últimas voltas limpas consecutivas do mesmo stint, quando disponíveis, ou o tempo ajustado da própria origem. A persistência mantém a âncora no espaço ajustado e projeta a redução estimada em função da volta-alvo. O ritmo constante usa o valor recolocado na escala da origem.

Exemplo didático. Com origem na volta 20, ritmo recente de 90,000 s na escala da origem e `g = 0,035 s/volta`, o ritmo constante mantém 90,000 s na volta 25. A persistência ajustada projeta 89,825 s. O regressor pode estimar um delta em relação a essa referência conforme os atributos.

### 4.2 Dicionário dos atributos de continuidade

| Atributo | Construção ou interpretação |
|---|---|
| `Circuit`, `Compound` | Circuito normalizado e composto corrente |
| `Year`, `LapNumber`, `Stint` | Ano, volta de origem e stint observado |
| `TargetLap`, `Horizon` | `L + h` e distância em voltas entre origem e alvo |
| `TyreLife`, `TargetTyreLife` | Idade atual e idade projetada `TyreLife + h` para continuidade |
| `FreshTyre`, `Position` | Indicador do jogo e posição corrente observada |
| `TrackTemp`, `AirTemp` | Temperaturas de pista e ar em °C |
| `Humidity`, `Rainfall`, `WindSpeed` | Umidade, chuva observada e vento na origem |
| `anchor_adjusted` | Tempo ajustado da volta de origem |
| `pace_anchor_adjusted` | Âncora de ritmo usada na definição do alvo e nas referências |
| `pace_3_adjusted`, `pace_5_adjusted` | Medianas das três ou cinco voltas consecutivas disponíveis |
| `pace_slope_3` | Diferença ajustada entre as pontas da janela de três voltas, dividida por dois |
| `pace_delta_1` | Diferença ajustada entre a volta atual e a anterior |
| `pace_spread_5` | Máximo menos mínimo do tempo ajustado em cinco voltas |
| `pace_acceleration_5` | Diferença entre as médias das duas voltas recentes e das duas mais antigas da janela de cinco |
| `tyre_age_horizon_interaction` | Produto da idade atual pelo horizonte |
| `fuel_proxy_gain_s_per_lap` | Ganho estatístico por volta, estimado no período apropriado |
| `sector1_anchor`, `sector2_anchor`, `sector3_anchor` | Referências recentes de tempo para cada setor |
| `tel_speed_mean`, `tel_speed_std`, `tel_speed_max` | Média, desvio-padrão e máximo de velocidade da volta |
| `tel_throttle_mean`, `tel_brake_ratio` | Média de abertura do acelerador e fração de amostras com freio |
| `tel_rpm_mean`, `tel_gear_changes` | RPM médio e contagem de mudanças de marcha dentro da volta |
| `tel_drs_ratio` | Fração de amostras com os códigos de DRS tratados como ativos pelo agregador |

`make_pairs` cria um par quando a sequência de voltas elegíveis no mesmo stint alcança exatamente `L + h`. Históricos com lacunas perdem as estatísticas que exigem consecutividade. O modelo aprende `y_delta_adjusted`. As métricas de tempo de volta usam a previsão recolocada na escala original, em segundos.

### 4.3 Outros conjuntos supervisionados

| Conjunto | Alvo e particularidade |
|---|---|
| Setores | Duração observada de cada setor na volta-alvo. A política pode escolher persistência, persistência reconciliada ou regressão reconciliada ao total |
| Especialista de stint | Mudança de ritmo ajustado condicionada à idade do pneu e ao horizonte |
| Ritmo limpo pós-pit | Tempo em voltas limpas do novo stint, dado o contexto pré-pit e o composto de destino |
| Entrada e saída dos boxes | Excesso observado sobre referências estatísticas de volta limpa. A saída pode incluir aquecimento e outros efeitos da transição |
| Acumulado direto | Diferença entre o tempo total observado na janela e a referência acumulada do ritmo pré-pit |

As listas estão em `general_feature_contract()`. Nos estimadores de pit, `PreviousCompound` descreve o composto atual e `Compound` descreve o de destino. O estimador direto acrescenta atributos da janela, como o total de referência pré-pit e a quantidade de voltas limpas após a transição.

## 5. Modelos e política de ritmo

Os candidatos de continuidade são **LightGBM com objetivo de regressão padrão**, **LightGBM com perda L1**, **CatBoost**, **XGBoost** e **HistGradientBoosting**. São regressores supervisionados baseados em gradient boosting com árvores. No candidato L1, a perda é o valor absoluto do erro. `RegressorAdapter` ordena colunas, congela categorias quando necessário e converte os atributos numéricos. O treino roda em CPU e a semente do motor é 42.

| Ramo | Horizontes no treino e na avaliação |
|---|---|
| `short` | 1, 2, 3, 4 e 5 voltas |
| `long` | 6, 7, 8, 9, 10, 12, 15 e 20 voltas |

Os candidatos são ajustados separadamente por ramo. A interface aceita janelas inteiras de 1 a 20 voltas. Horizontes intermediários fora da grade têm `evaluated_horizon=false` e usam a política da distância disponível mais próxima.

| Implementação | Configuração principal no adaptador |
|---|---|
| LightGBM e LightGBM L1 | Taxa 0,045, até 24 folhas, mínimo de 60 exemplos por folha e regularização L2 de 10 |
| CatBoost | Taxa 0,045, profundidade 6 e regularização de folha de 8 |
| XGBoost | Taxa 0,045, profundidade 6, peso mínimo do nó 20, amostragem de linhas 0,85 e colunas 0,9 |
| HistGradientBoosting | Taxa 0,055, até 25 folhas, mínimo de 45 exemplos por folha e regularização L2 de 8 |

A comparação de ritmo começa com limite de 450 iterações. Com validação disponível, LightGBM, CatBoost e XGBoost usam parada antecipada de 45 iterações sem melhora. HistGradientBoosting usa o limite configurado. O reajuste de ritmo reaproveita os limites por ramo registrados em `REFIT_ITERATIONS`.

1. `compare_models` mede cada candidato nas rodadas 1–12 de 2024. `select_champions` prioriza quem satisfaz as proteções de MAE, RMSE e consistência por GP frente à persistência. Ordena os candidatos admissíveis por MAE com peso igual por GP, MAE global e nome. Se nenhum candidato passar as proteções, usa a mesma ordenação no conjunto completo.
2. `horizon_gates` verifica se o modelo-base deve ser usado em cada horizonte. A regra exige pelo menos 100 pares, quatro GPs, ganho de MAE superior a 0,015 s, RMSE sem piora e ganho em pelo menos metade dos GPs frente à persistência.
3. A seção 08 testa misturas com o especialista de stint e o prior de trajetória em 2024 H1. Um peso zero indica contribuição nula à previsão escolhida.
4. A seção 12 reajusta os estimadores de ritmo com 2022–2024 e aplica as escolhas fixadas. A seção 17 serializa o pacote-base usado nas seções 18, 18B e 19.
5. A seção 20 inclui **ritmo recente constante** na escolha por horizonte. O candidato com ML precisa ter ao menos 0,015 s de ganho no MAE global e no MAE com peso igual por GP, RMSE sem piora e ganho em pelo menos metade dos GPs frente a **cada** referência. Também exige 100 pares e quatro GPs. Se os critérios falharem, usa a melhor referência de 2024 H1 pelo MAE com peso igual por GP, com desempate por RMSE e nome.
6. `RoutedPredictor` mantém a proteção original dentro do ramo de ML e representa as duas referências no espaço do alvo ajustado. A seção 20 recalibra as bandas de ritmo e o limiar de desvio em 2024 H2. Os componentes de pit são reaproveitados.

A ablação remove grupos de atributos e repete comparações em 2024 H1. A variação no erro mede contribuição preditiva naquele recorte. Para atribuir um efeito físico específico a pneus, combustível ou clima seriam necessários dados e controles adicionais.

## 6. Evolução do desempenho dos pneus

O notebook separa três sinais no bloco `degradation`.

| Campo | Significado |
|---|---|
| `historical_reference` | Taxa de variação de ritmo ajustado em grupos com o mesmo composto e estado de chuva, refinados por idade, circuito e temperatura quando há suporte |
| `recent_observation` | Inclinação calculada com as três voltas recentes consecutivas do próprio contexto, nas escalas bruta e ajustada |
| `forecast_trend` | Variação entre os extremos disponíveis da trajetória prevista, expressa em segundos por volta no espaço ajustado |

Para o perfil histórico, uma janela com extensão três parte de `L` e vai até `L+3`. A origem e as três voltas seguintes precisam ser elegíveis, consecutivas e do mesmo stint, com composto e estado de chuva constantes. A idade progride uma volta por passagem, e a temperatura pode variar até 3 °C em relação à origem. O alvo é `[tempo_ajustado(L+3) − tempo_ajustado(L)] / 3`. Um valor positivo indica que o tempo cresceu. Valores negativos também entram na distribuição.

As medianas são agregadas primeiro por stint e depois por GP. Um grupo precisa de **três GPs e cinco stints**. As estimativas de grupos mais específicos são aproximadas das mais amplas conforme o suporte, preservando composto e estado de chuva. A banda da taxa usa 2024 H2, com pelo menos **60 janelas e três GPs** no grupo de composto e chuva. A curva acumulada é uma ilustração sob clima observado fixo. A taxa diagnóstica é exportada separadamente do tempo previsto e do custo de estratégia. Medir o desgaste físico da borracha exigiria dados específicos.

Na seção 13, compare a tendência prevista com uma trajetória plana e com uma inclinação histórica constante. Os erros dessa tarefa têm unidade **s/volta**. Os erros da previsão da duração de uma volta têm unidade **s**.

## 7. Pit stops e comparação de estratégias

### 7.1 Entrada, saída e ritmo após a troca

Uma transição observada usa uma origem limpa na volta `L`, `PitIn` em `L+1` e `PitOut` em `L+2`. A preparação verifica troca de stint, pista verde nas passagens, consistência dos marcadores e idade de saída de uma volta para a amostra de pneu novo. Os alvos de entrada e saída são excessos sobre referências de volta limpa. Na saída, a referência observacional usa as primeiras voltas limpas do novo stint nas idades de 2 a 6. Em inferência, essa referência vem do estimador de pós-pit.

| Família | Exemplo de transição |
|---|---|
| `slick_to_slick` | Médio para duro |
| `slick_to_wet` | Médio para intermediário |
| `wet_to_slick` | Intermediário para duro |
| `wet_to_wet` | Intermediário para chuva |

O experimento de pós-pit compara uma política por família com um controle agrupado. A política pode usar medianas contextuais de ritmo absoluto ou de delta e, quando suporte e desempenho justificam, combiná-las com um regressor. A referência absoluta de destino serve como fallback quando transportar o ritmo anterior seria uma hipótese fraca. O método efetivo aparece nas tabelas de seleção de 2024.

A penalidade conjunta combina ou substitui os excessos de entrada e saída conforme a seleção. O acumulado tem uma soma de componentes e um estimador direto do total. A política de 2024 pode usar a referência estatística ou uma mistura selecionada por família e horizonte. A avaliação nas paradas observadas usa janelas de **5, 8 e 10 voltas**. As bandas por contexto aplicam-se a pit imediato com suporte. Adiamentos e penalidades informadas manualmente ficam fora dessa calibração.

### 7.2 Como os cenários são construídos

| Alternativa | Cálculo |
|---|---|
| `stay` | Soma dos tempos previstos de continuidade na janela |
| `pit_after_0_<COMPOSTO>` | Entrada na volta seguinte, saída na posterior e projeção do novo stint |
| `pit_after_k_<COMPOSTO>` | Soma das voltas projetadas antes da parada, da transição e das voltas limpas após a troca |

O deslocamento `k` é o número de voltas a manter antes de entrar nos boxes. Com `L=20` e `k=2`, o cenário mantém as voltas 21 e 22, entra na 23 e sai na 24. A janela padrão admite até três voltas de adiamento, respeitando o horizonte e o espaço para a transição. O total de voltas restantes pode limitar a janela quando informado. Na comparação consolidada, a janela é de **10 voltas**, com `HARD`, `MEDIUM` e `SOFT` como opções hipotéticas.

O ranking usa totais finitos. `delta_vs_stay_seconds` é o total do cenário menos o total de continuar. `lowest_estimated_scenario` identifica o menor total disponível. `preferred_scenario` permanece `null` e o contrato registra a comparação como exploratória. As projeções assumem o contexto observado e jogos novos nas trocas. Tráfego futuro, gestão do inventário de pneus e reações dos adversários ficam fora do simulador. As bandas de tempo total descrevem o erro daquele total. Medir a incerteza da vantagem relativa exigiria uma avaliação própria da diferença.

### 7.3 O que é comparado com dados reais

Para avaliar uma parada real, o motor recebe a ação observada e os atributos disponíveis antes da entrada. Compara a previsão com o tempo registrado de entrada, saída e voltas limpas subsequentes na mesma janela. Uma parada pode contribuir para vários horizontes. O resumo separa a política publicada, a referência estatística, a soma de componentes e o modelo direto. Cenários alternativos recebem totais simulados, pois o histórico contém apenas a ação realizada.

## 8. Avaliação e incerteza

| Medida | Uso |
|---|---|
| **MAE** | Média dos erros absolutos, em segundos por previsão de volta ou por janela acumulada |
| **RMSE** | Raiz da média dos erros ao quadrado, com peso maior para erros grandes |
| **MAE com peso igual por GP** | Média dos MAEs individuais dos GPs, equilibrando eventos com diferentes quantidades de pares |
| **Cobertura empírica** | Fração de observações dentro das bandas disponíveis, acompanhada do suporte e da disponibilidade |
| **MAE de tendência** | Erro absoluto médio da inclinação, em segundos por volta |
| **Bootstrap por GP** | Reamostra GPs inteiros e compara os erros dos métodos nos mesmos casos |

O mesmo GP fornece vários pares, com origens e horizontes sobrepostos. O agrupamento preserva essa dependência no bootstrap. A seção 20 calcula intervalos de 95% da diferença de MAE e RMSE com 5.000 reamostragens. Uma diferença negativa em `modelo − referência` favorece o modelo. Quando o intervalo inclui zero, a comparação admite ganhos e perdas. Uma linha de circuito na seção 20 descreve o GP avaliado naquele local.

As **bandas de ritmo** usam resíduos de 2024 H2 por horizonte. A margem considera o quantil agrupado dos erros absolutos e, quando há suporte, os quantis por GP. O notebook transfere essas margens do ajuste de seleção para o ajuste final. A cobertura deve ser lida nos dados de avaliação e em cada recorte relevante.

As **bandas do acumulado com pit** usam horizonte, família de transição e estado da chuva na decisão. O cálculo exige pelo menos três GPs de calibração no contexto. O relatório distingue quantidade com banda, quantidade sem banda e cobertura entre as previsões com banda. Chuva observada, ausência registrada de chuva e chuva desconhecida têm tratamento próprio.

O **alerta** compara a previsão anterior com o tempo observado da volta correspondente. O limiar usa os resíduos de 2024 H2. O sinal mede desvio de ritmo e pode refletir tráfego, pista, clima, condução ou pneus.

## 9. Contrato de inferência

### 9.1 Funções de entrada

| Função | Uso |
|---|---|
| `f1_strategy.predict_live(request, bundle)` | Inferência de fim de volta com o pacote-base |
| `f1_strategy.advance_session(session, observation, bundle)` | Atualiza o estado observado e devolve uma previsão com os mesmos pesos |
| `f1_all_circuits.predict_live(request, bundle)` | Aplica a política de ritmo por horizonte do pacote consolidado |
| `f1_strategy.historical_request(raw, decision_lap, ...)` | Constrói uma requisição a partir das voltas disponíveis de um participante até a origem |

`predict_live` é uma função Python. Para usar o contrato fora do notebook, instale as versões registradas em `requirements.txt`, disponibilize o módulo correspondente no caminho de importação e carregue apenas um pacote joblib de origem confiável. O pacote consolidado precisa dos módulos `f1_strategy.py` e `f1_all_circuits.py`.

### 9.2 Campos de requisição

| Campo | Tipo ou regra principal |
|---|---|
| `circuit`, `compound` | Textos obrigatórios. O circuito precisa ter suporte no treino e o composto precisa ser reconhecido |
| `year`, `current_lap`, `stint` | Ano, volta de decisão e stint corrente. Volta zero representa pré-corrida |
| `tyre_life` | Idade em voltas, de 0 a 90 na validação pública. Exigida em volta de corrida |
| `current_stint_start_lap` | Início do stint. Pode ser substituído pela identificação do stint em cada volta do histórico |
| `position`, `total_laps`, `fresh_tyre` | Posição observada, total previsto de voltas se conhecido e indicação de jogo novo |
| `recent_laps` | Lista de voltas com `lap` e `lap_time_seconds`. Pode incluir `stint`, três `sectors_seconds` e telemetria |
| `weather` | `track_temp_c`, `air_temp_c`, `humidity_percent`, `rainfall` e `wind_speed_mps`. Chuva aceita booleano ou ausência |
| `telemetry` | Objeto com os campos `tel_*` agregados. Proporções usam 0–1 e acelerador usa 0–100 |
| `horizon`, `pit_window_laps` | Janela de previsão de 1–20 e atraso máximo de 0–20. Padrões 10 e 3 |
| `available_compounds` | Lista das opções de troca, com remoção de duplicatas na normalização |
| `pit_loss_seconds` | Sobrescrita opcional de penalidade. O cenário fica fora da calibração automática dessa penalidade |
| `previous_forecast` | Volta e tempo estimado da previsão anterior, para diagnóstico de desvio |
| `driver`, `driver_id`, `team` | Campos opcionais aceitos pelo contrato. A lista de atributos exclui essas identidades |

Exemplo **didático** de requisição para um circuito com suporte.

```json
{
  "circuit": "Spielberg",
  "year": 2025,
  "current_lap": 20,
  "stint": 1,
  "current_stint_start_lap": 6,
  "compound": "MEDIUM",
  "tyre_life": 15,
  "weather": {"rainfall": false, "track_temp_c": 38},
  "recent_laps": [
    {"lap": 18, "lap_time_seconds": 71.05},
    {"lap": 19, "lap_time_seconds": 71.12},
    {"lap": 20, "lap_time_seconds": 71.24}
  ],
  "available_compounds": ["HARD", "SOFT"],
  "horizon": 10,
  "pit_window_laps": 3
}
```

Para atualizar uma sessão, `observation` identifica a nova volta e pode trazer tempo, stint, composto, idade, setores, clima, telemetria, posição e indicadores como `pit_in`, `pit_out`, `track_status`, `is_clean_lap`, `is_accurate` e `deleted`. O motor valida a ordem e reinicia o histórico quando perde continuidade do stint ou encontra uma transição incompatível. O replay acrescenta a verificação cronológica da pista.

### 9.3 Campos de resposta

O contrato de inferência usa a versão `1.2`. Os frames de replay registram `replay_schema_version="1.1"`, e o JSON consolidado registra `schema_version="all_circuits_1.0"`.

| Campo | Conteúdo |
|---|---|
| `schema_version`, `status` | Versão e estado geral. Exemplos são `ok`, `pre_race`, `race_finished` e `insufficient_history` |
| `context` | Circuito, ano, volta, stint, composto e idade |
| `forecast.laps[]` | Volta-alvo, horizonte, método, ramo, tempo estimado, setores, extrapolação de idade e banda quando disponível |
| `forecast.fuel_gain_proxy_s_per_lap` | Ganho histórico aproximado usado no ritmo |
| `degradation` | Referência histórica, tendência recente, tendência prevista, suporte e avisos |
| `strategy` | Estado, aplicabilidade, horizonte, alternativas e ranking de totais estimados |
| `anomaly` | Resíduo da previsão anterior, limiar, direção e indicação de desvio |
| `quality` | Histórico usado, verificação do stint, telemetria disponível e suporte do contexto |
| `warnings` | Avisos de extrapolação, calibração ou contexto insuficiente |
| `training_years`, `model_scope` | Recorte de ajuste e escopo dos atributos do regressor |

Em `strategy.scenarios[]`, procure `id`, `compound`, `pit_after_laps`, `estimated_total_seconds`, `delta_vs_stay_seconds` e `time_components_seconds`. `context_support` resume exemplos de treinamento. `calibration_support` descreve o suporte da banda. `total_time_prediction_interval_seconds` fica `null` sem banda disponível. O JSON usa números finitos e `null` para campos indisponíveis.

## 10. Replay por volta e avaliação por circuito

| Fluxo | Pacote | Granularidade |
|---|---|---|
| **18B · Comparação-base** | `modelo/modelo.joblib` | Uma volta fixa por GP, configurada na seção 02. Origens inelegíveis recebem motivo |
| **19 · Replay** | `modelo/modelo.joblib` | Avanço volta a volta, com o relógio e os eventos de pista |
| **20 · Avaliação consolidada** | `modelo_todos_circuitos.joblib` | Primeira volta com suporte a partir da 10, usando a condição da volta concluída |

O replay ordena as voltas do vencedor e verifica a continuidade da sequência. Cada passagem usa a última mensagem de pista e a última amostra meteorológica conhecidas até o instante da decisão. Quando duas mensagens têm o mesmo instante, prevalece a última na ordem da fonte. A janela de 480 s para o clima também se aplica ao replay.

| Condição no replay | Comportamento |
|---|---|
| Pista verde, volta limpa e contexto válido | Atualiza o histórico e permite as saídas com suporte |
| Amarela, SC, VSC, encerramento de VSC, vermelha ou estado desconhecido | Suspende as projeções da passagem e limpa a janela de ritmo |
| Volta de transição de pit ou volta inelegível | Aguarda uma nova volta limpa em condição válida |
| Chuva registrada | Suspende a comparação de pit. O ritmo em verde é exploratório |
| Chuva desconhecida ou pneu intermediário/de chuva | Pode permitir cálculo exploratório. A resposta traz avisos e o suporte histórico |
| Composto, idade ou stint inválido ou ausente | Preserva a passagem como suspensa e reinicia o histórico quando o contexto volta a ficar válido |

A seção 19.8 abre a inspeção do primeiro caso com um seletor de volta. A seção 19.7 exporta todos os casos processados. `track_events.csv` registra transições observadas, inclusive eventos entre passagens. O replay demonstra a operação cronológica do pacote-base com a corrida registrada.

Na seção 20, `first_supported_decision` exige, na ordem das voltas, origem elegível a partir da 10, três voltas limpas consecutivas do mesmo stint, `TrackStatus="1"`, chuva registrada como ausente e pelo menos dois cenários com total finito. O processo para na primeira origem que satisfaz os critérios e registra as tentativas anteriores. A regra consulta o prefixo de cada candidata. A métrica de ritmo usa todos os pares elegíveis. Um GP pode aparecer com métricas e com estratégia indisponível.

## 11. Execução e reprodução

### 11.1 Rodar no Colab

1. Abra o notebook final em um runtime com **CPU**. O código exige Python **3.11 ou superior**. A seção 01 fixa as versões das bibliotecas da execução de referência. Rode a instalação antes dos imports e, se o Colab pedir reinicialização, retome na seção 02.
2. Na seção **02**, confirme `DATA_ROOT` e `OUTPUT_ROOT` e autorize a montagem do Drive. O padrão da entrada é `/content/drive/MyDrive/raw_detailed`. O padrão da saída é `/content/drive/MyDrive/TCC/modelo_geral_vencedores_final`.
3. Execute **01–18B** para produzir a base de comparação, o pacote e os CSVs. A seção 18 verifica o contrato e escreve `execucao.json` com `completed=true` para o pacote-base. Aguarde a seção 18B para ter o CSV de verificação de paridade.
4. Execute **19.1–19.8** se precisar dos replays. Essa etapa usa os Parquets e herda o caminho da seção 02 em uma execução contínua.
5. Execute **20.1–20.5** para gerar as métricas, comparações e gráficos consolidados. Guarde o valor de `RUN_DIR` e salve o notebook com as saídas.

As versões fixadas incluem NumPy 2.4.6, pandas 2.2.3, PyArrow 23.0.1, scikit-learn 1.6.1, LightGBM 4.6.0, CatBoost 1.2.10, XGBoost CPU 3.4.1, joblib 1.6.0, Matplotlib 3.10.0, SciPy 1.16.3 e threadpoolctl 3.7.0. As versões efetivamente usadas e o Python ficam registrados por execução. O seletor da seção 19 usa `ipywidgets`.

### 11.2 Retomar ou executar seções separadamente

| Situação | Procedimento |
|---|---|
| Primeira execução na saída final | Mantenha `RESUME=True`. A ausência de checkpoints dispara o ajuste |
| Sessão interrompida | Abra novamente o notebook, mantenha dados, parâmetros e ambiente, e execute na ordem. Checkpoints válidos da mesma assinatura podem ser retomados |
| Refazer um ajuste existente | Use `RESUME=False`. Escolha outro `OUTPUT_ROOT` para conservar também os artefatos da execução anterior |
| Apenas seção 19 | Em runtime novo, defina `REPLAY_RUN_PATH` com a pasta de uma execução concluída e confirme `REPLAY_DATA_ROOT` |
| Apenas seção 20 | Em runtime novo, defina `ALL_RUN_PATH` com a pasta da execução-base que contém `execucao.json`, `modelo/` e `checkpoints/`. Preserve o CSV da seção 18B para verificar a paridade |

`RUN_CONFIG` registra hash dos dados inventariados, hash do motor, período, bibliotecas, Python, semente, parâmetros e CPU. O código deriva `RUN_ID` dessa configuração. Como o inventário abrange a coorte avaliada, uma alteração nos Parquets de 2025 pode mudar a assinatura e o diretório de checkpoints. O pacote registra suas dependências em `modelo/requirements.txt`.

A seção 20 verifica a assinatura do motor antes de importar o módulo salvo. O avaliador também verifica a assinatura do joblib antes de carregá-lo. Para verificar paridade, junta as previsões do pacote-base ao CSV da seção 18B pelas chaves de origem e horizonte. Exige o mesmo conjunto de pares e diferença máxima de até `1e-6` s. Se o CSV estiver ausente, `reproduction.checked` fica falso. Essa verificação diz respeito ao pacote-base, antes do roteamento por horizonte da seção 20.

### 11.3 Inferência com um pacote exportado

Exemplo para o pacote-base, em um processo Python iniciado na pasta `RUN_DIR`, com as dependências instaladas.

```python
import json
import sys
from pathlib import Path

import joblib

run_dir = Path.cwd()
package_dir = run_dir / "modelo"
sys.path.insert(0, str(package_dir))

import f1_strategy

bundle = joblib.load(package_dir / "modelo.joblib")
request = json.loads((run_dir / "exemplos/requisicao.json").read_text(encoding="utf-8"))
response = f1_strategy.predict_live(request, bundle)
print(json.dumps(response, ensure_ascii=False, allow_nan=False, indent=2))
```

Para o pacote consolidado, use a pasta `melhorias_todos_circuitos/` no caminho de importação, carregue `modelo_todos_circuitos.joblib` e chame `f1_all_circuits.predict_live`. O módulo `f1_replay` carrega o pacote-base por meio de `load_frozen(run_dir)` e confere as assinaturas antes da inferência.

## 12. Arquivos produzidos e mapa das células

### 12.1 Onde procurar

| Caminho dentro de `RUN_DIR` | Uso |
|---|---|
| `execucao.json` | Identificador, conclusão do pacote-base, configuração, versões e SHA-256 dos pesos |
| `relatorios/inventario.csv` e `relatorios/auditoria_ingestao.csv` | Arquivos lidos, quantidades e cobertura de entrada |
| `relatorios/auditoria_identidade_pilotos.csv` e `relatorios/historico_equipes_por_gp.csv` | Rastreabilidade de identidades e mudanças de equipe |
| `relatorios/vencedores_2025.csv` | Manifesto do recorte retrospectivo |
| `relatorios/comparacao_algoritmos_2024.csv` e `relatorios/gating_horizontes_2024.csv` | Seleção dos candidatos e decisões por horizonte do pacote-base |
| `relatorios/ablacao_features_2024.csv` | Diagnóstico de remoção de grupos de atributos, quando habilitado |
| `relatorios/comparacao_2025.json` | Resumo da avaliação-base de ritmo, tendência e pit |
| `relatorios/comparacao_degradacao_historica_2025.json` e `relatorios/bootstrap_tendencia_2025.csv` | Avaliação da evolução do ritmo e das referências |
| `relatorios/predicoes_acumuladas_2025.csv` e `relatorios/validacao_acumulada_2025.csv` | Previsões por parada e horizonte e métricas da política de pit |
| `relatorios/validacao_pit_contextos_2025.csv` e `relatorios/cobertura_politica_publicada_2025.csv` | Suporte, indisponibilidade e cobertura de bandas de pit |
| `modelo/` | Pesos, código do motor e dependências do pacote-base |
| `exemplos/` | Requisição, resposta e observação de demonstração da API |
| `vencedores_2025/` | Previsões, JSON de cada caso, gráficos e estratégias da volta fixa |
| `replays/<caso>/` | `replay.json`, `replay_summary.csv`, `track_events.csv` e `execucao_replay.json` |
| `melhorias_todos_circuitos/` | Pacote consolidado, política congelada, resumo, gráficos e previsões por GP |
| `checkpoints/` | Estado intermediário para retomar a execução ou reproduzir a seção 20 |
| `resultados_vencedores_2025.zip` e `resultados_todos_circuitos.zip` | Compactações das exportações das seções 18B e 20 |

Dentro de `melhorias_todos_circuitos/`, os arquivos centrais são:

| Arquivo | Conteúdo |
|---|---|
| `resultado_todos_circuitos.json` | Métricas, bootstrap, casos, comparações, verificação de paridade e referência à avaliação de pit |
| `previsoes_todos_circuitos.csv` | Linha por par com `y_true`, `predicted`, `persist`, `flat`, `original_predicted`, método e indicação de cobertura |
| `resumo_todos_circuitos.csv` | Linha por GP com vencedor, suporte, métricas, volta de decisão e menor total estimado |
| `politica_congelada_2024.json` e `selecao_politica_2024.csv` | Método por horizonte e dados usados para escolhê-lo |
| `reproducao_execucao_anterior.json` | Verificação da previsão-base contra o CSV da seção 18B |
| `metricas_Circuit.csv`, `metricas_Horizon.csv`, `metricas_Compound.csv` e `metricas_idade.csv` | Recortes descritivos com quantidades de pares e GPs |
| `gp_NN_resultado.json` | Contexto observado, comparação na volta fixa, primeira decisão com suporte e auditoria |
| `graficos/` | Contexto dos vencedores e gráficos de estratégia onde houver comparação |

Alguns relatórios derivados de objetos aninhados usam as colunas `path` e `value`. Nesse formato, o caminho indica a posição do valor no relatório lógico. Os CSVs por par, parada e GP são tabulares.

### 12.2 Mapa das células

Os números são as posições no arquivo, contando Markdown e código. As seções são os títulos exibidos no Colab.

| Seção | Células de código | Dependência e função |
|---|---|---|
| 01–02 | 3, 5 | Instalar dependências e configurar Drive, caminhos e parâmetros |
| 03 | 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31, 33 | Registrar os blocos do motor |
| 04–06 | 35, 37, 39 | Montar o motor, inventariar, filtrar a coorte e construir pares |
| 07–09 | 41, 43, 45 | Selecionar ritmo, tendências e setores, executar ablação e calibrar |
| 10–11 | 47, 49 | Selecionar componentes de pit e calibrar suas bandas |
| 12–14 | 51, 53, 54, 56 | Reajustar até 2024 e avaliar ritmo, evolução do stint e alertas em 2025 |
| 15–16 | 58, 60 | Avaliar paradas observadas e setores |
| 17–18B | 62, 64, 66 | Exportar pacote, verificar o contrato e gerar a comparação-base |
| 19.1–19.8 | 69, 71, 73, 75, 77, 79, 81, 83 | Carregar, verificar ordem temporal, reproduzir, exportar e inspecionar voltas |
| 20.1–20.5 | 86, 88, 90, 92, 94 | Carregar o pacote-base, aplicar a política por horizonte e exportar o consolidado |

### 12.3 Objetos que conectam as etapas

| Objeto | Origem e uso |
|---|---|
| `RAW_TRAIN`, `RAW_COMPARISON` | Seção 05. Base de ajuste e coorte de vencedores |
| `TRAIN_SELECT`, `VALID_SELECT`, `CALIBRATION_24` | Seção 06. Pares de ritmo para ajuste inicial, seleção e calibração |
| `WINNERS`, `GATES`, `REFIT_ITERATIONS` | Seção 07. Algoritmo por ramo, regras por horizonte e limites de árvores |
| `PIT_CHOICE`, `JOINT_CHOICE`, `DIRECT_CHOICES` | Seção 10. Políticas de pós-pit, penalidade conjunta e acumulado |
| `PRED_25`, `BLEND_PRED_25` | Seções 12 e 15. Previsões retrospectivas de ritmo e acumulado |
| `BUNDLE`, `WINNER_COMPARISON` | Seções 17 e 18B. Pacote-base e comparação dos vencedores |
| `REPLAY_RESULTS`, `REPLAY_EXPORTS` | Seções 19.6 e 19.7. Frames e diretórios de replay por GP |
| `ALL_REPORT` | Seção 20.3. Resumo consolidado, decisões, cobertura e paridade |

## 13. Diagnóstico e limitações

### 13.1 Diagnóstico operacional

| Sintoma | Verificação |
|---|---|
| Pasta ou calendário inválido | Confira `DATA_ROOT`, a montagem do Drive e a estrutura `AAAA/<local>/roundNN`. Verifique as rodadas apontadas na mensagem |
| Erro ao selecionar o vencedor | Confira a unicidade e a concordância dos campos de posição final em `results.parquet` |
| Colunas ausentes ou voltas duplicadas | Corrija a extração ou o esquema do Parquet do GP indicado |
| Erro de importação após instalar bibliotecas | Reinicie a sessão e confira as versões registradas. Para retomar, use um ambiente compatível com o pacote |
| Pacote incompleto ou assinatura divergente | Use os arquivos da mesma execução-base e confira `execucao.json`, `modelo/` e `checkpoints/` |
| `reproduction.checked=false` | Confira se o CSV da seção 18B está presente na pasta indicada |
| Ritmo indisponível | Verifique se há uma volta elegível no fim do histórico e se o contexto respeita stint, idade e circuito |
| Comparação de pit suspensa | Consulte `strategy.applicability`, o estado da pista, a chuva, o histórico e as opções de composto |
| Total disponível com banda nula | Consulte `calibration_support` e a família de transição. Estimativa pontual e banda têm critérios distintos |
| Só o primeiro caso aparece no painel | O seletor inspeciona o GP ativo. As pastas da seção 19.7 separam os demais casos |

### 13.2 Limites da avaliação

- **Representatividade.** A coorte de 2025 privilegia o ritmo e as condições dos vencedores. Medir desempenho no restante do grid exige uma avaliação própria.
- **Tempo e contexto.** As bandas transferidas da calibração exigem leitura da cobertura efetiva em 2025. Contextos com pouco suporte podem ter erros maiores ou banda ausente.
- **Pneus.** O indicador de degradação aproxima a evolução do ritmo. A trajetória observada inclui efeitos de combustível, tráfego, pista, clima e condução.
- **Paradas.** O recorte factual depende dos filtros da transição e das voltas limpas seguintes. Medir o benefício de alternativas dependeria de um desenho específico de avaliação causal.
- **Horizonte.** O ranking ordena o tempo previsto na janela configurada. Assume disponibilidade hipotética dos compostos e contexto futuro simplificado. A corrida completa envolve adversários, neutralizações, clima, inventário e regras operacionais.
- **Operação.** O replay usa passagens históricas e eventos observados. Uma aplicação ao vivo exigiria um feed e atualizações operacionais entre passagens.

## 14. Evidências para o relatório de resultados

Depois de executar, reúna os itens abaixo para documentar os números da rodada.

| Evidência | O que permite registrar |
|---|---|
| Notebook executado e `execucao.json` | Identificador, configuração, avisos e etapas executadas |
| `relatorios/auditoria_ingestao.csv` e `relatorios/vencedores_2025.csv` | Cobertura de entrada e recorte de 2025 |
| `relatorios/comparacao_algoritmos_2024.csv` e `melhorias_todos_circuitos/politica_congelada_2024.json` | Candidatos, métodos e critérios de escolha |
| `melhorias_todos_circuitos/resultado_todos_circuitos.json` e `melhorias_todos_circuitos/previsoes_todos_circuitos.csv` | MAE, RMSE, diferenças frente às referências, intervalos, cobertura e suporte |
| `melhorias_todos_circuitos/metricas_Horizon.csv` e `melhorias_todos_circuitos/resumo_todos_circuitos.csv` | Variação de erro por horizonte e GP e disponibilidade das comparações |
| `relatorios/bootstrap_tendencia_2025.csv` e `relatorios/comparacao_degradacao_historica_2025.json` | Erro de tendência, referências e calibração da proxy de desempenho |
| `relatorios/predicoes_acumuladas_2025.csv`, `relatorios/validacao_acumulada_2025.csv` e `relatorios/validacao_componentes_pit_2025.csv` | Paradas observadas, erros por horizonte e componentes de entrada e saída |
| `replays/<caso>/replay_summary.csv` e `replays/<caso>/execucao_replay.json`, se executados | Evidência funcional do replay e rastreabilidade do contexto |
| Gráficos da seção 20 | Exemplos de previsão de ritmo e interpretação dos cenários por GP |

Para cada métrica, registre método, horizonte, unidade, quantidade de pares e número de GPs ou paradas. Separe os resultados da política-base, da política consolidada e do replay para atribuir cada número à etapa que o produziu.
