# Relatório técnico de resultados — TCC de Fórmula 1

**Projeto** Squad 35  
**Execução** `59c4f467c3fa62c3160b`, 6 de novembro de 2026  
**Escopo** avaliação retrospectiva nos vencedores dos GPs de 2025  
**Unidades** segundos para tempos e erros de tempo. Segundos por volta para inclinações de ritmo

## Resumo executivo

| Componente | Resultado da execução | Interpretação |
|---|---|---|
| Ritmo das próximas voltas | **MAE de 0,423 s** e **RMSE de 0,639 s** em **9.030 previsões** | O MAE caiu **19,0%** frente à persistência ajustada pela proxy de combustível. Frente ao ritmo recente constante, a diferença de MAE foi inconclusiva |
| Próxima volta | **MAE de 0,251 s** em **1.115 previsões** | É o horizonte com menor erro observado nesta execução |
| Tendência do ritmo no stint | **MAE de 0,079 s/volta** em **2.352 comparações** | A tendência derivada das previsões superou a trajetória plana. Uma inclinação histórica constante teve desempenho semelhante |
| Tempo acumulado com pit | **MAE de 4,448 s** em **45 janelas de 16 paradas reais** | A referência estatística teve **4,170 s**. O intervalo de confiança da diferença inclui zero |
| Cenários e replay | **24 de 24 GPs** com comparação na etapa 20. **1.191 de 1.444 voltas** com ao menos um cenário de pit calculável no replay | Cobertura funcional do protótipo. A avaliação de ganho das estratégias alternativas depende de um desenho experimental próprio |

## 1. Execução, dados e recorte

O notebook registrou a execução das **46 células de código**, incluindo o replay da etapa 19 e a exportação consolidada da etapa 20. As saídas registram a retomada dos **34 checkpoints**. A verificação deste relatório partiu das previsões exportadas, do manifesto e das saídas do notebook. A execução documentada é uma retomada da configuração de referência.

| Ano | GPs | Voltas na ingestão | Voltas elegíveis na ingestão |
| --- | ---: | ---: | ---: |
| 2022 | 22 | 23.577 | 18.152 |
| 2023 | 22 | 24.420 | 20.146 |
| 2024 | 24 | 26.604 | 22.719 |
| 2025 | 24 | 26.689 | 21.864 |
| **Total** | 92 | 101.290 | 82.881 |

A auditoria de ingestão descreve todos os participantes em **92 GPs** e **2.102 arquivos de entrada**. O treino reúne as **61.017 voltas elegíveis** de 2022 a 2024. Em 2025, a avaliação usa **um vencedor por GP**, com **1.444 voltas observadas**, das quais **1.202 elegíveis**. Essas 1.202 voltas, somadas às de treino, explicam as **62.219 voltas elegíveis** do manifesto após o recorte. Os **9.030 pares** de ritmo vêm de origens e horizontes sobrepostos. Uma origem pode gerar várias previsões.

| Período | Papel | Pares de ritmo |
|---|---|---:|
| 2022–2023 | Ajuste dos candidatos | 241.192 |
| 2024, rodadas 1–12 | Seleção de modelos e políticas | 81.402 |
| 2024, rodadas 13–24 | Calibração de bandas e limiares | 81.509 |
| 2022–2024 | Reajuste com a configuração selecionada | 404.103, soma dos três blocos |
| 2025 | Avaliação retrospectiva dos vencedores | 9.030 |

A classificação final seleciona o piloto de cada caso. O regressor usa atributos disponíveis na volta de origem, como ritmo recente, pneus, pista, clima e telemetria. Identidade e classificação final ficam fora das entradas do regressor. Como a temporada de 2025 já havia sido consultada no desenvolvimento, ela serve à avaliação retrospectiva. Os resultados descrevem o recorte dos vencedores.

## 2. Seleção dos modelos e da política

O modelo-base selecionado em 2024 foi o **LightGBM com perda L1** nos dois ramos. L1 usa o erro absoluto no ajuste. A tabela mostra o resultado da seleção nas rodadas 1–12 de 2024.

| Ramo | Horizontes avaliados | Pares | Árvores no reajuste | MAE do selecionado (s) | MAE da persistência (s) |
|---|---|---:|---:|---:|---:|
| Curto | 1 a 5 voltas | 44.818 | 70 | 0,598 | 0,703 |
| Longo | 6 a 10, 12, 15 e 20 voltas | 36.584 | 54 | 0,834 | 1,079 |

A seleção também comparou LightGBM padrão, XGBoost, CatBoost e HistGradientBoosting. No ramo curto, o LightGBM padrão teve RMSE de **1,173 s**, abaixo dos **1,373 s** do L1. O L1 teve o menor MAE por GP entre os candidatos que passaram os critérios da seleção. As misturas com o especialista de stint e a trajetória histórica receberam peso **zero** em ambos os ramos.

A política consolidada adotou o modelo geral em **12 horizontes** e o ritmo recente constante no horizonte de **20 voltas**. Nesse horizonte, a seleção de 2024 mostrou MAE com peso igual por GP de **1,160 s** para o ritmo constante e **1,238 s** para o modelo geral. A escolha foi aplicada à avaliação de 2025. Os **167 pares** de horizonte 20 são os únicos em que a política consolidada alterou as previsões de ritmo frente ao pacote-base.

| Grupo retirado na ablação de 2024 | Variação de MAE no ramo curto (s) | Variação de MAE no ramo longo (s) |
|---|---:|---:|
| Tendências de ritmo recente | +0,0374 | +0,0527 |
| Telemetria | +0,0047 | +0,0102 |
| Clima | −0,0006 | +0,0171 |
| Contexto dos pneus | −0,0002 | −0,0022 |

Variação positiva indica aumento do erro após a remoção. As tendências de ritmo tiveram a maior contribuição preditiva entre os grupos acima. O contexto dos pneus teve efeito marginal no MAE de continuidade nesse teste, condicionado aos demais atributos. O módulo de pós-pit e o diagnóstico histórico de desempenho dos pneus têm tarefas distintas.

## 3. Precisão das previsões de ritmo em 2025

### 3.1 Erro global e comparação pareada

| Método | Pares | MAE (s) | RMSE (s) | Viés (s) |
| --- | ---: | ---: | ---: | ---: |
| **Política consolidada (etapa 20)** | 9.030 | 0,423 | 0,639 | +0,107 |
| Modelo-base (etapa 18B) | 9.030 | 0,422 | 0,630 | +0,101 |
| Persistência ajustada por combustível | 9.030 | 0,522 | 0,751 | −0,270 |
| Ritmo recente constante | 9.030 | 0,430 | 0,691 | +0,072 |

O MAE é a média dos erros absolutos. O RMSE dá mais peso aos erros grandes. O viés é a média de `previsto − observado`. Na política consolidada, o percentil 90 do erro absoluto foi de **0,893 s** e o percentil 95 de **1,182 s**.

| Referência | Δ MAE (s) | IC 95% do Δ MAE (s) | Δ RMSE (s) | IC 95% do Δ RMSE (s) |
| --- | ---: | --- | ---: | --- |
| Persistência ajustada por combustível | −0,099 | [−0,166, −0,028] | −0,113 | [−0,180, −0,037] |
| Ritmo recente constante | −0,007 | [−0,060, +0,039] | −0,053 | [−0,155, +0,030] |

As diferenças são `política consolidada − referência`. Os ICs de 95% usam **5.000 reamostragens pareadas de GPs inteiros**. A política teve MAE menor em **18 de 24 GPs** frente à persistência ajustada e em **12 de 24** frente ao ritmo recente constante. O ganho contra a persistência ajustada aparece tanto no MAE quanto no RMSE. Frente ao ritmo constante, a diferença pontual foi de **0,007 s no MAE**, e os ICs de MAE e RMSE incluem zero.

O pacote-base teve MAE de **0,422 s**. O consolidado teve **0,423 s** porque o roteamento em 20 voltas mudou para ritmo constante, que em 2025 marcou MAE de **0,824 s** ante **0,778 s** do modelo-base nesse horizonte. A consolidação ampliou a disponibilidade dos cenários nos GPs por meio da regra de decisão descrita na seção 7.

### 3.2 Erro e cobertura por horizonte

Cada linha mede a previsão do **tempo da volta-alvo**. Por exemplo, horizonte 10 é o tempo da décima volta à frente. A soma das dez voltas tem avaliação própria. A banda de ritmo é diagnóstica, com margem em torno da previsão.

| Horizonte | Pares | GPs | MAE política (s) | RMSE política (s) | MAE persistência (s) | MAE constante (s) | Margem (s) | Cobertura |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.115 | 24 | 0,251 | 0,381 | 0,291 | 0,281 | ±0,839 | 95,61% |
| 2 | 1.034 | 24 | 0,311 | 0,479 | 0,364 | 0,340 | ±1,007 | 95,55% |
| 3 | 960 | 24 | 0,359 | 0,537 | 0,420 | 0,379 | ±1,089 | 95,42% |
| 4 | 888 | 24 | 0,395 | 0,595 | 0,467 | 0,410 | ±1,178 | 95,72% |
| 5 | 822 | 24 | 0,412 | 0,625 | 0,507 | 0,427 | ±1,228 | 95,62% |
| 6 | 760 | 24 | 0,468 | 0,662 | 0,535 | 0,435 | ±1,375 | 96,05% |
| 7 | 700 | 24 | 0,466 | 0,671 | 0,570 | 0,453 | ±1,326 | 96,29% |
| 8 | 647 | 24 | 0,489 | 0,693 | 0,608 | 0,476 | ±1,399 | 96,45% |
| 9 | 596 | 24 | 0,505 | 0,709 | 0,644 | 0,500 | ±1,437 | 95,81% |
| 10 | 547 | 24 | 0,520 | 0,723 | 0,678 | 0,511 | ±1,470 | 95,98% |
| 12 | 458 | 24 | 0,549 | 0,756 | 0,752 | 0,546 | ±1,580 | 96,29% |
| 15 | 336 | 24 | 0,627 | 0,870 | 0,901 | 0,639 | ±1,507 | 93,15% |
| 20 | 167 | 20 | 0,824 | 1,361 | 1,083 | 0,824 | ±1,909 | 94,01% |

Em **8.641 de 9.030 previsões**, o tempo observado ficou dentro da banda, com cobertura global de **95,69%**. Na próxima volta, a margem foi de **±0,839 s** e a cobertura de **95,61%**. As margens foram calculadas com resíduos da segunda metade de 2024. A cobertura observada varia com o circuito e a composição da amostra.

### 3.3 Recortes por GP e composto

| GP | Circuito | Vencedor | Pares | MAE política (s) | MAE persistência (s) | MAE constante (s) | Cobertura | Volta da decisão | Menor total estimado |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 01 | Melbourne | NOR | 252 | 1,237 | 1,569 | 1,853 | 65,48% | 10 | Pit imediato, duro |
| 02 | Shanghai | PIA | 453 | 0,600 | 0,333 | 0,413 | 98,45% | 10 | Continuar |
| 03 | Suzuka | VER | 447 | 0,514 | 0,249 | 0,266 | 99,78% | 10 | Continuar |
| 04 | Sakhir | PIA | 298 | 0,315 | 0,658 | 0,387 | 99,66% | 10 | Continuar |
| 05 | Jeddah | PIA | 386 | 0,349 | 0,468 | 0,322 | 99,74% | 10 | Continuar |
| 06 | Miami | PIA | 204 | 0,349 | 0,551 | 0,268 | 100,00% | 27 | Continuar |
| 07 | Imola | VER | 381 | 0,267 | 0,421 | 0,243 | 100,00% | 10 | Continuar |
| 08 | Monaco | NOR | 450 | 0,739 | 0,908 | 0,779 | 80,44% | 14 | Continuar |
| 09 | Barcelona | PIA | 402 | 0,385 | 0,584 | 0,416 | 98,26% | 10 | Continuar |
| 10 | Montréal | RUS | 432 | 0,321 | 0,331 | 0,309 | 99,77% | 10 | Continuar |
| 11 | Spielberg | NOR | 371 | 0,334 | 0,566 | 0,426 | 97,84% | 10 | Continuar |
| 12 | Silverstone | NOR | 147 | 0,852 | 0,759 | 0,912 | 75,51% | 10 | Pit imediato, macio |
| 13 | Spa-Francorchamps | PIA | 322 | 0,799 | 0,836 | 0,779 | 79,50% | 10 | Pit imediato, duro |
| 14 | Budapest | NOR | 641 | 0,417 | 0,439 | 0,387 | 97,82% | 10 | Continuar |
| 15 | Zandvoort | PIA | 327 | 0,313 | 0,469 | 0,352 | 98,47% | 10 | Continuar |
| 16 | Monza | VER | 418 | 0,289 | 0,318 | 0,234 | 97,61% | 10 | Continuar |
| 17 | Baku | VER | 240 | 0,332 | 0,315 | 0,368 | 94,58% | 10 | Continuar |
| 18 | Marina Bay | RUS | 388 | 0,463 | 0,675 | 0,460 | 92,53% | 10 | Continuar |
| 19 | Austin | VER | 374 | 0,310 | 0,556 | 0,304 | 100,00% | 12 | Continuar |
| 20 | Mexico City | NOR | 590 | 0,301 | 0,574 | 0,332 | 99,49% | 10 | Continuar |
| 21 | São Paulo | NOR | 463 | 0,219 | 0,506 | 0,261 | 99,78% | 11 | Continuar |
| 22 | Las Vegas | VER | 293 | 0,297 | 0,251 | 0,370 | 100,00% | 10 | Continuar |
| 23 | Lusail | VER | 391 | 0,389 | 0,382 | 0,468 | 97,19% | 13 | Continuar |
| 24 | Yas Island | VER | 360 | 0,242 | 0,341 | 0,210 | 100,00% | 10 | Continuar |

A menor média de erro foi em **São Paulo (0,219 s)**, e a maior em **Melbourne (1,237 s)**. Em **Suzuka** e **Shanghai**, as duas referências tiveram MAE menor que a política. Em Melbourne, a política superou as duas referências, mas teve a menor cobertura das bandas (**65,48%**). **Silverstone (75,51%)**, **Spa-Francorchamps (79,50%)** e **Monaco (80,44%)** também ficaram abaixo de 90%. Cada linha de circuito representa um único GP de 2025.

| Composto na origem | Pares | GPs | MAE política (s) | RMSE política (s) | Cobertura |
| --- | ---: | ---: | ---: | ---: | ---: |
| Duro | 4.020 | 17 | 0,430 | 0,585 | 96,62% |
| Intermediário | 398 | 3 | 1,134 | 1,576 | 66,33% |
| Médio | 3.813 | 23 | 0,370 | 0,563 | 97,06% |
| Macio | 799 | 5 | 0,281 | 0,367 | 99,12% |

O intermediário concentrou erros maiores e menor cobertura, com **398 pares de três GPs**. Composto e regime de pista variam juntos nesse recorte. A comparação descreve o desempenho observado por grupo, e separar os efeitos exigiria um desenho próprio.

## 4. Evolução do ritmo durante o stint

O notebook reporta duas tarefas com alvos distintos. Ambas usam tempos ajustados pela proxy de combustível.

| Tarefa | Amostra | MAE do método (s/volta) | MAE com trajetória plana | MAE com inclinação constante |
|---|---|---:|---:|---:|
| Inclinação obtida das previsões de ritmo do pacote-base | 2.352 comparações em 24 GPs | 0,0786 | 0,0905 | 0,0750 |
| Perfil histórico de desempenho por contexto | 952 janelas com suporte em 24 GPs | 0,1192 | 0,1274 | 0,1194 |

- **Inclinação prevista.** A diferença de MAE frente à trajetória plana foi de **−0,0119 s/volta**, IC 95% **[−0,0193, −0,0039]**. Frente à inclinação constante, foi de **+0,0036 s/volta**, IC **[−0,0019, +0,0086]**. Entre **2.108 casos com direção avaliada**, o sinal da tendência coincidiu em **77,3%**.
- **Perfil histórico.** O ajuste usou **35.897 janelas de 2.734 stints em 56 GPs**. Na avaliação, a diferença média de MAE com peso igual por GP frente à trajetória plana foi **−0,0074 s/volta**, IC **[−0,0128, −0,0022]**. Frente à inclinação constante, foi **−0,0011 s/volta**, IC **[−0,0049, +0,0023]**.
- **Disponibilidade.** O perfil histórico teve estimativa pontual nas **952 janelas elegíveis**. Houve banda em **915 de 952 (96,11%)**, incluindo **887 de 915** resultados dentro da banda. As **36 janelas com intermediário** ficaram sem banda. O erro medido é da evolução do ritmo, que incorpora efeitos de pneus, combustível, condução e condições de pista.
- **Sensibilidade.** A perturbação de **+5 voltas na idade do pneu**, com os demais atributos preservados, teve variação absoluta mediana de **0,000 s** na previsão selecionada. Esse diagnóstico e a ablação mostram que a contribuição isolada da idade do pneu para a continuidade foi limitada na configuração avaliada.

## 5. Paradas observadas e tempo acumulado

### 5.1 Componentes do pit

| Alvo em 2025 | Amostra | MAE (s) | Referência (s) |
|---|---:|---:|---:|
| Volta limpa pós-pit, roteamento por família | 227 pares em 19 GPs | 0,883 | 1,634 no controle agrupado |
| Excesso de tempo da volta de entrada | 17 pares de transição | 0,485 | 1,430 |
| Excesso de tempo da volta de saída | 17 pares de transição | 2,206 | 2,736 |
| Penalidade total, modelo conjunto | 17 pares de transição | 1,966 | 1,775 para a soma das referências de entrada e saída e 1,684 para a referência direta do total |

O roteamento pós-pit usou **referências estatísticas** nas quatro famílias de transição selecionadas em 2024. A maior parte da avaliação de voltas limpas pós-pit corresponde a `slick_to_slick` (**209 de 227 pares**, com MAE de **0,490 s**). As demais famílias aparecem em amostras de um GP por família. Entrada e saída medem excessos em relação a uma volta limpa de referência. A penalidade conjunta tem erro próprio, pois os erros dos componentes podem se compensar ou se acumular.

### 5.2 Acumulado da janela com parada

São **45 previsões acumuladas** de **16 paradas distintas em 14 GPs**. Uma parada pode contribuir com janelas de 5, 8 e 10 voltas. A ação fornecida ao estimador é a observada e o alvo inclui os tempos reais da entrada, da saída e das voltas seguintes na janela.

| Horizonte | Janelas | GPs | MAE política (s) | MAE referência (s) | RMSE política (s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 16 | 14 | 2,391 | 2,210 | 3,167 |
| 8 | 15 | 13 | 4,888 | 4,576 | 7,642 |
| 10 | 14 | 12 | 6,328 | 5,974 | 11,340 |
| **Total** | 45 | 14 | 4,448 | 4,170 | 7,940 |

A política acumulada publicada teve **RMSE de 7,940 s**, ante **7,906 s** da referência. A diferença de MAE foi de **+0,279 s**, IC 95% por GP **[−0,620, +1,119]**. A soma dos componentes teve MAE de **4,221 s** e a regressão direta, **9,255 s**. A política publicada usou mistura em **42 janelas** e referência estatística em **3**.

O grupo **slick para slick** teve MAE de **3,069 s** em 42 janelas, contra **2,771 s** da referência. O grupo **intermediário para seco** teve **23,755 s** em três janelas da mesma parada em Spa-Francorchamps, com o mesmo erro na política e na referência. No horizonte de 10 voltas, o maior erro absoluto foi desse caso. O total observado foi **1.118,331 s** e ambos os métodos estimaram **1.157,398 s**, uma superestimativa de **39,067 s**.

A banda do acumulado estava disponível em **42 de 45 previsões**. Os 42 valores observados ficaram dentro das respectivas bandas. As margens nos contextos calibrados foram **±14,275 s** em cinco voltas, **±13,205 s** em oito e **±16,557 s** em dez. As três janelas da transição úmida para seca ficaram sem banda. Essa cobertura descreve a amostra com calibração disponível.

## 6. Conferência adicional do acumulado ao continuar na pista

Para este relatório, somei os horizontes de 1 a 10 nas origens escolhidas pela etapa 20, mantendo os GPs com os **dez pares elegíveis completos no mesmo stint**. Esse critério produziu **13 janelas em 13 GPs**. As referências e a política foram comparadas nas mesmas janelas. O filtro usa retrospectivamente a continuidade observada do stint, de modo que o resultado descreve essa amostra específica.

| Método | Janelas | MAE do total (s) | RMSE do total (s) |
| --- | ---: | ---: | ---: |
| Política consolidada | 13 | 3,664 | 6,940 |
| Persistência ajustada por combustível | 13 | 7,386 | 11,173 |
| Ritmo recente constante | 13 | 5,287 | 11,121 |

Em **São Paulo**, a origem foi a volta **11**. O cenário de continuar marcou **740,340 s** e o total real das voltas 12 a 21 foi de **747,026 s**. A subestimativa foi de **6,686 s**. A alternativa de parar imediatamente para macios marcou **750,771 s** na simulação. O histórico nesse intervalo registra a ação de continuar, portanto apenas esse cenário tem total real comparável no caso. A conferência é descritiva e complementa a avaliação de paradas observadas da seção 5, que usa outro conjunto de janelas.

## 7. Cenários e replay

### 7.1 Disponibilidade e interpretação dos cenários

A regra da volta fixa da etapa 18B produziu comparações em **21 de 24 GPs**. **Miami, Monaco e Lusail** ficaram sem resultado na volta 10. A etapa 20 usa a primeira origem elegível a partir da volta 10, com três voltas limpas consecutivas, pista verde na volta concluída, chuva registrada como ausente e pelo menos dois cenários calculáveis. A regra produziu **24 de 24 comparações**. Em 19 GPs a origem continuou na volta 10. Nos outros cinco, a origem foi posterior, conforme a tabela por GP.

Cada decisão teve **13 cenários** para as próximas 10 voltas. Foram uma continuidade e 12 combinações de composto e momento de parada. **Continuar** teve o menor total estimado em **21 GPs**. **Parar imediatamente**, com entrada na volta seguinte, teve o menor total em três.

| Circuito | Decisão após a volta | Composto do pit imediato | Total estimado do pit (s) | Total estimado de continuar (s) | Pit menos continuar (s) | Diferença para o segundo cenário (s) |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Melbourne | 10 | Duro | 862,993 | 931,158 | −68,165 | 2,379 |
| Silverstone | 10 | Macio | 961,591 | 1.054,342 | −92,751 | 3,617 |
| Spa-Francorchamps | 10 | Duro | 1.128,391 | 1.216,603 | −88,212 | 13,000 |

Os três menores totais de pit envolvem a família **intermediário para seco**, com apenas **um GP de treino** para cada combinação específica de composto e condição. As três estimativas ficaram sem banda calibrada. O campo `preferred_scenario` permanece vazio. As diferenças da tabela comparam totais sob hipóteses de simulação, incluindo os compostos disponíveis e o contexto futuro simplificado.

### 7.2 Replay funcional

O replay aplica o **pacote-base** na ordem das observações de cada vencedor. Há **1.444 frames**, dos quais **1.202** com previsão da volta seguinte e **1.191 (82,48%)** com pelo menos um cenário de pit calculável. Os outros **253** registram o motivo da indisponibilidade. O ZIP contém duas exportações por GP. Estas contagens usam os **24 diretórios apontados na saída da etapa 19.7**, evitando duplicação.

| Motivo registrado | Frames |
| --- | ---: |
| Safety Car (SC) | 68 |
| Aguardando volta limpa em verde | 54 |
| Entrada ou saída dos boxes | 49 |
| Contexto de pneu inválido | 24 |
| Volta inelegível | 17 |
| Virtual Safety Car (VSC) | 16 |
| Chuva observada | 13 |
| Bandeira amarela | 11 |
| Encerramento de VSC | 1 |
| **Total sem cenário de pit** | 253 |

Os 24 frames com contexto de pneu inválido estão em Miami. Os bloqueios por pista, chuva ou dados insuficientes demonstram o comportamento de abstinência no replay. Para medir precisão durante uma neutralização ou chuva, seria necessária uma avaliação com alvos e amostras específicos desses regimes.

## 8. Diagnósticos complementares

- **Setores.** A política do pacote-base selecionou persistência reconciliada nos horizontes 1 a 10 e 12, e persistência em 15 e 20. Em 9.030 previsões por setor, os MAEs selecionados foram **0,169 s no S1**, **0,196 s no S2** e **0,156 s no S3**. Os MAEs da persistência simples foram **0,168 s**, **0,195 s** e **0,163 s**, respectivamente.
- **Alertas de desvio.** A avaliação do pacote-base usou um limiar de **2,300 s** para a previsão da próxima volta. Houve **dois alertas em 1.115 previsões (0,18%)**, ambos em Monaco. O rótulo indica magnitude do resíduo de tempo, com um caso acima e outro abaixo da previsão.

## 9. Conclusão para o TCC

A avaliação sustenta o uso do protótipo para **estimar o ritmo em janelas curtas e comparar cenários no recorte estudado**. O ganho frente à persistência ajustada foi consistente no agregado, enquanto a regra de manter o ritmo recente permaneceu competitiva. Na modelagem de pneus, o experimento quantifica a evolução observada do ritmo. Na modelagem de pit, os componentes individuais mostraram resultados favoráveis, mas o acumulado da parada ficou próximo da referência simples e apresentou um erro alto em uma transição de intermediário para seco. O ranking serve para explorar alternativas de estratégia. A evidência factual está nos tempos observados das voltas e das paradas.

A generalização é limitada por três fatores. O teste usa vencedores de uma única temporada já consultada no desenvolvimento. As janelas elegíveis concentram contextos com suporte e voltas limpas. Por fim, os cenários mantêm hipóteses simplificadas sobre pneus, condições futuras e tráfego. O ganho causal de uma alternativa de pit e o desgaste físico dos pneus exigiriam avaliações específicas.

## 10. Rastreabilidade

Recalculei MAE, RMSE, cobertura e os ICs de ritmo a partir dos CSVs exportados, além do MAE, do RMSE e do IC da política acumulada de pit. Conferi o vencedor em cada chave de previsão, os hashes SHA-256 do motor e do modelo-base, e a correspondência dos 24 replays com o notebook. A etapa 20 registrou paridade das previsões-base em **9.030 de 9.030 pares**, com diferença máxima de **1,42 × 10⁻¹⁴ s**. A inspeção do relatório usou as saídas e os artefatos enviados. Um novo ajuste dos modelos exigiria os Parquets de entrada.

| Evidência no ZIP ou notebook | Leitura correspondente |
|---|---|
| `execucao.json`, `relatorios/auditoria_ingestao.csv`, `relatorios/vencedores_2025.csv` | Configuração, inventário e recorte |
| `relatorios/comparacao_algoritmos_2024.csv`, `relatorios/ablacao_features_2024.csv` | Seleção e diagnóstico de atributos |
| `melhorias_todos_circuitos/resultado_todos_circuitos.json`, `previsoes_todos_circuitos.csv`, `politica_congelada_2024.json` | Métricas consolidadas, ICs, comparações e paridade |
| `relatorios/bootstrap_tendencia_2025.csv`, `comparacao_degradacao_historica_2025.json` | Inclinação do ritmo e avaliação do perfil histórico |
| `relatorios/predicoes_acumuladas_2025.csv`, `predicoes_pit_total_2025.csv`, `cobertura_politica_publicada_2025.csv` | Avaliação das paradas e disponibilidade de bandas |
| `replays/<caso>/replay_summary.csv`, `replays/<caso>/replay.json`, etapa 19.7 do notebook | Cobertura funcional e motivos dos bloqueios |
| `melhorias_todos_circuitos/graficos/gp_21_cenarios_estrategia.png` | Exemplo de comparação de cenários em São Paulo |
| `vencedores_2025/graficos/gp_13_paradas_observadas.png` | Visualização da parada observada em Spa-Francorchamps |

**Fontes da execução**

- [Notebook executado — TCC_F1_Modelo_Geral_Vencedores_2025_Final.ipynb](https://chatgpt.com/library?file_id=libfile_9911df6116088191b9b77dd99fad61d6&account_id=personal)
- [Arquivos da execução — modelo_geral_vencedores_final-20261106T182315Z-1-001.zip](https://chatgpt.com/library?file_id=libfile_a64aec275878819199296f90a978041b&account_id=personal)
