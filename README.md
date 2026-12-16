# 🏎️ Digital Twin Integrado a um Sistema de Recomendação Inteligente para Estratégias de Corrida na Fórmula 1

> **Trabalho de Conclusão de Curso (TCC) — Squad 35** · *Digital Twin Integrado a um Sistema de Recomendação Inteligente para Estratégias de Corrida na Fórmula 1*
>
> **Objetivo:** prever como o ritmo de volta de um piloto vai mudar nas próximas voltas (de 1 a 20 voltas à frente) usando Machine Learning e utilizar essas previsões para **comparar cenários exploratórios** de estratégia (continuar na pista ou parar nos boxes). Trata-se de um **protótipo de análise**, e não de um sistema que garante a estratégia vencedora.

✅ **Resultado:** projeto aprovado pela banca de TCC em 07/12/2026.

🌐 **Demonstração online (Digital Twin):** [Pit Wall — simulação volta a volta](https://stintwise-race-strategist.lovable.app/)

---

## 🗂️ Estrutura do Projeto

- **📁 Dados** → 92 Grandes Prêmios das temporadas de 2022 a 2025, em arquivos Parquet por corrida (voltas, clima, resultados e telemetria). Fonte: [Clique aqui](https://drive.google.com/drive/folders/1mUOFelMDB9E017GZDheE9j9KAjKr3xMA?usp=drive_link)
- **📓 Notebook** → `TCC_F1_Modelo_Geral_Vencedores_2025_Final.ipynb`: leitura e limpeza dos dados, construção do alvo, treino e comparação de modelos, política por horizonte, avaliação em 2025 e simulação de cenários de pit stop.
- **🌐 Digital Twin / Demonstração web** → [Pit Wall](https://stintwise-race-strategist.lovable.app/): aplicação web que simula a corrida volta a volta com os cenários de estratégia de pneus gerados pelo modelo, mostrando alternativas, degradação e a comparação com a corrida real.
- **📘 Documentação** → [Clique aqui](TCC/squad-35-projeto/docs)
- **🖼️ Imagens** → gráficos gerados pelo notebook, usados na prévia abaixo (`readme_imagens/`).

---

## 🚀 Tecnologias Utilizadas

- **Python 3.x**
  - Pandas / NumPy
  - LightGBM, XGBoost, CatBoost e HistGradientBoosting (scikit-learn)
  - Matplotlib
  - Joblib (exportação do modelo)
- **Google Colab** (execução do notebook, somente CPU)
- **Parquet** (formato dos dados)
- **Lovable** (aplicação web da demonstração)
- **Git & GitHub**

---

## 🔍 Etapas do Projeto

1. **Leitura e validação dos dados**
   - Conferência de 92 corridas (22 em 2022, 22 em 2023, 24 em 2024 e 24 em 2025)
   - Inventário e *hash* (SHA-256) dos arquivos para rastreabilidade
2. **Limpeza e seleção de voltas "limpas"**
   - Somente voltas em bandeira verde, sem passagem pelos boxes e com cronometragem confiável
   - Clima associado apenas com medições anteriores à volta (evita vazamento de dados)
   - Telemetria resumida em indicadores por volta
3. **Construção do alvo**
   - Estimativa de uma *proxy* do ganho de ritmo por redução de combustível
   - O modelo prevê a **mudança do ritmo ajustado** em relação ao ritmo recente, e o tempo em segundos é reconstruído depois
4. **Treino e seleção do modelo**
   - Comparação de 5 algoritmos de Gradient Boosting
   - Divisão temporal: 2022–2023 (treino), 2024 (seleção e calibração) e 2025 (avaliação)
   - Modelo escolhido: **LightGBM com perda L1**
5. **Política por horizonte**
   - O modelo só é usado em distâncias de previsão onde supera referências simples; caso contrário, usa-se um método simples
6. **Avaliação retrospectiva em 2025**
   - Erro médio (MAE), RMSE e intervalos de confiança por sorteio de corridas (*bootstrap*)
7. **Simulação de cenários de pit stop**
   - Comparação de "ficar na pista" com "parar após k voltas" trocando de composto
   - Ranking **exploratório** (não causal)
8. **Pacote e replay**
   - Exportação de um pacote congelado e replay volta a volta dos vencedores

---

## 📈 Principais Resultados

Avaliação retrospectiva em **24 corridas de 2025** (apenas o piloto vencedor de cada GP), com **9.030 previsões**:

| Método | Erro médio (MAE) | RMSE |
|---|---|---|
| **Modelo geral (LightGBM)** | **0,422 s** | 0,630 s |
| Ritmo recente constante | 0,430 s | 0,691 s |
| Persistência ajustada | 0,522 s | 0,751 s |

💡 **Melhor que a persistência ajustada:** redução de cerca de 0,10 s no erro médio, com intervalo de confiança de 95% inteiramente abaixo de zero.  
💡 **Contra o ritmo recente constante:** diferença pequena (0,008 s) e **sem conclusão estatística**; os dois métodos ficam empatados no geral.  
💡 **Onde o modelo mais ajuda:** previsões de curtíssimo prazo (1 a 2 voltas à frente) e pneus macios; com pneus de chuva o erro aumenta bastante.  
💡 **Cenários de pit stop:** em 18 das 21 corridas com resultado, ficar na pista foi o cenário de menor tempo na janela de 10 voltas. O ranking é exploratório.

> ⚠️ **Limitações:** a temporada de 2025 foi consultada durante o desenvolvimento (avaliação retrospectiva, não "às cegas"); só os vencedores entram na avaliação de 2025; os cenários de pit stop não consideram tráfego, Safety Car nem clima futuro e não são causais; os casos com pneu de chuva (Melbourne, Silverstone e Spa) estão fora do escopo do comparador de cenários.

---

## 🌐 Digital Twin — Pit Wall

Para tornar os resultados mais fáceis de explorar, criamos uma aplicação web que apresenta os cenários do modelo como uma **simulação volta a volta**:

👉 **Acesse:** [stintwise-race-strategist.lovable.app](https://stintwise-race-strategist.lovable.app/)

- Mostra a corrida acontecendo com a estratégia de pneus indicada pelo modelo de Machine Learning
- Permite comparar **decisões alternativas** (por exemplo, ficar na pista ou parar em outra volta)
- Exibe a **degradação** e a **comparação com a corrida real**

> ⚠️ **Importante:** os cenários são **exploratórios**. A simulação ajuda a visualizar e comparar hipóteses, mas não comprova que uma estratégia seja a melhor nem considera tráfego, Safety Car ou clima futuro.

---

## 🖼️ Prévia dos Resultados

**Erro por distância de previsão (modelo × referências simples)**

![Erro por horizonte](readme_imagens/metricas_por_horizonte.png)

**Contexto da corrida de um vencedor (Montréal)**

![Contexto da corrida](readme_imagens/gp_10_contexto_vencedor.png)

**Comparação exploratória de cenários de pit stop (Montréal)**

![Cenários de pit stop](readme_imagens/gp_10_cenarios_estrategia.png)

---

## ▶️ Como Executar

1. Abra o notebook no **Google Colab** (runtime CPU).
2. Rode a seção de instalação das bibliotecas (versões fixas no próprio notebook) e reinicie a sessão se solicitado.
3. Coloque os dados na estrutura `DATA_ROOT/AAAA/<local>/roundNN/` e ajuste `DATA_ROOT` e `OUTPUT_ROOT` nos parâmetros.
4. Execute as seções em ordem. Com `RESUME = True` o notebook reaproveita etapas já concluídas.

---

## 🪶 Glossário

- **Horizonte:** quantas voltas à frente se deseja prever.
- **Stint:** trecho da corrida entre duas paradas nos boxes.
- **Pit stop:** parada nos boxes para trocar pneus.
- **Ritmo ajustado:** tempo de volta corrigido pelo efeito da redução de combustível.
- **Persistência ajustada e ritmo constante:** métodos simples, sem aprendizado de máquina, usados como comparação.
- **Gradient Boosting:** técnica de ML que combina muitas árvores pequenas, cada uma corrigindo o erro das anteriores.
- **MAE:** erro absoluto médio, em segundos.
- **RMSE:** medida de erro que dá mais peso a erros grandes.
- **Bootstrap:** repetição da análise sorteando corridas inteiras para medir a incerteza.
- **Vazamento de dados:** uso involuntário de informação do futuro durante o treino ou a avaliação.
- **Digital Twin:** réplica digital de um sistema real, usada para simular cenários. No projeto, é a simulação volta a volta da corrida disponível no site Pit Wall.

---

## 👥 Equipe — Squad 35

| Integrante | GitHub |
|---|---|
| Beatriz de Oliveira Cruz | [@Eubeatriz](https://github.com/Eubeatriz) | 
| Gabriel Lisboa | [@Glisboa-devU](https://github.com/Glisboa-devU) |
| Larissa Santos da Silva | [@larissasantos03](https://github.com/larissasantos03) |
| Leonardo Kenji Wada | [@Wadaleo](https://github.com/Wadaleo) |
| Lucas Henrique Cruz Geremias | [@lucasgere14](https://github.com/lucasgere14) |
| Nicoli Paola dos Santos Rodrigues | [@nicpaola05](https://github.com/nicpaola05) |
| Nicollas Mercês de Moraes | [@nicollasmm](https://github.com/nicollasmm) |
