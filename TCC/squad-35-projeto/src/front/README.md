# Pit Wall

O [README principal](../../README.md#instalação-e-execução) reúne os comandos para instalar e iniciar a API e o frontend. A interface usa React, TanStack Start e Query, Tailwind e Recharts.

## Prévia local

Mantenha a API rodando e execute os comandos abaixo na pasta `src/front`.

```sh
bun run build:preview
bun run preview --host 127.0.0.1 --port 4173 --strictPort
```

Abra a [prévia do Pit Wall](http://127.0.0.1:4173/). O Vite encaminha `/api` para a API na porta `8000` tanto no desenvolvimento quanto na prévia.

Para usar outro endereço, defina `VITE_PITWALL_API_URL` com a URL base, incluindo `/api`. Se o navegador acessar a API diretamente de outra origem, defina `PITWALL_CORS_ORIGINS` no backend com a lista de origens permitidas, separadas por vírgulas. As portas locais `5173` e `4173` já estão configuradas.

## Como os cenários são calculados

A API carrega `modelo.joblib` e `f1_strategy.py` de [src/notebook/modelo](../notebook/modelo). Uma simulação usa composto, idade do pneu, stint, posição, clima, voltas recentes e setores disponíveis na decisão. O motor encadeia as previsões e estima o tempo de entrada e saída dos boxes, além do ritmo após a parada.

O link **Abrir replay pré-calculado** usa os arquivos em `src/data/gp/`, gerados por uma execução auxiliar do notebook. O modo padrão calcula os cenários com o modelo carregado pela API. O painel diferencia o histórico observado, a previsão de ritmo no stint atual e os cenários hipotéticos.

O catálogo, as operações de simulação e previsão e o estado do modelo estão descritos no [Swagger da API](http://127.0.0.1:8000/docs). Em uma simulação, informe as voltas de **entrada** nos boxes em ordem crescente e com pelo menos seis voltas entre elas. A saída ocorre na volta seguinte. A previsão do stint atual aceita até 20 voltas, conforme a distância restante no GP.

### Limitações do modelo

- Cada cenário usa a distância, o piloto vencedor e a posição e o clima observados na volta de decisão. A projeção mantém posição e clima fixos e não modela tráfego, Safety Car ou VSC.
- Cada parada monta um jogo novo. A validação cobre a regra simplificada de compostos secos do projeto. Pneus de chuva estão disponíveis no editor para exploração.
- O histórico local não inclui telemetria agregada. Quando faltam voltas no começo do histórico, a comparação parte da decisão e o tempo desde a largada fica indisponível.
- O painel compara os tempos previstos após a decisão. As bandas diagnósticas são por horizonte e os erros podem se acumular até a chegada.
- Na execução local, o pneu de chuva forte aparece com um **W** azul. No Lovable, `VITE_LOVABLE_TYRE_ASSETS=true` habilita a imagem hospedada.

## Roteiro de demonstração

1. Abra o **GP de São Paulo** para ver a decisão na volta 11, o contexto do vencedor e a identificação do artefato treinado.
2. Expanda **Ver detalhes, justificativa e alternativas**. Compare os planos pela soma das voltas previstas após a decisão.
3. Em **Testar decisões**, escolha duas paradas, altere uma volta ou um composto e clique em **Executar simulação**.
4. Em **Assistir à corrida**, abra a volta de entrada nos boxes e a de saída na linha do tempo. A idade do novo pneu começa em uma volta.
5. Em **Gráficos**, compare o cenário com as voltas reais. Em **Previsão de ritmo no stint atual**, execute um horizonte de dez voltas.
6. No **Relatório final**, clique em **Ir para a bandeirada** para ver os tempos, diferenças e aspectos favoráveis e desfavoráveis da estratégia.
