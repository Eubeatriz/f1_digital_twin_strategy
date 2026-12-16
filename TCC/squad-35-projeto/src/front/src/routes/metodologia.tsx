import { createFileRoute, Link } from "@tanstack/react-router";
import { ArrowLeft } from "lucide-react";
import { gpIndex } from "@/lib/sim/data";
import { Panel, ProvTag } from "@/components/sim/primitives";

export const Route = createFileRoute("/metodologia")({
  head: () => ({
    meta: [
      { title: "Metodologia · Pit Wall" },
      { name: "description", content: "Como o simulador usa o modelo de Machine Learning: dados, encadeamento das previsões, critério de recomendação e limitações." },
      { property: "og:title", content: "Metodologia · Pit Wall" },
      { property: "og:description", content: "Dados, encadeamento das previsões, critério de recomendação e limitações do simulador de estratégia." },
      { property: "og:type", content: "article" },
      { name: "twitter:card", content: "summary" },
    ],
  }),
  component: Metodologia,
});

function Metodologia() {
  const run = gpIndex.run;
  return (
    <div className="mx-auto max-w-4xl space-y-5 px-4 py-8 md:px-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <Link to="/" className="inline-flex items-center gap-1.5 text-sm text-muted-foreground hover:text-foreground">
          <ArrowLeft className="size-4" /> Voltar ao simulador
        </Link>
      </div>
      <h1 className="text-4xl font-bold uppercase tracking-wide">Metodologia</h1>

      <Panel title="De onde vêm os números">
        <div className="space-y-3 text-sm leading-relaxed text-muted-foreground">
          <p>
            <ProvTag kind="observed" />{" "}
            Voltas, compostos, paradas e clima vêm dos Parquets da pasta DadosF1 (2022–2025). Em 2025 aparecem só como prefixo conhecido até a volta de decisão e como referência real para comparação.
          </p>
          <p>
            <ProvTag kind="model" /> {`A API usa o artefato do notebook treinado em ${run.trainingYears.join(", ")}. O replay pré-calculado usa uma execução auxiliar com o mesmo recorte de temporadas. As voltas de 2025 servem para inicializar e comparar os cenários.`}
          </p>
          <p>
            <ProvTag kind="model" />{" "}
            A previsão climática exibida no topo é calculada por circuito usando apenas as corridas de 2022–2024 (sem copiar dados de 2025). Ela é separada do modelo de pneus, que continua usando o clima observado na volta da decisão como entrada fixa.
          </p>
          <p>
            <ProvTag kind="hypothetical" />{" "}
            Toda estratégia com paradas depois da decisão é contrafactual: o modelo estima como a corrida seria, mas não existe volta real para confirmar essa alternativa.
          </p>
        </div>
      </Panel>

      <Panel title="Como a corrida completa é montada">
        <ol className="list-decimal space-y-2 pl-5 text-sm leading-relaxed text-muted-foreground">
          <li>A decisão acontece na primeira volta a partir da 10 com três voltas limpas consecutivas, bandeira verde e ausência de chuva registrada.</li>
          <li>O Digital Twin inicia com o histórico do vencedor. Depois da decisão, encadeia blocos de até dez voltas e usa o clima e a posição da decisão como contexto fixo. As proporções observadas dos setores alimentam a próxima janela de previsão.
          </li>
          <li>Uma parada usa as mesmas funções do cenário <code>pit_after_0</code> do motor: in-lap = ritmo pré-parada + excesso de entrada; out-lap = referência do pneu novo + restante da penalidade conjunta; as cinco voltas seguintes vêm do modelo pós-parada. Depois, o modelo de continuidade retoma o stint.
          </li>
          <li>O editor aceita até três paradas após a decisão. A comparação inicial usa planos com compostos secos e respeita a regra de dois compostos da simulação.</li>
          <li>Em Gráficos, a previsão do stint atual chama o motor do notebook diretamente. Ela permite escolher até 20 voltas e mostra os tempos por setor quando disponíveis.</li>
        </ol>
      </Panel>

      <Panel title="Limitações">
        <ul className="list-disc space-y-2 pl-5 text-sm leading-relaxed text-muted-foreground">
          <li>O encadeamento do Digital Twin pode acumular erros. As bandas diagnósticas do modelo correspondem a horizontes de previsão individuais.</li>
          <li>Sem tráfego, Safety Car, VSC, mudança de clima ou reação dos adversários.</li>
          <li>O menor tempo estimado identifica a melhor opção entre os planos avaliados. A simulação completa não calcula uma margem de confiança para a diferença final.</li>
          <li>“Degradação” é uma perda de desempenho medida em tempo de volta, não desgaste físico do pneu.</li>
          <li>Quando a fonte histórica não registra composto ou stint em algumas voltas do vencedor (por exemplo, Miami), o GP mostra um aviso e essas voltas não entram na referência de degradação.</li>
          <li>Os arquivos históricos locais não incluem telemetria agregada. O motor recebe esses campos como ausentes.</li>
          {run.notes.map((n) => (
            <li key={n}>{n}</li>
          ))}
        </ul>
      </Panel>
    </div>
  );
}
