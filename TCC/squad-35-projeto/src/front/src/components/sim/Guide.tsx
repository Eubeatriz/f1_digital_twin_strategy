import { useEffect, useState } from "react";
import { HelpCircle } from "lucide-react";
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Button } from "@/components/ui/button";

const KEY = "pitwall-guide-seen";

type Step = { t: string; d: string; items?: string[]; tip?: string };
const STEPS: Step[] = [
  { t: "Bem-vinda ao Pit Wall", d: "Esta plataforma mostra qual estratégia de pneus o modelo de Machine Learning prevê como a mais rápida para cada corrida de 2025, e deixa você assistir e testar essa estratégia volta a volta.", items: ["O modelo foi treinado com as corridas de 2022 a 2024.", "Nenhum número é inventado: os tempos vêm das previsões do modelo ou das voltas reais.", "Este tutorial tem 10 passos. Você pode reabri-lo quando quiser no botão “Como usar”."] },
  { t: "1. Escolha a corrida", d: "No topo da página há um seletor com os 24 GPs de 2025, com o nome do vencedor ao lado.", items: ["Ao trocar de corrida, a página inteira é atualizada para aquele GP.", "Logo abaixo aparece uma faixa com informações da prova: número de voltas, clima e temperatura da pista.", "Se houver um quadro amarelo de avisos, leia: ele explica limitações daquela corrida (por exemplo, chuva ou dados faltando)."] },
  { t: "2. A estratégia recomendada", d: "O primeiro grande quadro responde: segundo o modelo, qual a forma mais rápida de fazer esta corrida?", items: ["Número de paradas e a volta prevista de cada uma.", "Pneu de largada e pneus de cada trecho (stint), com quantas voltas cada um dura.", "Ritmo esperado e desgaste estimado em cada trecho.", "Tempo total previsto da corrida e a justificativa da escolha."], tip: "A recomendação é a mais rápida entre as alternativas testadas pelo modelo, não uma garantia absoluta." },
  { t: "3. Comparação com alternativas", d: "Ainda no quadro da recomendação, há uma lista com outras estratégias avaliadas (1, 2 ou 3 paradas, outros pneus).", items: ["Cada linha mostra a diferença de tempo para a estratégia de referência.", "Use o pequeno botão ao lado de uma alternativa para assisti-la no lugar da recomendada."] },
  { t: "4. Assista à corrida", d: "No quadro “Simulação volta a volta” a corrida acontece de verdade na tela.", items: ["▶ inicia, ⏸ pausa e ↺ reinicia do começo.", "As setas avançam ou voltam uma volta por vez.", "O controle de velocidade deixa a animação mais rápida ou mais lenta.", "O painel mostra a volta atual, o pneu, a idade do pneu, o ritmo, o tempo acumulado e quantas voltas faltam no trecho."] },
  { t: "5. Linha do tempo e próxima parada", d: "A faixa horizontal colorida representa a corrida inteira.", items: ["Cada cor é um composto: vermelho = macio, amarelo = médio, branco = duro.", "As divisões entre as cores são os pit stops.", "O indicador de proximidade mostra quantas voltas faltam para a próxima parada.", "Clique em qualquer volta da faixa para abrir os detalhes daquela volta."] },
  { t: "6. Os gráficos", d: "Mostram a mesma corrida em forma de linha e são atualizados a cada volta.", items: ["Ritmo por volta: tempo previsto de cada volta. Os saltos são as paradas.", "Degradação: quanto o pneu vai perdendo de ritmo ao longo do trecho.", "Tempo acumulado: se a estratégia simulada está à frente (abaixo de zero) ou atrás da recomendada.", "Ligue “comparar com o real” para ver as voltas reais do vencedor."] },
  { t: "7. Teste suas próprias decisões", d: "No quadro de decisões alternativas você faz o papel do estrategista.", items: ["Antecipar ou adiar um pit stop.", "Trocar o pneu planejado de um trecho.", "Mudar o número de paradas, por exemplo comparar 1 parada com 2.", "Na simulação pela API, clique em Executar simulação para aplicar o plano aos gráficos e ao relatório."] },
  { t: "8. O relatório final", d: "Quando a simulação chega à última volta (ou ao clicar para ir ao fim), aparece o painel de decisão.", items: ["Estratégia recomendada x estratégia que você simulou.", "Número de paradas, sequência de pneus e tempo total de cada uma.", "Vantagens, desvantagens e a justificativa do modelo."] },
  { t: "9. As etiquetas de origem", d: "Cada número tem uma pequena etiqueta dizendo de onde ele vem:", items: ["Observado: aconteceu de verdade na corrida.", "Previsão do modelo: calculado pelo modelo.", "Hipotético: cenário criado por você no editor de decisões."], tip: "Quer saber como os cálculos são feitos e quais os limites? Abra a página “Metodologia” no topo." },
];

export function Guide() {
  const [open, setOpen] = useState(false);
  const [i, setI] = useState(0);
  useEffect(() => {
    if (!localStorage.getItem(KEY)) setOpen(true);
  }, []);
  const close = () => {
    localStorage.setItem(KEY, "1");
    setOpen(false);
    setI(0);
  };
  const s = STEPS[i] ?? STEPS[0]!;
  return (
    <>
      <button
        onClick={() => setOpen(true)}
        className="inline-flex h-9 items-center gap-1.5 rounded-md border px-3 text-sm hover:bg-accent"
      >
        <HelpCircle className="size-4" /> Como usar
      </button>
      <Dialog open={open} onOpenChange={(o) => (o ? setOpen(true) : close())}>
        <DialogContent>
          <DialogHeader>
            <DialogTitle>{s.t}</DialogTitle>
            <DialogDescription className="text-base leading-relaxed">{s.d}</DialogDescription>
          </DialogHeader>
          {s.items && (
            <ul className="list-disc space-y-1.5 pl-5 text-sm">
              {s.items.map((x) => (
                <li key={x}>{x}</li>
              ))}
            </ul>
          )}
          {s.tip && <p className="rounded-md border-l-4 border-primary bg-muted p-3 text-sm">{s.tip}</p>}
          <p className="text-center text-xs text-muted-foreground">{`Passo ${i + 1} de ${STEPS.length}`}</p>
          <div className="flex justify-center gap-1.5">
            {STEPS.map((_, k) => (
              <span key={k} className={`h-1.5 w-4 rounded-full ${k === i ? "bg-primary" : "bg-muted"}`} />
            ))}
          </div>
          <DialogFooter className="gap-2">
            <Button variant="ghost" onClick={close}>Pular</Button>
            {i > 0 && <Button variant="outline" onClick={() => setI(i - 1)}>Voltar</Button>}
            {i < STEPS.length - 1 ? (
              <Button onClick={() => setI(i + 1)}>Próximo</Button>
            ) : (
              <Button onClick={close}>Começar</Button>
            )}
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </>
  );
}
