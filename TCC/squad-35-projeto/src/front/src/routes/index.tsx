import { createFileRoute, Link, useNavigate, useRouter, type ErrorComponentProps } from "@tanstack/react-router";
import { useMutation, useSuspenseQuery } from "@tanstack/react-query";
import { useEffect, useMemo, useState } from "react";
import { BookOpen, Cpu, Flag, TriangleAlert } from "lucide-react";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Switch } from "@/components/ui/switch";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { gpIndex, gpQuery } from "@/lib/sim/data";
import { calendarQuery, liveRaceQuery, simulateRace } from "@/lib/sim/api";
import { rankResults, rankStrategies, simulate, type Ranking } from "@/lib/sim/compose";
import type { GpIndexEntry, RaceData, Strategy } from "@/lib/sim/types";
import { fmtRace } from "@/lib/sim/format";
import { Panel, ProvTag } from "@/components/sim/primitives";
import { Recommendation } from "@/components/sim/Recommendation";
import { LiveBoard, PitProximity } from "@/components/sim/LiveBoard";
import { Controls } from "@/components/sim/Controls";
import { Timeline } from "@/components/sim/Timeline";
import { DegradationChart, GapChart, PaceChart, useChartRows } from "@/components/sim/Charts";
import { DecisionEditor } from "@/components/sim/DecisionEditor";
import { ForecastPanel } from "@/components/sim/ForecastPanel";
import { Report } from "@/components/sim/Report";
import { LapDetail } from "@/components/sim/LapDetail";
import { Guide } from "@/components/sim/Guide";
import { WeatherForecastChip } from "@/components/sim/WeatherForecastChip";

const DEMO_GP = "gp_21";
const ARCHIVE_GP = gpIndex.gps.find((gp) => gp.available)?.id ?? "gp_01";

type HomeSearch = { gp?: string; mode?: "archive" };

export const Route = createFileRoute("/")({
  validateSearch: (s: Record<string, unknown>): HomeSearch => ({
    ...(typeof s["gp"] === "string" ? { gp: s["gp"] } : {}),
    ...(s["mode"] === "archive" ? { mode: "archive" } : {}),
  }),
  loaderDeps: ({ search }) => ({ gp: search.gp ?? (search.mode ? ARCHIVE_GP : DEMO_GP), archive: search.mode === "archive" }),
  // As projeções e o replay são carregados no navegador, sem serializar o GP no HTML.
  ssr: false,
  loader: async ({ context, deps }) => {
    const client = context.queryClient;
    if (deps.archive) {
      await client.ensureQueryData(gpQuery(deps.gp));
    } else {
      await Promise.all([client.ensureQueryData(calendarQuery()), client.ensureQueryData(liveRaceQuery(deps.gp))]);
    }
  },
  pendingComponent: Loading,
  errorComponent: RaceError,
  head: () => ({
    meta: [
      { title: "Pit Wall · Simulação da estratégia recomendada pelo modelo" },
      {
        name: "description",
        content: "Simulação volta a volta da estratégia de pneus recomendada pelo modelo de Machine Learning, com alternativas, degradação e comparação com a corrida real.",
      },
      { property: "og:title", content: "Pit Wall · Simulação da estratégia recomendada pelo modelo" },
      { property: "og:description", content: "Veja a corrida acontecer com a estratégia de pneus recomendada pelo modelo e compare decisões alternativas." },
      { property: "og:type", content: "website" },
      { name: "twitter:card", content: "summary_large_image" },
    ],
  }),
  component: Index,
});

function Loading() {
  return (
    <div className="flex min-h-screen items-center justify-center">
      <div className="text-center">
        <div className="mx-auto size-10 animate-spin rounded-full border-4 border-surface-raised border-t-primary" />
        <p className="mt-3 font-display text-sm uppercase tracking-widest text-muted-foreground">Carregando cenários do modelo…</p>
      </div>
    </div>
  );
}

function Index() {
  const { gp, mode } = Route.useSearch();
  return mode === "archive" ? <ArchivedRace gp={gp ?? ARCHIVE_GP} /> : <LiveRace gp={gp ?? DEMO_GP} />;
}

function LiveRace({ gp }: { gp: string }) {
  const { data: calendar } = useSuspenseQuery(calendarQuery());
  const { data } = useSuspenseQuery(liveRaceQuery(gp));
  const ranking = useMemo(() => rankResults(data.initialResults), [data.initialResults]);
  return <Dashboard key={gp} data={data.race} gps={calendar.gps} ranking={ranking} />;
}

function ArchivedRace({ gp }: { gp: string }) {
  const { data } = useSuspenseQuery(gpQuery(gp));
  const ranking = useMemo(() => rankStrategies(data), [data]);
  return <Dashboard key={gp} data={data} gps={gpIndex.gps} ranking={ranking} />;
}

function RaceError({ error, reset }: ErrorComponentProps) {
  const router = useRouter();
  const message = error instanceof Error ? error.message : "O servidor não conseguiu calcular o resultado.";
  return (
    <main className="mx-auto max-w-xl px-4 py-10">
      <Panel title="Não foi possível abrir o GP">
        <p role="alert" className="text-sm text-loss">{message}</p>
        <div className="mt-4 flex flex-wrap gap-2">
          <button
            type="button"
            onClick={() => { void router.invalidate(); reset(); }}
            className="rounded-md border px-3 py-1.5 text-sm hover:bg-accent"
          >
            Tentar novamente
          </button>
          <Link to="/" search={{}} className="rounded-md border px-3 py-1.5 text-sm hover:bg-accent">
            Abrir GP de demonstração
          </Link>
          <Link to="/" search={{ mode: "archive" }} className="rounded-md border px-3 py-1.5 text-sm hover:bg-accent">
            Abrir replay pré-calculado
          </Link>
        </div>
      </Panel>
    </main>
  );
}

function Header({ data, gps }: { data: RaceData; gps: GpIndexEntry[] }) {
  const navigate = useNavigate({ from: "/" });
  const m = data.meta;
  const archive = data.schema === "pitwall-sim-1";
  return (
    <header className="border-b bg-surface/80 backdrop-blur">
      <div className="mx-auto flex max-w-[1500px] flex-wrap items-center justify-between gap-3 px-4 py-3 md:px-6">
        <div className="flex items-center gap-3">
          <div className="flex size-9 items-center justify-center rounded-md bg-primary font-display text-lg font-black text-primary-foreground">PW</div>
          <div>
            <h1 className="text-xl font-bold uppercase leading-none tracking-wider">Pit Wall</h1>
            <p className="text-xs text-muted-foreground">Simulação da estratégia recomendada pelo modelo</p>
          </div>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <Select value={m.id} onValueChange={(v) => navigate({ search: { gp: v, ...(archive ? { mode: "archive" } : {}) } })}>
            <SelectTrigger className="w-64 bg-background" aria-label="Grande Prêmio">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {gps.map((g) => (
                <SelectItem key={g.id} value={g.id} disabled={!g.available}>
                  {g.name} · {g.winner}
                  {!g.available ? " (sem decisão suportada)" : ""}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
          <Guide />
          <Link to="/metodologia" className="inline-flex h-9 items-center gap-1.5 rounded-md border px-3 text-sm hover:bg-accent">
            <BookOpen className="size-4" /> Metodologia
          </Link>
        </div>
      </div>
    </header>
  );
}

function ContextStrip({ data }: { data: RaceData }) {
  const m = data.meta;
  return (
    <div className="flex flex-wrap items-center gap-x-6 gap-y-2 text-sm">
      <div>
        <span className="text-muted-foreground">GP </span>
        <span className="font-semibold">{m.name.replace(/^GP \d+ · /, "")} {m.year}</span>
      </div>
      <div className="flex items-center gap-1.5">
        <Flag className="size-4 text-muted-foreground" />
        <span className="font-semibold">{m.winner.code}</span>
        <span className="text-muted-foreground">{m.winner.team}</span>
      </div>
      <div className="num">
        <span className="text-muted-foreground">voltas </span>
        {m.totalLaps}
      </div>
      <div className="num">
        <span className="text-muted-foreground">decisão na volta </span>
        {m.decisionLap}
      </div>
      <WeatherForecastChip data={data} />
      <div className="flex items-center gap-1.5 text-muted-foreground">
        <Cpu className="size-4" /> {(data.schema === "pitwall-live-1" ? `Modelo do notebook · treino ${data.run.trainingYears.join("–")} · ${data.run.runId.slice(0, 8)}` : `Replay pré-calculado · treino ${data.run.trainingYears.join("–")} · ${data.run.runId.slice(0, 8)}`)}
      </div>
      <Link
        to="/"
        search={{ gp: m.id, ...(data.schema === "pitwall-live-1" ? { mode: "archive" } : {}) }}
        className="text-xs text-muted-foreground underline underline-offset-4 hover:text-foreground"
      >
        {data.schema === "pitwall-live-1" ? "Abrir replay pré-calculado" : "Abrir simulação pela API"}
      </Link>
      <div className="ml-auto flex flex-wrap gap-1.5">
        <ProvTag kind="observed" />
        <ProvTag kind="model" />
        <ProvTag kind="hypothetical" />
      </div>
    </div>
  );
}

/** Avisos do próprio motor + limites que afetam a leitura deste GP. */
function ModelWarnings({ data }: { data: RaceData }) {
  const m = data.meta;
  const D = m.decisionLap ?? 0;
  const isWet = (c: string | null) => c === "INTERMEDIATE" || c === "WET";
  const wetLater = isWet(data.start.compound) || data.observed.some((o) => o.lap > D && isWet(o.c));
  const items = [
    ...(wetLater
      ? [
          "Corrida com pneus de chuva no momento da decisão ou depois dela. O modelo projeta a partir das condições da volta da decisão e não prevê mudança de clima — compare com o real com cautela.",
        ]
      : []),
    ...m.warnings.filter((w) => !w.startsWith("Alguns sinais agregados de telemetria")),
  ];
  if (!items.length) return null;
  return (
    <div className="rounded-md border border-warn/40 bg-warn/5 px-4 py-3 text-sm">
      <div className="mb-1 flex items-center gap-2 font-display text-xs uppercase tracking-widest text-warn">
        <TriangleAlert className="size-4" /> Avisos do modelo para este GP
      </div>
      <ul className="list-disc space-y-0.5 pl-5 text-muted-foreground">
        {items.map((w) => (
          <li key={w}>{w}</li>
        ))}
      </ul>
    </div>
  );
}

function Dashboard({ data, gps, ranking }: { data: RaceData; gps: GpIndexEntry[]; ranking: Ranking }) {
  const N = data.meta.totalLaps;
  const recommended = ranking.best;
  const [draft, setDraft] = useState<Strategy>(() => recommended?.strategy ?? { stops: [] });
  const [liveResult, setLiveResult] = useState(recommended);
  const mutation = useMutation({
    mutationFn: (strategy: Strategy) => simulateRace(data.meta.id, strategy),
    onSuccess: setLiveResult,
  });
  const sim = useMemo(() => data.schema === "pitwall-live-1" ? liveResult : simulate(data, draft), [data, draft, liveResult]);
  const [lap, setLap] = useState(1);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(2);
  const [detail, setDetail] = useState<number | null>(null);
  const [showObserved, setShowObserved] = useState(true);
  const rows = useChartRows(data, sim, recommended, lap);

  function applyStrategy(strategy: Strategy) {
    if (mutation.isPending) return;
    setDraft(strategy);
    if (data.schema === "pitwall-live-1") mutation.mutate(strategy);
  }

  useEffect(() => {
    if (!playing) return;
    const id = setInterval(() => {
      setLap((l) => {
        if (l >= N) {
          setPlaying(false);
          return l;
        }
        return l + 1;
      });
    }, 1000 / speed);
    return () => clearInterval(id);
  }, [playing, speed, N]);

  if (!recommended || !sim) {
    return (
      <div className="min-h-screen">
        <Header data={data} gps={gps} />
        <main className="mx-auto max-w-[1500px] p-6">Nenhum cenário válido para este GP.</main>
      </div>
    );
  }
  const pits = sim.strategy.stops.map((s) => s.lap);

  return (
    <div className="min-h-screen pb-16">
      <Header data={data} gps={gps} />
      <main className="mx-auto max-w-[1500px] space-y-5 px-4 py-5 md:px-6">
        <ContextStrip data={data} />
        <ModelWarnings data={data} />
        <Recommendation data={data} ranking={ranking} onSimulate={applyStrategy} pending={mutation.isPending} />
        {mutation.isPending && <p role="status" className="text-sm text-muted-foreground">Calculando simulação…</p>}
        {mutation.error && <p role="alert" className="rounded-md border border-loss/50 bg-loss/10 p-3 text-sm text-loss">{mutation.error.message}</p>}
        {Boolean(sim.agesOutsideSupport) && <p className="text-xs text-warn">{`${sim.agesOutsideSupport ?? 0} voltas do cenário extrapolam a idade dos pneus observada no treino.`}</p>}

        <Tabs defaultValue="race" className="space-y-4">
          <TabsList className="h-auto flex-wrap">
            <TabsTrigger value="race">Assistir à corrida</TabsTrigger>
            <TabsTrigger value="charts">Gráficos</TabsTrigger>
            <TabsTrigger value="decisions">Testar decisões</TabsTrigger>
            <TabsTrigger value="report">Relatório final</TabsTrigger>
          </TabsList>
          <TabsContent value="race" className="space-y-5">
        <Panel
          title="Simulação volta a volta"
          right={
            <Controls
              playing={playing}
              onPlay={() => {
                if (lap >= N) setLap(1);
                setPlaying(true);
              }}
              onPause={() => setPlaying(false)}
              onReset={() => {
                setPlaying(false);
                setLap(1);
              }}
              onBack={() => setLap((l) => Math.max(1, l - 1))}
              onForward={() => setLap((l) => Math.min(N, l + 1))}
              onEnd={() => {
                setPlaying(false);
                setLap(N);
              }}
              canBack={lap > 1}
              canForward={lap < N}
              speed={speed}
              onSpeed={setSpeed}
            />
          }
        >
          <div className="space-y-4">
            <div className="grid gap-3 xl:grid-cols-[1fr_auto]">
              <LiveBoard data={data} sim={sim} currentLap={lap} />
              <PitProximity sim={sim} lap={sim.laps.find((l) => l.lap === lap)} N={N} />
            </div>
            <Timeline data={data} sim={sim} recommended={recommended} currentLap={lap} onSelectLap={setDetail} />
            <p className="text-xs text-muted-foreground">
              {`Clique em qualquer volta da linha do tempo para ver os detalhes. Até a volta ${data.meta.decisionLap ?? "—"} os tempos são observados; depois, cada volta vem do pacote do modelo (${fmtRace(sim.predictedSeconds)} previstos).`}
            </p>
          </div>
        </Panel>

          </TabsContent>
          <TabsContent value="charts" className="space-y-5">
        <div className="grid gap-5 xl:grid-cols-2">
          <Panel
            title="Ritmo previsto por volta"
            className="xl:col-span-2"
            right={
              <label className="flex items-center gap-2 text-sm text-muted-foreground">
                <Switch checked={showObserved} onCheckedChange={setShowObserved} /> comparar com o real
              </label>
            }
          >
            <PaceChart rows={rows} decisionLap={data.meta.decisionLap} currentLap={lap} showObserved={showObserved} pits={pits} />
            <p className="mt-1 text-xs text-muted-foreground">
              Linha laranja: simulada até a volta atual (tracejado = plano restante). Faixa: banda diagnóstica do horizonte. Pontos azuis: voltas reais do vencedor (inclui SC, tráfego e eventos que o modelo não simula).
            </p>
          </Panel>
          <Panel title="Degradação estimada dos pneus">
            <DegradationChart rows={rows} currentLap={lap} pits={pits} />
            <p className="mt-1 text-xs text-muted-foreground">
              Linha: perda de ritmo no stint (tempo previsto corrigido pelo combustível menos o início do stint). Barras: taxa do perfil histórico 2022–2024 para o mesmo composto e idade. Medem desempenho, não desgaste físico.
            </p>
          </Panel>
          <Panel title="Evolução do tempo acumulado">
            <GapChart rows={rows} currentLap={lap} showObserved={showObserved} />
            <p className="mt-1 text-xs text-muted-foreground">Diferença acumulada após a decisão em relação à estratégia de referência (abaixo de zero = à frente).</p>
          </Panel>
        </div>
        {data.schema === "pitwall-live-1" && <ForecastPanel data={data} />}

          </TabsContent>
          <TabsContent value="decisions" className="space-y-5">
        <DecisionEditor data={data} ranking={ranking} recommended={recommended} current={sim} draft={draft} onChange={setDraft} onRun={() => applyStrategy(draft)} pending={mutation.isPending} />
          </TabsContent>
          <TabsContent value="report" className="space-y-5">
        <Report data={data} ranking={ranking} sim={sim} finished={lap >= N} onFinish={() => { setPlaying(false); setLap(N); }} />
          </TabsContent>
        </Tabs>
      </main>
      <LapDetail data={data} sim={sim} rec={recommended} lap={detail} onClose={() => setDetail(null)} />
    </div>
  );
}
