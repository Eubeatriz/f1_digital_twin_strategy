import { Gauge, Pause, Play, RotateCcw, SkipForward, StepBack, StepForward } from "lucide-react";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";

export const SPEEDS = [0.5, 1, 2, 4, 8] as const;

export function Controls({
  playing,
  onPlay,
  onPause,
  onReset,
  onBack,
  onForward,
  onEnd,
  canBack,
  canForward,
  speed,
  onSpeed,
}: {
  playing: boolean;
  onPlay: () => void;
  onPause: () => void;
  onReset: () => void;
  onBack: () => void;
  onForward: () => void;
  onEnd: () => void;
  canBack: boolean;
  canForward: boolean;
  speed: number;
  onSpeed: (s: number) => void;
}) {
  return (
    <div className="flex flex-wrap items-center gap-2">
      <div className="flex items-center gap-1 rounded-md border bg-surface p-1">
        <Button variant="ghost" size="icon" onClick={onReset} aria-label="Reiniciar simulação" title="Reiniciar">
          <RotateCcw />
        </Button>
        <Button variant="ghost" size="icon" onClick={onBack} disabled={!canBack} aria-label="Retroceder uma volta" title="Retroceder uma volta">
          <StepBack />
        </Button>
        {playing ? (
          <Button variant="race" size="icon" onClick={onPause} aria-label="Pausar" title="Pausar">
            <Pause />
          </Button>
        ) : (
          <Button variant="race" size="icon" onClick={onPlay} disabled={!canForward} aria-label="Iniciar simulação" title="Iniciar">
            <Play />
          </Button>
        )}
        <Button variant="ghost" size="icon" onClick={onForward} disabled={!canForward} aria-label="Avançar uma volta" title="Avançar uma volta">
          <StepForward />
        </Button>
        <Button variant="ghost" size="icon" onClick={onEnd} disabled={!canForward} aria-label="Ir para o fim" title="Ir para a bandeirada">
          <SkipForward />
        </Button>
      </div>
      <div className="flex items-center gap-1 rounded-md border bg-surface p-1" role="group" aria-label="Velocidade">
        <Gauge className="mx-1 size-3.5 text-muted-foreground" aria-hidden />
        {SPEEDS.map((s) => (
          <button
            key={s}
            type="button"
            onClick={() => onSpeed(s)}
            className={cn(
              "num h-8 rounded px-2 text-xs transition-colors",
              s === speed ? "bg-primary text-primary-foreground" : "text-muted-foreground hover:bg-accent hover:text-foreground",
            )}
          >
            {s}×
          </button>
        ))}
      </div>
    </div>
  );
}
