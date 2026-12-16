// @lovable.dev/vite-tanstack-config already includes the following — do NOT add them manually
// or the app will break with duplicate plugins:
//   - TanStack devtools (dev-only, first), tanstackStart, viteReact, tailwindcss, tsConfigPaths,
//     nitro (build-only using cloudflare as a default target), VITE_* env injection, @ path alias,
//     React/TanStack dedupe, error logger plugins, and sandbox detection (port/host/strictPort).
// Never set ssr.external or resolve.external: the Worker has no runtime module resolution, so
// the build fails. Never add compression (compressPublicAssets, vite-plugin-compression):
// hosting already compresses at the edge.
// You can pass additional config via defineConfig({ vite: { ... }, etc... }) if needed.
import { defineConfig } from "@lovable.dev/vite-tanstack-config";
import type { ConfigEnv } from "vite";

const apiProxy = { "/api": "http://127.0.0.1:8000" };

export default (env: ConfigEnv) =>
  defineConfig({
    // A prévia do TanStack Start usa o bundle local em dist/server.
    ...(env.mode === "preview" ? { nitro: false as const } : {}),
    vite: {
      // A compilação pode rodar enquanto o servidor de desenvolvimento serve módulos otimizados.
      cacheDir: env.command === "serve" && !env.isPreview
        ? "node_modules/.vite-pitwall-dev"
        : "node_modules/.vite-pitwall-build",
      server: { proxy: apiProxy },
      preview: { proxy: apiProxy },
    },
    tanstackStart: {
      server: { entry: "server" },
    },
  })(env);
