import { fileURLToPath } from "node:url";
import { defineConfig } from "vite";

import { studioApi } from "./studio-api.js";

export default defineConfig({
  plugins: [studioApi()],
  server: {
    watch: { ignored: ["**/public/scene/pipeline/**"] },
  },
  build: {
    rolldownOptions: {
      input: {
        localModel: fileURLToPath(new URL("./import.html", import.meta.url)),
        walk: fileURLToPath(new URL("./route-walk.html", import.meta.url)),
        studio: fileURLToPath(new URL("./index.html", import.meta.url)),
        live: fileURLToPath(new URL("./live.html", import.meta.url)),
        viewer: fileURLToPath(new URL("./viewer.html", import.meta.url)),
        pipeline: fileURLToPath(new URL("./pipeline.html", import.meta.url)),
      },
    },
  },
});
