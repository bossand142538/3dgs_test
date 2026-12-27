import { readFileSync } from "node:fs";
import { mergeRoute } from "./route_merge.mjs";

const input = JSON.parse(readFileSync(0, "utf8"));
process.stdout.write(JSON.stringify(mergeRoute(input)));
