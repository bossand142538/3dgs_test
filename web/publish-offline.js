// Build the exact same self-contained viewer as the Studio download, once per job.
import { writeFile } from "node:fs/promises";
import { offlineViewer } from "./offline.js";

const [directory, destination] = process.argv.slice(2);
if (!directory || !destination) throw new Error("Specify the scene and the output HTML file");
await writeFile(destination, await offlineViewer(directory, "automatic"), { flag: "wx" });
