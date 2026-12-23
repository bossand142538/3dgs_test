import { readFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { build } from "vite";

const web = fileURLToPath(new URL(".", import.meta.url));
export async function offlineViewer(directory, modelId) {
  const scene = JSON.parse(await readFile(path.join(directory,"scene.json"),"utf8"));
  const models = scene.models || [{id:"540p",model:scene.model,rotation:scene.modelRotation,...scene.stats}];
  const variant = models.find(m=>m.id===modelId);
  if (!variant) throw Object.assign(new Error("ไม่พบรุ่นของโมเดล"),{status:404});
  function local(name) {
    const file = path.resolve(directory,name);
    if (!file.startsWith(path.resolve(directory)+path.sep)) throw Error("Invalid scene asset");
    return file;
  }
  const assets = {};
  for (const shot of scene.shots) {
    assets[shot.image]="data:image/webp;base64,"+(await readFile(local(shot.image))).toString("base64");
  }
  const model=(await readFile(local(variant.model))).toString("base64");
  scene.models=[{...variant,download:null,glb:null}];
  scene.defaultModel=variant.id;
  delete scene.viewTextures;
  delete scene.preview;
  const bundle = await build({root:web,configFile:false,publicDir:false,logLevel:"error",
    build:{write:false,lib:{entry:path.join(web,"viewer.js"),formats:["iife"],name:"StudioViewer"}}});
  const js=[bundle].flat().flatMap(r=>r.output).find(c=>c.type==="chunk").code;
  const [html,style,processing,...licenses]=await Promise.all(["viewer.html","style.css","processing.css","node_modules/@sparkjsdev/spark/LICENSE","node_modules/three/LICENSE"].map(f=>readFile(path.join(web,f),"utf8")));
  const css = style.replace('@import "./processing.css";', () => processing);
  const payload=JSON.stringify({scene,assets,model}).replaceAll("<","\\u003c");
  const mark=(await readFile(path.join(web,"public/mark.svg"))).toString("base64");
  return html.replace(/<link rel="icon"[^>]+>/,`<link rel="icon" href="data:image/svg+xml;base64,${mark}">`)
    .replace(/<link rel="stylesheet"[^>]+>/,()=>"<style>"+css+" .topbar .brand,.topbar .site-nav{display:none}</style>")
    .replace(/<script type="module" src="\/viewer.js"><\/script>/,()=>
      '<script type="application/json" id="embedded-scene">'+payload+'</script>\n<script type="text/plain">'+licenses.join("\n")+'</script>\n<script>'+js.replace(/<\/script/gi,"<\\/script")+'</script>');
}
