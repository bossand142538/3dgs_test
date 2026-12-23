import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { mkdir, mkdtemp, realpath, rm, symlink, writeFile } from "node:fs/promises";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import path from "node:path";
import { test } from "node:test";
import { publishedFile, publishedRoute, routesAvailable } from "../web/published-file.js";

test("route library publishes only offline viewers and seekable movies, without Studio API access", async t => {
  const root = await realpath(await mkdtemp(path.join(tmpdir(), "route-test-")));
  const routes = path.join(root, "output", "routes");
  const base = "043/sections/001/";
  const server = createServer(async (req, res) => {
    try {
      await publishedRoute(req, res, root, req.url.slice(1));
    } catch (e) {
      res.writeHead(e.status || (e.code === "ENOENT" ? 404 : 500));
      res.end();
    }
  });
  t.after(async () => {
    server.close();
    await rm(root, {recursive: true, force: true});
  });
  await new Promise(resolve => server.listen(0, "127.0.0.1", resolve));
  const url = "http://127.0.0.1:" + server.address().port + "/";
  assert.equal(await routesAvailable(root), false);
  await mkdir(path.join(routes, base, "detail"), {recursive: true});
  for (const asset of ["index.html", "comparison.html", "043/index.html", base + "viewer.html", base + "detail/viewer.html"]) {
    await writeFile(path.join(routes, asset), asset);
    const response = await fetch(url + asset);
    assert.equal(response.status, 200);
    assert.match(response.headers.get("content-security-policy"), /sandbox allow-scripts/);
    assert.doesNotMatch(response.headers.get("content-security-policy"), /allow-same-origin/);
    assert.equal(await response.text(), asset);
  }
  assert.equal(await routesAvailable(root), true);
  await writeFile(path.join(routes, "043/preview.mp4"), "abcdef");
  assert.equal((await fetch(url + "043/preview.mp4", {method: "HEAD"})).headers.get("content-length"), "6");
  const movie = await fetch(url + "043/preview.mp4", {headers: {Range: "bytes=1-3"}});
  assert.equal(movie.status, 206);
  assert.equal(await movie.text(), "bcd");
  await writeFile(path.join(routes, "043/library.json"), "private");
  await symlink(path.join(routes, "043"), path.join(routes, "166"));
  await symlink(path.join(routes, "043/library.json"), path.join(routes, "043/sections/001/preview.mp4"));
  await symlink(path.join(routes, "043/library.json"), path.join(routes, "043/sections/001/index.html"));
  await rm(path.join(routes, "comparison.html"));
  await symlink(path.join(routes, "043/library.json"), path.join(routes, "comparison.html"));
  for (const asset of ["043/library.json", "166/index.html", "043/%2findex.html", "comparison.html",
    base + "preview.mp4", base + "index.html", "043//index.html"]) {
    assert.equal((await fetch(url + asset)).status, 404, asset);
  }
});

function fingerprint(data) {
  return {bytes: data.length, sha256: createHash("sha256").update(data).digest("hex")};
}

async function fixture(t, {automatic = true, proof = true} = {}) {
  const root = await mkdtemp(path.join(tmpdir(), "scene-test-"));
  const scene = path.join(root, "scene");
  const work = path.join(root, "reconstruction");
  await Promise.all([mkdir(work), mkdir(scene)]);
  const assets = {"preview.mp4": "0123456789", "offline.html": "viewer"};
  if (automatic) assets["scene.json"] = JSON.stringify({automatic: {renderedViewsOnly: true}});
  else assets["scene.json"] = "{}";
  for (const [asset, value] of Object.entries(assets)) await writeFile(path.join(scene, asset), value);
  const report = "test-report";
  await writeFile(path.join(work, "quality-report.md"), report);
  const imageProof = "<p>observations</p>";
  await writeFile(path.join(work, "observation-proof.html"), imageProof);
  if (proof) {
    await writeFile(path.join(work, "provenance.json"), JSON.stringify({
      assets: Object.fromEntries(Object.entries(assets).map(([n, data]) => [n, fingerprint(data)])),
      evidence: {"quality-report.md": fingerprint(report), "observation-proof.html": fingerprint(imageProof)},
    }));
  }
  const server = createServer(async (req, res) => {
    const name = req.url.slice(1);
    const opts = name === "quality-report.md" ? {report: true, download: "report.md"} :
      name === "observation-proof.html" ? {report: true} :
      name === "offline.html" ? {download: "scene.html"} : {};
    try {
      await publishedFile(req, res, root, name, name.endsWith("mp4") ? "video/mp4" : "text/plain", opts);
    } catch (e) {
      res.writeHead(e.status || 500);
      res.end();
    }
  });
  await new Promise(resolve => server.listen(0, "127.0.0.1", resolve));
  t.after(async () => {
    server.closeAllConnections();
    await new Promise(resolve => server.close(resolve));
    await rm(root, {recursive: true, force: true});
  });
  return {scene, work, request: (asset, opts) => fetch("http://127.0.0.1:" + server.address().port + "/" + asset, opts)};
}

test("stream exact video ranges including suffix and rejected seek", async (t) => {
  const {request} = await fixture(t);
  const head = await request("preview.mp4", {method: "HEAD"});
  assert.equal(head.status, 200);
  assert.equal(head.headers.get("content-length"), "10");
  await Promise.all([["0-1", "01"], ["-3", "789"], ["6-", "6789"], ["7-90", "789"]].map(async ([r, data]) => {
    const res = await request("preview.mp4", {headers: {Range: "bytes=" + r}});
    assert.equal(res.status, 206);
    assert.equal(await res.text(), data);
    assert.equal(res.headers.get("content-length"), String(data.length));
  }));
  const bad = await request("preview.mp4", {headers: {Range: "bytes=10-12"}});
  assert.equal(bad.status, 416);
  assert.equal(bad.headers.get("content-range"), "bytes */10");
});

test("same-length replacements after a download are refused", async (t) => {
  const {scene, work, request} = await fixture(t);
  for (const [folder, name, data] of [[scene, "offline.html", "viewer"], [work, "quality-report.md", "test-report"]]) {
    const res = await request(name);
    assert.equal(res.status, 200);
    assert.match(res.headers.get("content-disposition"), /attachment/);
    assert.equal(await res.text(), data);
    await writeFile(path.join(folder, name), "x".repeat(data.length));
    assert.equal((await request(name)).status, 409);
  }
  await writeFile(path.join(scene, "extra.ply"), "extra");
  assert.equal((await request("extra.ply")).status, 404);
});

test("automatic scenes require proof", async (t) => {
  const {request} = await fixture(t, {proof: false});
  assert.equal((await request("preview.mp4")).status, 409);
  assert.equal((await request("offline.html")).status, 409);
});

test("legacy video without a manifest can still play", async (t) => {
  const {request} = await fixture(t, {automatic: false, proof: false});
  assert.equal(await (await request("preview.mp4")).text(), "0123456789");
  assert.equal((await request("observation-proof.html")).status, 409);
});

test("inline observation evidence is verified before it is served", async t => {
  const {request, work} = await fixture(t);
  const asset = "observation-proof.html";
  const res = await request(asset);
  assert.equal(res.status, 200);
  assert.equal(res.headers.get("content-disposition"), null);
  assert.equal(await res.text(), "<p>observations</p>");
  await writeFile(path.join(work, asset), "<p>observati0ns</p>");
  assert.equal((await request(asset)).status, 409);
});
