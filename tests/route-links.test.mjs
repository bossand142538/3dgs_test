import test from "node:test";
import assert from "node:assert/strict";
import { routeLinks } from "../web/route-links.js";

const library = {
  index: 1,
  items: [{id: "000"}, {id: "001-a", detail: true}, {id: "002", detail: true}],
};

test("navigation opens downloaded neighbours and keeps the alternate when available", () => {
  for (const base of ["file:///tmp/043/", "http://localhost:4173/api/routes/043/"]) {
    for (const variant of ["", "detail/"]) {
      const url = new URL("sections/001-a/" + variant + "viewer.html", base);
      const links = routeLinks(library, url.pathname);
      assert.deepEqual(links.map(link => new URL(link.href, url).href), [
        base + "index.html#section-001-a", base + "sections/000/viewer.html",
        base + "sections/002/" + variant + "viewer.html",
        base + "sections/001-a/" + (variant ? "" : "detail/") + "viewer.html",
      ]);
    }
  }
  const first = routeLinks({...library, index: 0}, "/043/sections/000/viewer.html");
  assert.equal(first.length, 2);
  assert.equal(first[1].title, "ช่วงถัดไป");
});

test("individual files and malformed library metadata never generate links", () => {
  for (const p of ["/Downloads/viewer.html", "/043/sections/000/viewer.html", "/sections/001-a/viewer-stream.html"]) {
    assert.deepEqual(routeLinks(library, p), []);
  }
  for (const nav of [undefined, {...library, index: -1}, {...library, items: [{id: "../"}, ...library.items.slice(1)]}]) {
    assert.deepEqual(routeLinks(nav, "/sections/001-a/viewer.html"), []);
  }
});
