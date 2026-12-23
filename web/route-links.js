// Offline files may be opened in place or downloaded individually. Only add
// relative navigation inside a collected library with a known section path.
export function routeLinks(navigation, pathname) {
  const {items, index} = navigation || {};
  if (!Array.isArray(items) || !Number.isInteger(index) || !items[index] ||
      !items.every(item => typeof item?.id === "string" && /^\d{3,6}(?:[-_][a-zA-Z0-9]+)*$/.test(item.id))) return [];
  const match = /\/sections\/([^/]+)\/(detail\/)?viewer\.html$/.exec(pathname);
  const current = items[index];
  if (!match || match[1] !== current.id || (match[2] && !current.detail)) return [];
  const detail = Boolean(match[2]);
  const prefix = detail ? "../../" : "../";
  const total = items.length;
  const number = String(index + 1).padStart(2, "0");
  const links = [{
    text: "ช่วง " + number + " / " + total,
    title: "กลับไปยังรายการช่วงและเวลาประมวลผล",
    href: prefix + "../index.html#section-" + current.id,
  }];
  for (const offset of [-1, 1]) {
    const other = items[index + offset];
    if (!other) continue;
    links.push({
      text: offset < 0 ? "←" : "→",
      title: offset < 0 ? "ช่วงก่อนหน้า" : "ช่วงถัดไป",
      href: prefix + other.id + (detail && other.detail ? "/detail" : "") + "/viewer.html",
    });
  }
  if (current.detail) {
    links.push({
      text: detail ? "ดูรุ่นใหม่" : "ดูรุ่นละเอียด",
      title: detail ? "เปิดรุ่นใหม่ช่วงเดียวกัน" : "เปิดรุ่นละเอียดเดิมช่วงเดียวกัน",
      href: detail ? "../viewer.html" : "detail/viewer.html",
    });
  }
  return links;
}

export function renderRouteLinks(container, navigation) {
  for (const {text, title, href} of routeLinks(navigation, location.pathname)) {
    const link = document.createElement("a");
    link.href = href;
    link.title = title;
    link.setAttribute("aria-label", title);
    link.textContent = text;
    container.append(link);
    container.hidden = false;
  }
}
