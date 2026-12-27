// Keep the file in this page. A fresh shared viewer releases the previous
// WebGL context, event handlers and worker when switching large files.
const $ = (id) => document.getElementById(id);
const frame = $("viewer");
let flipped = false,
  selected;
function show() {
  $("status").hidden = true;
  $("flip").disabled = false;
  frame.hidden = false;
  frame.src = "./viewer.html?import=1&flip=" + Number(flipped);
}
function openModel(file) {
  if (!file) return;
  if (!file.size || !/[.](spz|ply)$/i.test(file.name)) {
    $("status").hidden = false;
    $("status").textContent = "กรุณาเลือกไฟล์ Gaussian Splat .spz หรือ .ply";
    return;
  }
  selected = file;
  flipped = false;
  show();
}
window.getStudioModel = () => selected;
$("pick").onclick = () => $("file").click();
$("file").onchange = (e) => {
  openModel(e.target.files[0]);
  e.target.value = "";
};
$("flip").onclick = () => {
  flipped = !flipped;
  show();
};
function acceptDrop(target) {
  target.ondragover = (e) => e.preventDefault();
  target.ondrop = (e) => {
    e.preventDefault();
    openModel(e.dataTransfer.files[0]);
  };
}
acceptDrop(window);
frame.onload = () => acceptDrop(frame.contentWindow);
