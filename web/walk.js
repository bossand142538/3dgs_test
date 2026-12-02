import { Vector3 } from "three";

export function walkControls(canvas, camera, orbit, meta, requestRender, manual, stopSpin) {
  const button = document.getElementById("walk");
  const up = new Vector3().fromArray(meta.up).normalize();
  const forward = new Vector3(), right = new Vector3();
  const keys = new Set();
  let active = false, pointer = null;
  canvas.tabIndex = 0;

  function set(enabled) {
    if (enabled === active) return;
    if (enabled) {
      stopSpin();
      orbit.enableDamping = false;
      orbit.update();
      orbit.enableDamping = true;
    } else {
      camera.getWorldDirection(forward);
      orbit.target.copy(camera.position).addScaledVector(forward, meta.radius * .8);
    }
    active = enabled;
    orbit.enabled = !active;
    pointer = null;
    keys.clear();
    button.setAttribute("aria-pressed", String(active));
    document.getElementById("drag-help").textContent = active ? "มองรอบตัว" : "หมุน";
    document.getElementById("wheel-help").textContent = active ? "เดิน" : "ซูม";
    document.getElementById("pan-help").hidden = active;
    requestRender();
  }

  function move(a, b) {
    camera.getWorldDirection(forward);
    right.crossVectors(forward, up).normalize();
    camera.position.addScaledVector(forward, a).addScaledVector(right, b);
    manual();
    requestRender();
  }

  button.onclick = () => { set(!active); canvas.focus({preventScroll:true}); };
  window.addEventListener("keydown", e => {
    if (button.disabled || e.altKey || e.metaKey || e.ctrlKey || e.target.closest?.("input,select,textarea,[contenteditable=true]")) return;
    if (!["KeyW","KeyA","KeyS","KeyD"].includes(e.code)) return;
    e.preventDefault();
    set(true);
    if (!keys.has(e.code)) {
      const step=meta.radius*.009;
      move(step*(Number(e.code==="KeyW")-Number(e.code==="KeyS")),step*(Number(e.code==="KeyD")-Number(e.code==="KeyA")));
    }
    keys.add(e.code);
    requestRender();
  });
  window.addEventListener("keyup", e => keys.delete(e.code));
  window.addEventListener("blur", () => keys.clear());
  document.addEventListener("visibilitychange", () => { if (document.hidden) keys.clear(); });
  canvas.addEventListener("pointerdown", e => {
    if (!active || e.button !== 0 || pointer) return;
    pointer = {id:e.pointerId,x:e.clientX,y:e.clientY};
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener("lostpointercapture", () => { pointer = null; });
  canvas.addEventListener("pointermove", e => {
    if (!active || pointer?.id !== e.pointerId) return;
    const speed = camera.fov * Math.PI / (180 * canvas.clientHeight);
    camera.getWorldDirection(forward).applyAxisAngle(up,(e.clientX-pointer.x)*speed);
    right.crossVectors(forward,up).normalize();
    const pitch=Math.asin(Math.max(-1,Math.min(1,forward.dot(up))));
    forward.applyAxisAngle(right,Math.max(-1.54,Math.min(1.54,pitch+(e.clientY-pointer.y)*speed))-pitch);
    pointer.x=e.clientX; pointer.y=e.clientY;
    camera.up.copy(up);
    camera.lookAt(forward.add(camera.position));
    manual();
    requestRender();
  });
  canvas.addEventListener("wheel", e => {
    if (!active) return;
    e.preventDefault();
    const delta=e.deltaY*(e.deltaMode===1?16:e.deltaMode===2?canvas.clientHeight:1);
    move(-Math.max(-160,Math.min(160,delta))*.0008*meta.radius,0);
  },{passive:false});
  return {set, get active(){return active;}, tick(dt){
    const a=Number(keys.has("KeyW"))-Number(keys.has("KeyS"));
    const b=Number(keys.has("KeyD"))-Number(keys.has("KeyA"));
    if (active && (a||b)) {
      const speed=dt*meta.radius*.8/Math.hypot(a,b);
      move(a*speed,b*speed);
    }
  }};
}
