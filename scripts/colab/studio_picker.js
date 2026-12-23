// Executed by Colab output.eval_js inside the cell's isolated output iframe.
function choose(data) {
  return new Promise(resolve => {
    const root = document.getElementById('studio');
    const el = id => root.querySelector('#' + id);
    const all = selector => Array.from(root.querySelectorAll(selector));
    const select = (nodes, selected) => nodes.forEach(node => node.setAttribute('aria-pressed', String(selected(node))));
    const settings = data.settings;
    const sourceButtons = all('[data-source]');
    const presetButtons = all('[data-preset]');
    let mode = data.mode;
    let chosen = null;
    let done = false;
    const recent = data.cached || [];
    const entriesForMode = () => mode === 'cached' ? recent : mode === 'saved' ? data.saved : data.entries;
    el('cached').hidden = !recent.length;
    el('forget').onclick = () => finish('forget');
    function finish(action, index) {
      if (done) return;
      done = true;
      all('button').forEach(button => { button.disabled = true; });
      const full = settings.preset === 'route';
      resolve({ action, index, preset: settings.preset,
        keepVideo: el('retain').checked,
        start: full ? 0 : Number(el('start').value), duration: full ? 0 : Number(el('duration').value),
        fps: Number(el('fps').value), size: Number(el('size').value) });
    }
    function preset(value) {
      const full = value === 'route';
      if (full !== (settings.preset === 'route')) {
        el('fps').value = el('size').value = '0';
      }
      settings.preset = value;
      select(presetButtons, btn => btn.dataset.preset === value);
      el('budget').textContent = ({
        quick: 'สูงสุด 12 วินาที ลองตรวจตำแหน่งกล้องและฉากก่อน',
        balanced: 'ใช้ช่วงที่เลือกสำหรับสร้างฉากทั่วไป',
        quality: 'เก็บรายละเอียดเพิ่ม ใช้เวลาและหน่วย GPU มากขึ้น',
        route: 'ใช้ทั้งคลิป INSV ของ X4 แบ่งเป็นหลายช่วงให้เลือกดูแยกกัน'
      })[value];
      el('range').hidden = full;
      el('start').disabled = el('duration').disabled = full;
      el('fps').options[0].textContent = full ? '2 ตามโหมด' : 'อัตโนมัติ';
      el('size').options[0].textContent = full ? '960 px ตามโหมด' : 'ตามโหมด';
      el('limits').textContent = full
        ? 'ค่าเริ่มต้น 2 จังหวะต่อวินาทีและ 960 px ต่อมุม การเลือกภาพถี่ขึ้นจะเพิ่มเวลาประมวลผลและพื้นที่จัดเก็บ'
        : 'คลิปยาวอาจลดจำนวนเฟรมต่อวินาทีตามขีดจำกัดของโหมด ภาพใหญ่ใช้พื้นที่และเวลาฝึกเพิ่ม';
      el('duration').placeholder = value === 'quick' ? 'สูงสุด 12' : 'จนจบคลิป';
      ready();
    }
    function ready() {
      const saved = mode === 'saved';
      const upload = mode === 'upload';
      const selected = chosen === null ? null : entriesForMode()[chosen];
      const route = !saved && settings.preset === 'route';
      const invalid = route && selected && !/\.insv$/i.test(selected.name);
      el('go').disabled = (!upload && !selected) || (!saved && !data.gpu) || Boolean(invalid);
      el('go').textContent = saved ? (selected?.route ? 'เปิดเส้นทาง' : 'เปิดฉาก')
        : upload ? 'เลือกไฟล์แล้วสร้างฉาก' : route ? 'สร้างเส้นทาง 3D' : 'สร้างฉาก 3D';
      el('hint').textContent = (!saved && !data.gpu)
        ? 'เลือก A100 หรือ L4 ใน Runtime → Change runtime type แล้วรันใหม่'
        : invalid ? 'เส้นทาง X4 ต้องใช้ไฟล์ INSV สองเลนส์ เลือกโหมดอื่นสำหรับคลิปนี้'
        : route && upload ? 'เลือกไฟล์ INSV ต้นฉบับของ X4 หนึ่งไฟล์ในขั้นต่อไป'
        : selected ? selected.name
        : upload ? 'เลือกวิดีโอ 1 ไฟล์ในขั้นต่อไป'
        : saved ? 'เลือกงานที่สร้างบนโน้ตบุ๊กนี้' : 'เลือกวิดีโอจากรายการ';
    }
    function note(message) {
      const box = document.createElement('p');
      box.className = 'tip';
      box.textContent = message;
      el('files').append(box);
    }
    function rows() {
      el('files').replaceChildren();
      chosen = null;
      ready();
      if (mode === 'upload') {
        note('รองรับ MP4, MOV, M4V, MKV, WebM และ INSV สองเลนส์ของ X4 ไฟล์อัปโหลดจะอยู่ในเครื่อง Colab ชั่วคราว สำหรับไฟล์ใหญ่ให้เลือกผ่าน Google Drive');
        return;
      }
      const saved = mode === 'saved';
      const entries = entriesForMode();
      if (mode === 'cached') note('สำเนาตอนสร้างงานครั้งก่อน เลือก Google Drive หากแก้ไขไฟล์ต้นฉบับแล้ว');
      const term = el('filter').value.toLowerCase();
      entries.forEach((entry, index) => {
        if (!entry.name.toLowerCase().includes(term)) return;
        const button = document.createElement('button');
        button.type = 'button';
        const label = document.createElement('span');
        label.textContent = entry.name;
        const detail = document.createElement('small');
        detail.textContent = entry.folder ? 'โฟลเดอร์ ›' : saved
          ? [entry.origin, entry.route ? 'หลายช่วง' : '3D'].filter(Boolean).join(' · ') : entry.detail;
        button.append(label,detail);
        button.onclick = () => {
          if (entry.folder) { finish('folder',index); return; }
          select(all('#files button'), node => node === button);
          chosen = index;
          ready();
        };
        el('files').append(button);
        if (mode === 'cached') button.click();
      });
      if (!el('files').childElementCount) note(term ? 'ไม่พบรายการที่ตรงกัน' :
        saved ? 'ยังไม่มีฉากที่สร้างเสร็จใน Splat Studio' : 'ไม่พบวิดีโอที่รองรับ ลองเปิดโฟลเดอร์อื่นหรืออัปโหลดไฟล์');
    }
    function switchTo(value) {
      if (value === 'saved' && data.savedLoaded === false) {
        el('hint').textContent = 'กำลังอ่านรายการงานที่บันทึกไว้…';
        return finish('browse_saved');
      }
      if (value === 'drive' && data.driveLoaded === false) return finish('browse_drive');
      mode = value;
      select(sourceButtons, btn => btn.dataset.source === mode);
      el('settings').hidden = mode === 'saved';
      el('review').hidden = mode !== 'saved';
      el('folders').hidden = mode !== 'drive';
      el('filter').hidden = mode === 'upload' || mode === 'cached';
      el('forget').hidden = mode !== 'cached';
      el('retain').checked = mode === 'cached' || Boolean(settings.keepVideo);
      el('retain-note').textContent = mode === 'cached'
        ? 'เอาเครื่องหมายออกเพื่อลบสำเนาหลังจบงานนี้'
        : recent.length ? 'เมื่อจบงานจะแทนที่สำเนาเดิมใน runtime นี้'
        : 'ประหยัดเวลาโอนไฟล์ครั้งถัดไป เก็บได้หนึ่งไฟล์';
      el('filter').value = '';
      rows();
    }
    el('device').textContent = data.gpu || 'CPU';
    el('path').textContent = data.path;
    el('up').disabled = data.isRoot;
    el('up').onclick = () => finish('up');
    el('filter').oninput = rows;
    el('cancel').onclick = () => finish('cancel');
    el('start').value = settings.start;
    el('duration').value = settings.duration || '';
    el('advanced').open = !!(settings.fps || settings.size);
    for (const key of ['fps','size']) {
      for (const number of data[key]) {
        const option = document.createElement('option');
        option.value = String(number);
        option.textContent = String(number) + (key === 'size' ? ' px' : '');
        el(key).append(option);
      }
      el(key).value = String(settings[key]);
    }
    presetButtons.forEach(btn => { btn.onclick = () => preset(btn.dataset.preset); });
    sourceButtons.forEach(btn => {
      btn.disabled = !data.gpu && btn.dataset.source !== 'saved';
      btn.onclick = () => switchTo(btn.dataset.source);
    });
    root.onsubmit = e => {
      e.preventDefault();
      if (!el('go').disabled) finish(mode, chosen);
    };
    preset(settings.preset);
    switchTo(mode);
  });
}
