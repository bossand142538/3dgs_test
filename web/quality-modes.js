export const presets = {
  normal: {
    resolutions: [640, 960, 1280, 1600],
    countLabel: "เฟรมต่อวินาที",
    countHelp: "เพิ่มจำนวนเฟรมเพื่อเก็บภาพถี่ขึ้น",
    modes: {
      preview: { rate: 4, resolution: 960, limit: 176, adaptive: true, help: "ตัดคนที่ตรวจพบและสร้างฉากขนาดย่อ เมื่อกล้องเคลื่อนเร็วอาจใช้เวลาเพิ่ม" },
      surface: { rate: 5, resolution: 960, limit: 300, adaptive: true, help: "ตัดคนที่ตรวจพบและลดจุดลอยจากความลึกหลายมุม เมื่อกล้องเคลื่อนเร็วอาจใช้เวลาเพิ่ม" },
      detail: { rate: 8, resolution: 1600, limit: 448, help: "คัดเฟรมคม ตัดคนที่ตรวจพบ และใช้ภาพจริงหลายมุมตรวจขอบวัตถุ" },
      ultra: { rate: 8, resolution: 2880, resolutions: [2048, 2560, 2880], limit: 448, help: "อ่านเฟรมต้นฉบับอีกครั้งเพื่อเก็บขอบและพื้นผิว ใช้ความลึกช่วยลดจุดลอย ใช้เวลาและพื้นที่เพิ่มขึ้น" },
    },
  },
  x4: {
    resolutions: [512, 704, 960, 1152],
    countLabel: "จังหวะถ่ายต่อวินาที",
    countHelp: "ใช้ทั้งสองเลนส์พร้อมกันในแต่ละจังหวะ",
    modes: {
      preview: { rate: 1, resolution: 704, help: "ตัดคนที่ตรวจพบออกจากทั้งสองเลนส์ แล้วสร้างฉากแบบเร็ว" },
      surface: { rate: 2, resolution: 704, help: "ตัดคนที่ตรวจพบออก แล้วใช้ความลึกจากหลายมุมช่วยลดจุดลอย" },
      detail: { rate: 3, resolution: 1152, help: "คัดภาพคู่จากสองเลนส์ ตัดคนที่ตรวจพบ และตรวจขอบวัตถุกับภาพจริงหลายมุม" },
      ultra: { rate: 3, resolution: 1792, resolutions: [1440, 1600, 1792], help: "อ่านภาพเต็มจากทั้งสองเลนส์อีกครั้งเพื่อเก็บรายละเอียดแต่ละมุม ใช้เวลาและพื้นที่เพิ่มขึ้น" },
    },
  },
};

export function scenePreset(source, mode) {
  const config = presets[source];
  if (!Object.hasOwn(presets, source) || !Object.hasOwn(config.modes, mode)) return null;
  const choice = config.modes[mode];
  return { ...choice, resolutions: choice.resolutions ?? config.resolutions };
}

// An explicitly entered rate stays fixed, even when it equals the preset.
export function samplingBounds(source, mode, rate, manual, duration) {
  const preset = scenePreset(source, mode);
  if (!preset) return null;
  const auto = Boolean(preset.adaptive && !manual && rate === preset.rate);
  const peak = auto ? scenePreset(source, "detail") : preset;
  const known = Number.isFinite(duration) && duration > 0;
  const count = Math.ceil(rate * (known ? duration : 60));
  const maximum = known
    ? Math.min(peak.limit ?? Infinity, Math.ceil((auto ? peak.rate : rate) * duration))
    : peak.limit;
  return { auto, count, maximum };
}
