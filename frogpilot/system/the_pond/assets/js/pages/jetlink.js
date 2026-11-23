(() => {
"use strict";

const P = window.Pond;

const JETLINK_MODES = [
  [0, "Off", "Run local FrogPilot models only."],
  [1, "USB Computer", "Jetson, Apple Silicon Mac, Linux PC, or Android via USB 3."],
  [2, "iPhone / iPad", "Apple USB-C device running the JetLink iOS app."]
];

const ALPAMAYO_MODES = [
  [0, "Off", "Do not stream frames to the Alpamayo 2 Edge host."],
  [1, "Shadow / HUD (Recommended first)", "NTS drives 100%; streams 163k wide+tele frames to Mac and logs CoT reasoning + divergence vs NTS."],
  [2, "Longitudinal Assist", "NTS keeps steering; Alpamayo supplies conservative braking/stop ceiling for red lights & stop signs."],
  [3, "Full Trajectory Plan", "Time-aligned Alpamayo 6.4s plan fused into modelV2 with automatic instant fallback to NTS."]
];

const ALPAMAYO_PRESETS = [
  ["A2", "A2 (Recommended) — 534 ms (1.87 Hz, near-lossless 0.552m, Async ANE + FastV 35%)"],
  ["L4", "L4 — 717 ms (1.39 Hz, lossless 0.520m, Mild FastV 55% + Async ANE)"],
  ["L2", "L2 — 1001 ms (1.00 Hz, zero-pruning lossless 0.499m, Hybrid + Async ANE)"],
  ["L1", "L1 — 1136 ms (0.88 Hz, strict BF16 lossless 0.519m, 10-step Expert)"]
];

const ALPAMAYO_LONG_MODES = [
  [0, "Chill + Alpamayo (Recommended)", "Normal/Chill radar ACC + Alpamayo speed ceiling for construction, blocked lanes, merges, ramps, turns, workers & Confirm-to-Go stops."],
  [1, "CEM + Alpamayo Vote/Veto", "FrogPilot Conditional Experimental Mode with Alpamayo confirming hazards and vetoing phantom red-light stops."],
  [2, "Experimental + Alpamayo Guard", "Full Experimental longitudinal with Alpamayo speed/construction/EPS turn safety envelope."]
];

async function savePatch(patch, okMsg) {
  try {
    await P.request("POST", "/api/jetlink", patch);
    P.toast(okMsg);
    P.refresh();
  } catch (error) {
    P.fail(error, "Couldn't save JetLink / Alpamayo setting");
  }
}

P.page("jetlink", {
  title: "JetLink & Alpamayo",
  async render() {
    const data = await P.get("/api/jetlink");
    const jl = data.jetlink || {};
    const al = data.alpamayo || {};
    const rt = al.runtime || null;
    const sup = al.supervisor || null;

    const jlMsg = (jl.progress && jl.progress.msg) ? P.esc(jl.progress.msg) : P.esc(jl.phase || "off");
    const jlWarn = jl.unavailable ? `<div class="notice">${P.ic("info")}<span><b>JetLink unavailable:</b> ${P.esc(jl.unavailable)}</span></div>` : "";
    const supLine = sup && sup.active
      ? `<br><b>Supervisor:</b> ${P.esc(sup.scene_label || "CLEAR")}` +
        (sup.v_ceiling_mph != null ? ` · Ceiling: ${P.esc(String(sup.v_ceiling_mph))} mph` : "") +
        (sup.lane_change_recommendation && sup.lane_change_recommendation !== "none" ? ` · Advisory: ${P.esc(sup.lane_change_recommendation)}` : "") +
        (sup.confirm_to_go_holding ? ` · <b>HOLDING (Tap Gas/RES)</b>` : "")
      : "";
    const alStatus = rt
      ? `<b>${rt.connected ? "Connected" : "Waiting"}</b> · mode=${P.esc(rt.mode || al.mode_name)} · preset=${P.esc(rt.preset || al.preset)}` +
        (rt.latency_ms ? ` · ${P.esc(String(rt.latency_ms))} ms` : "") +
        (rt.ade_3s_m != null ? ` · ADE@3s vs NTS: ${P.esc(String(rt.ade_3s_m))} m` : "") +
        supLine +
        (rt.cot_text ? `<br><span class="mono">CoT: ${P.esc(rt.cot_text)}</span>` : "") +
        (rt.error ? `<br><span class="mono">Last error: ${P.esc(rt.error)}</span>` : "")
      : `Idle (starts automatically onroad when Alpamayo Mode is enabled).`;

    return {
      body: `
      <section class="panel">
        <div class="panel-head"><h2>JetLink (20 Hz External Big Models)</h2></div>
        ${jlWarn}
        <div class="notice">${P.ic("info")}<span>Status: <b>${jlMsg}</b>${jl.port_state ? ` · USB port: ${P.esc(jl.port_state)}` : ""}${jl.runtime && jl.runtime.active ? ` · Active model: ${P.esc(jl.runtime.name || "remote")}` : ""}</span></div>
        <div class="stack" style="padding:12px 16px;display:flex;flex-direction:column;gap:10px;">
          <label>Connection Mode
            <select data-jl-mode style="margin-top:4px;width:100%;">
              ${JETLINK_MODES.map(([v, name, desc]) => `<option value="${v}" ${jl.mode === v ? "selected" : ""}>${P.esc(name)} — ${P.esc(desc)}</option>`).join("")}
            </select>
          </label>
          <label class="switch">
            <input type="checkbox" data-jl-charge ${jl.charge_phone ? "checked" : ""}>
            <span class="track"></span>
            <span>Charge iPhone / iPad over USB-C</span>
          </label>
        </div>
      </section>

      <section class="panel" style="margin-top:16px;">
        <div class="panel-head"><h2>Alpamayo 2 Edge VLA Co-Pilot (Mac MLX + ANE)</h2></div>
        <div class="notice">${P.ic("info")}<span>${alStatus}</span></div>
        <div class="stack" style="padding:12px 16px;display:flex;flex-direction:column;gap:12px;">
          <label>Authority Mode
            <select data-al-mode style="margin-top:4px;width:100%;">
              ${ALPAMAYO_MODES.map(([v, name, desc]) => `<option value="${v}" ${al.mode === v ? "selected" : ""}>${P.esc(name)} — ${P.esc(desc)}</option>`).join("")}
            </select>
          </label>
          <label>Longitudinal Strategy (ES 350 Construction / Turns / Stops)
            <select data-al-long-mode style="margin-top:4px;width:100%;">
              ${ALPAMAYO_LONG_MODES.map(([v, name, desc]) => `<option value="${v}" ${(al.long_mode || 0) === v ? "selected" : ""}>${P.esc(name)} — ${P.esc(desc)}</option>`).join("")}
            </select>
          </label>
          <label class="switch">
            <input type="checkbox" data-al-confirm-go ${al.confirm_go ? "checked" : ""}>
            <span class="track"></span>
            <span>Require Gas/RES tap after every non-lead stop (off = Auto-Go when green light clears; blocked lanes & disconnects still hold)</span>
          </label>
          <label class="switch">
            <input type="checkbox" data-al-nav-turn-lat ${al.nav_turn_lat !== false ? "checked" : ""}>
            <span class="track"></span>
            <span>Nav-Turn Lateral Handoff (ES 350 safe: blends steering to Alpamayo ONLY during active nav turns <= 30 mph, clamped to <= 220° wheel angle & <= 76°/s EPS rate)</span>
          </label>
          <label>Speed / Accuracy Preset
            <select data-al-preset style="margin-top:4px;width:100%;">
              ${ALPAMAYO_PRESETS.map(([v, label]) => `<option value="${v}" ${al.preset === v ? "selected" : ""}>${P.esc(label)}</option>`).join("")}
            </select>
          </label>
          <label>Mac Server Address (host:port over USB / Wi-Fi / Tailscale)
            <div style="display:flex;gap:8px;margin-top:4px;">
              <input type="text" data-al-host value="${P.esc(al.host || "192.168.43.1:8765")}" placeholder="192.168.43.1:8765" style="flex:1;">
              <button class="btn btn-quiet btn-small" data-al-save-host>Save</button>
              <button class="btn btn-quiet btn-small" data-al-ping>Test</button>
            </div>
          </label>
        </div>
      </section>`,
      mount: root => {
        root.querySelector("[data-jl-mode]")?.addEventListener("change", e => {
          savePatch({ jetlink_mode: Number(e.target.value) }, "Saved JetLink mode (reboot or go offroad to apply USB mode)");
        });
        root.querySelector("[data-jl-charge]")?.addEventListener("change", e => {
          savePatch({ charge_phone: Boolean(e.target.checked) }, "Saved JetLink phone charging");
        });
        root.querySelector("[data-al-mode]")?.addEventListener("change", e => {
          savePatch({ alpamayo_mode: Number(e.target.value) }, "Saved Alpamayo mode");
        });
        root.querySelector("[data-al-long-mode]")?.addEventListener("change", e => {
          savePatch({ alpamayo_long_mode: Number(e.target.value) }, "Saved Alpamayo longitudinal strategy");
        });
        root.querySelector("[data-al-confirm-go]")?.addEventListener("change", e => {
          savePatch({ alpamayo_confirm_go: Boolean(e.target.checked) }, "Saved Confirm-to-Go preference");
        });
        root.querySelector("[data-al-nav-turn-lat]")?.addEventListener("change", e => {
          savePatch({ alpamayo_nav_turn_lat: Boolean(e.target.checked) }, "Saved Nav-Turn Lateral Handoff preference");
        });
        root.querySelector("[data-al-preset]")?.addEventListener("change", e => {
          savePatch({ alpamayo_preset: e.target.value }, "Saved Alpamayo preset");
        });
        root.querySelector("[data-al-save-host]")?.addEventListener("click", () => {
          const val = root.querySelector("[data-al-host]")?.value || "";
          savePatch({ alpamayo_host: val }, "Saved Alpamayo server address");
        });
        root.querySelector("[data-al-ping]")?.addEventListener("click", async () => {
          try {
            const res = await P.request("POST", "/api/jetlink/alpamayo/ping", {});
            P.toast(`Alpamayo server online (${P.esc(res.host)})`);
          } catch (error) {
            P.fail(error, "Could not reach Alpamayo server");
          }
        });
      }
    };
  }
});
})();
