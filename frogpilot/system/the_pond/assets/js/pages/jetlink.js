(() => {
"use strict";

const P = window.Pond;

const JETLINK_MODES = [
  [0, "Off", "Run local FrogPilot models only."],
  [1, "USB Computer", "Jetson, Apple Silicon Mac, Linux PC, or Android via USB 3."],
  [2, "iPhone / iPad", "Apple USB-C device running the JetLink iOS app."],
  [3, "Mac · Alpamayo USB", "Local small model + Mapbox instructions · shadow only."]
];

const ALPAMAYO_MODES = [
  [0, "Off", "Do not stream frames to the Alpamayo 2 Edge host."],
  [1, "Shadow / HUD (Recommended first)", "Primary model drives; streams 163k wide+tele frames to Mac and logs CoT reasoning + divergence vs primary."],
  [2, "Longitudinal Assist", "Primary model steers outside enabled navigation turns; Alpamayo supplies conservative braking/stop ceiling for red lights & stop signs."],
  [3, "Full Trajectory Plan", "Time-aligned Alpamayo 6.4s plan fused into modelV2 with automatic instant fallback to primary model."]
];

const ALPAMAYO_PRESETS = [
  ["A2", "A2 (Default) — Async ANE + FastV 35%"],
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
    P.refresh();
  }
}

function showStatus(root, { jetlink: jl, alpamayo: al }) {
  const rt = al.runtime || null;
  const sup = al.supervisor || null;

  const jlMsg = jl.mode === 3 ? "Alpamayo USB · local small model selected" : (jl.progress && jl.progress.msg) ? P.esc(jl.progress.msg) : P.esc(jl.phase || "off");
  const transfer = jl.mode === 3 ? null : jl.fetch;
  const fetchLine = transfer
    ? `<br>Download: ${P.esc(transfer.state)}${transfer.total ? " · " + Math.floor(100 * transfer.got / transfer.total) + "%" : ""}`
    : "";
  const jlWarn = jl.unavailable ? `<div class="notice">${P.ic("info")}<span><b>JetLink unavailable:</b> ${P.esc(jl.unavailable)}</span></div>` : "";
  const supLine = sup && sup.active
    ? `<br><b>Supervisor:</b> ${P.esc(sup.scene_label || "CLEAR")}` +
      (sup.v_ceiling_mph != null ? ` · Ceiling: ${P.esc(String(sup.v_ceiling_mph))} mph` : "") +
      (sup.lane_change_recommendation && sup.lane_change_recommendation !== "none" ? ` · Advisory: ${P.esc(sup.lane_change_recommendation)}` : "") +
      (sup.confirm_to_go_holding ? ` · <b>HOLDING (Tap Gas/RES)</b>` : "")
    : "";
  const alStatus = rt
    ? `<b>${rt.connected ? "Connected" : rt.warming ? "Loading Mac model" : "Waiting"}</b> · mode=${P.esc(al.mode_name)} · preset=${P.esc(rt.preset || al.preset)}` +
      (Number.isInteger(rt.frames) ? ` · ${rt.frames} predictions` : "") +
      (rt.latency_ms ? ` · ${P.esc(String(rt.latency_ms))} ms` : "") +
      (rt.ade_3s_m != null ? ` · ADE@3s vs primary: ${P.esc(String(rt.ade_3s_m))} m` : "") +
      (rt.nav_text ? `<br>Navigation: ${P.esc(rt.nav_text)}` : "") +
      supLine +
      (rt.cot_text ? `<br><span class="mono">CoT: ${P.esc(rt.cot_text)}</span>` : "") +
      (rt.error ? `<br><span class="mono">Last error: ${P.esc(rt.error)}</span>` : "")
    : !al.mode ? "Off. Alpamayo settings below are inactive."
    : jl.mode === 3 ? "Waiting for Jetlink Alpamayo on the Mac." : "Waiting for Alpamayo.";

  root.querySelector("[data-jl-status]").innerHTML = `${jlWarn}
        <div class="notice">${P.ic("info")}<span>Status: <b>${jlMsg}</b>${jl.port_state ? ` · USB port: ${P.esc(jl.port_state)}` : ""}${jl.runtime && jl.runtime.active ? ` · Active model: ${P.esc(jl.runtime.name || "remote")}` : ""}${fetchLine}${jl.mode !== 3 && jl.target ? `<br>Target: ${P.esc(jl.target)} · ${jl.ready ? "Ready" : jl.downloaded ? "Downloaded, waiting for host" : "Pending"}` : ""}</span></div>`;
  root.querySelector("[data-al-status]").innerHTML = alStatus;
}

P.page("jetlink", {
  title: "JetLink & Alpamayo",
  async render() {
    const data = await P.get("/api/jetlink");
    const usb = data.jetlink?.mode === 3;
    const catalog = usb ? {} : await P.get("/api/jetlink/models").catch(() => ({ error: "Catalog unavailable" }));
    const jl = data.jetlink || {};
    const al = data.alpamayo || {};
    return {
      body: `
      <section class="panel">
        <div class="panel-head"><h2>JetLink connection</h2></div>
        <div data-jl-status></div>
        <div class="stack" style="padding:12px 16px;display:flex;flex-direction:column;gap:10px;">
          <label>Connection Mode
            <select data-jl-mode style="margin-top:4px;width:100%;">
              ${JETLINK_MODES.map(([v, name, desc]) => `<option value="${v}" ${jl.mode === v ? "selected" : ""}>${P.esc(name)} — ${P.esc(desc)}</option>`).join("")}
            </select>
          </label>
          ${usb ? `<div>Open Jetlink Alpamayo on your Mac and connect a USB data cable. The Mac warms up while parked. The comma runs the selected small model. Start a route in FrogPilot to send upcoming Mapbox maneuvers with the camera frames.</div>` : `
          <label>External big model
            <select data-jl-model style="margin-top:4px;width:100%;" ${catalog.parked && catalog.models?.length ? "" : "disabled"}>
              ${catalog.unlisted ? `<option selected disabled>${P.esc(catalog.unlisted)} (outside catalog)</option>` : ""}
              <option value="">JetLink default${catalog.default ? " — " + P.esc(catalog.default) : ""}</option>
              ${(catalog.models || []).map(m => `<option value="${P.esc(m.ref)}" ${m.ref === catalog.selected ? "selected" : ""}>${P.esc(m.name)} · ${Math.round(m.size / 1e6)} MB</option>`).join("")}
            </select>
          </label>
          <div>${catalog.parked ? "Connect the host while parked to provision the selected model." : "Park to refresh or change big models."}
            ${catalog.error ? "<br>Refresh failed. Showing cached models if available." : ""}
          </div>
          <label class="switch">
            <input type="checkbox" data-jl-charge ${jl.charge_phone ? "checked" : ""}>
            <span class="track"></span>
            <span>Charge iPhone / iPad over USB-C (starts offroad only)</span>
          </label>
          <div>Connect only while parked. Charging can continue onroad. If connecting the phone restarts the comma, disconnect while parked and leave JetLink off pending diagnosis.</div>`}
        </div>
      </section>

      <section class="panel" style="margin-top:16px;">
        <div class="panel-head"><h2>Alpamayo 2 Edge VLA Co-Pilot (Mac MLX + ANE)</h2></div>
        <div class="notice">${P.ic("info")}<span data-al-status></span></div>
        <div class="stack" style="padding:12px 16px;display:flex;flex-direction:column;gap:12px;">
          ${usb ? `<div>Shadow only. Alpamayo predictions do not change steering or speed. Choose Off under JetLink connection to stop streaming.</div>` : `
          <label>Authority Mode
            <select data-al-mode style="margin-top:4px;width:100%;">
              ${ALPAMAYO_MODES.map(([v, name, desc]) => `<option value="${v}" ${al.mode === v ? "selected" : ""}>${P.esc(name)} — ${P.esc(desc)}</option>`).join("")}
            </select>
          </label>
          <small>Enable Alpamayo while offroad. You can turn it off during a session. The next drive starts without the Alpamayo client.</small>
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
            <span>Nav-Turn Lateral Handoff (experimental, ES 350: blends steering to Alpamayo ONLY during active nav turns <= 30 mph, clamped to <= 220° wheel angle & <= 76°/s EPS rate)</span>
          </label>`}
          <label>Speed / Accuracy Preset
            <select data-al-preset style="margin-top:4px;width:100%;">
              ${ALPAMAYO_PRESETS.map(([v, label]) => `<option value="${v}" ${al.preset === v ? "selected" : ""}>${P.esc(label)}</option>`).join("")}
            </select>
          </label>
          ${usb ? "" : `<label>Mac Server Address (TCP host:port)
            <div style="display:flex;gap:8px;margin-top:4px;">
              <input type="text" data-al-host value="${P.esc(al.host || "192.168.43.1:8765")}" placeholder="192.168.43.1:8765" style="flex:1;">
              <button class="btn btn-quiet btn-small" data-al-save-host>Save</button>
              <button class="btn btn-quiet btn-small" data-al-ping>Test</button>
            </div>
          </label>`}
        </div>
      </section>`,
      mount: root => {
        showStatus(root, data);
        let stopped = false;
        let timer;
        async function update() {
          try {
            const snapshot = await P.get("/api/jetlink");
            if (!stopped) showStatus(root, snapshot);
          } catch {
            if (!stopped) {
              root.querySelector("[data-jl-status]").textContent = "Status unavailable";
              root.querySelector("[data-al-status]").textContent = "Status unavailable";
            }
          }
          if (!stopped) timer = setTimeout(update, 2000);
        }
        timer = setTimeout(update, 2000);
        root.querySelector("[data-jl-model]")?.addEventListener("change", async e => {
          try {
            await P.request("POST", "/api/jetlink/models", { ref: e.target.value });
            P.toast("Saved big model selection");
          } catch (error) {
            P.fail(error, "Couldn't save big model");
          }
          P.refresh();
        });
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
        return () => {
          stopped = true;
          clearTimeout(timer);
        };
      }
    };
  }
});
})();
