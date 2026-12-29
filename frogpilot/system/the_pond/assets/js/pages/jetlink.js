(() => {
"use strict";

const P = window.Pond;

const JETLINK_MODES = [
  [0, "Off", "Run local FrogPilot models only."],
  [1, "USB Computer", "Connect a Jetson, Apple Silicon Mac, Linux PC or Android device over USB 3 while parked."],
  [2, "iPhone / iPad", "Open the JetLink iOS app and connect over USB‑C while parked. The phone can reconnect onroad. Switching to it requires disengagement."],
  [3, "Mac USB shadow", "Local small model + Mapbox instructions · shadow only."]
];

const ALPAMAYO_MODES = [
  [0, "Off", "Camera streaming to the Mac is disabled. Enable while parked before the next drive."],
  [1, "Shadow / HUD", "Stream camera frames to the Mac and compare predictions. The primary model keeps control."],
  [2, "Longitudinal Assist", "Alpamayo can limit speed for red lights and stop signs. The primary model steers unless navigation handoff is enabled."],
  [3, "Full Trajectory Plan", "Blend the 6.4-second Alpamayo trajectory into the primary model’s plan."]
];

const ALPAMAYO_PRESETS = [
  ["A2", "A2 (Default)", "Async ANE + FastV 35%"],
  ["L4", "L4", "717 ms (1.39 Hz, lossless 0.520m, Mild FastV 55% + Async ANE)"],
  ["L2", "L2", "1001 ms (1.00 Hz, zero-pruning lossless 0.499m, Hybrid + Async ANE)"],
  ["L1", "L1", "1136 ms (0.88 Hz, strict BF16 lossless 0.519m, 10-step Expert)"]
];

const ALPAMAYO_LONG_MODES = [
  [0, "Chill + Alpamayo", "Normal/Chill radar ACC + Alpamayo speed ceiling for construction, blocked lanes, merges, ramps, turns, workers & Confirm-to-Go stops."],
  [1, "CEM + Alpamayo", "FrogPilot Conditional Experimental Mode with Alpamayo confirming hazards and vetoing phantom red-light stops."],
  [2, "Experimental", "Full Experimental longitudinal with Alpamayo speed/construction/EPS turn safety envelope."]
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

function field(key, title, choices, value) {
  const hint = choices.find(([id]) => id === value)?.[2];
  return `<div class="jl-field">
    <label for="${key}">${title}</label>
    <select class="select" id="${key}" data-${key} ${hint ? `aria-describedby="${key}-hint"` : ""}>
      ${choices.map(([id, name]) => `<option value="${id}" ${value === id ? "selected" : ""}>${P.esc(name)}</option>`).join("")}
    </select>
    ${hint ? `<p id="${key}-hint">${P.esc(hint)}</p>` : ""}
  </div>`;
}

function toggle(key, title, checked, hint) {
  return `<div class="jl-field">
    <label class="switch">
      <span>${title}</span>
      <input type="checkbox" data-${key} ${checked ? "checked" : ""} aria-describedby="${key}-hint">
      <span class="track"></span>
    </label>
    <p id="${key}-hint">${hint}</p>
  </div>`;
}

function modelPicker(catalog) {
  const models = catalog.models || [];
  const current = models.find(m => m.ref === catalog.selected);
  const name = catalog.unlisted || current?.name || "JetLink default";
  const size = current ? `<span class="jl-size">${Math.round(current.size / 1e6)} MB</span>` : "";
  return `<div class="jl-field">
    <label for="jl-model">External model ${size}</label>
    <div class="jl-picker">
      <span class="select" aria-hidden="true">${P.esc(name)}</span>
      <select id="jl-model" data-jl-model data-available="${Boolean(models.length)}" ${models.length ? "" : "disabled"}>
        ${catalog.unlisted ? `<option selected disabled>${P.esc(catalog.unlisted)} (outside catalog)</option>` : ""}
        <option value="">JetLink default${catalog.default ? " · " + P.esc(catalog.default) : ""}</option>
        ${models.map(m => `<option value="${P.esc(m.ref)}" ${m.ref === catalog.selected ? "selected" : ""}>${P.esc(m.name)} · ${Math.round(m.size / 1e6)} MB</option>`).join("")}
      </select>
    </div>
    ${catalog.error ? `<p>Couldn’t refresh the catalog. Only saved models are available.</p>` : ""}
  </div>`;
}

function showStatus(root, { jetlink: jl, alpamayo: al }) {
  const rt = al.runtime;
  const sup = al.supervisor;
  const power = jl.phone_power;
  const phone = jl.mode === 2;
  const external = phone || jl.mode === 1;
  const active = external && jl.runtime?.active;
  const role = { source: "Comma supplying power", sink: "Host supplying power", none: "No device" };
  const local = !external || ["ready", "retrying"].includes(jl.runtime?.state);
  const source = active ? jl.runtime.name || "External" : local ? "Local" :
    jl.runtime?.state === "joining" ? "Connecting" : jl.parked ? "Awaiting session" : "Unconfirmed";
  const rows = [
    ["Model source", source],
    jl.mode && ["USB port", ({ empty: "Empty", connected: "Connected", device: "Device detected" })[jl.port_state] || "Unknown"],
    external && jl.target && [jl.target === root.querySelector(".jl-picker span")?.textContent ? "Model status" : jl.target,
      jl.ready ? "Ready" : jl.downloaded ? "Awaiting host" : "Pending"],
    phone && ["USB power", role[power?.role] || "Unknown"],
    phone && ["Input limit", power?.draw_cut ? "0 mA at setup" : "Unverified"],
    external && (jl.runtime?.drops != null || jl.runtime?.lags != null) && ["Fallbacks", `${jl.runtime.drops ?? "–"} disconnect · ${jl.runtime.lags ?? "–"} lag`],
  ];
  const state = jl.mode === 3 ? "USB shadow" : !jl.mode ? "Off" : active ? "External active" :
    jl.runtime?.state === "ready" ? "Awaiting disengagement" : jl.phase || "Waiting";
  const transfer = external && jl.fetch;
  const message = external && jl.runtime?.state !== "ready" && jl.progress?.msg;
  root.querySelector("[data-jl-status]").innerHTML = `
    <div class="jl-state" data-live="${Boolean(active)}">${P.esc(state)}</div>
    <dl>${rows.filter(Boolean).map(([label, value]) => `<div><dt>${P.esc(label)}</dt><dd>${P.esc(value)}</dd></div>`).join("")}</dl>
    ${message ? `<p>${P.esc(message)}</p>` : ""}
    ${transfer ? `<p>Download · ${P.esc(transfer.state)}${transfer.total ? " · " + Math.floor(100 * transfer.got / transfer.total) + "%" : ""}</p>` : ""}
    ${jl.unavailable ? `<p class="jl-warning">${P.esc(jl.unavailable)}</p>` : ""}
    ${phone && power?.draw_cut === false ? '<p class="jl-warning">Leave the phone disconnected until the input limit is verified.</p>' : ""}`;

  const parked = jl.parked === true;
  root.querySelector("[data-jl-mode]").disabled = !parked;
  const picker = root.querySelector("[data-jl-model]");
  if (picker) picker.disabled = !parked || picker.dataset.available !== "true";
  const charge = root.querySelector("[data-jl-charge]");
  if (charge) charge.disabled = !parked && !charge.checked;
  const authority = root.querySelector("[data-al-mode]");
  if (authority) {
    for (const option of authority.options) option.disabled = !parked && Number(option.value) !== 0 && Number(option.value) !== al.mode;
  }
  root.querySelector("[data-jl-lock]").hidden = parked;
  const supLine = sup && sup.active
    ? `<br><b>Supervisor:</b> ${P.esc(sup.scene_label || "CLEAR")}` +
      (sup.v_ceiling_mph != null ? ` · Ceiling: ${P.esc(String(sup.v_ceiling_mph))} mph` : "") +
      (sup.lane_change_recommendation && sup.lane_change_recommendation !== "none" ? ` · Advisory: ${P.esc(sup.lane_change_recommendation)}` : "") +
      (sup.confirm_to_go_holding ? ` · <b>HOLDING (Tap Gas/RES)</b>` : "")
    : "";
  const alStatus = rt
    ? `${P.esc(al.mode_name)} · ${P.esc(rt.preset || al.preset)}` +
      (Number.isInteger(rt.frames) ? ` · ${rt.frames} predictions` : "") +
      (rt.latency_ms ? ` · ${P.esc(String(rt.latency_ms))} ms` : "") +
      (rt.ade_3s_m != null ? ` · ADE@3s vs primary: ${P.esc(String(rt.ade_3s_m))} m` : "") +
      (rt.nav_text ? `<br>Navigation: ${P.esc(rt.nav_text)}` : "") +
      supLine +
      (rt.cot_text ? `<br><span class="mono">CoT: ${P.esc(rt.cot_text)}</span>` : "") +
      (rt.error ? `<br><span class="mono">Last error: ${P.esc(rt.error)}</span>` : "")
    : jl.mode === 3 ? "Waiting for Jetlink Alpamayo on the Mac." : "Waiting for Alpamayo.";

  root.querySelector("[data-al-status]").innerHTML = `<div class="jl-state" data-live="${Boolean(rt?.connected)}">${!al.mode ? "Off" : rt?.connected ? "Connected" : rt?.warming ? "Loading" : "Waiting"}</div>${al.mode ? `<p>${alStatus}</p>` : ""}`;
}

let settingsOpen = false;

P.page("jetlink", {
  title: "JetLink & Alpamayo",
  async render() {
    const data = await P.get("/api/jetlink");
    const usb = data.jetlink?.mode === 3;
    const catalog = usb || !data.jetlink?.mode ? {} : await P.get("/api/jetlink/models").catch(() => ({ error: "Catalog unavailable" }));
    const jl = data.jetlink || {};
    const al = data.alpamayo || {};
    return {
      body: `
      <div class="jl-page">
        <div class="notice" data-jl-lock hidden>${P.ic("lock")}<span>Park and turn off the ignition to change USB mode, select a model or start charging.</span></div>
        <section class="panel panel-pad">
          <h2>${P.ic("link")}JetLink</h2>
          <div data-jl-status class="jl-status"></div>
          ${field("jl-mode", "Connection", JETLINK_MODES, jl.mode)}
          ${jl.mode === 1 || jl.mode === 2 ? modelPicker(catalog) : ""}
          ${jl.mode === 2 ? toggle("jl-charge", "Charge iPhone or iPad", jl.charge_phone,
            "Connect while parked. Charging can continue onroad. If the comma restarts, disconnect while parked and leave JetLink off.") : ""}
          ${usb ? `<p>Open JetLink Alpamayo on the Mac and connect a USB data cable while parked. Start a route in FrogPilot to share Mapbox maneuvers.</p>` : ""}
        </section>
        <section class="panel panel-pad">
          <h2>${P.ic("models")}Alpamayo</h2>
          <div data-al-status class="jl-status"></div>
          ${usb ? "<p>USB shadow only. The local model controls steering and speed. Set Connection to Off to stop streaming.</p>" :
            field("al-mode", "Authority", ALPAMAYO_MODES, al.mode)}
          ${usb ? field("al-preset", "Speed and accuracy", ALPAMAYO_PRESETS, al.preset) : `
            <details class="jl-settings" ${al.mode || settingsOpen ? "open" : ""}>
              <summary>Mac and driving settings ${P.ic("down")}</summary>
              ${!al.mode ? "<p>These settings are inactive while Alpamayo is off.</p>" : ""}
              ${field("al-preset", "Speed and accuracy", ALPAMAYO_PRESETS, al.preset)}
              <div class="jl-field">
                <label for="al-host">Mac server address</label>
                <div class="jl-host">
                  <input class="input" id="al-host" type="text" data-al-host value="${P.esc(al.host)}" placeholder="host:port" autocapitalize="off" spellcheck="false" maxlength="128">
                  <button class="btn btn-quiet btn-small" data-al-save-host>Save</button>
                  <button class="btn btn-quiet btn-small" data-al-ping>Test</button>
                </div>
              </div>
              ${field("al-long-mode", "Longitudinal strategy", ALPAMAYO_LONG_MODES, al.long_mode || 0)}
              ${toggle("al-confirm-go", "Require Gas or RES to resume", al.confirm_go,
                "Applies to stops without a lead vehicle. When off, a green light can trigger automatic restart. Blocked lanes and disconnects still hold.")}
              ${toggle("al-nav-turn-lat", "Navigation turn handoff", al.nav_turn_lat === true,
                "Experimental ES 350 steering assist during navigation turns up to 30 mph. Limits are 220° of wheel angle and 76°/s.")}
            </details>`}
        </section>
      </div>`,
      mount: root => {
        const settings = root.querySelector(".jl-settings");
        settings?.addEventListener("toggle", () => { settingsOpen = settings.open; });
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
          e.target.disabled = true;
          try {
            await P.request("POST", "/api/jetlink/models", { ref: e.target.value });
            P.toast("Saved big model selection");
          } catch (error) {
            P.fail(error, "Couldn't save big model");
          }
          P.refresh();
        });
        root.querySelector("[data-jl-mode]")?.addEventListener("change", e => {
          savePatch({ jetlink_mode: Number(e.target.value) }, "Saved connection mode");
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
          const val = root.querySelector("[data-al-host]")?.value.trim() || "";
          savePatch({ alpamayo_host: val }, "Saved Alpamayo server address");
        });
        root.querySelector("[data-al-ping]")?.addEventListener("click", async () => {
          if (root.querySelector("[data-al-host]").value.trim() !== al.host) {
            P.toast("Save the address before testing it.");
            return;
          }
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
