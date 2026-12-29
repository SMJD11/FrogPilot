(() => {
"use strict";

const P = window.Pond;

const JETLINK_MODES = [
  [0, "Off", "Run local FrogPilot models only."],
  [1, "USB Computer", "Connect a Jetson, Apple Silicon Mac, Linux PC or Android device over USB 3 while parked."],
  [2, "iPhone / iPad", "Open the JetLink iOS app and connect over USB‑C while parked. The phone can reconnect onroad. Switching to it requires disengagement."]
];

async function savePatch(patch, okMsg) {
  try {
    await P.request("POST", "/api/jetlink", patch);
    P.toast(okMsg);
    P.refresh();
  } catch (error) {
    P.fail(error, "Couldn't save JetLink setting");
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

function showStatus(root, { jetlink: jl }) {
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
  const state = !jl.mode ? "Off" : active ? "External active" :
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
  root.querySelector("[data-jl-lock]").hidden = parked;
}

P.page("jetlink", {
  title: "JetLink",
  async render() {
    const data = await P.get("/api/jetlink");
    const catalog = !data.jetlink?.mode ? {} : await P.get("/api/jetlink/models").catch(() => ({ error: "Catalog unavailable" }));
    const jl = data.jetlink || {};
    return {
      body: `
      <div class="jl-page">
        <div class="notice" data-jl-lock hidden>${P.ic("lock")}<span>Park and turn off the ignition to change USB mode, select a model or start charging.</span></div>
        <section class="panel panel-pad">
          <div data-jl-status class="jl-status"></div>
          ${field("jl-mode", "Connection", JETLINK_MODES, jl.mode)}
          ${jl.mode === 1 || jl.mode === 2 ? modelPicker(catalog) : ""}
          ${jl.mode === 2 ? toggle("jl-charge", "Charge iPhone or iPad", jl.charge_phone,
            "Connect while parked. Charging can continue onroad. If the comma restarts, disconnect while parked and leave JetLink off.") : ""}
        </section>
      </div>`,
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
        return () => {
          stopped = true;
          clearTimeout(timer);
        };
      }
    };
  }
});
})();
