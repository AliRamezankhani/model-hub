/* The test form is built from the model's input_schema,
   so a new model needs no new HTML. */

function el(tag, attrs = {}, ...children) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") n.className = v;
    else if (v !== undefined && v !== null && v !== false) n.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children) n.append(c);
  return n;
}

function initPredictForm(modelId, schema) {
  const form = document.getElementById("predict-form");
  const out = document.getElementById("result");

  if (schema.type === "text") {
    form.append(el("label", {}, "Input text", el("textarea", {name: "text", rows: 4, required: true})));
  } else {
    for (const f of schema.fields) {
      let input;
      if (f.type === "bool") {
        input = el("input", {type: "checkbox", name: f.name, checked: f.default === true});
      } else if (f.type === "str" && f.choices?.length) {
        // Dropdown for categorical fields
        input = el("select", {name: f.name, required: true},
          ...f.choices.map(c => el("option", {value: c, selected: c === f.default}, c)));
      } else if (f.type === "str") {
        input = el("input", {type: "text", name: f.name, value: f.default ?? "", required: true});
      } else {
        input = el("input", {
          type: "number", name: f.name, required: true,
          step: f.type === "int" ? "1" : "any",
          min: f.min, max: f.max, value: f.default,
        });
      }
      form.append(el("label", {}, f.label || f.name, input));
    }
  }
  form.append(el("button", {type: "submit", class: "btn"}, "Run"));

  form.addEventListener("submit", async (e) => {
    e.preventDefault();

    // Collect form values, converting numbers and checkboxes to proper JSON types
    const inputs = {};
    for (const field of form.elements) {
      if (!field.name) continue;
      if (field.type === "checkbox") inputs[field.name] = field.checked;
      else if (field.type === "number") inputs[field.name] = field.value === "" ? null : Number(field.value);
      else inputs[field.name] = field.value;
    }

    out.hidden = false;
    out.className = "result";
    out.textContent = "Running…";
    try {
      const r = await fetch(`/api/models/${encodeURIComponent(modelId)}/predict`, {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({inputs}),
      });
      const data = await r.json();
      if (!r.ok) throw new Error(typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail));
      renderResult(out, data);
    } catch (err) {
      out.className = "result error";
      out.textContent = err.message;
    }
  });
}

function renderResult(out, data) {
  out.replaceChildren();
  out.append(el("div", {class: "pred"}, "Prediction: ", el("strong", {}, String(data.predictions[0]))));

  // Per-class probabilities, highest first
  const probs = data.probabilities?.[0];
  if (probs) {
    const list = el("div", {class: "bars"});
    for (const [k, v] of Object.entries(probs).sort((a, b) => b[1] - a[1])) {
      list.append(el("div", {class: "bar-row"},
        el("span", {class: "bar-label"}, k),
        el("div", {class: "bar"}, el("div", {class: "bar-fill", style: `width:${(v * 100).toFixed(1)}%`})),
        el("span", {class: "bar-val"}, (v * 100).toFixed(1) + "%")));
    }
    out.append(list);
  }
}

async function loadPreview(datasetId, container, rows) {
  try {
    const r = await fetch(`/api/datasets/${encodeURIComponent(datasetId)}/preview?rows=${rows}`);
    if (!r.ok) throw new Error("Failed to load preview");
    const d = await r.json();
    const thead = el("thead", {}, el("tr", {}, ...d.columns.map(c => el("th", {}, c))));
    const tbody = el("tbody", {}, ...d.rows.map(row =>
      el("tr", {}, ...row.map(v => el("td", {}, v === null ? "" : String(v))))));
    container.replaceChildren(el("table", {}, thead, tbody));
  } catch (err) {
    container.textContent = err.message;
  }
}
