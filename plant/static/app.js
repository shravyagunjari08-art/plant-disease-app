const $ = (id) => document.getElementById(id);
const form = $("upload-form");
const live = $("live");
const errorBox = $("error");
const HISTORY_KEY = "leaf-check-history";
let current = null;

function percent(p) {
  return (p * 100).toFixed(1) + "%";
}

function showError(message) {
  errorBox.textContent = message;
  errorBox.hidden = false;
  live.hidden = true;
  form.hidden = false;
}

function validFile(file) {
  const okType = /\.(jpe?g|png)$/i.test(file.name) || ["image/jpeg", "image/png"].includes(file.type);
  if (!okType) return file.name + " isn't a JPG or PNG photo. Choose a photo of a leaf.";
  if (file.size > MAX_MB * 1024 * 1024) return file.name + " is larger than " + MAX_MB + " MB. Use a smaller photo.";
  return null;
}

function showView(which) {
  $("preview").src = which === "heatmap" ? current.heatmap : current.photo;
  $("show-photo").classList.toggle("active", which !== "heatmap");
  $("show-heatmap").classList.toggle("active", which === "heatmap");
  $("heatmap-note").textContent = "Brighter red and yellow areas influenced the answer most.";
  $("heatmap-note").hidden = which !== "heatmap";
}

function showResult(result, photoUrl) {
  current = { heatmap: result.heatmap, photo: photoUrl };
  const best = result.top[0];

  $("best-label").textContent = result.crop ? "Most likely (" + result.crop + " only)" : "Most likely";
  $("best").textContent = best.name;
  $("confidence").textContent = percent(best.probability);

  $("warning").hidden = result.confident;
  $("warning").textContent = "The model isn't confident about this photo (below " +
    Math.round(result.threshold * 100) + "%). Try a closer photo of a single leaf in good light, or ask an expert.";

  $("quality").hidden = result.quality.length === 0;
  $("quality").textContent = "Photo check: " + result.quality.join(" ");

  $("crop-note").hidden = !result.unfiltered_top;
  if (result.unfiltered_top) {
    $("crop-note").textContent = "Without the crop filter, the model's top guess was " +
      result.unfiltered_top.name + " (" + percent(result.unfiltered_top.probability) + "). Check you picked the right crop.";
  }

  const urgencyText = { high: "Act today", medium: "Act this week", low: "Keep watching" };
  $("urgency").hidden = !result.info.urgency;
  $("urgency").textContent = urgencyText[result.info.urgency] || "";
  $("urgency").className = "badge " + (result.info.urgency || "");

  $("spread-label").hidden = !result.info.spreads_to;
  $("info-spread").hidden = !result.info.spreads_to;
  $("info-spread").textContent = result.info.spreads_to || "";

  $("treatment-withheld").hidden = result.show_treatment;
  $("treatment-body").hidden = !result.show_treatment;
  fillList("t-cultural", result.info.cultural);
  fillList("t-organic", result.info.organic);
  fillList("t-chemical", result.info.chemical);

  $("feedback-thanks").hidden = true;
  current.summary = summaryText(result);

  $("info-type").textContent = result.info.type;
  $("info-about").textContent = result.info.about;
  $("info-signs").textContent = result.info.signs;
  $("info-todo").textContent = result.info.what_to_do;

  const list = $("top");
  list.innerHTML = "";
  for (const item of result.top) {
    const li = document.createElement("li");
    const name = document.createElement("span");
    name.textContent = item.name;
    const pct = document.createElement("span");
    pct.className = "pct";
    pct.textContent = percent(item.probability);
    const bar = document.createElement("span");
    bar.className = "bar";
    const fill = document.createElement("span");
    fill.style.width = percent(item.probability);
    bar.appendChild(fill);
    li.append(name, pct, bar);
    list.appendChild(li);
  }

  $("timing").textContent = "Prediction took " + result.elapsed_ms + " ms on this computer.";
  $("view-toggle").hidden = !result.heatmap;
  showView("photo");
  if (!result.heatmap) {
    $("heatmap-note").textContent = "No clear focus area could be shown for this photo.";
    $("heatmap-note").hidden = false;
  }
  $("status").hidden = true;
  $("answer").hidden = false;
  $("again").hidden = false;
  $("print").hidden = false;
  $("speak").hidden = !("speechSynthesis" in window);
  $("share").hidden = false;
}

function fillList(id, items) {
  const list = $(id);
  list.innerHTML = "";
  for (const text of items || []) {
    const li = document.createElement("li");
    li.textContent = text;
    list.appendChild(li);
  }
  $(id + "-box").hidden = !items || items.length === 0;
}

function summaryText(result) {
  const best = result.top[0];
  let text = "Leaf check result: " + best.name + ", " + percent(best.probability) + " confidence.";
  if (!result.confident) text += " The model is not confident about this photo.";
  text += " " + result.info.about + " What to do: " + result.info.what_to_do;
  return text + " This is not a diagnosis; check with an agricultural adviser.";
}

async function checkFiles(files) {
  files = Array.from(files || []);
  if (files.length === 0) return;
  errorBox.hidden = true;

  const problems = files.map(validFile).filter(Boolean);
  files = files.filter((f) => !validFile(f));
  if (files.length === 0) {
    showError(problems.join(" "));
    return;
  }

  form.hidden = true;
  live.hidden = false;
  $("answer").hidden = true;
  $("again").hidden = true;
  $("print").hidden = true;
  $("speak").hidden = true;
  $("share").hidden = true;
  $("view-toggle").hidden = true;
  $("heatmap-note").hidden = true;

  for (let i = 0; i < files.length; i++) {
    const file = files[i];
    const photoUrl = URL.createObjectURL(file);
    $("preview").src = photoUrl;
    $("status").hidden = false;
    $("status").textContent = files.length > 1 ? "Checking photo " + (i + 1) + " of " + files.length + "…" : "Checking…";

    const data = new FormData();
    data.append("image", file, file.name || "photo.jpg");
    data.append("crop", $("crop").value);
    try {
      const response = await fetch("/api/predict", { method: "POST", body: data });
      const result = await response.json();
      if (!response.ok) {
        problems.push(file.name + ": " + (result.error || "something went wrong."));
        continue;
      }
      showResult(result, photoUrl);
      await addToHistory(file, result);
    } catch (err) {
      showError("Couldn't reach the app. Check it is still running, then try again.");
      return;
    }
  }

  if (problems.length) {
    errorBox.textContent = problems.join(" ");
    errorBox.hidden = false;
  }
  if (!current) {
    showError(problems.join(" "));
  }
}

/* ---------- history (stored only in this browser) ---------- */

function loadHistory() {
  try {
    return JSON.parse(localStorage.getItem(HISTORY_KEY)) || [];
  } catch (err) {
    return [];
  }
}

function saveHistory(items) {
  try {
    localStorage.setItem(HISTORY_KEY, JSON.stringify(items.slice(0, 20)));
  } catch (err) {
    /* storage full or blocked: history just won't be kept */
  }
}

function makeThumbnail(file) {
  return new Promise((resolve) => {
    const img = new Image();
    img.onload = () => {
      const canvas = document.createElement("canvas");
      const scale = 96 / Math.max(img.width, img.height);
      canvas.width = Math.round(img.width * scale);
      canvas.height = Math.round(img.height * scale);
      canvas.getContext("2d").drawImage(img, 0, 0, canvas.width, canvas.height);
      resolve(canvas.toDataURL("image/jpeg", 0.7));
    };
    img.onerror = () => resolve("");
    img.src = URL.createObjectURL(file);
  });
}

async function addToHistory(file, result) {
  const items = loadHistory();
  items.unshift({
    time: new Date().toLocaleString(),
    file: file.name,
    crop: result.crop || "all",
    result: result.top[0].name,
    confidence: percent(result.top[0].probability),
    confident: result.confident,
    feedback: "",
    thumb: await makeThumbnail(file),
  });
  saveHistory(items);
  renderHistory();
}

function renderHistory() {
  const items = loadHistory();
  $("history").hidden = items.length === 0;
  const list = $("history-list");
  list.innerHTML = "";
  for (const item of items) {
    const li = document.createElement("li");
    if (item.thumb) {
      const img = document.createElement("img");
      img.src = item.thumb;
      img.alt = "";
      li.appendChild(img);
    }
    const text = document.createElement("div");
    const title = document.createElement("strong");
    const marks = { yes: " ✓ correct", no: " ✗ wrong" };
    title.textContent = item.result + " · " + item.confidence + (item.confident ? "" : " (not confident)") + (marks[item.feedback] || "");
    const meta = document.createElement("span");
    meta.textContent = item.time + " · " + item.file;
    text.append(title, meta);
    li.appendChild(text);
    list.appendChild(li);
  }
}

function downloadHistory() {
  const rows = [["time", "file", "crop", "result", "confidence", "confident", "user_says_correct"]];
  for (const item of loadHistory()) {
    rows.push([item.time, item.file, item.crop, item.result, item.confidence, item.confident, item.feedback || ""]);
  }
  const csv = rows.map((r) => r.map((v) => '"' + String(v).replace(/"/g, '""') + '"').join(",")).join("\n");
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
  link.download = "leaf-checks.csv";
  link.click();
}

/* ---------- events ---------- */

$("image").addEventListener("change", (e) => checkFiles(e.target.files));
$("camera").addEventListener("change", (e) => checkFiles(e.target.files));

const dropZone = $("drop-zone");
dropZone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropZone.classList.add("dragging");
});
dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragging"));
dropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropZone.classList.remove("dragging");
  checkFiles(e.dataTransfer.files);
});

$("show-photo").addEventListener("click", () => showView("photo"));
$("show-heatmap").addEventListener("click", () => showView("heatmap"));
$("print").addEventListener("click", () => window.print());
$("again").addEventListener("click", () => {
  live.hidden = true;
  form.hidden = false;
  errorBox.hidden = true;
  current = null;
  $("image").value = "";
  $("camera").value = "";
});
$("download-history").addEventListener("click", downloadHistory);
$("clear-history").addEventListener("click", () => {
  saveHistory([]);
  renderHistory();
});

function saveFeedback(answer) {
  const items = loadHistory();
  if (items.length === 0) return;
  items[0].feedback = answer;
  saveHistory(items);
  renderHistory();
  $("feedback-thanks").hidden = false;
}

$("feedback-yes").addEventListener("click", () => saveFeedback("yes"));
$("feedback-no").addEventListener("click", () => saveFeedback("no"));

$("speak").addEventListener("click", () => {
  window.speechSynthesis.cancel();
  window.speechSynthesis.speak(new SpeechSynthesisUtterance(current.summary));
});

$("share").addEventListener("click", async () => {
  if (navigator.share) {
    try {
      await navigator.share({ title: "Leaf check result", text: current.summary });
    } catch (err) {
      /* user closed the share sheet */
    }
    return;
  }
  try {
    await navigator.clipboard.writeText(current.summary);
    $("share").textContent = "Copied!";
  } catch (err) {
    window.prompt("Copy this result:", current.summary);
  }
  setTimeout(() => ($("share").textContent = "Share result"), 2000);
});

renderHistory();
