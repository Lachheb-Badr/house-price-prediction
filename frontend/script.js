/* ── State ──────────────────────────────────────────────────── */
let currentStep = 1;
const TOTAL_STEPS = 4;

/* ── DOM refs ───────────────────────────────────────────────── */
const form        = document.getElementById("prediction-form");
const resultBox   = document.getElementById("result");
const resultPrice = document.getElementById("result-price");
const errorBox    = document.getElementById("error-box");
const progressFill= document.getElementById("progress-fill");
const progressLbl = document.getElementById("progress-label");
const resetBtn    = document.getElementById("result-reset");

/* ── Step navigation ────────────────────────────────────────── */
function goToStep(n) {
  // Hide current, show next
  document.querySelector(`.step-panel[data-panel="${currentStep}"]`).classList.remove("active");
  document.querySelector(`.step-panel[data-panel="${n}"]`).classList.add("active");

  // Sidebar steps
  document.querySelectorAll(".step").forEach(el => {
    const s = parseInt(el.dataset.step);
    el.classList.remove("active", "done");
    if (s === n) el.classList.add("active");
    if (s < n)   el.classList.add("done");
  });

  // Progress bar
  progressFill.style.width = `${(n / TOTAL_STEPS) * 100}%`;
  progressLbl.textContent  = `Step ${n} of ${TOTAL_STEPS}`;

  currentStep = n;
  window.scrollTo({ top: 0, behavior: "smooth" });
}

// Wire next/back buttons
document.querySelectorAll(".btn-next").forEach(btn => {
  btn.addEventListener("click", () => goToStep(parseInt(btn.dataset.next)));
});
document.querySelectorAll(".btn-back").forEach(btn => {
  btn.addEventListener("click", () => goToStep(parseInt(btn.dataset.prev)));
});

/* ── Steppers ───────────────────────────────────────────────── */
document.querySelectorAll(".stepper-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    const input = document.getElementById(btn.dataset.target);
    const dir   = parseFloat(btn.dataset.dir);
    const min   = parseFloat(input.min ?? -Infinity);
    const max   = parseFloat(input.max ??  Infinity);
    const step  = parseFloat(input.step || 1);
    const val   = parseFloat(input.value || 0);
    input.value = Math.min(max, Math.max(min, val + dir));
  });
});

/* ── Pill groups ────────────────────────────────────────────── */
document.querySelectorAll(".pill-group").forEach(group => {
  const hidden = group.parentElement.querySelector(`input[name="${group.dataset.name}"]`);
  group.querySelectorAll(".pill").forEach(pill => {
    pill.addEventListener("click", () => {
      group.querySelectorAll(".pill").forEach(p => p.classList.remove("active"));
      pill.classList.add("active");
      if (hidden) hidden.value = pill.dataset.value;
    });
  });
});

/* ── Grade slider ───────────────────────────────────────────── */
const gradeRange  = document.getElementById("grade-range");
const gradeOut    = document.getElementById("grade-out");
const gradeHidden = document.getElementById("grade-hidden");

if (gradeRange) {
  gradeRange.addEventListener("input", () => {
    gradeOut.textContent   = gradeRange.value;
    gradeHidden.value      = gradeRange.value;
  });
}

/* ── Waterfront toggle ──────────────────────────────────────── */
const waterfrontToggle = document.getElementById("waterfront-toggle");
const waterfrontHidden = document.getElementById("waterfront-hidden");
const waterfrontLabel  = document.getElementById("waterfront-label");

if (waterfrontToggle) {
  waterfrontToggle.addEventListener("change", () => {
    const checked = waterfrontToggle.checked;
    waterfrontHidden.value  = checked ? "1" : "0";
    waterfrontLabel.textContent = checked ? "Waterfront property" : "No waterfront";
  });
}

/* ── Renovation toggle ──────────────────────────────────────── */
const renovatedToggle = document.getElementById("renovated-toggle");
const renovatedHidden = document.getElementById("renovated-hidden");
const renovatedLabel  = document.getElementById("renovated-label");
const renovationYearsGroup = document.getElementById("renovation-years-group");

if (renovatedToggle) {
  renovatedToggle.addEventListener("change", () => {
    const checked = renovatedToggle.checked;
    renovatedHidden.value       = checked ? "1" : "0";
    renovatedLabel.textContent  = checked ? "Renovated" : "Not renovated";
    renovationYearsGroup.style.display = checked ? "flex" : "none";
  });
}

/* ── Month grid ─────────────────────────────────────────────── */
const monthHidden = document.getElementById("month-hidden");

document.querySelectorAll(".month-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".month-btn").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    monthHidden.value = btn.dataset.value;
  });
});

/* ── Collect form data ──────────────────────────────────────── */
function collectFormData() {
  const data = {};
  const fd = new FormData(form);

  // Collect all named fields (last value wins for duplicates like grade)
  for (const [key, val] of fd.entries()) {
    if (val === "" || val === null) {
      data[key] = null;
    } else if (!isNaN(val)) {
      data[key] = Number(val);
    } else {
      data[key] = val;
    }
  }

  // grade: use hidden field value (slider)
  const gradeH = document.getElementById("grade-hidden");
  if (gradeH) data["grade"] = Number(gradeH.value);

  // years_since_renovation: null if not renovated or empty
  if (data["is_renovated"] === 0) {
    data["years_since_renovation"] = null;
  }

  return data;
}

/* ── Form submit ────────────────────────────────────────────── */
form.addEventListener("submit", async (e) => {
  e.preventDefault();
  errorBox.classList.add("hidden");

  const submitBtn = form.querySelector(".btn-submit");
  submitBtn.classList.add("loading");

  const data = collectFormData();

  try {
    const response = await fetch("http://127.0.0.1:8000/predict", {
      method:  "POST",
      headers: { "Content-Type": "application/json" },
      body:    JSON.stringify(data),
    });

    if (!response.ok) throw new Error(`HTTP ${response.status}`);

    const result     = await response.json();
    const finalPrice = Math.round(result.predicted_price);

    submitBtn.classList.remove("loading");

    // Show result
    resultBox.classList.remove("hidden");
    resultPrice.textContent = "$0";
    animateCountUp(resultPrice, finalPrice, 1400);

  } catch (err) {
    console.error(err);
    submitBtn.classList.remove("loading");
    errorBox.classList.remove("hidden");
    setTimeout(() => errorBox.classList.add("hidden"), 5000);
  }
});

/* ── Reset ──────────────────────────────────────────────────── */
resetBtn.addEventListener("click", () => {
  resultBox.classList.add("hidden");
  form.reset();
  goToStep(1);
});

/* ── Count-up animation ─────────────────────────────────────── */
function animateCountUp(el, target, duration) {
  const startTime = performance.now();

  // Easing: ease-out cubic
  function ease(t) { return 1 - Math.pow(1 - t, 3); }

  function update(now) {
    const progress = Math.min((now - startTime) / duration, 1);
    const value    = Math.floor(ease(progress) * target);
    el.textContent = `$${value.toLocaleString()}`;
    if (progress < 1) requestAnimationFrame(update);
    else el.textContent = `$${target.toLocaleString()}`;
  }

  requestAnimationFrame(update);
}
