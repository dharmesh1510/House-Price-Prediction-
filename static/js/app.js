const form = document.getElementById("predict-form");
const predictButton = document.getElementById("predict-btn");
const locationSelect = document.getElementById("location");
const areaInput = document.getElementById("area_sqft");
const bathroomsInput = document.getElementById("bathrooms");
const ageInput = document.getElementById("age");
const bhkInput = document.getElementById("bhk");
const parkingInput = document.getElementById("parking");
const furnishingInput = document.getElementById("furnishing");

const resultValue = document.getElementById("result-value");
const resultRange = document.getElementById("result-range");
const resultNote = document.getElementById("result-note");
const errorCard = document.getElementById("error-card");
const confidencePercent = document.getElementById("confidence-percent");
const confidenceFill = document.getElementById("confidence-fill");
const summaryLocation = document.getElementById("summary-location");
const summaryArea = document.getElementById("summary-area");
const summaryConfig = document.getElementById("summary-config");
const summaryFinish = document.getElementById("summary-finish");

function formatLakhs(value) {
  // Indian-format numbers are easier to read for local price presentation.
  return Number(value).toLocaleString("en-IN", {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  });
}

function showError(message) {
  // One visible error panel is better than silent failure.
  errorCard.textContent = message;
  errorCard.classList.remove("hidden");
}

function clearError() {
  // Clear old errors once new valid interaction starts.
  errorCard.classList.add("hidden");
  errorCard.textContent = "";
}

function setRangeVisual(input) {
  // Filling the range background gives stronger feedback than a default slider.
  const pct = ((input.value - input.min) / (input.max - input.min)) * 100;
  input.style.setProperty("--pct", `${pct}%`);
}

function updateRangeLabel(input, output, suffix = "") {
  // Range labels mirror the exact selected value.
  output.textContent = `${input.value}${suffix}`;
  setRangeVisual(input);
}

function syncLocationChips() {
  // Highlight the quick-pick chip only when it matches the selected dropdown value.
  document.querySelectorAll(".loc-b").forEach((chip) => {
    chip.classList.toggle("on", chip.dataset.location === locationSelect.value);
  });
}

function bindQuickLocationChips() {
  // Quick chips are shortcuts into the main select control to keep one source of truth.
  document.querySelectorAll(".loc-b").forEach((chip) => {
    chip.addEventListener("click", () => {
      locationSelect.value = chip.dataset.location;
      syncLocationChips();
      updateSummary();
      clearError();
    });
  });
}

function bindExclusiveButtons(groupSelector, hiddenInput) {
  // These button groups act like radio controls but keep the custom visual treatment.
  const group = document.querySelector(groupSelector);
  if (!group) {
    return;
  }

  group.querySelectorAll("button").forEach((button) => {
    button.addEventListener("click", () => {
      group.querySelectorAll("button").forEach((item) => item.classList.remove("on"));
      button.classList.add("on");
      hiddenInput.value = button.dataset.value;
      updateSummary();
      clearError();
    });
  });
}

function getConfidenceScore(note) {
  // Backend provides note bands, so map them to a simple score for the progress bar.
  if (note.toLowerCase().includes("high confidence")) {
    return 87;
  }
  if (note.toLowerCase().includes("medium confidence")) {
    return 68;
  }
  return 48;
}

function updateSummary() {
  // Keep the right-side summary live before and after prediction.
  summaryLocation.textContent = locationSelect.value;
  summaryArea.textContent = `${areaInput.value} sqft`;
  summaryConfig.textContent = `${bhkInput.value} BHK · ${bathroomsInput.value} Bath`;
  summaryFinish.textContent = `${furnishingInput.value} · ${parkingInput.value === "Yes" ? "Parking" : "No Parking"}`;
}

function updateResult(predictedLakhs, confidenceNote) {
  // Build a simple estimate range so the result card feels complete without inventing model internals.
  const score = getConfidenceScore(confidenceNote);
  const band = score >= 80 ? 0.06 : score >= 60 ? 0.09 : 0.13;
  const low = predictedLakhs * (1 - band);
  const high = predictedLakhs * (1 + band);
  const pricePerSqft = (predictedLakhs * 100000) / Number(areaInput.value);

  resultValue.innerHTML = `&#8377;${formatLakhs(predictedLakhs)}L`;
  resultRange.innerHTML = `Range: &#8377;${formatLakhs(low)}L - &#8377;${formatLakhs(high)}L · &#8377;${Math.round(pricePerSqft).toLocaleString("en-IN")}/sqft`;
  resultNote.textContent = confidenceNote;
  confidencePercent.textContent = `${score}%`;
  confidenceFill.style.width = `${score}%`;
  updateSummary();
}

function showSection(sectionName) {
  // Toggle visible sections explicitly so nav behaves like a real interface mode switch.
  const panels = document.querySelectorAll(".section-panel");
  const nav = document.querySelector(".nav");

  panels.forEach((panel) => {
    const isPredictPanel = sectionName === "predict" && panel.dataset.panel === "predict";
    const isActivePanel = panel.dataset.panel === sectionName;
    panel.classList.toggle("hidden-panel", !(isPredictPanel || isActivePanel));
  });

  document.querySelectorAll(".npill").forEach((pill) => {
    pill.classList.toggle("act", pill.dataset.section === sectionName);
  });

  const target = document.querySelector(`[data-panel="${sectionName}"]`);
  if (target) {
    const navOffset = nav ? nav.offsetHeight + 12 : 0;
    const top = target.getBoundingClientRect().top + window.scrollY - navOffset;
    window.scrollTo({ top, behavior: "smooth" });
  }
}

async function submitPrediction(event) {
  // Submit current form values to the Flask prediction API.
  event.preventDefault();
  clearError();

  const payload = {
    location: locationSelect.value,
    area_sqft: Number(areaInput.value),
    bhk: Number(bhkInput.value),
    bathrooms: Number(bathroomsInput.value),
    age: Number(ageInput.value),
    parking: parkingInput.value,
    furnishing: furnishingInput.value,
  };

  predictButton.disabled = true;
  predictButton.textContent = "Calculating...";

  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await response.json();

    if (!response.ok || !data.ok) {
      showError(data.error || "Prediction request failed.");
      return;
    }

    updateResult(data.predicted_lakhs, data.confidence_note);
  } catch (error) {
    showError(`Unable to connect to server: ${error.message}`);
  } finally {
    predictButton.disabled = false;
    predictButton.textContent = "Predict Price";
  }
}

function init() {
  // Initialize slider labels and selection states on first render.
  updateRangeLabel(areaInput, document.getElementById("area_sqft_value"), " sqft");
  updateRangeLabel(bathroomsInput, document.getElementById("bathrooms_value"));
  updateRangeLabel(ageInput, document.getElementById("age_value"), " yrs");

  areaInput.addEventListener("input", () => {
    updateRangeLabel(areaInput, document.getElementById("area_sqft_value"), " sqft");
    updateSummary();
    clearError();
  });
  bathroomsInput.addEventListener("input", () => {
    updateRangeLabel(bathroomsInput, document.getElementById("bathrooms_value"));
    updateSummary();
    clearError();
  });
  ageInput.addEventListener("input", () => {
    updateRangeLabel(ageInput, document.getElementById("age_value"), " yrs");
    clearError();
  });

  locationSelect.addEventListener("change", () => {
    syncLocationChips();
    updateSummary();
    clearError();
  });

  bindQuickLocationChips();
  bindExclusiveButtons("#bhk_group", bhkInput);
  bindExclusiveButtons("#furnishing_group", furnishingInput);
  bindExclusiveButtons("#parking_group", parkingInput);

  document.querySelectorAll(".npill").forEach((pill) => {
    pill.addEventListener("click", () => {
      showSection(pill.dataset.section);
    });
  });

  syncLocationChips();
  updateSummary();
  showSection("predict");
  form.addEventListener("submit", submitPrediction);
}

init();
