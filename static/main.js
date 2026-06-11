document
  .getElementById("predict-form")
  .addEventListener("submit", async (e) => {
    e.preventDefault();

    const form = new FormData(e.target);
    const payload = Object.fromEntries(form.entries());

    const res = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();

    if (!res.ok) {
      document.getElementById("error-msg").textContent = data.error;
      document.getElementById("error").style.display = "block";
      document.getElementById("result").style.display = "none";
      return;
    }

    document.getElementById("error").style.display = "none";
    document.getElementById("fwi-value").textContent = data.fwi.toFixed(1);
    document.getElementById("risk-badge").textContent = data.risk_level;
    document.getElementById("risk-badge").className =
      "badge " + data.risk_level.replace(" ", "-");
    document.getElementById("model-used").textContent = data.model;

    // Scale meter: FWI typically 0–50, cap at 50
    const pct = Math.min((data.fwi / 50) * 100, 100).toFixed(0);
    document.getElementById("meter").style.width = pct + "%";

    document.getElementById("result").style.display = "block";
  });
