const stages = {
  egg: [
    "The egg",
    "An embryo develops inside the egg. When the egg hatches, a small larva emerges and begins feeding."
  ],
  larva: [
    "The silk-spinning larva",
    "The silkworm eats mulberry leaves and grows through a series of stages called instars. At the end of larval growth, it stops feeding and spins its cocoon."
  ],
  pupa: [
    "The pupa inside the cocoon",
    "Within the silk shell, the larva becomes a pupa. Its body reorganizes as the adult moth develops."
  ],
  moth: [
    "The adult silk moth",
    "The adult moth emerges and reproduces. Eggs laid by the female begin the next generation."
  ]
};

function connectButtons(selector, render) {
  const buttons = [...document.querySelectorAll(selector)];
  for (const button of buttons) {
    button.addEventListener("click", () => {
      for (const option of buttons) {
        option.setAttribute("aria-pressed", String(option === button));
      }
      render(button);
    });
  }
}

connectButtons("[data-stage]", (button) => {
  const [title, description] = stages[button.dataset.stage];
  document.querySelector("#stage-title").textContent = title;
  document.querySelector("#stage-description").textContent = description;
  const adult = button.dataset.stage === "moth";
  document.querySelector(".specimen").classList.toggle("show-moth", adult);
  document.querySelector("#specimen-caption").textContent = adult
    ? "Adult silk moth · Illustration" : "Silkworm cocoon · Illustration";
});

function showValue(selector, value, unit) {
  const label = document.createElement("span");
  label.textContent = unit;
  document.querySelector(selector).replaceChildren(value, label);
}

connectButtons("[data-scenario]", (button) => {
  const scenario = SERICULT_SCENARIOS[button.dataset.scenario];
  const { temperature, humidity, leaf_quality, larval_density } = scenario.inputs;
  const { cocoon_weight, shell_ratio, filament_length } = scenario.predictions;
  document.querySelector("#scenario-settings").textContent =
    `${temperature} °C · ${humidity}% RH · Leaf quality ${leaf_quality}/10 · Density ${larval_density}/10`;
  showValue("#demo-weight", cocoon_weight.toFixed(2) + " ", "g");
  showValue("#demo-shell", (shell_ratio * 100).toFixed(1), "%");
  showValue("#demo-filament", filament_length.toFixed(0) + " ", "m");
  document.querySelector("#scenario-note").textContent = scenario.note;
  for (const link of document.querySelectorAll("[data-scenario-link]")) {
    const destination = new URL(link.href);
    destination.searchParams.set("scenario", button.dataset.scenario);
    link.href = destination.href;
  }
  for (const row of document.querySelectorAll("[data-comparison]")) {
    row.toggleAttribute("data-selected", row.dataset.comparison === button.dataset.scenario);
  }
});

const comparison = document.querySelector(".weight-comparison");
const weightScale = Math.ceil(Math.max(...Object.values(SERICULT_SCENARIOS)
  .map(scenario => scenario.predictions.cocoon_weight)));
for (const button of document.querySelectorAll("[data-scenario]")) {
  const key = button.dataset.scenario;
  const weight = SERICULT_SCENARIOS[key].predictions.cocoon_weight;
  const row = document.createElement("li");
  const name = document.createElement("span");
  const value = document.createElement("span");
  row.dataset.comparison = key;
  row.style.setProperty("--weight", (weight / weightScale * 100) + "%");
  row.toggleAttribute("data-selected", button.getAttribute("aria-pressed") === "true");
  name.textContent = button.textContent;
  value.textContent = weight.toFixed(2) + " g";
  row.append(name, value);
  comparison.querySelector("ul").append(row);
}
comparison.hidden = false;

const masthead = document.querySelector(".masthead");
const menu = document.querySelector("#main-navigation");
const menuToggle = document.querySelector(".menu-toggle");
function setMenu(open) {
  menu.classList.toggle("is-open", open);
  menuToggle.setAttribute("aria-expanded", String(open));
}
masthead.classList.add("has-menu");
menuToggle.hidden = false;
menuToggle.addEventListener("click", () => setMenu(!menu.classList.contains("is-open")));
document.addEventListener("click", event => {
  if (!menuToggle.contains(event.target)) setMenu(false);
});
document.addEventListener("keydown", event => {
  if (event.key === "Escape" && menu.classList.contains("is-open")) {
    setMenu(false);
    menuToggle.focus();
  }
});
matchMedia("(max-width: 700px)").addEventListener("change", () => setMenu(false));
function updateHeader() { masthead.classList.toggle("is-scrolled", scrollY > 64); }
window.addEventListener("scroll", updateHeader, {passive: true});
updateHeader();

if ("IntersectionObserver" in window) {
  const reveals = new IntersectionObserver(entries => {
    for (const entry of entries) {
      if (!entry.isIntersecting) continue;
      entry.target.classList.add("is-entering");
      reveals.unobserve(entry.target);
    }
  }, {threshold: .10});
  for (const group of document.querySelectorAll(".fact-row, .eras, .model-flow")) {
    Array.from(group.children).forEach((card, i) => {
      card.style.setProperty("--reveal-delay", (i * .065) + "s");
      reveals.observe(card);
    });
  }
  document.querySelectorAll(".intro-grid, .console-window, .split-heading, .specimen, .closing-card")
    .forEach(element => reveals.observe(element));
}
