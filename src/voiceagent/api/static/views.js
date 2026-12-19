import { chart, figure } from "/charts.js";
import { make } from "/page.js";

async function get(path) {
  const answer = await fetch(path);
  if (!answer.ok) throw new Error(`The server answered ${answer.status}.`);
  return answer.json();
}

const note = (text) => make("p", { class: "note" }, text);

// Two clicks, because it cannot be undone.
function deleteButton(path, after) {
  const button = make("button", { class: "small" }, "Delete");
  button.onclick = async (event) => {
    event.preventDefault(); // it may be inside a <summary>, which would open
    if (button.textContent === "Delete") {
      button.textContent = "Really delete?";
      setTimeout(() => (button.textContent = "Delete"), 4000);
      return;
    }
    button.disabled = true;
    await fetch(path, { method: "DELETE" }).catch(() => {});
    after(); // shows what is really left
  };
  return button;
}

const when = (time) => new Date(time).toLocaleString([], { dateStyle: "medium", timeStyle: "short" });

async function memory(section) {
  const { on, facts, conversations } = await get("/api/memory");
  if (!on) {
    return [
      make("h2", {}, "Memory is off"),
      note("Start the assistant with VOICEAGENT_ALL_TOOLS=true to let it remember facts and save conversations."),
    ];
  }
  const reload = () => open(section);
  return [
    make("h2", {}, "What it remembers about you"),
    note("Stored only on this computer. A deleted fact is gone for good."),
    ...(facts.length ? [] : [note("Nothing yet. Say: remember that I prefer tea.")]),
    make(
      "ul",
      { class: "list" },
      ...facts.map(({ id, text, updated_at }) =>
        make(
          "li",
          { class: "card" },
          make("div", {}, text, note(when(updated_at))),
          deleteButton(`/api/facts/${id}`, reload),
        ),
      ),
    ),
    make("h2", {}, "Saved conversations"),
    ...(conversations.length ? [] : [note("Nothing yet.")]),
    ...conversations.map(({ number, turns }) =>
      make(
        "details",
        { class: "card" },
        make(
          "summary",
          {},
          make("strong", {}, turns[0].user),
          make("span", { class: "inputs" }, `${when(turns[0].said_at)}, ${turns.length} ${turns.length === 1 ? "turn" : "turns"}`),
          deleteButton(`/api/conversations/${number}`, reload),
        ),
        ...turns.flatMap(({ user, reply }) => [
          make("p", { class: "bubble you" }, user),
          make("p", { class: "bubble assistant" }, reply),
        ]),
      ),
    ),
  ];
}

async function results() {
  const { names, figures, charts } = await get("/api/results");
  const title = make("h2", {}, "Measured results");
  if (!figures.length && !charts.length) {
    return [title, note("No results yet. They appear here after the tests and benchmarks have run.")];
  }
  return [
    title,
    note("All measured on a MacBook Pro M4 Pro with 24 GB. The limits of each test are in docs/EVALUATION.md and benchmarks/REPORT.md."),
    make("div", { class: "figures" }, ...figures.map(figure)),
    make("div", { class: "charts" }, ...charts.map((item) => chart(item, names))),
  ];
}

const PERMISSIONS = { safe: "Runs freely", approval_required: "Asks you first", forbidden: "Never runs" };

async function setup() {
  const { models, tools } = await get("/api/setup");
  const table = (rows) =>
    make(
      "div",
      { class: "card wide" },
      make("table", {}, ...Object.entries(rows).map(([name, value]) => make("tr", {}, make("th", {}, name), make("td", {}, value)))),
    );
  return [
    make("h2", {}, "Setup"),
    note("What is running now. Settings are chosen when the assistant starts."),
    table(models),
    make("h2", {}, "Tools"),
    make(
      "ul",
      { class: "card tools" },
      ...Object.entries(tools).map(([name, permission]) =>
        make("li", {}, name, make("span", { class: permission === "safe" ? "" : "asks" }, PERMISSIONS[permission])),
      ),
    ),
  ];
}

const VIEWS = { memory, results, setup };

async function open(section) {
  let content;
  try {
    content = await VIEWS[section.id](section);
  } catch (error) {
    content = [note(`This could not be loaded. ${error.message}`)];
  }
  section.replaceChildren(...content);
}

function route() {
  const name = location.hash.slice(1) in VIEWS ? location.hash.slice(1) : "talk";
  for (const section of document.querySelectorAll("main > section")) section.hidden = section.id !== name;
  for (const link of document.querySelectorAll("nav a")) {
    if (link.hash === `#${name}`) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  if (name in VIEWS) open(document.getElementById(name));
  window.scrollTo(0, 0);
}

addEventListener("hashchange", route);
route();
