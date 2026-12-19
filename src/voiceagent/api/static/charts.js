// Bar charts in plain HTML. Every value is also written next to its bar and in a table.
import { make } from "/page.js";

const tip = make("div", { id: "tip", role: "tooltip", hidden: "" });
document.body.append(tip);

function explain(element, value, lines) {
  const showAt = (x, y) => {
    tip.replaceChildren(make("strong", {}, value), ...lines.map((line) => make("div", {}, line)));
    tip.hidden = false;
    tip.style.left = `${Math.max(8, Math.min(x + 12, innerWidth - tip.offsetWidth - 8))}px`;
    tip.style.top = `${Math.max(8, Math.min(y + 12, innerHeight - tip.offsetHeight - 8))}px`;
  };
  const hide = () => (tip.hidden = true);
  element.onpointermove = ({ clientX, clientY }) => showAt(clientX, clientY);
  element.onpointerleave = element.onblur = hide;
  element.onfocus = () => {
    const box = element.getBoundingClientRect();
    showAt(box.left, box.bottom);
  };
}

export function chart({ title, about, unit, max, groups, files }, names) {
  const digits = unit === "%" ? 1 : 2;
  const write = (value) => `${value.toFixed(digits)}${unit}`;
  const bars = groups.flatMap((group) => group.bars);
  const longest = max ?? Math.max(...bars.map((bar) => bar.value));
  const models = Object.keys(names).filter((model) => bars.some((bar) => bar.model === model));

  const legend = make(
    "ul",
    { class: "legend" },
    ...models.map((model) => make("li", {}, make("i", { class: `fill ${model}` }), names[model])),
  );

  const plot = make("div", { class: "plot" });
  for (const group of groups) {
    const rows = group.bars.map(({ model, value, note }) => {
      const bar = make("i", { class: `fill ${model}` });
      bar.style.width = `${(100 * value) / longest}%`;
      const label = `${names[model]}, ${group.name}: ${write(value)}, ${note}`;
      const row = make(
        "div",
        { class: "row", tabindex: "0", role: "img", "aria-label": label },
        make("div", { class: "track" }, bar, make("span", {}, write(value))),
      );
      explain(row, write(value), [names[model], group.name, note]);
      return row;
    });
    plot.append(make("div", { class: "group" }, make("h4", {}, group.name), make("div", {}, ...rows)));
  }

  const table = make(
    "table",
    {},
    make("tr", {}, ...["", "Model", "Value", "Details"].map((text) => make("th", {}, text))),
    ...groups.flatMap((group) =>
      group.bars.map((bar) =>
        make(
          "tr",
          {},
          ...[group.name, names[bar.model], write(bar.value), bar.note].map((text) =>
            make("td", {}, text),
          ),
        ),
      ),
    ),
  );
  const sources = make("p", { class: "note" }, `Read from ${[...new Set(files)].join(", ")}`);
  return make(
    "figure",
    { class: "card" },
    make("figcaption", {}, make("h3", {}, title), make("p", { class: "note" }, about)),
    legend,
    plot,
    make("details", {}, make("summary", {}, "Table and source"), make("div", { class: "wide" }, table), sources),
  );
}

export function figure({ label, value, note }) {
  return make(
    "div",
    { class: "card figure" },
    make("p", {}, label),
    make("p", { class: "value" }, value),
    make("p", { class: "note" }, note),
  );
}
