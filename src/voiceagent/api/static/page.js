// Builds one element. Text always goes in as text, never as HTML: replies, tool results and notes
// can contain anything, also from files and other programs.
export function make(tag, options = {}, ...children) {
  const element = document.createElement(tag);
  const { onclick, ...attributes } = options;
  for (const [name, value] of Object.entries(attributes)) element.setAttribute(name, value);
  if (onclick) element.onclick = onclick;
  element.append(...children); // strings become text
  return element;
}

const ICONS = {
  done: "M5 12.500l4.500 4.500L19 7.500",
  failed: "M6.500 6.500l11 11M17.500 6.500l-11 11",
  tool: "M9 7l-5 5 5 5M15 7l5 5-5 5",
};

export function icon(name) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("aria-hidden", "true");
  path.setAttribute("d", ICONS[name]);
  svg.append(path);
  return svg;
}
