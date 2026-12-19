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
