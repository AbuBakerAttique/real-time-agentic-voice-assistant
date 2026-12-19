import { make } from "/page.js";

const MIC_RATE = 16000;
const button = document.getElementById("toggle");
const state = document.getElementById("state");
const light = document.getElementById("light");
const transcript = document.getElementById("transcript");
const STATES = {
  listening: "Listening…",
  thinking: "Thinking…",
  speaking: "Speaking…",
  confirming: "Say yes or no, or click…",
};

let session = null; // what has to be closed again
const questions = new Map(); // number -> its card

function setState(text, name = "off") {
  state.textContent = text;
  light.className = name;
}

function show(element) {
  document.getElementById("welcome")?.remove();
  transcript.append(element);
  window.scrollTo(0, document.body.scrollHeight);
}

function showText(who, text) {
  const last = transcript.lastElementChild;
  if (who === "assistant" && last?.classList.contains("assistant")) last.append(` ${text}`);
  else show(make("p", { class: `bubble ${who}` }, text));
}

function showTool({ name, arguments: given, status, result }) {
  const ok = status === "ok";
  const inputs = Object.entries(given).map(([key, value]) => `${key}: ${asText(value)}`);
  show(
    make(
      "details",
      { class: "card tool" },
      make(
        "summary",
        {},
        make("strong", {}, name),
        make("span", { class: "inputs" }, inputs.join(", ")),
        make("span", { class: ok ? "good" : "bad" }, ok ? "✓ done" : `✗ ${status.replaceAll("_", " ")}`),
      ),
      make("pre", {}, asText(result)),
    ),
  );
}

const asText = (value) => (typeof value === "string" ? value : JSON.stringify(value, null, 2));

function showQuestion({ number, text, answer }, socket) {
  const earlier = questions.get(number);
  if (earlier) {
    earlier.querySelector(".choice").replaceWith(
      make("p", { class: answer ? "good" : "bad" }, answer ? "✓ You approved this" : "✗ Not approved"),
    );
    questions.delete(number);
    return;
  }
  const reply = (yes) => () => {
    card.querySelectorAll("button").forEach((item) => (item.disabled = true));
    send(socket, JSON.stringify({ type: "answer", number, yes }));
  };
  const card = make(
    "div",
    { class: "card question" },
    make("p", {}, make("strong", {}, "Needs your permission")),
    make("p", {}, text),
    make(
      "div",
      { class: "choice" },
      make("button", { class: "main", onclick: reply(true) }, "Yes"),
      make("button", { onclick: reply(false) }, "No"),
    ),
  );
  questions.set(number, card);
  show(card);
}

function showMessage(message, socket) {
  if (message.type === "state") setState(STATES[message.state], message.state);
  else if (message.type === "text") showText(message.who, message.text);
  else if (message.type === "tool") showTool(message);
  else if (message.type === "question") showQuestion(message, socket);
  else if (message.type === "details") show(make("pre", { class: "card" }, message.text));
  else show(make("p", { class: "note" }, message.text));
}

async function start() {
  const open = { contexts: [] };
  session = open;
  button.textContent = "Stop";
  setState("Connecting…");
  try {
    // The browser removes the assistant's own voice from the microphone. Automatic volume is
    // off, because the server tells the user from background voices by their loudness.
    open.stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: false },
    });
    const echo = open.stream.getAudioTracks()[0].getSettings().echoCancellation;
    if (!echo) showMessage({ type: "note", text: "This browser does not cancel echo. Please use headphones." });
    const socket = new WebSocket(`ws://${location.host}/ws`);
    open.socket = socket;
    socket.binaryType = "arraybuffer";
    const ready = new Promise((resolve) => (socket.onmessage = ({ data }) => resolve(JSON.parse(data))));
    const closed = new Promise((_, reject) => {
      socket.onclose = ({ reason }) => {
        const message = reason || "The connection was closed.";
        reject(new Error(message));
        stop(open, message);
      };
    });
    const hello = await Promise.race([ready, closed]);
    if (session !== open) return;

    // Two clocks: the speech detector needs 16 kHz, the voice has its own rate.
    const [listen, speak] = [MIC_RATE, hello.rate].map((sampleRate) => {
      const context = new AudioContext({ sampleRate });
      open.contexts.push(context);
      return context;
    });
    await Promise.all(open.contexts.map((context) => context.audioWorklet.addModule("/audio.js")));
    if (session !== open) return;

    const player = new AudioWorkletNode(speak, "player", { numberOfInputs: 0 });
    player.connect(speak.destination);
    player.port.onmessage = ({ data }) => send(socket, JSON.stringify(data));
    socket.onmessage = ({ data }) => {
      if (data instanceof ArrayBuffer) return player.port.postMessage(data, [data]);
      const message = JSON.parse(data);
      if (message.type === "stop") player.port.postMessage("stop");
      else showMessage(message, socket);
    };

    const recorder = new AudioWorkletNode(listen, "recorder", { numberOfOutputs: 0 });
    recorder.port.onmessage = ({ data }) => send(socket, data);
    listen.createMediaStreamSource(open.stream).connect(recorder);
    setState(STATES.listening, "listening");
  } catch (error) {
    stop(open, error.message);
  }
}

function send(socket, data) {
  if (socket.readyState === WebSocket.OPEN) socket.send(data);
}

function stop(open, message) {
  open.stream?.getTracks().forEach((track) => track.stop()); // also turns off the mic light
  open.contexts.splice(0).forEach((context) => context.close());
  open.socket?.close();
  if (session !== open) return;
  session = null;
  button.textContent = "Start";
  setState(message);
  questions.forEach((card) => card.querySelector(".choice").replaceWith(make("p", { class: "note" }, "Not answered")));
  questions.clear();
}

button.onclick = () => (session ? stop(session, "Stopped") : start());
