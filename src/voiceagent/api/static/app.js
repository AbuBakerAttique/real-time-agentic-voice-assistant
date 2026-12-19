import { icon, make } from "/page.js";

const MIC_RATE = 16000;
const button = document.getElementById("toggle");
const state = document.getElementById("state");
const orb = document.getElementById("orb");
const end = document.getElementById("end");
const transcript = document.getElementById("transcript");
const STATES = {
  listening: "Listening…",
  thinking: "Thinking…",
  speaking: "Speaking…",
  confirming: "Say yes or no, or click",
};

const STOPPED = "Click the circle and talk";

let session = null; // what has to be closed again
const questions = new Map(); // number -> its card
let asking = null; // the card of a question that is still being spoken

function setState(text, name = "off") {
  state.textContent = text;
  orb.className = name;
}

// The circle is filled with water. It moves with the real loudness: of the microphone while the user
// can speak, and of the voice while the assistant speaks.
const calm = matchMedia("(prefers-reduced-motion: reduce)");
let level = 0;

function measure(analyser) {
  const samples = new Float32Array(analyser.fftSize);
  analyser.getFloatTimeDomainData(samples);
  const mean = samples.reduce((sum, sample) => sum + sample * sample, 0) / samples.length;
  return Math.min(1, Math.sqrt(mean) * 6);
}

function drawOrb(time) {
  requestAnimationFrame(drawOrb); // the browser pauses this while the page is not visible
  const now = orb.className;
  let goal = 0;
  if (session?.microphone && (now === "listening" || now === "confirming")) goal = measure(session.microphone);
  else if (session?.voice && now === "speaking") goal = measure(session.voice);
  else if (now === "thinking") goal = 0.25;
  level += (goal - level) * (goal > level ? 0.35 : 0.1); // rises fast, sinks slowly

  const size = orb.clientWidth * devicePixelRatio;
  if (!size) return; // another view is open
  if (orb.width !== size) orb.width = orb.height = size;
  const brush = orb.getContext("2d");
  const middle = size / 2;
  const radius = middle * (0.8 + 0.2 * level);
  brush.clearRect(0, 0, size, size);
  brush.save();
  brush.beginPath();
  brush.arc(middle, middle, radius, 0, 2 * Math.PI);
  brush.clip();
  brush.fillStyle = getComputedStyle(orb).color;
  brush.globalAlpha = 0.28;
  brush.fillRect(0, 0, size, size);
  const clock = calm.matches ? 0 : time / (now === "thinking" ? 260 : 750);
  for (const [layer, alpha] of [0.35, 0.5, 0.9].entries()) {
    const surface = middle + size * (0.1 * layer - 0.16 - 0.12 * level);
    const height = size * (0.025 + 0.09 * level);
    brush.globalAlpha = alpha;
    brush.beginPath();
    brush.moveTo(0, size);
    for (let x = 0; x <= size; x += size / 40) {
      brush.lineTo(x, surface + height * Math.sin((x / size) * 6 + clock * (1 + 0.35 * layer) + 2 * layer));
    }
    brush.lineTo(size, size);
    brush.fill();
  }
  brush.restore();
}

function show(element) {
  document.getElementById("welcome")?.remove();
  transcript.append(element);
  window.scrollTo(0, document.body.scrollHeight);
}

function showText(who, text) {
  if (who === "question") return showSpokenQuestion(text);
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
        icon("tool"),
        make("strong", {}, title(name)),
        make("span", { class: "inputs" }, inputs.join(", ")),
        outcome(ok, ok ? "Done" : title(status)),
      ),
      make("pre", {}, asText(result)),
    ),
  );
}

const title = (name) => name[0].toUpperCase() + name.slice(1).replaceAll("_", " ");

const outcome = (ok, text) =>
  make("span", { class: `status ${ok ? "good" : "bad"}` }, icon(ok ? "done" : "failed"), text);

const asText = (value) => (typeof value === "string" ? value : JSON.stringify(value, null, 2));

// The card appears while the question is spoken and gets its buttons when an answer counts.
function showSpokenQuestion(text) {
  if (asking) {
    asking.lastElementChild.append(` ${text}`);
    return;
  }
  asking = make("div", { class: "card question" }, make("strong", {}, "Needs your permission"), make("p", {}, text));
  show(asking);
}

function showQuestion({ number, text, answer }, socket) {
  const earlier = questions.get(number);
  if (earlier) {
    earlier.querySelector(".choice").replaceWith(outcome(answer, answer ? "You approved this" : "Not approved"));
    questions.delete(number);
    return;
  }
  const reply = (yes) => () => {
    card.querySelectorAll("button").forEach((item) => (item.disabled = true));
    send(socket, JSON.stringify({ type: "answer", number, yes }));
  };
  if (!asking) showSpokenQuestion(text);
  const card = asking;
  asking = null;
  card.append(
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
  else if (message.type === "turn") {
    asking = null; // the turn may have failed while it was asking
    show(make("details", { class: "note" }, make("summary", {}, message.summary), message.details));
  } else show(make("p", { class: "note" }, message.text));
}

async function start() {
  const open = { contexts: [] };
  session = open;
  button.setAttribute("aria-label", "End the conversation");
  end.hidden = false;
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
    open.voice = speak.createAnalyser();
    player.connect(open.voice).connect(speak.destination);
    player.port.onmessage = ({ data }) => send(socket, JSON.stringify(data));
    socket.onmessage = ({ data }) => {
      if (data instanceof ArrayBuffer) return player.port.postMessage(data, [data]);
      const message = JSON.parse(data);
      if (message.type === "stop") player.port.postMessage("stop");
      else showMessage(message, socket);
    };

    const recorder = new AudioWorkletNode(listen, "recorder", { numberOfOutputs: 0 });
    recorder.port.onmessage = ({ data }) => send(socket, data);
    const source = listen.createMediaStreamSource(open.stream);
    open.microphone = listen.createAnalyser();
    source.connect(recorder);
    source.connect(open.microphone);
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
  button.setAttribute("aria-label", "Start talking");
  end.hidden = true;
  setState(message);
  questions.forEach((card) => card.querySelector(".choice").replaceWith(make("p", { class: "note" }, "Not answered")));
  questions.clear();
  asking = null;
}

requestAnimationFrame(drawOrb);
end.onclick = () => session && stop(session, STOPPED);
button.onclick = () => (session ? stop(session, STOPPED) : start());
