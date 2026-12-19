const MIC_RATE = 16000;
const button = document.getElementById("toggle");
const state = document.getElementById("state");
const talk = document.getElementById("talk");
const STATES = {
  listening: "Listening…",
  thinking: "Thinking…",
  speaking: "Speaking…",
  confirming: "Say yes or no…",
};

let session = null; // what has to be closed again

// textContent, never innerHTML: replies can contain text from files and other programs.
function show(kind, text, tag = "p") {
  const line = document.createElement(tag);
  line.className = kind;
  line.textContent = text;
  talk.append(line);
  line.scrollIntoView({ block: "end" });
}

async function start() {
  const open = { contexts: [] };
  session = open;
  button.textContent = "Stop";
  state.textContent = "Connecting…";
  try {
    // The browser removes the assistant's own voice from the microphone. Automatic volume is
    // off, because the server tells the user from background voices by their loudness.
    open.stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: false },
    });
    const echo = open.stream.getAudioTracks()[0].getSettings().echoCancellation;
    if (!echo) show("note", "This browser does not cancel echo. Please use headphones.");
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
      else if (message.type === "state") state.textContent = STATES[message.state];
      else if (message.type === "details") show("details", message.text, "pre");
      else show(message.type === "note" ? "note" : message.who, message.text);
    };

    const recorder = new AudioWorkletNode(listen, "recorder", { numberOfOutputs: 0 });
    recorder.port.onmessage = ({ data }) => send(socket, data);
    listen.createMediaStreamSource(open.stream).connect(recorder);
    state.textContent = STATES.listening;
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
  state.textContent = message;
}

button.onclick = () => (session ? stop(session, "Stopped") : start());
