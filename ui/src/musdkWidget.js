// Drop-in MuSDK widget: a jelly Liquid Glass pill that opens a rigid Liquid Glass chat box with
// a message list, a Confirm / Cancel risk gate, sample request chips and a composer.
// The app owns the conversation: it feeds messages, pending state and busy state in through the
// setters and hears the user through onSend, onConfirm and onCancel.

import { attachLiquidGlass, getSharedLiquidGlassEngine } from "./liquidGlass.js";

const FINISHES = ["clear", "white"];
const SURFACE_TONES = ["light", "dark"];

const PILL_GLASS = { radius: 999, bezel: 18, refraction: 84, dispersion: 0.42, frost: 1.2, interactive: true, pad: 42 };
const CHAT_GLASS = { radius: 26, bezel: 18, refraction: 64, dispersion: 0.36, frost: 2.4, interactive: false };

let widgetCount = 0;

function el(tag, className, attrs = {}) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  for (const [name, value] of Object.entries(attrs)) {
    if (name === "text") node.textContent = value;
    else node.setAttribute(name, value);
  }
  return node;
}

function checkChoice(value, allowed, what) {
  if (!allowed.includes(value)) throw new Error(`Unknown ${what}: ${value} (expected ${allowed.join(" or ")})`);
  return value;
}

// White glass is always read with dark ink; clear glass takes the ink that contrasts the surface.
function inkFor(finish, surfaceTone) {
  return finish === "white" || surfaceTone === "light" ? "dark" : "light";
}

// Clear glass darkens its interior over dark surfaces so light ink stays readable; over light
// surfaces a heavy scrim would fight the dark ink. White glass ignores the scrim.
function scrimFor(finish, surfaceTone) {
  if (finish === "white") return 0;
  return surfaceTone === "dark" ? 0.24 : 0.06;
}

/**
 * Mount the widget in `mountEl`.
 * @param {HTMLElement} mountEl
 * @param {object} [options]
 * @param {"clear"|"white"} [options.finish]
 * @param {"light"|"dark"} [options.surfaceTone] tone of the surface behind the glass
 * @param {string} [options.label] pill label
 * @param {string} [options.title] chat box title
 * @param {string} [options.modelLabel] active model tag
 * @param {string} [options.placeholder] composer placeholder
 * @param {Array<{role: "user"|"assistant", text: string, meta?: string}>} [options.messages]
 * @param {string[]} [options.samples] quick sample requests
 * @param {{canConfirm?: boolean, summary?: string}|null} [options.pending]
 * @param {boolean} [options.open]
 * @param {boolean} [options.contained] position inside the mount element instead of the viewport
 * @param {HTMLElement} [options.backdropHost] element the glass mirrors (default: mountEl)
 * @param {object} [options.engine] a Liquid Glass engine (default: the shared one)
 * @param {(text: string) => void} [options.onSend]
 * @param {(pending: object) => void} [options.onConfirm]
 * @param {(pending: object) => void} [options.onCancel]
 * @param {(open: boolean) => void} [options.onOpenChange]
 */
export function createMuSDKWidget(mountEl, options = {}) {
  const state = {
    finish: checkChoice(options.finish ?? "clear", FINISHES, "finish"),
    surfaceTone: checkChoice(options.surfaceTone ?? "light", SURFACE_TONES, "surface tone"),
    label: options.label ?? "Ask MuSDK",
    messages: [],
    samples: [],
    pending: null,
    busy: false,
    open: false,
  };
  const engine = options.engine || getSharedLiquidGlassEngine();
  const host = options.backdropHost || mountEl;
  const chatId = `mw-chat-${++widgetCount}`;

  // DOM ---------------------------------------------------------------------------------------
  const root = el("div", "musdk-widget");
  root.classList.toggle("mw-contained", Boolean(options.contained));

  const chat = el("section", "mw-chat", { id: chatId, role: "dialog", "aria-label": options.title ?? "Assistant" });
  chat.hidden = true;
  const chatCanvas = el("canvas");
  const chatInner = el("div", "lg-inner mw-chat-inner");

  const head = el("header", "mw-head");
  const modelTag = el("span", "mw-model");
  const closeButton = el("button", "mw-close", { type: "button", "aria-label": "Close", text: "×" });
  head.append(
    el("span", "mw-mu", { "aria-hidden": "true", text: "μ" }),
    el("span", "mw-title", { text: options.title ?? "Assistant" }),
    modelTag,
    closeButton
  );

  const messageList = el("ol", "mw-messages", { "aria-live": "polite" });

  const gate = el("div", "mw-gate", { role: "group", "aria-label": "Confirm action" });
  gate.hidden = true;
  const gateText = el("p", "mw-gate-text");
  const confirmButton = el("button", "mw-btn mw-confirm", { type: "button", text: "Confirm" });
  const cancelButton = el("button", "mw-btn mw-cancel", { type: "button", text: "Cancel" });
  gate.append(gateText, confirmButton, cancelButton);

  const sampleRow = el("div", "mw-samples", { "aria-label": "Sample requests" });

  const composer = el("form", "mw-composer");
  const input = el("input", "mw-input", {
    type: "text",
    autocomplete: "off",
    "aria-label": "Message",
    placeholder: options.placeholder ?? "Ask MuSDK to do something",
  });
  const sendButton = el("button", "mw-send", { type: "submit", text: "Send" });
  composer.append(input, sendButton);

  chatInner.append(head, messageList, gate, sampleRow, composer);
  chat.append(chatCanvas, chatInner);

  const pill = el("div", "mw-pill", { role: "button", tabindex: "0", "aria-haspopup": "dialog", "aria-controls": chatId });
  const pillCanvas = el("canvas");
  const pillInner = el("div", "lg-inner mw-pill-inner");
  pillInner.append(
    el("span", "mw-mu", { "aria-hidden": "true", text: "μ" }),
    el("span", "mw-pill-label", { text: state.label }),
    el("span", "mw-dot", { "aria-hidden": "true" })
  );
  pill.append(pillCanvas, pillInner);

  root.append(chat, pill);
  mountEl.append(root);

  // Glass ---------------------------------------------------------------------------------------
  // Register the host first so the first backdrop paint already mirrors it.
  engine.paintBackdropFromHost(host, state.surfaceTone);
  const glassLook = () => ({ finish: state.finish, scrim: scrimFor(state.finish, state.surfaceTone) });
  const pillGlass = attachLiquidGlass(pill, pillCanvas, {
    ...PILL_GLASS,
    ...glassLook(),
    engine,
    innerEl: pillInner,
    onClick: () => setOpen(!state.open),
  });
  const chatGlass = attachLiquidGlass(chat, chatCanvas, { ...CHAT_GLASS, ...glassLook(), engine });

  // Rendering -----------------------------------------------------------------------------------
  function applyLook() {
    const ink = inkFor(state.finish, state.surfaceTone);
    root.classList.toggle("mw-ink-dark", ink === "dark");
    root.classList.toggle("mw-ink-light", ink === "light");
    root.classList.toggle("mw-finish-clear", state.finish === "clear");
    root.classList.toggle("mw-finish-white", state.finish === "white");
    pillGlass.update(glassLook());
    chatGlass.update(glassLook());
  }

  function scrollToEnd() {
    messageList.scrollTop = messageList.scrollHeight;
  }

  function renderMessages() {
    const items = state.messages.map((message) => {
      const role = message.role === "user" ? "user" : "assistant";
      const item = el("li", `mw-msg mw-msg-${role}`);
      item.append(el("div", "mw-text", { text: message.text ?? "" }));
      if (message.meta && role === "assistant") item.append(el("div", "mw-meta", { text: message.meta }));
      return item;
    });
    if (state.busy) {
      const typing = el("li", "mw-msg mw-msg-assistant", { "aria-label": "Working" });
      const dots = el("span", "mw-typing");
      dots.append(el("span"), el("span"), el("span"));
      typing.append(dots);
      items.push(typing);
    }
    if (items.length === 0) items.push(el("li", "mw-empty", { text: "Ask for something, and MuSDK will do it." }));
    messageList.replaceChildren(...items);
    scrollToEnd();
  }

  function renderPill() {
    const pending = Boolean(state.pending);
    pill.setAttribute("aria-expanded", String(state.open));
    pill.setAttribute("aria-label", pending ? `${state.label}, confirmation pending` : state.label);
  }

  function submit(text) {
    const value = text.trim();
    if (!value || state.busy) return;
    input.value = "";
    options.onSend?.(value);
  }

  // Public API ------------------------------------------------------------------------------------
  function setFinish(finish) {
    state.finish = checkChoice(finish, FINISHES, "finish");
    applyLook();
  }

  function setSurfaceTone(tone) {
    state.surfaceTone = checkChoice(tone, SURFACE_TONES, "surface tone");
    applyLook();
    refreshBackdrop();
  }

  function setModelLabel(label) {
    modelTag.textContent = label ?? "";
  }

  function setMessages(messages) {
    state.messages = Array.isArray(messages) ? [...messages] : [];
    renderMessages();
  }

  function setPending(pending) {
    state.pending = pending ?? null;
    root.dataset.pending = String(Boolean(state.pending));
    const canConfirm = Boolean(state.pending && state.pending.canConfirm);
    gate.hidden = !canConfirm;
    gateText.textContent = canConfirm ? state.pending.summary || "Confirm this action?" : "";
    renderPill();
  }

  function setBusy(busy) {
    state.busy = Boolean(busy);
    root.dataset.busy = String(state.busy);
    sendButton.disabled = state.busy;
    confirmButton.disabled = state.busy;
    cancelButton.disabled = state.busy;
    renderMessages();
  }

  function setSamples(samples) {
    state.samples = Array.isArray(samples) ? [...samples] : [];
    sampleRow.replaceChildren(
      ...state.samples.map((sample) => {
        const chip = el("button", "mw-sample", { type: "button", text: sample });
        chip.addEventListener("click", () => submit(sample));
        return chip;
      })
    );
    sampleRow.hidden = state.samples.length === 0;
  }

  function setOpen(open) {
    const next = Boolean(open);
    if (next === state.open) return;
    state.open = next;
    chat.hidden = !next;
    renderPill();
    if (next) {
      chatGlass.redraw();
      scrollToEnd();
      input.focus({ preventScroll: true });
    }
    options.onOpenChange?.(next);
  }

  function isOpen() {
    return state.open;
  }

  /** Repaint the glass backdrop from the host, after the host's content or layout changed. */
  function refreshBackdrop() {
    engine.paintBackdropFromHost(host, state.surfaceTone);
  }

  // Events ----------------------------------------------------------------------------------------
  function onRootKeyDown(event) {
    if (event.key !== "Escape" || !state.open) return;
    event.stopPropagation();
    setOpen(false);
    pill.focus();
  }

  function onClose() {
    setOpen(false);
    pill.focus();
  }

  function onSubmit(event) {
    event.preventDefault();
    submit(input.value);
  }

  const onConfirmClick = () => options.onConfirm?.(state.pending);
  const onCancelClick = () => options.onCancel?.(state.pending);

  root.addEventListener("keydown", onRootKeyDown);
  closeButton.addEventListener("click", onClose);
  composer.addEventListener("submit", onSubmit);
  confirmButton.addEventListener("click", onConfirmClick);
  cancelButton.addEventListener("click", onCancelClick);

  function destroy() {
    root.removeEventListener("keydown", onRootKeyDown);
    closeButton.removeEventListener("click", onClose);
    composer.removeEventListener("submit", onSubmit);
    confirmButton.removeEventListener("click", onConfirmClick);
    cancelButton.removeEventListener("click", onCancelClick);
    pillGlass.destroy();
    chatGlass.destroy();
    engine.forgetHost(host);
    root.remove();
  }

  // Initial state ---------------------------------------------------------------------------------
  applyLook();
  setModelLabel(options.modelLabel);
  setMessages(options.messages);
  setSamples(options.samples);
  setPending(options.pending);
  setBusy(false);
  setOpen(options.open);
  renderPill();

  return {
    setFinish,
    setSurfaceTone,
    setModelLabel,
    setMessages,
    setPending,
    setBusy,
    setSamples,
    setOpen,
    isOpen,
    refreshBackdrop,
    destroy,
  };
}
