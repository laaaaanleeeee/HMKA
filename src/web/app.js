"use strict";

const API = "/api/v1";
const STORAGE_KEY = "hmka.conversations";
const EMERGENCY_MARK = "⚠️";
const EXAMPLES = [
  "Nexium 10mg uống thế nào?",
  "Công dụng và tác dụng phụ của Beatil là gì?",
  "Nebilet có những chống chỉ định nào?",
  "Bị dị ứng nổi mề đay uống thuốc gì?",
];

const $ = (id) => document.getElementById(id);
const messagesEl = $("messages");
const questionEl = $("question");
const sidebarEl = $("sidebar");

// Conversation: { key, id, title, pending, messages: [{ role, text, sources, error }] }
// `id` is the server's ID; it is null until the first answer arrives.
let conversations = load();
let active = null;

/* Storage */

function load() {
  try {
    const saved = JSON.parse(localStorage.getItem(STORAGE_KEY)) || [];
    for (const conversation of saved) {
      // The page was closed while waiting for an answer.
      if (conversation.messages.at(-1)?.role === "user") {
        conversation.messages.push({
          role: "assistant",
          error: "Câu hỏi này chưa nhận được câu trả lời.",
        });
      }
    }
    return saved;
  } catch {
    return [];
  }
}

function save() {
  try {
    localStorage.setItem(
      STORAGE_KEY,
      JSON.stringify(conversations.map(({ pending, ...rest }) => rest)),
    );
  } catch {
    // Storage is full or blocked: the chat still works in this tab.
  }
}

/* Rendering. Text is only ever inserted as text nodes, never as HTML. */

function element(tag, className, ...children) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  node.append(...children);
  return node;
}

function inline(text) {
  const nodes = [];
  const pattern = /\*\*(.+?)\*\*|__(.+?)__|`([^`]+)`|\*([^*\s][^*]*?)\*/g;
  let end = 0;
  for (const match of text.matchAll(pattern)) {
    nodes.push(text.slice(end, match.index));
    const [, bold, bold2, code, italic] = match;
    if (code) nodes.push(element("code", "", code));
    else if (italic) nodes.push(element("em", "", italic));
    else nodes.push(element("strong", "", ...inline(bold || bold2)));
    end = match.index + match[0].length;
  }
  nodes.push(text.slice(end));
  return nodes;
}

const TABLE_DIVIDER = /^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$/;

function tableCells(line) {
  return line
    .trim()
    .replace(/^\|/, "")
    .replace(/(^|[^\\])\|$/, "$1")
    .split(/(?<!\\)\|/)
    .map((cell) => cell.trim().replaceAll("\\|", "|"));
}

function isTable(lines, index) {
  const divider = lines[index + 1] ?? "";
  return (
    lines[index].includes("|") &&
    divider.includes("|") &&
    TABLE_DIVIDER.test(divider) &&
    tableCells(lines[index]).length === tableCells(divider).length
  );
}

function renderTable(rows) {
  const [head, ...body] = rows.map(tableCells);
  const row = (tag, cells) =>
    element(
      "tr",
      "",
      ...head.map((_, column) => {
        const lines = (cells[column] ?? "").split(/<br\s*\/?>/i);
        return element(
          tag,
          "",
          ...lines.flatMap((line, index) => [
            ...(index ? [document.createElement("br")] : []),
            ...inline(line.trim()),
          ]),
        );
      }),
    );

  const scroller = element(
    "div",
    "table-scroll",
    element(
      "table",
      "",
      element("thead", "", row("th", head)),
      element("tbody", "", ...body.map((cells) => row("td", cells))),
    ),
  );
  // A wide table scrolls sideways: let keyboard users do that too.
  scroller.tabIndex = 0;
  scroller.setAttribute("role", "region");
  scroller.setAttribute("aria-label", "Bảng");
  return scroller;
}

function renderMarkdown(text) {
  const root = element("div", "answer");
  let lists = []; // open lists, outermost first: { indent, node }
  let paragraph = null;

  const allLines = text.split("\n");
  for (let index = 0; index < allLines.length; index++) {
    const line = allLines[index];

    if (isTable(allLines, index)) {
      const rows = [line];
      index += 1; // the divider
      while (allLines[index + 1]?.includes("|")) rows.push(allLines[++index]);
      lists = [];
      paragraph = null;
      root.append(renderTable(rows));
      continue;
    }

    const item = line.match(/^(\s*)([-*•]|\d+[.)])\s+(.*)$/);
    const heading = line.match(/^\s*#{1,6}\s+(.*)$/);

    if (item) {
      const [, space, marker, content] = item;
      const indent = space.length;
      const tag = /\d/.test(marker) ? "ol" : "ul";
      paragraph = null;

      while (lists.length && indent < lists.at(-1).indent) lists.pop();
      const current = lists.at(-1);

      if (!current || indent > current.indent) {
        const node = element(tag);
        if (tag === "ol") node.start = parseInt(marker, 10);
        (current?.node.lastElementChild || root).append(node);
        lists.push({ indent, node });
      } else if (current.node.localName !== tag) {
        const node = element(tag);
        if (tag === "ol") node.start = parseInt(marker, 10);
        current.node.after(node);
        current.node = node;
      }
      lists.at(-1).node.append(element("li", "", ...inline(content)));
    } else if (!line.trim()) {
      // A blank line may separate items of the same list.
      paragraph = null;
    } else if (heading) {
      lists = [];
      paragraph = null;
      root.append(element("h3", "", ...inline(heading[1])));
    } else if (lists.length && /^\s+/.test(line)) {
      lists.at(-1).node.lastElementChild.append(" ", ...inline(line.trim()));
    } else {
      lists = [];
      if (paragraph) paragraph.append(document.createElement("br"));
      else root.append((paragraph = element("p")));
      paragraph.append(...inline(line.trim()));
    }
  }
  return root;
}

function renderEmergency(text) {
  const link = element("a", "", "Gọi 115");
  link.href = "tel:115";
  const box = element(
    "div",
    "emergency",
    element("strong", "", "Có thể là tình huống khẩn cấp"),
    element("p", "", text),
    link,
  );
  box.setAttribute("role", "alert");
  return box;
}

function renderSources(sources) {
  const pages = new Map();
  for (const source of sources) {
    const key = source.source_url || source.drug_name;
    if (!pages.has(key)) pages.set(key, { ...source, sections: new Set() });
    pages.get(key).sections.add(source.section);
  }

  const list = element("ul");
  for (const page of pages.values()) {
    let name = page.drug_name;
    if (/^https?:\/\//.test(page.source_url)) {
      name = element("a", "", page.drug_name);
      name.href = page.source_url;
      name.target = "_blank";
      name.rel = "noopener noreferrer";
    }
    const sections = element("span", "", ` – ${[...page.sections].join(", ")}`);
    list.append(element("li", "", name, sections));
  }
  return element("div", "sources", element("h3", "", "Nguồn"), list);
}

function renderMessage(message, conversation) {
  if (message.role === "user") {
    return element("div", "message user", message.text);
  }

  const node = element("article", "message assistant");

  if (message.error) {
    const retry = element("button", "", "Thử lại");
    retry.type = "button";
    retry.addEventListener("click", () => retryLast(conversation));
    const isLast = conversation.messages.at(-1) === message;
    node.append(
      element(
        "div",
        "error",
        element("p", "", message.error),
        ...(isLast ? [retry] : []),
      ),
    );
    return node;
  }

  let text = message.text;
  if (text.startsWith(EMERGENCY_MARK)) {
    const [warning, ...rest] = text.split("\n\n");
    node.append(renderEmergency(warning.slice(EMERGENCY_MARK.length).trim()));
    text = rest.join("\n\n");
  }
  node.append(renderMarkdown(text));
  if (message.sources?.length) node.append(renderSources(message.sources));
  return node;
}

function renderPending() {
  return element("p", "message pending", "Đang tra cứu tài liệu thuốc…");
}

function render() {
  $("welcome").hidden = Boolean(active);
  messagesEl.replaceChildren(
    ...(active?.messages || []).map((item) => renderMessage(item, active)),
    ...(active?.pending ? [renderPending()] : []),
  );
  renderSidebar();
  updateComposer();
}

function renderSidebar() {
  $("conversations").replaceChildren(
    ...conversations.map((conversation) => {
      const open = element("button", "open-chat", conversation.title);
      open.type = "button";
      open.title = conversation.title;
      open.addEventListener("click", () => show(conversation));

      const remove = element("button", "icon-button");
      remove.type = "button";
      remove.setAttribute("aria-label", `Xoá: ${conversation.title}`);
      remove.innerHTML =
        '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M5 7h14M10 7V5h4v2M7 7l1 12h8l1-12"/></svg>';
      remove.disabled = Boolean(conversation.pending);
      remove.addEventListener("click", () => removeConversation(conversation));

      const item = element("li", "", open, remove);
      if (conversation === active) {
        item.className = "active";
        open.setAttribute("aria-current", "true");
      }
      return item;
    }),
  );
}

function scrollToLatestQuestion() {
  // Show the question at the top, so a long answer is read from its start.
  [...messagesEl.querySelectorAll(".user")]
    .at(-1)
    ?.scrollIntoView({ block: "start" });

  // An emergency warning must be visible even below a long question.
  messagesEl
    .querySelector(".message:last-child .emergency")
    ?.scrollIntoView({ block: "nearest" });
}

/* Actions */

function show(conversation) {
  active = conversation;
  toggleSidebar(false);
  render();
  if (conversation) scrollToLatestQuestion();
  else $("scroller").scrollTop = 0;
  questionEl.focus();
}

function ask(text) {
  if (!active) {
    active = {
      key: `${Date.now()}-${Math.random()}`,
      id: null,
      title: text,
      messages: [],
    };
    conversations.unshift(active);
  }
  active.messages.push({ role: "user", text });
  requestAnswer(active);
}

function retryLast(conversation) {
  conversation.messages.pop();
  requestAnswer(conversation);
}

async function requestAnswer(conversation) {
  conversation.pending = true;
  save();
  render();
  scrollToLatestQuestion();

  let reply;
  try {
    reply = await fetchAnswer(conversation);
  } catch (error) {
    reply = { role: "assistant", error: error.message };
  }

  conversation.pending = false;
  conversation.messages.push(reply);
  save();
  if (conversation === active) {
    render();
    scrollToLatestQuestion();
  } else {
    renderSidebar();
  }
}

async function fetchAnswer(conversation) {
  const query = conversation.messages.at(-1).text;
  const body = { query };
  if (conversation.id) body.conversation_id = conversation.id;

  let response;
  try {
    response = await fetch(`${API}/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
  } catch {
    throw new Error(withEmergencyNote(
      "Không kết nối được tới máy chủ. Hãy kiểm tra mạng rồi thử lại.",
    ));
  }

  if (response.status === 404 && conversation.id) {
    // The server no longer has this conversation: continue in a new one.
    conversation.id = null;
    return fetchAnswer(conversation);
  }
  if (!response.ok) {
    throw new Error(withEmergencyNote(
      response.status === 429
        ? "Hệ thống đang quá tải hoặc hết lượt sử dụng. Hãy thử lại sau ít phút."
        : "Hệ thống tạm thời không trả lời được. Hãy thử lại sau.",
    ));
  }

  const data = await response.json();
  conversation.id = data.conversation_id;
  return { role: "assistant", text: data.answer, sources: data.sources };
}

function withEmergencyNote(text) {
  return `${text} Nếu là tình huống khẩn cấp, hãy gọi 115 ngay.`;
}

async function removeConversation(conversation) {
  if (!confirm(`Xoá cuộc trò chuyện "${conversation.title}"?`)) return;

  if (conversation.id) {
    try {
      const response = await fetch(
        `${API}/conversations/${conversation.id}`,
        { method: "DELETE" },
      );
      if (!response.ok && response.status !== 404) throw new Error();
    } catch {
      alert("Chưa xoá được trên máy chủ. Hãy thử lại.");
      return;
    }
  }

  conversations = conversations.filter((item) => item !== conversation);
  save();
  if (conversation === active) show(null);
  else renderSidebar();
}

/* Composer */

function updateComposer() {
  const length = questionEl.value.length;
  const max = questionEl.maxLength;
  $("send").disabled = !questionEl.value.trim() || Boolean(active?.pending);
  $("counter").hidden = length < max * 0.8;
  $("counter").textContent = `${length}/${max}`;
  questionEl.style.height = "auto";
  questionEl.style.height = `${questionEl.scrollHeight}px`;
}

function toggleSidebar(open) {
  sidebarEl.classList.toggle("open", open);
  $("backdrop").hidden = !open;
  $("menu").setAttribute("aria-expanded", String(open));
}

$("composer").addEventListener("submit", (event) => {
  event.preventDefault();
  const text = questionEl.value.trim();
  if (!text || active?.pending) return;
  questionEl.value = "";
  ask(text);
});

questionEl.addEventListener("input", updateComposer);
questionEl.addEventListener("keydown", (event) => {
  // isComposing: Enter may only be confirming a Vietnamese input method.
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    $("composer").requestSubmit();
  }
});

$("new-chat").addEventListener("click", () => show(null));
$("menu").addEventListener("click", () => {
  toggleSidebar(true);
  $("new-chat").focus();
});
$("backdrop").addEventListener("click", () => toggleSidebar(false));
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && sidebarEl.classList.contains("open")) {
    toggleSidebar(false);
    $("menu").focus();
  }
});

$("examples").append(
  ...EXAMPLES.map((text) => {
    const button = element("button", "", text);
    button.type = "button";
    button.addEventListener("click", () => ask(text));
    return element("li", "", button);
  }),
);

render();
questionEl.focus();
