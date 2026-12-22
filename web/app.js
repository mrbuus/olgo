const TEXT = {
  en: {
    other: "Монгол", label: "Search your files", legend: "Search by", hybrid: "both", keyword: "words", vector: "meaning",
    ready: (s) => `${s.files} files, ${s.passages} passages`, empty: "Nothing is indexed yet. Run: olgo add FOLDER",
    none: "Nothing found.", found: (n, ms) => `${n} files in ${ms} ms`, read: (t) => `Read as: ${t}. `,
    line: (n) => `line ${n}`, page: (n) => `page ${n}`, words: (n) => `words: ${n}`, meaning: (n) => `meaning: ${n}`,
    token: "Open the link that olgo printed in the terminal.", down: "Olgo is not running.",
  },
  mn: {
    other: "English", label: "Файлаасаа хайх", legend: "Хайх арга", hybrid: "хоёулаа", keyword: "үгээр", vector: "утгаар",
    ready: (s) => `${s.files} файл, ${s.passages} хэсэг`, empty: "Индекс хоосон байна. Ажиллуулах команд: olgo add ХАВТАС",
    none: "Юу ч олдсонгүй.", found: (n, ms) => `${n} файл, ${ms} мс`, read: (t) => `Ингэж уншлаа: ${t}. `,
    line: (n) => `${n}-р мөр`, page: (n) => `${n}-р хуудас`, words: (n) => `үгээр: ${n}`, meaning: (n) => `утгаар: ${n}`,
    token: "Терминалд гарсан холбоосыг нээнэ үү.", down: "Olgo ажиллахгүй байна.",
  },
};
const $ = (id) => document.getElementById(id);

// Take the token out of the address bar so that it does not end up in a screenshot.
if (location.hash.length > 1) {
  sessionStorage.setItem("token", location.hash.slice(1));
  history.replaceState(null, "", "/");
}
let language = localStorage.getItem("language") ?? (navigator.language.startsWith("mn") ? "mn" : "en");
let show = () => {};

async function api(path) {
  let response;
  try {
    response = await fetch(path, { headers: { "X-Olgo-Token": sessionStorage.getItem("token") ?? "" } });
  } catch {
    throw "down";
  }
  if (!response.ok) throw response.status === 401 ? "token" : "down";
  return response.json();
}

// File names and text only ever become text nodes, never markup.
function element(tag, className, ...children) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  node.append(...children);
  return node;
}

function card(hit) {
  const t = TEXT[language];
  const cut = hit.path.lastIndexOf("/") + 1;
  const place = hit.page ? t.page(hit.line) : t.line(hit.line);
  const ranks = [hit.keyword_rank && t.words(hit.keyword_rank), hit.vector_rank && t.meaning(hit.vector_rank)];
  return element("li", "",
    element("h2", "", hit.path.slice(cut), element("span", "", place)),
    element("div", "path", hit.path.slice(0, cut)),
    element("p", "text", ...hit.snippet.map((s) => (s.hit ? element("mark", "", s.text) : s.text))),
    element("div", "why", ranks.filter(Boolean).join(", ")));
}

function display(status, hits = []) {
  show = () => {
    $("status").textContent = status(TEXT[language]);
    $("results").replaceChildren(...hits.map(card));
  };
  show();
}

let latest = 0;
async function search() {
  const turn = ++latest;
  const q = $("q").value.trim();
  try {
    if (!q) {
      const s = await api("/api/status");
      if (turn === latest) display((t) => (s.passages ? t.ready(s) : t.empty));
      return;
    }
    const mode = document.querySelector("input[name=mode]:checked").value;
    const { answer, ms } = await api(`/api/search?mode=${mode}&q=${encodeURIComponent(q)}`);
    if (turn !== latest) return;
    display((t) => (answer.read_as ? t.read(answer.read_as) : "") +
      (answer.hits.length ? t.found(answer.hits.length, Math.max(1, Math.round(ms))) : t.none), answer.hits);
  } catch (reason) {
    if (turn === latest) display((t) => t[reason] ?? String(reason));
  }
}

function translate() {
  const t = TEXT[language];
  document.documentElement.lang = language;
  for (const id of ["label", "legend", "hybrid", "keyword", "vector"]) $(id).textContent = t[id];
  $("language").textContent = t.other;
  $("language").lang = language === "en" ? "mn" : "en";
  show();
}

$("language").addEventListener("click", () => {
  language = language === "en" ? "mn" : "en";
  localStorage.setItem("language", language);
  translate();
});
$("form").addEventListener("submit", (event) => { event.preventDefault(); search(); });
$("modes").addEventListener("change", search);
let timer;
$("q").addEventListener("input", () => { clearTimeout(timer); timer = setTimeout(search, 200); });
translate();
search();
