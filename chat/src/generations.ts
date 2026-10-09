/** Public log of every chat with measured timings. Text is set with
 * textContent only: prompts and replies come from anyone. */
type Generation = {
  id: string; chat: string; stage: string; createdAt: string; prompt?: string; reply?: string; turns: number;
  promptTokens?: number; generatedTokens?: number; startedAt?: string; finishedAt?: string; seconds?: number;
  secondsPerToken?: number; contextTokens?: number; confirmedTransactions: number; queuePosition: number;
  explorer?: string; error?: string;
  progress?: { percent: number; finish: { lowSeconds: number; highSeconds: number } | null };
};
const el = <K extends keyof HTMLElementTagNameMap>(tag: K, className?: string, text?: string) => {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
};
const duration = (seconds: number) => seconds < 90 ? `${Math.round(seconds)} s` : seconds < 5400 ? `${(seconds / 60).toFixed(1)} min` : `${(seconds / 3600).toFixed(1)} h`;
const left = (range: { lowSeconds: number; highSeconds: number }) => {
  const low = Math.max(1, Math.floor(range.lowSeconds / 60)), high = Math.max(low, Math.ceil(range.highSeconds / 60));
  return low === high ? `~${high} min left` : `~${low}–${high} min left`;
};
const status = (g: Generation) => g.stage === "done" ? "FINISHED" : g.stage === "running" || g.stage === "setup"
  ? (g.progress ? `RUNNING · ${Math.floor(g.progress.percent)}%` : "RUNNING") : g.stage === "error" ? "STOPPED"
  : g.stage === "queued" ? (g.queuePosition ? `QUEUED #${g.queuePosition}` : "QUEUED") : g.stage.toUpperCase();

function render(list: HTMLElement, generations: Generation[]) {
  if (!generations.length) { list.replaceChildren(el("p", "muted", "No generations yet. Yours could be the first.")); return; }
  list.replaceChildren(...generations.map(g => {
    const row = el("article", "generation");
    const top = el("div", "generation-top");
    top.append(el("span", `generation-stage stage-${g.stage}`, status(g)), el("time", undefined, new Date(g.createdAt).toLocaleString()));
    const exchange = el("div", "generation-exchange");
    exchange.append(el("p", "generation-prompt", g.prompt ?? ""), el("p", "generation-reply", g.reply ? `→ ${g.reply}` : g.stage === "done" ? "→ (no text)" : ["error", "paused", "closed"].includes(g.stage) ? "→ stopped before a reply" : "→ …"));
    const facts = el("div", "generation-facts");
    const fact = (label: string, value?: string) => value && facts.append(el("span", undefined, `${label} ${value}`));
    fact("PROMPT", g.promptTokens !== undefined ? `${g.promptTokens} tok` : undefined);
    fact("REPLY", g.generatedTokens !== undefined ? `${g.generatedTokens} tok` : undefined);
    fact(g.stage === "done" ? "TOOK" : ["error", "paused", "closed"].includes(g.stage) ? "STOPPED AFTER" : "ELAPSED", g.seconds !== undefined ? duration(g.seconds)
      : g.startedAt ? duration((Date.now() - Date.parse(g.startedAt)) / 1000) : undefined);
    if (g.progress?.finish && g.stage === "running") facts.append(el("span", "generation-eta", left(g.progress.finish)));
    fact("TXS", g.confirmedTransactions ? g.confirmedTransactions.toLocaleString() : undefined);
    const links = el("div", "generation-links");
    const chat = el("a", undefined, "OPEN CHAT ↗"); chat.href = g.chat; links.append(chat);
    if (g.explorer) { const state = el("a", undefined, "ON-CHAIN STATE ↗"); state.href = g.explorer; state.target = "_blank"; state.rel = "noreferrer"; links.append(state); }
    row.append(top, exchange, facts, links);
    return row;
  }));
}

export async function attachGenerations() {
  const list = document.querySelector<HTMLElement>("#generations-list");
  if (!list) return;
  const refresh = async () => {
    try {
      const response = await fetch("/api/generations");
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      render(list, (await response.json()).generations as Generation[]);
    } catch {
      if (!list.children.length) list.replaceChildren(el("p", "muted", "The generation log is unavailable right now."));
    }
  };
  await refresh();
  setInterval(refresh, 30_000);
}
