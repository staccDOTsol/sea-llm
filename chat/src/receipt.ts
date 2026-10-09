import "./style.css";

/** One crekk transaction, read through /api/tx (Explorer cannot request v1
 * transactions). Every value is set with textContent. */
type Receipt = {
  signature: string; slot: number; blockTime: number | null; version: number | "legacy"; ok: boolean; error: unknown;
  fee: number; computeUnits: number | null; logs: string[] | null;
  accounts: { address: string; signer: boolean; writable: boolean }[];
  instructions: { program: string; programName: string | null; action: string | null; accounts: number; dataBytes: number; data: string }[];
};
const el = <K extends keyof HTMLElementTagNameMap>(tag: K, className?: string, text?: string) => {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
};
const short = (value: string) => `${value.slice(0, 6)}…${value.slice(-6)}`;

async function main() {
  const root = document.querySelector<HTMLElement>("#receipt")!;
  const signature = location.pathname.match(/^\/tx\/([1-9A-HJ-NP-Za-km-z]{64,88})$/)?.[1] ?? "";
  const nav = el("nav", "receipt-nav");
  const home = el("a", "wordmark", "STACCPAD"); home.href = "/";
  const brand = el("span", "chat-brand", "CHAT"); home.append(brand);
  const back = el("a", "nav-link", "BACK TO CHAT ↖"); back.href = "/#console";
  nav.append(home, back);
  const main = el("main", "receipt-page");
  const kicker = el("div", "section-no", "RECEIPT / CREKK / TX V1");
  const title = el("h1", undefined, "ONE TRANSACTION.");
  const sig = el("code", "receipt-signature", signature || "No signature in this link.");
  const status = el("p", "receipt-status", "Reading crekk…");
  main.append(kicker, title, sig, status);
  root.replaceChildren(nav, main);
  if (!signature) { status.textContent = "This link has no transaction signature."; return; }
  document.title = `Receipt ${short(signature)} — STACCPAD Chat`;

  let receipt: Receipt;
  try {
    const response = await fetch(`/api/tx/${signature}`);
    const data = await response.json();
    if (!response.ok) throw new Error(data.error ?? `HTTP ${response.status}`);
    receipt = data;
  } catch (error) {
    status.textContent = error instanceof Error ? error.message : String(error);
    status.classList.add("error");
    return;
  }

  status.textContent = receipt.ok ? "CONFIRMED ON CREKK" : `FAILED: ${JSON.stringify(receipt.error)}`;
  status.classList.toggle("ok", receipt.ok); status.classList.toggle("error", !receipt.ok);
  const facts = el("dl", "receipt-facts");
  const fact = (label: string, value: string) => { const row = el("div"); row.append(el("dt", undefined, label), el("dd", undefined, value)); facts.append(row); };
  fact("SLOT", receipt.slot.toLocaleString());
  fact("TIME", receipt.blockTime ? new Date(receipt.blockTime * 1000).toLocaleString() : "—");
  fact("COMPUTE UNITS", receipt.computeUnits?.toLocaleString() ?? "—");
  fact("FEE", `${(receipt.fee / 1e9).toFixed(6)} SOL (sponsored)`);
  fact("VERSION", String(receipt.version));
  fact("ACCOUNTS", String(receipt.accounts.length));

  const ixHead = el("h2", "receipt-subhead", "WHAT IT DID");
  const ixList = el("ol", "receipt-instructions");
  for (const ix of receipt.instructions) {
    const item = el("li");
    item.append(el("strong", undefined, ix.action ?? ix.programName ?? "Instruction"),
      el("span", undefined, `${ix.programName ?? short(ix.program)} · ${ix.accounts} accounts · ${ix.dataBytes} bytes`),
      el("code", undefined, ix.data + (ix.dataBytes > 48 ? "…" : "")));
    ixList.append(item);
  }
  const acHead = el("h2", "receipt-subhead", "ACCOUNTS");
  const acList = el("ol", "receipt-accounts");
  for (const account of receipt.accounts) {
    const item = el("li");
    item.append(el("code", undefined, account.address),
      el("span", undefined, [account.signer ? "SIGNER" : "", account.writable ? "WRITABLE" : "READ-ONLY"].filter(Boolean).join(" · ")));
    acList.append(item);
  }
  const note = el("p", "receipt-note",
    "Read from the crekk RPC with maxSupportedTransactionVersion 1. Solana Explorer can't show v1 transactions yet. The node keeps about 22 hours of history.");
  main.append(facts, ixHead, ixList, acHead, acList, note);
  if (receipt.logs?.length) {
    const logs = el("pre", "receipt-logs", receipt.logs.join("\n"));
    main.insertBefore(el("h2", "receipt-subhead", "LOGS"), note); main.insertBefore(logs, note);
  }
}
void main();
