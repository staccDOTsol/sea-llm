import "./style.css";
import { Buffer } from "buffer/";

// Pump and Solana browser SDKs expect the Node Buffer global.
Object.assign(globalThis, { Buffer });

document.querySelector<HTMLDivElement>("#app")!.innerHTML = `
  <a class="skip-link" href="#console">Skip to chat</a><nav><a class="wordmark" href="#">STACCPAD<span class="chat-brand">CHAT</span></a><span class="nav-note" id="network-note">CHAT.STACCPAD.FUN / CHECKING CHAIN</span><a class="nav-link" href="#market">TRADE ↘</a><a class="nav-link" href="#fine-print">FINE PRINT ↘</a><a class="nav-link" href="#console">CHAT ↘</a><a class="nav-link" href="#generations">LOG ↘</a><a class="nav-link nav-wide" href="https://crekklane.xyz" target="_blank" rel="noreferrer">CREKKLANE ↗</a><a class="nav-link" href="https://github.com/staccDOTsol/break-solana-chat" target="_blank" rel="noreferrer">SOURCE ↗</a></nav>
  <main>
    <section class="hero">
      <div class="eyebrow"><span class="dot"></span> A SOCIAL EXPERIMENT, ON CREKK</div>
      <h1>INFERENCE.<br>WITHOUT A<br><span class="outline">KILL SWITCH.</span></h1>
      <div class="hero-bottom"><p><span id="hero-network">Qwen3-8B, checking chain deployment.</span><br><span id="hero-chain-note">Checking the active chat chain.</span> STACC covers chat transactions.<br>Honest status: crekk is one validator on one server we run, so there is still a kill switch. A reply takes about 20–30 minutes.</p><div class="hero-actions"><a class="button" href="#market">TRADE CHAT <span>↘</span></a><a class="button secondary-hero" href="#console">TALK TO THE MODEL <span>↘</span></a></div></div>
      <div class="hero-stamp">OPEN<br>WEIGHTS.<br>BARE<br>TEETH.</div>
    </section>
    <div class="deployment-strip" aria-label="Model deployment"><div><strong>8.19B</strong><span>PARAMETERS</span></div><div><strong>569</strong><span>WEIGHT ACCOUNTS</span></div><div><strong>36</strong><span>TRANSFORMER LAYERS</span></div><div class="deployment-live"><span class="dot"></span><span id="deployment-label">CHECKING CHAIN</span><a id="registry-link" href="#receipts">VERIFY ↗</a></div></div>
    <section class="receipts" id="fine-print"><div class="section-no">00 / THE FINE PRINT</div><h2>WHAT’S ACTUALLY TRUE.<br>AS OF OCTOBER 9, 2026.</h2><p class="generations-note">Numbers here are measured, and they move. The public log below has the real time of every chat.</p><div class="receipt-list"><div><span>01</span><h3>Slow, and getting faster.</h3><p>October 7: the first reply took about 10 hours for a 13-token prompt. October 9: about 1.5 minutes per token one at a time, and whole prompts now run through the model as one batch. A short exchange takes about 20–30 minutes today, longer when several chats share the validator.</p></div><div><span>02</span><h3>One validator. Ours.</h3><p>crekk is our fork of Solana’s Agave validator, run as a single validator on one rented server. It is not Solana mainnet, and nobody else validates it yet. If that server goes down, chat goes down with it.</p></div><div><span>03</span><h3>Quantized, not original.</h3><p>All 8.19B parameters are on-chain, stored as 4-bit weights in groups of 128. Matrix math uses 8-bit activations. Replies can differ from the original Qwen3-8B.</p></div><div><span>04</span><h3>Receipts expire.</h3><p>The node keeps about 22 hours of transaction history, so receipts from older runs expire. Model weights and session state stay on-chain.</p></div><div><span>05</span><h3>The token is live.</h3><p>CHAT launched on Solana mainnet through Pump on October 9. Its image is a live screenshot of the latest finished chat, and the market panel below reads Solana mainnet through our RPC proxy. It’s a memecoin: no revenue share, no promises.</p></div><div><span>06</span><h3>Every chat is public.</h3><p>Prompts, replies, timings and on-chain links are listed in the public log. Don’t type anything private. Several chats run at once and more wait in line; they share one validator, so each one slows down when it’s busy. Replies are capped at 8 tokens.</p></div></div></section>
    <section class="market-section" id="market" aria-labelledby="market-heading">
      <div class="market-heading"><div><div class="section-no">01 / SOLANA MAINNET</div><h2 id="market-heading">TRADE THE TOKEN.</h2><p>CHAT is live on Pump. Buy or sell it with your own Solana wallet; the panel below reads Solana mainnet through our RPC proxy. The model itself runs on crekk, a separate chain, further down the page.</p></div><div class="market-mint"><span>CHAT / SOLANA MAINNET MINT</span><code>DxNXApfiPXYcobrM3NsePAXMDYyaPgB8jfK4yc9ichat</code><button type="button" id="copy-model-mint">COPY ADDRESS ↗</button><a href="https://pump.fun/coin/DxNXApfiPXYcobrM3NsePAXMDYyaPgB8jfK4yc9ichat" target="_blank" rel="noreferrer">OPEN ON PUMP ↗</a></div></div>
      <div id="model-market"><p>Loading mainnet market…</p></div>
      <div class="market-boundary"><strong id="trade-chain-title">TRADE + CHAT.</strong><span id="trade-chain-note">Trades sign on Solana mainnet. Checking the active chat chain.</span><a href="#console">OPEN MODEL CHAT ↗</a></div>
    </section>
    <section class="console-section" id="console">
      <div class="console-title"><div><div class="section-no">02 / THE EXPERIMENT</div><h2>TALK TO<br>THE MACHINE.</h2></div><div class="network-pill" id="network-pill"><span class="dot"></span> <span id="network-pill-label">CHECKING CHAIN / TX V1</span></div></div>
      <div class="console-shell">
        <aside>
          <div class="label">THE MODEL</div><h3>Qwen3-8B<span class="model-subtitle">ALL 36 LAYERS. ON-CHAIN. 4-BIT.</span></h3>
          <div class="sponsor-card"><span>↗</span><div><strong>THIS ONE’S ON STACC.</strong><p>Rent and transaction fees are sponsored. No wallet required.</p></div></div>
          <div class="label">CONNECTION</div><div id="status" role="status">CONNECTING…</div>
          <div class="label">CHAT LINK</div><a id="session-link" class="session-address"><code id="authority">Starts with your first message</code></a>
          <button id="share" class="text-button share-button" type="button" hidden>COPY CHAT LINK ↗</button>
          <button id="start" class="button secondary" disabled>NEW CHAT <span>+</span></button>
          <div class="label">CONFIRMED WORK</div><div id="grid" class="tx-grid" aria-label="Confirmed transaction activity"></div><div id="metrics">0 TRANSACTIONS</div>
          <details class="receipt-details"><summary>View transaction receipts <span>↗</span></summary><ol id="receipt-list"><li class="muted">Receipts appear as your message runs.</li></ol></details>
          <a id="program-link" class="program-link" href="#receipts" target="_blank" rel="noreferrer">INSPECT THE PROGRAM ↗</a>
        </aside>
        <div class="chat">
          <div class="chat-topbar"><span><i class="dot"></i> <span id="chat-mode">SPONSORED SESSION</span></span><span id="chat-state">READY WHEN YOU ARE</span></div>
          <div id="messages" class="messages" aria-live="polite" aria-relevant="additions text"><div class="welcome"><span aria-hidden="true">✳</span><div class="label">NO API KEY. NO WALLET.</div><h3>YOUR WORDS.<br>ON-CHAIN COMPUTE.</h3><p>Send a message to the full Qwen3-8B model with 4-bit weights. Every step of its work runs as a real transaction on crekk, our single-validator chain, with receipts you can inspect. Expect 20–30 minutes per reply. Chats are public.</p><div class="prompt-suggestions"><button type="button" data-prompt="Hello!">Say hello ↗</button><button type="button" data-prompt="What is Solana?">Ask about Solana ↗</button></div></div></div>
          <section id="run-panel" class="run-panel" hidden aria-label="Live inference progress">
            <div class="run-estimates"><div><span>OVERALL WORK</span><strong id="run-percent">0.00%</strong></div><div><span id="next-token-label">FIRST REPLY TOKEN</span><strong id="next-token-eta">Estimating…</strong></div><div><span>FINISH IN</span><strong id="finish-eta">Estimating…</strong></div></div>
            <progress id="overall-progress" max="100" value="0" aria-label="Overall confirmed inference work"></progress>
            <p id="estimate-note" class="estimate-note">Measuring confirmed work…</p>
            <div class="run-heading"><strong id="run-title">Preparing your session</strong><span id="elapsed">0:00</span></div><div id="layer-grid" class="layer-grid" aria-label="Current token’s transformer layers"></div><div class="run-foot"><span id="run-detail">Your progress is saved automatically.</span><button id="pause" class="text-button" type="button">PAUSE</button></div>
          </section>
          <div id="progress" role="status">Connecting to the sponsored chat service…</div>
          <form id="prompt-form"><label class="sr-only" for="prompt">Your message</label><textarea id="prompt" placeholder="Ask the model something…" rows="2" maxlength="2000" disabled></textarea><button id="send" aria-label="Send message" disabled>↗</button></form>
          <div class="composer-options"><label for="output-length">RESPONSE LENGTH <select id="output-length"><option value="1">1 token</option><option value="4" selected>4 tokens</option><option value="8">8 tokens</option></select></label><span>ENTER TO SEND / SHIFT + ENTER FOR A NEW LINE</span></div>
          <p class="execution-note">Today a short exchange takes about 20–30 minutes: your whole message runs through the model as one batch, then each reply token takes about 1–2 minutes. Your run continues if you leave this tab; copy the chat link to come back. <span id="execution-network-note">Prompts and model state are recorded on-chain.</span></p>
        </div>
      </div>
    </section>
    <section class="receipts generations" id="generations"><div class="section-no">03 / EVERY GENERATION</div><h2>PUBLIC LOG.<br>MEASURED, NOT PROMISED.</h2><p class="generations-note">Every chat on this service is public. Each entry shows when it started, how long it took and how many transactions it confirmed, with links to the chat and its on-chain session state.</p><div id="generations-list" class="generation-list"><p class="muted">Loading the log…</p></div></section>
    <section class="receipts" id="receipts"><div class="section-no">04 / SHOW THE WORK</div><h2>CLAIMS ARE CHEAP.<br>EXECUTION HAS RECEIPTS.</h2><div class="receipt-list"><div><span>01</span><h3>The complete model</h3><p>Qwen/Qwen3-8B. All 36 layers and 151,936 vocabulary entries retained. 569 weight accounts. Weights are 4-bit in groups of 128; activations are 8-bit inside matrix math. The manifest pins the source revision and each payload hash.</p></div><div><span>02</span><h3>Sponsored by STACC</h3><p>Session rent and transaction fees are covered by the experiment. Open the page, send a message, and follow the work. <span id="sponsor-network-note">No chain-native SOL hunting.</span></p></div><div><span>03</span><h3>Every step inspectable</h3><p>The server schedules signed transactions and saves your run. Model arithmetic happens in the deployed program. Each confirmed step has a receipt, but the node keeps only about 22 hours of transaction history, so early receipts from a long run expire.</p></div></div></section>
    <div class="ticker"><span>A SOCIAL EXPERIMENT, ON CREKK</span><b>✳</b><span>BUILT DIFFERENT</span><b>✳</b><span>NO PROVIDER PERMISSION</span><b>✳</b><span>REAL WEIGHTS, 4-BIT</span><b>✳</b><span>ONE VALIDATOR, FOR NOW</span><b>✳</b><span>EVERY CHAT PUBLIC</span><b>✳</b></div>
    <section class="receipts" id="how"><div class="section-no">05 / HOW WE DID IT</div><h2>TINY TEAM.<br>ONE SERVER.<br>NO GPU.</h2><div class="receipt-list"><div><span>01</span><h3>The box</h3><p>We are not a lab. Qwen3-8B (8.19B parameters, 36 layers) runs on crekk, our fork of Solana’s Agave validator: one validator on one rented server with a 24-core AMD EPYC and 62 GB of RAM. Not mainnet.</p></div><div><span>02</span><h3>The work</h3><p>The weights live in 569 accounts, about 4.2 GB at 4-bit. The math runs inside an on-chain SBF program on the CPU, with no SIMD and no GPU. Every step is a transaction. One token costs about 88 billion compute units.</p></div><div><span>03</span><h3>The limits</h3><p>We raised what we could: the per-transaction compute cap, the block limit, 256 MiB of account data per transaction, 32 banking threads. Some limits remain: one 151 ms slot per transaction, 64 addresses per transaction, 10 MiB per account. Speed so far: 43 minutes per token at first, about 1.5 now.</p></div></div></section>
    <section class="receipts" id="hypothesis"><div class="section-no">06 / HYPOTHESIS. NOT A ROADMAP.</div><h2>WHAT IF<br>THE FOUNDATION<br>WANTED GLM-5.3?</h2><p class="generations-note">Our guess, not their plan. Nobody at the Solana Foundation has said they want this. GLM-5.3 is Z.ai’s open-weight model: 744B parameters, about 40B used per token, 1M-token context.* That is about 90x our model on disk but only about 5x our work per token. Our estimate.</p><div class="receipt-list"><div><span>01</span><h3>A matmul syscall</h3><p>Integer dot products are exact and order-independent, so CPU and GPU validators land on the same bits. In SBF, each multiply-add costs us about 13 compute units. Scales, softmax and expert routing would still need a deterministic spec.</p></div><div><span>02</span><h3>A weights registry</h3><p>Bigger accounts, or hashed weight blobs loaded once and pinned. At today’s 10 MiB cap, a 4-bit GLM-5.3 is roughly 37,000 or more accounts. Estimate.</p></div><div><span>03</span><h3>Chained scheduling</h3><p>Dependent steps run back to back inside one slot instead of one per slot. Each layer touches only the experts it picks: 8 of 256, plus one shared.</p></div><div><span>04</span><h3>An inference cluster</h3><p>A dedicated SVM chain or rollup on bigger hardware, settling to mainnet. GPU validators optional: exact integer math gives the same answer either way.</p></div><div><span>05</span><h3>Stake-funded compute</h3><p>Delegation pays for the hardware. Users pay close to nothing.</p></div><div><span>06</span><h3>“Easy” is relative</h3><p>None of that is easy: protocol changes, validator buy-in, real hardware. But we got 8B running with a fork and one box.</p></div></div><p class="footnote">*Z.ai’s GLM-5 figures; 5.3 keeps that expert layout. Ratios and account counts are our estimates, not benchmarks.</p></section>
    <section class="manifesto" id="manifesto">
      <div class="section-no">07 / THE THESIS</div>
      <div><h2>BUILT DIFFERENT.<br>OBVIOUS IN<br><em>HINDSIGHT.</em></h2><p class="big-copy">Look, people: Solana is built different. It’ll all have been so obvious in hindsight. iykyk. Most of you skip those phrases from Solana core devs. We don’t.</p>
      <ol class="thesis-steps">
        <li><span>01 / HEAR US OUT</span><h3>Assume the accounts model was built for this, and nothing else.</h3><p>Stateless programs, fat accounts, parallel reads on data that never changes: that’s a weight registry with a scheduler, not a bank. 569 accounts hold 4.2 GB of Qwen. Each block of rows is its own transaction, and the weights are read-only, so they land side by side. The 10 MiB account cap, the lock rules, “pass in only what you touch”: under this assumption those were the product constraints, and DeFi was the demo. crekk raising the compute cap just points the machine at the job it was cut for. A provocation, not a history lesson; nobody told us that was the plan.</p></li>
        <li><span>02 / THE TOLLBOOTH</span><h3>The meter is the moat, and the meter is a switch.</h3><p>Today the frontier sits behind metered APIs in one jurisdiction. OpenAI. Anthropic. Whoever comes next. Every reply is a billed event, the bill funds the next closed training run, and the same meter is what gets pulled when someone wants a country, a developer or a use switched off: change the terms, revoke the key, geo-block the region, export-control the chips. Open weights cracked the easy half. Who runs them is the hard half.</p></li>
        <li><span>03 / FLIP WHO PAYS</span><h3>The user pays $0 of invented gas.</h3><p>crekk’s SOL has no market price, and STACC sponsors every transaction, so a chat costs you nothing and needs no wallet, key or account. At scale the hardware is paid by stake and by whoever bothers to validate. No invoice, no API key, no terms of service to weaponize.</p></li>
        <li><span>04 / EVERY REPLICA RECOMPUTES</span><h3>The kill switch becomes a headcount, not a design.</h3><p>Solana’s validator set is permissionless by design, and every node that replays the ledger re-executes every matmul and lands on the same token. Integer math is exact. Sanction a box in one country and another one recomputes the reply. There is no key to revoke.</p></li>
        <li><span>05 / HONEST STATUS</span><h3>Today it’s n = 1, and that one is us.</h3><p>One validator on one rented EPYC. Receipts expire after about 22 hours, replies cap at 8 tokens, and “hi” takes about 25 minutes. Permissionless is the rule, not yet the set: until a second operator recomputes these weights without asking us, the switch has moved desks, not disappeared.</p></li>
        <li><span>06 / THE RELEASE</span><h3>Bullish on the release, not the server.</h3><p>We ship the ugly proof in public and hand it over. The $0 user, the recomputed token and the code are out there now. A well-funded operator doesn’t have to invent the property; they have to show up with boxes. The hard part was proving it could run at all. That part’s done.</p></li>
      </ol>
      <p>This project pairs a full Qwen3-8B deployment on crekk, a dedicated Solana fork, with CHAT, a memecoin live on Solana mainnet whose image is the model’s latest finished chat. Make the work inspectable. Make the interface replaceable. <a class="thesis-cta" href="https://github.com/staccDOTsol/break-solana-chat" target="_blank" rel="noreferrer">Fork the experiment, run a second validator ↗</a></p>
      <div class="thesis-label">MANIFESTO / INDEPENDENT ON-CHAIN MODEL EXECUTION</div></div>
    </section>
    <section class="economics">
      <div class="economics-number">23,000<span>TESTNET SOL / EARLIER STACC CHALLENGE</span></div>
      <div><h2>IMAGINE THE<br>FOUNDATION<br>BARED ITS TEETH.</h2><p>The earlier testnet run used test SOL to test the machinery. What could the Foundation do with a deliberate mainnet commitment?</p><p class="spaced">N E G L I G I B L E.</p><p>That is the target for additional user cost. Sponsor execution. Fund storage deposits. Remove the provider’s tollbooth. Validators still consume resources; the user does not have to carry the bill.</p><a href="https://solana.com/news/announcing-the-solana-foundation-delegation-strategy" target="_blank" rel="noreferrer" class="footnote">Historical scale: the Foundation announced a 100M SOL delegation commitment in 2020. This is not a claim about its current treasury. ↗</a></div>
    </section>
  </main><footer><a class="wordmark" href="#">STACCPAD<span class="chat-brand">CHAT</span></a><p>A SOCIAL EXPERIMENT, ON CREKK. BUILT BY STACC. FOR A WORLD THAT DOESN’T ASK FOR AN API KEY.</p><a href="https://crekklane.xyz" target="_blank" rel="noreferrer">CREKKLANE: BRIDGE TO CREKK ↗</a><a href="https://github.com/staccDOTsol/break-solana-chat">FORK THE EXPERIMENT ↗</a></footer>`;

for (let i = 0; i < 64; i++)
  document.querySelector("#grid")!.appendChild(document.createElement("i"));

for (let i = 0; i < 36; i++) {
  const cell = document.createElement("i"); cell.title = `Layer ${i + 1}`;
  document.querySelector("#layer-grid")!.append(cell);
}
// The service sponsors and resumes real on-chain work; it never fabricates output.
import("./generations.ts").then((m) => m.attachGenerations()).catch(() => {});
import("./session.ts")
  .then((m) => m.attachConsole())
  .catch((error) => {
    document.querySelector("#status")!.textContent = "SETUP REQUIRED";
    document.querySelector("#progress")!.textContent = String(
      error instanceof Error ? error.message : error,
    );
  });

const mintAddress = "DxNXApfiPXYcobrM3NsePAXMDYyaPgB8jfK4yc9ichat";
document.querySelector<HTMLButtonElement>("#copy-model-mint")?.addEventListener("click", async () => {
  const button = document.querySelector<HTMLButtonElement>("#copy-model-mint")!;
  try { await navigator.clipboard.writeText(mintAddress); button.textContent = "COPIED ✓"; }
  catch { button.textContent = mintAddress; }
});
void import("./market/index.tsx")
  .then(({ mountMarket }) => mountMarket(document.querySelector<HTMLElement>("#model-market")!))
  .catch((error) => { document.querySelector("#model-market")!.textContent = `Mainnet market unavailable: ${error instanceof Error ? error.message : String(error)}`; });
