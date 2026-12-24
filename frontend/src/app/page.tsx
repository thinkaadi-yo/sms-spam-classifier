"use client";

import { useState } from "react";

type Prediction = {
  prediction: "spam" | "ham";
  is_spam: boolean;
  decision_score: number;
};

const examples = [
  {
    label: "Promotional spam",
    message:
      "Congratulations! You have won a free iPhone. Claim your prize now by clicking this link!",
  },
  {
    label: "Normal conversation",
    message:
      "Hey, are we still meeting for lunch today? Let me know when you reach.",
  },
];

function Icon({
  name,
  size = 20,
}: {
  name: string;
  size?: number;
}) {
  const common = {
    width: size,
    height: size,
    viewBox: "0 0 24 24",
    fill: "none",
    stroke: "currentColor",
    strokeWidth: 1.7,
    strokeLinecap: "round" as const,
    strokeLinejoin: "round" as const,
    "aria-hidden": true as const,
  };

  const paths: Record<string, React.ReactNode> = {
    shield: <><path d="M12 22s8-4 8-11V5l-8-3-8 3v6c0 7 8 11 8 11Z"/><path d="m9 12 2 2 4-4"/></>,
    grid: <><rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/><rect x="3" y="14" width="7" height="7" rx="1.5"/></>,
    scan: <><path d="M4 8V5a1 1 0 0 1 1-1h3M16 4h3a1 1 0 0 1 1 1v3M20 16v3a1 1 0 0 1-1 1h-3M8 20H5a1 1 0 0 1-1-1v-3"/><path d="M4 12h16"/></>,
    clock: <><circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/></>,
    activity: <><path d="M3 12h4l3-8 4 16 3-8h4"/></>,
    arrow: <><path d="M7 17 17 7M7 7h10v10"/></>,
    copy: <><rect x="8" y="8" width="12" height="12" rx="2"/><path d="M16 8V5a2 2 0 0 0-2-2H5a2 2 0 0 0-2 2v9a2 2 0 0 0 2 2h3"/></>,
    check: <path d="m5 12 4 4L19 6"/>,
    alert: <><circle cx="12" cy="12" r="9"/><path d="M12 8v4m0 4h.01"/></>,
    send: <><path d="m22 2-7 20-4-9-9-4 20-7Z"/><path d="M22 2 11 13"/></>,
    spark: <><path d="m12 3 1.9 5.8L20 11l-6.1 2.2L12 19l-1.9-5.8L4 11l6.1-2.2L12 3Z"/><path d="m19 14 1.2 2.8L23 18l-2.8 1.2L19 22l-1.2-2.8L15 18l2.8-1.2L19 14Z"/></>,
    lock: <><rect x="4" y="10" width="16" height="11" rx="2"/><path d="M8 10V7a4 4 0 1 1 8 0v3"/></>,
  };

  return <svg {...common}>{paths[name] ?? paths.spark}</svg>;
}

export default function Home() {
  const [message, setMessage] = useState("");
  const [result, setResult] = useState<Prediction | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [copied, setCopied] = useState(false);

  async function analyzeMessage() {
    if (!message.trim()) {
      setError("Please enter a message before analyzing.");
      return;
    }

    setLoading(true);
    setError("");
    setResult(null);

    try {
      const response = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: message.trim() }),
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "Prediction failed.");
      }

      setResult(data);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Something went wrong. Please try again."
      );
    } finally {
      setLoading(false);
    }
  }

  function handleExample(text: string) {
    setMessage(text);
    setResult(null);
    setError("");
  }

  async function copyResult() {
    if (!result) return;

    await navigator.clipboard.writeText(
      `Message classification: ${result.prediction.toUpperCase()}\nDecision score: ${result.decision_score.toFixed(4)}`
    );

    setCopied(true);
    window.setTimeout(() => setCopied(false), 1800);
  }

  return (
    <main className="dashboard">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-icon"><Icon name="shield" size={23} /></div>
          <div>
            <div className="brand-name">SMS<span>SHIELD</span></div>
            <div className="brand-caption">INTELLIGENCE PLATFORM</div>
          </div>
        </div>

        <div className="side-label">WORKSPACE</div>
        <nav className="navigation">
          <a className="nav-item active" href="#dashboard">
            <Icon name="grid" size={18} /> Dashboard
          </a>
          <a className="nav-item" href="#analyzer">
            <Icon name="scan" size={18} /> Message analyzer
          </a>
          <a className="nav-item" href="#model">
            <Icon name="activity" size={18} /> Model information
          </a>
        </nav>

        <div className="sidebar-bottom">
          <div className="side-label">SYSTEM STATUS</div>
          <div className="system-status">
            <span className="status-dot" />
            <div>
              <strong>Prediction engine</strong>
              <span>Ready for analysis</span>
            </div>
          </div>
          <div className="sidebar-note">
            <Icon name="lock" size={15} />
            <span>Messages are processed by your ML model.</span>
          </div>
          <div className="sidebar-footer">SMS SHIELD <span>v1.0.0</span></div>
        </div>
      </aside>

      <section className="main-area" id="dashboard">
        <header className="topbar">
          <div className="breadcrumb">WORKSPACE <span>/</span> OVERVIEW</div>
          <div className="topbar-right">
            <span className="live-indicator"><span className="status-dot" /> SYSTEM ONLINE</span>
            <div className="avatar">AI</div>
          </div>
        </header>

        <div className="content">
          <section className="welcome">
            <div>
              <div className="eyebrow"><span /> MACHINE LEARNING SECURITY</div>
              <h1>Message <span>Intelligence.</span></h1>
              <p>Separate genuine conversations from unwanted messages using machine learning.</p>
            </div>
            <div className="welcome-mark"><Icon name="shield" size={54} /></div>
          </section>

          <section className="stats-grid" id="model">
            <article className="stat-card">
              <div className="stat-top"><span>MODEL ARCHITECTURE</span><Icon name="activity" size={18} /></div>
              <div className="stat-value">LinearSVC</div>
              <div className="stat-description"><span className="mini-dot blue" /> TF-IDF + Support Vector Machine</div>
            </article>
            <article className="stat-card">
              <div className="stat-top"><span>DECISION THRESHOLD</span><Icon name="scan" size={18} /></div>
              <div className="stat-value">0.00</div>
              <div className="stat-description">Classification boundary</div>
            </article>
            <article className="stat-card">
              <div className="stat-top"><span>API STATUS</span><Icon name="activity" size={18} /></div>
              <div className="stat-value status-value"><span className="status-dot" /> Operational</div>
              <div className="stat-description">Connected through server proxy</div>
            </article>
          </section>

          <section className="workspace-grid" id="analyzer">
            <article className="analyzer-card">
              <div className="section-heading">
                <div>
                  <div className="eyebrow">01 / INPUT</div>
                  <h2>Analyze a message</h2>
                  <p>Paste an SMS message below to inspect its classification.</p>
                </div>
                <div className="heading-icon"><Icon name="scan" size={21} /></div>
              </div>

              <label className="input-label" htmlFor="sms-message">MESSAGE CONTENT</label>
              <div className="textarea-wrap">
                <textarea
                  id="sms-message"
                  value={message}
                  onChange={(event) => {
                    setMessage(event.target.value);
                    setResult(null);
                    setError("");
                  }}
                  placeholder="Type or paste your SMS message here..."
                  maxLength={5000}
                  onKeyDown={(event) => {
                    if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
                      analyzeMessage();
                    }
                  }}
                />
                <div className="textarea-footer">
                  <span><Icon name="lock" size={13} /> Your message is sent securely to the API</span>
                  <span>{message.length.toLocaleString()} / 5,000</span>
                </div>
              </div>

              <div className="examples">
                <span className="input-label">TRY AN EXAMPLE</span>
                <div className="example-buttons">
                  {examples.map((example) => (
                    <button
                      key={example.label}
                      className="example-button"
                      onClick={() => handleExample(example.message)}
                      type="button"
                    >
                      <Icon name="spark" size={14} /> {example.label}
                    </button>
                  ))}
                </div>
              </div>

              <button
                className="analyze-button"
                onClick={analyzeMessage}
                disabled={loading || !message.trim()}
                type="button"
              >
                {loading ? (
                  <><span className="spinner" /> Analyzing message...</>
                ) : (
                  <><Icon name="scan" size={18} /> Analyze message <Icon name="arrow" size={17} /></>
                )}
              </button>
              <div className="keyboard-hint">POWERED BY YOUR TRAINED ML PIPELINE <span>CTRL + ENTER</span></div>

              {error && (
                <div className="error-box" role="alert">
                  <Icon name="alert" size={18} /> {error}
                </div>
              )}
            </article>

            <article className="result-card">
              <div className="section-heading">
                <div>
                  <div className="eyebrow">02 / OUTPUT</div>
                  <h2>Analysis result</h2>
                  <p>Your model&apos;s prediction appears here.</p>
                </div>
                <div className="heading-icon"><Icon name="activity" size={21} /></div>
              </div>

              {!result && !loading && (
                <div className="empty-result">
                  <div className="empty-illustration">
                    <div className="empty-ring ring-one" />
                    <div className="empty-ring ring-two" />
                    <div className="empty-shield"><Icon name="shield" size={38} /></div>
                  </div>
                  <h3>Awaiting analysis</h3>
                  <p>Submit a message to see the machine learning model&apos;s prediction.</p>
                  <div className="empty-line"><span /> READY FOR INPUT <span /></div>
                </div>
              )}

              {loading && (
                <div className="empty-result">
                  <div className="loading-orbit"><div /></div>
                  <h3>Analyzing message</h3>
                  <p>Sending text through the TF-IDF and LinearSVC pipeline.</p>
                  <div className="empty-line"><span /> PROCESSING <span /></div>
                </div>
              )}

              {result && (
                <div className={`prediction-result ${result.is_spam ? "spam-result" : "ham-result"}`}>
                  <div className="result-symbol">
                    <Icon name={result.is_spam ? "alert" : "check"} size={31} />
                  </div>
                  <div className="result-kicker">CLASSIFICATION COMPLETE</div>
                  <div className="prediction-label">{result.is_spam ? "SPAM DETECTED" : "MESSAGE IS SAFE"}</div>
                  <p>{result.is_spam
                    ? "This message has been classified as unwanted or potentially deceptive."
                    : "This message has been classified as a legitimate conversation."
                  }</p>
                  <div className="score-panel">
                    <div className="score-heading">
                      <span>DECISION SCORE</span>
                      <strong>{result.decision_score.toFixed(4)}</strong>
                    </div>
                    <div className="score-track"><div className="score-zero" /></div>
                    <div className="score-scale"><span>HAM ←</span><span>0.00</span><span>→ SPAM</span></div>
                    <div className="score-explanation">Scores at or above zero are classified as spam.</div>
                  </div>
                  <button className="copy-button" onClick={copyResult} type="button">
                    <Icon name={copied ? "check" : "copy"} size={15} />
                    {copied ? "Copied result" : "Copy result"}
                  </button>
                </div>
              )}
            </article>
          </section>

          <footer className="page-footer">
            <span>SMS SHIELD <span className="footer-muted">· ML-POWERED MESSAGE CLASSIFICATION</span></span>
            <span>BUILT WITH <strong>FASTAPI</strong> + <strong>NEXT.JS</strong></span>
          </footer>
        </div>
      </section>
    </main>
  );
}
